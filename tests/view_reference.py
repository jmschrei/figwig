# view_reference.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""A reader of the view index, written from "The view index" of
docs/format.rst with struct, zlib and numpy. It imports nothing from figwig
and reads the file by ranges alone, through a function `fetch(offset, size)`
that may be an HTTP range request, so it is a model for a viewer's reader.

	view = View(fetch)
	first_bin, sums = view.sums('chr1', 5_000_000, 6_000_000)   # (tracks, bins)
	values = view.bases('chr1', 5_000_000, 5_040_000)           # (tracks, bases)
"""

import struct
import zlib
from collections import namedtuple

import numpy

from .format_reference import FormatError
from .format_reference import decode_chunk
from .format_reference import inflate


FIRST_READ = 16384
OPTIONAL_VIEW = 4

Group = namedtuple('Group', 'chunks_offset pages_offset len_pages '
	'directory_offset len_directory directory_crc n_pages n_tracks')
Page = namedtuple('Page', 'chunks_start tiles kinds sizes raws crcs sums')
Chunk = namedtuple('Chunk', 'tile kind offset size raw crc')


def require(condition, message):
	if not condition:
		raise FormatError('view index: ' + message)


def checked_inflate(stream):
	"""The bytes of a whole zlib stream whose length the index does not give."""

	inflater = zlib.decompressobj()
	try:
		out = inflater.decompress(stream)
	except zlib.error as e:
		raise FormatError('view index: {}'.format(e)) from None
	require(inflater.eof and not inflater.unused_data, 'a page is not one stream')
	return out


def parse_page(raw, n_tracks):
	"""A page from its bytes in the file."""

	require(zlib.crc32(raw[:-4]) == struct.unpack('<I', raw[-4:])[0],
		'a page does not match its checksum')
	body = checked_inflate(raw[:-4])
	start, n, n_bins = struct.unpack_from('<QII', body)
	kinds_at = 16 + 2 * n
	at = kinds_at + n + (-(kinds_at + n)) % 4
	require(len(body) == at + 12 * n + 4 * n_tracks * n_bins, 'a page has '
		'another length than its counts give')
	sizes, raws, crcs = (numpy.frombuffer(body, '<u4', n, at + 4 * n * k) for k
		in range(3))
	return Page(start, numpy.frombuffer(body, '<u2', n, 16),
		numpy.frombuffer(body, 'u1', n, kinds_at), sizes, raws, crcs,
		numpy.frombuffer(body, '<f4', n_tracks * n_bins, at + 12 * n).reshape(
		n_tracks, n_bins))


class View:
	def __init__(self, fetch, group=0):
		"""The index of `group`: one request when the head and the group's
		directory lie in the file's first 16 KB."""

		self._fetch = fetch
		first = fetch(0, FIRST_READ)
		self.tile, self.codec = struct.unpack_from('<IH', first, 8)
		length, _, optional = struct.unpack_from('<QII', first, 88)
		require(optional & OPTIONAL_VIEW, 'the header announces none')
		magic, version, len_fixed, crc, len_head, n_groups, own_length, n_chroms, \
			self.n_levels, self.bin, self.page_bins, self.factor = \
			struct.unpack_from('<8sHHIIIQIIIII', first, 128)
		require(magic == b'FWVIEW1\0' and version == 1 and len_fixed == 64,
			'another version')
		require(own_length == length, 'the index is not of this file')
		head = bytearray(self._from(first, 128, len_head))
		head[12:16] = bytes(4)
		require(zlib.crc32(head) == crc, 'the head does not match its checksum')

		self.group = Group(*struct.unpack_from('<QQQQIIII', head, 64 + 48 * group))
		at = 64 + 48 * n_groups
		self.chroms = {}
		for _ in range(n_chroms):
			n, = struct.unpack_from('<H', head, at)
			self.chroms[head[at + 2:at + 2 + n].decode()], = struct.unpack_from('<Q',
				head, at + 2 + n)
			at += 10 + n
		require(at == len_head, 'the head has another length than its entries')

		stream = self._from(first, self.group.directory_offset,
			self.group.len_directory)
		require(zlib.crc32(stream) == self.group.directory_crc, 'a directory does '
			'not match its checksum')
		lengths = numpy.frombuffer(inflate(stream, 4 * self.group.n_pages),
			'<u4').astype(numpy.int64)
		self.starts = self.group.pages_offset + numpy.concatenate([[0],
			numpy.cumsum(lengths)])
		require(self.starts[-1] - self.starts[0] == self.group.len_pages, 'the '
			'pages do not add up')
		# The number of the first page of each chromosome in each level.
		self.first_page, n = {}, 0
		for level in range(self.n_levels):
			for chrom, bases in self.chroms.items():
				self.first_page[level, chrom] = n
				n += -(-bases // self.span(level))
		require(n == self.group.n_pages, 'another number of pages')

	def _from(self, first, offset, size):
		"""Bytes from the first request, or from another when they lie past it."""

		if offset + size <= len(first):
			return first[offset:offset + size]
		return self._fetch(offset, size)

	def bin_size(self, level):
		return self.bin * self.factor ** level

	def span(self, level):
		"""The bases a page of `level` covers."""

		return self.bin_size(level) * self.page_bins

	def pages(self, chrom, start, end, level=0):
		"""{page number on the chromosome: Page or None} for the pages that
		[start, end) touches, in one request."""

		a, b = start // self.span(level), (end - 1) // self.span(level)
		i = self.first_page[level, chrom]
		at = self.starts[i + a:i + b + 2].tolist()
		raw = self._fetch(at[0], at[-1] - at[0]) if at[-1] > at[0] else b''
		return {a + k: parse_page(raw[x - at[0]:y - at[0]], self.group.n_tracks) if
			y > x else None for k, (x, y) in enumerate(zip(at, at[1:]))}

	def sums(self, chrom, start, end, level=0):
		"""(the first bin's number, the (tracks, bins) sums) of the bins of
		`level` that [start, end) touches."""

		size = self.bin_size(level)
		n_bins = -(-self.chroms[chrom] // size)
		parts = []
		for p, page in self.pages(chrom, start, end, level).items():
			n = min(self.page_bins, n_bins - p * self.page_bins)
			require(page is None or page.sums.shape[1] == n, 'a page has another '
				'number of bins')
			parts.append(numpy.zeros((self.group.n_tracks, n), 'f4') if page is None
				else page.sums)
		a = start // size
		skipped = a % self.page_bins
		return a, numpy.concatenate(parts, axis=1)[:, skipped:skipped + (end - 1
			) // size - a + 1]

	def chunks(self, chrom, start, end):
		"""The chunks of the live tiles that [start, end) touches; `tile` is
		numbered from the chromosome's first."""

		found = []
		for p, page in self.pages(chrom, start, end).items():
			if page is None:
				continue
			sizes = page.sizes.astype(numpy.int64)
			offsets = self.group.chunks_offset + page.chunks_start + numpy.cumsum(
				sizes) - sizes
			tiles = page.tiles + p * (self.span(0) // self.tile)
			for k in numpy.flatnonzero((tiles >= start // self.tile) & (tiles <=
					(end - 1) // self.tile)).tolist():
				found.append(Chunk(int(tiles[k]), int(page.kinds[k]), int(offsets[k]),
					int(sizes[k]), int(page.raws[k]), int(page.crcs[k])))
		return found

	def bases(self, chrom, start, end):
		"""The (tracks, end - start) values of a region: one request for its
		pages and one for its chunks, which lie back to back."""

		tile = self.tile
		first = start // tile
		out = numpy.zeros((self.group.n_tracks, ((end - 1) // tile - first + 1) *
			tile))
		chunks = self.chunks(chrom, start, end)
		if chunks:
			at = chunks[0].offset
			raw = self._fetch(at, chunks[-1].offset + chunks[-1].size - at)
			for chunk in chunks:
				data = raw[chunk.offset - at:chunk.offset - at + chunk.size]
				require(zlib.crc32(data) == chunk.crc, 'a chunk does not match its '
					'checksum')
				if self.codec == 1 and not chunk.kind & 128:
					data = inflate(data, chunk.raw)
				k = (chunk.tile - first) * tile
				out[:, k:k + tile] = decode_chunk(data, chunk.kind,
					self.group.n_tracks, tile)
		return out[:, start - first * tile:end - first * tile]
