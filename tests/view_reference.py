# view_reference.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""A reader of the view index, written from "The view index" of
docs/format.rst with struct, zlib and numpy. It imports nothing from figwig
and reads the file by ranges alone, through a function `fetch(offset, size)`
that may be an HTTP range request, so it is a model for a viewer's reader.

	view = View(fetch_index, fetch)   # track.fw.fwi and track.fw
	view = View(fetch)                # a figwig file that holds its index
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


FIRST_READ = 6144
OPTIONAL_VIEW = 4

Group = namedtuple('Group', 'directory_offset pages_offset len_pages '
	'len_directory directory_crc n_pages n_tracks')
Page = namedtuple('Page', 'run_offsets run_firsts sums kinds sizes')
Chunk = namedtuple('Chunk', 'tile kind offset size')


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
	require(inflater.eof and not inflater.unused_data, 'a part is not one zlib stream')
	return out


def joined(planes):
	"""u4 values from their bytes set apart: the lowest byte of every one, then
	the next byte of each, and so on."""

	return numpy.frombuffer(planes, 'u1').reshape(4, -1).T.copy().view('<u4'
		).ravel()


def parse_page(raw, n_tracks):
	"""A page from its bytes in the file."""

	require(zlib.crc32(raw[:-4]) == struct.unpack('<I', raw[-4:])[0],
		'a page does not match its checksum')
	body = checked_inflate(raw[:-4])
	n_tiles, n_bins, n_runs, n = struct.unpack_from('<IIII', body)
	fields, at = [], 16
	for dtype, count in (('<u8', n_runs), ('<u4', n_runs), ('<u2', n_tracks *
			n_bins), ('u1', n_tiles), ('u1', 4 * n)):
		size = numpy.dtype(dtype).itemsize * count
		require(at + size <= len(body), 'a page is shorter than its counts give')
		fields.append(numpy.frombuffer(body, dtype, count, at))
		at += size
	require(at == len(body), 'a page is longer than its counts give')
	# A sum is the upper half of a float32.
	fields[2] = (fields[2].astype('<u4') << 16).view('<f4').reshape(n_tracks,
		n_bins)
	require(numpy.count_nonzero(fields[3]) == n, 'a page has another number of '
		'chunks than its kinds give')
	fields[4] = joined(fields[4])
	return Page(*fields)


class View:
	def __init__(self, fetch, fetch_file=None, group=0):
		"""The index of `group`: one request when the head and the group's
		directory lie in the first 6 KB. `fetch` reads the .fwi file and
		`fetch_file` the figwig file, or `fetch` a figwig file that holds its
		index."""

		self._fetch, self._fetch_file = fetch, fetch_file or fetch
		first = fetch(0, FIRST_READ)
		# Offsets in the index count from its first byte.
		self._at = 0
		if fetch_file is None:
			require(struct.unpack_from('<I', first, 100)[0] & OPTIONAL_VIEW,
				'the header announces none')
			self._at = 128
		magic, version, len_fixed, crc, len_head, self.n_levels, self.len_index, \
			self.chunks_offset, self.bin, self.page_bins, self.factor, \
			len_chroms = struct.unpack_from('<8sHHIIIQQIIII', first, self._at)
		require(magic == b'FWVIEW1\0' and version == 1 and len_fixed == 64,
			'another version')
		head = bytearray(self._from(first, 0, len_head))
		head[12:16] = bytes(4)
		require(zlib.crc32(head) == crc, 'the head does not match its checksum')
		self.header = bytes(head[64:192])
		require(fetch_file is not None or self.header == first[:128], 'the index '
			'is of another state of this file')
		self.tile, self.codec = struct.unpack_from('<IH', self.header, 8)
		n_chroms, _, n_groups = struct.unpack_from('<III', self.header, 16)

		self.group = Group(*struct.unpack_from('<QQQIIII', head, 192 + 40 *
			group))
		at = 192 + 40 * n_groups
		require(at + len_chroms == len_head, 'the head has another length than its '
			'parts')
		names, at = checked_inflate(bytes(head[at:])), 0
		self.chroms = {}
		for _ in range(n_chroms):
			n, = struct.unpack_from('<H', names, at)
			self.chroms[names[at + 2:at + 2 + n].decode()], = struct.unpack_from('<Q',
				names, at + 2 + n)
			at += 10 + n
		require(at == len(names), 'the chromosomes are longer than their entries')

		stream = self._from(first, self.group.directory_offset,
			self.group.len_directory)
		require(zlib.crc32(stream) == self.group.directory_crc, 'a directory does '
			'not match its checksum')
		lengths = joined(inflate(stream, 4 * self.group.n_pages)).astype(
			numpy.int64)
		self.starts = self.group.pages_offset + numpy.concatenate([[0],
			numpy.cumsum(lengths)])
		require(self.starts[-1] - self.starts[0] == self.group.len_pages, 'the '
			'pages do not add up')
		# The number of the first page of each chromosome in each level.
		self.first_page, n = {}, 0
		for level in reversed(range(self.n_levels)):
			for chrom, bases in self.chroms.items():
				self.first_page[level, chrom] = n
				n += -(-bases // self.span(level))
		require(n == self.group.n_pages, 'another number of pages')

	def _from(self, first, offset, size):
		"""Bytes of the index from the first request, or from another when they
		lie past it."""

		offset += self._at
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
		raw = self._fetch(self._at + at[0], at[-1] - at[0]) if at[-1] > at[0] else \
			b''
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
			# A chunk lies after the earlier ones of its run.
			before = numpy.cumsum(sizes) - sizes
			run = numpy.searchsorted(page.run_firsts, numpy.arange(len(sizes)),
				side='right') - 1
			offsets = self.chunks_offset + page.run_offsets.astype(numpy.int64)[
				run] + before - before[page.run_firsts[run]]
			live = numpy.flatnonzero(page.kinds)
			tiles = live + p * (self.span(0) // self.tile)
			for k in numpy.flatnonzero((tiles >= start // self.tile) & (tiles <=
					(end - 1) // self.tile)).tolist():
				found.append(Chunk(int(tiles[k]), int(page.kinds[live[k]]), int(
					offsets[k]), int(sizes[k])))
		return found

	def bases(self, chrom, start, end):
		"""The (tracks, end - start) values of a region: one request for its
		pages and one for each run of its chunks, mostly a single one."""

		tile = self.tile
		first = start // tile
		out = numpy.zeros((self.group.n_tracks, ((end - 1) // tile - first + 1) *
			tile))
		runs = []
		for chunk in self.chunks(chrom, start, end):
			if runs and runs[-1][-1].offset + runs[-1][-1].size == chunk.offset:
				runs[-1].append(chunk)
			else:
				runs.append([chunk])
		for run in runs:
			at = run[0].offset
			raw = self._fetch_file(at, run[-1].offset + run[-1].size - at)
			for chunk in run:
				data = raw[chunk.offset - at:chunk.offset - at + chunk.size]
				if self.codec == 1 and not chunk.kind & 128:
					data = checked_inflate(data)
				k = (chunk.tile - first) * tile
				out[:, k:k + tile] = decode_chunk(data, chunk.kind,
					self.group.n_tracks, tile)
		return out[:, start - first * tile:end - first * tile]
