# view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The `figwig view-index` command: a figwig file written again with a view
index, for viewers that draw one region at a time and read a file by ranges,
as over HTTP.

A group's index is one compressed stream over the genome, so a reader
inflates most of it to find one chunk, and nothing in the file is finer than
a tile and coarser than a base. The view index is a head right after the
header, which one request of the file's first bytes brings, and pages that
each hold what a viewer needs of one stretch of a chromosome: where its
chunks are, and the tracks' sums over bins. It lies in the data region and
is announced by an optional bit, so every reader of version 1 reads the file
as any other. The layout is "The view index" of docs/format.rst.

The chunks are copied, not compressed again, each group's in one run.
"""

import argparse
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from struct import Struct

import numpy

from ._kernels import _pread
from ._tables import _exit
from ._tables import _refuse_existing
from .bigwig import _check_n_jobs
from .figwig import _HEADER
from .figwig import _OPTIONAL_ZOOMS
from .figwig import _RUN
from .figwig import _header_crc
from .figwig import _temporary_path
from .figwig import FigWigReader


OPTIONAL_BIT = 4
VERSION = 1
MAGIC = b'FWVIEW1\0'
BIN = 1024           # bases per bin of level 0
PAGE_BINS = 1024     # bins per page
FACTOR = 16          # bins of a level per bin of the next
LEVELS = 3
MAX_GROUP_TRACKS = 64
_PIECE = 1 << 23     # bases per window of the read that sums the bins
_COPY_BYTES = 1 << 25

# The head's fixed fields and a group's entry, in the order of docs/format.rst.
HEAD = Struct('<8sHHIIIQIIIII12x')
HEAD_CRC_AT = 12
GROUP = Struct('<QQQQIIII')
PAGE = Struct('<QII')


def _fine_sums(reader, tracks, chrom, length, n_jobs):
	"""The sums of `tracks` over each bin of level 0 of a chromosome, over its
	bases that are not NaN, as (tracks, bins) float64."""

	whole = length // BIN * BIN
	starts = numpy.arange(0, whole, _PIECE)
	parts = []
	n_full = whole // _PIECE
	if n_full > 0:
		sums = reader.read([chrom] * n_full, starts[:n_full], _PIECE,
			tracks=tracks, bins=BIN, nan='skip', dtype='float64', n_jobs=n_jobs)
		parts.append(sums.transpose(1, 0, 2).reshape(len(tracks), -1))
	if whole > n_full * _PIECE:
		parts.append(reader.read([chrom], [n_full * _PIECE], whole - n_full *
			_PIECE, tracks=tracks, bins=BIN, nan='skip', dtype='float64',
			n_jobs=n_jobs)[0])
	if length > whole:
		parts.append(reader.read([chrom], [whole], length - whole,
			tracks=tracks, bins=length - whole, nan='skip', dtype='float64',
			n_jobs=n_jobs)[0])
	return numpy.concatenate(parts, axis=1)


def _page(sums, offset=0, live=None):
	"""A page: `sums`, (tracks, bins), and the live tiles whose chunks lie back
	to back from `offset` bytes into the group's chunks, as (tiles, kinds,
	sizes, raws, crcs), compressed, then the CRC-32 of the compressed bytes."""

	tiles, *fields = live if live is not None else [numpy.zeros(0)] * 5
	body = PAGE.pack(offset, len(tiles), sums.shape[1]) + tiles.astype('<u2'
		).tobytes() + fields[0].astype('u1').tobytes()
	body += bytes(-len(body) % 4) + b''.join(field.astype('<u4').tobytes() for
		field in fields[1:]) + sums.astype('<f4').tobytes()
	stream = zlib.compress(body, 6)
	return stream + zlib.crc32(stream).to_bytes(4, 'little')


def _group_pages(reader, g, pool, n_jobs):
	"""Group g's pages, level by level and by chromosome within a level, with
	b'' for a page over no live tile."""

	kinds, sizes, raws, _, crcs = reader._group_index(g)
	# Where each tile's chunk starts among the group's, laid end to end.
	ends = numpy.cumsum(sizes, dtype=numpy.int64)
	tracks = reader._groups[g].tolist()
	levels = [[] for _ in range(LEVELS)]
	for (chrom, length), first in zip(reader.chrom_sizes.items(),
			reader._tile_offsets.tolist()):
		n_tiles = -(-length // reader.tile)
		live = numpy.flatnonzero(kinds[first:first + n_tiles])
		sums = _fine_sums(reader, tracks, chrom, length, n_jobs) if len(live) \
			else numpy.zeros((len(tracks), -(-length // BIN)))
		for k in range(LEVELS):
			if k > 0:
				sums = numpy.pad(sums, ((0, 0), (0, -sums.shape[1] % FACTOR)))
				sums = sums.reshape(len(tracks), -1, FACTOR).sum(axis=2)
			span = BIN * PAGE_BINS * FACTOR ** k
			# A page's first live tile, and one past its last.
			cuts = numpy.searchsorted(live, numpy.arange(-(-length // span) + 1) *
				(span // reader.tile))
			for p, (a, b) in enumerate(zip(cuts[:-1].tolist(), cuts[1:].tolist())):
				if a == b:
					levels[k].append(None)
					continue
				args = [sums[:, p * PAGE_BINS:(p + 1) * PAGE_BINS]]
				if k == 0:
					at = live[a:b] + first
					args += [int(ends[at[0]]) - int(sizes[at[0]]), (live[a:b] - p *
						(span // reader.tile), kinds[at], sizes[at], raws[at], crcs[at])]
				levels[k].append(pool.submit(_page, *args))
	return [page.result() if page is not None else b'' for level in levels for
		page in level]


def _directory(pages):
	"""The bytes of each page, as u4, compressed."""

	return zlib.compress(numpy.array([len(page) for page in pages],
		dtype='<u4').tobytes(), 9)


def _head(reader, groups, chunks_bytes, after):
	"""The head's bytes. `groups` holds each group's pages, `chunks_bytes` the
	bytes of its chunks, and `after` counts the file's bytes after the pages."""

	directories = [_directory(pages) for pages in groups]
	names = [(name.encode(), length) for name, length in
		reader.chrom_sizes.items()]
	chroms = b''.join(len(name).to_bytes(2, 'little') + name + length.to_bytes(8,
		'little') for name, length in names)
	len_head = HEAD.size + GROUP.size * len(groups) + len(chroms)
	directory_at = _HEADER.itemsize + len_head
	chunks_at = directory_at + sum(len(d) for d in directories)
	at = chunks_at + sum(chunks_bytes)
	entries = []
	for pages, directory, n_bytes, group in zip(groups, directories,
			chunks_bytes, reader._groups):
		n_page_bytes = sum(len(page) for page in pages)
		entries.append(GROUP.pack(chunks_at, at, n_page_bytes, directory_at,
			len(directory), zlib.crc32(directory), len(pages), len(group)))
		chunks_at += n_bytes
		directory_at += len(directory)
		at += n_page_bytes
	fixed = [MAGIC, VERSION, HEAD.size, 0, len_head, len(groups), at + after,
		len(names), LEVELS, BIN, PAGE_BINS, FACTOR]
	rest = b''.join(entries) + chroms
	fixed[3] = zlib.crc32(HEAD.pack(*fixed) + rest)
	return HEAD.pack(*fixed) + rest + b''.join(directories)


def _index_bytes(reader):
	"""The bytes of the file's view index, or 0 when it announces none or the
	head is not this file's."""

	if not reader._optional & OPTIONAL_BIT:
		return 0
	with open(reader.path, 'rb') as file:
		fd = file.fileno()
		raw = _pread(fd, HEAD.size, _HEADER.itemsize)
		if len(raw) < HEAD.size:
			return 0
		magic, version, _, crc, len_head, n_groups, length = HEAD.unpack(raw)[:7]
		if magic != MAGIC or version != VERSION or length != reader._file_size or \
				n_groups != len(reader._groups) or len_head > length:
			return 0
		head = bytearray(_pread(fd, len_head, _HEADER.itemsize))
	head[HEAD_CRC_AT:HEAD_CRC_AT + 4] = bytes(4)
	if zlib.crc32(head) != crc or len_head < HEAD.size + GROUP.size * n_groups:
		return 0
	entries = [GROUP.unpack_from(head, HEAD.size + GROUP.size * g) for g in
		range(n_groups)]
	return len_head + sum(entry[2] + entry[4] for entry in entries)


def _copy(source, output, offset, n_bytes):
	source.seek(offset)
	while n_bytes > 0:
		block = source.read(min(n_bytes, _COPY_BYTES))
		if not block:
			raise ValueError("{} ends inside a chunk.".format(source.name))
		output.write(block)
		n_bytes -= len(block)


def _write_view_index(path, output, n_jobs=1, verbose=False):
	"""Write the figwig file `path` as `output` with a view index. The output
	may be the input's own path, which holds the input until the output is
	complete."""

	n_jobs = _check_n_jobs(n_jobs)
	reader = FigWigReader(path)
	if reader.order != 'positions':
		raise ValueError("{} is in track order, and a view index is for files in "
			"position order; figwig reorder --order positions writes one.".format(
			path))
	largest = max(len(group) for group in reader._groups)
	if largest > MAX_GROUP_TRACKS:
		raise ValueError("{} has a group of {} tracks, and every page of a view "
			"index holds all of a group's tracks, at most {}; figwig reorder "
			"--order positions --groups 1 writes smaller groups.".format(path,
			largest, MAX_GROUP_TRACKS))

	n_groups = len(reader._groups)
	with ThreadPoolExecutor(n_jobs) as pool:
		groups = [_group_pages(reader, g, pool, n_jobs) for g in range(n_groups)]
	# In tile order, so that a group's chunks end up in one run.
	runs = [numpy.sort(reader._runs[g], order='first') for g in range(n_groups)]
	chunks_bytes = [int(r['bytes'].sum()) for r in runs]

	partial = _temporary_path(os.fspath(output))
	try:
		with open(path, 'rb') as source, open(partial, 'wb') as file:
			header = numpy.frombuffer(source.read(_HEADER.itemsize),
				dtype=_HEADER).copy()
			tables_at, index_at = int(header['chroms'][0]), int(header['index'][0])
			source.seek(tables_at)
			tail = source.read(int(header['length'][0]) - tables_at)
			if header.tobytes() != reader._identity[2]:
				raise ValueError("{} was rewritten while it was read.".format(path))

			directory = numpy.frombuffer(tail, dtype='<u8', count=n_groups,
				offset=index_at - tables_at).astype(numpy.int64) - tables_at
			bounds = directory.tolist() + [len(tail)]
			records = []
			for g in range(n_groups):
				record = tail[bounds[g]:bounds[g + 1]]
				live_at = 8 + _RUN.itemsize * len(runs[g])
				n_bytes = int.from_bytes(record[live_at + 4:live_at + 8], 'little')
				end = live_at + 8 + n_bytes
				records.append((record[live_at:end], record[end:]))
			# Every record keeps its live tiles, summary and zoom levels, and
			# has one run where it may have had several.
			tables = tail[:index_at - tables_at]
			sizes = [8 + _RUN.itemsize * (len(r) > 0) + len(live) + len(rest) for
				r, (live, rest) in zip(runs, records)]
			file.write(bytes(_HEADER.itemsize) + _head(reader, groups, chunks_bytes,
				len(tables) + 8 * n_groups + sum(sizes)))
			moved = []
			for r in runs:
				at = file.tell()
				for run in r:
					_copy(source, file, int(run['offset']), int(run['bytes']))
				one = numpy.zeros(min(len(r), 1), dtype=_RUN)
				if len(r) > 0:
					one[0] = (r['first'][0], r['last'][-1], at, file.tell() - at)
				moved.append(one.tobytes())
			for pages in groups:
				for page in pages:
					file.write(page)

			# Negative where the input holds more unused bytes than the index
			# takes.
			shift = file.tell() - tables_at
			for field in ('chroms', 'tracks', 'metadata', 'index'):
				header[field] = int(header[field][0]) + shift
			at = int(header['index'][0]) + 8 * n_groups
			tables += (at + numpy.cumsum([0] + sizes[:-1])).astype('<u8').tobytes()
			file.write(tables)
			for run, (live, rest) in zip(moved, records):
				body = run + live
				file.write((len(run) // _RUN.itemsize).to_bytes(4, 'little') +
					zlib.crc32(body).to_bytes(4, 'little') + body + rest)
			header['length'] = file.tell()
			header['tables_crc'] = zlib.crc32(tables)
			header['optional'] = (int(header['optional'][0]) & _OPTIONAL_ZOOMS) | \
				OPTIONAL_BIT
			header['header_crc'] = _header_crc(header.tobytes())
			file.seek(0)
			file.write(header.tobytes())
		os.replace(partial, output)
	except BaseException:
		os.remove(partial)
		raise
	if verbose:
		written = FigWigReader(output)
		print("{}: {} tracks, {:.1f} MB, of which the view index is {:.2f} MB."
			.format(output, len(written.tracks), written._file_size / 1e6,
			_index_bytes(written) / 1e6), file=sys.stderr)


def _parser(prog):
	parser = argparse.ArgumentParser(prog=prog, description="Write a figwig "
		"file in position order again with a view index, with which a viewer "
		"that reads the file by ranges, as over HTTP, finds a region's chunks "
		"and its sums over 1,024 bases and coarser bins in a few small reads. "
		"The chunks are copied, not compressed again, and figwig reads the "
		"same values.")
	parser.add_argument('figwig', help="The figwig file to read.")
	parser.add_argument('output', help="The figwig file to write.")
	parser.add_argument('-p', '--parallel', default=1, type=int, help="The "
		"number of threads. Default is 1.")
	parser.add_argument('-f', '--force', action='store_true', help="Write "
		"over a figwig file at the output other than the input itself, which "
		"is refused without it.")
	parser.add_argument('-v', '--verbose', action='store_true')
	return parser


def main(argv=None, prog='figwig view-index'):
	args = _parser(prog).parse_args(argv)
	if not os.path.isfile(args.figwig):
		raise SystemExit("{}: {} is not a file.".format(prog, args.figwig))

	try:
		if not args.force:
			_refuse_existing(args.output, '-f', besides=[args.figwig])
		_write_view_index(args.figwig, args.output, n_jobs=args.parallel,
			verbose=args.verbose)
	except (ValueError, TypeError, OSError) as e:
		raise _exit(prog, e)
