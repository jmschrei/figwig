# view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The `figwig view-index` command: the view index of a figwig file, for
viewers that draw one region at a time and read a file by ranges, as over
HTTP. It is written as a small file beside the figwig file, which is only
read, or inside a copy of it.

A group's index is one compressed stream over the genome, so a reader
inflates most of it to find one chunk, and nothing in the file is finer than
a tile and coarser than a base. The view index is a head, which one request
of its first bytes brings, and pages that each hold what a viewer needs of
one stretch of a chromosome: where its chunks are, and the tracks' sums over
bins. Its bytes are the same in both places but for the head. Inside a file
they lie in the data region and are announced by an optional bit, so every
reader of version 1 reads the file as any other. The layout is "The view
index" of docs/format.rst.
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
SUFFIX = '.fwi'
BINS = (1024, 4096)  # bases per bin of level 0, for dense and sparse files
PAGE_BINS = 1024     # bins per page
FACTOR = 16          # bins of a level per bin of the next
LEVELS = 3
MAX_GROUP_TRACKS = 64
_DENSE_BYTES = 32    # chunk bytes per track and 1,024 bases of a dense file
_TASK_PAGES = 4      # pages of level 0 a thread makes at a time
_COPY_BYTES = 1 << 25

# The head's fixed fields, which the file's header follows, a group's entry
# and a page's counts, in the order of docs/format.rst.
HEAD = Struct('<8sHHIIIQQIIII8x')
HEAD_CRC_AT = 12
GROUP = Struct('<QQQIIII')
PAGE = Struct('<IIII')


def _codes(sums):
	"""`sums` as the upper 16 bits of their float32s, rounded to nearest."""

	largest = numpy.finfo('f4').max
	bits = numpy.clip(sums, -largest, largest).astype('<f4').view('<u4')
	codes = (bits >> 16) + (bits >> 15 & 1)
	# Rounding may not carry the largest values into infinity.
	return (codes - ((codes & 0x7fff) == 0x7f80)).astype('<u2')


def _page(sums, live=None):
	"""A page: `sums`, (tracks, bins), and the live tiles as (tiles, kinds,
	sizes, raws, offsets), compressed, then the CRC-32 of the compressed
	bytes. Chunks that lie back to back share one run."""

	tiles, kinds, sizes, raws, offsets = live if live is not None else \
		[numpy.zeros(0, dtype=numpy.int64)] * 5
	firsts = numpy.flatnonzero(numpy.diff(offsets, prepend=-1) !=
		numpy.concatenate([[0], sizes[:-1]])) if len(tiles) > 0 else tiles
	fields = ((offsets[firsts], '<u8'), (firsts, '<u4'), (sizes, '<u4'),
		(raws, '<u4'), (tiles, '<u2'), (_codes(sums), '<u2'), (kinds, 'u1'))
	stream = zlib.compress(PAGE.pack(len(tiles), sums.shape[1], len(firsts), 0) +
		b''.join(field.astype(dtype).tobytes() for field, dtype in fields), 9)
	return stream + zlib.crc32(stream).to_bytes(4, 'little')


def _coarser(sums):
	"""The sums over FACTOR bins of `sums`, (tracks, bins)."""

	sums = numpy.pad(sums, ((0, 0), (0, -sums.shape[1] % FACTOR)))
	return sums.reshape(len(sums), -1, FACTOR).sum(axis=2)


def _fine_pages(reader, tracks, chrom, start, end, size, lives):
	"""The pages of level 0 over [start, end) of a chromosome, one for each of
	`lives`, None for a page over no live tile, and the sums over the bins of
	level 1, over the bases that are not NaN."""

	whole = (end - start) // size * size
	rest = end - start - whole
	sums = numpy.concatenate([reader.read([chrom], [at], width, tracks=tracks,
		bins=bins, nan='skip', dtype='float64', n_jobs=1)[0] for at, width, bins in
		((start, whole, size), (start + whole, rest, rest)) if width > 0], axis=1)
	return [_page(sums[:, k * PAGE_BINS:(k + 1) * PAGE_BINS], live) if
		len(live[0]) > 0 else None for k, live in enumerate(lives)], _coarser(sums)


def _group_pages(reader, g, size, begin, pool):
	"""Group g's pages for bins of `size` bases, level by level and by
	chromosome within a level, with b'' for a page over no live tile. Chunk
	offsets count from `begin`."""

	kinds, sizes, raws, offsets, _ = reader._group_index(g)
	tracks = reader._groups[g].tolist()
	span = size * PAGE_BINS
	n_tiles = span // reader.tile
	chroms = []
	for (chrom, length), first in zip(reader.chrom_sizes.items(),
			reader._tile_offsets.tolist()):
		live = numpy.flatnonzero(kinds[first:first + -(-length // reader.tile)])
		n_pages = -(-length // span)
		# A page's first live tile, and one past its last.
		cuts = numpy.searchsorted(live, numpy.arange(n_pages + 1) * n_tiles)
		tasks = []
		for p in range(0, n_pages, _TASK_PAGES):
			q = min(p + _TASK_PAGES, n_pages)
			if cuts[p] == cuts[q]:
				tasks.append(None)
				continue
			lives = []
			for k in range(p, q):
				tiles = live[cuts[k]:cuts[k + 1]]
				at = first + tiles
				lives.append((tiles - k * n_tiles, kinds[at], sizes[at].astype(
					numpy.int64), raws[at], offsets[at].astype(numpy.int64) - begin))
			tasks.append(pool.submit(_fine_pages, reader, tracks, chrom, p * span,
				min(q * span, length), size, lives))
		chroms.append((n_pages, -(-length // (size * FACTOR)), tasks))

	levels = [[] for _ in range(LEVELS)]
	for n_pages, n_bins, tasks in chroms:
		sums = numpy.zeros((len(tracks), n_bins))
		pages = [None] * n_pages
		for i, task in enumerate(tasks):
			if task is not None:
				p, at = i * _TASK_PAGES, i * _TASK_PAGES * PAGE_BINS // FACTOR
				found, coarse = task.result()
				pages[p:p + len(found)] = found
				sums[:, at:at + coarse.shape[1]] = coarse
		levels[0] += pages
		for k in range(1, LEVELS):
			if k > 1:
				sums = _coarser(sums)
			n = FACTOR ** k
			levels[k] += [_page(sums[:, p * PAGE_BINS:(p + 1) * PAGE_BINS]) if
				any(pages[p * n:(p + 1) * n]) else None for p in range(-(-n_pages //
				n))]
	return [page or b'' for level in levels for page in level]


def _pages(reader, begin, n_jobs):
	"""(the bases per bin of level 0, each group's pages)."""

	# Each group's runs and chunks are read here, before the threads ask.
	for g in range(len(reader._groups)):
		reader._group_index(g)
	# Where the bases themselves are a few bytes a bin, fine bins would take
	# much of the file's size and save a viewer little.
	n_bytes = sum(int(runs['bytes'].sum()) for runs in reader._runs)
	n_bins = sum(reader.chrom_sizes.values()) / 1024 * len(reader.tracks)
	size = BINS[n_bytes < _DENSE_BYTES * n_bins and reader.tile >= 64]
	with ThreadPoolExecutor(n_jobs) as pool:
		return size, [_group_pages(reader, g, size, begin, pool) for g in
			range(len(reader._groups))]


def _directories(groups):
	return [zlib.compress(numpy.array([len(page) for page in pages],
		dtype='<u4').tobytes(), 9) for pages in groups]


def _chroms(reader):
	"""The entries of the chromosome table, compressed."""

	names = [(name.encode(), length) for name, length in
		reader.chrom_sizes.items()]
	return zlib.compress(b''.join(len(name).to_bytes(2, 'little') + name +
		length.to_bytes(8, 'little') for name, length in names), 9)


def _head(size, groups, group_sizes, directories, chroms, header, begin):
	"""The head's bytes, for a file whose header is `header` and whose pages'
	chunk offsets count from `begin`."""

	len_head = HEAD.size + len(header) + GROUP.size * len(groups) + len(chroms)
	directory_at = len_head
	at = len_head + sum(len(d) for d in directories)
	entries = b''
	for pages, directory, n_tracks in zip(groups, directories, group_sizes):
		n_bytes = sum(len(page) for page in pages)
		entries += GROUP.pack(directory_at, at, n_bytes, len(directory),
			zlib.crc32(directory), len(pages), n_tracks)
		directory_at += len(directory)
		at += n_bytes
	fixed = [MAGIC, VERSION, HEAD.size, 0, len_head, LEVELS, at, begin, size,
		PAGE_BINS, FACTOR, len(chroms)]
	rest = header + entries + chroms
	fixed[3] = zlib.crc32(HEAD.pack(*fixed) + rest)
	return HEAD.pack(*fixed) + rest


def _index_in(fd):
	"""(the bytes of the view index inside the open file, the header it is
	of), or (0, None) where there is none that matches its checksum."""

	raw = _pread(fd, HEAD.size, _HEADER.itemsize)
	if len(raw) < HEAD.size:
		return 0, None
	magic, version, _, crc, len_head, _, n_bytes = HEAD.unpack(raw)[:7]
	room = os.fstat(fd).st_size - _HEADER.itemsize
	if magic != MAGIC or version != VERSION or not HEAD.size + _HEADER.itemsize \
			<= len_head <= n_bytes <= room:
		return 0, None
	head = bytearray(_pread(fd, len_head, _HEADER.itemsize))
	head[HEAD_CRC_AT:HEAD_CRC_AT + 4] = bytes(4)
	if zlib.crc32(head) != crc:
		return 0, None
	return n_bytes, bytes(head[HEAD.size:HEAD.size + _HEADER.itemsize])


def _index_bytes(reader):
	"""The bytes of the view index inside the reader's file, or 0 when it
	announces none or the index is of another state of the file."""

	if not reader._optional & OPTIONAL_BIT:
		return 0
	with open(reader.path, 'rb') as file:
		n_bytes, header = _index_in(file.fileno())
	return n_bytes if header == reader._identity[2] else 0


def _copy(source, output, offset, n_bytes):
	source.seek(offset)
	while n_bytes > 0:
		block = source.read(min(n_bytes, _COPY_BYTES))
		if not block:
			raise ValueError("{} ends before its header says.".format(source.name))
		output.write(block)
		n_bytes -= len(block)


def _write_copy(source, file, reader, begin, size, groups, directories):
	"""Write to `file` the figwig file open as `source` with the view index
	after its header. The chunks start at `begin` in `source`, past an index
	that is there, which the copy leaves out."""

	header = numpy.frombuffer(reader._identity[2], dtype=_HEADER).copy()
	tables_at, index_at = int(header['chroms'][0]), int(header['index'][0])
	sizes, chroms = [len(group) for group in reader._groups], _chroms(reader)
	args = size, groups, sizes, directories, chroms
	n_bytes = len(_head(*args, bytes(_HEADER.itemsize), 0)) + sum(map(len,
		directories)) + sum(len(page) for pages in groups for page in pages)
	# Negative where the index left out is the larger.
	moved = _HEADER.itemsize + n_bytes - begin

	source.seek(tables_at)
	tail = bytearray(source.read(int(header['length'][0]) - tables_at))
	directory = numpy.frombuffer(tail, dtype='<u8', count=len(groups),
		offset=index_at - tables_at).astype(numpy.int64)
	for record in (directory - tables_at).tolist():
		n_runs = int.from_bytes(tail[record:record + 4], 'little')
		runs = numpy.frombuffer(tail, dtype=_RUN, count=n_runs, offset=record + 8
			).copy()
		runs['offset'] = runs['offset'].astype(numpy.int64) + moved
		live = record + 8 + runs.nbytes
		tail[record + 8:live] = runs.tobytes()
		end = live + 8 + int.from_bytes(tail[live + 4:live + 8], 'little')
		tail[record + 4:record + 8] = zlib.crc32(tail[record + 8:end]).to_bytes(4,
			'little')
	at = index_at - tables_at
	tail[at:at + 8 * len(groups)] = (directory + moved).astype('<u8').tobytes()

	for field in ('chroms', 'tracks', 'metadata', 'index', 'length'):
		header[field] = int(header[field][0]) + moved
	header['tables_crc'] = zlib.crc32(tail[:at + 8 * len(groups)])
	header['optional'] = (int(header['optional'][0]) & _OPTIONAL_ZOOMS) | \
		OPTIONAL_BIT
	header['header_crc'] = _header_crc(header.tobytes())
	file.write(header.tobytes())
	_write_index(file, _head(*args, header.tobytes(), begin + moved), groups,
		directories)
	_copy(source, file, begin, tables_at - begin)
	file.write(tail)


def _write_index(file, head, groups, directories):
	file.write(head)
	file.writelines(directories)
	for pages in groups:
		file.writelines(pages)


def _write_view_index(path, output=None, n_jobs=1, verbose=False):
	"""Write the view index of the figwig file `path` as `path` with '.fwi'
	after it, or, with `output`, a copy of the file that holds the index. The
	output may be the input's own path, which holds the input until the output
	is complete."""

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

	with open(path, 'rb') as source:
		begin = _HEADER.itemsize + _index_in(source.fileno())[0]
	size, groups = _pages(reader, begin, n_jobs)
	directories = _directories(groups)
	target = os.fspath(path) + SUFFIX if output is None else os.fspath(output)
	partial = _temporary_path(target)
	try:
		with open(path, 'rb') as source, open(partial, 'wb') as file:
			if source.read(_HEADER.itemsize) != reader._identity[2]:
				raise ValueError("{} was rewritten while it was read.".format(path))
			if output is None:
				_write_index(file, _head(size, groups, [len(group) for group in
					reader._groups], directories, _chroms(reader), reader._identity[2],
					begin), groups, directories)
			else:
				_write_copy(source, file, reader, begin, size, groups, directories)
		os.replace(partial, target)
	except BaseException:
		os.remove(partial)
		raise
	if verbose:
		n_bytes = os.path.getsize(target) if output is None else _index_bytes(
			FigWigReader(target))
		print("{}: a view index of {:.2f} MB, for {} tracks in bins of {:,} bases."
			.format(target, n_bytes / 1e6, len(reader.tracks), size),
			file=sys.stderr)


def _parser(prog):
	parser = argparse.ArgumentParser(prog=prog, description="Write the view "
		"index of a figwig file in position order, with which a viewer that "
		"reads by ranges, as over HTTP, finds a region's chunks and its sums "
		"over bins in a few small reads. By default it is a small file beside "
		"the figwig file, which is only read. With an output, it is a copy of "
		"the figwig file that holds the index, and figwig reads the same values "
		"from it.")
	parser.add_argument('figwig', help="The figwig file to read.")
	parser.add_argument('output', nargs='?', help="A figwig file to write with "
		"the index inside it. Default is none: the index alone is written, at the "
		"input's path with .fwi after it.")
	parser.add_argument('-p', '--parallel', default=1, type=int, help="The "
		"number of threads. Default is 1.")
	parser.add_argument('-f', '--force', action='store_true', help="Write "
		"over a file at the output other than the input itself, which is refused "
		"without it.")
	parser.add_argument('-v', '--verbose', action='store_true', help="Print the "
		"index's size to stderr.")
	return parser


def main(argv=None, prog='figwig view-index'):
	args = _parser(prog).parse_args(argv)
	if not os.path.isfile(args.figwig):
		raise SystemExit("{}: {} is not a file.".format(prog, args.figwig))

	try:
		if not args.force:
			_refuse_existing(args.output or args.figwig + SUFFIX, '-f',
				besides=[args.figwig])
		_write_view_index(args.figwig, args.output, n_jobs=args.parallel,
			verbose=args.verbose)
	except (ValueError, TypeError, OSError) as e:
		raise _exit(prog, e)
