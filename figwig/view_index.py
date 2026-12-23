# view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The `figwig view-index` command: the view index of a figwig file, for
viewers that draw one region at a time and read a file by ranges, as over
HTTP. It is written as a small file beside each figwig file, which is only
read, or inside a copy of one.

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
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from struct import Struct

import numpy

from ._kernels import _pread
from ._tables import _exit
from ._tables import _refuse_existing
from ._view_kernels import _sum_chunks
from .bigwig import _check_n_jobs
from .figwig import _HEADER
from .figwig import _OPTIONAL_ZOOMS
from .figwig import _RUN
from .figwig import _header_crc
from .figwig import _load_batch
from .figwig import _open_read
from .figwig import _temporary_path
from .figwig import FigWigReader


OPTIONAL_BIT = 4
VERSION = 1
MAGIC = b'FWVIEW1\0'
SUFFIX = '.fwi'
# The bases per bin of level 0, by the bytes of chunks per track and 1,024
# bases at or above which a file takes them: where the bases themselves are a
# few bytes a bin, fine bins would take much of the file's size and save a
# viewer little. Bins coarser still would have it read bases, a request more,
# for views of several megabases.
BINS = ((32, 1024), (0, 4096))
PAGE_BINS = 1024     # bins per page
FACTOR = 16          # bins of a level per bin of the next
LEVELS = 3
MAX_GROUP_TRACKS = 64
_MAX_PAGE_TILES = 1 << 16
_TASK_PAGES = 4      # pages of level 0 a thread makes at a time
_BATCH_BYTES = 1 << 23   # inflated bytes a thread holds at a time
_FILE_THREADS = 4    # threads of a process when several files are read at once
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


def _planes(values):
	"""`values` as u4, the lowest byte of every one, then the next byte of
	each, and so on: like bytes deflate best."""

	return numpy.asarray(values, dtype='<u4').view('u1').reshape(-1, 4).T.tobytes()


def _page(sums, kinds=(), sizes=(), offsets=()):
	"""A page: `sums`, (tracks, bins), the kind byte of each of its tiles and
	the bytes and offsets of the chunks of those that are not 0, compressed,
	then the CRC-32 of the compressed bytes. Chunks that lie back to back share
	one run."""

	firsts = numpy.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1]) + 1 if \
		len(sizes) > 0 else numpy.zeros(0, dtype=numpy.int64)
	if len(sizes) > 0:
		firsts = numpy.concatenate([[0], firsts])
	body = b''.join([PAGE.pack(len(kinds), sums.shape[1], len(firsts), len(sizes)),
		numpy.asarray(offsets, dtype='<u8')[firsts].tobytes(), firsts.astype('<u4'
		).tobytes(), _codes(sums).tobytes(), bytes(kinds), _planes(sizes)])
	stream = zlib.compress(body, 9)
	return stream + zlib.crc32(stream).to_bytes(4, 'little')


def _coarser(sums):
	"""The sums over FACTOR bins of `sums`, (tracks, bins)."""

	sums = numpy.pad(sums, ((0, 0), (0, -sums.shape[1] % FACTOR)))
	return sums.reshape(len(sums), -1, FACTOR).sum(axis=2)


def _sums(reader, fd, n_tracks, chunks, n_bins, size):
	"""The (tracks, n_bins) sums over bins of `size` bases of the values that
	are not NaN. `chunks` holds the chunks' (first bases, kinds, sizes, raws,
	offsets, crcs)."""

	firsts, kinds, sizes, raws, offsets, crcs = chunks
	# A chromosome's last tile runs on past its last bin.
	out = numpy.zeros((n_tracks, n_bins + max(reader.tile // size, 1)))
	ends = numpy.cumsum(raws)
	a = 0
	while a < len(raws):
		b = max(a + 1, int(numpy.searchsorted(ends, ends[a] - raws[a] +
			_BATCH_BYTES, side='right')))
		data, positions, lengths = _load_batch(reader, fd, offsets[a:b], sizes[a:b],
			kinds[a:b], int(raws[a:b].sum()), crcs[a:b])
		if _sum_chunks(reader.tile, data, positions, lengths, kinds[a:b],
				firsts[a:b], n_tracks, size.bit_length() - 1, out) >= 0:
			raise ValueError("{} holds a corrupt chunk.".format(reader.path))
		a = b
	return out[:, :n_bins]


def _fine_pages(reader, fd, n_tracks, chunks, tiles, cuts, n_tiles, n_bins,
	size, begin):
	"""The pages of level 0 of consecutive spans of a chromosome, None for one
	over no live tile, and the sums over the bins of level 1. Page k holds the
	chunks cuts[k] to cuts[k + 1] - 1, of `tiles` of the `n_tiles` tiles, and
	chunk offsets count from `begin`."""

	kinds, sizes, _, offsets, _ = chunks
	sums = _sums(reader, fd, n_tracks, (tiles * reader.tile, *chunks), n_bins,
		size)
	filled = numpy.zeros(n_tiles, dtype=numpy.uint8)
	filled[tiles] = kinds
	n = size * PAGE_BINS // reader.tile
	return [_page(sums[:, k * PAGE_BINS:(k + 1) * PAGE_BINS], filled[k * n:(k + 1)
		* n], sizes[a:b], offsets[a:b] - begin) if b > a else None for k, (a, b) in
		enumerate(zip(cuts, cuts[1:]))], _coarser(sums)


def _group_pages(reader, fd, g, size, begin, pool):
	"""Group g's pages for bins of `size` bases, from the coarsest level to the
	finest and by chromosome within a level, with b'' for a page over no live
	tile. Chunk offsets count from `begin`."""

	index = reader._group_index(g)
	n_tracks = len(reader._groups[g])
	span = size * PAGE_BINS
	step = span // reader.tile
	chroms = []
	for length, first in zip(reader.chrom_sizes.values(),
			reader._tile_offsets.tolist()):
		n_tiles, n_pages = -(-length // reader.tile), -(-length // span)
		live = numpy.flatnonzero(index[0][first:first + n_tiles])
		# A page's first live tile, and one past its last.
		cuts = numpy.searchsorted(live, numpy.arange(n_pages + 1) * step).tolist()
		tasks = []
		for p in range(0, n_pages, _TASK_PAGES):
			q = min(p + _TASK_PAGES, n_pages)
			a, b = cuts[p], cuts[q]
			if a == b:
				tasks.append(None)
				continue
			kinds, *rest = (field[first + live[a:b]] for field in index)
			tasks.append(pool.submit(_fine_pages, reader, fd, n_tracks, (kinds,
				*(field.astype(numpy.int64) for field in rest)), live[a:b] - p * step,
				[c - a for c in cuts[p:q + 1]], min(q * step, n_tiles) - p * step,
				-(-(min(q * span, length) - p * span) // size), size, begin))
		chroms.append((n_pages, -(-length // (size * FACTOR)), tasks))

	levels = [[] for _ in range(LEVELS)]
	for n_pages, n_bins, tasks in chroms:
		sums = numpy.zeros((n_tracks, n_bins))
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
	# The coarsest first: a request of the head brings some of it too.
	return [page or b'' for level in reversed(levels) for page in level]


def _pages(reader, begin, n_jobs):
	"""(the bases per bin of level 0, each group's pages)."""

	# Each group's runs and chunks are read here, before the threads ask.
	for g in range(len(reader._groups)):
		reader._group_index(g)
	n_bytes = sum(int(runs['bytes'].sum()) for runs in reader._runs)
	n_bins = sum(reader.chrom_sizes.values()) / 1024 * len(reader.tracks)
	size = next(size for least, size in BINS if n_bytes >= least * n_bins)
	size = min(size, max(_MAX_PAGE_TILES * reader.tile // PAGE_BINS, BINS[0][1]))
	fd = _open_read(reader.path)
	try:
		with ThreadPoolExecutor(n_jobs) as pool:
			return size, [_group_pages(reader, fd, g, size, begin, pool) for g in
				range(len(reader._groups))]
	finally:
		os.close(fd)


def _directories(groups):
	return [zlib.compress(_planes([len(page) for page in pages]), 9) for pages in
		groups]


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
		print("{}: a view index of {:.2f} MB, for {} track(s) in bins of {:,} bases."
			.format(target, n_bytes / 1e6, len(reader.tracks), size),
			file=sys.stderr)


def _write_beside(path, n_jobs, verbose):
	"""Write one file's index beside it; the message of what stops it, or
	None, so that the files after it are still written."""

	try:
		_write_view_index(path, n_jobs=n_jobs, verbose=verbose)
	except (ValueError, TypeError, OSError) as e:
		return str(e)


def _message(path, task):
	"""What `_write_beside` returns in another process, or a message where the
	system killed one, which stops the files not yet written."""

	try:
		return task.result()
	except BrokenProcessPool:
		return ("{} has no new index: a process was killed, as when memory runs "
			"out; a smaller -p takes less.".format(path))


def _write_all(paths, n_jobs, verbose):
	"""Write the index of each file beside it, several files at a time on
	processes of their own; the messages of those that failed."""

	n_jobs = _check_n_jobs(n_jobs)
	# A process of a few threads indexes files as fast as as many processes, in
	# a fraction of the memory.
	processes = min(max(n_jobs // _FILE_THREADS, 1), len(paths))
	if processes == 1:
		found = [_write_beside(path, n_jobs, verbose) for path in paths]
	else:
		with ProcessPoolExecutor(processes) as pool:
			tasks = [pool.submit(_write_beside, path, n_jobs // processes + (k <
				n_jobs % processes), verbose) for k, path in enumerate(paths)]
			found = [_message(path, task) for path, task in zip(paths, tasks)]
	return [message for message in found if message is not None]


def _parser(prog):
	parser = argparse.ArgumentParser(prog=prog, description="Write the view "
		"index of figwig files in position order, with which a viewer that reads "
		"by ranges, as over HTTP, finds a region's chunks and its sums over bins "
		"in a few small reads. It is a small file beside each figwig file, at its "
		"path with .fwi after it, and the figwig file is only read. With -o it is "
		"inside a copy of the figwig file, and figwig reads the same values from "
		"it.")
	parser.add_argument('figwig', nargs='+', help="The figwig files to read, "
		"several of them at a time with -p.")
	parser.add_argument('-o', '--output', help="A figwig file to write with the "
		"index inside it, from one input. It may be the input itself.")
	parser.add_argument('-p', '--parallel', default=1, type=int, help="The "
		"number of cores to use. Default is 1.")
	parser.add_argument('-f', '--force', action='store_true', help="Write "
		"over .fwi files, or over a file at -o other than the input itself, which "
		"are refused without it.")
	parser.add_argument('-v', '--verbose', action='store_true', help="Print the "
		"index's size to stderr.")
	return parser


def main(argv=None, prog='figwig view-index'):
	args = _parser(prog).parse_args(argv)
	for path in args.figwig:
		if not os.path.isfile(path):
			raise SystemExit("{}: {} is not a file.".format(prog, path))
	if args.output is not None and len(args.figwig) > 1:
		raise SystemExit("{}: -o writes the copy of one figwig file, and there are "
			"{}.".format(prog, len(args.figwig)))

	try:
		if not args.force:
			for target in [args.output] if args.output is not None else [path +
					SUFFIX for path in args.figwig]:
				_refuse_existing(target, '-f', besides=() if args.output is None else
					args.figwig)
		if args.output is not None:
			_write_view_index(args.figwig[0], args.output, n_jobs=args.parallel,
				verbose=args.verbose)
			return
		paths = list(dict.fromkeys(args.figwig))
		failed = _write_all(paths, args.parallel, args.verbose)
	except (ValueError, TypeError, OSError) as e:
		raise _exit(prog, e)
	if failed:
		if len(paths) > 1:
			failed.append("{} of {} files have no new index.".format(len(failed),
				len(paths)))
		raise _exit(prog, '\n'.join(failed))
