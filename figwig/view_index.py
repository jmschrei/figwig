# view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The `figwig view-index` command: a file beside a figwig file, for viewers
that draw one region at a time and read a file by ranges, as over HTTP.

A group's index is one compressed stream over the genome, so a reader
inflates most of it to find one chunk, and nothing in the file is finer than
a tile and coarser than a base. The view index is a head, which one request
of its first bytes brings, and pages that each hold what a viewer needs of
one stretch of a chromosome: where its chunks are, and what the tracks hold
in bins. The figwig file is only read, and nothing in it says that it has an
index. The layout is docs/view_index.rst, apart from that of figwig files.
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

from ._tables import _exit
from ._tables import _refuse_existing
from ._view_kernels import LARGEST
from ._view_kernels import MISSING
from ._view_kernels import N_KEPT
from ._view_kernels import NONZERO
from ._view_kernels import SMALLEST
from ._view_kernels import SUM
from ._view_kernels import _keep_chunks
from .bam2bw import _cores
from .bigwig import _check_n_jobs
from .figwig import _HEADER
from .figwig import _load_batch
from .figwig import _open_read
from .figwig import FigWigReader
from .writer import _temporary_path


VERSION = 1
MAGIC = b'FWINDEX\0'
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
_PAGE_LEVEL = 6      # level 9 took 2 to 6 times as long to save up to 2%
_FILE_THREADS = 4    # threads of a process when several files are read at once
# Of each element code of a chunk, an array of its type; code 7 stores none.
_LIKE = [numpy.empty(0, dtype=dtype) for dtype in ('u1', 'u2', 'u4', 'i1', 'i2',
	'i4', 'f4', 'u1', 'f8')]

# The head's fixed fields, which the file's header follows, a group's entry
# and a page's counts, in the order of docs/view_index.rst.
HEAD = Struct('<8sHHIIIQIIIIIIII')
GROUP = Struct('<QQQIIII')
PAGE = Struct('<IIIIII')
# The bits of a page's `fields`: what it holds that others leave out.
MINIMA, COUNTS = 1, 2


def _codes(values):
	"""`values` as the upper 16 bits of their float32s, rounded to nearest."""

	largest = numpy.finfo('f4').max
	bits = numpy.clip(values, -largest, largest).astype('<f4').view('<u4')
	codes = (bits >> 16) + (bits >> 15 & 1)
	# Rounding may not carry the largest values into infinity.
	return (codes - ((codes & 0x7fff) == 0x7f80)).astype('<u2')


def _planes(values):
	"""`values` as u4, the lowest byte of every one, then the next byte of
	each, and so on: like bytes deflate best."""

	return numpy.asarray(values, dtype='<u4').view('u1').reshape(-1, 4).T.tobytes()


def _drawn(kept):
	"""The codes of the SUM, LARGEST and SMALLEST of `kept`, as `_bins` returns
	it. A bin of NaN alone, whose infinities say so there, has 0 here."""

	values = kept[:MISSING].copy()
	values[LARGEST:][numpy.isinf(values[LARGEST:])] = 0
	return _codes(values)


def _page(codes, missing, widths, kinds=(), sizes=(), offsets=()):
	"""A page: the `_drawn` codes of its bins of widths[b] bases and their
	missing bases, the kind byte of each of its tiles and the bytes and offsets
	of the chunks of those that are not 0, compressed, then the CRC-32 of the
	compressed bytes. Chunks that lie back to back share one run. The minima are
	there where one is below 0 and the counts where a base is NaN."""

	firsts = numpy.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1]) + 1 if \
		len(sizes) > 0 else numpy.zeros(0, dtype=numpy.int64)
	if len(sizes) > 0:
		firsts = numpy.concatenate([[0], firsts])
	# A code's highest bit is its sign, and 0x8000 is -0.0.
	fields = MINIMA * bool(codes[SMALLEST].max() > 0x8000) | COUNTS * bool(
		missing.any())
	body = [PAGE.pack(len(kinds), len(widths), len(firsts), len(sizes), fields,
		0), numpy.asarray(offsets, dtype='<u8')[firsts].tobytes(), firsts.astype(
		'<u4').tobytes(), codes[:SMALLEST + bool(fields & MINIMA)].tobytes(), bytes(
		kinds), _planes(sizes)]
	if fields & COUNTS:
		body.append(_planes(widths - missing))
	stream = zlib.compress(b''.join(body), _PAGE_LEVEL)
	return stream + zlib.crc32(stream).to_bytes(4, 'little')


def _coarser(kept):
	"""What each FACTOR bins hold together, from `kept` as `_bins` returns it."""

	first = numpy.arange(0, kept.shape[2], FACTOR)
	return numpy.stack([fold.reduceat(kept[k], first, axis=1) for k, fold in ((SUM,
		numpy.add), (LARGEST, numpy.maximum), (SMALLEST, numpy.minimum), (MISSING,
		numpy.add))])


def _widths(length, size):
	"""The bases of each bin of `size` bases of a stretch of `length`."""

	widths = numpy.full(-(-length // size), size, dtype=numpy.int64)
	widths[-1] += length - size * len(widths)
	return widths


def _bins(reader, fd, n_tracks, chunks, widths, size):
	"""What the chunks hold in each bin of `size` bases, of which widths[b]
	are the chromosome's, as (4, tracks, bins): the SUM, LARGEST and SMALLEST of
	the values that are not NaN and the MISSING bases, those that are. A bin of
	NaN alone has infinities for its largest and smallest. `chunks` holds the
	chunks' (first bases, kinds, sizes, raws, offsets, crcs)."""

	firsts, kinds, sizes, raws, offsets, crcs = chunks
	# A chromosome's last tile runs on past its last bin.
	out = numpy.zeros((n_tracks, len(widths) + max(reader.tile // size, 1),
		N_KEPT))
	out[:, :, LARGEST], out[:, :, SMALLEST] = -numpy.inf, numpy.inf
	ends = numpy.cumsum(raws)
	a = 0
	while a < len(raws):
		b = max(a + 1, int(numpy.searchsorted(ends, ends[a] - raws[a] +
			_BATCH_BYTES, side='right')))
		data, positions, lengths = _load_batch(reader, fd, offsets[a:b], sizes[a:b],
			kinds[a:b], int(raws[a:b].sum()), crcs[a:b])
		for code in numpy.unique(kinds[a:b] >> 3 & 15).tolist():
			if code >= len(_LIKE) or _keep_chunks(_LIKE[code], code, reader.tile,
					data, positions, lengths, kinds[a:b], firsts[a:b], int(widths.sum()),
					n_tracks, size.bit_length() - 1, out) >= 0:
				raise ValueError("{} holds a corrupt chunk.".format(reader.path))
		a = b
	kept = numpy.moveaxis(out[:, :len(widths)], 2, 0)
	# The bases that no chunk stores are 0.
	zeros = kept[NONZERO] < widths
	numpy.maximum(kept[LARGEST], 0, out=kept[LARGEST], where=zeros)
	numpy.minimum(kept[SMALLEST], 0, out=kept[SMALLEST], where=zeros)
	return kept[:NONZERO]


def _fine_pages(reader, fd, n_tracks, chunks, tiles, cuts, n_tiles, length,
	size):
	"""The pages of level 0 of consecutive spans of a chromosome, `length`
	bases together, None for one over no live tile, and what the bins of level 1
	hold. Page k holds the chunks cuts[k] to cuts[k + 1] - 1, of `tiles` of the
	`n_tiles` tiles."""

	kinds, sizes, _, offsets, _ = chunks
	widths = _widths(length, size)
	kept = _bins(reader, fd, n_tracks, (tiles * reader.tile, *chunks), widths,
		size)
	filled = numpy.zeros(n_tiles, dtype=numpy.uint8)
	filled[tiles] = kinds
	n = size * PAGE_BINS // reader.tile
	codes = _drawn(kept)
	pages = []
	for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
		bins = slice(k * PAGE_BINS, (k + 1) * PAGE_BINS)
		pages.append(_page(codes[:, :, bins], kept[MISSING][:, bins], widths[bins],
			filled[k * n:(k + 1) * n], sizes[a:b], offsets[a:b]) if b > a else None)
	return pages, _coarser(kept)


def _group_pages(reader, fd, g, size, pool):
	"""Group g's pages for bins of `size` bases, from the coarsest level to the
	finest and by chromosome within a level, with b'' for a page over no live
	tile."""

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
				min(q * span, length) - p * span, size))
		chroms.append((length, n_pages, tasks))

	levels = [[] for _ in range(LEVELS)]
	for length, n_pages, tasks in chroms:
		width = size * FACTOR
		kept = numpy.zeros((NONZERO, n_tracks, -(-length // width)))
		pages = [None] * n_pages
		for i, task in enumerate(tasks):
			if task is not None:
				p, at = i * _TASK_PAGES, i * _TASK_PAGES * PAGE_BINS // FACTOR
				found, coarse = task.result()
				pages[p:p + len(found)] = found
				kept[:, :, at:at + coarse.shape[2]] = coarse
		levels[0] += pages
		for k in range(1, LEVELS):
			if k > 1:
				kept, width = _coarser(kept), width * FACTOR
			widths, codes = _widths(length, width), _drawn(kept)
			n = FACTOR ** k
			for p in range(-(-n_pages // n)):
				bins = slice(p * PAGE_BINS, (p + 1) * PAGE_BINS)
				levels[k].append(_page(codes[:, :, bins], kept[MISSING][:, bins],
					widths[bins]) if any(pages[p * n:(p + 1) * n]) else None)
	# The coarsest first: a request of the head brings some of it too.
	return [page or b'' for level in reversed(levels) for page in level]


def _pages(reader, n_jobs):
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
			return size, [_group_pages(reader, fd, g, size, pool) for g in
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


def _head(reader, size, groups, directories):
	"""The head's bytes, for the pages and directories of each group."""

	header, chroms = reader._identity[2], _chroms(reader)
	len_head = HEAD.size + len(header) + GROUP.size * len(groups) + len(chroms)
	directory_at = len_head
	at = len_head + sum(len(d) for d in directories)
	entries = b''
	for group, pages, directory in zip(reader._groups, groups, directories):
		n_bytes = sum(len(page) for page in pages)
		entries += GROUP.pack(directory_at, at, n_bytes, len(directory),
			zlib.crc32(directory), len(pages), len(group))
		directory_at += len(directory)
		at += n_bytes
	fields = [MAGIC, VERSION, HEAD.size, 0, len_head, LEVELS, at, size, PAGE_BINS,
		FACTOR, reader.tile, reader._codec, len(groups), len(reader.chrom_sizes),
		len(chroms)]
	rest = header + entries + chroms
	fields[3] = zlib.crc32(HEAD.pack(*fields) + rest)
	return HEAD.pack(*fields) + rest


def _write_view_index(path, n_jobs=1, verbose=False):
	"""Write the view index of the figwig file `path` at `path` with '.fwi'
	after it."""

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

	size, groups = _pages(reader, n_jobs)
	directories = _directories(groups)
	head = _head(reader, size, groups, directories)
	target = os.fspath(path) + SUFFIX
	partial = _temporary_path(target)
	try:
		with open(partial, 'wb') as file:
			file.write(head)
			file.writelines(directories)
			for pages in groups:
				file.writelines(pages)
		with open(path, 'rb') as source:
			if source.read(_HEADER.itemsize) != reader._identity[2]:
				raise ValueError("{} was rewritten while it was read.".format(path))
		os.replace(partial, os.path.realpath(target))
	except BaseException:
		os.remove(partial)
		raise
	if verbose:
		print("{}: a view index of {:.2f} MB, for {} track(s) in bins of {:,} bases."
			.format(target, os.path.getsize(target) / 1e6, len(reader.tracks), size),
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
		"by ranges, as over HTTP, finds a region's chunks and its sums and largest "
		"values over bins in a few small reads. It is a small file beside each "
		"figwig file, at its path with .fwi after it. The figwig file is only "
		"read, and stays as it is.")
	parser.add_argument('figwig', nargs='+', help="The figwig files to read, "
		"several of them at a time with -p.")
	parser.add_argument('-p', '--parallel', default=1, type=int, help="The "
		"number of cores to use, or a negative number to count back from the "
		"number of CPUs: -1 is all of them. Default is 1.")
	parser.add_argument('--force', action='store_true', help="Write "
		"over .fwi files, which are refused without it.")
	parser.add_argument('-v', '--verbose', action='store_true', help="Print the "
		"index's size to stderr.")
	return parser


def main(argv=None, prog='figwig view-index'):
	args = _parser(prog).parse_args(argv)
	for path in args.figwig:
		if not os.path.isfile(path):
			raise SystemExit("{}: {} is not a file.".format(prog, path))

	try:
		if not args.force:
			for path in args.figwig:
				_refuse_existing(path + SUFFIX, '--force')
		paths = list(dict.fromkeys(args.figwig))
		failed = _write_all(paths, _cores(args.parallel) if args.parallel < 0 else
			args.parallel, args.verbose)
	except (ValueError, TypeError, OSError) as e:
		raise _exit(prog, e)
	if failed:
		if len(paths) > 1:
			failed.append("{} of {} files have no new index.".format(len(failed),
				len(paths)))
		raise _exit(prog, '\n'.join(failed))
