# _stream.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Fragments files of `figwig bam2fw` counted a chromosome at a time.

The whole-file reader in bam2bw.py keeps a key per recorded position of
every file until it ends, 8 bytes each, and sorts them, so that its memory
grows with the number of fragments: about 47 bytes per fragment at the peak
on 8 threads for fragments with both ends counted. Here the keys of each block are added
to the chromosome they are on. A chromosome with few of them keeps the keys
and sorts them when the file leaves it, as the whole-file reader does; one
with more than a key per `_SPARSE_BASES` bases turns them into a dense array
of counts and adds the rest to it. When the file moves on to another
chromosome, its counts are written to the figwig file and dropped, on a thread
of their own when there is more than one core, while the next chromosome is
read. The memory is a block of keys per thread and, for each of the two largest
chromosomes, at most one array of counts or a key per `_SPARSE_BASES` bases,
whatever the number of fragments; while a chromosome is written, its slices
waiting on the threads, or with --coverage its runs, are held too.

With --coverage the keys are the events where a fragment starts and ends, and
the dense array holds, for each base and the one past the last, twice the
change in depth there, plus 1 when any event is there: the runs are cut at
every event, as `_coverage_runs` cuts them, also where the depth does not
change. An event outside the chromosome goes to its nearer end.

It needs the lines of each chromosome to come together, in any order of
position within them: a file sorted by chromosome and start is one such
file. The chromosomes of a BGZF or uncompressed file are read in the order of
the sizes, whatever the file's (see `_order`). The figwig writer does not always give back a file whose group was
written with its chromosomes out of the order of the sizes (chrB, chrA, chrC
under sizes of chrA, chrB, chrC is one that does not), so each chromosome
goes to it directly only while the file's come in the order of the sizes.
At the first that does not, the files are read again with each chromosome
kept in a temporary file, in TMPDIR, until its file ends, and written then in
the order of the sizes. A chromosome that comes back after the file has left
it, a line that only the per-line loop reads, or any error raises, and the
caller reads the files as before, with nothing written.
"""

import collections
import importlib.util
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy

from ._tables import _is_full
from .bam2bw import _IV_KEY_OFFSET
from .bam2bw import _IV_KEY_SHIFT
from .bam2bw import _IV_KEY_STEP
from .bam2bw import _NotBlockGzip
from .bam2bw import _interval_setup
from .bam2bw import _iter_blocks
from .bam2bw import _iter_units
from .bam2bw import _jit
from .bam2bw import _left_out
from .bam2bw import _losses
from .bam2bw import _plan
from .bam2bw import _tally
from .bam2bw import _tqdm
from ._order import plan
from ._order import units as _reordered_units

_FRAGMENT_EXTENSIONS = ('.tsv', '.tsv.gz', '.bed', '.bed.gz')

# The bases of a chromosome's counts written at a time: a multiple of every
# tile, so that a call never ends in the middle of one. Each is extracted by
# one thread.
_SLICE = 1 << 22

# A chromosome with more keys than its bases divided by this is counted in
# a dense array of its bases, and otherwise by sorting its keys: an array of
# a chromosome's bases costs more to make and to scan than a few keys cost to
# sort. With one core it is a quarter of this, since a sort then costs as
# much as scanning the array, which more cores do in parts.
_SPARSE_BASES = 8

# The counts of a chromosome are 32-bit until the keys given to it could
# overflow that.
_LIMIT = (1 << 32) - 1
# And of coverage events, each of which changes an entry by 2.
_EVENT_LIMIT = (1 << 30) - 1
# Sizes with more sequences than this are read as a whole: writing tens of
# thousands of scaffolds one at a time takes about twice as long.
_MOST_CHROMS = 5000


class _NotSorted(Exception):
	"""A chromosome came back after the file had left it."""


class _NotInOrder(Exception):
	"""A chromosome came after one that is later in the sizes."""


class _NothingKept(ValueError):
	"""No line of a file is on a chromosome of the sizes."""


def _count_run(keys, i, slot, dense, size):
	"""Add the keys from keys[i:] that are on chromosome `slot` to `dense`,
	until the first key of another one, and count those that fall outside
	the `size` bases of the chromosome. Returns the index the run ends at
	and the number of keys outside."""

	n = len(keys)
	lost = 0
	mask = _IV_KEY_STEP - 1
	while i < n:
		key = keys[i]
		if (key >> _IV_KEY_SHIFT) != slot:
			break

		position = (key & mask) - _IV_KEY_OFFSET
		if position >= 0 and position < size:
			dense[position] += 1
		else:
			lost += 1
		i += 1

	return i, lost


def _count_events(keys, i, slot, dense, size):
	"""`_count_run` for coverage events, into `dense` of `size` + 1 entries.
	Returns the index the run ends at and the bases of coverage that fall
	outside the chromosome among these events, which can be negative."""

	n = len(keys)
	lost = 0
	mask = _IV_KEY_STEP - 1
	while i < n:
		key = keys[i]
		if (key >> _IV_KEY_SHIFT) != slot:
			break

		event = (key & mask) - _IV_KEY_OFFSET
		position = event >> 2
		inside = min(max(position, 0), size)
		if event & 2:
			dense[inside] = (dense[inside] - 2) | 1
			lost += position - inside
		else:
			dense[inside] = (dense[inside] + 2) | 1
			lost -= position - inside
		i += 1

	return i, lost


def _fill_runs(dense, starts, ends, values):
	"""The runs of nonzero depth between the events of `dense`, into `starts`,
	`ends` and `values`, and returns how many there are."""

	n, depth, last = 0, 0, 0
	size = len(dense)
	i = 0
	while i < size:
		end = min(i + 64, size)
		found = 0
		for j in range(i, end):
			found |= dense[j]
		if found != 0:
			for j in range(i, end):
				if dense[j] != 0:
					if depth != 0:
						starts[n] = last
						ends[n] = j
						values[n] = depth
						n += 1
					depth += dense[j] >> 1
					last = j
		i = end

	return n


def _run_end(keys, i, slot):
	"""The index of the first key from keys[i:] that is not on `slot`."""

	n = len(keys)
	while i < n and (keys[i] >> _IV_KEY_SHIFT) == slot:
		i += 1

	return i


def _nonzero(counts, a, b):
	"""The number of the bases of counts[a:b] that are not zero."""

	n = 0
	for i in range(a, b):
		n += counts[i] != 0

	return n


def _fill_nonzero(counts, a, b, scale, positions, values):
	"""The bases of counts[a:b] that are not zero and their counts times
	`scale`, into `positions` and `values`, which hold exactly that many."""

	n = 0
	i = a
	while i < b:
		end = min(i + 64, b)
		# Most blocks of a sparse chromosome are all zero, and this test of
		# one is vectorized where the loop that fills is not.
		found = 0
		for j in range(i, end):
			found |= counts[j]
		if found != 0:
			for j in range(i, end):
				if counts[j] != 0:
					positions[n] = j
					values[n] = counts[j] * scale
					n += 1
		i = end


def _distinct(keys):
	"""The number of distinct values in the sorted `keys`, not empty."""

	n = 1
	for i in range(1, len(keys)):
		n += keys[i] != keys[i - 1]

	return n


def _fill_distinct(keys, base, scale, positions, values):
	"""Each distinct value of the sorted `keys` less `base`, and how often it
	occurs times `scale`, into `positions` and `values`."""

	n, start = 0, 0
	for i in range(1, len(keys) + 1):
		if i == len(keys) or keys[i] != keys[start]:
			positions[n] = keys[start] - base
			values[n] = (i - start) * scale
			n += 1
			start = i


_compiled = []


def _kernels():
	"""_count_run, _run_end, _nonzero, _fill_nonzero, _distinct,
	_fill_distinct, _count_events and _fill_runs compiled with numba."""

	if not _compiled:
		_compiled.extend([_jit(func) for func in (_count_run, _run_end,
			_nonzero, _fill_nonzero, _distinct, _fill_distinct, _count_events,
			_fill_runs)])

	return _compiled


def _dense_entries(counts, a, b, scale):
	"""The (positions, values) of the bases of counts[a:b] with a count."""

	_, _, nonzero, fill = _kernels()[:4]
	n = nonzero(counts, a, b)
	positions = numpy.empty(n, dtype=numpy.int64)
	values = numpy.empty(n, dtype=numpy.float64)
	fill(counts, a, b, scale, positions, values)
	return positions, values


def _sorted_entries(keys, base, scale):
	"""The (positions, values) of the sorted `keys`, whose base 0 is `base`."""

	distinct, fill = _kernels()[4:6]
	n = distinct(keys) if len(keys) > 0 else 0
	positions = numpy.empty(n, dtype=numpy.int64)
	values = numpy.empty(n, dtype=numpy.float64)
	if n > 0:
		fill(keys, base, scale, positions, values)
	return positions, values


def _iter_keys(filename, scan, table, mode, args, bar, threads, missing,
		tables, chroms):
	"""The key arrays of a tsv/bed file in file order, as `_read_intervals`
	scans them: on `threads` threads where the file is BGZF, and on this one
	otherwise. The name tables scanned with are added to the list `tables`,
	for their line counts (see bam2bw._tally)."""

	compressed = filename[-4:] not in ('.tsv', '.bed')
	segments = plan(filename, compressed, chroms)
	if segments is not None:
		yield from _iter_units(filename, compressed, scan, table, mode, args, bar,
			threads, missing, tables, lambda handle: _reordered_units(handle,
			compressed, segments))
		return

	# Blocks inflate with libdeflate, which beats the stream reader on one
	# thread too.
	if threads > 1 or (compressed and importlib.util.find_spec('deflate') is
			not None):
		units = _iter_units(filename, compressed, scan, table, mode, args, bar,
			threads, missing, tables)
		try:
			first = next(units)
		except StopIteration:
			return
		except _NotBlockGzip:
			units = None
			# The file is scanned again from its start.
			tables.clear()

		if units is not None:
			yield first
			yield from units
			return

	if compressed:
		from isal import igzip
		handle = igzip.open(filename, "rb")
	else:
		handle = open(filename, "rb")

	tables.append(table)
	with handle:
		yield from _iter_blocks(handle, scan, table, mode, args, bar, missing)


def count_chromosomes(filename, args, chroms, sizes, idx, name, threads, emit):
	"""Count the positions a tsv/bed file records, as `_read_intervals`
	does, and call `emit(chrom, dense, parts)` with each chromosome's counts
	when the file leaves it, as either `dense`, an array of one count per base,
	or `parts`, a list of arrays of its keys, the other being None; neither is
	used again. With --coverage the arrays hold events. Returns (missing, lost,
	lines): the names not in `chroms` in the order they were first encountered;
	for each chromosome, in the order encountered, the positions outside its
	size that were counted into a dense array, or with --coverage the bases;
	and the lines of the file and those on chromosomes not in `chroms`, as
	bam2bw._tally gives them.

	Raises _NotSorted when a chromosome comes back, _UnsupportedIntervals
	when the file needs the per-line loop, and what reading it raises."""

	scan, table, mode = _interval_setup(args, chroms)
	kernels = _kernels()
	count, run_end = kernels[6 if args.coverage else 0], kernels[1]
	sparse = _SPARSE_BASES if threads > 1 else _SPARSE_BASES // 4
	missing, tables = [], []
	lost = {}
	done = set()
	bar = _tqdm(args.verbose)(disable=not args.verbose, position=idx, desc=name)
	slot, dense, counted, parts = -1, None, 0, []

	def leave():
		# The counts of the chromosome the file has left.
		if dense is not None:
			emit(chroms[slot], dense, None)
		elif len(parts) > 0:
			emit(chroms[slot], None, parts)

	try:
		for keys in _iter_keys(filename, scan, table, mode, args, bar, threads,
				missing, tables, chroms):
			i = 0
			while i < len(keys):
				here = int(keys[i]) >> _IV_KEY_SHIFT
				if here != slot:
					leave()
					if here in done:
						raise _NotSorted(chroms[here])
					done.add(here)
					lost[chroms[here]] = 0
					slot, dense, counted, parts = here, None, 0, []

				size = sizes[slot]
				if dense is None:
					# Keys wait, copied since the reader reuses its buffer,
					# until there are too many for a sort to be cheap.
					j = run_end(keys, i, slot)
					parts.append(keys[i:j].copy())
					counted += j - i
					i = j
					if counted * sparse > size:
						if args.coverage:
							dense = numpy.zeros(size + 1, dtype=numpy.int64 if counted >
								_EVENT_LIMIT else numpy.int32)
						else:
							dense = numpy.zeros(size, dtype=numpy.uint64 if counted >
								_LIMIT else numpy.uint32)
						for part in parts:
							_, out = count(part, 0, slot, dense, size)
							lost[chroms[slot]] += out
						parts = []
					continue

				if args.coverage:
					if (counted + len(keys) > _EVENT_LIMIT and dense.dtype !=
							numpy.int64):
						dense = dense.astype(numpy.int64)
				elif counted + len(keys) > _LIMIT and dense.dtype != numpy.uint64:
					dense = dense.astype(numpy.uint64)
				i, out = count(keys, i, slot, dense, size)
				counted += len(keys)
				lost[chroms[slot]] += out

		leave()
	except BaseException:
		bar.leave = False
		bar.close()
		raise

	bar.close()
	return list(dict.fromkeys(missing)), lost, _tally(tables)


def usable(args, cores):
	"""Whether `args` is a run `bam2fw_counts` reads: fragments or reads of
	BED/tsv files, counted at their ends or as coverage, with the counts of
	each file needing no total, and every file read in this process."""

	if args.read_depth or args.mate_pairs:
		return False
	if not all(name.endswith(_FRAGMENT_EXTENSIONS) for name in args.filename):
		return False

	threaded, pooled, _, _ = _plan(args, cores)
	return len(pooled) == 0


def _write_counts(writer, track, chrom, size, counts, parts, scale_factor,
		pool, threads):
	"""Write a chromosome's counts into one track, `_SLICE` bases at a time:
	from `counts`, one per base, or from `parts`, its keys, which are emptied.
	The slices are extracted on the `threads` threads of `pool`, or on this one
	when it is None, and written in order. Returns the number of keys that
	fell outside the `size` bases of the chromosome."""

	lost = 0
	if counts is None:
		keys = numpy.concatenate(parts) if len(parts) > 1 else parts[0]
		parts.clear()
		keys.sort()
		base = ((int(keys[0]) >> _IV_KEY_SHIFT) << _IV_KEY_SHIFT) + _IV_KEY_OFFSET
		# Sorted keys are few per base, and each slice costs a write, so their
		# slices are longer.
		edges = numpy.arange(0, size, 4 * _SLICE, dtype=numpy.int64)
		bounds = numpy.searchsorted(keys, base + numpy.append(edges, size))
		lost = int(bounds[0]) + len(keys) - int(bounds[-1])
		jobs = [(_sorted_entries, keys[i:j], base, scale_factor)
			for i, j in zip(bounds[:-1], bounds[1:]) if j > i]
	else:
		jobs = [(_dense_entries, counts, a, min(a + _SLICE, size), scale_factor)
			for a in range(0, size, _SLICE)]

	def write(positions, values):
		if len(positions) > 0:
			writer.write_sparse(chrom, positions, track, values)

	if pool is None:
		for job in jobs:
			write(*job[0](*job[1:]))
		return lost

	# No more slices wait than there are threads, so that the entries held do
	# not grow with the chromosome.
	pending = collections.deque()
	for job in jobs:
		pending.append(pool.submit(*job))
		if len(pending) > threads:
			write(*pending.popleft().result())
	while pending:
		write(*pending.popleft().result())

	return lost


def _write_coverage_counts(writer, name, chrom, size, counts, parts,
		scale_factor):
	"""`_write_counts` for --coverage, into the track `name`, from `counts`,
	the events of a dense array, or from `parts`, the event keys. Returns the
	bases of coverage from `parts` that fell outside the chromosome."""

	from .bam2bw import _coverage_runs
	from .bam2fw import _write_runs

	lost = 0
	if counts is None:
		keys = numpy.concatenate(parts) if len(parts) > 1 else parts[0]
		parts.clear()
		keys.sort()
		base = ((int(keys[0]) >> _IV_KEY_SHIFT) << _IV_KEY_SHIFT) + _IV_KEY_OFFSET
		events, number = _sorted_entries(keys, base, 1.0)
		starts, ends, values, lost = _coverage_runs(events,
			number.astype(numpy.int64), size)
	else:
		n = _kernels()[2](counts, 0, len(counts))
		starts = numpy.empty(n, dtype=numpy.int64)
		ends = numpy.empty(n, dtype=numpy.int64)
		values = numpy.empty(n, dtype=numpy.int64)
		n = _kernels()[7](counts, starts, ends, values)
		starts, ends, values = starts[:n], ends[:n], values[:n]

	_write_runs(writer, name, chrom, size, starts, ends, values, scale_factor,
		None)
	return lost


def _spill(directory, k, chrom_index, counts, parts):
	"""Keep one chromosome's counts in a file of `directory` for file `k`."""

	stem = os.path.join(directory, "{}.{}".format(k, chrom_index))
	if counts is not None:
		numpy.save(stem + ".dense.npy", counts)
	else:
		numpy.save(stem + ".keys.npy", numpy.concatenate(parts))


def _unspill(directory, k, chrom_index):
	"""The (counts, parts) `_spill` kept, or None."""

	stem = os.path.join(directory, "{}.{}".format(k, chrom_index))
	if os.path.exists(stem + ".dense.npy"):
		return numpy.load(stem + ".dense.npy", mmap_mode="r"), None
	if os.path.exists(stem + ".keys.npy"):
		return None, [numpy.load(stem + ".keys.npy")]


def _write_file(args, chrom_sizes, cores, tracks, groups, spill):
	"""Write the figwig file, with each file's chromosomes kept until it
	ends when `spill`, and returns (lost, missing, lines), the last two per
	file; raises _NotInOrder when not `spill` and a file's chromosomes are not
	in the order of the sizes, and _NothingKept for a file with no line on
	one of them, with nothing written then."""

	from .figwig import FigWigWriter

	chroms = [chrom for chrom, _ in chrom_sizes]
	index = {chrom: k for k, chrom in enumerate(chroms)}
	sizes = [size for _, size in chrom_sizes]
	per_file = len(groups) // len(args.filename)
	# The whole-file reader's message lists every chromosome with --coverage.
	lost = dict.fromkeys(chroms, 0) if args.coverage else {}
	missing, lines = [], []
	directory = tempfile.mkdtemp(prefix="figwig-bam2fw-") if spill else None

	# With one core everything is on this thread. With more, a chromosome is
	# written on `back` while the next is read, and its slices are extracted on
	# `pool`.
	pool = ThreadPoolExecutor(cores) if cores > 1 else None
	back = ThreadPoolExecutor(1) if cores > 1 else None

	try:
		with FigWigWriter(args.name + '.fw', chrom_sizes, tracks,
				genome=args.genome, tile=args.tile, groups=groups, level=args.level,
				n_jobs=cores, zooms=args.zooms,
				summary_index=args.summary_index) as writer:
			writer._copies = False
			for k, filename in enumerate(args.filename):
				names = [name for names in groups[k * per_file:(k + 1) * per_file]
					for name in names]
				track = writer._select(names)[0][0]
				last = [-1]
				writing = []
				outside = {}

				def write(chrom, counts, parts):
					if args.coverage:
						outside[chrom] = _write_coverage_counts(writer, names[0], chrom,
							sizes[index[chrom]], counts, parts, args.scale_factor)
					else:
						outside[chrom] = _write_counts(writer, track, chrom,
							sizes[index[chrom]], counts, parts, args.scale_factor, pool,
							cores)

				def wait():
					while writing:
						writing.pop().result()

				def emit(chrom, counts, parts):
					if not spill:
						if index[chrom] < last[0]:
							wait()
							raise _NotInOrder(chrom)
						last[0] = index[chrom]

					# One chromosome at most is being written, so that no more
					# than two are held.
					wait()
					if spill:
						_spill(directory, k, index[chrom], counts, parts)
					elif back is None:
						write(chrom, counts, parts)
					else:
						writing.append(back.submit(write, chrom, counts, parts))

				try:
					file_missing, file_lost, file_lines = count_chromosomes(
						filename, args, chroms, sizes, k, filename.split("/")[-1], cores, emit)
					wait()
				finally:
					# Nothing may still be writing when the writer closes.
					if writing:
						writing[0].exception()

				message, refuse = _left_out(filename, args.sizes, chrom_sizes,
					file_lines)
				if refuse:
					raise _NothingKept(message)

				missing.append(file_missing)
				lines.append(file_lines)

				if spill:
					for chrom in chroms:
						kept = _unspill(directory, k, index[chrom])
						if kept is not None:
							write(chrom, *kept)
							del kept
							for suffix in ("dense", "keys"):
								try:
									os.remove(os.path.join(directory, "{}.{}.{}.npy"
										.format(k, index[chrom], suffix)))
								except OSError:
									pass

				# In the order of the sizes, which the message lists them in.
				for chrom in chroms:
					if chrom not in file_lost:
						continue
					n = file_lost[chrom] + outside.get(chrom, 0)
					if n > 0:
						lost[chrom] = lost.get(chrom, 0) + n
	finally:
		if back is not None:
			back.shutdown()
		if pool is not None:
			pool.shutdown()
		if directory is not None:
			shutil.rmtree(directory, ignore_errors=True)

	return lost, missing, lines


def bam2fw_counts(args, chrom_sizes, cores, tracks, groups):
	"""`figwig bam2fw` of BED/tsv files through `count_chromosomes`: once
	the figwig file is written, for each file its lines and those on
	chromosomes not in the sizes, as bam2bw.read_files gives them, and None,
	with nothing written, when the files are not ones it takes or a file is
	not grouped by chromosome. Raises ValueError, with nothing written, for a
	file with no line on a chromosome of the sizes."""

	if not usable(args, cores):
		return None

	chroms = [chrom for chrom, _ in chrom_sizes]
	if len(set(chroms)) != len(chroms) or len(chroms) > _MOST_CHROMS:
		return None

	result = None
	for spill in (False, True):
		try:
			result = _write_file(args, chrom_sizes, cores, tracks, groups, spill)
			break
		except _NotInOrder as e:
			# The writer has removed what it wrote; the files are read
			# again, keeping each chromosome until its file ends.
			if args.verbose:
				print("figwig bam2fw: {} comes after a chromosome that is later in "
					"the sizes; keeping each chromosome until its file ends.".format(
					e))
		except _NothingKept:
			raise
		except Exception as e:
			# Every reader writes the output to the same disk, but only this
			# one spills to a temporary folder.
			if not spill and _is_full(e):
				raise
			# Anything this raises that the per-line reader would raise too is
			# raised again there, with its message.
			if args.verbose:
				print("figwig bam2fw: reading the files chromosome by chromosome "
					"failed ({}); counting them as a whole instead.".format(
					type(e).__name__))
			return None

	if result is None:
		return None

	lost, missing, lines = result
	if args.verbose:
		for file_missing in missing:
			for chrom in file_missing:
				print("{} encountered in input but not in FASTA/chrom sizes.".format(
					chrom))
		print("\n" * len(args.filename))
	lost = _losses(lost)
	if len(lost) > 0:
		print("{} entries fell outside the provided chromosome sizes and were "
			"discarded ({}).".format(sum(lost.values()), ", ".join(
			"{}: {}".format(chrom, count) for chrom, count in lost.items())))

	return lines
