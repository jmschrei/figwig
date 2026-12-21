# _stream.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Fragments files of `figwig bam2fw` counted a chromosome at a time.

The whole-file reader in bam2bw.py keeps a key per recorded position of
every file until it ends, 8 bytes each, and sorts them, so that its memory
grows with the number of fragments: about 47 bytes per fragment at the peak
for fragments with both ends counted. Here the keys of each block are added
to the chromosome they are on. A chromosome with few of them keeps the keys
and sorts them when the file leaves it, as the whole-file reader does; one
with more than a key per `_SPARSE_BASES` bases turns them into a dense array
of counts and adds the rest to it. When the file moves on to another
chromosome, its counts are written to the figwig file and dropped. The memory
is a block of keys per thread and, for the largest chromosome, at most one
array of counts or a key per `_SPARSE_BASES` bases, whatever the number of
fragments, and the reading does not wait on a sort.

It needs the lines of each chromosome to come together, in any order of
position within them: a file sorted by chromosome and start is one such
file. The figwig writer does not always give back a file whose group was
written with its chromosomes out of the order of the sizes (chrB, chrA, chrC
under sizes of chrA, chrB, chrC is one that does not), so each chromosome
goes to it directly only while the file's come in the order of the sizes.
At the first that does not, the files are read again with each chromosome
kept in a temporary file, in TMPDIR, until its file ends, and written then in
the order of the sizes. A chromosome that comes back after the file has left
it, a line that only the per-line loop reads, or any error raises, and the
caller reads the files as before, with nothing written.
"""

import os
import shutil
import tempfile

import numpy

from .bam2bw import _IV_KEY_OFFSET
from .bam2bw import _IV_KEY_SHIFT
from .bam2bw import _IV_KEY_STEP
from .bam2bw import _NotBlockGzip
from .bam2bw import _interval_setup
from .bam2bw import _iter_blocks
from .bam2bw import _iter_units
from .bam2bw import _jit
from .bam2bw import _plan
from .bam2bw import _tqdm

_FRAGMENT_EXTENSIONS = ('.tsv', '.tsv.gz', '.bed', '.bed.gz')

# The bases of a chromosome's counts written at a time: a multiple of every
# tile, so that a call never ends in the middle of one.
_SLICE = 1 << 24

# A chromosome with more keys than its bases divided by this is counted in
# a dense array of its bases, and otherwise by sorting its keys: an array of
# a chromosome's bases costs more to make and to scan than a few keys cost to
# sort.
_SPARSE_BASES = 32

# The counts of a chromosome are 32-bit until the keys given to it could
# overflow that.
_LIMIT = (1 << 32) - 1


class _NotSorted(Exception):
	"""A chromosome came back after the file had left it."""


class _NotInOrder(Exception):
	"""A chromosome came after one that is later in the sizes."""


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


def _run_end(keys, i, slot):
	"""The index of the first key from keys[i:] that is not on `slot`."""

	n = len(keys)
	while i < n and (keys[i] >> _IV_KEY_SHIFT) == slot:
		i += 1

	return i


_compiled = []


def _kernels():
	"""_count_run and _run_end compiled with numba."""

	if not _compiled:
		_compiled.extend([_jit(_count_run), _jit(_run_end)])

	return _compiled


def _count_sorted(parts, size):
	"""The distinct positions of the keys in `parts`, all on one chromosome of
	`size` bases, that are inside it, with how often each occurs, and the
	number of keys outside it."""

	keys = numpy.concatenate(parts) if len(parts) > 1 else parts[0]
	keys.sort()
	first = numpy.empty(len(keys), dtype=bool)
	first[0] = True
	numpy.not_equal(keys[1:], keys[:-1], out=first[1:])
	starts = numpy.flatnonzero(first)
	del first

	counts = numpy.diff(starts, append=len(keys))
	positions = keys[starts]
	positions &= _IV_KEY_STEP - 1
	positions -= _IV_KEY_OFFSET
	lo, hi = numpy.searchsorted(positions, [0, size])
	lost = int(counts[:lo].sum()) + int(counts[hi:].sum())
	return positions[lo:hi], counts[lo:hi], lost


def _iter_keys(filename, scan, table, mode, args, bar, threads, missing):
	"""The key arrays of a tsv/bed file in file order, as `_read_intervals`
	scans them: on `threads` threads where the file is BGZF, and on this one
	otherwise."""

	compressed = filename[-4:] not in ('.tsv', '.bed')
	if threads > 1:
		units = _iter_units(filename, compressed, scan, table, mode, args, bar,
			threads, missing)
		try:
			first = next(units)
		except StopIteration:
			return
		except _NotBlockGzip:
			units = None

		if units is not None:
			yield first
			yield from units
			return

	if compressed:
		from isal import igzip
		handle = igzip.open(filename, "rb")
	else:
		handle = open(filename, "rb")

	with handle:
		yield from _iter_blocks(handle, scan, table, mode, args, bar, missing)


def count_chromosomes(filename, args, chroms, sizes, idx, name, threads, emit):
	"""Count the positions a tsv/bed file records, as `_read_intervals`
	does, and call `emit(chrom, dense, positions, values)` with each
	chromosome's counts when the file leaves it, as either `dense`, an array
	of one count per base, or the `positions` of the bases with a count and
	their `values`, the other two being None; the arrays are not used again.
	Returns (missing, lost): the names not in `chroms` in the order they
	were first encountered, and for each chromosome the positions that fell
	outside its size.

	Raises _NotSorted when a chromosome comes back, _UnsupportedIntervals
	when the file needs the per-line loop, and what reading it raises."""

	scan, table, mode = _interval_setup(args, chroms)
	count, run_end = _kernels()
	missing = []
	lost = {}
	done = set()
	bar = _tqdm(args.verbose)(disable=not args.verbose, position=idx, desc=name)
	slot, dense, counted, parts = -1, None, 0, []

	def leave():
		# The counts of the chromosome the file has left.
		if dense is not None:
			emit(chroms[slot], dense, None, None)
		elif len(parts) > 0:
			positions, values, out = _count_sorted(parts, sizes[slot])
			if out > 0:
				lost[chroms[slot]] = lost.get(chroms[slot], 0) + out
			emit(chroms[slot], None, positions, values)

	try:
		for keys in _iter_keys(filename, scan, table, mode, args, bar, threads,
				missing):
			i = 0
			while i < len(keys):
				here = int(keys[i]) >> _IV_KEY_SHIFT
				if here != slot:
					leave()
					if here in done:
						raise _NotSorted(chroms[here])
					done.add(here)
					slot, dense, counted, parts = here, None, 0, []

				size = sizes[slot]
				if dense is None:
					# Keys wait, copied since the reader reuses its buffer,
					# until there are too many for a sort to be cheap.
					j = len(keys)
					if int(keys[-1]) >> _IV_KEY_SHIFT != slot:
						j = run_end(keys, i, slot)
					parts.append(keys[i:j].copy())
					counted += j - i
					i = j
					if counted * _SPARSE_BASES > size:
						dense = numpy.zeros(size, dtype=numpy.uint64 if counted > _LIMIT
							else numpy.uint32)
						for part in parts:
							_, out = count(part, 0, slot, dense, size)
							if out > 0:
								lost[chroms[slot]] = lost.get(chroms[slot], 0) + out
						parts = []
					continue

				if counted + len(keys) > _LIMIT and dense.dtype != numpy.uint64:
					dense = dense.astype(numpy.uint64)
				i, out = count(keys, i, slot, dense, size)
				counted += len(keys)
				if out > 0:
					lost[chroms[slot]] = lost.get(chroms[slot], 0) + out

		leave()
	except BaseException:
		bar.leave = False
		bar.close()
		raise

	bar.close()
	return list(dict.fromkeys(missing)), lost


def usable(args, cores):
	"""Whether `args` is a run `bam2fw_counts` reads: fragments or reads of
	BED/tsv files, counted at their ends, with the counts of each file
	needing no total, and every file read in this process."""

	if args.coverage or args.read_depth or args.mate_pairs:
		return False
	if not all(name.endswith(_FRAGMENT_EXTENSIONS) for name in args.filename):
		return False

	threaded, pooled, _, _ = _plan(args, cores)
	return len(pooled) == 0


def _write_counts(writer, track, chrom, counts, positions, values,
		scale_factor):
	"""Write a chromosome's counts into one track: `counts`, one per base,
	`_SLICE` bases at a time as the entries of the bases that are not zero,
	or the `values` at `positions`."""

	if counts is None:
		values = values.astype(numpy.float64)
		values *= scale_factor
		writer.write_sparse(chrom, positions, track, values)
		return

	for a in range(0, len(counts), _SLICE):
		piece = counts[a:a + _SLICE]
		positions = numpy.flatnonzero(piece)
		if len(positions) == 0:
			continue

		values = piece[positions].astype(numpy.float64)
		values *= scale_factor
		positions += a
		writer.write_sparse(chrom, positions, track, values)


def _spill(directory, k, chrom_index, counts, positions, values):
	"""Keep one chromosome's counts in a file of `directory` for file `k`."""

	stem = os.path.join(directory, "{}.{}".format(k, chrom_index))
	if counts is not None:
		numpy.save(stem + ".dense.npy", counts)
	else:
		numpy.save(stem + ".positions.npy", positions)
		numpy.save(stem + ".values.npy", values)


def _unspill(directory, k, chrom_index):
	"""The (counts, positions, values) `_spill` kept, or None."""

	stem = os.path.join(directory, "{}.{}".format(k, chrom_index))
	if os.path.exists(stem + ".dense.npy"):
		return numpy.load(stem + ".dense.npy", mmap_mode="r"), None, None
	if os.path.exists(stem + ".positions.npy"):
		return None, numpy.load(stem + ".positions.npy"), numpy.load(
			stem + ".values.npy")


def _write_file(args, chrom_sizes, cores, tracks, groups, spill):
	"""Write the figwig file, with each file's chromosomes kept until it
	ends when `spill`, and returns (lost, missing); raises _NotInOrder when
	not `spill` and a file's chromosomes are not in the order of the sizes."""

	from .figwig import FigWigWriter

	chroms = [chrom for chrom, _ in chrom_sizes]
	index = {chrom: k for k, chrom in enumerate(chroms)}
	sizes = [size for _, size in chrom_sizes]
	per_file = len(groups) // len(args.filename)
	lost, missing = {}, []
	directory = tempfile.mkdtemp(prefix="figwig-bam2fw-") if spill else None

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

				def emit(chrom, counts, positions, values):
					if spill:
						_spill(directory, k, index[chrom], counts, positions, values)
						return
					if index[chrom] < last[0]:
						raise _NotInOrder(chrom)
					last[0] = index[chrom]
					_write_counts(writer, track, chrom, counts, positions, values,
						args.scale_factor)

				file_missing, file_lost = count_chromosomes(filename, args, chroms,
					sizes, k, filename.split("/")[-1], cores, emit)
				missing.append(file_missing)
				for chrom, n in file_lost.items():
					lost[chrom] = lost.get(chrom, 0) + n

				if spill:
					for chrom in chroms:
						kept = _unspill(directory, k, index[chrom])
						if kept is not None:
							_write_counts(writer, track, chrom, *kept, args.scale_factor)
							for name in os.listdir(directory):
								if name.startswith("{}.{}.".format(k, index[chrom])):
									os.remove(os.path.join(directory, name))
	finally:
		if directory is not None:
			shutil.rmtree(directory, ignore_errors=True)

	return lost, missing


def bam2fw_counts(args, chrom_sizes, cores, tracks, groups):
	"""`figwig bam2fw` of BED/tsv files through `count_chromosomes`: True
	once the figwig file is written, and False, with nothing written, when
	the files are not ones it takes or a file is not grouped by chromosome."""

	if not usable(args, cores):
		return False

	chroms = [chrom for chrom, _ in chrom_sizes]
	if len(set(chroms)) != len(chroms):
		return False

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
		except Exception as e:
			# Anything this raises that the per-line reader would raise too is
			# raised again there, with its message.
			if args.verbose:
				print("figwig bam2fw: reading the files chromosome by chromosome "
					"failed ({}); counting them as a whole instead.".format(
					type(e).__name__))
			return False

	if result is None:
		return False

	lost, missing = result
	if args.verbose:
		for file_missing in missing:
			for chrom in file_missing:
				print("{} encountered in input but not in FASTA/chrom sizes.".format(
					chrom))
		print("\n" * len(args.filename))
	if len(lost) > 0:
		print("{} entries fell outside the provided chromosome sizes and were "
			"discarded ({}).".format(sum(lost.values()), ", ".join(
			"{}: {}".format(chrom, count) for chrom, count in lost.items())))

	return True
