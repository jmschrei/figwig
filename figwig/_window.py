# _window.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""`figwig bam2fw` of position-sorted files, counted in a window that slides
along each chromosome, so that the memory held does not grow with the reads or
with a chromosome's length.

The keys of the BAM reader and of the fragments scanner are counted as they
come into a ring of `_WINDOW` bases per strand. Positions in a sorted file
never fall far behind the ones just read, so the ring's lowest slice is
written to the figwig file once every key of a block is `_MARGIN` bases past
it. Keys ahead of the ring, such as the far end of a spliced read, wait in a
list until it reaches them. A key behind what has been written, or a
chromosome that comes back, raises `_NotSorted`, and the caller counts the
files the other way, with nothing written: the result never depends on the
file having been sorted.

With --coverage the ring holds changes of depth, written as runs
(`_CoverageWindow`). Several large files are each counted into a figwig file
of their own, beside each other, and then copied into the output.
"""

import collections
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait

import numpy

from ._tables import _is_full
from .bam2bw import _jit

# Bases written at a time: a multiple of every tile, so that no call ends
# inside one.
_SLICE = 1 << 20
_WINDOW = 1 << 22
_MARGIN = 1 << 20
# Keys added between checks of how far the file has got.
_STEP = 256
# Entries gathered before a call to the writer.
_BATCH = 1 << 20
# The most keys of a chromosome that no count of the uint32 ring can pass.
_LIMIT = (1 << 32) - 1
# Bytes of input from which several files are counted apart from each other:
# below it, writing and copying the parts costs more than counting at once
# saves.
_APART = 1 << 28


class _NotSorted(Exception):
	"""A position came after its part of the file had been written."""


class _Stopped(_NotSorted):
	"""Another of the files counted beside this one failed."""


def _add_keys(keys, i, ring, bits, far, n_far, lo, size, slot, shift, bias,
		stranded, margin, step, slice_size):
	"""Count keys[i:] into ring, a (strands, window) array holding the bases
	from `lo` of chromosome `slot`, marking each base counted in the bitmap
	`bits`, until the keys end, the next key is of another chromosome, `far`
	is full, or the ring's lowest slice can be written. A key at or past the
	window's end is appended to `far`.

	The keys are taken `step` at a time. Nothing still to come lies far below
	the least position of a full step's keys, in a sorted file, so a slice
	that ends `margin` bases below it is done: the loop then stops before
	counting them, with that limit in `ready`, which is -1 otherwise. A
	shorter step says nothing, since a few keys may all lie far ahead, as one
	read's last block does.

	Returns (i, n_far, lost, behind, high, ready): the next key, the keys in
	`far`, those outside the chromosome (the first strand's in the low 32
	bits), whether one fell before `lo`, the
	highest base counted into the ring, and the limit."""

	width = ring.shape[1]
	mask = width - 1
	low = (1 << shift) - 1
	n = len(keys)
	lost = 0
	high = -1
	while i < n:
		end = min(i + step, n)
		least = size + margin
		for j in range(i, end):
			key = keys[j]
			if ((key >> shift) >> stranded) != slot:
				end = j
				break
			least = min(least, (key & low) - bias)
		if end == i:
			break

		limit = min(least, size) - margin
		if end - i == step and limit >= lo + slice_size:
			return i, n_far, lost, False, high, limit

		while i < end:
			key = keys[i]
			position = (key & low) - bias
			if position < 0 or position >= size:
				# The second strand's from bit 32 up.
				lost += 1 << (32 * ((key >> shift) & stranded))
			elif position < lo:
				return i, n_far, lost, True, high, -1
			elif position < lo + width:
				strand = (key >> shift) & stranded
				at = position & mask
				ring[strand, at] += 1
				bits[strand, at >> 6] |= numpy.uint64(1) << numpy.uint64(at & 63)
				high = max(high, position)
			elif n_far < len(far):
				far[n_far] = key
				n_far += 1
			else:
				return i, n_far, lost, False, high, -1
			i += 1

	return i, n_far, lost, False, high, -1


# The place of the lowest set bit of a word w: the top six bits of
# (w & -w) * _DEBRUIJN index this table.
_DEBRUIJN = 0x03f79d71b4cb0a89
_BIT = numpy.zeros(64, dtype=numpy.int64)
for _i in range(64):
	_BIT[((_DEBRUIJN << _i) & 0xFFFFFFFFFFFFFFFF) >> 58] = _i


def _gather(ring, bits, a, b, base, tile, scale, tracks, place, positions,
		kept, values):
	"""The entries of ring[:, a:b], found by the set bits, into `positions`,
	`kept` (each strand's track number in `tracks`) and `values`, and empties
	them. They come in the writer's own order: tile by tile, and strand by
	strand within one. `tile` is in bases, a multiple of 64. Returns how many
	there are."""

	n = 0
	words = tile >> 6
	for first in range(a >> 6, b >> 6, words):
		for strand in range(ring.shape[0]):
			for k in range(first, min(first + words, b >> 6)):
				word = bits[strand, k]
				if word == 0:
					continue
				bits[strand, k] = 0
				while word != 0:
					low = word & (~word + numpy.uint64(1))
					at = (k << 6) + place[(low * numpy.uint64(_DEBRUIJN)) >>
						numpy.uint64(58)]
					positions[n] = base + at
					kept[n] = tracks[strand]
					values[n] = ring[strand, at] * scale
					ring[strand, at] = 0
					word ^= low
					n += 1

	return n


def _add_events(keys, i, ring, bits, far, n_far, lo, size, slot, shift, bias,
		stranded, margin, step, slice_size):
	"""`_add_keys` for coverage events, 4 * position, plus 2 where a block
	ends: each entry of `ring` holds twice the change in depth at its base,
	plus 1 when any event is there, as `_stream._count_events` keeps them. An
	event outside the chromosome goes to its nearer end, and `lost` is the
	bases of coverage that fall outside."""

	width = ring.shape[1]
	mask = width - 1
	low = (1 << shift) - 1
	n = len(keys)
	lost = 0
	high = -1
	while i < n:
		end = min(i + step, n)
		least = size + margin
		for j in range(i, end):
			key = keys[j]
			if ((key >> shift) >> stranded) != slot:
				end = j
				break
			least = min(least, ((key & low) - bias) >> 2)
		if end == i:
			break

		limit = min(least, size) - margin
		if end - i == step and limit >= lo + slice_size:
			return i, n_far, lost, False, high, limit

		while i < end:
			key = keys[i]
			event = (key & low) - bias
			position = event >> 2
			inside = min(max(position, 0), size)
			if inside < lo:
				return i, n_far, lost, True, high, -1
			elif inside < lo + width:
				strand = (key >> shift) & stranded
				at = inside & mask
				if event & 2:
					ring[strand, at] = (ring[strand, at] - 2) | 1
					lost += position - inside
				else:
					ring[strand, at] = (ring[strand, at] + 2) | 1
					lost -= position - inside
				bits[strand, at >> 6] |= numpy.uint64(1) << numpy.uint64(at & 63)
				high = max(high, inside)
			elif n_far < len(far):
				far[n_far] = key
				n_far += 1
			else:
				return i, n_far, lost, False, high, -1
			i += 1

	return i, n_far, lost, False, high, -1


def _gather_runs(ring, bits, a, b, base, place, depth, last, starts, ends,
		values):
	"""The runs of nonzero depth of one strand's ring[a:b], cut at every
	event and at the slice's end, into `starts`, `ends` and `values`, and
	empties it. `depth` and `last` are the strand's depth and the start of its
	run coming in. Returns (n, depth, last)."""

	n = 0
	for k in range(a >> 6, b >> 6):
		word = bits[k]
		if word == 0:
			continue
		bits[k] = 0
		while word != 0:
			low = word & (~word + numpy.uint64(1))
			at = (k << 6) + place[(low * numpy.uint64(_DEBRUIJN)) >>
				numpy.uint64(58)]
			position = base + at
			if depth != 0 and position > last:
				starts[n] = last
				ends[n] = position
				values[n] = depth
				n += 1
			depth += ring[at] >> 1
			ring[at] = 0
			last = position
			word ^= low

	if depth != 0 and base + b > last:
		starts[n] = last
		ends[n] = base + b
		values[n] = depth
		n += 1
		last = base + b

	return n, depth, last


_compiled = []


def _kernels():
	"""_add_keys, _gather, _add_events and _gather_runs compiled with numba."""

	if not _compiled:
		# Set at once: files counted beside each other may both come here.
		_compiled[:] = [_jit(func) for func in (_add_keys, _gather,
			_add_events, _gather_runs)]

	return _compiled


class _Window:
	"""Counts keys of the form (chromosome * strands + strand) << shift |
	position + bias into one track per strand of `writer`, whose numbers are
	`tracks`, scaled by `scale`. Writing is on a thread of its own with more
	than one core."""

	def __init__(self, writer, tracks, chrom_sizes, shift, bias, stranded,
			scale, cores):
		self.writer = writer
		self.chroms = [chrom for chrom, _ in chrom_sizes]
		self.sizes = [size for _, size in chrom_sizes]
		self.shift, self.bias, self.stranded = shift, bias, int(stranded)
		self.scale = scale
		self.add, self.gather = _kernels()[:2]
		strands = 2 if stranded else 1
		self.ring = numpy.zeros((strands, _WINDOW), dtype=numpy.uint32)
		self.bits = numpy.zeros((strands, _WINDOW >> 6), dtype=numpy.uint64)
		self.tracks = numpy.asarray(tracks, dtype=numpy.int64)
		self.room = (numpy.empty(strands * _SLICE, dtype=numpy.int64),
			numpy.empty(strands * _SLICE, dtype=numpy.int64),
			numpy.empty(strands * _SLICE, dtype=numpy.float64))
		self.far = numpy.empty(1 << 16, dtype=numpy.int64)
		self.n_far = 0
		self.slot, self.lo, self.high, self.total = -1, 0, -1, 0
		self.done = set()
		self.lost = {}
		self.entries, self.n_entries = [], 0
		self.back = ThreadPoolExecutor(1) if cores > 1 else None
		self.writing = []
		# `_count_bam` also counts on a thread of its own, so that the reading
		# thread only reads and walks the records. A fragments file's reading
		# thread has nothing else to do.
		self.front = None
		self.counting = collections.deque()
		self.stop = None

	def push(self, keys):
		"""Count one block of keys, in the order the file gives them. The
		caller may use `keys` again once this returns."""

		if self.front is None:
			self._count(keys)
			return

		# Two blocks wait at most.
		while len(self.counting) > 1:
			self.counting.popleft().result()
		self.counting.append(self.front.submit(self._count, keys.copy()))

	def _count(self, keys):

		if self.stop is not None and self.stop.is_set():
			raise _Stopped(self.chroms[self.slot])

		i = 0
		while i < len(keys):
			slot = (int(keys[i]) >> self.shift) >> self.stranded
			if slot != self.slot:
				self._leave()
				if slot in self.done:
					raise _NotSorted(self.chroms[slot])
				self.done.add(slot)
				self.slot = slot
				self.lost[self.chroms[slot]] = [0, 0]
				self.lo, self.high, self.total = 0, -1, 0

			j, ready = self._add(keys, i, _MARGIN)
			self.total += j - i
			if self.total > _LIMIT:
				raise _NotSorted("more keys than a count holds")
			i = j
			if ready >= 0:
				self._advance(ready)
			elif self.n_far == len(self.far):
				grown = numpy.empty(2 * len(self.far), dtype=numpy.int64)
				grown[:self.n_far] = self.far
				self.far = grown

	def _add(self, keys, i, margin):
		"""`_add_keys` of this window; returns (i, ready)."""

		i, self.n_far, lost, behind, high, ready = self.add(keys, i, self.ring,
			self.bits, self.far, self.n_far, self.lo, self.sizes[self.slot], self.slot,
			self.shift, self.bias, self.stranded, margin, _STEP, _SLICE)
		if behind:
			raise _NotSorted(self.chroms[self.slot])
		self._count_lost(self.lost[self.chroms[self.slot]], lost)
		self.high = max(self.high, high)
		return i, ready

	def _count_lost(self, counts, lost):
		"""Add what `_add_keys` left out to the two strands' `counts`."""

		counts[0] += lost & 0xFFFFFFFF
		counts[1] += lost >> 32

	def _advance(self, position):
		"""Write and drop every slice that ends at or before `position`."""

		target = max(position, 0) // _SLICE * _SLICE
		while self.lo < target:
			if self.lo > self.high and not self._open():
				# The ring is empty: step to the target, or to the first key
				# waiting beyond it.
				lo = target
				if self.n_far > 0:
					lo = min(lo, self._positions(self.far[:self.n_far]).min() //
						_SLICE * _SLICE)
				self.lo = max(lo, self.lo)
				self._take_far()
				if self.lo > self.high:
					break
				continue

			self._slice()
			self._take_far()

	def _take_far(self):
		"""Count the keys waiting that the ring now reaches."""

		if self.n_far == 0:
			return
		keys = self.far[:self.n_far].copy()
		near = self._positions(keys) < self.lo + _WINDOW
		if not near.any():
			return
		kept = keys[~near]
		self.far[:len(kept)] = kept
		self.n_far = len(kept)
		keys = keys[near]
		# With a margin past the chromosome's end, no slice is done: these
		# are all inside the ring.
		self._add(keys, 0, 1 << 62)

	def _positions(self, keys):
		"""The bases the keys name."""

		return (keys & ((1 << self.shift) - 1)) - self.bias

	def _open(self):
		"""Whether something goes on past what has been written."""

		return False

	def _slice(self):
		"""Gather the entries of the ring's lowest slice and empty it."""

		a = self.lo & (_WINDOW - 1)
		tile = max(self.writer.tile, 64)
		n = self.gather(self.ring, self.bits, a, a + _SLICE, self.lo - a, tile,
			self.scale, self.tracks, _BIT, *self.room)
		if n > 0:
			self.entries.append(tuple(part[:n].copy() for part in self.room))
			self.n_entries += n

		self.lo += _SLICE
		if self.n_entries >= _BATCH:
			self._write()

	def _write(self):
		if self.n_entries == 0:
			return
		positions, tracks, values = (numpy.concatenate(parts) for parts in zip(
			*self.entries))
		self.entries, self.n_entries = [], 0
		self._submit(self.writer.write_sparse, self.chroms[self.slot], positions,
			tracks, values)

	def _submit(self, function, *args, **kwargs):
		"""Call the writer, on the writing thread where there is one."""

		if self.back is None:
			function(*args, **kwargs)
			return

		# One call waits at most.
		while len(self.writing) > 1:
			self.writing.pop(0).result()
		self.writing.append(self.back.submit(function, *args, **kwargs))

	def _leave(self):
		"""Write what is left of the current chromosome."""

		if self.slot < 0:
			return
		while self.lo <= self.high or self.n_far > 0:
			if self.lo > self.high and not self._open():
				self.lo = max(self.lo, self._positions(self.far[:self.n_far]).min()
					// _SLICE * _SLICE)
				self._take_far()
				continue
			self._slice()
			self._take_far()
		self._write()

	def finish(self):
		"""Write everything counted."""

		while self.counting:
			self.counting.popleft().result()
		self._leave()
		while self.writing:
			self.writing.pop(0).result()

	def close(self):
		if self.front is not None:
			self.front.shutdown(wait=True, cancel_futures=True)
		if self.back is not None:
			self.back.shutdown()


class _CoverageWindow(_Window):
	"""A `_Window` of --coverage: the keys are the events where blocks start
	and end, and each strand is written to its own track of `names` as runs of
	depth, a slice at a time."""

	def __init__(self, writer, names, chrom_sizes, shift, bias, stranded,
			scale, cores):
		super().__init__(writer, writer._select(names)[0], chrom_sizes, shift,
			bias, stranded, scale, cores)
		self.add, self.gather = _kernels()[2:]
		self.names = names
		self.ring = self.ring.astype(numpy.int32)
		self.depth = [0] * len(self.ring)
		self.last = [0] * len(self.ring)
		# Each strand's runs of sparse slices not yet written, and their
		# number: a write call costs far more than a short slice's runs.
		self.sparse = [[] for _ in self.ring]
		self.n_sparse = [0] * len(self.ring)
		# A run per event of a slice and one more at most.
		self.room = tuple(numpy.empty(_SLICE + 1, dtype=numpy.int64) for _ in
			range(3))

	def _count_lost(self, counts, lost):
		# Bases, of both strands together.
		counts[0] += lost

	def _positions(self, keys):
		# An event outside the chromosome is counted at its nearer end.
		return numpy.clip(super()._positions(keys) >> 2, 0, self.sizes[self.slot])

	def _open(self):
		return any(self.depth)

	def _slice(self):
		a = self.lo & (_WINDOW - 1)
		for strand in range(len(self.ring)):
			n, self.depth[strand], self.last[strand] = self.gather(
				self.ring[strand], self.bits[strand], a, a + _SLICE, self.lo - a,
				_BIT, self.depth[strand], self.last[strand], *self.room)
			if n > 0:
				self._runs(strand, *(part[:n].copy() for part in self.room))

		self.lo += _SLICE

	def _runs(self, strand, starts, ends, values):
		"""Write one slice's runs of a strand: a dense window where they are
		many, else intervals."""

		from .bam2fw import _RUN_SPACING
		from .bam2fw import _dense_runs

		# The event one past the chromosome's end opens no run inside it.
		values = values.astype(numpy.float64) * self.scale
		# By the runs alone, so that the bytes do not depend on -p.
		if len(starts) * _RUN_SPACING < _SLICE:
			self.sparse[strand].append((starts, ends, values))
			self.n_sparse[strand] += len(starts)
			if self.n_sparse[strand] >= _BATCH:
				self._write_sparse_runs(strand)
			return

		self._write_sparse_runs(strand)
		a = self.lo
		self._submit(self.writer.write, self.chroms[self.slot], [a], _dense_runs(
			starts - a, ends - a, values, int(ends[-1]) - a)[None, None],
			tracks=[self.names[strand]])

	def _write_sparse_runs(self, strand):
		if self.n_sparse[strand] == 0:
			return
		starts, ends, values = (numpy.concatenate(parts) for parts in zip(
			*self.sparse[strand]))
		self.sparse[strand], self.n_sparse[strand] = [], 0
		self._submit(self.writer.write, self.chroms[self.slot], starts,
			values[:, None], ends=ends, tracks=[self.names[strand]])

	def _write(self):
		for strand in range(len(self.ring)):
			self._write_sparse_runs(strand)

	def _leave(self):
		super()._leave()
		self.depth = [0] * len(self.ring)


class _BamKeys:
	"""The counter `bam2bw._read_bam_keys_threaded` hands its keys to, which
	counts them in a `_Window` after each call of the kernel and empties the
	keys array, so that it does not grow."""

	def __init__(self, window, state, threads):
		self.window = window
		self.state = state
		self.pool = ThreadPoolExecutor(threads) if threads > 1 else None

	def advance(self, keys):
		self.window.push(keys[:self.state[0]])
		self.state[0] = 0
		# The kernel's log of runs, which nothing reads here.
		self.state[5] = 0

	def compact(self, keys):
		return 0

	def wait(self):
		pass

	def close(self):
		if self.pool is not None:
			self.pool.shutdown(wait=True, cancel_futures=True)
			self.pool = None


def _count_bam(filename, args, chrom_sizes, window, cores, bar):
	"""Count a BAM file's reads in `window`. Returns (total, missing) as
	bam2bw.count_bam_reads does, or None for a file that needs the pysam
	loop."""

	import pysam

	from . import bam2bw

	with pysam.AlignmentFile(filename, check_sq=False) as bam:
		references = [bam.get_reference_name(tid) for tid in range(bam.nreferences)]

	chroms = window.chroms
	if 2 * len(chroms) >= 1 << (63 - bam2bw._KEY_SHIFT):
		return None

	bucket_of = {chrom: i for i, chrom in enumerate(chroms)}
	tid_bucket = numpy.array([-1] + [bucket_of.get(chrom, -1) for chrom in
		references], dtype=numpy.int64)
	missing_counts = numpy.zeros(len(tid_bucket), dtype=numpy.int64)
	missing_order = numpy.zeros(len(tid_bucket), dtype=numpy.int64)
	options = numpy.array([args.pos_shift, args.neg_shift, args.three_prime,
		args.fragments, args.unstranded, len(references), args.coverage],
		dtype=numpy.int64)
	state = numpy.zeros(8, dtype=numpy.int64)
	state[4] = -1
	arrays = (tid_bucket, missing_counts, missing_order, options, state,
		numpy.zeros(len(chroms) + 1, dtype=numpy.int64),
		numpy.zeros(len(chroms) + 1, dtype=numpy.int64),
		numpy.zeros(len(chroms), dtype=numpy.uint8))

	kernel = bam2bw._bam_kernel()
	if cores > 1:
		window.front = ThreadPoolExecutor(1)
	counter = _BamKeys(window, state, cores)
	try:
		keys = bam2bw._read_bam_keys_threaded(filename, len(references), kernel,
			arrays, bar, cores, counter)
	except (bam2bw._NotBGZF, bam2bw._BadBGZFBlock, OSError):
		keys = None
	finally:
		counter.close()

	if keys is None:
		return None

	missing = {}
	for tid in missing_order[:state[1]]:
		name = None if tid < 0 else references[tid]
		missing[name] = missing.get(name, 0) + int(missing_counts[tid + 1])

	return int(state[7]), missing


def _count_fragments(filename, args, chrom_sizes, window, cores, bar):
	"""Count a BED/tsv file's fragments in `window`. Returns (lines, missing)
	as bam2bw._tally gives them."""

	from .bam2bw import _interval_setup
	from .bam2bw import _tally
	from ._stream import _iter_keys

	chroms = window.chroms
	scan, table, mode = _interval_setup(args, chroms)
	missing, tables = [], []
	for keys in _iter_keys(filename, scan, table, mode, args, bar, cores,
			missing, tables, chroms):
		window.push(keys)

	# The names not in the sizes, in the order the file gives them, as the
	# other readers list them.
	total, left_out = _tally(tables)
	return total, {chrom: left_out[chrom] for chrom in dict.fromkeys(missing)}


def bam2fw_window(args, chrom_sizes, cores, tracks, groups):
	"""`figwig bam2fw` of sorted BAM and BED/tsv files through `_Window`.
	Returns for each file its lines or mapped reads and those on chromosomes
	not in the sizes, once the figwig file is written, or None, with nothing
	written, when the files are not ones it takes or one is not sorted."""

	from .bam2bw import _IV_KEY_OFFSET
	from .bam2bw import _IV_KEY_SHIFT
	from .bam2bw import _KEY_BIAS
	from .bam2bw import _KEY_SHIFT
	from .bam2bw import _left_out
	from .bam2bw import _losses
	from .bam2bw import _tqdm
	from .figwig import FigWigWriter
	from ._stream import _FRAGMENT_EXTENSIONS

	if args.read_depth or args.mate_pairs:
		return None
	if not all(name.endswith(('.bam',) + _FRAGMENT_EXTENSIONS) for name in
			args.filename):
		return None
	if max(abs(args.pos_shift), abs(args.neg_shift)) >= _MARGIN // 4:
		return None
	chroms = [chrom for chrom, _ in chrom_sizes]
	if len(set(chroms)) != len(chroms):
		return None

	per_file = len(groups) // len(args.filename)
	n_files = len(args.filename)
	# Files are counted beside each other, `cores` shared among them, two or
	# more to a file: on one thread a file is read, counted and written in turn.
	at_once = min(n_files, max(1, cores // 2))
	stop = threading.Event()

	def open_writer(path, n_jobs, **kwargs):
		return FigWigWriter(path, chrom_sizes, genome=args.genome, tile=args.tile,
			level=args.level, n_jobs=n_jobs, zooms=args.zooms,
			summary_index=args.summary_index, **kwargs)

	def count_file(writer, k, n_jobs):
		"""Count file k into its tracks of `writer`; returns its lines, as
		bam2bw._tally gives them, and the entries discarded."""

		filename = args.filename[k]
		names = [name for names in groups[k * per_file:(k + 1) * per_file]
			for name in names]
		bam = filename.endswith('.bam')
		shift, bias = (_KEY_SHIFT, _KEY_BIAS) if bam else (_IV_KEY_SHIFT,
			_IV_KEY_OFFSET)
		stranded = bam and not args.unstranded
		writer._copies = False
		if args.coverage:
			# A fragments file has no strands: its events go to the first
			# track.
			window = _CoverageWindow(writer, names[:2 if stranded else 1],
				chrom_sizes, shift, bias, stranded, args.scale_factor, n_jobs)
		else:
			# Entries come tile by tile and strand by strand, the writer's own
			# order, unless a tile is under a bitmap word, and finite unless
			# the scale factor is not.
			writer._sorted_entries = args.tile >= 64 and bool(
				numpy.isfinite(args.scale_factor))
			window = _Window(writer, writer._select(names)[0], chrom_sizes, shift,
				bias, stranded, args.scale_factor, n_jobs)
		window.stop = stop

		bar = _tqdm(args.verbose)(disable=not args.verbose, position=k,
			desc=filename.split('/')[-1])
		try:
			count = _count_bam if bam else _count_fragments
			counted = count(filename, args, chrom_sizes, window, n_jobs, bar)
			if counted is None:
				raise _NotSorted(filename)
			window.finish()
		except BaseException:
			# The other files are of no use now.
			stop.set()
			raise
		finally:
			window.close()
			bar.close()

		return counted, window.lost

	def count_part(k, path):
		"""`count_file` into a figwig file of file k's tracks alone."""

		first, last = k * per_file, (k + 1) * per_file
		part_groups = groups[first:last]
		wanted = {name for names in part_groups for name in names}
		part_tracks = [track for track in tracks if (track if isinstance(track,
			str) else track['name']) in wanted]
		n_jobs = max(1, cores // at_once)
		with open_writer(path, n_jobs, tracks=part_tracks,
				groups=part_groups) as writer:
			return count_file(writer, k, n_jobs)

	# With --coverage the message lists every chromosome, as the other readers
	# give it.
	lines, lost = [], dict.fromkeys(chroms, 0) if args.coverage else {}

	def tally(results):
		"""Gather the files' lines and discarded entries, before the output is
		complete, so that a refused file leaves none."""

		for filename, (counted, file_lost) in zip(args.filename, results):
			message, refuse = _left_out(filename, args.sizes, chrom_sizes, counted)
			if refuse:
				raise ValueError(message)
			lines.append(counted)
			# Strand by strand, the order the message lists chromosomes in.
			for strand in (0, 1):
				for chrom in chroms:
					n = file_lost.get(chrom, (0, 0))[strand]
					if n != 0:
						lost[chrom] = lost.get(chrom, 0) + n

	try:
		# By size alone, so that the bytes do not depend on -p.
		if n_files == 1 or sum(map(os.path.getsize, args.filename)) < _APART:
			with open_writer(args.name + '.fw', cores, tracks=tracks,
					groups=groups) as writer:
				tally([count_file(writer, k, cores) for k in range(n_files)])
		else:
			# Each file is written on its own, then copied into the output in
			# the files' order, so the bytes do not depend on which ends first.
			with tempfile.TemporaryDirectory(prefix='.figwig-parts-',
					dir=os.path.dirname(os.path.abspath(args.name))) as folder:
				parts = [os.path.join(folder, '{}.fw'.format(k)) for k in
					range(n_files)]
				# The largest first, so that no core waits on one at the end.
				order = sorted(range(n_files), key=lambda k: -os.path.getsize(
					args.filename[k]))
				with ThreadPoolExecutor(at_once) as pool:
					try:
						pending = {k: pool.submit(count_part, k, parts[k]) for k in
							order}
						wait(pending.values())
					except BaseException:
						# Ctrl-C reaches this thread alone: stop the others
						# before their folder goes.
						stop.set()
						pool.shutdown(wait=True, cancel_futures=True)
						raise
				failed = [e for e in (pending[k].exception() for k in range(n_files))
					if e is not None]
				if failed:
					# A file stopped for another's sake is not why.
					raise next((e for e in failed if not isinstance(e, _Stopped)),
						failed[0])
				tally([pending[k].result() for k in range(n_files)])
				with open_writer(args.name + '.fw', cores, tracks=None) as writer:
					for part in parts:
						writer.add_file(part)

	except Exception as e:
		# The other readers write to the same disk.
		if _is_full(e):
			raise
		# Whatever this raises that the other readers would raise too is raised
		# again by them, with their message.
		return None

	if args.verbose:
		for _, missing in lines:
			for chrom in missing:
				print("{} encountered in input but not in FASTA/chrom sizes.".format(
					chrom))
		print("\n" * len(args.filename))
	# The other readers list a BAM's chromosomes in the order first met, and
	# those of fragments files alone, or with --coverage, in that of the sizes.
	if args.coverage or not any(name.endswith('.bam') for name in args.filename):
		lost = {chrom: lost[chrom] for chrom in chroms if chrom in lost}
	lost = _losses(lost)
	if len(lost) > 0:
		print("{} entries fell outside the provided chromosome sizes and were "
			"discarded ({}).".format(sum(lost.values()), ", ".join(
			"{}: {}".format(chrom, count) for chrom, count in lost.items())))

	return lines
