# _csr.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Windows of a figwig file read straight into a CSR matrix.

`FigWigReader.read(..., sparse='csr')` gives a scipy matrix with a row per
window, base b of channel c in column c * width + b. Each of the read's
tasks decodes its chunks or blocks once, into pieces that hold the matrix's
own columns and values, a (window, tile) or (window, block) pair after
another. `_assemble` then allocates the matrix, whose size is known by then,
copies each pair to its place in its window's row and frees each piece once
it is copied, so that a read holds little more than the matrix it returns.
A row that several pairs share, as a window that spans two tiles, is merged
in place at the end.

A piece's values are bytes, stored as the output's type by one kernel for
every type, so that a read into a type not read before compiles nothing.
"""

import mmap

import numba
import numpy

from ._cast import _HALF
from ._cast import _INTEGER
from ._cast import _cast_row
from ._figwig_kernels import _DENSE
from ._figwig_kernels import _RUNS
from ._figwig_kernels import _SPARSE
from ._figwig_kernels import _WIDTHS
from ._figwig_kernels import _code_in
from ._figwig_kernels import _count_varints
from ._figwig_kernels import _get_varint
from ._figwig_kernels import _kind_of
from ._figwig_kernels import _load
from ._figwig_kernels import _matrix_header
from ._figwig_kernels import _pad8
from ._figwig_kernels import _sparse_header
from ._figwig_kernels import _F32
from ._figwig_kernels import _F64
from ._figwig_kernels import _I8
from ._figwig_kernels import _I16
from ._figwig_kernels import _I32
from ._figwig_kernels import _U8
from ._figwig_kernels import _U16
from ._figwig_kernels import _U32
from ._numba_cache import _check_cache_loads


# The entries a piece has room for, unless one pair may hold more. Its memory
# is taken as it is written, not as it is allocated.
_PIECE_ENTRIES = 1 << 17

# The most bytes of chunks, and of track-order blocks, before compression in
# one batch of a CSR read, unless one holds more: each thread holds a batch,
# which in a read of few bases from chunks of many tracks is more than the
# matrix. A block may hold 700 kB, and batches of one each spend the time in
# handing them out.
_CSR_BATCH_BYTES = 1 << 19
_CSR_BLOCK_BYTES = 1 << 22

# The bytes from which an array is mapped on its own.
_MAP_BYTES = 1 << 17

# The entries of a matrix from which another thread helps to put it together.
_ASSEMBLE_PER_THREAD = 1 << 19

# The entries of the rows merged in one go.
_MERGE_ENTRIES = 1 << 17

# The types the kernels store values as, by code; float16 is stored as its
# bits.
_STORED_AS = [numpy.dtype(t) for t in ('uint8', 'uint16', 'uint32', 'uint64',
	'int8', 'int16', 'int32', 'int64', 'float32', 'float64')]


@numba.njit(nogil=True, cache=True)
def _load_run(data, at, code, n, out, k):
	"""out[k:k + n] = n consecutive values of a chunk from byte `at` on."""

	if n < 4:
		for i in range(n):
			out[k + i] = _load(data, at + i * _WIDTHS[code], code)
		return
	dst = out[k:k + n]
	if code == _U8:
		for i in range(n):
			dst[i] = data[at + i]
	elif code == _U16:
		u16 = data[at:at + 2 * n].view(numpy.uint16)
		for i in range(n):
			dst[i] = u16[i]
	elif code == _U32:
		u32 = data[at:at + 4 * n].view(numpy.uint32)
		for i in range(n):
			dst[i] = u32[i]
	elif code == _I8:
		i8 = data[at:at + n].view(numpy.int8)
		for i in range(n):
			dst[i] = i8[i]
	elif code == _I16:
		i16 = data[at:at + 2 * n].view(numpy.int16)
		for i in range(n):
			dst[i] = i16[i]
	elif code == _I32:
		i32 = data[at:at + 4 * n].view(numpy.int32)
		for i in range(n):
			dst[i] = i32[i]
	elif code == _F32:
		f32 = data[at:at + 4 * n].view(numpy.float32)
		for i in range(n):
			dst[i] = f32[i]
	elif code == _F64:
		f64 = data[at:at + 8 * n].view(numpy.float64)
		for i in range(n):
			dst[i] = f64[i]
	else:
		dst[:] = 1.0


@numba.njit(nogil=True, cache=True)
def _drop_zeros(columns, k0, n, dst, magnitude):
	"""Closes up the entries from k0 on whose stored value is 0; `magnitude`
	masks the sign bit of a float16's bits. Returns the entries left."""

	kept = 0
	for i in range(n):
		columns[k0 + kept] = columns[k0 + i]
		dst[kept] = dst[i]
		kept += (dst[i] & magnitude) != 0
	return kept


@numba.njit(nogil=True, cache=True)
def _store(values, n, columns, k0, out, stored, conv, ends, tallies):
	"""Entries k0 to k0 + n of a piece take `values`, in the type `stored`
	names, as `_cast_row` stores them under `conv`; one stored as 0 by
	an integer or float16 conversion is left out. Returns the entries
	kept."""

	full = numpy.int64(-1)
	drops = conv[0] == _INTEGER or conv[0] == _HALF
	kept = n
	if stored == 0:
		u8 = out[k0:k0 + n]
		_cast_row(u8, values, n, conv, ends[:2], tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, u8, full)
	elif stored == 1:
		u16 = out[2 * k0:2 * (k0 + n)].view(numpy.uint16)
		_cast_row(u16, values, n, conv, ends[:4].view(numpy.uint16), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, u16, numpy.int64(0x7FFF) if conv[0]
				== _HALF else full)
	elif stored == 2:
		u32 = out[4 * k0:4 * (k0 + n)].view(numpy.uint32)
		_cast_row(u32, values, n, conv, ends[:8].view(numpy.uint32), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, u32, full)
	elif stored == 3:
		u64 = out[8 * k0:8 * (k0 + n)].view(numpy.uint64)
		_cast_row(u64, values, n, conv, ends[:16].view(numpy.uint64), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, u64.view(numpy.int64), full)
	elif stored == 4:
		i8 = out[k0:k0 + n].view(numpy.int8)
		_cast_row(i8, values, n, conv, ends[:2].view(numpy.int8), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, i8, full)
	elif stored == 5:
		i16 = out[2 * k0:2 * (k0 + n)].view(numpy.int16)
		_cast_row(i16, values, n, conv, ends[:4].view(numpy.int16), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, i16, full)
	elif stored == 6:
		i32 = out[4 * k0:4 * (k0 + n)].view(numpy.int32)
		_cast_row(i32, values, n, conv, ends[:8].view(numpy.int32), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, i32, full)
	elif stored == 7:
		i64 = out[8 * k0:8 * (k0 + n)].view(numpy.int64)
		_cast_row(i64, values, n, conv, ends[:16].view(numpy.int64), tallies, int(0))
		if drops:
			kept = _drop_zeros(columns, k0, n, i64, full)
	elif stored == 8:
		f32 = out[4 * k0:4 * (k0 + n)].view(numpy.float32)
		_cast_row(f32, values, n, conv, ends[:8].view(numpy.float32), tallies, int(0))
	else:
		f64 = out[8 * k0:8 * (k0 + n)].view(numpy.float64)
		_cast_row(f64, values, n, conv, ends[:16].view(numpy.float64), tallies, int(0))
	return kept


@numba.njit(nogil=True, cache=True)
def _dense_row(data, at, code, n, column, row, columns, values, k0, k):
	"""The nonzero ones of n values of a dense chunk, the first in column
	`column`, as entries k0 + k on of `columns` and k on of `values`, which
	have room for n + 1 more. `row` is scratch of n values. Returns k with
	the entries added."""

	_load_run(data, at, code, n, row, int(0))
	p = 0
	while p + 16 <= n:
		found = 0
		for i in range(p, p + 16):
			found += row[i] != 0.0
		if found:
			for i in range(p, p + 16):
				columns[k0 + k] = column + i
				values[k] = row[i]
				k += row[i] != 0.0
		p += 16
	for i in range(p, n):
		columns[k0 + k] = column + i
		values[k] = row[i]
		k += row[i] != 0.0
	return k


@numba.njit(nogil=True, cache=True)
def _window_columns(tile, data, position, kind, code, n_tracks, slots, selected,
	base, start, a, b, width, columns, k0, values, row):
	"""The nonzero bases a to b - 1 of the selected tracks in one chunk, as
	columns from entry k0 on and float64 values from 0 on, by track and
	base. Returns the number of them."""

	w = _WIDTHS[code]
	k = int(0)
	if kind == _DENSE:
		for g in selected:
			k = _dense_row(data, position + (g * tile + (a - base)) * w, code, b -
				a, slots[g] * width + a - start, row, columns, values, k0, k)
		return k

	if kind != _SPARSE and kind != _RUNS:
		n_present, tracks, ptr, at, values_at, total = _matrix_header(data,
			position)
		offsets = data[at:at + 2 * total].view(numpy.uint16)
		few = selected.shape[0] * 16 < n_present
		for j in range(selected.shape[0] if few else n_present):
			m = j
			if few:
				lo, hi = 0, n_present
				while lo < hi:
					mid = (lo + hi) // 2
					if numpy.int64(tracks[mid]) < selected[j]:
						lo = mid + 1
					else:
						hi = mid
				if lo == n_present or numpy.int64(tracks[lo]) != selected[j]:
					continue
				m = lo
			slot = slots[tracks[m]]
			if slot < 0:
				continue
			lo, end = numpy.int64(ptr[m]), numpy.int64(ptr[m + 1])
			hi = end
			while lo < hi:
				mid = (lo + hi) // 2
				if base + numpy.int64(offsets[mid]) < a:
					lo = mid + 1
				else:
					hi = mid
			first = slot * width + base - start
			k1 = k
			for i in range(lo, end):
				p = numpy.int64(offsets[i])
				if base + p >= b:
					break
				columns[k0 + k] = first + p
				k += 1
			_load_run(data, values_at + lo * w, code, k - k1, values, k1)
		return k

	lengths, total, at, _, values_at = _sparse_header(data, position, n_tracks)
	d = 0
	pending = at
	for g in range(n_tracks):
		slot = slots[g]
		end = at + numpy.int64(lengths[g])
		if slot < 0 or at == end:
			at = end
			continue
		if pending < at:
			d += _count_varints(data, pending, at)
		first = slot * width + base - start
		p = 0
		if kind == _SPARSE:
			# The window's entries are consecutive ones of the chunk's values,
			# which end at value d, or at the one before where the loop read
			# one past the window.
			k1 = k
			past = 0
			while at < end:
				delta, at = _get_varint(data, at)
				p += delta
				d += 1
				if base + p >= b:
					past = 1
					break
				if base + p >= a:
					columns[k0 + k] = first + p
					k += 1
			_load_run(data, values_at + (d - past - (k - k1)) * w, code, k - k1,
				values, k1)
			pending = at
		else:
			current = 0.0
			since = base
			while at < end:
				delta, at = _get_varint(data, at)
				p += delta
				here = base + p
				if here >= b:
					d += 1
					break
				if current != 0.0:
					for q in range(max(since, a), here):
						columns[k0 + k] = first + q - base
						values[k] = current
						k += 1
				current = _load(data, values_at + d * w, code)
				since = here
				d += 1
			if current != 0.0:
				for q in range(max(since, a), b):
					columns[k0 + k] = first + q - base
					values[k] = current
					k += 1
			pending = at
		at = end
	return k


@numba.njit(nogil=True, cache=True)
def _sort_pair(columns, k0, k, values):
	"""Sorts a pair's entries by column where they are not, as when the
	tracks are read in another order than the file's."""

	mine = columns[k0:k0 + k]
	falls = 0
	for i in range(1, k):
		falls += mine[i] < mine[i - 1]
	if falls:
		order = numpy.argsort(mine)
		mine[:] = mine[order]
		values[:k] = values[:k][order]


@numba.njit(nogil=True, cache=True)
def _csr_tiles(tile, data, positions, kinds, n_tracks, slots, pair_chunks,
	pair_bases, pair_starts, width, q, columns, out, stored, conv, ends, tallies,
	counts):
	"""The entries of a batch's (window, tile) pairs from pair q on, as
	columns and stored values in one piece, and each pair's number of them in
	`counts`. The pairs are as in `_read_tiles`. Stops at a pair that may not
	fit the piece. Returns the pair it stopped at, the entries written, and
	the room that pair asks for."""

	selected = numpy.flatnonzero(slots >= 0)
	values = numpy.empty(0, dtype=numpy.float64)
	row = numpy.empty(min(tile, width), dtype=numpy.float64)
	written = int(0)
	n_pairs = pair_chunks.shape[0]
	while q < n_pairs:
		chunk = pair_chunks[q]
		base = pair_bases[q]
		start = pair_starts[q]
		a = max(start, base)
		b = min(start + width, base + tile)
		if b <= a or chunk < 0:
			counts[q] = 0
			q += 1
			continue

		kind = _kind_of(kinds[chunk])
		position = positions[chunk]
		room = selected.shape[0] * (b - a)
		if kind != _DENSE and kind != _RUNS:
			if kind == _SPARSE:
				total = _sparse_header(data, position, n_tracks)[1]
			else:
				total = _matrix_header(data, position)[5]
			room = min(room, total)
		room += 1
		if written + room > columns.shape[0]:
			return q, written, room
		if values.shape[0] < room:
			values = numpy.empty(2 * room, dtype=numpy.float64)

		k = _window_columns(tile, data, position, kind, _code_in(kinds[chunk]),
			n_tracks, slots, selected, base, start, a, b, width, columns, written,
			values, row)
		_sort_pair(columns, written, k, values)
		k = _store(values, k, columns, written, out, stored, conv, ends, tallies)
		counts[q] = k
		written += k
		q += 1
	return q, written, 0


@numba.njit(nogil=True, cache=True)
def _csr_blocks(data, positions, kinds, n_entries, pair_blocks, pair_slots,
	pair_starts, width, q, columns, out, stored, conv, ends, tallies, counts):
	"""`_csr_tiles` for a batch of track-order blocks, whose pairs are as in
	`_read_blocks`."""

	values = numpy.empty(0, dtype=numpy.float64)
	written = int(0)
	n_pairs = pair_blocks.shape[0]
	while q < n_pairs:
		block = pair_blocks[q]
		n = n_entries[block]
		code = _code_in(kinds[block])
		position = positions[block]
		start = pair_starts[q]
		view = data[position:position + 4 * n].view(numpy.uint32)
		lo, hi = 0, n
		while lo < hi:
			mid = (lo + hi) // 2
			if numpy.int64(view[mid]) < start:
				lo = mid + 1
			else:
				hi = mid
		first, hi = lo, min(n, lo + width)
		while lo < hi:
			mid = (lo + hi) // 2
			if numpy.int64(view[mid]) < start + width:
				lo = mid + 1
			else:
				hi = mid
		k = lo - first
		if k == 0:
			counts[q] = 0
			q += 1
			continue
		if written + k > columns.shape[0]:
			return q, written, k
		if values.shape[0] < k:
			values = numpy.empty(2 * k, dtype=numpy.float64)

		shift = pair_slots[q] * width - start
		for i in range(k):
			columns[written + i] = numpy.int64(view[first + i]) + shift
		_load_run(data, _pad8(position + 4 * n) + first * _WIDTHS[code], code, k,
			values, int(0))
		k = _store(values, k, columns, written, out, stored, conv, ends, tallies)
		counts[q] = k
		written += k
		q += 1
	return q, written, 0


@numba.njit(nogil=True, cache=True)
def _count_rows(rows, counts, per_row, shared):
	"""Adds each pair's entries to its row's in `per_row`, and marks in
	`shared` the rows that several pairs hold entries of."""

	for q in range(rows.shape[0]):
		if counts[q]:
			r = rows[q]
			shared[r] |= per_row[r] != 0
			per_row[r] += counts[q]


@numba.njit(nogil=True, cache=True)
def _place_pairs(rows, counts, cursor, places):
	"""Where each pair's entries go: after those of its row's pairs before."""

	for q in range(rows.shape[0]):
		r = rows[q]
		places[q] = cursor[r]
		cursor[r] += counts[q]


@numba.njit(nogil=True, cache=True)
def _copy_pairs(places, counts, a, b, columns, values, all_columns, all_values):
	"""Copies pairs a to b - 1 of a piece to their places in the matrix."""

	k = 0
	for q in range(a, b):
		n = counts[q]
		at = places[q]
		for i in range(n):
			all_columns[at + i] = columns[k + i]
		for i in range(n):
			all_values[at + i] = values[k + i]
		k += n


@numba.njit(nogil=True, cache=True)
def _merge_rows(bounds, shared, columns, values, first, last):
	"""Sorts the entries of the shared rows from `first` to last - 1 by
	column, merging the runs in which they already ascend."""

	spare_columns = columns[:0].copy()
	spare_values = values[:0].copy()
	for r in range(first, last):
		if not shared[r]:
			continue
		lo, hi = bounds[r], bounds[r + 1]
		n = hi - lo
		while True:
			# One pass merges each two runs that follow one another.
			c = columns[lo:hi]
			v = values[lo:hi]
			a = 0
			n_runs = 0
			while a < n:
				m = a + 1
				while m < n and c[m] > c[m - 1]:
					m += 1
				if m == n:
					n_runs += 1
					break
				e = m + 1
				while e < n and c[e] > c[e - 1]:
					e += 1
				# The run before m goes aside, and both are written over it.
				size = m - a
				if spare_columns.shape[0] < size:
					spare_columns = numpy.empty(2 * size, dtype=columns.dtype)
					spare_values = numpy.empty(2 * size, dtype=values.dtype)
				spare_columns[:size] = c[a:m]
				spare_values[:size] = v[a:m]
				i, j, k = 0, m, a
				while i < size and j < e:
					if spare_columns[i] < c[j]:
						c[k] = spare_columns[i]
						v[k] = spare_values[i]
						i += 1
					else:
						c[k] = c[j]
						v[k] = v[j]
						j += 1
					k += 1
				while i < size:
					c[k] = spare_columns[i]
					v[k] = spare_values[i]
					i += 1
					k += 1
				n_runs += 1
				a = e
			if n_runs <= 1:
				break


def _allocate(n, dtype):
	"""An uninitialized array of n values. A large one is mapped on its own,
	in small pages: memory is then taken page by page as it is written, and
	given back as the array is dropped, where the allocator would keep it,
	and huge pages would take all of a matrix whose rows are written in no
	order at the first few rows."""

	dtype = numpy.dtype(dtype)
	n_bytes = n * dtype.itemsize
	if n_bytes < _MAP_BYTES or not hasattr(mmap, 'MAP_PRIVATE'):
		return numpy.empty(n, dtype=dtype)
	memory = mmap.mmap(-1, n_bytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
	if hasattr(mmap, 'MADV_NOHUGEPAGE'):
		try:
			memory.madvise(mmap.MADV_NOHUGEPAGE)
		except OSError:
			# A kernel built without huge pages.
			pass
	return numpy.frombuffer(memory, dtype=dtype)


class _Piece:
	"""Room for the entries of some tasks' pairs, `used` of it written:
	columns, and values as the bytes of the output's type. `parts` are the
	(task's entries, first pair, last pair, first entry) written in it."""

	def __init__(self, size, index, itemsize):
		self.columns = _allocate(size, index)
		self.values = _allocate(size * itemsize, numpy.uint8)
		self.used = 0
		self.parts = []


class _Entries:
	"""What a task of a CSR read leaves: the entries each of its pairs has
	in `counts`, where each pair's go in the matrix in `places`, once
	known, and the values capped, rounded and NaN in `tallies`."""

	def __init__(self, n_pairs):
		self.counts = numpy.empty(n_pairs, dtype=numpy.int64)
		self.places = None
		self.tallies = numpy.zeros((1, 3), dtype=numpy.int64)


class _Store:
	"""Where a CSR read's tasks leave their entries: columns of type `index`
	and values of `dtype`, converted as `conversion` says, in `pieces`. A
	task writes after the last one in a piece no other task is writing, so
	a read on n threads leaves n of them unfilled, however many tasks it
	has."""

	def __init__(self, dtype, conversion, index):
		self.index = index
		self.itemsize = dtype.itemsize
		view = dtype if conversion is None else conversion.view
		self.stored = _STORED_AS.index(view)
		self.conv = numpy.zeros(4) if conversion is None else conversion.conv
		ends = numpy.zeros(2, dtype=view) if conversion is None else \
			conversion.ends
		self.ends = numpy.zeros(16, dtype=numpy.uint8)
		self.ends[:ends.nbytes] = ends.view(numpy.uint8)
		self.pieces = []
		self.free = []

	def fill(self, kernel, args, n_pairs):
		"""Runs `kernel`, `_csr_tiles` or `_csr_blocks`, over a task's pairs,
		and returns their `_Entries`."""

		entries = _Entries(n_pairs)
		q, room = 0, 1
		while q < n_pairs:
			# A list's pop and append are atomic, so threads share `free`.
			try:
				piece = self.free.pop()
			except IndexError:
				piece = None
			if piece is None or len(piece.columns) - piece.used < room:
				piece = _Piece(max(_PIECE_ENTRIES, 4 * room), self.index,
					self.itemsize)
				self.pieces.append(piece)
			first, at = q, piece.used
			q, written, room = kernel(*args, q, piece.columns[at:], piece.values[
				at * self.itemsize:], self.stored, self.conv, self.ends,
				entries.tallies, entries.counts)
			if written:
				piece.parts.append((entries, first, q, at))
				piece.used += written
			if q == n_pairs:
				self.free.append(piece)
		return entries


def _assemble(tasks, store, n, dtype, each):
	"""The matrix's (values, columns, bounds) from the pieces of `store`,
	which are freed as they are copied. `each(n, task, entries)` runs a
	task for each of range(n), on threads when the entries are many."""

	bounds = numpy.zeros(n + 1, dtype=numpy.int64)
	shared = numpy.zeros(n, dtype=numpy.uint8)
	for task in tasks:
		_count_rows(task.pair_rows, task.entries.counts, bounds[1:], shared)
	numpy.cumsum(bounds, out=bounds)
	total = int(bounds[-1])
	index = store.index
	if total > numpy.iinfo(numpy.int32).max:
		index = numpy.int64

	cursor = bounds[:-1].copy()
	for task in tasks:
		entries = task.entries
		entries.places = numpy.empty(len(entries.counts), dtype=numpy.int64)
		_place_pairs(task.pair_rows, entries.counts, cursor, entries.places)
		task.entries = None

	pieces = store.pieces
	store.free.clear()
	columns = _allocate(total, index)
	values = _allocate(total, dtype)
	# Copied and merged as unsigned integers of the values' size, so that the
	# kernels compile once for each size.
	raw = values.view('u{}'.format(dtype.itemsize))

	def copy(c):
		piece = pieces[c]
		pieces[c] = None
		some = piece.values.view(raw.dtype)
		for entries, a, b, at in piece.parts:
			_copy_pairs(entries.places, entries.counts, a, b, piece.columns[at:],
				some[at:], columns, raw)

	each(len(pieces), copy, total)

	if shared.any():
		parts = min(64, 1 + total // _MERGE_ENTRIES)
		cuts = numpy.searchsorted(bounds, numpy.linspace(0, total, parts + 1)[
			1:-1])
		cuts = numpy.unique(numpy.concatenate([[0], cuts.clip(0, n), [n]]))
		cuts = cuts.tolist()
		each(len(cuts) - 1, lambda c: _merge_rows(bounds, shared, columns, raw,
			cuts[c], cuts[c + 1]), total)
	return values, columns, bounds.astype(index, copy=False)


_check_cache_loads(globals())
