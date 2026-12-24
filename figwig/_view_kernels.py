# _view_kernels.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The compiled half of `figwig view-index`: what a figwig file's chunks hold
in each bin, in one pass over their stored values.

A view index keeps 8 bits of a sum, so a run of one value adds the value times
its length and a dense row is added in any order. `read(bins=)` adds the bases
one by one, in order, and is several times slower for it.
"""

import numba
import numpy

from ._figwig_kernels import _DENSE
from ._figwig_kernels import _MATRIX
from ._figwig_kernels import _ONE
from ._figwig_kernels import _RUNS
from ._figwig_kernels import _SPARSE
from ._figwig_kernels import _code_in
from ._figwig_kernels import _get_varint
from ._figwig_kernels import _kind_of
from ._figwig_kernels import _matrix_header
from ._figwig_kernels import _sparse_header
from ._numba_cache import _check_cache_loads


# What the kernels keep of a bin: the sum, largest and smallest of its values
# that are not NaN, where a 0 may be left out, the bases that are NaN, and those
# that are not 0, NaN among them, by which a 0 left out is found.
SUM, LARGEST, SMALLEST, MISSING, NONZERO = range(5)
N_KEPT = 5


@numba.njit(nogil=True, cache=True, inline='always')
def _add(row, b, total, largest, smallest, nonzero, missing):
	"""Fold what was found of some of bin b's bases into it."""

	row[b, SUM] += total
	row[b, LARGEST] = max(row[b, LARGEST], largest)
	row[b, SMALLEST] = min(row[b, SMALLEST], smallest)
	row[b, NONZERO] += nonzero
	row[b, MISSING] += missing


@numba.njit(nogil=True, cache=True, fastmath={'reassoc', 'nsz', 'nnan'})
def _dense_bin(values):
	"""(sum, largest, smallest, bases that are not 0) of values without a NaN,
	zeros among the largest and smallest."""

	total = 0.0
	nonzero = 0
	largest = smallest = values[0]
	for x in values:
		total += numpy.float64(x)
		nonzero += x != 0
		largest = x if x > largest else largest
		smallest = x if x < smallest else smallest
	return total, numpy.float64(largest), numpy.float64(smallest), nonzero


@numba.njit(nogil=True, cache=True)
def _keep_dense(values, first, shift, row):
	"""Add a row of values, whose first lies at base `first` of the bins of
	2**shift bases."""

	p = 0
	n = values.shape[0]
	while p < n:
		b = (first + p) >> shift
		end = min(n, ((b + 1) << shift) - first)
		part = values[p:end]
		missing = 0
		for x in part:
			missing += x != x
		if missing == 0:
			total, largest, smallest, nonzero = _dense_bin(part)
			if nonzero > 0:
				_add(row, b, total, largest, smallest, nonzero, 0)
		else:
			total, largest, smallest, nonzero = 0.0, -numpy.inf, numpy.inf, 0
			for v in part:
				x = numpy.float64(v)
				if x == x:
					total += x
					nonzero += x != 0
					largest = max(largest, x)
					smallest = min(smallest, x)
			_add(row, b, total, largest, smallest, nonzero + missing, missing)
		p = end


@numba.njit(nogil=True, cache=True)
def _keep_run(value, a, b, shift, row):
	"""Add `value`, which is not 0, for each of the bases a to b - 1."""

	missing = value != value
	while a < b:
		k = a >> shift
		end = min(b, (k + 1) << shift)
		n = end - a
		if missing:
			_add(row, k, 0.0, -numpy.inf, numpy.inf, n, n)
		else:
			_add(row, k, value * numpy.float64(n), value, value, n, 0)
		a = end


@numba.njit(nogil=True, cache=True)
def _keep_varints(values, runs, data, at, counts, tile, first, shift, out):
	"""Add a sparse chunk's entries, or a runs chunk's runs, into out[g] for
	each track g; `values` is empty where every value is 1. Returns whether
	the chunk's offsets are as the format says."""

	d = 0
	n_values = values.shape[0]
	for g in range(counts.shape[0]):
		row = out[g]
		end = at + numpy.int64(counts[g])
		p = 0
		since = 0
		current = 0.0
		# The entries of one bin come one after another.
		b = first >> shift
		total, largest, smallest, nonzero, missing = 0.0, -numpy.inf, numpy.inf, 0, 0
		while at < end:
			if at + 3 > end and data[at] >= 128 and (at + 1 >= end or (data[at +
					1] >= 128 and (at + 2 >= end or data[at + 2] >= 128))):
				return False
			delta, at = _get_varint(data, at)
			p += delta
			if p >= tile or (d >= n_values and (runs or n_values > 0)):
				return False
			if runs:
				if current != 0.0:
					_keep_run(current, first + since, first + p, shift, row)
				current = numpy.float64(values[d])
				since = p
			else:
				x = numpy.float64(values[d]) if n_values > 0 else 1.0
				k = (first + p) >> shift
				if k != b:
					if nonzero > 0:
						_add(row, b, total, largest, smallest, nonzero, missing)
					b = k
					total, largest, smallest = 0.0, -numpy.inf, numpy.inf
					nonzero = missing = 0
				if x == x:
					total += x
					largest = x if x > largest else largest
					smallest = x if x < smallest else smallest
				else:
					missing += 1
				nonzero += x != 0.0
			d += 1
		if runs and current != 0.0:
			_keep_run(current, first + since, first + tile, shift, row)
		if nonzero > 0:
			_add(row, b, total, largest, smallest, nonzero, missing)
	return n_values == 0 or d == n_values


@numba.njit(nogil=True, cache=True)
def _keep_matrix(values, tracks, ptr, offsets, tile, first, shift, out):
	"""Add a matrix chunk's entries into the rows of its present tracks, as
	`_keep_varints` does."""

	n = offsets.shape[0]
	for j in range(tracks.shape[0]):
		lo, hi = numpy.int64(ptr[j]), numpy.int64(ptr[j + 1])
		if tracks[j] >= out.shape[0] or lo > hi or hi > n:
			return False
		row = out[tracks[j]]
		for i in range(lo, hi):
			p = numpy.int64(offsets[i])
			if p >= tile:
				return False
			x = numpy.float64(values[i]) if values.shape[0] > 0 else 1.0
			if x != 0.0:
				_keep_run(x, first + p, first + p + 1, shift, row)
	return True


@numba.njit(nogil=True, cache=True)
def _keep_chunks(like, code, tile, data, positions, lengths, kinds, firsts,
	n_bases, n_tracks, shift, out):
	"""Fold the chunks of a batch whose element code is `code` into `out`,
	(tracks, bins of 2**shift bases, N_KEPT). `like` is an array of their
	element type, so that a file compiles the types it holds alone. Chunk k's
	tile starts at base firsts[k] of the bins, which hold `n_bases`: a dense
	tile has zeros past a chromosome's end. Returns -1, or the first chunk
	that is not as the format says."""

	w = 0 if code == _ONE else like.itemsize
	for k in range(positions.shape[0]):
		if _code_in(kinds[k]) != code:
			continue
		kind = _kind_of(kinds[k])
		position, length = positions[k], lengths[k]
		if kind == 0 or kind > _RUNS or (code == _ONE and kind != _SPARSE and kind
				!= _MATRIX):
			return k
		if kind == _DENSE:
			at, n = position, n_tracks * tile
		elif kind == _MATRIX:
			if length < 8 or length < 8 + 8 * numpy.int64(data[position:position + 4
					].view(numpy.uint32)[0]):
				return k
			_, tracks, ptr, offsets_at, at, n = _matrix_header(data, position)
		else:
			if length < 4 + 4 * n_tracks:
				return k
			counts, n, offsets_at, _, at = _sparse_header(data, position, n_tracks)
		if at - position + n * w > length:
			return k

		values = data[at:at + n * w].view(like.dtype)
		if kind == _DENSE:
			there = min(tile, n_bases - firsts[k])
			for g in range(n_tracks):
				_keep_dense(values[g * tile:g * tile + there], firsts[k], shift, out[g])
		elif kind == _MATRIX:
			if not _keep_matrix(values, tracks, ptr, data[offsets_at:offsets_at + 2 *
					n].view(numpy.uint16), tile, firsts[k], shift, out):
				return k
		elif not _keep_varints(values, kind == _RUNS, data, offsets_at, counts,
				tile, firsts[k], shift, out):
			return k
	return -1


_check_cache_loads(globals())
