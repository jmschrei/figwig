# _view_kernels.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The compiled half of `figwig view-index`: the sums over bins of the chunks
of a figwig file.

The sums are for a view index, which keeps 8 bits of each, so a run of one
value adds the value times its length and a dense row is added in any order.
`read(bins=)` adds the bases one by one, in order, and is several times
slower for it.
"""

import numba
import numpy

from ._figwig_kernels import _DENSE
from ._figwig_kernels import _F32
from ._figwig_kernels import _F64
from ._figwig_kernels import _I8
from ._figwig_kernels import _I16
from ._figwig_kernels import _I32
from ._figwig_kernels import _MATRIX
from ._figwig_kernels import _ONE
from ._figwig_kernels import _RUNS
from ._figwig_kernels import _SPARSE
from ._figwig_kernels import _U8
from ._figwig_kernels import _U16
from ._figwig_kernels import _WIDTHS
from ._figwig_kernels import _code_in
from ._figwig_kernels import _get_varint
from ._figwig_kernels import _kind_of
from ._figwig_kernels import _matrix_header
from ._figwig_kernels import _sparse_header
from ._numba_cache import _check_cache_loads


@numba.njit(nogil=True, cache=True, fastmath={'reassoc', 'nsz'})
def _sum_dense(values, first, shift, out):
	"""out[b] += the values of bin b that are not NaN, for a row of values
	whose first lies at base `first` of the bins of 2**shift bases."""

	p = 0
	n = values.shape[0]
	while p < n:
		b = (first + p) >> shift
		end = min(n, ((b + 1) << shift) - first)
		total = 0.0
		for v in values[p:end]:
			x = numpy.float64(v)
			total += x if x == x else 0.0
		out[b] += total
		p = end


@numba.njit(nogil=True, cache=True)
def _sum_varints(values, runs, data, at, counts, tile, first, shift, out):
	"""Add a sparse chunk's entries, or a runs chunk's runs, into out[g] for
	each track g; `values` is empty where every value is 1. Returns whether
	the chunk's offsets are as the format says."""

	d = 0
	total = values.shape[0]
	for g in range(counts.shape[0]):
		row = out[g]
		end = at + numpy.int64(counts[g])
		p = 0
		since = 0
		current = 0.0
		while at < end:
			if at + 3 > end and data[at] >= 128 and (at + 1 >= end or (data[at +
					1] >= 128 and (at + 2 >= end or data[at + 2] >= 128))):
				return False
			delta, at = _get_varint(data, at)
			p += delta
			if p >= tile or (d >= total and (runs or total > 0)):
				return False
			if runs:
				if current != 0.0:
					_sum_run(current, first + since, first + p, shift, row)
				current = numpy.float64(values[d])
				current = current if current == current else 0.0
				since = p
			else:
				x = numpy.float64(values[d]) if total > 0 else 1.0
				if x == x:
					row[(first + p) >> shift] += x
			d += 1
		if runs and current != 0.0:
			_sum_run(current, first + since, first + tile, shift, row)
	return total == 0 or d == total


@numba.njit(nogil=True, cache=True, inline='always')
def _sum_run(value, a, b, shift, row):
	"""Add `value` for each of the bases a to b - 1 into their bins."""

	while a < b:
		k = a >> shift
		end = min(b, (k + 1) << shift)
		row[k] += value * numpy.float64(end - a)
		a = end


@numba.njit(nogil=True, cache=True)
def _sum_matrix(values, data, tracks, ptr, offsets, tile, first, shift, out):
	"""Add a matrix chunk's entries into the rows of its present tracks, as
	`_sum_varints` does."""

	total = offsets.shape[0]
	for j in range(tracks.shape[0]):
		lo, hi = numpy.int64(ptr[j]), numpy.int64(ptr[j + 1])
		if tracks[j] >= out.shape[0] or lo > hi or hi > total:
			return False
		row = out[tracks[j]]
		for i in range(lo, hi):
			p = numpy.int64(offsets[i])
			if p >= tile:
				return False
			x = numpy.float64(values[i]) if values.shape[0] > 0 else 1.0
			if x == x:
				row[(first + p) >> shift] += x
	return True


@numba.njit(nogil=True, cache=True)
def _sum_chunk(values, kind, data, position, tile, n_tracks, first, shift, out):
	"""Add one chunk's values, given as their typed view, into `out`."""

	if kind == _DENSE:
		for g in range(n_tracks):
			_sum_dense(values[g * tile:(g + 1) * tile], first, shift, out[g])
		return True
	if kind == _MATRIX:
		_, tracks, ptr, at, _, total = _matrix_header(data, position)
		return _sum_matrix(values, data, tracks, ptr, data[at:at + 2 * total].view(
			numpy.uint16), tile, first, shift, out)
	counts, _, at, _, _ = _sparse_header(data, position, n_tracks)
	return _sum_varints(values, kind == _RUNS, data, at, counts, tile, first,
		shift, out)


@numba.njit(nogil=True, cache=True)
def _sum_chunks(tile, data, positions, lengths, kinds, firsts, n_tracks, shift,
	out):
	"""Add the values that are not NaN of a batch's inflated chunks into
	`out`, (tracks, bins) of 2**shift bases. Chunk k's tile starts at base
	firsts[k] of the bins. Returns -1, or the first chunk that is not as the
	format says."""

	for k in range(positions.shape[0]):
		kind, code = _kind_of(kinds[k]), _code_in(kinds[k])
		position, length = positions[k], lengths[k]
		if kind == 0 or kind > _RUNS or code > _F64 or (code == _ONE and kind !=
				_SPARSE and kind != _MATRIX):
			return k
		w = _WIDTHS[code]
		if kind == _DENSE:
			at, n = position, n_tracks * tile
		elif kind == _MATRIX:
			if length < 8 or length < 8 + 8 * numpy.int64(data[position:position + 4
					].view(numpy.uint32)[0]):
				return k
			_, _, _, _, at, n = _matrix_header(data, position)
		else:
			if length < 4 + 4 * n_tracks:
				return k
			_, n, _, _, at = _sparse_header(data, position, n_tracks)
		if at - position + n * w > length:
			return k

		raw = data[at:at + n * w]
		args = (kind, data, position, tile, n_tracks, firsts[k], shift, out)
		if code == _U8 or code == _ONE:
			good = _sum_chunk(raw, *args)
		elif code == _U16:
			good = _sum_chunk(raw.view(numpy.uint16), *args)
		elif code == _I8:
			good = _sum_chunk(raw.view(numpy.int8), *args)
		elif code == _I16:
			good = _sum_chunk(raw.view(numpy.int16), *args)
		elif code == _I32:
			good = _sum_chunk(raw.view(numpy.int32), *args)
		elif code == _F32:
			good = _sum_chunk(raw.view(numpy.float32), *args)
		elif code == _F64:
			good = _sum_chunk(raw.view(numpy.float64), *args)
		else:
			good = _sum_chunk(raw.view(numpy.uint32), *args)
		if not good:
			return k
	return -1


_check_cache_loads(globals())
