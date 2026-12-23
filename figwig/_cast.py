# _cast.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The dtypes a read can return its values in, and how a value is stored in
one, shared by the bigWig and the figwig file readers.

A value is stored as it is in a float dtype that holds it, and otherwise,
with cast='round', capped to the dtype's range and rounded to the nearest
value the dtype holds, ties to even: the nearest integer in an integer
dtype, the nearest float16 in float16. Infinities and NaN are values a
float dtype holds; an integer dtype holds neither.
"""

import math

import numba
import numpy
from ._numba_cache import _check_cache_loads


# How the kernels store a value: as it is; into an integer dtype; into
# float16 as its bits, since numba has no float16; or into float32 from a
# float64, an int32 or a uint32 track, counting what changes.
_AS_IS, _INTEGER, _HALF, _NARROW = 0, 1, 2, 3

_FLOAT32_MAX = float(numpy.finfo(numpy.float32).max)


@numba.njit(nogil=True, cache=True)
def _half_from_single(f):
	"""The float16 nearest float32 `f`, ties to even, as its bits, with
	whether `f` was capped and whether it was rounded, as
	`_half_from_double` gives them, from the bits of `f`."""

	x = numpy.int64(numpy.float32(f).view(numpy.uint32))
	sign = numpy.uint16((x >> 16) & 0x8000)
	x &= 0x7FFFFFFF
	if x >= 0x7F800000:
		return sign | numpy.uint16(0x7E00 if x > 0x7F800000 else 0x7C00), False, \
			False
	if x > 0x477FE000:
		return sign | numpy.uint16(0x7BFF), True, False
	if x >= 0x38800000:
		# A normal float16: rebias the exponent and round the 13 bits dropped
		# to nearest, ties to the even one.
		y = x - (112 << 23) + 0xFFF + ((x >> 13) & 1)
		return sign | numpy.uint16(y >> 13), False, (x & 0x1FFF) != 0
	# A subnormal float16 or zero, in steps of 2**-24: adding 0.5, whose
	# float32 step is 2**-24, rounds to one in float32's own arithmetic.
	a = abs(f)
	h = numpy.int64(numpy.float32(a + numpy.float32(0.5)).view(numpy.uint32)) - \
		0x3F000000
	return sign | numpy.uint16(h), False, numpy.float64(h) * 5.9604644775390625e-08 \
		!= numpy.float64(a)


@numba.njit(nogil=True, cache=True)
def _half_from_double(v):
	"""The float16 nearest float64 `v`, ties to even, as its bits, with
	whether `v` was capped and whether it was rounded. A finite value
	beyond 65504, the largest float16, is capped to +-65504; infinities and
	NaN are kept, and are neither. A value float32 holds, as every value of
	a float32 track does, is converted from its float32 bits; any other is
	scaled by powers of two, which is exact, so that one rint rounds once."""

	f = numpy.float32(v)
	if numpy.float64(f) == v or v != v:
		return _half_from_single(f)

	sign = numpy.uint16(0x8000) if math.copysign(1.0, v) < 0 else numpy.uint16(0)
	a = abs(v)
	if a > 65504.0:
		return sign | numpy.uint16(0x7BFF), True, False

	if a >= 6.103515625e-05:
		m, e = math.frexp(a)
		s = m * 2048.0
		r = numpy.rint(s)
		if r == 2048.0:
			r = 1024.0
			e += 1
		return sign | numpy.uint16(((e + 14) << 10) | (numpy.int64(r) - 1024)), \
			False, r != s

	s = a * 16777216.0
	r = numpy.rint(s)
	return sign | numpy.uint16(numpy.int64(r)), False, r != s


@numba.njit(nogil=True, cache=True)
def _cast_value(v, mode, low, high, cap):
	"""How float64 `v` is stored in mode `mode`, as (where, column, w): where
	is 0 to store w, 1 to store the dtype's largest value and 2 its
	smallest, and column the column of the counts it adds 1 to, 0 capped, 1
	rounded and 2 NaN into an integer dtype, which is stored as 0, or -1.
	`low` and `high` are the smallest and largest float64 an integer dtype
	holds, and `cap` whether float32 caps a value beyond its range. w is
	exact in the dtype, or, for float32, rounds to the float32 nearest `v`
	as it is stored; float16's is its bits. It takes and gives scalars so
	that a call per value costs about a nanosecond, where one that is
	passed arrays costs tens."""

	if mode == _INTEGER:
		if v > high:
			return 1, 0, 0.0
		if v < low:
			return 2, 0, 0.0
		if v != v:
			return 0, 2, 0.0
		w = numpy.rint(v)
		return 0, 1 if w != v else -1, w
	if mode == _HALF:
		h, capped, rounded = _half_from_double(v)
		return 0, 0 if capped else 1 if rounded else -1, numpy.float64(h)
	if mode == _NARROW:
		if v == v and abs(v) != numpy.inf and abs(v) > _FLOAT32_MAX:
			return 0, 0, math.copysign(_FLOAT32_MAX, v) if cap else v
		return 0, 1 if v == v and numpy.float64(numpy.float32(v)) != v else -1, v
	return 0, -1, v


@numba.njit(nogil=True, cache=True)
def _cast_row(dst, src, n, conv, ends, counts, slot):
	"""dst[:n] = src[:n], each value stored as `_cast_value` says, in one
	loop per mode with the counts kept in registers."""

	mode = conv[0]
	n_capped = 0
	n_rounded = 0
	n_nan = 0
	if mode == _INTEGER:
		low, high = conv[1], conv[2]
		low_out, high_out = ends[0], ends[1]
		zero = low_out - low_out
		for p in range(n):
			v = numpy.float64(src[p])
			if v > high:
				dst[p] = high_out
				n_capped += 1
			elif v < low:
				dst[p] = low_out
				n_capped += 1
			elif v != v:
				dst[p] = zero
				n_nan += 1
			else:
				w = numpy.rint(v)
				n_rounded += w != v
				dst[p] = w
	elif mode == _HALF:
		for p in range(n):
			h, capped, rounded = _half_from_double(numpy.float64(src[p]))
			dst[p] = h
			n_capped += capped
			n_rounded += rounded and not capped
	elif mode == _NARROW:
		cap = conv[3] != 0
		for p in range(n):
			v = numpy.float64(src[p])
			if v == v and abs(v) != numpy.inf and abs(v) > _FLOAT32_MAX:
				n_capped += 1
				dst[p] = math.copysign(_FLOAT32_MAX, v) if cap else v
			else:
				f = numpy.float32(v)
				n_rounded += v == v and numpy.float64(f) != v
				dst[p] = f
	else:
		for p in range(n):
			dst[p] = src[p]
	counts[slot, 0] += n_capped
	counts[slot, 1] += n_rounded
	counts[slot, 2] += n_nan


@numba.njit(nogil=True, cache=True)
def _cast_values(values, out, conv, ends, counts):
	"""out[i] = values[i] for every i, each stored as `_cast_value` says,
	counted in row 0 of `counts`."""

	_cast_row(out, values, values.shape[0], conv, ends, counts, int(0))


_CASTS = ('raise', 'round')


def _check_dtype(dtype):
	"""The `dtype` argument as a numpy dtype: an integer or float type."""

	if type(dtype).__module__ == 'torch':
		dtype = str(dtype).split('.')[-1]
	if dtype == 'bfloat16':
		raise ValueError("dtype must be an integer or float type, not "
			"bfloat16, which numpy does not have; read float32 and cast.")
	try:
		dtype = numpy.dtype(dtype)
	except TypeError:
		raise TypeError("dtype is not a dtype: {!r}.".format(dtype)) from None
	# longdouble is refused where it is 64 bits too, as on Windows and on
	# macOS on arm64, since the kernels do not take it.
	if dtype.kind not in 'iuf' or dtype.itemsize > 8 or dtype.char == 'g':
		raise ValueError("dtype must be an integer or float type of at most "
			"64 bits, not {}.".format(dtype))
	if not dtype.isnative:
		raise ValueError("dtype must be in the machine's byte order, not {}."
			.format(dtype.str))

	return dtype


def _check_cast(cast):
	if not isinstance(cast, str) or cast not in _CASTS:
		raise ValueError("cast must be 'raise' or 'round', not {!r}.".format(
			cast))

	return cast


def _bounds(dtype):
	"""The largest and smallest float64 in the range of integer `dtype`,
	which the kernels compare values with before rounding them."""

	info = numpy.iinfo(dtype)
	hi = numpy.float64(info.max)
	if int(hi) > info.max:
		hi = numpy.nextafter(hi, 0.0)

	return numpy.float64(info.min), hi


class _Conversion:
	"""How the values of a read are stored in `dtype`.

	`mode` is the kernels' mode, `view` the dtype the kernels write into
	(uint16 for float16), and `lo`, `hi`, `lo_out` and `hi_out` the bounds
	of an integer dtype, as float64 and as values of the dtype, which the
	other modes do not use. `conv` and `ends` are the arrays
	`_cast_row` takes. `narrow` asks for the float32 mode, which stores
	a float32 as `_AS_IS` does but counts what it rounds, and `cap`, with
	cast='round', caps a float beyond its range.
	"""

	def __init__(self, dtype, narrow=False, cap=True):
		self.dtype = dtype
		self.view = dtype
		self.lo = self.hi = numpy.float64(0)
		if dtype.kind in 'iu':
			self.mode = _INTEGER
			self.lo, self.hi = _bounds(dtype)
			info = numpy.iinfo(dtype)
			self.lo_out, self.hi_out = dtype.type(info.min), dtype.type(info.max)
		elif dtype == numpy.float16:
			self.mode = _HALF
			self.view = numpy.dtype(numpy.uint16)
			self.lo_out = self.hi_out = numpy.uint16(0)
		else:
			self.mode = _NARROW if narrow and dtype == numpy.float32 else _AS_IS
			self.lo_out = self.hi_out = dtype.type(0)

		self.conv = numpy.array([self.mode, self.lo, self.hi, 1.0 if cap else
			0.0], dtype=numpy.float64)
		self.ends = numpy.array([self.lo_out, self.hi_out], dtype=self.view)

	def store(self, value):
		"""`value`, a float, as the kernels store it, with whether it was
		capped and whether it was rounded."""

		value = numpy.float64(value)
		if self.mode == _INTEGER:
			if numpy.isnan(value):
				raise ValueError("NaN")
			if value > self.hi:
				return self.hi_out, True, False
			if value < self.lo:
				return self.lo_out, True, False
			w = numpy.rint(value)
			return self.dtype.type(w), False, bool(w != value)

		if self.mode == _HALF:
			top = numpy.float64(numpy.finfo(numpy.float16).max)
			if numpy.isfinite(value) and abs(value) > top:
				return numpy.float16(numpy.copysign(top, value)).view(
					numpy.uint16), True, False
			half = numpy.float16(value)
			return half.view(numpy.uint16), False, bool(numpy.isfinite(value) and
				half != value)

		stored = self.dtype.type(value)
		return stored, False, bool(numpy.isfinite(value) and stored != value)

	def flags(self, *values):
		"""The capped and rounded flags of each value, one row each, as the
		kernels take them."""

		return numpy.array([self.store(v)[1:] for v in values],
			dtype=numpy.int64)

	def kernel_out(self, out):
		"""`out` as the kernels write into it."""

		return out.view(self.view)


_check_cache_loads(globals())
