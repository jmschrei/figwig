# _cast.py
# Author: Jacob Schreiber <jmschreiber91@gmail.com>

"""The dtypes a read can return its values in, and how a value is stored in
one, shared by the bigWig and the figwig file readers.

A value is stored as it is in a float dtype that holds it, and otherwise,
with cast='round', capped to the dtype's range and rounded to the nearest
value the dtype holds, ties to even: the nearest integer in an integer
dtype, the nearest float16 in float16. Infinities and NaN are values a
float dtype holds; an integer dtype holds neither.
"""

import numpy


# How the kernels store a value: as it is, into an integer dtype, or into
# float16 as its bits, since numba has no float16.
_AS_IS, _INTEGER, _HALF = 0, 1, 2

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
	if dtype.kind not in 'iuf' or dtype.itemsize > 8:
		raise ValueError("dtype must be an integer or float type of at most "
			"64 bits, not {}.".format(dtype))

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
	other modes do not use.
	"""

	def __init__(self, dtype):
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
			self.mode = _AS_IS
			self.lo_out = self.hi_out = dtype.type(0)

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
