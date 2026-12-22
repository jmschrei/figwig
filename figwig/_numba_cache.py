# _numba_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
numba's on-disk cache, with each entry checked against its key when it is
loaded.

numba saves an entry by reading the cache's index, taking the first data
file number the index does not use, and writing the index and then the
data file, with no lock between processes. Two processes that save two
signatures of one kernel at once can take the same number; when the index
of one and the data file of the other are the ones left, the index gives
one signature the machine code of the other. A process that loads that
signature then fails: a kernel that calls it fails its typing when it is
compiled, and a call of it fails to unbox its arguments, until the cache is
cleared. The kernels' caches here pass over an entry whose code is for
another signature, so that numba compiles the signature again, and its save
writes the right code over that entry's data file.
"""

import numba

from numba.core import sigutils
from numba.core.caching import FunctionCache
from numba.core.typing.templates import Signature


class _CheckedCache(FunctionCache):
	"""numba's cache of a kernel, loading an entry only when the code it
	holds is for the signature it is filed under."""

	def _load_overload(self, sig, target_context):
		if not self._enabled:
			return None
		key = self._index_key(sig, target_context.codegen())
		data = self._cache_file.load(key)
		if data is None or not _holds(data, sig):
			return None
		return self._impl.rebuild(target_context, data)


def _holds(data, sig):
	"""Whether a cache entry's reduced compile result is for `sig`. An entry
	whose signature cannot be found is taken as it is."""

	held = None
	if isinstance(data, tuple):
		held = next((x for x in data if isinstance(x, Signature)), None)
	if held is None:
		return True
	args, return_type = sigutils.normalize_signature(sig)
	return tuple(held.args) == tuple(args) and (return_type is None or
		held.return_type == return_type)


# The parts of numba's cache that _CheckedCache._load_overload uses.
_PARTS = ('_load_overload', '_index_key', '_impl', '_cache_file', '_enabled')


def _checked(dispatcher):
	"""`dispatcher`, with its cache checking each entry it loads, where it
	has numba's cache of a kernel; returns it."""

	cache = getattr(dispatcher, '_cache', None)
	if type(cache) is FunctionCache and all(hasattr(cache, part) for part in
			_PARTS):
		cache.__class__ = _CheckedCache
	return dispatcher


def _check_cache_loads(namespace):
	"""Make every kernel in a module's namespace check the entries its cache
	loads. A module calls it on `globals()` after its last kernel."""

	for value in list(namespace.values()):
		if isinstance(value, numba.core.dispatcher.Dispatcher):
			_checked(value)
