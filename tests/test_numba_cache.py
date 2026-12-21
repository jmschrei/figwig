# test_numba_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import os
import sys
import glob
import pickle
import subprocess
import textwrap

import importlib
import pkgutil

import numba
import pytest

import figwig
import figwig._indexed
import figwig.bam2bw

from numba.core.typing.templates import Signature

from figwig._numba_cache import _CheckedCache


###
# Every kernel's cache checks what it loads
###


LAZY_KERNELS = [figwig._indexed._last_record_kernel, figwig._indexed._runs_kernel,
	figwig._indexed._dense_kernel, figwig._indexed._sparse_kernel,
	figwig.bam2bw._bam_kernel, figwig.bam2bw._bgzf_kernel,
	figwig.bam2bw._inflate_kernel, figwig.bam2bw._interval_scanner]


@pytest.mark.skipif(os.environ.get('NUMBA_DISABLE_JIT') == '1', reason="no "
	"kernels are compiled with NUMBA_DISABLE_JIT=1")
def test_every_cached_kernel_checks_what_its_cache_loads():
	"""The kernels of every module of figwig that imports here, and those
	compiled on their first use, load their cache entries through
	_CheckedCache."""

	kernels = []
	for info in pkgutil.walk_packages(figwig.__path__, 'figwig.'):
		try:
			module = importlib.import_module(info.name)
		except ImportError:
			# A module of an extra that is not installed, such as cupy's.
			continue
		kernels += [value for value in vars(module).values() if isinstance(value,
			numba.core.dispatcher.Dispatcher) and value.__module__ == module.__name__]
	# A lazy kernel is None where the library it calls is absent, as
	# libdeflate can be.
	kernels += [kernel for kernel in (get() for get in LAZY_KERNELS) if kernel
		is not None]

	assert len(kernels) > 100
	for kernel in kernels:
		assert type(kernel._cache) is _CheckedCache, kernel.py_func.__name__


###
# An entry filed under another signature
###


# A kernel cached in its own file, with a caller, so that a test can file one
# signature's entry under another's, as two processes saving at once can.
KERNEL_SOURCE = '''
import numba

from figwig._numba_cache import _check_cache_loads


@numba.njit(cache=True)
def twice(x):
	return x.sum() * 2


@numba.njit(cache=True)
def twice_plus_one(x):
	return twice(x) + 1


_check_cache_loads(globals())
'''


def run_kernel(tmp_path, code):
	"""Run `code` in a new process with the kernel's module importable and
	the cache under tmp_path; returns what it prints."""

	env = dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / 'cache'),
		PYTHONPATH=os.pathsep.join([str(tmp_path)] + [p for p in os.environ.get(
		'PYTHONPATH', '').split(os.pathsep) if p]))
	result = subprocess.run([sys.executable, '-c', textwrap.dedent(code)],
		env=env, capture_output=True, text=True, cwd=str(tmp_path), timeout=600)
	assert result.returncode == 0, result.stderr
	return result.stdout


def entries_of(tmp_path, name):
	"""The index of kernel `name`'s cache: its path, numba's version tag,
	its source stamp, and its entries, key to data file name."""

	index, = glob.glob(str(tmp_path / 'cache' / '**' / ('*.' + name + '-*.nbi')),
		recursive=True)
	with open(index, 'rb') as f:
		version = pickle.load(f)
		stamp, overloads = pickle.loads(f.read())
	return index, version, stamp, overloads


def held_signature(index, name):
	"""The argument types of the code in data file `name`, beside `index`."""

	with open(os.path.join(os.path.dirname(index), name), 'rb') as f:
		data = pickle.load(f)
	held, = [x for x in data if isinstance(x, Signature)]
	return tuple(held.args)


@pytest.mark.skipif(os.environ.get('NUMBA_DISABLE_JIT') == '1', reason="no "
	"kernels are cached with NUMBA_DISABLE_JIT=1")
def test_an_entry_filed_under_another_signature_is_compiled_again(tmp_path,
	monkeypatch):
	"""Two entries whose data files are swapped in the index, so that each
	signature is filed with the other's code, are passed over: a call of
	each and a caller compiled fresh give the right values, and the entries
	are written again with their own code."""

	# Reading an entry's signature here imports the kernel's module.
	(tmp_path / 'cached_kernel.py').write_text(KERNEL_SOURCE)
	monkeypatch.syspath_prepend(str(tmp_path))
	run_kernel(tmp_path, '''
		import numpy, cached_kernel
		cached_kernel.twice(numpy.ones(3, dtype=numpy.int32))
		cached_kernel.twice(numpy.ones(3, dtype=numpy.float64))
	''')

	index, version, stamp, overloads = entries_of(tmp_path, 'twice')
	keys = sorted(overloads, key=str)
	assert len(keys) == 2
	names = [overloads[key] for key in keys]
	overloads[keys[0]], overloads[keys[1]] = names[1], names[0]
	with open(index, 'wb') as f:
		pickle.dump(version, f, protocol=-1)
		f.write(pickle.dumps((stamp, overloads), protocol=-1))
	for key in keys:
		assert held_signature(index, overloads[key]) != tuple(key[0])

	out = run_kernel(tmp_path, '''
		import numpy, cached_kernel
		print(cached_kernel.twice_plus_one(numpy.ones(3, dtype=numpy.int32)))
		print(cached_kernel.twice(numpy.ones(3, dtype=numpy.float64)))
		print(cached_kernel.twice(numpy.ones(3, dtype=numpy.int32)))
	''')
	assert out.split() == ['7', '6.0', '6']

	index, version, stamp, overloads = entries_of(tmp_path, 'twice')
	assert len(overloads) == 2
	for key, name in overloads.items():
		assert held_signature(index, name) == tuple(key[0])
