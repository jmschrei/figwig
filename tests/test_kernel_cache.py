# test_kernel_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import os

import pytest

from .kernel_cache import SOURCE
from .kernel_cache import imported_modules
from .kernel_cache import kernels_key
from .kernel_cache import prune
from .kernel_cache import source_hashes


# d compiles nothing, a calls a kernel of b, and b uses a constant of c.
MODULES = {
	'a': "from .b import kernel\n\n@numba.njit\ndef f():\n\treturn kernel()\n",
	'b': "import numba\n\ndef late():\n\tfrom . import c\n\n@numba.njit\n"
		"def kernel():\n\treturn 1\n",
	'c': "N = 1\n",
	'd': "import numpy\n",
	'e': "from .bam2bw import _jit\n\nkernel = _jit(len)\n",
}
ENTRIES = ['a.f-3.py312.nbi', 'a.f-3.py312.1.nbc', 'b.kernel-6.py312.nbi',
	'b.kernel-6.py312.1.nbc', 'e.len-1.py312.nbi']


@pytest.fixture
def package(tmp_path):
	folder = tmp_path / 'package'
	folder.mkdir()
	for name, text in MODULES.items():
		(folder / (name + '.py')).write_text(text)
	return folder


@pytest.fixture
def cache(tmp_path, package):
	"""A cache compiled from `package` as it is."""

	folder = tmp_path / 'cache'
	assert prune(folder, package) == (0, 0)
	(folder / 'figwig_0123').mkdir()
	for name in ENTRIES:
		(folder / 'figwig_0123' / name).write_text('')
	return folder


def left(cache):
	return sorted(os.listdir(cache / 'figwig_0123'))


@pytest.mark.parametrize('source, expected', [
	("from .a import f", {'a'}), ("from . import a, b", {'a', 'b'}),
	("from figwig.a import f", {'a'}), ("import figwig.a", {'a'}),
	("def f():\n\tfrom .a import g", {'a'}), ("import numpy\nimport figwig",
	set()), ("from numpy import a", set())])
def test_imported_modules(source, expected):
	assert imported_modules(source) == expected


def test_a_module_that_calls_anothers_kernels_has_its_source_in_its_hash():
	"""What figwig's own files import is found: the reading kernels call the
	casts, which call nothing."""

	hashes = source_hashes()
	assert set(hashes) == {name[:-3] for name in os.listdir(SOURCE) if
		name.endswith('.py')}
	with open(os.path.join(SOURCE, '_figwig_kernels.py'), encoding='utf-8') as f:
		assert '_cast' in imported_modules(f.read())


@pytest.mark.parametrize('changed, deleted', [('a', 'a'), ('b', 'ab'), ('c',
	'ab'), ('d', ''), ('e', 'e')])
def test_prune_deletes_what_was_compiled_from_changed_source(package, cache,
	changed, deleted):
	path = package / (changed + '.py')
	path.write_text(path.read_text() + '# changed\n')
	kept = sorted(name for name in ENTRIES if name[0] not in deleted)
	assert prune(cache, package) == (len(kept), len(ENTRIES) - len(kept))
	assert left(cache) == kept
	# What is left was compiled from the source as it is now.
	assert prune(cache, package) == (len(kept), 0)


def test_prune_keeps_a_cache_of_unchanged_source(package, cache):
	assert prune(cache, package) == (len(ENTRIES), 0)
	assert left(cache) == sorted(ENTRIES)


def test_prune_empties_a_cache_without_a_record_of_its_source(package, cache):
	(cache / 'sources.json').unlink()
	assert prune(cache, package) == (0, len(ENTRIES))


def test_prune_deletes_kernels_of_modules_that_are_gone(package, cache):
	(package / 'e.py').unlink()
	assert prune(cache, package) == (len(ENTRIES) - 1, 1)


@pytest.mark.parametrize('changed, same', [('a', False), ('b', False), ('c',
	False), ('d', True), ('e', False)])
def test_key_changes_with_the_source_of_kernels_alone(package, changed, same):
	before = kernels_key(package)
	path = package / (changed + '.py')
	path.write_text(path.read_text() + '# changed\n')
	assert (kernels_key(package) == before) == same
