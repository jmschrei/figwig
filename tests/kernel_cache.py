# kernel_cache.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
Fill numba's on-disk cache before the tests run, and keep it between CI runs.

Compiling figwig's kernels from scratch takes about ten times as long as the
tests do once they are compiled, and most of it is the kernels that read a
figwig file, which are compiled for each type of output. pytest-xdist's
workers would compile many of them twice, at the same time.

	python tests/kernel_cache.py compile cast|rest [-j N]
	python tests/kernel_cache.py key
	python tests/kernel_cache.py prune CACHE_DIR

`compile` compiles those kernels, each once, on N processes (every core by
default) for the tests marked `cast` or for the rest of them. A type left out
here is compiled by the first test that reads it.

`key` prints a hash of the source of every kernel and of this file. `prune` deletes from a cache
the kernels whose source has changed since they were compiled. numba compares
only the file a kernel is written in, and a kernel holds the code of the
kernels it calls and the values of the constants it uses, so `prune` also
compares every file of figwig that file imports, directly or not. These two use
the standard library alone, to run before figwig is installed.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import sys


SOURCE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(
	__file__))), 'figwig')

# The file of a cache that holds the hashes its kernels were compiled at.
MANIFEST = 'sources.json'


###
# The source each kernel was compiled from
###


def imported_modules(source):
	"""The modules of figwig that `source`, the text of one of them, imports
	anywhere in it. Names that are not modules may be among them."""

	found = set()
	for node in ast.walk(ast.parse(source)):
		if isinstance(node, ast.Import):
			names = [alias.name for alias in node.names]
		elif isinstance(node, ast.ImportFrom):
			module = ('figwig.' if node.level else '') + (node.module or '')
			names = [module.rstrip('.') + '.' + alias.name for alias in node.names]
		else:
			continue
		found |= {name.split('.')[1] for name in names if name.startswith(
			'figwig.')}
	return found


def source_hashes(directory=SOURCE):
	"""{module: hash of its source and of every module it imports, directly or
	through others}, for the modules in `directory`."""

	sources = {}
	for name in sorted(os.listdir(directory)):
		if name.endswith('.py'):
			with open(os.path.join(directory, name), 'rb') as f:
				sources[name[:-3]] = f.read()
	imports = {name: imported_modules(source) & set(sources) for name, source in
		sources.items()}

	hashes = {}
	for name in sources:
		reached, left = set(), [name]
		while left:
			module = left.pop()
			if module not in reached:
				reached.add(module)
				left.extend(imports[module])
		digest = hashlib.sha256()
		for module in sorted(reached):
			digest.update(module.encode() + hashlib.sha256(sources[module]).digest())
		hashes[name] = digest.hexdigest()
	return hashes


def kernels_key(directory=SOURCE):
	"""A hash of the source of every module that compiles a kernel, and of this
	file, whose TASKS say which are compiled."""

	with open(os.path.abspath(__file__), 'rb') as f:
		digest = hashlib.sha256(f.read())
	for name, value in sorted(source_hashes(directory).items()):
		with open(os.path.join(directory, name + '.py'), encoding='utf-8') as f:
			if re.search(r'\b(njit|_jit)\b', f.read()):
				digest.update((name + value).encode())
	return digest.hexdigest()


def prune(cache, directory=SOURCE):
	"""Delete the entries of `cache` compiled from source other than that in
	`directory`, and record the hashes of the source there. Returns the number
	of files kept and deleted."""

	hashes = source_hashes(directory)
	manifest = os.path.join(cache, MANIFEST)
	compiled = {}
	if os.path.exists(manifest):
		with open(manifest) as f:
			compiled = json.load(f)

	n_kept, n_deleted = 0, 0
	for folder, _, names in os.walk(cache):
		for name in names:
			# numba names an entry <module>.<kernel>-<line>.<python>.nbi, or
			# .<number>.nbc, in a folder named for the package.
			if not name.endswith(('.nbi', '.nbc')):
				continue
			module = name.split('.')[0]
			if module in hashes and compiled.get(module) == hashes[module]:
				n_kept += 1
			else:
				os.remove(os.path.join(folder, name))
				n_deleted += 1

	os.makedirs(cache, exist_ok=True)
	with open(manifest, 'w') as f:
		json.dump(hashes, f, indent=1)
	return n_kept, n_deleted


###
# Compiling the kernels
###


CAST_DTYPES = ['int8', 'uint64', 'int32', 'uint32', 'uint8', 'int16', 'uint16']
DTYPES = ['float32', 'float64', 'int32', 'uint32', 'uint16', 'int16', 'uint8',
	'int64']

# What each part of the tests compiles, the slowest first: a name of a function
# below and the type it reads into. float16 is stored as uint16 is.
TASKS = {
	'cast': [('cast', dtype) for dtype in CAST_DTYPES] + [('entries', None)] + [
		('read', dtype) for dtype in ('int32', 'float64')],
	'rest': [('add', dtype) for dtype in ('int64', 'float32')] + [('read', dtype)
		for dtype in DTYPES] + [('entries', None), ('csr', None)],
}


def compile_one(task):
	"""Compile the kernels of one of TASKS by reading a small file, in either
	order, that it writes for the purpose."""

	import tempfile

	import numpy

	import figwig

	kind, dtype = task
	values = numpy.zeros((1, 2, 100))
	values[0, :, 10:40] = 3
	starts = [0, 30]
	with tempfile.TemporaryDirectory() as folder:
		for order in ('positions', 'tracks'):
			path = os.path.join(folder, order + '.fw')
			figwig.write_figwig(path, {'chr1': 100}, [{'name': 'a', 'dtype':
				'float64' if kind == 'cast' else 'uint8'}, {'name': 'b', 'dtype':
				'uint8'}], 'chr1', [0], values, tile=32, order=order, n_jobs=1)
			reader = figwig.FigWigReader(path)
			if kind == 'read':
				reader.read('chr1', starts, 50, dtype=dtype, n_jobs=1)
			elif kind == 'cast':
				reader.read('chr1', starts, 50, dtype=dtype, cast='round',
					return_counts=True, n_jobs=1)
			elif kind == 'add':
				reader.read('chr1', starts, 50, labels=[0, 0], dtype=dtype,
					n_jobs=1)
				reader.sums('chr1', starts, [40, 90], tracks=[0, 1], paired=True,
					dtype=dtype, n_jobs=1)
			else:
				reader.read('chr1', starts, 50, sparse='csr' if kind == 'csr' else
					True, n_jobs=1)
	return task


def compile_part(part, n_processes):
	import concurrent.futures
	import time

	start = time.perf_counter()
	with concurrent.futures.ProcessPoolExecutor(n_processes) as pool:
		futures = [pool.submit(compile_one, task) for task in TASKS[part]]
		for future in concurrent.futures.as_completed(futures):
			print('{:6.1f} s  {}'.format(time.perf_counter() - start,
				' '.join(filter(None, future.result()))), flush=True)


def main(argv=None):
	parser = argparse.ArgumentParser(description="Fill numba's cache for the "
		"tests, and keep it between CI runs.")
	commands = parser.add_subparsers(dest='command', required=True)
	command = commands.add_parser('compile')
	command.add_argument('part', choices=sorted(TASKS))
	command.add_argument('-j', type=int, default=os.cpu_count())
	commands.add_parser('key')
	commands.add_parser('prune').add_argument('cache')
	args = parser.parse_args(argv)

	if args.command == 'compile':
		compile_part(args.part, args.j)
	elif args.command == 'key':
		print(kernels_key())
	else:
		print("kept {} files of numba's cache and deleted {}".format(*prune(
			args.cache)))


if __name__ == '__main__':
	sys.exit(main())
