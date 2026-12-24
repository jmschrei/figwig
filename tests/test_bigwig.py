# test_bigwig.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import os
import re
import sys
import copy
import zlib
import pickle
import shutil
import signal
import struct
import types
import pathlib
import warnings
import threading
import subprocess

import numpy
import pytest
import pybigtools

import figwig
import figwig._isal
import figwig._cast
import figwig._kernels

from figwig import BigWigReader
from figwig import read_bigwig

from .writers import write_bigwig
from .writers import write_raw_bigwig


@pytest.fixture(autouse=True, params=['isal', 'zlib'] if
	figwig._isal._isal_functions() is not None else ['zlib'])
def default_engine(request, monkeypatch):
	"""Run every test with the default engine both on ISA-L, where it can be
	called from numba, and on zlib, as without the isal package."""

	if request.param == 'zlib':
		monkeypatch.setattr(figwig._isal, '_isal_functions', lambda: None)
	return request.param


def reference(path, chroms, starts, width, missing=0.0):
	"""pybigtools 0.2.5's values() for each window, cast to float32."""

	bw = pybigtools.open(path)
	out = numpy.empty((len(starts), width), dtype=numpy.float32)
	scratch = numpy.empty(width, dtype=numpy.float64)
	names = [chroms] * len(starts) if isinstance(chroms, str) else chroms
	for j, (name, start) in enumerate(zip(names, starts)):
		bw.values(name, int(start), int(start) + width, missing=float(missing),
			arr=scratch)
		out[j] = scratch
	return out


def pickle_round_trip(obj):
	return pickle.loads(pickle.dumps(obj))


def assert_identical(a, b):
	"""The same NaN positions, and the same bits everywhere else."""

	assert a.shape == b.shape and a.dtype == b.dtype
	nan_a, nan_b = numpy.isnan(a), numpy.isnan(b)
	numpy.testing.assert_array_equal(nan_a, nan_b)
	numpy.testing.assert_array_equal(a.view(numpy.uint32)[~nan_a],
		b.view(numpy.uint32)[~nan_b])


def random_windows(rng, chroms, n, width):
	"""Windows that start inside their chromosome; some run past its end."""

	names = numpy.array(list(chroms))
	picked = rng.choice(names, size=n)
	lengths = numpy.array([chroms[name] for name in picked])
	return picked, rng.integers(0, lengths).astype(numpy.int64)


###
# Values
###

@pytest.mark.parametrize('fixture', ['dense_bw', 'sparse_bw', 'deep_bw'])
@pytest.mark.parametrize('width', [1, 7, 1000])
def test_read_matches_pybigtools(request, fixture, width, batching):
	path, chroms = request.getfixturevalue(fixture)
	rng = numpy.random.default_rng(width)
	names, starts = random_windows(rng, chroms, 3000, width)

	X = BigWigReader(path).read(names, starts, width)
	assert_identical(X, reference(path, list(names), starts, width))


def test_read_matches_pybigtools_at_chromosome_edges(dense_bw, batching):
	path, chroms = dense_bw
	names, starts = [], []
	for name, length in chroms.items():
		for start in [0, 1, length - 1000, length - 999, length - 1]:
			names.append(name)
			starts.append(max(0, start))

	X = BigWigReader(path).read(names, starts, 1000)
	assert_identical(X, reference(path, names, starts, 1000))


def test_bigwig_without_data_reads_as_missing(tmp_path):
	"""A bigWig whose header points to no data index, as BigWigWriter
	writes for a track with no values, opens and reads every window as
	`missing`, with no warning, since its chromosomes are there."""

	path = tmp_path / 'empty.bw'
	with figwig.BigWigWriter(path, {'chr1': 1000, 'chr2': 500}):
		pass
	reader = BigWigReader(path)
	assert reader.chrom_sizes == {'chr1': 1000, 'chr2': 500}
	y = reader.read(['chr1', 'chr2'], [0, 490], 20, missing=7.0)
	assert y.shape == (2, 20) and (y[0] == 7).all() and (y[1, :10] == 7).all()
	assert numpy.isnan(y[1, 10:]).all()
	assert (read_bigwig([path, path], 'chr1', [5], 3) == 0).all()
	assert (reader.read('absent', [0], 4, missing=1, absent='zero') == 1).all()
	with pytest.raises(ValueError, match='chromosomes not in'):
		reader.read('absent', [0], 4)


def test_past_chromosome_end_is_nan(dense_bw):
	path, chroms = dense_bw
	length = chroms['chrM']
	X = BigWigReader(path).read('chrM', [length - 10, length + 3], 20)

	assert not numpy.isnan(X[0, :10]).any()
	assert numpy.isnan(X[0, 10:]).all()
	assert numpy.isnan(X[1]).all()


@pytest.mark.parametrize('oob', [0.0, -1.0, 3, numpy.float32(2.5)])
def test_past_chromosome_end_is_oob(dense_bw, oob):
	"""`oob` fills the bases past the end of a chromosome, and nothing else,
	in both readers; a window on an absent chromosome stays `missing`."""

	path, chroms = dense_bw
	length = chroms['chrM']
	X = BigWigReader(path).read('chrM', [length - 10, length + 3], 20)
	Y = BigWigReader(path).read('chrM', [length - 10, length + 3], 20,
		oob=oob)
	assert_identical(Y[0, :10], X[0, :10])
	assert (Y[0, 10:] == numpy.float32(oob)).all()
	assert (Y[1] == numpy.float32(oob)).all()

	Z = read_bigwig([path, path], 'chrM', [length - 10], 20, oob=oob)
	assert_identical(Z[0, 0], Y[0])
	assert_identical(Z[0, 1], Y[0])

	W = read_bigwig(path, 'absent', [0], 4, missing=1, oob=oob, absent='zero')
	assert (W == 1).all()

	with pytest.raises(TypeError, match='oob must be a number'):
		read_bigwig(path, 'chrM', [0], 4, oob='nan')


def test_uncovered_bases_are_zero(tmp_path):
	path = tmp_path / 'gaps.bw'
	write_bigwig(path, {'chr1': 1000}, [('chr1', 100, 110, 2.5),
		('chr1', 500, 501, -1.0)])

	X = BigWigReader(path).read('chr1', [95, 495], 20)
	numpy.testing.assert_array_equal(X[0], [0] * 5 + [2.5] * 10 + [0] * 5)
	numpy.testing.assert_array_equal(X[1], [0] * 5 + [-1.0] + [0] * 14)


def test_special_values(tmp_path):
	path = tmp_path / 'special.bw'
	values = [numpy.nan, numpy.inf, -numpy.inf, -0.0, 1e-45, 3.4e38, -3.4e38]
	entries = [('chr1', 10 * i, 10 * i + 5, float(v)) for i, v in enumerate(values)]
	write_bigwig(path, {'chr1': 1000}, entries)

	starts = numpy.arange(0, 100, 3)
	X = BigWigReader(path).read('chr1', starts, 25)
	assert_identical(X, reference(str(path), 'chr1', starts, 25))

	# An interval whose value is NaN covers nothing, so its bases are 0,
	# unless keep_nan asks for the NaN.
	numpy.testing.assert_array_equal(BigWigReader(path).read('chr1', [0], 5)[0],
		0)
	assert numpy.isnan(BigWigReader(path).read('chr1', [0], 5, keep_nan=True)[
		0]).all()
	assert numpy.isnan(read_bigwig([path, path], 'chr1', [0], 5,
		keep_nan=True)).all()
	assert numpy.signbit(BigWigReader(path).read('chr1', [30], 1)[0, 0])


@pytest.mark.parametrize('kind', [1, 2, 3])
@pytest.mark.parametrize('compress', [True, False])
def test_section_types(tmp_path, kind, compress, batching):
	rng = numpy.random.default_rng(kind)
	chroms = {'chr1': 50_000, 'chr2': 20_000}
	sections = []
	for name, length in chroms.items():
		for s in range(1000, length - 2000, 3000):
			if kind == 1:
				items, position = [], s
				for _ in range(40):
					end = position + int(rng.integers(1, 30))
					items.append((position, end, float(rng.normal())))
					position = end + int(rng.integers(0, 20))
				sections.append((name, 1, 0, 0, items))
			elif kind == 2:
				span = int(rng.integers(1, 9))
				gaps = rng.integers(0, 5, size=40)
				positions = s + numpy.cumsum(span + gaps) - span - gaps[0]
				items = [(int(p), float(rng.normal())) for p in positions]
				sections.append((name, 2, 0, span, items))
			else:
				span = int(rng.integers(1, 6))
				step = span + int(rng.integers(0, 4))
				sections.append((name, 3, step, span, (s, [float(v) for v in
					rng.normal(size=60)])))

	path = str(tmp_path / 'sections.bw')
	write_raw_bigwig(path, chroms, sections, compress=compress)

	names, starts = random_windows(rng, chroms, 2000, 300)
	X = BigWigReader(path).read(names, starts, 300)
	assert_identical(X, reference(path, list(names), starts, 300))
	assert (X[~numpy.isnan(X)] != 0).any()


###
# Arguments
###

def test_n_jobs_does_not_change_output(sparse_bw, batching):
	path, chroms = sparse_bw
	names, starts = random_windows(numpy.random.default_rng(3), chroms, 5000, 500)
	bw = BigWigReader(path)

	X = bw.read(names, starts, 500, n_jobs=1)
	for n_jobs in [2, 3, 8, 16, -1]:
		assert_identical(bw.read(names, starts, 500, n_jobs=n_jobs), X)


def test_n_jobs_every_cpu(dense_bw, monkeypatch):
	"""n_jobs=-1 is every CPU the process may use."""

	# The threads a read asks the shared pool for, which is kept between
	# reads, so a new pool's size would not show them.
	sizes = []
	pool = figwig.bigwig._shared_pool

	def recorder(n_threads):
		sizes.append(n_threads)
		return pool(n_threads)

	monkeypatch.setattr(figwig.bigwig, '_shared_pool', recorder)
	monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 1)
	monkeypatch.setattr(figwig.bigwig, '_cpu_count', lambda: 3)
	BigWigReader(dense_bw[0]).read('chr1', numpy.arange(0, 240_000, 1000), 100,
		n_jobs=-1)
	assert sizes == [3]


def test_cpu_count(monkeypatch):
	"""The CPUs in the process's affinity mask where the platform has one,
	as Linux does, and every CPU where it does not, as on macOS and
	Windows."""

	if hasattr(os, 'sched_getaffinity'):
		assert figwig.bigwig._cpu_count() == len(os.sched_getaffinity(0))
		monkeypatch.delattr(os, 'sched_getaffinity')

	assert figwig.bigwig._cpu_count() == os.cpu_count()


def test_order_and_repeats(dense_bw, batching):
	path, chroms = dense_bw
	rng = numpy.random.default_rng(4)
	names, starts = random_windows(rng, chroms, 1000, 200)
	names = numpy.concatenate([names, names[:300]])
	starts = numpy.concatenate([starts, starts[:300] + 1])

	bw = BigWigReader(path)
	X = bw.read(names, starts, 200)
	order = rng.permutation(len(starts))
	assert_identical(bw.read(names[order], starts[order], 200), X[order])


def test_chroms_forms(dense_bw):
	path, _ = dense_bw
	starts = numpy.array([5, 1000, 70_000])
	bw = BigWigReader(path)

	X = bw.read('chr2', starts, 50)
	assert_identical(bw.read(['chr2'] * 3, starts, 50), X)
	assert_identical(bw.read(numpy.array(['chr2'] * 3), starts, 50), X)
	assert_identical(bw.read(numpy.array(['chr2'] * 3, dtype=object), starts,
		50), X)
	assert_identical(bw.read('chr2', starts.tolist(), 50), X)
	assert_identical(bw.read('chr2', starts.astype(numpy.uint32), 50), X)


def test_out(dense_bw):
	path, _ = dense_bw
	bw = BigWigReader(path)
	out = numpy.full((2, 30), 7, dtype=numpy.float32)

	result = bw.read('chr1', [0, 100], 30, out=out)
	assert result is out
	assert_identical(out, bw.read('chr1', [0, 100], 30))

	# A read-only array raised numba's TypingError, and a list AttributeError.
	read_only = numpy.empty((2, 30), dtype=numpy.float32)
	read_only.flags.writeable = False
	for bad in [numpy.empty((3, 30), dtype=numpy.float32),
			numpy.empty((2, 30), dtype=numpy.float64),
			numpy.empty((30, 2), dtype=numpy.float32).T, read_only]:
		with pytest.raises(ValueError, match='out must be a writeable'):
			bw.read('chr1', [0, 100], 30, out=bad)

	with pytest.raises(TypeError, match='out must be a numpy array, not list'):
		bw.read('chr1', [0, 100], 30, out=[[0.0] * 30] * 2)


@pytest.mark.parametrize('chroms', [[], 'chr1'])
@pytest.mark.parametrize('starts', [numpy.empty(0, dtype=numpy.int64), [], ()],
	ids=['array', 'list', 'tuple'])
def test_no_windows(dense_bw, chroms, starts):
	"""An empty list of starts is float64 to numpy, and was refused as not
	being integers."""

	X = BigWigReader(dense_bw[0]).read(chroms, starts, 10)
	assert X.shape == (0, 10) and X.dtype == numpy.float32


@pytest.mark.parametrize('kwargs, error, match', [
	({'width': 0}, ValueError, 'width must be at least 1'),
	({'width': -3}, ValueError, 'width must be at least 1'),
	({'width': 1.5}, TypeError, 'width must be an integer'),
	({'width': True}, TypeError, 'width must be an integer'),
	({'width': '10'}, TypeError, 'width must be an integer'),
	({'n_jobs': 0}, ValueError, r'n_jobs must be at least 1, or -1 for every '
		r'CPU\.'),
	({'n_jobs': -2}, ValueError, r'n_jobs must be at least 1, or -1 for every '
		r'CPU\.'),
	({'n_jobs': 2.0}, TypeError, 'n_jobs must be an integer'),
	({'n_jobs': True}, TypeError, 'n_jobs must be an integer'),
	({'n_jobs': None}, TypeError, 'n_jobs must be an integer'),
	({'starts': [0.0, 10.5]}, TypeError, 'starts must be integers'),
	({'starts': [[0, 10]]}, ValueError, 'one-dimensional'),
	({'chroms': ['chr1', 'chr2'], 'starts': [0, 10, 20]}, ValueError,
		'one name per start'),
	({'missing': '0'}, TypeError, 'missing must be a number'),
	({'missing': None}, TypeError, 'missing must be a number'),
	({'missing': True}, TypeError, 'missing must be a number'),
	({'missing': [0.0]}, TypeError, 'missing must be a number'),
])
def test_bad_arguments(dense_bw, kwargs, error, match):
	arguments = dict({'chroms': 'chr1', 'starts': [0], 'width': 10}, **kwargs)
	with pytest.raises(error, match=match):
		BigWigReader(dense_bw[0]).read(**arguments)


@pytest.mark.parametrize('missing', [-1.0, numpy.nan, 3, numpy.float32(2.5)],
	ids=['negative', 'nan', 'int', 'float32'])
@pytest.mark.parametrize('fixture', ['dense_bw', 'sparse_bw'])
def test_missing(request, fixture, missing):
	path, chroms = request.getfixturevalue(fixture)
	names, starts = random_windows(numpy.random.default_rng(13), chroms, 1000,
		200)
	X = BigWigReader(path).read(names, starts, 200, missing=missing)
	assert_identical(X, reference(path, list(names), starts, 200, missing))


@pytest.mark.parametrize('missing', [0.0, -1.0, numpy.nan])
def test_missing_nan_interval(tmp_path, missing):
	"""An interval whose value is NaN covers nothing, so its bases are
	`missing`."""

	path = str(tmp_path / 'nan.bw')
	write_raw_bigwig(path, {'chr1': 1000}, [_bedgraph('chr1', 100, [
		(0, 5, numpy.nan), (5, 10, 2.0)])])

	X = BigWigReader(path).read('chr1', [98], 14, missing=missing)
	expected = [missing] * 7 + [2.0] * 5 + [missing] * 2
	assert_identical(X, numpy.array([expected], dtype=numpy.float32))
	assert_identical(X, reference(path, 'chr1', [98], 14, missing))


@pytest.mark.parametrize('missing', [0.0, numpy.nan])
def test_absent_chromosome_is_missing(dense_bw, missing):
	"""A writer leaves out a chromosome without data. Windows on one raised;
	they are now `missing` throughout, even far past where a chromosome
	would end, and a warning names the chromosome."""

	path, _ = dense_bw
	bw = BigWigReader(path)
	with pytest.raises(ValueError, match=r'^3 windows are on chromosomes not in '
			r".*: 'chr7', 'chrZ'\. Its chromosomes include 'chr1', 'chr2', 'chrM'\. "
			r"Pass absent='zero'"):
		bw.read(['chr1', 'chrZ', 'chr7', 'chrZ', 'chr2'], [0, 0, 5, 2**31, 100],
			10, missing=missing)

	X = bw.read(['chr1', 'chrZ', 'chr7', 'chrZ', 'chr2'], [0, 0, 5, 2**31, 100],
		10, missing=missing, absent='zero')
	assert_identical(X[[0, 4]], bw.read(['chr1', 'chr2'], [0, 100], 10,
		missing=missing))
	assert_identical(X[1:4], numpy.full((3, 10), missing, dtype=numpy.float32))


def test_absent_chromosome_names(dense_bw):
	"""Another naming scheme (1 against chr1) leaves every window out; the
	message shows the file's own names, and lists at most ten absent."""

	names = [str(i) for i in range(1, 13)]
	with pytest.raises(ValueError, match=r"^12 windows .*: '1', '10', '11', "
			r"'12', '2', '3', '4', '5', '6', '7', and 2 more\. Its chromosomes "
			r"include 'chr1', 'chr2'"):
		BigWigReader(dense_bw[0]).read(names, [0] * 12, 5)

	X = BigWigReader(dense_bw[0]).read(names, [0] * 12, 5, absent='zero')
	assert (X == 0).all()


def test_absent_chromosome_names_are_quoted(dense_bw):
	"""An empty or padded name, as from slicing a string or reading a BED
	file with stray spaces, showed as nothing or as the name it resembles."""

	with pytest.raises(ValueError, match=r": '', 'chr1 '\."):
		BigWigReader(dense_bw[0]).read(['', 'chr1 '], [0, 0], 5)


def test_one_numpy_name_is_quoted_as_a_name(dense_bw):
	"""A single name given as a numpy string, such as one element of an array
	of names, showed as np.str_('chrUn') in the message."""

	with pytest.raises(ValueError, match=r": 'chrUn'\. Its"):
		BigWigReader(dense_bw[0]).read(numpy.array(['chrUn'])[0], [0], 5)


def test_an_absent_argument_that_is_neither_is_refused(dense_bw):
	with pytest.raises(ValueError, match="absent must be"):
		BigWigReader(dense_bw[0]).read(['chr1'], [0], 5, absent='warn')


def test_range_is_checked_before_absent_chromosomes(dense_bw):
	with warnings.catch_warnings():
		warnings.simplefilter('error')
		with pytest.raises(ValueError, match='start before 0'):
			BigWigReader(dense_bw[0]).read(['chrZ', 'chr1'], [0, -1], 10)


@pytest.mark.parametrize('start, dtype', [
	(-1, numpy.int64),
	(2**32 - 10, numpy.int64),
	(2**63 - 5, numpy.int64),
	(2**63 + 5, numpy.uint64),
])
def test_out_of_range_window_raises(dense_bw, start, dtype):
	"""A start within `width` of 2**63 overflowed when the window's end was
	computed, passed the check and read garbage, and a uint64 start of 2**63
	or more was reported as negative."""

	starts = numpy.array([0, start], dtype=dtype)
	with pytest.raises(ValueError, match=r'1 windows start before 0 or end '
			r'past 2\*\*32 - 1, such as chr1:{}-{}\.'.format(start, start + 10)):
		BigWigReader(dense_bw[0]).read('chr1', starts, 10)


def test_window_ending_at_the_largest_position(dense_bw):
	X = BigWigReader(dense_bw[0]).read('chr1', [2**32 - 11], 10)
	assert numpy.isnan(X).all()


def test_read_bigwig(sparse_bw):
	path, chroms = sparse_bw
	names, starts = random_windows(numpy.random.default_rng(5), chroms, 2000, 100)
	X = BigWigReader(path).read(names, starts, 100)
	assert_identical(read_bigwig(path, names, starts, 100, n_jobs=3), X)
	assert_identical(read_bigwig(pathlib.Path(path), names, starts, 100), X)
	assert_identical(read_bigwig(BigWigReader(path), names, starts, 100), X)


@pytest.mark.parametrize('container', [list, tuple])
def test_read_bigwig_several_files(dense_bw, sparse_bw, deep_bw, container,
	batching):
	"""Channel i of a read of several files holds what reading bigwigs[i] on
	its own gives, with paths and BigWigReader objects mixed and a file given
	twice."""

	files = [dense_bw[0], BigWigReader(sparse_bw[0]), deep_bw[0], dense_bw[0]]
	rng = numpy.random.default_rng(14)
	names = numpy.array(['chr1'] * 400 + ['chr2'] * 100)
	starts = rng.integers(0, 110_000, size=500)

	# deep_bw has no chr2, so it is what a read without absent='zero' names.
	with pytest.raises(ValueError, match='100 windows are on chromosomes not in '
			'.*deep.bw'):
		read_bigwig(container(files), names, starts, 300)
	X = read_bigwig(container(files), names, starts, 300, n_jobs=4,
		missing=numpy.nan, absent='zero')

	assert X.shape == (500, 4, 300) and X.dtype == numpy.float32
	assert X.flags['C_CONTIGUOUS']

	for i, bigwig in enumerate(files):
		assert_identical(X[:, i], read_bigwig(bigwig, names, starts, 300,
			missing=numpy.nan, absent='zero'))

	assert numpy.isnan(X[400:, 2]).all() and not numpy.isnan(X[:400, 2]).all()

	# A list of one file gives one channel.
	assert_identical(read_bigwig([files[0]], names, starts, 300, absent='zero'),
		read_bigwig(files[0], names, starts, 300, absent='zero')[:, None])


@pytest.mark.parametrize('loaded', [True, False])
def test_read_bigwig_several_files_share_a_pool(dense_bw, sparse_bw,
	monkeypatch, loaded):
	"""Each file below is one batch, so read one at a time no read could use
	more than one thread; read together, their batches share one pool. A
	decoder whose library did not load, as on Windows, runs no batch first."""

	if not loaded:
		monkeypatch.setattr(figwig._isal, '_isal_functions', lambda: None)
		monkeypatch.setattr(figwig.bigwig, '_zlib_uncompress', lambda: None)

	# Compiled first, so that no batch runs before the pool to compile them.
	read_bigwig(dense_bw[0], 'chr1', [0], 100, n_jobs=1)
	sizes = []
	pool = figwig.bigwig._shared_pool

	def recorder(n_threads):
		sizes.append(n_threads)
		return pool(n_threads)

	monkeypatch.setattr(figwig.bigwig, '_shared_pool', recorder)
	read_bigwig([dense_bw[0], sparse_bw[0], dense_bw[0]], 'chr1', [0, 5000],
		100, n_jobs=8)
	assert sizes == [3]


def test_shared_pool_runs_no_more_than_n_jobs(dense_bw, monkeypatch):
	"""The pool is kept between reads and grows to the most threads a read
	asked for; a later read with fewer runs no more batches at once than
	its n_jobs, and reads as it did on a pool of its own."""

	monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 1)
	starts = numpy.arange(0, 240_000, 1000)
	bw = BigWigReader(dense_bw[0])
	expected = bw.read('chr1', starts, 100, n_jobs=1)
	bw.read('chr1', starts, 100, n_jobs=8)

	run = figwig.bigwig._Read.run
	lock, active, most = threading.Lock(), [0], [0]

	def counted(self, k):
		with lock:
			active[0] += 1
			most[0] = max(most[0], active[0])
		try:
			return run(self, k)
		finally:
			with lock:
				active[0] -= 1

	monkeypatch.setattr(figwig.bigwig._Read, 'run', counted)
	assert_identical(bw.read('chr1', starts, 100, n_jobs=2), expected)
	assert 1 <= most[0] <= 2


@pytest.mark.skipif(not hasattr(os, 'fork'), reason="no fork on this platform")
def test_reads_in_a_forked_child_after_a_threaded_read(dense_bw, sparse_bw,
	monkeypatch):
	"""A child forked after the parent's reads made the shared pool, as a
	DataLoader's workers are, makes a pool of its own, whose threads exist,
	and reads what the parent read, instead of waiting forever on the
	parent's threads. The parent waits a minute at most, so that the test
	fails rather than hangs."""

	import time
	import signal

	monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 1)
	paths = [dense_bw[0], sparse_bw[0], dense_bw[0]]
	starts = numpy.arange(0, 110_000, 1000)
	want = read_bigwig(paths, 'chr1', starts, 300, n_jobs=4)
	assert figwig.bigwig._POOL is not None
	assert figwig.bigwig._POOL[0] == os.getpid()

	read_end, write_end = os.pipe()
	with warnings.catch_warnings():
		warnings.simplefilter('ignore')
		pid = os.fork()
	if pid == 0:
		code = 1
		try:
			got = read_bigwig(paths, 'chr1', starts, 300, n_jobs=4)
			os.write(write_end, b'1' if (got.tobytes() == want.tobytes() and
				figwig.bigwig._POOL[0] == os.getpid()) else b'0')
			code = 0
		finally:
			os._exit(code)

	os.close(write_end)
	deadline = time.monotonic() + 60
	while True:
		done, status = os.waitpid(pid, os.WNOHANG)
		if done:
			break
		if time.monotonic() > deadline:
			os.kill(pid, signal.SIGKILL)
			os.waitpid(pid, 0)
			os.close(read_end)
			pytest.fail("the forked child's read did not finish in a minute")
		time.sleep(0.05)
	answer = os.read(read_end, 1)
	os.close(read_end)
	assert status == 0 and answer == b'1'


def test_kernels_compile_on_the_calling_thread(tmp_path, monkeypatch):
	"""Each kernel is called first on the calling thread when it has not been
	compiled, the default decoder's inflater for the first compressed file
	even when an uncompressed file comes before it. The inflater is called
	only where its functions can be loaded; elsewhere, as for zlib on Windows,
	blocks are inflated by its decompress."""

	sections = [_bedgraph('chr1', s, [(0, 5, 1.0)]) for s in range(0, 9000,
		100)]
	for compress in [False, True]:
		write_raw_bigwig(tmp_path / '{}.bw'.format(compress), {'chr1': 10_000},
			sections, compress=compress)

	calls = {}

	class Uncompiled:
		signatures = []

		def __init__(self, name, function):
			self.name, self.function = name, function

		def __call__(self, *args):
			calls.setdefault(self.name, threading.current_thread())
			return self.function(*args)

	monkeypatch.setattr(figwig.bigwig, '_read_windows', Uncompiled(
		'_read_windows', figwig.bigwig._read_windows))
	decoder = figwig.bigwig._decoder('auto')
	monkeypatch.setattr(type(decoder), 'kernel', staticmethod(Uncompiled(
		'inflate', type(decoder).kernel)))

	monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 2)
	files = [tmp_path / 'False.bw', tmp_path / 'True.bw']
	X = read_bigwig(files, 'chr1', numpy.arange(0, 9000, 50), 10, n_jobs=4)
	assert calls['_read_windows'] is threading.main_thread()
	if decoder.functions is not None:
		assert calls['inflate'] is threading.main_thread()

	assert_identical(X[:, 0], X[:, 1])


def test_read_bigwig_out(dense_bw, sparse_bw):
	files = [dense_bw[0], sparse_bw[0]]
	out = numpy.full((2, 2, 30), 7, dtype=numpy.float32)
	assert read_bigwig(files, 'chr1', [0, 100], 30, out=out) is out
	assert_identical(out, read_bigwig(files, 'chr1', [0, 100], 30))

	with pytest.raises(ValueError, match=r'of shape \(2, 2, 30\)'):
		read_bigwig(files, 'chr1', [0, 100], 30, out=numpy.empty((2, 30),
			dtype=numpy.float32))
	with pytest.raises(ValueError, match=r'of shape \(2, 30\)'):
		read_bigwig(files[0], 'chr1', [0, 100], 30, out=out)


@pytest.mark.parametrize('bigwigs, error, match', [
	([], ValueError, 'at least one bigWig'),
	(5, TypeError, 'not int'),
	({'a': 1}, TypeError, 'not dict'),
	(['x.bw', None], TypeError, 'not NoneType'),
])
def test_read_bigwig_bad_bigwigs(bigwigs, error, match):
	with pytest.raises(error, match=match):
		read_bigwig(bigwigs, 'chr1', [0], 10)


def test_read_bigwig_names_the_file_that_lacks_a_chromosome(dense_bw):
	with pytest.raises(ValueError, match=re.escape(dense_bw[0])):
		read_bigwig([dense_bw[0], dense_bw[0]], 'chrZ', [0], 10)


def test_read_bigwig_failure_names_the_file(tmp_path, dense_bw):
	path = str(tmp_path / 'corrupt.bw')
	write_raw_bigwig(path, {'chr1': 1000}, [('chr1', 100, 110, b'not zlib')])

	with pytest.raises(ValueError, match='figwig cannot read in .*corrupt.bw: '):
		read_bigwig([dense_bw[0], path], 'chr1', [95], 20)


def test_file_removed_after_opening(tmp_path, dense_bw):
	"""A file removed after its index was read cannot be opened for the read,
	and the files opened before it are closed again."""

	shutil.copy(dense_bw[0], tmp_path / 'copy.bw')
	removed = BigWigReader(tmp_path / 'copy.bw')
	removed.read('chr1', [0], 10)
	os.remove(tmp_path / 'copy.bw')

	opened = len(os.listdir('/proc/self/fd')) if os.path.exists(
		'/proc/self/fd') else None
	with pytest.raises(FileNotFoundError):
		read_bigwig([dense_bw[0], removed], 'chr1', [0], 10)

	if opened is not None:
		assert len(os.listdir('/proc/self/fd')) == opened


def test_pathlike_and_attributes(dense_bw):
	path, chroms = dense_bw
	bw = BigWigReader(pathlib.Path(path))
	assert bw.path == path
	assert bw.chrom_sizes == chroms
	assert list(bw.chrom_sizes) == list(pybigtools.open(path).chroms())
	assert repr(bw) == "BigWigReader('{}', 3 chromosomes)".format(path)


def test_multi_level_chromosome_tree(tmp_path):
	"""A chromosome tree with a root over three leaves, as UCSC writes one for
	a genome with more than 256 chromosomes. Its leaves were read in reverse,
	so `chroms` came out in the wrong order.
	"""

	chroms = {'chr{:02d}'.format(i): 1000 + i for i in range(40)}
	sections = [_bedgraph(name, 100, [(0, 10, float(i))]) for i, name in
		enumerate(chroms)]
	path = str(tmp_path / 'tree.bw')
	write_raw_bigwig(path, chroms, sections, chrom_block_size=16)

	bw = BigWigReader(path)
	assert list(bw.chrom_sizes.items()) == list(chroms.items())
	assert list(bw.chrom_sizes) == list(pybigtools.open(path).chroms())

	names, starts = list(chroms), [95] * len(chroms)
	assert_identical(bw.read(names, starts, 20), reference(path, names, starts,
		20))


###
# Threads, processes and the zlib fallback
###

@pytest.mark.parametrize('duplicate', [pickle_round_trip, copy.deepcopy],
	ids=['pickle', 'deepcopy'])
def test_pickle(dense_bw, duplicate):
	"""A PyTorch DataLoader pickles its dataset into each worker under the
	spawn and forkserver start methods, and BigWigReader held a lock that cannot
	be pickled. Copies are taken before and after the index is read."""

	path, chroms = dense_bw
	names, starts = random_windows(numpy.random.default_rng(10), chroms, 500,
		100)
	bw = BigWigReader(path)
	before = duplicate(bw)
	X = bw.read(names, starts, 100)
	after = duplicate(bw)
	assert before._index is None and after._index is not None

	for other in [before, after]:
		assert other.path == bw.path and other.chrom_sizes == bw.chrom_sizes
		assert_identical(other.read(names, starts, 100, n_jobs=3), X)
		assert other._index_lock is not bw._index_lock


@pytest.mark.parametrize('function', ['preadv', 'pread', 'read'])
def test_short_reads(deep_bw, monkeypatch, function):
	"""POSIX lets a read return fewer bytes than asked for, and Linux returns
	at most about 2 GiB from one. A short read marked the blocks it did not
	reach as unreadable, and the windows over them raised. Here every read
	returns at most 1,000 bytes, through preadv, through the pread used
	where there is no preadv, or through the seek and read used where there
	is neither, as on Windows. That last one shares a file position between
	threads, so the read runs in small batches on several threads."""

	if function != 'read' and not hasattr(os, function):
		pytest.skip('os.{} does not exist here.'.format(function))

	path, chroms = deep_bw
	names, starts = random_windows(numpy.random.default_rng(12), chroms, 300,
		20_000)
	X = BigWigReader(path).read(names, starts, 20_000)

	if function == 'preadv':
		preadv = os.preadv
		monkeypatch.setattr(os, 'preadv', lambda fd, buffers, offset: preadv(
			fd, [buffers[0][:1000]], offset))
	elif function == 'pread':
		pread = os.pread
		monkeypatch.delattr(os, 'preadv', raising=False)
		monkeypatch.setattr(os, 'pread', lambda fd, n, offset: pread(fd,
			min(n, 1000), offset))
	else:
		read = os.read
		monkeypatch.delattr(os, 'preadv', raising=False)
		monkeypatch.delattr(os, 'pread', raising=False)
		monkeypatch.setattr(os, 'read', lambda fd, n: read(fd, min(n, 1000)))
		monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 2)

	assert_identical(BigWigReader(path).read(names, starts, 20_000, n_jobs=6),
		X)


@pytest.mark.parametrize('failing, expected', [
	(set(), 'libz.so.1'),
	({'libz.so.1': AttributeError}, 'libz.1.dylib'),
	({'libz.so.1', 'libz.1.dylib', 'libz.dylib'}, 'zlib1.dll'),
	({'libz.so.1', 'libz.1.dylib', 'libz.dylib', 'zlib1.dll', 'zlib.dll'},
		'found:z'),
	({'libz.so.1', 'libz.1.dylib', 'libz.dylib', 'zlib1.dll', 'zlib.dll',
		'found:z'}, 'found:zlib'),
	({'libz.so.1', 'libz.1.dylib', 'libz.dylib', 'zlib1.dll', 'zlib.dll',
		'found:z', 'found:zlib'}, None),
], ids=['linux', 'macos', 'windows', 'find_z', 'find_zlib', 'none'])
def test_zlib_loader(monkeypatch, failing, expected):
	"""zlib's library is looked for under its Linux, macOS and Windows names,
	then through ctypes.util.find_library. A library that cannot be loaded,
	or that has no uncompress (AttributeError), is passed over, and without
	one the loader gives None, so that blocks are inflated by
	zlib.decompress."""

	import ctypes
	import ctypes.util

	class Library:
		def __init__(self, name):
			if name in failing:
				raise (failing[name] if isinstance(failing, dict) else OSError)(
					name)

			self.uncompress = types.SimpleNamespace(name=name)

	monkeypatch.setattr(ctypes, 'CDLL', Library)
	monkeypatch.setattr(ctypes.util, 'find_library', lambda name: 'found:' +
		name)
	loaded = figwig._kernels._load_zlib_uncompress()

	if expected is None:
		assert loaded is None
	else:
		function, ulong = loaded
		assert function.name == expected
		assert function.restype is ctypes.c_int
		assert ulong == numpy.dtype(ctypes.c_ulong)


@pytest.mark.parametrize('default_engine', ['zlib'], indirect=True)
def test_numba_disable_jit(dense_bw, tmp_path):
	"""With NUMBA_DISABLE_JIT=1 the kernels are plain Python functions,
	without the `signatures` attribute that read checked, and every read
	raised AttributeError. NUMBA_DISABLE_JIT is read when numba is first
	imported, so this runs in a new process."""

	path, chroms = dense_bw
	names, starts = random_windows(numpy.random.default_rng(11), chroms, 20, 300)
	numpy.savez(tmp_path / 'windows.npz', names=names, starts=starts)

	code = ("import numpy, figwig; w = numpy.load({!r}); numpy.save({!r}, "
		"figwig.BigWigReader({!r}).read(w['names'], w['starts'], 300, "
		"n_jobs=2))")
	code = code.format(str(tmp_path / 'windows.npz'), str(tmp_path / 'X.npy'),
		path)
	env = dict(os.environ, NUMBA_DISABLE_JIT='1')
	result = subprocess.run([sys.executable, '-c', code], env=env,
		capture_output=True, text=True)
	assert result.returncode == 0, result.stderr

	assert_identical(numpy.load(tmp_path / 'X.npy'), BigWigReader(path).read(
		names, starts, 300))


def test_concurrent_reads_on_one_object(deep_bw, batching):
	path, chroms = deep_bw
	bw = BigWigReader(path)
	rng = numpy.random.default_rng(6)
	jobs = [random_windows(rng, chroms, 3000, 1000) for _ in range(6)]
	expected = [bw.read(names, starts, 1000, n_jobs=1) for names, starts in jobs]

	results = [None] * len(jobs)

	def work(i):
		results[i] = bw.read(*jobs[i], 1000, n_jobs=4)

	threads = [threading.Thread(target=work, args=(i,)) for i in range(len(jobs))]
	for thread in threads:
		thread.start()
	for thread in threads:
		thread.join()

	for result, X in zip(results, expected):
		assert_identical(result, X)


def test_zlib_decompress_fallback(sparse_bw, monkeypatch):
	path, chroms = sparse_bw
	names, starts = random_windows(numpy.random.default_rng(7), chroms, 3000, 400)
	X = BigWigReader(path).read(names, starts, 400)

	monkeypatch.setattr(figwig._kernels, '_ZLIB_UNCOMPRESS', [None])
	assert figwig._kernels._zlib_uncompress() is None
	assert_identical(BigWigReader(path).read(names, starts, 400, n_jobs=4), X)


###
# What figwig refuses to read
###

def _bedgraph(name, start, items):
	return (name, 1, 0, 0, [(start + s, start + e, v) for s, e, v in items])


@pytest.mark.parametrize('items, reason', [
	([(0, 10, 1.0), (5, 15, 2.0)], 'overlap'),
	([(20, 30, 1.0), (0, 10, 2.0)], 'unsorted'),
])
def test_bad_intervals_raise(tmp_path, items, reason):
	path = str(tmp_path / '{}.bw'.format(reason))
	write_raw_bigwig(path, {'chr1': 10_000}, [_bedgraph('chr1', 100, [(0, 5, 1.0)]),
		_bedgraph('chr1', 5000, items)])

	bw = BigWigReader(path)
	numpy.testing.assert_array_equal(bw.read('chr1', [100], 5)[0], 1.0)
	with pytest.raises(ValueError, match='1 windows overlap data blocks that '
			'figwig cannot read.*chr1:4990-5010'):
		bw.read('chr1', [100, 4990], 20)


def test_unknown_section_type_raises(tmp_path):
	path = str(tmp_path / 'kind.bw')
	block = zlib.compress(struct.pack('<IIIIIBBH', 0, 100, 110, 0, 0, 4, 0, 1) +
		struct.pack('<IIf', 100, 110, 1.0))
	write_raw_bigwig(path, {'chr1': 1000}, [('chr1', 100, 110, block)])

	with pytest.raises(ValueError, match='figwig cannot read'):
		BigWigReader(path).read('chr1', [95], 20)


@pytest.mark.parametrize('raw', [b'', b'abcde'], ids=['empty', 'partial_word'])
def test_block_not_whole_words_raises(tmp_path, raw, batching):
	"""A block must inflate to a whole number of 32-bit words, through
	uncompress() or, with the tiny batches' 64-byte buffer, through
	zlib.decompress."""

	path = str(tmp_path / 'words.bw')
	write_raw_bigwig(path, {'chr1': 1000}, [_bedgraph('chr1', 10, [(0, 5, 1.0)]),
		('chr1', 100, 110, zlib.compress(raw))])

	bw = BigWigReader(path)
	numpy.testing.assert_array_equal(bw.read('chr1', [10], 5)[0], 1.0)
	with pytest.raises(ValueError, match='figwig cannot read.*chr1:95-115'):
		bw.read('chr1', [10, 95], 20)


def test_file_truncated_after_its_index_was_read(tmp_path):
	"""A file cut short after the index was read, as when it is rewritten
	under a reader, leaves blocks that cannot be read in full."""

	path, _, data_index = _two_chrom_bigwig(tmp_path)
	bw = BigWigReader(path)
	bw.read('chr1', [95], 10)

	with open(path, 'r+b') as handle:
		handle.truncate(data_index - 4)

	numpy.testing.assert_array_equal(bw.read('chr1', [95], 10)[0, 5:], 1.0)
	with pytest.raises(ValueError, match='figwig cannot read.*chr2:95-105'):
		bw.read('chr2', [95], 10)


def test_corrupt_files_raise_only_value_errors(tmp_path):
	"""Bytes of three small bigWigs overwritten at random, a few at a time,
	three times in four inside the header, the chromosome tree or the data
	index. bigWig has no checksums, so a corrupt value can read without
	error, but nothing other than a ValueError may escape.
	"""

	chroms = {'chr1': 20_000, 'chr2': 9_000}
	sections = []
	for name, length in chroms.items():
		for s in range(100, length - 2000, 1500):
			sections.append(_bedgraph(name, s, [(10 * i, 10 * i + 5, float(i))
				for i in range(50)]))
			sections.append((name, 2, 0, 3, [(s + 600 + 7 * i, float(i)) for i
				in range(40)]))
			sections.append((name, 3, 4, 2, (s + 1000, [float(i) for i in
				range(60)])))

	files = []
	for compress in [True, False]:
		path = tmp_path / 'raw_{}.bw'.format(compress)
		write_raw_bigwig(path, chroms, sections, compress=compress)
		files.append(path.read_bytes())

	path = tmp_path / 'pybigtools.bw'
	write_bigwig(path, chroms, [(name, s, s + 3, float(s)) for name in chroms
		for s in range(0, chroms[name] - 5, 7)])
	files.append(path.read_bytes())

	rng = numpy.random.default_rng(9)
	names = ['chr1'] * 40 + ['chr2'] * 20
	starts = list(range(0, 20_000, 500)) + list(range(0, 9_000, 450))
	path = tmp_path / 'corrupt.bw'
	outcomes = {'read': 0, 'ValueError': 0}
	for trial in range(600):
		data = bytearray(files[trial % 3])
		chrom_tree, _, data_index = struct.unpack('<QQQ', data[8:32])
		region = int(rng.choice([0, chrom_tree, data_index, -1]))
		for _ in range(int(rng.integers(1, 4))):
			if region == -1:
				position = int(rng.integers(0, len(data) - 8))
			else:
				position = min(region + int(rng.integers(0, 80)), len(data) - 8)

			if rng.random() < 0.5:
				data[position] = int(rng.integers(256))
			else:
				value = int(rng.choice([0, 1, 2 ** 31, 2 ** 32 - 1, 2 ** 63]))
				data[position:position + 8] = value.to_bytes(8, 'little')

		path.write_bytes(bytes(data))
		try:
			bw = BigWigReader(path)
			present = [name in bw.chrom_sizes for name in names]
			if any(present):
				bw.read([n for n, p in zip(names, present) if p], [s for s, p in
					zip(starts, present) if p], 500, n_jobs=1)
			outcomes['read'] += 1
		except ValueError:
			outcomes['ValueError'] += 1

	assert outcomes['read'] > 50 and outcomes['ValueError'] > 50


def test_unsorted_index_raises(tmp_path):
	"""Blocks out of order are put in order by their starts; blocks whose
	ends are then out of order, one block inside another, are refused."""

	path = str(tmp_path / 'index.bw')
	write_raw_bigwig(path, {'chr1': 10_000}, [_bedgraph('chr1', 5000, [(0, 5, 1.0)]),
		_bedgraph('chr1', 100, [(0, 5, 2.0)])])
	y = BigWigReader(path).read('chr1', [100, 5000], 10)
	assert y[0, 0] == 2 and y[1, 0] == 1

	write_raw_bigwig(path, {'chr1': 10_000}, [_bedgraph('chr1', 0, [(0, 500, 1.0)]),
		_bedgraph('chr1', 100, [(0, 5, 2.0)])])
	with pytest.raises(ValueError, match='its data blocks are unsorted'):
		BigWigReader(path).read('chr1', [0], 10)


def test_blocks_in_natural_chromosome_order_are_read(tmp_path):
	"""Some writers lay blocks out as chr1, chr2, chr10 while the ids run
	chr1, chr10, chr2; the reader puts the leaves in id order."""

	path = str(tmp_path / 'natural.bw')
	chroms = {'chr1': 1000, 'chr10': 1000, 'chr2': 1000}
	write_raw_bigwig(path, chroms, [_bedgraph('chr1', 0, [(0, 5, 1.0)]),
		_bedgraph('chr2', 0, [(10, 15, 2.0)]), _bedgraph('chr2', 500, [(0, 5,
		3.0)]), _bedgraph('chr10', 0, [(20, 25, 4.0)])])
	y = BigWigReader(path).read(['chr1', 'chr2', 'chr2', 'chr10'], [0, 0, 500,
		0], 30)
	assert_identical(y, reference(path, ['chr1', 'chr2', 'chr2', 'chr10'], [0,
		0, 500, 0], 30))
	assert y[0, 0] == 1 and y[1, 10] == 2 and y[2, 0] == 3 and y[3, 20] == 4


def _fixedstep_block(chrom_id, start, values, end):
	"""A compressed block of one fixedStep section, with step and span 1,
	whose section header says it ends at `end`."""

	header = struct.pack('<IIIIIBBH', chrom_id, start, end, 1, 1, 3, 0,
		len(values))
	return zlib.compress(header + struct.pack('<{}f'.format(len(values)),
		*values))


def test_overlapping_index_entries(tmp_path):
	"""pyBigWig writes some fixedStep blocks with an index entry that ends 6
	bases past the block's last interval, so neighbouring entries can overlap
	even though no two intervals do. Such files were refused as having
	overlapping data blocks.
	"""

	rng = numpy.random.default_rng(8)
	sections, start = [], 100
	for _ in range(20):
		n = int(rng.integers(20, 60))
		values = rng.normal(size=n).astype(numpy.float32).tolist()
		sections.append(('chr1', start, start + n + 6, _fixedstep_block(0,
			start, values, start + n + 6)))
		start += n + int(rng.integers(1, 5))

	path = str(tmp_path / 'overlap.bw')
	write_raw_bigwig(path, {'chr1': 5000}, sections)

	starts = numpy.arange(0, start + 10, 7)
	X = BigWigReader(path).read('chr1', starts, 50)
	assert_identical(X, reference(path, 'chr1', starts, 50))
	assert (X != 0).mean() > 0.5


def test_intervals_overlapping_across_blocks_raise(tmp_path):
	"""Intervals in two blocks that overlap give a base two values, as two
	overlapping intervals in one block do, so a window over both raises."""

	path = str(tmp_path / 'across.bw')
	write_raw_bigwig(path, {'chr1': 10_000}, [
		_bedgraph('chr1', 100, [(0, 10, 1.0)]),
		_bedgraph('chr1', 1000, [(0, 20, 2.0)]),
		_bedgraph('chr1', 1015, [(0, 10, 3.0)]),
		_bedgraph('chr1', 3000, [(0, 10, 4.0)])])

	bw = BigWigReader(path)
	X = bw.read('chr1', [95, 1005, 2995], 10)
	numpy.testing.assert_array_equal(X[:, 5:], [[1.0] * 5, [2.0] * 5, [4.0] * 5])

	with pytest.raises(ValueError, match='1 windows overlap data blocks that '
			'figwig cannot read.*chr1:1010-1020'):
		bw.read('chr1', [95, 1010, 2995], 10)


@pytest.mark.parametrize('header, match', [
	(b'', 'is not a bigWig file'),
	(b'\0' * 64, 'is not a bigWig file'),
	(struct.pack('<I', 0x8789F2EB) + b'\0' * 60, 'is a bigBed file'),
	(struct.pack('>I', 0x888FFC26) + b'\0' * 60, 'is a big-endian file'),
])
def test_not_a_bigwig_raises(tmp_path, header, match):
	path = tmp_path / 'bad.bw'
	path.write_bytes(header)
	with pytest.raises(ValueError, match=match):
		BigWigReader(path)


def test_missing_file_raises(tmp_path):
	with pytest.raises(FileNotFoundError):
		BigWigReader(tmp_path / 'absent.bw')


def test_big_endian_machine_raises(dense_bw, monkeypatch):
	monkeypatch.setattr(figwig.bigwig.sys, 'byteorder', 'big')
	with pytest.raises(ValueError, match='only on little-endian machines'):
		BigWigReader(dense_bw[0])


def _two_chrom_bigwig(tmp_path):
	"""A raw bigWig with one bedGraph block on each of two chromosomes.

	Returns its path, and the offsets of its chromosome tree and data index.
	The chromosome tree's root, a leaf, starts 32 bytes after the tree, and
	the data index's root, also a leaf, 48 bytes after the index.
	"""

	path = tmp_path / 'two.bw'
	write_raw_bigwig(path, {'chr1': 1000, 'chr2': 1000}, [
		_bedgraph('chr1', 100, [(0, 10, 1.0)]),
		_bedgraph('chr2', 100, [(0, 10, 2.0)])])

	with open(path, 'rb') as handle:
		chrom_tree, _, data_index = struct.unpack('<QQQ', handle.read(64)[8:32])
	return path, chrom_tree, data_index


def _patch(path, offset, fmt, *values):
	with open(path, 'r+b') as handle:
		handle.seek(offset)
		handle.write(struct.pack(fmt, *values))


@pytest.mark.parametrize('field, match', [
	('offset', r'chromosome tree of .* cannot be read\.$'),
	('magic', r'chromosome tree of .* cannot be read\.$'),
	('value_size', r'chromosome tree of .* cannot be read\.$'),
	('cycle', 'chromosome tree of .* cannot be read: it has a cycle'),
])
def test_bad_chromosome_tree_raises(tmp_path, field, match):
	path, chrom_tree, _ = _two_chrom_bigwig(tmp_path)
	if field == 'offset':
		_patch(path, 8, '<Q', path.stat().st_size + 100)
	elif field == 'magic':
		_patch(path, chrom_tree, '<I', 0)
	elif field == 'value_size':
		_patch(path, chrom_tree + 12, '<I', 4)
	else:
		# The root becomes a non-leaf node whose one child is itself. The key
		# size is 4, so the child's offset follows a 4-byte key.
		_patch(path, chrom_tree + 32, '<BBH', 0, 0, 1)
		_patch(path, chrom_tree + 40, '<Q', chrom_tree + 32)

	with pytest.raises(ValueError, match=match):
		BigWigReader(path)


@pytest.mark.parametrize('field, match', [
	('offset', 'data index of .* cannot be read: unpack'),
	('magic', r'data index of .* cannot be read\.$'),
	('cycle', 'data index of .* cannot be read: it has a cycle'),
	('count', 'data index of .* cannot be read: the file ends inside it'),
	('two_chroms', 'a data block spans two chromosomes'),
])
def test_bad_data_index_raises(tmp_path, field, match):
	path, _, data_index = _two_chrom_bigwig(tmp_path)
	root = data_index + 48
	if field == 'offset':
		_patch(path, 24, '<Q', path.stat().st_size + 100)
	elif field == 'magic':
		_patch(path, data_index, '<I', 0)
	elif field == 'cycle':
		# A non-leaf entry is 16 bytes of range, then its child's offset.
		_patch(path, root, '<BBH', 0, 0, 1)
		_patch(path, root + 4 + 16, '<Q', root)
	elif field == 'count':
		_patch(path, root + 2, '<H', 65535)
	else:
		_patch(path, root + 4 + 8, '<I', 1)

	bw = BigWigReader(path)
	with pytest.raises(ValueError, match=match):
		bw.read('chr1', [0], 10)


@pytest.mark.parametrize('field, value', [
	('size', 2 ** 40),
	('size', 2 ** 63 + 5),
	('offset', 2 ** 40),
	('offset', 2 ** 64 - 1),
])
def test_data_index_past_end_of_file_raises(tmp_path, field, value):
	"""A block size or offset in the data index that points past the end of
	the file was read as given: a huge size was allocated, raising
	MemoryError, and an offset of 2**63 or more became negative and raised
	OSError."""

	path, _, data_index = _two_chrom_bigwig(tmp_path)
	entry = data_index + 48 + 4
	_patch(path, entry + (24 if field == 'size' else 16), '<Q', value)

	bw = BigWigReader(path)
	with pytest.raises(ValueError, match='data index of .* cannot be read: a '
			'data block lies past the end of the file'):
		bw.read('chr1', [95], 10)


@pytest.mark.parametrize('field, value', [
	('key_size', 2 ** 31),
	('count', 65535),
])
def test_chromosome_tree_past_end_of_file_raises(tmp_path, field, value):
	"""A chromosome tree node longer than the file was read as given: a huge
	key size was allocated, and a node cut short raised struct.error."""

	path, chrom_tree, _ = _two_chrom_bigwig(tmp_path)
	if field == 'key_size':
		_patch(path, chrom_tree + 8, '<I', value)
	else:
		_patch(path, chrom_tree + 34, '<H', value)

	with pytest.raises(ValueError, match='chromosome tree of .* cannot be '
			'read: the file ends inside it'):
		BigWigReader(path)


def test_version():
	assert re.fullmatch(r'\d+\.\d+\.\d+', figwig.__version__)


def test_many_files_are_open_a_few_at_a_time(dense_bw, tmp_path):
	"""A read of more files than the process may have open succeeds, as a file
	is open only from its first batch to its last."""

	resource = pytest.importorskip('resource')
	soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
	paths = []
	for i in range(300):
		path = tmp_path / 'copy_{}.bw'.format(i)
		os.symlink(dense_bw[0], path)
		paths.append(str(path))
	starts = numpy.arange(0, 240_000, 1000)
	expected = read_bigwig(dense_bw[0], 'chr1', starts, 100, n_jobs=1)
	readers = [BigWigReader(path) for path in paths]
	open_now = len(os.listdir('/proc/self/fd')) if os.path.isdir('/proc/self/fd') else 64
	resource.setrlimit(resource.RLIMIT_NOFILE, (min(open_now + 100, hard), hard))
	try:
		out = read_bigwig(readers, 'chr1', starts, 100, n_jobs=4)
	finally:
		resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
	for i in range(300):
		assert_identical(out[:, i], expected)


@pytest.fixture(scope='module')
def distinct_bigwigs(tmp_path_factory):
	"""300 bigWigs of intervals, each with values no other file has (file i's
	are 1000 i + 1 to 1000 i + 999), and the dense float32 values of each;
	file 7 has no data on chr2. Returns (paths, chrom_sizes, values)."""

	chrom_sizes = {'chr1': 20_000, 'chr2': 5_000}
	directory = tmp_path_factory.mktemp('distinct')
	paths, values = [], []
	for i in range(300):
		rng = numpy.random.default_rng(1000 + i)
		dense = {chrom: numpy.zeros(length, dtype=numpy.float32) for chrom, length
			in chrom_sizes.items()}
		chroms, starts, ends, items = [], [], [], []
		for chrom, length in chrom_sizes.items():
			if i == 7 and chrom == 'chr2':
				continue
			bounds = numpy.sort(rng.choice(length, 2 * (length // 100),
				replace=False))
			for start, end in bounds.reshape(-1, 2):
				value = 1000 * i + int(rng.integers(1, 1000))
				dense[chrom][start:end] = value
				chroms.append(chrom)
				starts.append(start)
				ends.append(end)
				items.append(value)
		path = str(directory / 'track_{}.bw'.format(i))
		figwig.write_bigwig(path, chrom_sizes, chroms, numpy.array(starts),
			numpy.array(items, dtype=numpy.float32), ends=numpy.array(ends), zooms=0)
		paths.append(path)
		values.append(dense)
	return paths, chrom_sizes, values


def test_many_distinct_files_keep_their_channels(distinct_bigwigs, monkeypatch):
	"""Channel i of a read of 300 different bigWigs, each read in batches of
	a block on four threads with fewer descriptors than files, is file i.
	`test_many_files_are_open_a_few_at_a_time` reads copies of one file, so
	only this test sees a file's values land in another's channel."""

	resource = pytest.importorskip('resource')
	paths, chrom_sizes, values = distinct_bigwigs
	monkeypatch.setattr(figwig.bigwig, '_BATCH_BLOCKS', 1)
	rng = numpy.random.default_rng(15)
	names = numpy.array(['chr1'] * 60 + ['chr2'] * 20)
	starts = numpy.concatenate([rng.integers(0, 19_500, 60), rng.integers(0,
		4_500, 20)])

	soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
	open_now = len(os.listdir('/proc/self/fd')) if os.path.isdir('/proc/self/fd') else 64
	resource.setrlimit(resource.RLIMIT_NOFILE, (min(open_now + 100, hard), hard))
	try:
		X = read_bigwig(paths, names, starts, 500, n_jobs=4)
	finally:
		resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

	assert X.shape == (80, 300, 500)
	for i in range(300):
		expected = numpy.stack([values[i][chrom][start:start + 500] for chrom, start
			in zip(names, starts)])
		assert_identical(X[:, i], expected)


def test_too_many_open_files_says_so(dense_bw, monkeypatch):
	"""The error of a process at its limit of open files names the limit and
	what to do about it."""

	import errno

	def full(*args, **kwargs):
		raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

	bw = BigWigReader(dense_bw[0])
	monkeypatch.setattr(figwig.bigwig.os, 'open', full)
	with pytest.raises(OSError, match='ulimit -n'):
		bw.read('chr1', [0], 100, n_jobs=1)


###
# Dtypes
###

DTYPES = ['int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64',
	'uint64', 'float16', 'float32', 'float64']
INTEGER_DTYPES = [d for d in DTYPES if d[0] in 'iu']

# Ties, the ends of every type's range and the values beside them, float16's
# subnormals and the values that round into or out of them, infinities and
# NaN, all as float32 values.
SPECIAL_VALUES = [0.0, -0.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.25, 0.75,
	0.1, 2.7, -2.7, 126.5, 127.0, 127.5, 128.0, -128.0, -128.5, -129.0, 254.5,
	255.0, 255.5, 256.0, -1.0, 32767.0, 32767.5, -32768.0, -32769.0, 65504.0,
	65519.0, 65520.0, 65535.0, 65535.5, 65536.0, 2147483520.0, 2147483648.0,
	-2147483648.0, -2147483904.0, 4294967040.0, 4294967296.0, 2.0 ** 63,
	-2.0 ** 63, 2.0 ** 64, -2.0 ** 64, 1e30, -1e30, 3.4e38, -3.4e38, 1e-5,
	6e-8, 5.96e-8, 3e-8, 2.98e-8, 2.9e-8, 1e-45, -6e-8, 2049.0, 2050.5, 4097.0,
	float('inf'), float('-inf'), float('nan')]


def cast_reference(x, dtype):
	"""x, float32 values, in `dtype` with cast='round', and the values
	capped and rounded, worked out with Python's integers and round() for
	an integer type and with numpy's float16 for float16."""

	# Unique by bits, so that -0.0 and 0.0 stay apart.
	dtype = numpy.dtype(dtype)
	bits, inverse = numpy.unique(x.view(numpy.uint32), return_inverse=True)
	unique = bits.view(numpy.float32).astype(numpy.float64)
	stored = numpy.empty(len(unique), dtype=dtype)
	capped = numpy.zeros(len(unique), dtype=bool)
	rounded = numpy.zeros(len(unique), dtype=bool)
	for i, v in enumerate(unique.tolist()):
		if dtype.kind in 'iu':
			info = numpy.iinfo(dtype)
			assert v == v, "an integer type holds no NaN"
			if v > info.max:
				stored[i], capped[i] = info.max, True
			elif v < info.min:
				stored[i], capped[i] = info.min, True
			else:
				w = round(v)
				stored[i], rounded[i] = w, w != v
		elif dtype == numpy.float16:
			if v == v and abs(v) != float('inf') and abs(v) > 65504:
				stored[i], capped[i] = numpy.float16(numpy.copysign(65504.0, v)), True
			else:
				stored[i] = numpy.float16(v)
				rounded[i] = v == v and abs(v) != float('inf') and float(
					stored[i]) != v
		else:
			stored[i] = v

	inverse = inverse.reshape(x.shape)
	return stored[inverse], int(capped[inverse].sum()), int(rounded[
		inverse].sum())


def assert_same_values(a, b):
	"""The same dtype and shape, the same NaN positions, and the same bits
	everywhere else."""

	assert a.shape == b.shape and a.dtype == b.dtype
	if a.dtype.kind == 'f':
		nan_a, nan_b = numpy.isnan(a), numpy.isnan(b)
		numpy.testing.assert_array_equal(nan_a, nan_b)
		a, b = a[~nan_a], b[~nan_b]
	view = 'u{}'.format(a.dtype.itemsize)
	numpy.testing.assert_array_equal(a.view(view), b.view(view))


def special_sections(chrom):
	"""Every special value in a bedGraph, a varStep and a fixedStep
	section of `chrom`, with gaps between items, at bases 0 to 1800."""

	values = SPECIAL_VALUES
	bedgraph = [(7 * i, 7 * i + 3, v) for i, v in enumerate(values)]
	var = [(500 + 6 * i, v) for i, v in enumerate(values)]
	return [(chrom, 1, 0, 0, bedgraph), (chrom, 2, 0, 4, var),
		(chrom, 3, 5, 2, (1000, values))]


@pytest.fixture(scope='module')
def special_bw(tmp_path_factory):
	path = tmp_path_factory.mktemp('bw') / 'special.bw'
	chroms = {'chr1': 1400, 'chr2': 2000}
	write_raw_bigwig(path, chroms, special_sections('chr1') +
		special_sections('chr2'))
	return str(path), chroms


def special_windows():
	"""Windows over every special value, some running past their
	chromosome's end."""

	names = ['chr1'] * 40 + ['chr2'] * 60
	starts = numpy.concatenate([numpy.arange(40) * 37, numpy.arange(60) * 33])
	return names, starts


def test_special_values_are_in_the_file(special_bw):
	path, _ = special_bw
	names, starts = special_windows()
	x = BigWigReader(path).read(names, starts, 100, keep_nan=True)
	found = set(x[numpy.isfinite(x)].tolist())
	for v in SPECIAL_VALUES:
		v = numpy.float32(v)
		if numpy.isfinite(v):
			assert float(v) in found, v
	assert numpy.isnan(x).any() and numpy.isinf(x).any()


@pytest.mark.parametrize('dtype', DTYPES)
@pytest.mark.parametrize('n_jobs', [1, 4])
def test_read_dtype_matches_reference(special_bw, dtype, n_jobs, batching):
	# Every special value of every section kind is stored as the reference
	# stores it, with the same counts, on any number of threads and batches.
	path, _ = special_bw
	names, starts = special_windows()
	bw = BigWigReader(path)
	x = bw.read(names, starts, 100, oob=0.0)
	y, n_capped, n_rounded = bw.read(names, starts, 100, oob=0.0, dtype=dtype,
		cast='round', return_counts=True, n_jobs=n_jobs)

	expected, expected_capped, expected_rounded = cast_reference(x, dtype)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (expected_capped, expected_rounded)
	assert type(n_capped) is int and type(n_rounded) is int
	if dtype not in ('float32', 'float64', 'int64'):
		assert n_capped > 0
	if dtype not in ('float32', 'float64'):
		assert n_rounded > 0


@pytest.mark.parametrize('fixture', ['dense_bw', 'sparse_bw', 'deep_bw'])
@pytest.mark.parametrize('dtype', ['uint8', 'int16', 'uint16', 'float16',
	'float64'])
def test_read_dtype_matches_reference_on_fixtures(request, fixture, dtype,
	batching):
	path, chroms = request.getfixturevalue(fixture)
	rng = numpy.random.default_rng(3)
	names, starts = random_windows(rng, chroms, 2000, 200)
	bw = BigWigReader(path)
	x = bw.read(names, starts, 200, oob=-3.5)
	y, n_capped, n_rounded = bw.read(names, starts, 200, oob=-3.5,
		dtype=dtype, cast='round', return_counts=True)

	expected, expected_capped, expected_rounded = cast_reference(x, dtype)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (expected_capped, expected_rounded)


@pytest.mark.parametrize('dtype', [None, 'float32', numpy.float32,
	numpy.dtype('float32')])
def test_read_dtype_float32_is_the_default(dense_bw, dtype):
	path, chroms = dense_bw
	names, starts = random_windows(numpy.random.default_rng(4), chroms, 500,
		300)
	bw = BigWigReader(path)
	x = bw.read(names, starts, 300)
	y = bw.read(names, starts, 300, dtype=dtype)
	assert_identical(y, x)
	y, n_capped, n_rounded = bw.read(names, starts, 300, dtype=dtype,
		return_counts=True)
	assert_identical(y, x)
	assert (n_capped, n_rounded) == (0, 0)
	assert_identical(read_bigwig(path, names, starts, 300, dtype=dtype), x)


def test_read_dtype_float64_holds_every_value(special_bw):
	path, _ = special_bw
	names, starts = special_windows()
	bw = BigWigReader(path)
	for keep_nan in (False, True):
		x = bw.read(names, starts, 100, keep_nan=keep_nan)
		y, n_capped, n_rounded = bw.read(names, starts, 100, keep_nan=keep_nan,
			dtype='float64', return_counts=True)
		assert_same_values(y, x.astype(numpy.float64))
		assert (n_capped, n_rounded) == (0, 0)


@pytest.mark.parametrize('dtype', INTEGER_DTYPES)
def test_read_integer_dtype_raises_without_round(dense_bw, dtype):
	path, _ = dense_bw
	bw = BigWigReader(path)
	with pytest.raises(ValueError, match="holds float32 values, which {} does "
			"not hold exactly; pass cast='round'".format(dtype)):
		bw.read('chr1', [0], 10, dtype=dtype)
	with pytest.raises(ValueError, match="pass cast='round'"):
		bw.read('chr1', [0], 10, out=numpy.zeros((1, 10), dtype=dtype),
			dtype=dtype)
	with pytest.raises(ValueError, match="pass cast='round'"):
		read_bigwig([path, path], 'chr1', [0], 10, dtype=dtype)


def test_read_float16_raises_beyond_its_range(special_bw, dense_bw):
	# float16 rounds without cast='round', as float32 rounds a float64, but
	# a value beyond +-65504 raises after the read.
	path, _ = special_bw
	names, starts = special_windows()
	with pytest.raises(ValueError, match=r"values read lie beyond \+-65504, "
			"which float16 does not hold; pass cast='round'"):
		BigWigReader(path).read(names, starts, 100, oob=0.0, dtype='float16')

	path, chroms = dense_bw
	names, starts = random_windows(numpy.random.default_rng(5), chroms, 500,
		100)
	bw = BigWigReader(path)
	y, n_capped, n_rounded = bw.read(names, starts, 100, dtype='float16',
		return_counts=True)
	expected = bw.read(names, starts, 100, dtype='float16', cast='round')
	assert_same_values(y, expected)
	assert n_capped == 0 and n_rounded > 0


@pytest.mark.parametrize('dtype', DTYPES)
def test_read_dtype_into_out(special_bw, dtype):
	path, _ = special_bw
	names, starts = special_windows()
	bw = BigWigReader(path)
	expected = bw.read(names, starts, 100, oob=0.0, dtype=dtype, cast='round')
	out = numpy.full((100, 100), 7, dtype=dtype)
	y = bw.read(names, starts, 100, oob=0.0, dtype=dtype, cast='round',
		out=out)
	assert y is out
	assert_same_values(out, expected)

	out = numpy.full((100, 2, 100), 7, dtype=dtype)
	y = read_bigwig([path, path], names, starts, 100, oob=0.0, dtype=dtype,
		cast='round', out=out)
	assert y is out
	assert_same_values(out[:, 0], expected)
	assert_same_values(out[:, 1], expected)


def test_read_out_must_have_the_dtype(dense_bw):
	path, _ = dense_bw
	bw = BigWigReader(path)
	with pytest.raises(ValueError, match="C-contiguous float32 array of shape "
			r"\(1, 10\); pass dtype= to read as another type"):
		bw.read('chr1', [0], 10, out=numpy.zeros((1, 10), dtype=numpy.uint16))
	with pytest.raises(ValueError, match="C-contiguous uint16 array"):
		bw.read('chr1', [0], 10, out=numpy.zeros((1, 10), dtype=numpy.float32),
			dtype='uint16', cast='round')
	with pytest.raises(ValueError, match="C-contiguous float16 array"):
		bw.read('chr1', [0], 10, out=numpy.zeros((1, 20), dtype=numpy.float16)[
			:, ::2], dtype='float16')


@pytest.mark.parametrize('dtype', [bool, numpy.complex64, 'S4', object,
	'datetime64[s]', numpy.longdouble])
def test_read_dtype_not_numeric_raises(dense_bw, dtype):
	path, _ = dense_bw
	with pytest.raises(ValueError, match="dtype must be an integer or float "
			"type of at most 64 bits"):
		BigWigReader(path).read('chr1', [0], 10, dtype=dtype, cast='round')


def test_read_dtype_not_a_dtype_raises(dense_bw):
	path, _ = dense_bw
	with pytest.raises(TypeError, match="dtype is not a dtype: 'float17'"):
		BigWigReader(path).read('chr1', [0], 10, dtype='float17')
	with pytest.raises(ValueError, match="bfloat16, which numpy does not have"):
		BigWigReader(path).read('chr1', [0], 10, dtype='bfloat16')


@pytest.mark.parametrize('cast', ['clip', 'unsafe', None, 1, True])
def test_read_cast_must_be_raise_or_round(dense_bw, cast):
	path, _ = dense_bw
	with pytest.raises(ValueError, match="cast must be 'raise' or 'round'"):
		BigWigReader(path).read('chr1', [0], 10, cast=cast)


def test_read_dtype_given_as_a_torch_type(dense_bw):
	torch = pytest.importorskip('torch')
	path, _ = dense_bw
	bw = BigWigReader(path)
	for torch_dtype, dtype in [(torch.float32, 'float32'), (torch.float16,
			'float16'), (torch.int16, 'int16'), (torch.uint8, 'uint8')]:
		y = bw.read('chr1', [0, 500], 100, dtype=torch_dtype, cast='round')
		assert_same_values(y, bw.read('chr1', [0, 500], 100, dtype=dtype,
			cast='round'))


@pytest.mark.parametrize('dtype', ['uint8', 'int16', 'float16'])
@pytest.mark.parametrize('missing', [0.0, 0.5, -1.0, 300.0, 1e6])
def test_read_dtype_stores_and_counts_missing_and_oob(special_bw, dtype,
	missing):
	# `missing`, on bases no interval covers, on NaN intervals and on
	# chromosomes the file does not have, and `oob` past a chromosome's end,
	# are stored and counted as the values read are.
	path, _ = special_bw
	names, starts = special_windows()
	names = names + ['chrZ'] * 3
	starts = numpy.concatenate([starts, [0, 10, 20]])
	bw = BigWigReader(path)
	x = bw.read(names, starts, 100, missing=missing, oob=missing + 2,
		absent='zero')
	y, n_capped, n_rounded = bw.read(names, starts, 100, missing=missing,
		oob=missing + 2, dtype=dtype, cast='round', return_counts=True,
		absent='zero')

	expected, expected_capped, expected_rounded = cast_reference(x, dtype)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (expected_capped, expected_rounded)


@pytest.mark.parametrize('dtype', INTEGER_DTYPES)
def test_read_integer_dtype_refuses_nan(special_bw, dense_bw, dtype):
	path, _ = special_bw
	names, starts = special_windows()
	bw = BigWigReader(path)
	with pytest.raises(ValueError, match="keep_nan=True keeps NaN, which {} "
			"does not hold".format(dtype)):
		bw.read(names, starts, 100, oob=0.0, dtype=dtype, cast='round',
			keep_nan=True)
	with pytest.raises(ValueError, match="missing is nan, which {} does not "
			"hold".format(dtype)):
		bw.read(names, starts, 100, oob=0.0, missing=numpy.nan, dtype=dtype,
			cast='round')
	with pytest.raises(ValueError, match="oob is nan, which {} does not hold, "
			"and some windows run past the end".format(dtype)):
		bw.read(names, starts, 100, dtype=dtype, cast='round')

	# oob is NaN by default, which is fine where no window runs past the end.
	inside = starts + 100 <= numpy.array([1400 if n == 'chr1' else 2000 for n
		in names])
	y = bw.read(numpy.array(names)[inside], starts[inside], 100, dtype=dtype,
		cast='round')
	expected = bw.read(numpy.array(names)[inside], starts[inside], 100,
		oob=0.0, dtype=dtype, cast='round')
	assert_same_values(y, expected)


def test_read_oob_nan_raises_before_writing_out(special_bw):
	"""An integer read with oob=nan and a window past its chromosome's end
	raises before writing into `out`, even the rows of windows on a
	chromosome the file does not have."""

	path, _ = special_bw
	names, starts = special_windows()
	names = numpy.array(names + ['chrZ'])
	starts = numpy.concatenate([starts, [0]])
	out = numpy.full((len(starts), 100), 7, dtype=numpy.uint8)
	with pytest.raises(ValueError, match="oob is nan"):
		BigWigReader(path).read(names, starts, 100, out=out, dtype='uint8',
			cast='round', absent='zero')
	assert (out == 7).all()


def test_read_float_dtype_keeps_nan_and_infinities(special_bw):
	path, _ = special_bw
	names, starts = special_windows()
	bw = BigWigReader(path)
	for dtype in ('float16', 'float64'):
		x = bw.read(names, starts, 100, keep_nan=True, missing=numpy.nan)
		y, n_capped, n_rounded = bw.read(names, starts, 100, keep_nan=True,
			missing=numpy.nan, dtype=dtype, cast='round', return_counts=True)
		expected, expected_capped, expected_rounded = cast_reference(x, dtype)
		assert_same_values(y, expected)
		assert (n_capped, n_rounded) == (expected_capped, expected_rounded)
		assert numpy.isnan(y).sum() == numpy.isnan(x).sum()
		assert numpy.isinf(y).sum() == numpy.isinf(x).sum()


@pytest.mark.parametrize('dtype', ['uint16', 'float16'])
def test_read_bigwig_dtype_sums_counts_over_files(special_bw, dense_bw,
	dtype):
	paths = [special_bw[0], dense_bw[0], special_bw[0]]
	names, starts = ['chr1'] * 30, numpy.arange(30) * 41
	expected, total_capped, total_rounded = [], 0, 0
	for path in paths:
		y, n_capped, n_rounded = BigWigReader(path).read(names, starts, 100,
			oob=0.0, dtype=dtype, cast='round', return_counts=True)
		expected.append(y)
		total_capped += n_capped
		total_rounded += n_rounded

	for n_jobs in (1, 4):
		y, n_capped, n_rounded = read_bigwig(paths, names, starts, 100, oob=0.0,
			dtype=dtype, cast='round', return_counts=True, n_jobs=n_jobs)
		assert_same_values(y, numpy.stack(expected, axis=1))
		assert (n_capped, n_rounded) == (total_capped, total_rounded)


def test_read_dtype_without_windows(dense_bw):
	path, _ = dense_bw
	bw = BigWigReader(path)
	y, n_capped, n_rounded = bw.read('chr1', [], 10, dtype='uint16',
		cast='round', return_counts=True)
	assert y.shape == (0, 10) and y.dtype == numpy.uint16
	assert (n_capped, n_rounded) == (0, 0)


def float16_test_bits():
	"""Every 4,099th float32 bit pattern, and float16's values, the
	midpoints between them and the float32 values either side of each."""

	sampled = numpy.arange(0, 2 ** 32, 4099, dtype=numpy.uint64).astype(
		numpy.uint32)
	halves = numpy.arange(2 ** 16, dtype=numpy.uint16).view(numpy.float16)
	halves = numpy.unique(halves[numpy.isfinite(halves)].astype(numpy.float32))
	mid = ((halves[1:].astype(numpy.float64) + halves[:-1]) / 2).astype(
		numpy.float32)
	near = numpy.concatenate([halves, mid, numpy.nextafter(mid, numpy.float32(
		numpy.inf)), numpy.nextafter(mid, numpy.float32(-numpy.inf))])
	return numpy.concatenate([sampled, near.view(numpy.uint32)])


@pytest.mark.parametrize('default_engine', ['zlib'], indirect=True)
def test_half_from_double_matches_numpy():
	bits = float16_test_bits()
	values = bits.view(numpy.float32)
	got = numpy.array([figwig._cast._half_from_double(float(v)) for v in
		values.tolist()], dtype=object)
	half = numpy.array(got[:, 0].tolist(), dtype=numpy.uint16)
	capped = got[:, 1].astype(bool)
	rounded = got[:, 2].astype(bool)

	finite = numpy.isfinite(values)
	expected_capped = finite & (numpy.abs(values) > 65504)
	with numpy.errstate(over='ignore', invalid='ignore'):
		expected = numpy.where(expected_capped, numpy.copysign(numpy.float32(
			65504), values), values).astype(numpy.float16)
	nan = numpy.isnan(values)
	numpy.testing.assert_array_equal(half[~nan], expected.view(numpy.uint16)[
		~nan])
	assert numpy.isnan(half.view(numpy.float16)[nan]).all()
	numpy.testing.assert_array_equal(capped, expected_capped)
	numpy.testing.assert_array_equal(rounded, finite & ~expected_capped & (
		expected.astype(numpy.float32) != values))
	assert expected_capped.any() and rounded.any()


@pytest.mark.parametrize('indexed', [False, True])
def test_a_reader_refuses_a_replaced_file(tmp_path, indexed):
	"""The chromosome tree and index a reader holds would place its windows
	wrongly in another file at its path."""

	path = str(tmp_path / 'a.bw')
	values = numpy.ones((1, 100), dtype=numpy.float32)
	figwig.write_bigwig(path, {'chr1': 1000, 'chr2': 1000}, ['chr2'], [0],
		values)
	reader = BigWigReader(path)
	if indexed:
		assert reader.read(['chr2'], [0], 4).sum() == 4

	other = str(tmp_path / 'b.bw')
	figwig.write_bigwig(other, {'chrX': 1000, 'chrY': 1000}, ['chrY'], [0],
		8 * values)
	os.replace(other, path)
	with pytest.raises(ValueError, match='replaced or rewritten'):
		reader.read(['chr2'], [0], 4)


def test_a_relative_path_is_read_after_chdir(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	figwig.write_bigwig('a.bw', {'chr1': 100}, ['chr1'], [0], numpy.ones((1, 10)))
	reader = BigWigReader('a.bw')
	monkeypatch.chdir(os.path.dirname(str(tmp_path)))
	assert reader.read(['chr1'], [0], 10).sum() == 10


@pytest.mark.skipif(not hasattr(os, 'fork'), reason='needs fork')
@pytest.mark.filterwarnings('ignore::DeprecationWarning')
def test_a_child_forked_while_the_index_is_read_does_not_hang(tmp_path):
	path = str(tmp_path / 'a.bw')
	figwig.write_bigwig(path, {'chr1': 100}, ['chr1'], [0], numpy.ones((1, 10)))
	reader = BigWigReader(path)
	with reader._index_lock:
		pid = os.fork()
		if pid == 0:
			signal.alarm(20)
			with reader._index_lock:
				os._exit(0)
	assert os.waitpid(pid, 0)[1] == 0


@pytest.mark.parametrize('dtype', ['>f4', '>i4'])
def test_a_dtype_in_the_other_byte_order_is_refused(tmp_path, dtype):
	path = str(tmp_path / 'a.bw')
	figwig.write_bigwig(path, {'chr1': 100}, ['chr1'], [0], numpy.ones((1, 10)))
	with pytest.raises(ValueError, match='byte order'):
		BigWigReader(path).read(['chr1'], [0], 10, dtype=dtype, cast='round')


def test_files_that_number_chromosomes_differently_share_a_read(tmp_path):
	"""The sorted order of the windows is kept from file to file only where
	the files' chromosome ids are the same."""

	rng = numpy.random.default_rng(1)
	orders = (['chr1', 'chr2', 'chr3'], ['chr3', 'chr1', 'chr2'], ['chr3',
		'chr1', 'chr2'], ['chr2'], ['chr1', 'chr2', 'chr3'])
	paths, tracks = [], []
	for k, names in enumerate(orders):
		paths.append(str(tmp_path / '{}.bw'.format(k)))
		tracks.append({name: rng.integers(1, 99, 3000).astype(numpy.float32) for
			name in names})
		with figwig.BigWigWriter(paths[-1], {name: 3000 for name in names}
				) as writer:
			for name in names:
				writer.write(name, [0], tracks[-1][name][None])

	chroms = rng.choice(['chr1', 'chr2', 'chr3'], 200)
	starts = rng.integers(0, 2900, 200)
	y = read_bigwig(paths, chroms, starts, 100, absent='zero', n_jobs=4)
	for k, track in enumerate(tracks):
		for j in range(200):
			expected = track[chroms[j]][starts[j]:starts[j] + 100] if chroms[j] in \
				track else numpy.zeros(100)
			numpy.testing.assert_array_equal(y[j, k], expected)
