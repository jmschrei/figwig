# test_cuda.py
# Reads onto a GPU through cupy: the device path gives the CPU read's values
# in every mode, by both of its routes, and hands the array to torch through
# DLPack. The tests skip without cupy or without a CUDA device, never on a
# failed import elsewhere.

import pickle

from concurrent.futures import ThreadPoolExecutor

import numpy
import pytest

import figwig._cuda
from figwig import BigWigReader
from figwig import FigWigReader
from figwig import FigWigWriter
from figwig import read_bigwig
from figwig import read_figwig
from figwig import write_bigwig
from figwig import write_figwig

from .test_figwig import reference_tracks
from .test_figwig import write_reference

cupy = pytest.importorskip('cupy')
try:
	N_DEVICES = cupy.cuda.runtime.getDeviceCount()
except Exception:
	N_DEVICES = 0
pytestmark = pytest.mark.skipif(N_DEVICES == 0, reason="no CUDA device")


@pytest.fixture(scope='module')
def fw(tmp_path_factory):
	path = str(tmp_path_factory.mktemp('cuda') / 'reference.fw')
	write_reference(path, reference_tracks())
	return path


@pytest.fixture(params=['scatter', 'pinned'])
def route(request, monkeypatch):
	"""Force each of the two dense routes."""

	monkeypatch.setattr(figwig._cuda, '_SCATTER_DENSITY', 2.0 if request.param
		== 'scatter' else 0.0)
	return request.param


def assert_same(device_array, host_array):
	assert isinstance(device_array, cupy.ndarray)
	assert device_array.shape == host_array.shape
	assert device_array.dtype == host_array.dtype
	got = cupy.asnumpy(device_array)
	numpy.testing.assert_array_equal(numpy.nan_to_num(got, nan=-7), numpy.nan_to_num(
		host_array, nan=-7))


def test_dense_reads_match_the_cpu(fw, route):
	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(0)
	chroms = rng.choice(['chr1', 'chr2'], 40)
	starts = rng.integers(0, 4000, 40)
	for kwargs in ({}, {'dtype': 'float32'}, {'tracks': 'atac_plus'}, {'tracks':
			[3, 0]}, {'dtype': 'float64', 'tracks': ['signal', 'empty']}):
		assert_same(reader.read(chroms, starts, 300, device='cuda', **kwargs),
			reader.read(chroms, starts, 300, **kwargs))
	assert_same(read_figwig(fw, chroms, starts, 300, device=0), read_figwig(fw,
		chroms, starts, 300))
	assert_same(reader.read(chroms[:0], [], 300, device='cuda:0'), reader.read(
		chroms[:0], [], 300))
	# Windows past a chromosome's end: NaN in a float output, 0 in an
	# integer one, as on the CPU.
	assert_same(reader.read(['chr2', 'chrM'], [2900, 10], 300, device='cuda'),
		reader.read(['chr2', 'chrM'], [2900, 10], 300))
	assert_same(reader.read(['chr2', 'chrM'], [2900, 10], 300, tracks=[0, 1],
		dtype='uint16', device='cuda'), reader.read(['chr2', 'chrM'], [2900, 10],
		300, tracks=[0, 1], dtype='uint16'))


def test_sums_labels_bins_and_sparse_on_the_device(fw):
	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(1)
	chroms = rng.choice(['chr1', 'chr2'], 30)
	starts = rng.integers(0, 4000, 30)
	ends = starts + rng.integers(1, 900, 30)
	assert_same(reader.sums(chroms, starts, ends, device='cuda'), reader.sums(
		chroms, starts, ends))
	assert_same(reader.sums(chroms, starts, ends, tracks=1, nan='skip',
		device='cuda'), reader.sums(chroms, starts, ends, tracks=1, nan='skip'))
	assert_same(reader.sums(chroms, starts, ends, tracks=[0, 1, 2, 3, 4][:len(
		starts)] * 6, paired=True, device='cuda'), reader.sums(chroms, starts,
		ends, tracks=[0, 1, 2, 3, 4][:len(starts)] * 6, paired=True))
	labels = [0, 0, 1, 1, 2]
	assert_same(reader.read(chroms, starts, 256, labels=labels, device='cuda'),
		reader.read(chroms, starts, 256, labels=labels))
	assert_same(reader.read(chroms, starts, 256, bins=64, dtype='float64',
		device='cuda'), reader.read(chroms, starts, 256, bins=64, dtype='float64'))
	a = reader.read(chroms, starts, 256, sparse=True, device='cuda')
	b = reader.read(chroms, starts, 256, sparse=True)
	assert a.shape == b.shape and isinstance(a.values, cupy.ndarray)
	for field in ('rows', 'channels', 'offsets', 'values'):
		assert_same(getattr(a, field), getattr(b, field))
	with pytest.raises(TypeError, match="read without device="):
		a.to_scipy()
	with pytest.raises(ValueError, match="cannot be given with device="):
		reader.read(chroms, starts, 256, sparse='csr', device='cuda')


def test_out_on_the_device(fw, route):
	reader = FigWigReader(fw)
	chroms, starts = ['chr1'] * 8, numpy.arange(0, 800, 100)
	want = reader.read(chroms, starts, 128, dtype='float32')
	out = cupy.full(want.shape, 9, dtype=cupy.float32)
	got = reader.read(chroms, starts, 128, dtype='float32', out=out,
		device='cuda')
	assert got is out
	assert_same(out, want)
	with pytest.raises(ValueError, match="C-contiguous cupy array of shape"):
		reader.read(chroms, starts, 128, out=numpy.zeros(want.shape,
			numpy.float32), dtype='float32', device='cuda')
	with pytest.raises(ValueError, match="C-contiguous cupy array of shape"):
		reader.read(chroms, starts, 128, out=cupy.zeros((8, 5, 64), cupy.float32),
			dtype='float32', device='cuda')
	with pytest.raises(ValueError, match="out= cannot be given with sparse"):
		reader.read(chroms, starts, 128, out=out, sparse=True, device='cuda')


def test_device_argument_and_pinned_buffers(fw):
	reader = FigWigReader(fw)
	for bad in ('gpu', 'cuda:x', True):
		with pytest.raises((ValueError, TypeError), match="device must be"):
			reader.read('chr1', [0], 64, device=bad)
	with pytest.raises(Exception):
		reader.read('chr1', [0], 64, device=N_DEVICES + 10)
	# A pinned buffer is kept per shape and dtype and does not survive a
	# pickle, which DataLoader workers take.
	reader.read('chr1', [0, 100], 64, labels=[0, 0, 1, 1, 1], device='cuda')
	assert len(reader._pinned) == 1
	copy = pickle.loads(pickle.dumps(reader))
	assert '_pinned' not in copy.__dict__
	assert_same(copy.read('chr1', [0, 100], 64, device='cuda'), reader.read(
		'chr1', [0, 100], 64))


def test_dlpack_to_torch(fw):
	torch = pytest.importorskip('torch')
	if not torch.cuda.is_available():
		pytest.skip("torch has no CUDA")
	reader = FigWigReader(fw)
	y = reader.read(['chr1'] * 4, [0, 500, 1000, 1500], 256, dtype='float32',
		device='cuda')
	t = torch.from_dlpack(y)
	assert t.is_cuda and t.shape == (4, 5, 256)
	numpy.testing.assert_array_equal(t.cpu().numpy(), reader.read(['chr1'] * 4,
		[0, 500, 1000, 1500], 256, dtype='float32'))


def test_device_needs_cupy(fw, monkeypatch):
	import builtins
	real_import = builtins.__import__

	def no_cupy(name, *args, **kwargs):
		if name == 'cupy':
			raise ImportError('no cupy')
		return real_import(name, *args, **kwargs)

	monkeypatch.setattr(builtins, '__import__', no_cupy)
	with pytest.raises(ImportError, match="device= needs cupy"):
		FigWigReader(fw).read('chr1', [0], 64, device='cuda')


def test_a_written_file_reads_on_the_device(tmp_path):
	path = str(tmp_path / 'w.fw')
	values = numpy.zeros((2, 3, 500), dtype=numpy.float32)
	values[0, 1, 10:20] = 2.5
	values[1, 2, ::7] = 1
	write_figwig(path, {'chr1': 1000}, ['a', 'b', 'c'], 'chr1', [0, 500], values,
		tile=64)
	with FigWigWriter(path, None, ['d'], append=True) as writer:
		writer.write('chr1', [0], numpy.ones((1, 1, 1000)))
	reader = FigWigReader(path)
	assert_same(reader.read('chr1', [0, 500], 500, device='cuda'), reader.read(
		'chr1', [0, 500], 500))


def test_held_tracks_and_absent_chromosomes_on_the_device(fw, route):
	full = FigWigReader(fw)
	reader = FigWigReader(fw, tracks=['signal', 'atac_minus'])
	chroms = numpy.array(['chr1', 'chrX', 'chr2', 'chr1'])
	starts = numpy.array([10, 0, 400, 3000])
	held = chroms != 'chrX'
	for kwargs in ({}, {'tracks': 1}, {'bins': 10}, {'sparse': True}):
		got = reader.read(chroms, starts, 60, device=0, absent='zero', **kwargs)
		want = reader.read(chroms, starts, 60, absent='zero', **kwargs)
		if kwargs.get('sparse'):
			for a, b in zip(got[:4], want[:4]):
				numpy.testing.assert_array_equal(cupy.asnumpy(a), b)
			assert got.shape == want.shape
			continue
		assert_same(got, want)
		assert (want[~held] == 0).all()
	assert_same(reader.read(chroms[held], starts[held], 60, device=0),
		full.read(chroms[held], starts[held], 60, tracks=[2, 1]))
	ends = starts[held] + 500
	assert_same(reader.sums(chroms[held], starts[held], ends, device=0),
		full.sums(chroms[held], starts[held], ends, tracks=[2, 1]))
	out = cupy.full((4, 2, 60), 5, dtype=cupy.float32)
	assert reader.read(chroms, starts, 60, out=out, absent='zero', device=0) is out
	assert_same(out, reader.read(chroms, starts, 60, absent='zero'))


def test_dtypes_and_counts_on_the_device(fw, route):
	"""A read into float16, or into an integer type with cast='round', gives
	the CPU read's values and counts by both routes, and as entries."""

	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(4)
	starts = rng.integers(0, 3000, 30)
	for kwargs in ({'dtype': 'float16'}, {'dtype': 'uint8', 'cast': 'round'},
			{'dtype': 'int8', 'cast': 'round', 'tracks': 'signal'}):
		host = reader.read('chr2', starts, 200, return_counts=True, **kwargs)
		device = reader.read('chr2', starts, 200, return_counts=True,
			device='cuda', **kwargs)
		assert_same(device[0], host[0])
		assert device[1:] == host[1:]
		entries = reader.read('chr2', starts, 200, return_counts=True,
			sparse=True, device='cuda', **kwargs)
		assert entries[0].values.dtype == host[0].dtype
		assert entries[1:] == host[1:]
	with pytest.raises(ValueError, match="NaN, which uint8 does not hold"):
		reader.read('chr1', [700], 100, tracks='signal', dtype='uint8',
			cast='round', device='cuda')


##
# bigWig reads, and reads on several threads


@pytest.fixture(scope='module')
def bigwigs(tmp_path_factory):
	directory = tmp_path_factory.mktemp('cuda_bw')
	rng = numpy.random.default_rng(0)
	paths = [str(directory / name) for name in ('a.bw', 'b.bw')]
	for path in paths:
		values = rng.integers(0, 5, (1, 8000)).astype(numpy.float32)
		write_bigwig(path, {'chr1': 10_000, 'chr2': 10_000}, ['chr1'], [0],
			values)
	return paths


def test_bigwig_reads_match_the_cpu(bigwigs):
	reader = BigWigReader(bigwigs[0])
	chroms, starts = ['chr1', 'chr1', 'chr2'], [0, 9990, 5]
	for kwargs in ({}, {'dtype': 'float16'}, {'dtype': 'uint8', 'cast': 'round',
			'oob': 0.0}, {'keep_nan': True, 'n_jobs': 1}):
		assert_same(reader.read(chroms, starts, 64, device='cuda', **kwargs),
			reader.read(chroms, starts, 64, **kwargs))
		assert_same(read_bigwig(bigwigs, chroms, starts, 64, device=0, **kwargs),
			read_bigwig(bigwigs, chroms, starts, 64, **kwargs))
	assert reader.read([], [], 64, device='cuda').shape == (0, 64)


def test_bigwig_out_and_counts_on_the_device(bigwigs):
	reader = BigWigReader(bigwigs[0])
	out = cupy.zeros((2, 64), cupy.uint8)
	got, capped, rounded = reader.read(['chr1'] * 2, [0, 100], 64, out=out,
		dtype='uint8', cast='round', return_counts=True, device='cuda')
	assert got is out and (capped, rounded) == (0, 0)
	assert_same(got, reader.read(['chr1'] * 2, [0, 100], 64, dtype='uint8',
		cast='round'))
	for bad in (numpy.zeros((2, 64), numpy.float32), cupy.zeros((2, 32),
			cupy.float32)):
		with pytest.raises(ValueError, match='out must be a C-contiguous cupy'):
			reader.read(['chr1'] * 2, [0, 100], 64, out=bad, device='cuda')
	copy = pickle.loads(pickle.dumps(reader))
	assert '_pinned' not in copy.__dict__


def test_bigwig_absent_chromosomes_on_the_device(bigwigs):
	reader = BigWigReader(bigwigs[0])
	with pytest.raises(ValueError, match='chromosomes not in'):
		reader.read(['chrX'], [0], 8, device='cuda')
	y = reader.read(['chrX'], [0], 8, device='cuda', absent='zero')
	numpy.testing.assert_array_equal(y.get(),
		numpy.zeros((1, 8), dtype=numpy.float32))


@pytest.mark.parametrize('kind', ['bigwig', 'dense', 'binned'])
def test_threads_reading_onto_the_device_get_their_own_values(fw, bigwigs, kind,
	monkeypatch):
	"""Each read in flight needs a pinned buffer of its own."""

	monkeypatch.setattr(figwig._cuda, '_SCATTER_DENSITY', 0.0)
	rng = numpy.random.default_rng(1)
	if kind == 'bigwig':
		reader, chrom, kwargs = BigWigReader(bigwigs[0]), 'chr1', {}
	else:
		reader, chrom = FigWigReader(fw), 'chr1'
		kwargs = {'dtype': 'float32'}
		if kind == 'binned':
			kwargs['bins'] = 8
	starts = [rng.integers(0, 3000, 64) for _ in range(8)]
	expected = [reader.read([chrom] * 64, s, 1024, n_jobs=1, **kwargs) for s in
		starts]

	def read(k):
		i = k % len(starts)
		got = reader.read([chrom] * 64, starts[i], 1024, n_jobs=1, device='cuda',
			**kwargs)
		return numpy.array_equal(cupy.asnumpy(got), expected[i], equal_nan=True)

	with ThreadPoolExecutor(4) as pool:
		assert all(pool.map(read, range(160)))


def test_sums_and_absent_windows_land_on_the_named_device(tmp_path):
	if cupy.cuda.runtime.getDeviceCount() < 2:
		pytest.skip('needs 2 GPUs')

	path = tmp_path / 'a.fw'
	write_figwig(path, {'chr1': 100}, ['t0', 't1'], 'chr1', [0], numpy.ones((1, 2,
		10)))
	reader = FigWigReader(path)

	y = reader.sums(['chr1'] * 2, [0, 1], [5, 9], tracks=['t0',
		't1'], paired=True, device='cuda:1')
	assert y.device.id == 1
	for chroms, starts in ((['chrZ'], [0]), (['chrZ', 'chr1'], [0, 0])):
		y = reader.read(chroms, starts, 10, absent='zero', device='cuda:1')
		assert y.device.id == 1
	with pytest.raises(ValueError, match='device must be'):
		reader.sums(['chr1'] * 2, [0, 1], [5, 9], tracks=['t0', 't1'],
			paired=True, device='banana')


def test_bins_that_do_not_divide_the_width_are_refused_on_the_device(tmp_path):
	path = tmp_path / 'a.fw'
	write_figwig(path, {'chr1': 100}, ['t0'], 'chr1', [0], numpy.ones((1, 1, 10)))
	with pytest.raises(ValueError, match='divisor'):
		FigWigReader(path).read(['chr1'], [0], 6, bins=-2, device='cuda')
