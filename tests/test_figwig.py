# test_figwig.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

import os
import pathlib
import sys
import pickle
import shutil
import struct
import zlib
import subprocess
import time
import warnings

import numpy
import pytest
import scipy.sparse

from numpy.testing import assert_array_equal

import figwig
import figwig.figwig
import figwig._cast
import figwig._csr
import figwig._figwig_kernels
import figwig._kernels

from figwig import FigWigReader
from figwig import FigWigWriter
from figwig import is_figwig
from figwig import read_figwig
from figwig import write_figwig
from figwig import SparseEntries
from figwig import SparseWindows

from figwig._figwig_kernels import _check_chunks
from figwig._figwig_kernels import _encode_tiles
from figwig._figwig_kernels import _read_tiles

from .test_bigwig import DTYPES
from .test_bigwig import SPECIAL_VALUES
from .test_bigwig import assert_same_values


CHROM_SIZES = {'chr1': 5000, 'chr2': 3001, 'chrM': 70}
TILE = 64
TRACKS = [
	{'name': 'atac_plus', 'assay': 'ATAC-seq', 'strand': '+'},
	{'name': 'atac_minus', 'assay': 'ATAC-seq', 'strand': '-'},
	{'name': 'signal', 'dtype': 'float32', 'assay': 'DNase-seq'},
	{'name': 'negative', 'assay': 'test'},
	{'name': 'empty', 'assay': 'test'},
]
GROUPS = [['atac_plus', 'atac_minus'], ['signal'], ['negative', 'empty']]


def reference_tracks(random_state=0):
	"""Dense per-base values of five tracks on three chromosomes: scattered
	counts, a dense stretch, float32 signal with a NaN, negative integers,
	and an empty track."""

	rng = numpy.random.default_rng(random_state)
	ref = {}
	for chrom, length in CHROM_SIZES.items():
		values = numpy.zeros((5, length), dtype=numpy.float64)
		for t in range(4):
			idx = rng.choice(length, length // 10, replace=False)
			if t == 2:
				values[t, idx] = rng.normal(0, 1, len(idx)).astype(numpy.float32)
			else:
				values[t, idx] = rng.integers(1, 400, len(idx))
		if length > 900:
			values[1, 100:900] = rng.integers(0, 3, 800)
		values[3] = -values[3]
		if chrom == 'chr1':
			values[2, 777] = numpy.nan
		ref[chrom] = values
	return ref


def write_reference(path, ref, n_jobs=2, tile=TILE, level=6, groups=GROUPS,
	calls=2, width=100, order='positions'):
	"""Write `ref` as windows of `width`, each chromosome in `calls` calls."""

	with FigWigWriter(path, CHROM_SIZES, TRACKS, genome='hg38', attributes={
			'made_by': 'test_figwig'}, tile=tile, groups=groups, level=level,
			n_jobs=n_jobs, order=order) as writer:
		for chrom, length in CHROM_SIZES.items():
			starts = numpy.arange(0, length, width)
			values = numpy.full((len(starts), 5, width), numpy.nan)
			for j, start in enumerate(starts):
				piece = ref[chrom][:, start:start + width]
				values[j, :, :piece.shape[1]] = piece
			for part in numpy.array_split(numpy.arange(len(starts)), calls):
				if len(part) > 0:
					writer.write(chrom, starts[part], values[part])


def expected(ref, chroms, starts, width, tracks, dtype):
	"""The values `read` should give for these windows: NaN past the end
	for floats, 0 for integers."""

	fill = numpy.nan if numpy.dtype(dtype).kind == 'f' else 0
	out = numpy.full((len(starts), len(tracks), width), fill, dtype=dtype)
	for j, (chrom, start) in enumerate(zip(chroms, starts)):
		length = CHROM_SIZES[chrom]
		if start < length:
			piece = ref[chrom][tracks, start:min(length, start + width)]
			out[j, :, :piece.shape[1]] = piece
	return out


def assert_identical(a, b):
	"""The same NaN positions, and the same values everywhere else."""

	assert a.shape == b.shape and a.dtype == b.dtype
	if a.dtype.kind == 'f':
		nan_a, nan_b = numpy.isnan(a), numpy.isnan(b)
		numpy.testing.assert_array_equal(nan_a, nan_b)
		numpy.testing.assert_array_equal(a[~nan_a], b[~nan_b])
	else:
		numpy.testing.assert_array_equal(a, b)


def assert_same_entries(a, b):
	"""Two SparseWindows, or two SparseEntries, hold the same fields."""

	assert type(a) is type(b)
	for x, y in zip(map(numpy.asarray, a), map(numpy.asarray, b)):
		assert x.dtype == y.dtype
		numpy.testing.assert_array_equal(x, y)


def random_windows(rng, n, width):
	chroms = rng.choice(list(CHROM_SIZES), size=n)
	starts = rng.integers(0, max(CHROM_SIZES.values()), size=n)
	return chroms, starts.astype(numpy.int64)


@pytest.fixture(scope='session')
def ref():
	return reference_tracks()


@pytest.fixture(scope='session')
def fw(tmp_path_factory, ref):
	path = str(tmp_path_factory.mktemp('fw') / 'reference.fw')
	write_reference(path, ref)
	return path


@pytest.fixture(scope='session')
def track_fw(tmp_path_factory, ref):
	path = str(tmp_path_factory.mktemp('fw') / 'tracks.fw')
	write_reference(path, ref, order='tracks')
	return path


@pytest.fixture(params=[(256, 1 << 25), (1, 1 << 25), (3, 400)],
	ids=['default_batches', 'one_chunk_batches', 'small_byte_batches'])
def read_batching(request, monkeypatch):
	"""Read in batches of this many chunks and this many bytes."""

	chunks, bytes_ = request.param
	monkeypatch.setattr(figwig.figwig, '_BATCH_CHUNKS', chunks)
	monkeypatch.setattr(figwig.figwig, '_BATCH_BYTES', bytes_)
	return request.param


###
# Values


def test_read_random_windows(fw, ref, read_batching):
	rng = numpy.random.default_rng(1)
	chroms, starts = random_windows(rng, 400, 150)
	reader = FigWigReader(fw)
	y = reader.read(chroms, starts, 150, dtype='float64', n_jobs=3)
	exp = expected(ref, chroms, starts, 150, [0, 1, 2, 3, 4], 'float64')
	exp[:, 2] = exp[:, 2].astype(numpy.float32)
	assert_identical(y, exp)


def test_read_track_subset_and_order(fw, ref):
	rng = numpy.random.default_rng(2)
	chroms, starts = random_windows(rng, 100, 37)
	reader = FigWigReader(fw)
	y = reader.read(chroms, starts, 37, tracks=['negative', 'atac_plus',
		'empty'], dtype='float32')
	assert_identical(y, expected(ref, chroms, starts, 37, [3, 0, 4], 'float32'))

	y = reader.read(chroms, starts, 37, tracks=[1, 1], dtype='float32')
	assert_identical(y, expected(ref, chroms, starts, 37, [1, 1], 'float32'))


def test_read_single_track_gives_two_dimensions(fw, ref):
	reader = FigWigReader(fw)
	y = reader.read('chr1', [0, 64, 4990], 100, tracks='atac_plus')
	assert y.shape == (3, 100) and y.dtype == numpy.uint16
	exp = expected(ref, ['chr1'] * 3, [0, 64, 4990], 100, [0], 'uint16')
	assert_identical(y, exp[:, 0])

	y = reader.read('chr1', [0], 100, tracks=2)
	assert y.shape == (1, 100) and y.dtype == numpy.float32


def test_read_past_the_end(fw, ref):
	reader = FigWigReader(fw)
	y = reader.read('chrM', [50, 70, 100], 40, dtype='float32')
	assert numpy.isnan(y[0, :, 20:]).all() and not numpy.isnan(y[0, :, :20]).any()
	assert numpy.isnan(y[1]).all() and numpy.isnan(y[2]).all()
	assert_identical(y[0, :, :20], ref['chrM'][:, 50:70].astype(numpy.float32))

	y = reader.read('chrM', [50, 70], 40, tracks=['atac_plus', 'negative'])
	assert y.dtype == numpy.int32
	assert (y[0, :, 20:] == 0).all() and (y[1] == 0).all()


def test_read_default_dtype(fw):
	reader = FigWigReader(fw)
	assert reader.read('chr1', [0], 10, tracks=['atac_plus']).dtype == numpy.uint16
	assert reader.read('chr1', [0], 10, tracks=['negative']).dtype == numpy.int16
	assert reader.read('chr1', [0], 10, tracks=['empty']).dtype == numpy.uint8
	assert reader.read('chr1', [0], 10, tracks=['atac_plus', 'negative']).dtype \
		== numpy.int32
	assert reader.read('chr1', [0], 10, tracks=['atac_plus', 'empty']).dtype == \
		numpy.uint16
	assert reader.read('chr1', [0], 10).dtype == numpy.float32


def test_read_requested_dtype(fw, ref):
	reader = FigWigReader(fw)
	for dtype in ('uint32', 'int64', 'float64', numpy.float32, 'int16'):
		y = reader.read('chr1', [0], 200, tracks=['atac_plus'], dtype=dtype)
		assert y.dtype == numpy.dtype(dtype)
		numpy.testing.assert_array_equal(y[0, 0], ref['chr1'][0, :200])


def test_read_dtype_that_cannot_hold_the_values_raises(fw):
	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="does not hold"):
		reader.read('chr1', [0], 10, tracks=['atac_plus'], dtype='uint8')
	with pytest.raises(ValueError, match="does not hold"):
		reader.read('chr1', [0], 10, tracks=['negative'], dtype='uint16')
	with pytest.raises(ValueError, match="float32 and cannot be read"):
		reader.read('chr1', [0], 10, tracks=['signal'], dtype='int32')
	with pytest.raises(ValueError, match="integer or float"):
		reader.read('chr1', [0], 10, dtype='bool')
	with pytest.raises(TypeError, match="not a dtype"):
		reader.read('chr1', [0], 10, dtype=object())


def test_read_out(fw, ref):
	reader = FigWigReader(fw)
	out = numpy.full((3, 2, 50), 7, dtype=numpy.float32)
	y = reader.read('chr1', [0, 100, 200], 50, tracks=[0, 2], out=out)
	assert y is out
	assert_identical(out, expected(ref, ['chr1'] * 3, [0, 100, 200], 50, [0, 2],
		'float32'))

	out = numpy.zeros((3, 50), dtype=numpy.uint16)
	y = reader.read('chr1', [0, 100, 200], 50, tracks='atac_plus', out=out)
	assert y is out

	with pytest.raises(ValueError, match="shape"):
		reader.read('chr1', [0], 50, tracks=[0, 2], out=numpy.zeros((1, 50),
			dtype=numpy.float32))
	with pytest.raises(ValueError, match="float32"):
		reader.read('chr1', [0], 50, tracks=[0, 2], out=numpy.zeros((1, 2, 50),
			dtype=numpy.float64))
	with pytest.raises(ValueError, match="C-contiguous"):
		reader.read('chr1', [0], 50, tracks=[0, 2], out=numpy.zeros((1, 2, 100),
			dtype=numpy.float32)[:, :, ::2])
	with pytest.raises(TypeError, match="numpy array"):
		reader.read('chr1', [0], 50, out=[0])


def test_read_threads_and_batches_do_not_change_values(fw, read_batching):
	rng = numpy.random.default_rng(3)
	chroms, starts = random_windows(rng, 300, 90)
	reader = FigWigReader(fw)
	one = reader.read(chroms, starts, 90, n_jobs=1)
	for n_jobs in (2, 8, -1):
		assert_identical(reader.read(chroms, starts, 90, n_jobs=n_jobs), one)


@pytest.mark.parametrize('without', [('libdeflate',), ('libdeflate', 'zlib')])
def test_read_without_inflate_libraries(fw, ref, monkeypatch, without):
	"""Chunks are inflated by libdeflate, by zlib's library where libdeflate
	cannot be loaded, and by the zlib module where neither can, with the
	same values each way."""

	if 'libdeflate' in without:
		monkeypatch.setattr(figwig.figwig, '_libdeflate_inflate', lambda: None)
	if 'zlib' in without:
		monkeypatch.setattr(figwig.figwig, '_zlib_uncompress', lambda: None)
	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(4)
	chroms, starts = random_windows(rng, 100, 150)
	y = reader.read(chroms, starts, 150, dtype='float64')
	exp = expected(ref, chroms, starts, 150, [0, 1, 2, 3, 4], 'float64')
	exp[:, 2] = exp[:, 2].astype(numpy.float32)
	assert_identical(y, exp)


@pytest.mark.parametrize('level', [None, 0])
@pytest.mark.parametrize('verify', [False, True])
def test_batches_load_alike_in_one_kernel_and_without(tmp_path, ref, monkeypatch,
	level, verify):
	"""A batch of chunks reads, checks and inflates to the same chunks at
	the same positions in the one kernel call as in the code that takes
	over where libc's pread or libdeflate does not load: whole groups, runs
	of chunks out of order and apart, stored chunks and a file of none
	compressed; and without either library there is no kernel to call."""

	from figwig.figwig import _fast_loader, _load_batch, _open_read

	if _fast_loader() is None:
		pytest.skip("libdeflate or libc's pread is not available")
	path = str(tmp_path / 'batches.fw')
	write_reference(path, ref, level=level)
	reader = FigWigReader(path, verify=verify)
	rng = numpy.random.default_rng(3)
	fd = _open_read(path)
	try:
		for g in range(len(reader._groups)):
			kinds, sizes, raws, offsets, crcs = reader._group_index(g)
			live = numpy.flatnonzero(kinds > 0)
			for take in (live, rng.permutation(live)[:max(1, len(live) // 2)],
					live[::3]):
				args = (offsets[take].astype(numpy.int64), sizes[take].astype(
					numpy.int64), kinds[take], int(raws[take].sum()) + 8 * len(take),
					crcs[take])
				fast = _load_batch(reader, fd, *args)
				with monkeypatch.context() as m:
					m.setattr(figwig.figwig, '_libdeflate_inflate', lambda: None)
					assert _fast_loader() is None
					slow = _load_batch(reader, fd, *args)
				# Bytes between and after chunks are padding, never read.
				numpy.testing.assert_array_equal(fast[1], slow[1])
				numpy.testing.assert_array_equal(fast[2], slow[2])
				for at, n in zip(fast[1].tolist(), fast[2].tolist()):
					numpy.testing.assert_array_equal(fast[0][at:at + n], slow[0][at:at + n])
	finally:
		os.close(fd)
	with monkeypatch.context() as m:
		m.setattr(figwig.figwig, '_libc_pread', lambda: None)
		assert _fast_loader() is None
	assert _fast_loader() is not None


def test_read_empty(fw):
	reader = FigWigReader(fw)
	y = reader.read([], [], 10)
	assert y.shape == (0, 5, 10)


def test_read_argument_errors(fw):
	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="not one of the file's chromosomes"):
		reader.read('chr9', [0], 10)
	with pytest.raises(ValueError, match="start before 0"):
		reader.read('chr1', [-1], 10)
	with pytest.raises(ValueError, match="width must be at least 1"):
		reader.read('chr1', [0], 0)
	with pytest.raises(ValueError, match="not one of the file's tracks"):
		reader.read('chr1', [0], 10, tracks=['nope'])
	with pytest.raises(ValueError, match="out of range"):
		reader.read('chr1', [0], 10, tracks=[5])
	with pytest.raises(ValueError, match="at least one track"):
		reader.read('chr1', [0], 10, tracks=[])
	with pytest.raises(TypeError, match="names or indices"):
		reader.read('chr1', [0], 10, tracks=[1.5])
	with pytest.raises(TypeError, match="a list of them"):
		reader.read('chr1', [0], 10, tracks={'a': 1})
	with pytest.raises(TypeError, match="n_jobs"):
		reader.read('chr1', [0], 10, n_jobs=1.5)


def test_select(fw):
	reader = FigWigReader(fw)
	numpy.testing.assert_array_equal(reader.select(assay='ATAC-seq'), [0, 1])
	numpy.testing.assert_array_equal(reader.select(assay='ATAC-seq', strand='-'),
		[1])
	numpy.testing.assert_array_equal(reader.select(name='signal'), [2])
	numpy.testing.assert_array_equal(reader.select(dtype='float32'), [2])
	assert reader.select(assay='none').shape == (0,)
	assert reader.select(strand='+').dtype == numpy.int64


def test_metadata_round_trip(fw):
	reader = FigWigReader(fw)
	assert reader.genome == 'hg38'
	assert reader.attributes == {'made_by': 'test_figwig'}
	assert reader.chrom_sizes == CHROM_SIZES
	assert reader.tile == TILE
	assert [track['name'] for track in reader.tracks] == [track['name'] for
		track in TRACKS]
	assert [track['dtype'] for track in reader.tracks] == ['uint16', 'uint16',
		'float32', 'int16', 'uint8']
	assert [track['group'] for track in reader.tracks] == [0, 0, 1, 2, 2]
	assert reader.tracks[0]['strand'] == '+'
	assert reader.tracks[2]['assay'] == 'DNase-seq'
	assert 'FigWigReader' in repr(reader) and '5 tracks' in repr(reader)


def test_stats(fw, ref):
	reader = FigWigReader(fw)
	for i in range(5):
		values = numpy.concatenate([ref[chrom][i] for chrom in CHROM_SIZES])
		if i == 2:
			values = values.astype(numpy.float32).astype(numpy.float64)
		# A NaN base is stored and read back, but is no part of the sum
		# and no nonzero base, so a file written with its uncovered bases
		# NaN keeps the statistics of its covered ones.
		nonzero = (values != 0) & ~numpy.isnan(values)
		assert reader.stats['nonzero'][i] == nonzero.sum()
		if i == 2:
			assert reader.stats['sum'][i] == pytest.approx(numpy.nansum(values),
				rel=1e-12)
			assert reader.stats['min'][i] == numpy.nanmin(values)
			assert reader.stats['max'][i] == numpy.nanmax(values)
		elif i == 4:
			assert reader.stats['sum'][i] == 0 and reader.stats['min'][i] == 0
			assert reader.stats['max'][i] == 0
		else:
			# The minimum and maximum are those of the nonzero bases, so a
			# track of negative values has a negative maximum.
			assert reader.stats['sum'][i] == values.sum()
			assert reader.stats['min'][i] == values[values != 0].min()
			assert reader.stats['max'][i] == values[values != 0].max()


def test_pickle(fw):
	reader = FigWigReader(fw)
	reader.read('chr1', [0], 10, tracks=['signal'])
	copy = pickle.loads(pickle.dumps(reader))
	# A pickled reader carries no index, and reads it again where it lands.
	assert copy._index[1] is None and copy._index[0] is None
	assert_identical(copy.read('chr2', [100], 500), reader.read('chr2', [100],
		500))
	assert copy._index[1] is not None


def test_read_from_several_threads(fw):
	import threading

	reader = FigWigReader(fw)
	results = {}

	def run(k):
		results[k] = reader.read('chr1', [k * 100], 300, n_jobs=2)

	threads = [threading.Thread(target=run, args=(k,)) for k in range(6)]
	for thread in threads:
		thread.start()
	for thread in threads:
		thread.join()

	for k in range(6):
		assert_identical(results[k], reader.read('chr1', [k * 100], 300))


def test_read_figwig(fw, ref):
	reader = FigWigReader(fw)
	y = read_figwig(fw, 'chr1', [0, 100], 50, tracks=['atac_plus'])
	assert_identical(y, reader.read('chr1', [0, 100], 50, tracks=['atac_plus']))
	y = read_figwig(reader, 'chr1', [0, 100], 50, dtype='float64', n_jobs=1)
	assert y.shape == (2, 5, 50) and y.dtype == numpy.float64
	with pytest.raises(TypeError, match="path or a FigWigReader"):
		read_figwig(3, 'chr1', [0], 10)


def test_is_figwig(fw, tmp_path):
	assert is_figwig(fw) and is_figwig(pathlib.Path(fw))

	bigwig = tmp_path / 'track.bw'
	bigwig.write_bytes(struct.pack('<I', 0x888FFC26) + bytes(60))
	short = tmp_path / 'short.fw'
	short.write_bytes(b'FIG')
	empty = tmp_path / 'empty.fw'
	empty.write_bytes(b'')

	for path in (bigwig, short, empty, tmp_path, tmp_path / 'missing.fw'):
		assert is_figwig(path) is False


###
# Writing


def test_same_bytes_whatever_threads_and_calls(tmp_path, ref):
	"""The file depends on the values and on which calls wrote which groups,
	not on the threads or on how the values were split between calls."""

	paths = [str(tmp_path / name) for name in ('a.fw', 'b.fw', 'c.fw', 'd.fw')]
	write_reference(paths[0], ref, n_jobs=1, calls=1)
	write_reference(paths[1], ref, n_jobs=4, calls=1)
	write_reference(paths[2], ref, n_jobs=1, calls=1, groups=5)
	write_reference(paths[3], ref, n_jobs=3, calls=5, width=37, groups=5)
	contents = []
	for path in paths:
		contents.append(pathlib.Path(path).read_bytes())

	assert contents[0] == contents[1]
	assert contents[2] == contents[3]

	# With several groups, calls interleave the groups' chunks in the file,
	# and the chunks themselves are still the same.
	path = str(tmp_path / 'e.fw')
	write_reference(path, ref, n_jobs=3, calls=5, width=37)
	one, five = FigWigReader(paths[0]), FigWigReader(path)
	for g in range(3):
		kinds, sizes, _, _, _ = one._group_index(g)
		kinds_5, sizes_5, _, _, _ = five._group_index(g)
		numpy.testing.assert_array_equal(kinds, kinds_5)
		numpy.testing.assert_array_equal(sizes, sizes_5)


@pytest.mark.parametrize('tile', [16, 64, 1024, 65536])
@pytest.mark.parametrize('level', [0, 1, 6])
def test_tile_sizes_and_levels_give_the_same_values(tmp_path, ref, tile, level):
	path = str(tmp_path / 'tile.fw')
	write_reference(path, ref, tile=tile, level=level, n_jobs=1)
	reader = FigWigReader(path)
	assert reader.tile == tile
	rng = numpy.random.default_rng(5)
	chroms, starts = random_windows(rng, 60, 200)
	y = reader.read(chroms, starts, 200, dtype='float64')
	exp = expected(ref, chroms, starts, 200, [0, 1, 2, 3, 4], 'float64')
	exp[:, 2] = exp[:, 2].astype(numpy.float32)
	assert_identical(y, exp)


def test_intervals_write_what_windows_write(tmp_path, ref):
	"""Intervals of constant value and windows holding the same values give
	the same bytes."""

	windows, intervals = str(tmp_path / 'w.fw'), str(tmp_path / 'i.fw')
	chrom_sizes = {'chr1': 1000}
	tracks = ['a', 'b']
	bounds = [0, 10, 64, 65, 200, 500, 999, 1000]
	values = numpy.array([[1, 0], [0, 2], [3, 3], [0, 0], [5, 1], [0, 0],
		[9, 9]], dtype=numpy.float64)

	dense = numpy.zeros((2, 1000))
	for (a, b), v in zip(zip(bounds[:-1], bounds[1:]), values):
		dense[:, a:b] = v[:, None]

	write_figwig(windows, chrom_sizes, tracks, 'chr1', [0], dense[None], tile=64)
	write_figwig(intervals, chrom_sizes, tracks, 'chr1', bounds[:-1], values,
		ends=bounds[1:], tile=64)
	with open(windows, 'rb') as a, open(intervals, 'rb') as b:
		assert a.read() == b.read()

	y = FigWigReader(intervals).read('chr1', [0], 1000)
	numpy.testing.assert_array_equal(y[0], dense)


def test_stats_fold_in_the_order_of_one_thread(tmp_path):
	"""A window's partial edge tiles and an interval batch's tiles fold into
	the statistics as one thread folds them, before the whole tiles in
	flight, so values that cancel give the same sum, and file, on any
	number of threads; a value beyond float32 raises from its own call."""

	files = []
	for n_jobs in (1, 2, 4):
		path = str(tmp_path / 'w{}.fw'.format(n_jobs))
		with FigWigWriter(path, {'chr1': 10000}, [{'name': 'a', 'dtype':
				'float64'}], tile=256, n_jobs=n_jobs) as writer:
			v = numpy.zeros((2, 1, 640))
			v[0, 0, 0], v[0, 0, 128], v[0, 0, 384] = 1e16, 1.0, 0.3
			v[1, 0, 0], v[1, 0, 224] = -1e16, 0.1
			writer.write('chr1', [128, 800], v)
			starts = numpy.arange(2000, 4000, 100)
			values = numpy.where(numpy.arange(20) % 7 == 3, -1e16, 0.7)
			values[0] = 1e16
			writer.write('chr1', starts, values[:, None], ends=starts + 90)
		files.append(pathlib.Path(path).read_bytes())
	assert files[1] == files[0] and files[2] == files[0]

	for n_jobs in (1, 4):
		path = str(tmp_path / 'o{}.fw'.format(n_jobs))
		writer = FigWigWriter(path, {'chr1': 100000}, [{'name': 'a', 'dtype':
			'float32'}], tile=64, n_jobs=n_jobs)
		starts = numpy.arange(0, 2000, 10)
		writer.write('chr1', starts, numpy.ones(200)[:, None], ends=starts + 5)
		values = numpy.ones(200)
		values[150] = 1e39
		with pytest.raises(ValueError, match="beyond float32's range"):
			writer.write('chr1', starts + 3000, values[:, None], ends=starts +
				3005)
		writer._abandon()


def test_a_group_holds_fewer_than_2_29_values_per_chunk(tmp_path):
	"""A dense chunk of float64 values takes 8 bytes per value, so a chunk's
	u4 size holds fewer than 2**29 of them: a group of 2**29 / tile tracks,
	whose dense float64 chunks wrote a file no reader could open, is
	refused, and one track fewer is taken."""

	path = str(tmp_path / 'g.fw')
	names = ['t{}'.format(i) for i in range(32768)]
	with pytest.raises(ValueError, match=r"8192 tracks at a tile of 65536 "
			r"bases holds 2\*\*29 or more values"):
		FigWigWriter(path, {'chr1': 10}, names[:8192], tile=65536, groups=8192)
	with pytest.raises(ValueError, match=r"32768 tracks at a tile of 16384"):
		FigWigWriter(path, {'chr1': 10}, names, groups=32768)
	FigWigWriter(path, {'chr1': 10}, names[:8191], tile=65536,
		groups=8191).close()
	assert {track['group'] for track in FigWigReader(path).tracks} == {0}


def test_write_whole_groups_only(tmp_path):
	path = str(tmp_path / 'g.fw')
	writer = FigWigWriter(path, {'chr1': 100}, ['a', 'b', 'c'], groups=[['a',
		'b'], ['c']], tile=16)
	with pytest.raises(ValueError, match="whole groups"):
		writer.write('chr1', [0], numpy.ones((1, 1, 10)), tracks=['a'])
	with pytest.raises(ValueError, match="whole groups"):
		writer.write('chr1', [0], numpy.ones((1, 2, 10)), tracks=['a', 'c'])
	with pytest.raises(ValueError, match="named twice"):
		writer.write('chr1', [0], numpy.ones((1, 2, 10)), tracks=['c', 'c'])
	with pytest.raises(ValueError, match="not one of the writer's tracks"):
		writer.write('chr1', [0], numpy.ones((1, 1, 10)), tracks=['z'])
	with pytest.raises(ValueError, match="out of range"):
		writer.write('chr1', [0], numpy.ones((1, 1, 10)), tracks=[3])
	with pytest.raises(TypeError, match="names or indices"):
		writer.write('chr1', [0], numpy.ones((1, 1, 10)), tracks=[None])

	writer.write('chr1', [0], numpy.ones((1, 2, 10)), tracks=['b', 'a'])
	writer.write('chr1', [0], numpy.full((1, 10), 2.0), tracks='c')
	writer.write('chr1', [10], numpy.full((1, 10), 3.0), tracks=2)
	writer.close()

	y = FigWigReader(path).read('chr1', [0], 20)
	numpy.testing.assert_array_equal(y[0, :2, :10], 1)
	numpy.testing.assert_array_equal(y[0, 2, :10], 2)
	numpy.testing.assert_array_equal(y[0, 2, 10:], 3)
	numpy.testing.assert_array_equal(y[0, :2, 10:], 0)


def test_write_order_and_overlap_errors(tmp_path):
	path = str(tmp_path / 'o.fw')
	writer = FigWigWriter(path, {'chr1': 1000, 'chr2': 1000}, ['a'], tile=64)
	ones = numpy.ones((2, 1, 50))
	with pytest.raises(ValueError, match="must not overlap"):
		writer.write('chr1', [0, 40], ones)
	with pytest.raises(ValueError, match="must not overlap"):
		writer.write('chr1', [0, 10], numpy.ones((2, 1)), ends=[20, 30])
	with pytest.raises(ValueError, match="starts before 0"):
		writer.write('chr1', [-1], ones[:1])
	with pytest.raises(ValueError, match="not one of the writer's"):
		writer.write('chr3', [0], ones[:1])
	with pytest.raises(ValueError, match="past its length"):
		writer.write('chr1', [980], ones[:1])
	with pytest.raises(ValueError, match="past its length"):
		writer.write('chr1', [980], numpy.ones((1, 1)), ends=[1001])
	with pytest.raises(ValueError, match="at or before its start"):
		writer.write('chr1', [10], numpy.ones((1, 1)), ends=[10])
	with pytest.raises(ValueError, match="one end per start"):
		writer.write('chr1', [10], numpy.ones((1, 1)), ends=[20, 30])
	with pytest.raises(ValueError, match="shape"):
		writer.write('chr1', [10], numpy.ones((2, 1, 5)))
	with pytest.raises(ValueError, match="shape"):
		writer.write('chr1', [10], numpy.ones((1, 2, 5)))
	with pytest.raises(ValueError, match="one base wide"):
		writer.write('chr1', [10], numpy.ones((1, 1, 0)))
	with pytest.raises(TypeError, match="numbers"):
		writer.write('chr1', [10], numpy.ones((1, 1, 5), dtype=bool))
	with pytest.raises(TypeError, match="integers"):
		writer.write('chr1', [1.5], ones[:1])
	with pytest.raises(ValueError, match="one-dimensional"):
		writer.write('chr1', [[1]], ones[:1])

	writer.write('chr2', [100, 0], ones)
	with pytest.raises(ValueError, match="before the end of what was written"):
		writer.write('chr2', [120], ones[:1])
	writer.write('chr2', [150], ones[:1])
	writer.write('chr1', [0], ones[:1])
	with pytest.raises(ValueError, match="written again after"):
		writer.write('chr2', [500], ones[:1])
	writer.close()

	reader = FigWigReader(path)
	y = reader.read('chr2', [0], 1000)[0, 0]
	assert y[:50].sum() == 50 and y[50:100].sum() == 0 and y[100:200].sum() == 100
	assert y[200:].sum() == 0
	with pytest.raises(ValueError, match="closed"):
		writer.write('chr1', [500], ones[:1])
	writer.close()


def test_window_past_the_end_needs_nan(tmp_path):
	path = str(tmp_path / 'p.fw')
	values = numpy.full((1, 2, 100), numpy.nan)
	values[0, :, :30] = 4
	with FigWigWriter(path, {'chr1': 80}, ['a', {'name': 'b', 'dtype':
			'float32'}], tile=16) as writer:
		writer.write('chr1', [50], values)
	y = FigWigReader(path).read('chr1', [0], 80, dtype='float64')
	numpy.testing.assert_array_equal(y[0, :, 50:], 4)
	numpy.testing.assert_array_equal(y[0, :, :50], 0)

	with FigWigWriter(path, {'chr1': 80}, ['a', 'b'], tile=16) as writer:
		values[0, 1, 35] = 1
		with pytest.raises(ValueError, match="only where its values are NaN or 0"):
			writer.write('chr1', [50], values)
		values[0, 1, 35] = 0
		writer.write('chr1', [50], values)
		with pytest.raises(ValueError, match="at or past its length"):
			writer.write('chr1', [80], numpy.full((1, 2, 10), numpy.nan))


def test_declared_dtypes_are_checked(tmp_path):
	path = str(tmp_path / 'd.fw')
	writer = FigWigWriter(path, {'chr1': 100}, [{'name': 'a', 'dtype': 'uint8'},
		{'name': 'b', 'dtype': 'int16'}], groups=1, tile=16)
	with pytest.raises(ValueError, match="is NaN"):
		writer.write('chr1', [0], numpy.full((1, 10), numpy.nan), tracks='a')
	with pytest.raises(ValueError, match="not an integer"):
		writer.write('chr1', [0], numpy.full((1, 10), 1.5), tracks='a')
	with pytest.raises(ValueError, match="outside 0 to 255"):
		writer.write('chr1', [0], numpy.full((1, 10), 256), tracks='a')
	with pytest.raises(ValueError, match="outside -32768 to 32767"):
		writer.write('chr1', [0], numpy.full((1, 10), 40000), tracks='b')
	writer.write('chr1', [0], numpy.full((1, 10), 255), tracks='a')
	writer.write('chr1', [0], numpy.full((1, 10), -300), tracks='b')
	writer.close()

	reader = FigWigReader(path)
	assert [track['dtype'] for track in reader.tracks] == ['uint8', 'int16']
	y = reader.read('chr1', [0], 10)
	assert y.dtype == numpy.int16
	numpy.testing.assert_array_equal(y[0], [[255] * 10, [-300] * 10])


@pytest.mark.parametrize('values, dtype', [
	([0, 0], 'uint8'), ([1, 255], 'uint8'), ([256, 7], 'uint16'),
	([65536, 1], 'uint32'), ([4294967295, 0], 'uint32'),
	([-1, 127], 'int8'), ([-129, 5], 'int16'), ([-40000, 2], 'int32'),
	([-1, 2147483648], 'float64'), ([1.5, 2], 'float32'),
	([numpy.nan, 1], 'float32'), ([4294967296, 0], 'float64'),
	([16777217, 0.5], 'float32'), ([0.1, 1e-50], 'float32')])
def test_inferred_dtype(tmp_path, values, dtype):
	path = str(tmp_path / 'i.fw')
	write_figwig(path, {'chr1': 32}, ['a'], 'chr1', [0], numpy.array(values,
		dtype=numpy.float64)[None, None, :], tile=16)
	reader = FigWigReader(path)
	assert reader.tracks[0]['dtype'] == dtype
	y = reader.read('chr1', [0], 2, dtype='float64')[0, 0]
	numpy.testing.assert_array_equal(y, numpy.array(values, dtype=numpy.float32
		if dtype == 'float32' else numpy.float64))


def test_chunk_kinds(tmp_path):
	"""A tile with no values takes no bytes, scattered values are stored
	sparsely, and a filled tile densely, in the narrowest type."""

	path = str(tmp_path / 'k.fw')
	values = numpy.zeros((1, 2, 256))
	values[0, 0, 70] = 3                 # tile 1: sparse, uint8
	values[0, :, 128:192] = 70000 + numpy.arange(64)   # tile 2: dense, uint32
	values[0, 1, 200] = -2               # tile 3: sparse, int8
	write_figwig(path, {'chr1': 256}, ['a', 'b'], 'chr1', [0], values, tile=64)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	assert [(int(k & 7), int((k >> 3) & 15)) for k in kinds] == [(0, 0),
		(2, 0), (1, 2), (2, 3)]
	assert sizes[0] == 0 and (sizes[1:] > 0).all() and (raws[1:] > 0).all()
	numpy.testing.assert_array_equal(reader.read('chr1', [0], 256,
		dtype='float64')[0], values[0])

	# A tile of one value is stored as runs, and a filled tile of a few
	# values too, when that is smaller than storing every base.
	values[0, :, 128:192] = 70000
	write_figwig(path, {'chr1': 256}, ['a', 'b'], 'chr1', [0], values, tile=64)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	assert (int(kinds[2] & 7), int((kinds[2] >> 3) & 15)) == (4, 2)
	assert raws[2] < 64
	assert sizes[0] == 0 and (sizes[1:] > 0).all() and (raws[1:] > 0).all()
	numpy.testing.assert_array_equal(reader.read('chr1', [0], 256,
		dtype='float64')[0], values[0])


def test_zero_tiles_take_no_space(tmp_path):
	sparse, dense = str(tmp_path / 's.fw'), str(tmp_path / 'd.fw')
	chrom_sizes = {'chr1': 1 << 20}
	write_figwig(sparse, chrom_sizes, ['a'], 'chr1', [5], numpy.ones((1, 1, 1)),
		tile=1024)
	write_figwig(dense, chrom_sizes, ['a'], 'chr1', [0], numpy.ones((1, 1,
		1 << 20)), tile=1024)
	assert os.path.getsize(sparse) < 10_000 < os.path.getsize(dense)


def test_writer_arguments(tmp_path):
	path = str(tmp_path / 'a.fw')
	with pytest.raises(TypeError, match="tile must be an integer"):
		FigWigWriter(path, {'chr1': 10}, ['a'], tile=16.0)
	for tile in (8, 100, 1 << 17):
		with pytest.raises(ValueError, match="power of two"):
			FigWigWriter(path, {'chr1': 10}, ['a'], tile=tile)
	with pytest.raises(TypeError, match="list of names or of dicts"):
		FigWigWriter(path, {'chr1': 10}, 'a')
	with pytest.raises(TypeError, match="name or a dict"):
		FigWigWriter(path, {'chr1': 10}, [1])
	with pytest.raises(ValueError, match="no tracks"):
		with FigWigWriter(path, {'chr1': 10}, []):
			pass
	with pytest.raises(ValueError, match="non-empty string 'name'"):
		FigWigWriter(path, {'chr1': 10}, [{'dtype': 'uint8'}])
	with pytest.raises(ValueError, match="named twice"):
		FigWigWriter(path, {'chr1': 10}, ['a', 'a'])
	with pytest.raises(ValueError, match="'group' key"):
		FigWigWriter(path, {'chr1': 10}, [{'name': 'a', 'group': 0}])
	with pytest.raises(ValueError, match="dtype of track 'a' must be one of"):
		FigWigWriter(path, {'chr1': 10}, [{'name': 'a', 'dtype': 'float16'}])
	with pytest.raises(ValueError, match="NaN and infinity are not JSON"):
		FigWigWriter(path, {'chr1': 10}, [{'name': 'a', 'x': float('nan')}])
	with pytest.raises(ValueError, match="longer than 65535 bytes"):
		FigWigWriter(path, {'c' * 70000: 10}, ['a'])
	with pytest.raises(ValueError, match="holds at most"):
		FigWigWriter(path, {'chr1': 2 ** 32 - 1}, ['a'], tile=16)
	with pytest.raises(TypeError, match="not a dtype"):
		FigWigWriter(path, {'chr1': 10}, [{'name': 'a', 'dtype': 3.5}])
	with pytest.raises(TypeError, match="JSON serializable"):
		FigWigWriter(path, {'chr1': 10}, [{'name': 'a', 'x': object()}])
	with pytest.raises(TypeError, match="JSON serializable"):
		FigWigWriter(path, {'chr1': 10}, ['a'], attributes={'x': object()})
	with pytest.raises(TypeError, match="attributes must be a dict"):
		FigWigWriter(path, {'chr1': 10}, ['a'], attributes=[1])
	with pytest.raises(TypeError, match="genome must be a string"):
		FigWigWriter(path, {'chr1': 10}, ['a'], genome=38)
	with pytest.raises(ValueError, match="at least 1"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=0)
	with pytest.raises(TypeError, match="groups must be"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=True)
	with pytest.raises(TypeError, match="groups must be"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=3.5)
	with pytest.raises(ValueError, match="at least one track"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=[[]])
	with pytest.raises(ValueError, match="not one of the tracks"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=[['b']])
	with pytest.raises(ValueError, match="in two groups"):
		FigWigWriter(path, {'chr1': 10}, ['a'], groups=[['a'], ['a']])
	with pytest.raises(ValueError, match="every track must be in a group"):
		FigWigWriter(path, {'chr1': 10}, ['a', 'b'], groups=[['a']])
	with pytest.raises(ValueError, match="engine must be one of"):
		FigWigWriter(path, {'chr1': 10}, ['a'], engine='brotli')
	with pytest.raises(ValueError, match="level must be from"):
		FigWigWriter(path, {'chr1': 10}, ['a'], engine='zlib', level=10)
	with pytest.raises(ValueError, match="n_jobs"):
		FigWigWriter(path, {'chr1': 10}, ['a'], n_jobs=0)
	with pytest.raises(ValueError, match="at least one chromosome"):
		FigWigWriter(path, {}, ['a'])

	writer = FigWigWriter(path, {'chr1': 10}, ['a', {'name': 'b', 'dtype':
		numpy.uint8}], genome='https://example.org/hg38.fa')
	assert 'FigWigWriter' in repr(writer) and '2 tracks' in repr(writer)
	assert writer.tracks[1]['dtype'] == 'uint8'
	writer.close()
	assert FigWigReader(path).genome == 'https://example.org/hg38.fa'


def test_abandoned_file_is_not_a_figwig(tmp_path):
	path = str(tmp_path / 'x.fw')
	with pytest.raises(RuntimeError):
		with FigWigWriter(path, {'chr1': 100}, ['a'], tile=16) as writer:
			writer.write('chr1', [0], numpy.ones((1, 1, 10)))
			raise RuntimeError('stop')

	# The partial file is removed, and the path holds what it held before:
	# here, nothing.
	assert not os.path.exists(path)
	assert not any(name.endswith('.partial') for name in os.listdir(tmp_path))


def test_empty_file_round_trip(tmp_path):
	path = str(tmp_path / 'e.fw')
	with FigWigWriter(path, {'chr1': 100, 'chr2': 50}, ['a', 'b'], tile=16):
		pass

	reader = FigWigReader(path)
	assert [track['dtype'] for track in reader.tracks] == ['uint8', 'uint8']
	y = reader.read(['chr1', 'chr2'], [0, 40], 100, dtype='float32')
	numpy.testing.assert_array_equal(y[0], 0)
	numpy.testing.assert_array_equal(y[1, :, :10], 0)
	assert numpy.isnan(y[1, :, 10:]).all()


def test_write_figwig_round_trip(tmp_path):
	path = str(tmp_path / 'w.fw')
	rng = numpy.random.default_rng(6)
	chroms = numpy.array(['chr2', 'chr1', 'chr1'])
	starts = numpy.array([300, 2500, 1000])
	y_hat = rng.random((3, 2, 1000), dtype=numpy.float32)
	write_figwig(path, CHROM_SIZES, ['plus', 'minus'], chroms, starts, y_hat,
		genome='hg38', tile=1024, level=1, n_jobs=1)
	y = read_figwig(path, chroms, starts, 1000)
	assert y.dtype == numpy.float32
	numpy.testing.assert_array_equal(y, y_hat)

	write_figwig(path, CHROM_SIZES, ['plus', 'minus'], 'chr1', [10, 20],
		[[1, 2], [3, 4]], ends=[15, 30])
	y = read_figwig(path, 'chr1', [10], 20)
	numpy.testing.assert_array_equal(y[0, :, :5], [[1] * 5, [2] * 5])
	numpy.testing.assert_array_equal(y[0, :, 5:10], 0)
	numpy.testing.assert_array_equal(y[0, :, 10:], [[3] * 10, [4] * 10])


def test_many_tracks_and_groups(tmp_path):
	"""A file of many small groups, read a few tracks at a time and all at
	once."""

	path = str(tmp_path / 'm.fw')
	rng = numpy.random.default_rng(7)
	n_tracks = 37
	values = rng.poisson(0.05, (3, n_tracks, 500)).astype(numpy.float64)
	names = ['t{}'.format(i) for i in range(n_tracks)]
	write_figwig(path, {'chr1': 2000}, names, 'chr1', [0, 500, 1500], values,
		groups=5, tile=128)
	reader = FigWigReader(path)
	assert [track['group'] for track in reader.tracks] == [i // 5 for i in range(
		n_tracks)]
	y = reader.read('chr1', [0, 500, 1500], 500)
	assert y.dtype == numpy.uint8
	numpy.testing.assert_array_equal(y, values)
	picked = [36, 0, 17, 18]
	y = reader.read('chr1', [250], 500, tracks=picked, dtype='float64')
	numpy.testing.assert_array_equal(y[0, :, :250], values[0, picked, 250:])
	numpy.testing.assert_array_equal(y[0, :, 250:], values[1, picked, :250])


###
# Corrupt files


def corrupt_cases(fw):
	"""{name: (the bytes of a damaged copy of `fw`, the message that refuses
	it)}. A changed header carries its own checksum, but for one, so that the
	check of the field is what refuses it."""

	data = pathlib.Path(fw).read_bytes()

	cases = {}
	for n in (0, 10, 127, 128, 200, len(data) // 2, len(data) - 1):
		cases['truncated_{}'.format(n)] = (data[:n], "too short to hold a header"
			if n < 128 else "may be truncated")

	header = numpy.frombuffer(data[:128], dtype=figwig.figwig._HEADER)

	def with_header(match, reseal=True, **fields):
		copy = header.copy()
		for key, value in fields.items():
			copy[key] = value
		if reseal:
			copy['header_crc'] = figwig.figwig._header_crc(copy.tobytes())
		return copy.tobytes() + data[128:], match

	cases['unsealed_header'] = with_header("header does not match its checksum",
		reseal=False, tile=128)
	cases['bad_version'] = with_header("version 0 of the format", version=0)
	cases['newer_version'] = with_header("a newer figwig wrote it", version=2)
	cases['huge_groups'] = with_header("ends inside its index",
		n_groups=2 ** 32 - 1)
	cases['short_length'] = with_header("header says 100", length=100)
	cases['table_outside'] = with_header("a table lies outside the file",
		chroms=len(data) + 5)
	cases['no_tracks'] = with_header("no chromosomes, tracks or groups",
		n_tracks=0)
	cases['more_tracks'] = with_header("does not describe its 6 tracks",
		n_tracks=6)
	cases['more_groups'] = with_header("tables do not match their checksum",
		n_groups=4)
	cases['bad_metadata'] = with_header("metadata is not a JSON document",
		metadata_length=3)

	def flipped(start, stop, mask, match):
		copy = bytearray(data)
		for k in range(start, min(stop, len(copy))):
			copy[k] ^= mask
		return bytes(copy), match

	for key in ('chroms', 'tracks', 'metadata', 'index'):
		offset = int(header[key][0])
		cases['flipped_' + key] = flipped(offset, offset + 40, 0xFF,
			"tables do not match their checksum")
	# The first chunk's bytes lie right after the header.
	cases['flipped_chunk'] = flipped(140, 160, 0x55,
		"does not match its checksum; the file is corrupt")
	return cases


def test_corrupt_files_are_refused_with_the_reason(tmp_path, fw):
	path = str(tmp_path / 'corrupt.fw')
	for name, (content, match) in corrupt_cases(fw).items():
		pathlib.Path(path).write_bytes(content)
		with pytest.raises(ValueError) as caught:
			reader = FigWigReader(path)
			reader.read(['chr1', 'chr2', 'chrM'], [0, 1000, 0], 2000)
		assert match in str(caught.value) and path in str(caught.value), name


def test_corrupt_index_runs_raise(tmp_path, fw):
	reader = FigWigReader(fw)
	with open(fw, 'rb') as handle:
		data = bytearray(handle.read())

	offset = int(reader._directory[0])
	n_runs = struct.unpack_from('<I', data, offset)[0]
	assert n_runs >= 1
	at = offset + 8
	runs = numpy.frombuffer(bytes(data[at:at + n_runs *
		figwig.figwig._RUN.itemsize]), dtype=figwig.figwig._RUN).copy()
	n_bytes = struct.unpack_from('<II', data, at + runs.nbytes)[1]
	end = at + runs.nbytes + 8 + n_bytes

	def write(runs_, name, recompute=True):
		# The record's CRC is recomputed, so that the checks on the runs
		# themselves are what refuses the file.
		path = str(tmp_path / name)
		copy = bytearray(data)
		copy[at:at + runs.nbytes] = runs_.tobytes()
		if recompute:
			struct.pack_into('<I', copy, offset + 4, zlib.crc32(copy[at:end]))
		with open(path, 'wb') as handle:
			handle.write(copy)
		return path

	bad = runs.copy()
	bad['bytes'][0] += 1
	with pytest.raises(ValueError, match="does not match its checksum"):
		FigWigReader(write(bad, 'crc.fw', recompute=False)).read('chr1', [0], 10)
	with pytest.raises(ValueError, match="do not add up"):
		FigWigReader(write(bad, 'bytes.fw')).read('chr1', [0], 10)

	bad = runs.copy()
	bad['last'][0] = reader._n_tiles + 10
	with pytest.raises(ValueError, match="out of order or lies outside"):
		FigWigReader(write(bad, 'last.fw')).read('chr1', [0], 10)

	bad = runs.copy()
	bad['offset'][0] = 2 ** 63
	with pytest.raises(ValueError, match="outside the file"):
		FigWigReader(write(bad, 'offset.fw')).read('chr1', [0], 10)


def test_file_cut_short_during_a_read_raises(tmp_path, fw, monkeypatch):
	"""A file that loses the end of its last chunk after a read has checked
	it, as when another process rewrites it."""

	path = str(tmp_path / 'cut.fw')
	shutil.copyfile(fw, path)
	reader = FigWigReader(path)
	ends = []
	for g in range(len(GROUPS)):
		kinds, sizes, _, offsets, _ = reader._group_index(g)
		ends.append(int((offsets + sizes)[kinds > 0].max(initial=0)))
	monkeypatch.setattr(FigWigReader, '_check_file', lambda self: None)
	os.truncate(path, max(ends) - 3)
	with pytest.raises(ValueError, match="ends inside a chunk"):
		for chrom, length in CHROM_SIZES.items():
			reader.read(chrom, [0], length)


###
# Kernels


class TileEncoder:
	"""The arrays `_encode_tiles` fills, kept from one call to the next."""

	def __init__(self, tile, n_tiles, n_tracks):
		self.tile = tile
		self.classes = numpy.zeros(n_tracks, dtype=numpy.int64)
		self.stats = numpy.zeros((n_tracks, 5))
		self.arrays = (numpy.zeros((n_tracks, tile)), numpy.zeros(10000,
			dtype=numpy.uint8), numpy.zeros(n_tiles + 1, dtype=numpy.int64),
			numpy.zeros(n_tiles, dtype=numpy.uint8), self.stats)

	def encode(self, tiles, start, values, keep_last=False):
		"""Encode `tiles` from one window of (1, tracks, width) values at
		`start`; `keep_last` leaves the last tile open in the buffer."""

		buffer, out, bounds, kinds, stats = self.arrays
		n = len(tiles)
		return _encode_tiles(self.tile, numpy.array(tiles), numpy.zeros(n,
			dtype=numpy.int64), numpy.ones(n, dtype=numpy.int64), numpy.array([
			start]), numpy.array([start + values.shape[2]]), values, True, buffer,
			keep_last, self.classes, True, False, out, bounds, kinds, stats,
			numpy.zeros((len(kinds), len(buffer)), numpy.float32))


def test_encode_tiles_layout():
	"""The bytes of a dense and of a sparse chunk, read back by hand."""

	tile = 16
	values = numpy.zeros((1, 2, 32))
	values[0, 0, :16] = numpy.arange(16)         # tile 0: dense, uint8
	values[0, 1, :16] = 1
	values[0, 0, 20] = 300                        # tile 1: sparse, uint16
	values[0, 1, 17] = 5
	values[0, 1, 31] = 6
	encoder = TileEncoder(tile, n_tiles=2, n_tracks=2)
	encoder.stats[:, 2], encoder.stats[:, 3] = numpy.inf, -numpy.inf
	n = encoder.encode([0, 1], 0, values)
	buffer, out, bounds, kinds, stats = encoder.arrays
	assert n == 2 and not buffer.any()
	assert kinds[0] == 1 | (0 << 3) and kinds[1] == 2 | (1 << 3)
	# The sparse chunk: the entries in all, the bytes of each track's
	# offsets, three one-byte varints padded to 4, three uint16 values,
	# padded to 8.
	assert bounds.tolist() == [0, 32, 32 + 4 + 8 + 4 + 6 + 2]
	numpy.testing.assert_array_equal(out[:16], numpy.arange(16))
	numpy.testing.assert_array_equal(out[16:32], 1)
	assert out[32:44].view(numpy.uint32).tolist() == [3, 1, 2]
	assert out[44:48].tolist() == [4, 1, 14, 0]
	sparse_values = out[48:54].view(numpy.uint16)
	assert sparse_values.tolist() == [300, 5, 6]
	assert stats[:, 1].tolist() == [16, 18] and stats[:, 0].tolist() == [420, 27]
	assert stats[:, 3].tolist() == [300, 6] and stats[:, 4].tolist() == [0, 0]


def test_encode_tiles_varints_and_ones():
	"""Offsets of 128 and more take two varint bytes, and a tile whose
	nonzero values are all 1 stores no values."""

	tile = 1024
	values = numpy.zeros((1, 1, 1024))
	values[0, 0, [0, 127, 128, 1023]] = 1
	encoder = TileEncoder(tile, n_tiles=1, n_tracks=1)
	encoder.encode([0], 0, values)
	_, out, bounds, kinds, stats = encoder.arrays
	assert kinds[0] == 2 | (7 << 3)
	assert out[:8].view(numpy.uint32).tolist() == [4, 5]
	# The differences 0, 127 and 1 take a byte each, and 895 two.
	assert out[8:14].tolist() == [0, 127, 1, 0x80 | (895 & 127), 895 >> 7, 0]
	assert bounds[1] == 16 and stats[0].tolist() == [4, 4, 0, 1, 0]


def test_encode_tiles_runs_and_float64():
	"""A tile of one value is stored as runs: the changes of value, as
	varints, then the value from each change on. An integer above 2**24
	next to a fraction makes the chunk float64."""

	tile = 64
	values = numpy.zeros((1, 2, 64))
	values[0, 0, :] = 3                 # one run
	values[0, 1, 10:20] = 2.5           # a run, back to 0, then a run
	values[0, 1, 40:50] = 2.5
	encoder = TileEncoder(tile, n_tiles=1, n_tracks=2)
	_, out, bounds, kinds, stats = encoder.arrays
	encoder.encode([0], 0, values)
	assert kinds[0] == 4 | (6 << 3)
	# Five changes: the bytes of each track's varints, the varints (0; 10,
	# 10, 20, 10), padding to 4, five float32 values.
	assert out[:12].view(numpy.uint32).tolist() == [5, 1, 4]
	assert out[12:17].tolist() == [0, 10, 10, 20, 10]
	assert out[20:40].view(numpy.float32).tolist() == [3, 2.5, 0, 2.5, 0]
	assert bounds[1] == 40 and stats[:, 1].tolist() == [64, 20]

	values[0, 0, 5] = 16777217
	kinds[:] = 0
	encoder.encode([0], 0, values)
	assert kinds[0] == 4 | (8 << 3)
	assert out[20:28].view(numpy.float64).tolist() == [3]
	assert out[28:36].view(numpy.float64).tolist() == [16777217]

	# A float32 track keeps float32's rounding of the same value.
	encoder.classes[0] = 1
	kinds[:] = 0
	encoder.encode([0], 0, values)
	assert kinds[0] == 4 | (6 << 3)
	assert out[24:28].view(numpy.float32).tolist() == [16777216]


def test_encode_tiles_keeps_an_open_tile():
	tile = 16
	values = numpy.ones((1, 1, 24))
	encoder = TileEncoder(tile, n_tiles=2, n_tracks=1)
	buffer, out, _, kinds, stats = encoder.arrays
	n = encoder.encode([0, 1], 0, values, keep_last=True)
	# A tile of ones is one run: its change at 0, to 1, as uint8.
	assert n == 1 and kinds[0] == 4 and buffer[0, :8].sum() == 8
	assert out[:8].view(numpy.uint32).tolist() == [1, 1]
	assert out[8:13].tolist() == [0, 0, 0, 0, 1]
	assert buffer[0, 8:].sum() == 0 and stats[0, 1] == 16

	# The open tile is then encoded by scanning the buffer, with the values
	# a later call adds: two runs.
	more = numpy.full((1, 1, 8), 2.0)
	n = encoder.encode([1], 24, more)
	assert n == 1 and kinds[0] == 4 and not buffer.any()
	assert out[:8].view(numpy.uint32).tolist() == [2, 2]
	assert out[8:14].tolist() == [0, 8, 0, 0, 1, 2]
	assert stats[0, 1] == 32 and stats[0, 0] == 40


def test_check_chunks_rejects_short_and_overrunning_chunks():
	tile, n_tracks = 16, 1
	data = numpy.zeros(64, dtype=numpy.uint8)
	failed = numpy.zeros(4, dtype=numpy.int64)
	positions = numpy.array([0, 0, 0, 0], dtype=numpy.int64)
	# dense uint8 of 16 bytes: a length of 16 passes, 15 fails; an unknown
	# kind fails; a sparse chunk whose one offset is past the tile fails.
	data[:8].view(numpy.uint32)[:] = [1, 1]
	data[8] = 16
	slots = numpy.array([0])
	kinds = numpy.array([1, 1, 3, 2], dtype=numpy.uint8)
	lengths = numpy.array([16, 15, 16, 16], dtype=numpy.int64)
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		slots, failed) == 3
	assert failed.tolist() == [0, 1, 1, 1]

	# An offset of 15 passes; a varint that runs past the track's bytes, or
	# bytes the varints do not fill, fail. The offsets of a track that is
	# not read are only counted: an offset past the tile passes there, and
	# a varint that does not end is one short of the total.
	data[8] = 15
	failed[:] = 0
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		slots, failed) == 2 and failed[3] == 0
	data[8] = 128 | 15
	failed[:] = 0
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		slots, failed) == 3
	failed[:] = 0
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		numpy.array([-1]), failed) == 3
	data[8] = 16
	failed[:] = 0
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		numpy.array([-1]), failed) == 2
	data[8] = 15
	data[4:8].view(numpy.uint32)[0] = 2
	failed[:] = 0
	assert _check_chunks(tile, data, positions, lengths, kinds, n_tracks,
		slots, failed) == 3


@pytest.mark.cast
def test_read_tiles_zero_chunk_writes_zeros():
	out = numpy.full((1, 2, 10), 9, dtype=numpy.int32)
	_read_tiles(16, numpy.zeros(8, dtype=numpy.uint8), numpy.zeros(0,
		dtype=numpy.int64), numpy.zeros(0, dtype=numpy.uint8), 2,
		numpy.array([1, -1]), numpy.array([-1]), numpy.array([0]),
		numpy.array([4]), numpy.array([0]), out, False, numpy.zeros((0, 0)), 1,
		numpy.zeros(0, dtype=numpy.int64), 0, numpy.zeros(4), numpy.zeros(2,
		dtype=numpy.int32), numpy.zeros((2, 3), dtype=numpy.int64))
	numpy.testing.assert_array_equal(out[0, 1], 0)
	numpy.testing.assert_array_equal(out[0, 0], 9)


def test_without_jit(tmp_path, ref):
	"""With NUMBA_DISABLE_JIT=1 the kernels are plain Python functions, and
	a small file writes and reads the same values."""

	script = """
import numpy, sys
from figwig import FigWigWriter
from figwig import is_figwig
from figwig import FigWigReader
values = numpy.zeros((1, 2, 100))
values[0, 0, 5] = 3
values[0, 1, 40:70] = 2.5
with FigWigWriter(sys.argv[1], {'chr1': 100}, ['a', 'b'], tile=32) as w:
	w.write('chr1', [0], values)
y = FigWigReader(sys.argv[1]).read('chr1', [0, 50], 60, dtype='float64')
assert numpy.array_equal(y[0], values[0, :, :60]), y[0]
assert numpy.array_equal(y[1, :, :50], values[0, :, 50:]) and numpy.isnan(y[1, :, 50:]).all()
print('ok')
"""
	result = subprocess.run([sys.executable, '-c', script, str(tmp_path /
		'nojit.fw')], env=dict(os.environ, NUMBA_DISABLE_JIT='1',
		OPENBLAS_NUM_THREADS='1'), capture_output=True, text=True, timeout=600)
	assert result.returncode == 0, result.stderr
	assert result.stdout.strip() == 'ok'


###
# Sparse reads, sums per label, and nonzero bases as entries


def sparse_to_dense(found, dtype='float64'):
	out = numpy.zeros(found.shape, dtype=dtype)
	out[found.rows, found.channels, found.offsets] = found.values
	return out


def test_sparse_read_matches_dense(fw, ref, read_batching):
	rng = numpy.random.default_rng(20)
	chroms, starts = random_windows(rng, 200, 150)
	reader = FigWigReader(fw)
	found = reader.read(chroms, starts, 150, sparse=True, dtype='float64')
	assert isinstance(found, SparseWindows) and found.shape == (200, 5, 150)
	dense = reader.read(chroms, starts, 150, dtype='float64')
	# Bases past a chromosome's end are NaN in every channel of the dense
	# read and absent from the entries; a NaN value is an entry.
	past = numpy.isnan(dense).all(axis=1)
	dense[numpy.broadcast_to(past[:, None, :], dense.shape)] = 0
	numpy.testing.assert_array_equal(sparse_to_dense(found), dense)
	assert (found.values != 0).all()
	order = numpy.lexsort((found.offsets, found.channels, found.rows))
	numpy.testing.assert_array_equal(order, numpy.arange(len(order)))

	found = reader.read(chroms, starts, 150, tracks=['negative', 'atac_plus',
		'negative'], sparse=True)
	assert found.values.dtype == numpy.int32 and found.shape == (200, 3, 150)
	dense = reader.read(chroms, starts, 150, tracks=['negative', 'atac_plus',
		'negative'])
	numpy.testing.assert_array_equal(sparse_to_dense(found, 'int32'), dense)

	found = reader.read(chroms, starts, 150, tracks='signal', sparse=True)
	assert found.shape == (200, 1, 150) and found.values.dtype == numpy.float32
	empty = reader.read([], [], 10, sparse=True)
	assert empty.shape == (0, 5, 10) and len(empty.values) == 0


@pytest.mark.parametrize('dtype', [None, 'float32', 'float64', 'int32'])
@pytest.mark.parametrize('tracks', [None, ['negative', 'atac_plus',
	'negative'], 'atac_minus'])
def test_to_scipy_matches_dense(either_fw, tracks, dtype):
	"""The matrix is the dense read with each window's channels laid end to
	end, in both orders, for every track, one repeated and one alone."""

	if tracks is None and dtype == 'int32':
		tracks = ['atac_plus', 'atac_minus']
	rng = numpy.random.default_rng(23)
	chroms, starts = random_windows(rng, 120, 150)
	reader = FigWigReader(either_fw)
	found = reader.read(chroms, starts, 150, tracks=tracks, dtype=dtype,
		sparse=True)
	X = found.to_scipy()
	dense = reader.read(chroms, starts, 150, tracks=tracks, dtype=dtype)
	assert isinstance(X, scipy.sparse.csr_array)
	assert X.shape == (120, dense.size // 120) and X.dtype == dense.dtype
	assert X.nnz == len(found.values) > 0
	X.check_format(full_check=True)
	assert X.has_canonical_format
	assert X.indices.dtype == X.indptr.dtype == numpy.int32

	# Bases past a chromosome's end are NaN in a dense float read.
	lengths = numpy.array([CHROM_SIZES[chrom] for chrom in chroms])
	past = starts[:, None] + numpy.arange(150) >= lengths[:, None]
	assert past.any()
	dense = dense.reshape(120, -1, 150)
	dense[numpy.broadcast_to(past[:, None, :], dense.shape)] = 0
	numpy.testing.assert_array_equal(X.toarray(), dense.reshape(120, -1))


def test_to_scipy_windows_without_entries(fw):
	"""Windows on absent chromosomes are empty rows, first, last and
	between; a read of no windows is a matrix of no rows."""

	reader = FigWigReader(fw)
	chroms = ['chrX', 'chr1', 'chrX', 'chr1', 'chrX']
	starts = [0, 10, 5, 300, 9]
	X = reader.read(chroms, starts, 60, sparse=True, absent='zero').to_scipy()
	dense = reader.read(chroms, starts, 60, absent='zero')
	assert X.nnz > 0 and X[[0, 2, 4]].nnz == 0
	numpy.testing.assert_array_equal(X.toarray(), dense.reshape(5, -1))

	X = reader.read(['chrX'], [0], 60, sparse=True, absent='zero').to_scipy()
	assert X.shape == (1, 300) and X.nnz == 0
	X = reader.read([], [], 10, sparse=True).to_scipy()
	assert X.shape == (0, 50) and X.nnz == 0


@pytest.mark.parametrize('width, index', [(2 ** 30 - 1, numpy.int32), (
	2 ** 30, numpy.int64)])
def test_to_scipy_wide_indices(width, index):
	"""Columns past int32 are int64, and do not wrap."""

	found = SparseWindows(numpy.array([0, 2]), numpy.array([0, 1]), numpy.array(
		[3, width - 1]), numpy.array([5, 7], dtype=numpy.uint8), (3, 2, width))
	X = found.to_scipy()
	assert X.shape == (3, 2 * width)
	assert X.indices.dtype == X.indptr.dtype == index
	assert X.indices.tolist() == [3, 2 * width - 1]
	assert X.indptr.tolist() == [0, 1, 1, 2]
	assert X[2, 2 * width - 1] == 7


def test_to_scipy_refuses(fw, monkeypatch):
	reader = FigWigReader(fw)
	half = reader.read('chr1', [0], 60, tracks='atac_plus', sparse=True,
		dtype='float16')
	with pytest.raises(ValueError, match="do not support float16"):
		half.to_scipy()
	found = reader.read('chr1', [0], 60, sparse=True)
	with pytest.raises(TypeError, match="read without device="):
		found._replace(values=memoryview(found.values)).to_scipy()
	monkeypatch.setitem(sys.modules, 'scipy.sparse', None)
	with pytest.raises(ImportError, match=r"figwig\[scipy\]"):
		found.to_scipy()


@pytest.mark.parametrize('ascending', [True, False])
def test_sparse_read_sorts_on_threads(fw, read_batching, monkeypatch, ascending):
	"""A sparse read's entries, sorted from its tasks' parts by a counting
	sort cut among threads, or by keys where a bucket's offsets would not
	ascend, are those one thread gives, in the same type."""

	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(22)
	chroms, starts = random_windows(rng, 300, 150)
	picks = (None, ['negative', 'atac_plus', 'signal'])
	ones = [reader.read(chroms, starts, 150, tracks=tracks, sparse=True,
		n_jobs=1) for tracks in picks]
	monkeypatch.setattr(figwig.figwig, '_GATHER_PER_THREAD', 1)
	monkeypatch.setattr(figwig.figwig, '_GATHER_ROW_BYTES', 1 << 20)
	if not ascending:
		monkeypatch.setattr(figwig.figwig, '_bucket_ascending', lambda *a: False)
	for tracks, one in zip(picks, ones):
		several = reader.read(chroms, starts, 150, tracks=tracks, sparse=True,
			n_jobs=4)
		for a, b in zip((one.rows, one.channels, one.offsets, one.values), (
				several.rows, several.channels, several.offsets, several.values)):
			assert a.dtype == b.dtype
			numpy.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('n_threads', [1, 4])
def test_sparse_gather_sorts_offsets_that_do_not_ascend(fw, monkeypatch,
	n_threads):
	"""Parts whose offsets ascend within each (row, channel) are sorted by
	the counting sort alone; parts whose offsets do not are still sorted by
	row, channel and offset."""

	class Task:
		def __init__(self, rows, channels, offsets, values):
			self.entries = (numpy.array(rows), numpy.array(channels),
				numpy.array(offsets), numpy.array(values, dtype=numpy.float32))

	monkeypatch.setattr(figwig.figwig, '_GATHER_PER_THREAD', 1)
	monkeypatch.setattr(figwig.figwig, '_GATHER_ROW_BYTES', 1 << 20)
	reader = FigWigReader(fw)
	ascending = [([0, 0, 1], [0, 1, 0], [1, 4, 2], [1, 2, 3]), ([0, 1, 1], [0,
		0, 1], [5, 3, 0], [4, 5, 6])]
	descending = [([0, 1], [0, 1], [8, 2], [1, 2]), ([0, 1], [0, 1], [3, 1],
		[3, 4])]
	# The one pair out of order straddles the threads' halves of the check.
	straddling = [([0, 0], [0, 1], [5, 7], [1, 2]), ([0, 1], [1, 1], [3, 1],
		[3, 4])]
	for parts in (ascending, descending, straddling):
		found = reader._gather([Task(*part) for part in parts], [], 2, 2, 10,
			numpy.dtype('float32'), n_threads)
		rows, channels, offsets, values = (numpy.concatenate([part[k] for part in
			parts]) for k in range(4))
		order = numpy.lexsort((offsets, channels, rows))
		for a, b in zip((found.rows, found.channels, found.offsets, found.values),
				(rows[order], channels[order], offsets[order], numpy.array(values,
				dtype=numpy.float32)[order])):
			numpy.testing.assert_array_equal(a, b)
		assert found.values.dtype == numpy.float32 and found.shape == (2, 2, 10)


@pytest.mark.parametrize('n_windows', [2, 50, 1000])
def test_sparse_gather_counts_are_bounded(fw, monkeypatch, n_windows):
	"""The counting sort's runs, a row of buckets each, take no more than
	one row and a byte per entry, however many threads there are, and sort
	as one thread does."""

	shapes = []
	starts_of = figwig.figwig._bucket_starts

	def spy(counts):
		shapes.append(counts.shape)
		return starts_of(counts)

	class Task:
		def __init__(self, rows, offsets):
			self.entries = (rows, numpy.zeros(len(rows), dtype=numpy.int64),
				offsets, numpy.ones(len(rows), dtype=numpy.float32))

	monkeypatch.setattr(figwig.figwig, '_GATHER_PER_THREAD', 1)
	monkeypatch.setattr(figwig.figwig, '_bucket_starts', spy)
	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(3)
	rows = numpy.sort(rng.integers(0, n_windows, 4096))

	def tasks():
		return [Task(rows[a:a + 64], numpy.arange(a, a + 64)) for a in range(0,
			4096, 64)]

	n_buckets = n_windows * 4
	one = reader._gather(tasks(), [], n_windows, 4, 100, numpy.dtype('float32'), 1)
	found = reader._gather(tasks(), [], n_windows, 4, 100, numpy.dtype('float32'),
		8)
	runs, buckets = shapes[-1]
	assert buckets == n_buckets and (runs - 1) * n_buckets * 8 <= 4096
	assert runs == {2: 8, 50: 3, 1000: 1}[n_windows]
	for a, b in zip((one.rows, one.channels, one.offsets, one.values), (
			found.rows, found.channels, found.offsets, found.values)):
		numpy.testing.assert_array_equal(a, b)


def test_batch_cuts_are_the_planners_loop():
	"""The kernel that cuts a read's chunks into batches gives the batches
	and bytes of the loop the planner ran before, binned or not, and finds
	a window cut inside a batch where the loop did."""

	from figwig._figwig_kernels import _batch_cuts

	def loop(bounds, live, cap, most, continues, binned):
		firsts, totals, cut_inside, a = [0], [], False, 0
		while a < len(bounds):
			total_bytes, n_live, b = 0, 0, a
			while b < len(bounds) and (b == a or (total_bytes + bounds[b] <= cap
					and n_live < most)):
				total_bytes += int(bounds[b])
				n_live += int(live[b])
				b += 1
			if binned:
				while b < len(bounds) and continues[b - 1]:
					if total_bytes + bounds[b] > 2 * cap or n_live >= 2 * most:
						cut_inside = True
						break
					total_bytes += int(bounds[b])
					n_live += int(live[b])
					b += 1
			totals.append(total_bytes)
			firsts.append(b)
			a = b
		return firsts, totals, cut_inside

	rng = numpy.random.default_rng(7)
	seen = set()
	for trial in range(300):
		n = int(rng.integers(0, 60))
		bounds = rng.integers(8, 400, n).astype(numpy.int64)
		live = rng.integers(0, 2, n).astype(numpy.int64)
		continues = rng.random(n) < 0.6
		cap, most = int(rng.integers(8, 1200)), int(rng.integers(1, 9))
		for binned in (False, True):
			firsts, totals, cut_inside = _batch_cuts(bounds, live, cap, most,
				continues if binned else numpy.zeros(0, dtype=bool), binned)
			expected = loop(bounds, live, cap, most, continues, binned)
			assert (firsts.tolist(), totals.tolist(), bool(cut_inside)) == expected
			batches, cut = figwig.figwig._batch_cuts_loop(bounds, live, cap, most,
				continues if binned else numpy.zeros(0, dtype=bool), binned)
			assert [a for a, _, _ in batches] == expected[0][:-1]
			assert ([0] + [b for _, b, _ in batches], [t for _, _, t in batches],
				cut) == expected
			seen.add(bool(cut_inside))
	assert seen == {False, True}


@pytest.mark.parametrize('kwargs', [{}, {'bins': 7}, {'sparse': True}],
	ids=['dense', 'binned', 'sparse'])
def test_reads_plan_alike_by_loop_and_kernel(fw, read_batching, monkeypatch,
	kwargs):
	"""A read whose groups' chunks are cut into batches by the planner's
	loop or by its kernel gives the same values, dense, sparse or binned."""

	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(31)
	chroms, starts = random_windows(rng, 120, 147)
	found = []
	for limit in (0, 10 ** 9):
		monkeypatch.setattr(figwig.figwig, '_PLAN_LOOP_CHUNKS', limit)
		found.append(reader.read(chroms, starts, 147, n_jobs=3, **kwargs))
	if 'sparse' in kwargs:
		assert_same_entries(*found)
	else:
		numpy.testing.assert_array_equal(*found)


@pytest.mark.parametrize('n_jobs', [1, 4])
def test_sparse_read_of_few_entries_in_many_windows(tmp_path, monkeypatch,
	n_jobs):
	"""Where the windows and tracks far outnumber the entries, the entries are
	ordered by an argsort rather than by a counting sort of the windows."""

	def refused(*args):
		raise AssertionError("the counting sort was used")

	path = str(tmp_path / 'few.fw')
	values = numpy.zeros((1, 40, 3000))
	rng = numpy.random.default_rng(41)
	values[0, rng.integers(0, 40, 50), rng.integers(0, 3000, 50)] = 7
	write_figwig(path, {'chr1': 3000}, [str(i) for i in range(40)], 'chr1', [0],
		values, tile=64)
	starts = rng.integers(0, 2900, 100)
	monkeypatch.setattr(figwig.figwig, '_bucket_sort', refused)
	monkeypatch.setattr(FigWigReader, '_bucket_gather', refused)
	found = FigWigReader(path).read('chr1', starts, 100, sparse=True,
		n_jobs=n_jobs)
	want = numpy.stack([values[0, :, start:start + 100] for start in starts])
	rows, channels, offsets = numpy.nonzero(want)
	assert len(rows) > 50
	numpy.testing.assert_array_equal(found.rows, rows)
	numpy.testing.assert_array_equal(found.channels, channels)
	numpy.testing.assert_array_equal(found.offsets, offsets)
	numpy.testing.assert_array_equal(found.values, want[rows, channels, offsets])


def test_bucket_sort_says_when_offsets_are_out_of_order():
	rows, channels = numpy.array([1, 0, 1]), numpy.array([0, 1, 0])
	values = numpy.array([5.0, 6.0, 7.0])
	for offsets, ordered in (([2, 9, 3], True), ([3, 9, 2], False), ([3, 9, 3],
			False)):
		*sorted_, ok = figwig._figwig_kernels._bucket_sort(rows, channels,
			numpy.array(offsets), values, 2, 4)
		assert ok == ordered
		assert [x.tolist() for x in sorted_] == [[0, 1, 1], [1, 0, 0], [9,
			offsets[0], offsets[2]], [6, 5, 7]]


def test_sparse_read_sorts_again_where_the_counting_sort_cannot(fw, monkeypatch):
	"""A read that names a track twice copies its entries after the rest, and
	orders them by a key where the counting sort finds them out of order."""

	reader = FigWigReader(fw)
	chroms, starts = random_windows(numpy.random.default_rng(42), 60, 200)
	tracks = [0, 1, 2, 3, 0]
	expected = reader.read(chroms, starts, 200, tracks=tracks, sparse=True)
	sort, calls = figwig.figwig._bucket_sort, []

	def unordered(*args):
		calls.append(len(args[0]))
		return (*[x[::-1] for x in sort(*args)[:4]], False)

	monkeypatch.setattr(figwig.figwig, '_bucket_sort', unordered)
	assert_same_entries(reader.read(chroms, starts, 200, tracks=tracks,
		sparse=True), expected)
	assert len(calls) == 1


def test_labels_sum_tracks(fw, ref, read_batching):
	rng = numpy.random.default_rng(21)
	chroms, starts = random_windows(rng, 100, 150)
	reader = FigWigReader(fw)
	labels = numpy.array([0, 0, 1, -1, 1])
	y = reader.read(chroms, starts, 150, labels=labels)
	assert y.shape == (100, 2, 150) and y.dtype == numpy.float64
	dense = reader.read(chroms, starts, 150, dtype='float64')
	exp = numpy.stack([dense[:, 0] + dense[:, 1], dense[:, 2] + dense[:, 4]],
		axis=1)
	assert_identical(y.astype(numpy.float64), exp.astype(numpy.float32).astype(
		numpy.float64))

	y = reader.read(chroms, starts, 150, tracks=['atac_minus', 'atac_plus'],
		labels=[0, 0], dtype='int64')
	assert y.dtype == numpy.int64
	numpy.testing.assert_array_equal(y[:, 0], numpy.nan_to_num(dense[:, 0] +
		dense[:, 1]))

	with pytest.raises(ValueError, match="one integer per track"):
		reader.read(chroms, starts, 150, labels=[0, 1])
	with pytest.raises(ValueError, match="sparse cannot be given"):
		reader.read(chroms, starts, 150, labels=labels, sparse=True)
	with pytest.raises(ValueError, match="-1 or from 0"):
		reader.read(chroms, starts, 150, labels=[0, 0, 0, -2, 0])
	with pytest.raises(ValueError, match="each track is read once"):
		reader.read(chroms, starts, 150, tracks=[0, 0], labels=[0, 0])
	with pytest.raises(ValueError, match="out cannot be given"):
		reader.read(chroms, starts, 150, sparse=True, out=numpy.zeros(1))


def test_dense_guard(fw, track_fw, monkeypatch):
	reader = FigWigReader(fw)
	monkeypatch.setattr(figwig.figwig, '_MAX_DENSE_BYTES', 1000)
	with pytest.raises(ValueError, match="sparse=True or labels="):
		reader.read('chr1', [0], 1000)
	out = numpy.empty((1, 5, 1000), dtype=numpy.float32)
	assert reader.read('chr1', [0], 1000, out=out) is out
	assert reader.read('chr1', [0], 1000, sparse=True).shape == (1, 5, 1000)

	# A summed read in track order counts its copies per thread.
	monkeypatch.setattr(figwig.figwig, '_MAX_DENSE_BYTES', 1000)
	with pytest.raises(ValueError, match="the dense output would take"):
		FigWigReader(track_fw).read('chr1', [1], 4992, bins=3, dtype='float64',
			n_jobs=4)


def test_read_entries(fw, ref):
	reader = FigWigReader(fw)
	entries = reader.read_entries(tracks=['atac_plus', 'signal'], chroms=['chr2',
		'chrM'])
	assert isinstance(entries, SparseEntries)
	expected = []
	for tid, chrom in ((1, 'chr2'), (2, 'chrM')):
		for track in (0, 2):
			positions = numpy.flatnonzero(ref[chrom][track] != 0)
			expected.append(numpy.stack([numpy.full(len(positions), tid), positions,
				numpy.full(len(positions), track), numpy.nan_to_num(ref[chrom][
				track, positions]).astype(numpy.float32)], axis=1))
	expected = numpy.concatenate(expected)
	got = numpy.stack([entries.chroms, entries.positions, entries.tracks,
		entries.values], axis=1)
	numpy.testing.assert_array_equal(got, expected)

	everything = reader.read_entries()
	# The NaN bases are entries, but no nonzero bases of the statistics.
	assert len(everything.values) == int(reader.stats['nonzero'].sum()) + int(
		numpy.isnan(everything.values).sum())
	with pytest.raises(ValueError, match="not one of the file's chromosomes"):
		reader.read_entries(chroms=['chr9'])


def count_reads(monkeypatch):
	"""A list that takes the number of windows of each FigWigReader.read."""

	calls = []
	read = FigWigReader.read

	def counted(self, chroms, *args, **kwargs):
		calls.append(len(chroms))
		return read(self, chroms, *args, **kwargs)

	monkeypatch.setattr(FigWigReader, 'read', counted)
	return calls


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('per_read', [1, 2])
def test_read_entries_in_several_reads(fw, track_fw, monkeypatch, order,
	per_read):
	"""Chromosomes whose sort keys would pass the limit together are read a
	few at a time, and give the entries one read of them all gives."""

	reader = FigWigReader(fw if order == 'positions' else track_fw)
	tracks = ['atac_plus', 'signal', 'negative']
	one = reader.read_entries(tracks=tracks, n_jobs=2)
	widest = max(reader.chrom_sizes.values())
	monkeypatch.setattr(figwig.figwig, '_SPARSE_KEYS', per_read * len(tracks) *
		widest)
	calls = count_reads(monkeypatch)
	several = reader.read_entries(tracks=tracks, n_jobs=2)
	n_chroms = len(reader.chrom_sizes)
	assert calls == [min(per_read, n_chroms - a) for a in range(0, n_chroms,
		per_read)]
	assert_same_entries(several, one)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_read_entries_plans_within_the_longest_chromosome(fw, track_fw,
	monkeypatch, order):
	"""With no budget of its own, read_entries reads chromosomes together
	only while their tiles stay within the longest chromosome's, and gives
	the entries one read gives."""

	reader = FigWigReader(fw if order == 'positions' else track_fw)
	tracks = ['atac_plus', 'signal', 'negative']
	one = reader.read_entries(tracks=tracks, n_jobs=2)
	monkeypatch.setattr(figwig.figwig, '_ENTRIES_PAIRS', 0)
	calls = count_reads(monkeypatch)
	several = reader.read_entries(tracks=tracks, n_jobs=2)
	tiles = [-(-size // reader.tile) for size in reader.chrom_sizes.values()]
	expected, total = [0], 0
	for n in tiles:
		if expected[-1] and total + n > max(tiles):
			expected.append(0)
			total = 0
		expected[-1] += 1
		total += n
	assert calls == expected and len(expected) > 1
	assert_same_entries(several, one)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_read_entries_past_2_31_bases(tmp_path, order):
	"""A window of 2**31 bases or more lists its entries with int64 offsets,
	in a read and in read_entries, both exactly."""

	length = (1 << 31) + 5000
	positions = numpy.array([0, 17, 1 << 20, (1 << 31) - 1, 1 << 31, length - 1])
	tracks = numpy.array([0, 1, 0, 1, 1, 0])
	values = numpy.arange(1, 7, dtype=numpy.uint8)
	path = tmp_path / 'long.fw'
	with FigWigWriter(path, {'chr1': length, 'chr2': 1000}, [{'name': 'a',
			'dtype': 'uint8'}, {'name': 'b', 'dtype': 'uint8'}], order=order,
			n_jobs=2) as writer:
		writer.write_sparse(['chr1'] * 6, positions, tracks, values)

	reader = FigWigReader(path)
	entries = reader.read_entries(chroms='chr1', n_jobs=2)
	key = numpy.lexsort((positions, tracks))
	numpy.testing.assert_array_equal(entries.chroms, numpy.zeros(6))
	numpy.testing.assert_array_equal(entries.positions, positions[key])
	numpy.testing.assert_array_equal(entries.tracks, tracks[key])
	numpy.testing.assert_array_equal(entries.values, values[key])

	found = reader.read(['chr1'], [0], length, n_jobs=2, sparse=True)
	assert found.offsets.dtype == numpy.int64
	key = numpy.lexsort((positions, tracks))
	numpy.testing.assert_array_equal(found.offsets, positions[key])
	numpy.testing.assert_array_equal(found.channels, tracks[key])
	numpy.testing.assert_array_equal(found.values, values[key])


def test_kernels_compile_no_copy_for_a_constant(fw, track_fw, dense_bw,
		tmp_path):
	"""Reads of every kind, writes, sparse writes and bigWig reads pass the
	kernels typed arguments, so that numba compiles no kernel for a literal
	constant: a variable that starts at 0 and is passed on is typed as the
	literal 0 and then as an int64, and compiles the kernel it is passed to
	twice. A kernel loaded from numba's cache types none of its callees, so
	this finds a literal only where the kernels compile, as in CI once they
	change."""

	numba = pytest.importorskip('numba')
	rng = numpy.random.default_rng(3)
	for path in (fw, track_fw):
		reader = FigWigReader(path)
		chroms, starts = random_windows(rng, 40, 500)
		reader.read(chroms, starts, 500, n_jobs=2)
		reader.read(chroms, starts, 500, dtype='float64', n_jobs=2)
		for sparse in (True, 'csr'):
			reader.read(chroms, starts, 500, n_jobs=2, sparse=sparse)
			reader.read(chroms, starts, 500, tracks=[0, 1, 3], dtype='uint8',
				cast='round', n_jobs=2, sparse=sparse)
		reader.read(chroms, starts, 500, n_jobs=2, bins=5)
		reader.read_entries(n_jobs=2)
	with FigWigWriter(tmp_path / 'out.fw', {'chr1': 50_000}, [{'name': 'a'}, {
			'name': 'b', 'dtype': 'uint16'}], groups=2, n_jobs=2) as writer:
		writer.write('chr1', [0], rng.integers(0, 3, (1, 2, 50_000)))
	for order in ('positions', 'tracks'):
		with FigWigWriter(tmp_path / '{}.fw'.format(order), {'chr1': 50_000},
				[{'name': 'a'}, {'name': 'b'}], order=order, n_jobs=2) as writer:
			positions = numpy.sort(rng.choice(50_000, 3000, replace=False))
			writer.write_sparse(['chr1'] * 3000, positions, rng.integers(0, 2,
				3000), rng.integers(1, 5, 3000))

	bigwig = figwig.BigWigReader(dense_bw[0])
	for engine in ('zlib', 'auto'):
		bigwig.read(['chr1'] * 4, [0, 1000, 50_000, 100_000], 1000, n_jobs=2,
			engine=engine)

	literal = []
	for module in (figwig._figwig_kernels, figwig._kernels, figwig._cast,
			figwig._csr):
		for name, kernel in vars(module).items():
			if isinstance(kernel, numba.core.dispatcher.Dispatcher):
				literal += [name for signature in kernel.signatures if any(
					isinstance(t, numba.types.Literal) for t in signature)]
	assert literal == []


###
# Nonzero bases as input, and matrix chunks


def cells_reference(n_cells=120, random_state=30):
	"""Sparse per-cell counts on the test chromosomes, as (dense reference,
	entries per chromosome)."""

	rng = numpy.random.default_rng(random_state)
	ref = {chrom: numpy.zeros((n_cells, length)) for chrom, length in
		CHROM_SIZES.items()}
	entries = {}
	for chrom, length in CHROM_SIZES.items():
		cells, positions, values = [], [], []
		for cell in range(n_cells):
			where = numpy.unique(rng.integers(0, length, max(1, length // 400)))
			count = rng.integers(1, 4, len(where))
			ref[chrom][cell, where] = count
			cells.append(numpy.full(len(where), cell))
			positions.append(where)
			values.append(count)
		entries[chrom] = (numpy.concatenate(positions), numpy.concatenate(cells),
			numpy.concatenate(values))
	return ref, entries


@pytest.fixture(scope='session')
def cells(tmp_path_factory):
	ref, entries = cells_reference()
	names = ['cell{}'.format(i) for i in range(120)]
	paths = {}
	for order, groups in (('positions', 120), ('positions', 8), ('tracks', 1)):
		path = str(tmp_path_factory.mktemp('cells') / '{}_{}.fw'.format(order,
			groups))
		with FigWigWriter(path, CHROM_SIZES, names, tile=64, groups=groups,
				order=order, n_jobs=3, level=0 if groups == 120 else None) as writer:
			for chrom, (positions, which, values) in entries.items():
				writer.write_sparse(chrom, positions, which, values)
		paths[order, groups] = path
	return ref, entries, paths


@pytest.mark.parametrize('key', [('positions', 120), ('positions', 8),
	('tracks', 1)])
def test_write_sparse_reads_back(cells, key, read_batching):
	ref, entries, paths = cells
	reader = FigWigReader(paths[key])
	assert reader.order == key[0]
	rng = numpy.random.default_rng(31)
	chroms, starts = random_windows(rng, 150, 200)
	subset = numpy.sort(rng.choice(120, 30, replace=False))
	# One cell of 120 is looked up among a matrix chunk's present tracks by
	# binary search; thirty are found by walking them.
	for tracks in (None, subset, subset[:1]):
		picked = numpy.arange(120) if tracks is None else tracks
		y = reader.read(chroms, starts, 200, tracks=tracks, dtype='float64')
		exp = numpy.zeros((150, len(picked), 200))
		for j, (chrom, start) in enumerate(zip(chroms, starts)):
			length = CHROM_SIZES[chrom]
			if start < length:
				piece = ref[chrom][picked, start:min(length, start + 200)]
				exp[j, :, :piece.shape[1]] = piece
			exp[j, :, max(0, length - start):] = numpy.nan
		assert_identical(y, exp)
		found = reader.read(chroms, starts, 200, tracks=tracks, sparse=True,
			dtype='float64')
		numpy.testing.assert_array_equal(sparse_to_dense(found), numpy.nan_to_num(
			exp))

	labels = rng.integers(0, 4, 120)
	y = reader.read(chroms, starts, 200, labels=labels, dtype='float64')
	exp = numpy.zeros((150, 4, 200))
	for j, (chrom, start) in enumerate(zip(chroms, starts)):
		length = CHROM_SIZES[chrom]
		for label in range(4):
			piece = ref[chrom][labels == label, start:min(length, start + 200)]
			exp[j, label, :piece.shape[1]] = piece.sum(axis=0)
		exp[j, :, max(0, length - start):] = numpy.nan
	assert_identical(y, exp)

	entries_out = reader.read_entries(tracks=[3, 77])
	for chrom_id, position, track, value in zip(*entries_out):
		assert ref[list(CHROM_SIZES)[chrom_id]][track, position] == value
	assert len(entries_out.values) == sum(int((ref[chrom][[3, 77]] != 0).sum())
		for chrom in CHROM_SIZES)
	assert [track['dtype'] for track in reader.tracks] == ['uint8'] * 120


def test_matrix_chunks_are_chosen_for_many_sparse_tracks(cells, tmp_path,
	monkeypatch):
	ref, entries, paths = cells
	reader = FigWigReader(paths['positions', 120])
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	counts = numpy.bincount(kinds & 7, minlength=5)
	assert counts[3] > 0

	# Without matrix chunks the same uncompressed values take more bytes,
	# and a compressed file has none.
	monkeypatch.setattr(figwig.figwig, '_MATRIX_CHUNKS', False)
	path = str(tmp_path / 'old.fw')
	with FigWigWriter(path, CHROM_SIZES, ['cell{}'.format(i) for i in range(
			120)], tile=64, groups=120, level=0) as writer:
		for chrom, (positions, which, values) in entries.items():
			writer.write_sparse(chrom, positions, which, values)
	old = FigWigReader(path)
	kinds, _, _, _, _ = old._group_index(0)
	assert numpy.bincount(kinds & 7, minlength=5)[3] == 0
	assert os.path.getsize(path) > os.path.getsize(paths['positions', 120])
	y = reader.read('chr1', [0], 5000, dtype='float64')
	assert_identical(old.read('chr1', [0], 5000, dtype='float64'), y)
	kinds, _, _, _, _ = FigWigReader(paths['positions', 8])._group_index(0)
	assert numpy.bincount(kinds & 7, minlength=5)[3] == 0


@pytest.mark.parametrize('level', [6, 0])
def test_write_sparse_writes_what_write_writes(tmp_path, level):
	"""A tile written as entries is stored as the kind `write` picks for
	the rows they fill, so the two give every tile the same chunk, though
	they may lay a call's groups out in another order: depth-like runs,
	float32 noise, ones, negative runs, float64 values, scattered counts and
	a track with none, in groups where a track is absent from tiles, on
	chromosomes that end inside a tile. Runs broken by NaN read the same and
	take fewer decoded bytes, a stretch of NaN being one change of value;
	`write` counts each NaN base as a change when it surveys a row, so it
	stores such a tile sparse."""

	rng = numpy.random.default_rng(37)
	sizes = {'a': 3000, 'b': 1000, 'c': 70}
	tracks = [{'name': 'depth'}, {'name': 'noise', 'dtype': 'float32'},
		{'name': 'ones'}, {'name': 'negative'}, {'name': 'wide', 'dtype':
		'float64'}, {'name': 'scattered'}, {'name': 'empty'}]
	groups = [['depth', 'empty'], ['noise'], ['scattered'], ['ones'], ['negative',
		'wide']]
	rows, nan_rows = {}, {}
	for chrom, length in sizes.items():
		depth = numpy.cumsum(rng.integers(-1, 2, length)).clip(0, None)
		values = numpy.zeros((7, length))
		values[0] = depth
		values[1] = rng.random(length).astype(numpy.float32)
		values[1, length // 3:length // 2] = 0
		values[2] = rng.random(length) < 0.7
		values[3] = -depth
		values[3, :length // 2] = 0
		values[4] = numpy.where(depth > 0, depth * 2.0 ** 30 + 0.25, 0)
		values[5] = (rng.random(length) < 0.02) * rng.integers(1, 9, length)
		rows[chrom] = values
		nan_rows[chrom] = depth[None].astype(numpy.float64)
		nan_rows[chrom][0, 10:40] = numpy.nan
		nan_rows[chrom][0, length // 2] = numpy.nan

	def write_both(name, tracks, groups, rows):
		paths = str(tmp_path / (name + '_dense.fw')), str(tmp_path / (name +
			'_entries.fw'))
		with FigWigWriter(paths[0], sizes, tracks, tile=64, groups=groups,
				level=level) as writer:
			for chrom, values in rows.items():
				writer.write(chrom, [0], values[None])
		with FigWigWriter(paths[1], sizes, tracks, tile=64, groups=groups,
				level=level) as writer:
			for chrom, values in rows.items():
				which, positions = numpy.nonzero(values)
				order = rng.permutation(len(which))
				writer.write_sparse(chrom, positions[order], which[order], values[
					which, positions][order])
		reader = FigWigReader(paths[1])
		for chrom, values in rows.items():
			assert_identical(reader.read(chrom, [0], sizes[chrom], dtype='float64')[
				0], values)
		return paths, reader

	def chunks(path, group):
		kinds, sizes, _, offsets, _ = FigWigReader(path)._group_index(group)
		data = pathlib.Path(path).read_bytes()
		return kinds.tolist(), [data[o:o + n] for o, n in zip(offsets.tolist(),
			sizes.tolist())]

	(dense, entries), reader = write_both('all', tracks, groups, rows)
	for g in range(len(groups)):
		assert chunks(dense, g) == chunks(entries, g)
	kinds = numpy.concatenate([reader._group_index(g)[0] for g in range(len(
		groups))])
	counts = numpy.bincount(kinds & 7, minlength=5)
	assert counts[1] > 0 and counts[2] > 0 and counts[4] > 0

	(dense, entries), reader = write_both('nan', [{'name': 'nan', 'dtype':
		'float32'}], 1, nan_rows)
	assert FigWigReader(entries)._group_index(0)[2].sum() < FigWigReader(
		dense)._group_index(0)[2].sum()
	assert (reader._group_index(0)[0] & 7 == 4).any()


def test_entry_runs_are_the_changes_of_the_rows():
	"""The changes of value found from a tile's entries are those
	`_collect_runs` finds in the rows they fill, and take the bytes
	`_run_bytes` counts: runs, gaps far enough apart to need two- and
	three-byte offsets, NaN stretches, a run to the tile's end and a track
	with no entries."""

	kernels = figwig._figwig_kernels
	rng = numpy.random.default_rng(41)
	tile = 65536
	rows = numpy.zeros((5, tile))
	rows[0] = numpy.repeat(rng.integers(0, 3, tile // 16), 16)
	rows[1, [3, 4, 5, 300, 301, 40000]] = [2, 2, 7, 1, 1, 9]
	rows[2] = rows[0]
	rows[2, 100:140] = numpy.nan
	rows[2, 141] = numpy.nan
	rows[3, tile - 50:] = 4
	which, offsets = numpy.nonzero(rows)
	touched = numpy.unique(which).astype(numpy.int64)
	nnz = numpy.bincount(which, minlength=5).astype(numpy.int64)
	offs = offsets.astype(numpy.int64)
	vals = rows[which, offsets]

	npts = numpy.zeros(5, dtype=numpy.int64)
	roffs = numpy.empty(2 * len(offs), dtype=numpy.int64)
	rvals = numpy.empty(2 * len(offs), dtype=numpy.float64)
	n_points, run_bytes = kernels._entry_runs(tile, touched, len(touched), nnz,
		offs, vals, npts, roffs, rvals)

	expected_offs = numpy.empty(5 * tile, dtype=numpy.int64)
	expected_vals = numpy.empty(5 * tile, dtype=numpy.float64)
	d, expected_bytes = 0, 0
	for g in touched:
		n = kernels._collect_runs(rows[g], tile, 0, expected_offs, expected_vals, d)
		assert npts[g] == n
		d += n
		expected_bytes += kernels._run_bytes(rows[g], tile, 0)
	assert n_points == d and run_bytes == expected_bytes
	numpy.testing.assert_array_equal(roffs[:d], expected_offs[:d])
	assert_identical(rvals[:d], expected_vals[:d])


@pytest.mark.parametrize('n_chunks', [1, 3, 8])
def test_radix_order_is_a_stable_argsort(n_chunks):
	"""The radix sort gives numpy's stable argsort and the sorted keys, for
	keys of any width with many ties, whatever the number of chunks; from a
	low bit up too, for keys already in order of the bits below it wherever
	their higher bits agree."""

	from concurrent.futures import ThreadPoolExecutor
	from figwig.figwig import _radix_order

	rng = numpy.random.default_rng(n_chunks)
	with ThreadPoolExecutor(4) as pool:
		for low, high_bits in ((0, 1), (0, 5), (0, 16), (0, 17), (0, 31), (0, 40),
				(0, 63), (1, 1), (6, 3), (8, 20), (14, 27), (30, 33)):
			for n in (0, 1, 7, 6000):
				lows = numpy.sort(rng.integers(0, 1 << low, n, dtype=numpy.int64))
				highs = rng.integers(0, 2 ** high_bits - 1, n, dtype=numpy.int64,
					endpoint=True)
				highs[::3] = highs[0] if n else 0
				keys = (highs << low) | lows
				expected = numpy.argsort(keys, kind='stable')
				order, sorted_keys = _radix_order(keys.copy(), low + high_bits, pool if
					n_chunks > 1 else None, n_chunks, low)
				numpy.testing.assert_array_equal(order, expected)
				numpy.testing.assert_array_equal(sorted_keys, keys[expected])
		order, _ = _radix_order(numpy.full(100, 5), 4, None, 1)
		numpy.testing.assert_array_equal(order, numpy.arange(100))


def test_key_segments_are_the_runs_of_chromosome_and_group():
	"""The runs of sorted keys that agree above the tile's bits, and each
	run's lowest and highest position, are what numpy finds over every
	entry, for runs of one entry or many, one tile or many, and keys that
	reach the top bit."""

	from figwig._figwig_kernels import _key_segments

	rng = numpy.random.default_rng(31)
	for shift, slot_bits, tile_bits, high_bits in ((2, 1, 1, 1), (6, 3, 4, 5),
			(8, 10, 7, 9), (14, 12, 15, 22)):
		for n in (1, 2, 50, 20000):
			high = rng.integers(0, 1 << high_bits, n, dtype=numpy.int64)
			high[: n // 2] = high[0]
			tile = rng.integers(0, 1 << tile_bits, n, dtype=numpy.int64)
			slot = rng.integers(0, 1 << slot_bits, n, dtype=numpy.int64)
			offset = rng.integers(0, 1 << shift, n, dtype=numpy.int64)
			keys = numpy.sort((((high << tile_bits | tile) << slot_bits | slot) << shift)
				| offset)
			positions = ((keys >> (shift + slot_bits)) & ((1 << tile_bits) - 1)) << \
				shift | (keys & ((1 << shift) - 1))
			bounds, lows, highs = _key_segments(keys, positions, shift + slot_bits +
				tile_bits, shift + slot_bits)
			top = keys >> (shift + slot_bits + tile_bits)
			expected = numpy.concatenate([[0], numpy.flatnonzero(top[1:] != top[:-1])
				+ 1, [n]])
			numpy.testing.assert_array_equal(bounds, expected)
			numpy.testing.assert_array_equal(lows, numpy.minimum.reduceat(positions,
				expected[:-1]))
			numpy.testing.assert_array_equal(highs, numpy.maximum.reduceat(positions,
				expected[:-1]))
	keys = numpy.array([(1 << 62) - 5, (1 << 62) + 3, (1 << 63) - 1], dtype=numpy.int64)
	bounds, lows, highs = _key_segments(keys, keys, 62, 61)
	numpy.testing.assert_array_equal(bounds, [0, 1, 3])
	numpy.testing.assert_array_equal(highs, [keys[0], keys[2]])


@pytest.mark.parametrize('n_jobs', [1, 4])
def test_write_sparse_radix_sort_writes_what_the_numpy_sort_writes(tmp_path,
	monkeypatch, n_jobs):
	"""Entries sorted by the radix sort, in one chunk or several, give the
	file the numpy sort of the composite keys gives, byte for byte, over
	several chromosomes and groups in one call, values of every kind, and
	the same message for two entries on one base."""

	monkeypatch.setattr(figwig.figwig, '_RADIX_PARALLEL', 1)
	# The radix sort, whatever order the keys come in.
	monkeypatch.setattr(figwig.figwig, '_MERGE_RUNS', -1)
	monkeypatch.setattr(figwig.figwig, '_MERGE_REACH', 1)
	monkeypatch.setattr(figwig.figwig, '_MERGE_FAR', 10 ** 9)
	original = FigWigWriter._radix_entries
	radix, used = [True], []

	def chosen(self, *args):
		result = original(self, *args) if radix[0] else None
		used.append(result is not None)
		return result

	monkeypatch.setattr(FigWigWriter, '_radix_entries', chosen)
	rng = numpy.random.default_rng(5)
	tracks = ['t{}'.format(i) for i in range(40)]
	groups = [tracks[:1], tracks[1:9], tracks[9:30], tracks[30:]]
	n = 6000
	chroms = rng.choice(['chr1', 'chr2', 'chrM'], n)
	sizes = numpy.array([CHROM_SIZES[c] for c in chroms])
	positions = (rng.random(n) * sizes).astype(numpy.int64)
	which = rng.integers(0, 40, n)
	key = numpy.unique(numpy.stack([numpy.searchsorted(['chr1', 'chr2', 'chrM'],
		chroms), which, positions]), axis=1, return_index=True)[1]
	chroms, positions, which = chroms[key], positions[key], which[key]
	values = {'int32': rng.integers(1, 50, len(key)).astype(numpy.int32),
		'float16': rng.random(len(key)).astype(numpy.float16) + 1,
		'>f8': (rng.random(len(key)) - 0.5).astype('>f8'),
		'longdouble': (rng.random(len(key)) * 3).astype(numpy.longdouble),
		'uint8': numpy.ones(len(key), dtype=numpy.uint8)}

	def write(use_radix, vals, names=None):
		radix[0] = use_radix
		path = str(tmp_path / '{}.fw'.format(use_radix))
		with FigWigWriter(path, CHROM_SIZES, tracks, tile=64, groups=groups,
				n_jobs=n_jobs) as writer:
			if names is None:
				writer.write_sparse(chroms, positions, which, vals)
			else:
				for chrom in ['chr1', 'chr2', 'chrM']:
					take = chroms == chrom
					writer.write_sparse(chrom, positions[take], names[take], vals[
						take])
		with open(path, 'rb') as handle:
			return handle.read()

	for kind, vals in values.items():
		assert write(True, vals) == write(False, vals), kind
	names = numpy.array(tracks)[which]
	assert write(True, values['int32'], names) == write(False, values['int32'],
		names)

	messages = []
	for use_radix in (True, False):
		radix[0] = use_radix
		with FigWigWriter(str(tmp_path / 'c.fw'), CHROM_SIZES, tracks, tile=64,
				groups=groups, n_jobs=n_jobs) as writer:
			with pytest.raises(ValueError, match='both name base') as error:
				writer.write_sparse(numpy.append(chroms, chroms[7]), numpy.append(
					positions, positions[7]), numpy.append(which, which[7]),
					numpy.ones(len(key) + 1))
			messages.append(str(error.value))
	assert messages[0] == messages[1]
	assert used.count(True) == len(values) + 3 + 1


@pytest.mark.parametrize('n_jobs', [1, 3])
def test_write_sparse_sorts_by_either_sort_alike(tmp_path, monkeypatch, n_jobs):
	"""Keys sorted by numpy's merge sort or by the radix sort give the same
	file, byte for byte; on one thread, keys out of order over the whole
	call go to the radix sort, and keys out of order only near each other,
	or in a few runs, to the merge sort."""

	monkeypatch.setattr(figwig.figwig, '_RADIX_PARALLEL', 1)
	rng = numpy.random.default_rng(12)
	tracks = ['t{}'.format(i) for i in range(64)]
	groups = [tracks[i:i + 4] for i in range(0, 64, 4)]

	def in_position_order(positions, which):
		order = numpy.lexsort((which, positions))
		return positions[order], which[order]

	# Each track over its own stretch, as reads are, in position order: keys
	# out of order only near each other.
	stretches = [numpy.sort(rng.choice(300, 150, replace=False)) + t * 70 for t in
		range(64)]
	local = in_position_order(numpy.concatenate(stretches), numpy.repeat(
		numpy.arange(64), 150))
	# Every track over the whole chromosome, in position order: each tile's
	# keys go back to the first group's.
	key = numpy.unique(rng.integers(0, 64 * CHROM_SIZES['chr1'], 20000))
	far = in_position_order(key // 64, key % 64)
	# Keys in order, in two runs.
	p, t = far
	order = numpy.lexsort((p % 64, t % 4, p // 64, t // 4))
	half = len(order) // 2
	runs = (numpy.concatenate([p[order][half:], p[order][:half]]),
		numpy.concatenate([t[order][half:], t[order][:half]]))
	inputs = {'local': local, 'far': far, 'runs': runs}
	radix_runs = []
	original = figwig.figwig._radix_order

	def spy(*args):
		radix_runs.append(True)
		return original(*args)

	monkeypatch.setattr(figwig.figwig, '_radix_order', spy)

	def write(name, p, t, **constants):
		with monkeypatch.context() as m:
			for constant, value in constants.items():
				m.setattr(figwig.figwig, constant, value)
			path = str(tmp_path / '{}.fw'.format(name))
			with FigWigWriter(path, CHROM_SIZES, tracks, tile=64, groups=groups,
					n_jobs=n_jobs) as writer:
				writer.write_sparse('chr1', p, t, numpy.arange(1, len(p) + 1))
		with open(path, 'rb') as handle:
			return handle.read()

	for name, (p, t) in inputs.items():
		del radix_runs[:]
		chosen = write(name, p, t)
		took_radix = len(radix_runs) > 0
		merged = write(name + '_merge', p, t, _MERGE_RUNS=10 ** 9)
		radix = write(name + '_radix', p, t, _MERGE_RUNS=-1, _MERGE_REACH=1,
			_MERGE_FAR=10 ** 9)
		assert chosen == merged == radix, name
		if n_jobs == 1:
			assert took_radix == (name == 'far'), name
		else:
			assert took_radix == (name != 'runs'), name


def test_write_sparse_tasks_of_many_goes_write_one_goes_file(tmp_path, monkeypatch):
	"""write_sparse tasks whose chunks take many of the encoder's goes, each
	go's compressed into a stream of its own and the streams joined, write
	the file of a go per task, and the file of the numpy path."""

	rng = numpy.random.default_rng(11)
	tracks = ['t{}'.format(i) for i in range(40)]
	sizes = {'chr1': 64 * 400, 'chr2': 64 * 90}
	calls = []
	for chrom, n in sizes.items():
		positions = numpy.sort(rng.choice(n, n // 3, replace=False))
		calls.append((chrom, positions, rng.integers(0, 40, len(positions)),
			rng.integers(1, 50, len(positions)).astype(float)))

	def write(name, go_bytes=None, kernels=True):
		with monkeypatch.context() as patch:
			if go_bytes is not None:
				patch.setattr(figwig.figwig, '_ENTRIES_GO_BYTES', go_bytes)
			if not kernels:
				patch.setattr(figwig.figwig, '_deflate_functions', lambda: None)
			path = str(tmp_path / name)
			with FigWigWriter(path, sizes, tracks, tile=64, n_jobs=1) as writer:
				for chrom, positions, ids, values in calls:
					writer.write_sparse(chrom, positions, ids, values)
		with open(path, 'rb') as handle:
			return handle.read()

	one_go = write('a.fw')
	assert write('b.fw', go_bytes=256) == one_go
	assert write('c.fw', go_bytes=256, kernels=False) == one_go


def test_write_sparse_entries_in_order_write_and_raise_as_sorted_ones(tmp_path,
		monkeypatch):
	"""Entries given in the writer's order, which are not sorted, their
	integer values widened in parts on the pool, write the file the same
	entries out of order write, and two of them on one base are named by
	their own indices."""

	monkeypatch.setattr(figwig.figwig, '_RADIX_PARALLEL', 1)
	rng = numpy.random.default_rng(17)
	sizes = {'chr1': 64 * 300}
	positions = numpy.sort(rng.choice(64 * 300, 5000, replace=False))
	values = rng.integers(1, 100, len(positions)).astype(numpy.int32)
	ids = numpy.zeros(len(positions), dtype=numpy.int64)
	mix = rng.permutation(len(positions))

	def write(name, p, v):
		path = str(tmp_path / name)
		with FigWigWriter(path, sizes, ['t'], tile=64, n_jobs=3) as writer:
			writer.write_sparse('chr1', p, ids, v)
		with open(path, 'rb') as handle:
			return handle.read()

	assert write('in.fw', positions, values) == write('mixed.fw', positions[mix],
		values[mix])

	twice = positions.copy()
	twice[3001] = twice[3000]
	with FigWigWriter(str(tmp_path / 'twice.fw'), sizes, ['t'], tile=64,
			n_jobs=3) as writer:
		with pytest.raises(ValueError, match="entries 3000 and 3001 both name "
				"base {} ".format(twice[3000])):
			writer.write_sparse('chr1', twice, ids, values)


@pytest.mark.parametrize('n_jobs', [1, 3])
def test_write_sparse_sorts_tracks_interleaved_in_tiles_by_radix(tmp_path,
	monkeypatch, n_jobs):
	"""Entries in position order whose tracks interleave within each tile,
	as a single-cell contact map's cells do, keys out of order only near
	each other but at most bases, go to the radix sort on one thread too,
	from above the offset's bits, and give the file the merge sort gives,
	byte for byte, with the same message for two entries on one base."""

	monkeypatch.setattr(figwig.figwig, '_RADIX_PARALLEL', 1)
	rng = numpy.random.default_rng(13)
	tracks = ['c{}'.format(i) for i in range(300)]
	sizes = {'chr1': 40 * 1024}
	# A few cells per base in each tile of 1,024 bases, over 40 tiles.
	positions = numpy.sort(rng.integers(0, 40 * 1024, 30000))
	which = rng.integers(0, 300, len(positions))
	key = numpy.unique(positions * 300 + which)
	positions, which = key // 300, key % 300
	assert len(positions) >= figwig.figwig._MERGE_SMALL
	lows = []
	original = figwig.figwig._radix_order

	def spy(*args):
		lows.append(args[4] if len(args) > 4 else 0)
		return original(*args)

	monkeypatch.setattr(figwig.figwig, '_radix_order', spy)

	values = numpy.arange(1, len(positions) + 1)

	def write(name, p, t, v, **constants):
		with monkeypatch.context() as m:
			for constant, value in constants.items():
				m.setattr(figwig.figwig, constant, value)
			path = str(tmp_path / '{}.fw'.format(name))
			with FigWigWriter(path, sizes, tracks, tile=1024, groups=300,
					n_jobs=n_jobs) as writer:
				writer.write_sparse('chr1', p, t, v)
		with open(path, 'rb') as handle:
			return handle.read()

	chosen = write('chosen', positions, which, values)
	assert lows == [10]
	del lows[:]
	merged = write('merged', positions, which, values, _MERGE_RUNS=10 ** 9)
	assert lows == []
	# Out of position order the offset's bits are sorted on too.
	i = int(numpy.flatnonzero(positions[1:] > positions[:-1])[0])
	flip = numpy.arange(len(positions))
	flip[[i, i + 1]] = flip[[i + 1, i]]
	unordered = write('unordered', positions[flip], which[flip], values[flip])
	assert chosen == merged == unordered
	assert lows == [0]

	messages = []
	for constants in ({}, {'_MERGE_RUNS': 10 ** 9}):
		with monkeypatch.context() as m:
			for constant, value in constants.items():
				m.setattr(figwig.figwig, constant, value)
			with FigWigWriter(str(tmp_path / 'twice.fw'), sizes, tracks,
					tile=1024, groups=300, n_jobs=n_jobs) as writer:
				with pytest.raises(ValueError, match='both name base') as error:
					writer.write_sparse('chr1', numpy.insert(positions, 101,
						positions[100]), numpy.insert(which, 101, which[100]),
						numpy.ones(len(positions) + 1))
				messages.append(str(error.value))
	assert messages[0] == messages[1]


def test_write_sparse_packs_group_batches_into_tasks(tmp_path, monkeypatch):
	"""A call's group batches written inline, packed several to a pool task
	or one to a task give the same file, byte for byte, over calls that
	continue a group's runs of the file and calls that do not."""

	rng = numpy.random.default_rng(9)
	tracks = ['t{}'.format(i) for i in range(30)]
	groups = [tracks[i:i + 3] for i in range(0, 30, 3)]
	calls = []
	for chrom in ('chr1', 'chr2'):
		for lo, hi in ((0, 1600), (1600, 2432), (2432, CHROM_SIZES[chrom])):
			key = numpy.unique(rng.integers(0, 30 * (hi - lo), 900))
			calls.append((chrom, lo + key % (hi - lo), key // (hi - lo), rng.integers(
				1, 9, len(key)).astype(numpy.int32)))

	def write(name, n_jobs, per_thread):
		monkeypatch.setattr(figwig.figwig, '_BATCHES_PER_THREAD', per_thread)
		path = str(tmp_path / name)
		with FigWigWriter(path, CHROM_SIZES, tracks, tile=64, groups=layout,
				n_jobs=n_jobs) as writer:
			for chrom, positions, which, values in calls:
				order = numpy.argsort(positions, kind='stable')
				writer.write_sparse(chrom, positions[order], which[order], values[
					order])
		with open(path, 'rb') as handle:
			return handle.read()

	# Ten groups, whose batches interleave in the file, and one group cut
	# into batches of a few tiles, whose chunks follow one another.
	for layout, per_batch in ((groups, 1 << 20), ([tracks], 64)):
		monkeypatch.setattr(figwig.figwig, '_ENTRIES_PER_BATCH', per_batch)
		monkeypatch.setattr(figwig.figwig, '_BATCH_BYTES', 1 << 25 if per_batch >
			64 else 8 * per_batch)
		inline = write('inline.fw', 1, 8)
		assert write('packed.fw', 3, 1) == inline
		assert write('single.fw', 3, 1 << 40) == inline
		reader = FigWigReader(str(tmp_path / 'packed.fw'))
		for chrom, positions, which, values in calls:
			y = reader.read([chrom] * len(positions), positions, 1, dtype='int64')
			numpy.testing.assert_array_equal(y[numpy.arange(len(positions)), which,
				0], values)


def test_track_order_packs_block_flushes_into_tasks(tmp_path, monkeypatch):
	"""Tracks' blocks in track order written inline, packed several to a
	pool task or one to a task give the same file, byte for byte, with
	blocks cut where a track's entries pass a block and where its
	chromosome changes."""

	monkeypatch.setattr(figwig.figwig, '_BLOCK_ENTRIES', 40)
	rng = numpy.random.default_rng(10)
	tracks = ['c{}'.format(i) for i in range(25)]
	calls = []
	for chrom in ('chr1', 'chr2', 'chrM'):
		key = numpy.unique(rng.integers(0, 25 * CHROM_SIZES[chrom], 1500))
		positions, which = key % CHROM_SIZES[chrom], key // CHROM_SIZES[chrom]
		order = numpy.argsort(positions, kind='stable')
		cut = len(order) // 2
		for part in (order[:cut], order[cut:]):
			calls.append((chrom, positions[part], which[part], rng.integers(1, 9,
				len(part)).astype(numpy.int32)))

	def write(name, n_jobs, per_thread):
		monkeypatch.setattr(figwig.figwig, '_BATCHES_PER_THREAD', per_thread)
		path = str(tmp_path / name)
		with FigWigWriter(path, CHROM_SIZES, tracks, order='tracks', level=6,
				n_jobs=n_jobs) as writer:
			for chrom, positions, which, values in calls:
				writer.write_sparse(chrom, positions, which, values)
		with open(path, 'rb') as handle:
			return handle.read()

	inline = write('inline.fw', 1, 8)
	assert write('packed.fw', 3, 1) == inline
	assert write('single.fw', 3, 1 << 40) == inline
	entries = FigWigReader(str(tmp_path / 'packed.fw')).read_entries()
	assert len(entries.values) == sum(len(call[1]) for call in calls)


def test_write_sparse_arguments(tmp_path):
	path = str(tmp_path / 's.fw')
	writer = FigWigWriter(path, {'chr1': 1000, 'chr2': 500}, ['a', 'b', {'name':
		'c', 'dtype': 'uint8'}], groups=[['a', 'b'], ['c']], tile=64)
	with pytest.raises(ValueError, match="outside the chromosome"):
		writer.write_sparse('chr1', [1000], 'c', [1])
	with pytest.raises(ValueError, match="outside the chromosome"):
		writer.write_sparse('chr1', [-1], 'c', [1])
	with pytest.raises(ValueError, match="both name base"):
		writer.write_sparse('chr1', [5, 5], ['c', 'c'], [1, 2])
	with pytest.raises(ValueError, match="one value per position"):
		writer.write_sparse('chr1', [5, 6], 'c', [1])
	with pytest.raises(ValueError, match="one track per position"):
		writer.write_sparse('chr1', [5, 6], ['c'], [1, 2])
	with pytest.raises(ValueError, match="out of range"):
		writer.write_sparse('chr1', [5], [7], [1])
	with pytest.raises(TypeError, match="names or indices"):
		writer.write_sparse('chr1', [5], [1.5], [1])
	with pytest.raises(TypeError, match="numbers"):
		writer.write_sparse('chr1', [5], 'c', ['x'])
	with pytest.raises(ValueError, match="not one of the writer's"):
		writer.write_sparse('chr3', [5], 'c', [1])

	writer.write_sparse('chr1', [5, 70, 6], numpy.array(['a', 'b', 'b']), [1, 2,
		3])
	writer.write_sparse('chr1', [200], 2, [9])
	with pytest.raises(ValueError, match="before the end of what was written"):
		writer.write_sparse('chr1', [60], 'a', [1])
	with pytest.raises(ValueError, match="which an earlier call already wrote"):
		writer.write_sparse('chr1', [71], 'a', [1])
	with pytest.raises(ValueError, match="which an earlier call already wrote"):
		writer.write('chr1', [72], numpy.ones((1, 2, 10)), tracks=['a', 'b'])
	writer.write('chr1', [128], numpy.ones((1, 2, 10)), tracks=['a', 'b'])
	with pytest.raises(ValueError, match="was begun by write"):
		writer.write_sparse('chr1', [140], 'a', [1])
	writer.write_sparse('chr1', [300], 'a', [4])
	writer.write_sparse('chr2', [], [], [])
	writer.close()

	reader = FigWigReader(path)
	y = reader.read('chr1', [0], 400, dtype='float64')[0]
	assert y[0, 5] == 1 and y[1, 70] == 2 and y[1, 6] == 3 and y[2, 200] == 9
	assert y[0, 128:138].sum() == 10 and y[1, 128:138].sum() == 10
	assert y[0, 300] == 4 and y.sum() == 1 + 2 + 3 + 9 + 20 + 4
	with pytest.raises(ValueError, match="closed"):
		writer.write_sparse('chr2', [1], 'c', [1])


###
# Track order


def test_track_order_reads_as_position_order(fw, track_fw, ref, read_batching):
	one, other = FigWigReader(fw), FigWigReader(track_fw)
	assert other.order == 'tracks' and one.order == 'positions'
	assert 'track order' in repr(other)
	assert [track['dtype'] for track in other.tracks] == [track['dtype'] for
		track in one.tracks]
	assert [track['group'] for track in other.tracks] == [0, 1, 2, 3, 4]
	numpy.testing.assert_array_equal(other.stats['nonzero'], one.stats['nonzero'])
	numpy.testing.assert_array_equal(other.stats['max'], one.stats['max'])

	rng = numpy.random.default_rng(40)
	chroms, starts = random_windows(rng, 150, 120)
	for tracks in (None, ['negative', 'atac_plus', 'negative'], 'signal', [4]):
		a = one.read(chroms, starts, 120, tracks=tracks, dtype='float64')
		b = other.read(chroms, starts, 120, tracks=tracks, dtype='float64')
		assert_identical(a, b)
		a = one.read(chroms, starts, 120, tracks=tracks, sparse=True)
		b = other.read(chroms, starts, 120, tracks=tracks, sparse=True)
		assert_same_entries(a, b)
	a = one.read(chroms, starts, 120, labels=[0, 1, 0, 1, -1])
	b = other.read(chroms, starts, 120, labels=[0, 1, 0, 1, -1])
	assert_identical(a, b)
	assert_same_entries(one.read_entries(), other.read_entries())

	out = numpy.ones((3, 5, 120), dtype=numpy.float32)
	other.read(chroms[:3], starts[:3], 120, out=out)
	assert_identical(out, one.read(chroms[:3], starts[:3], 120))


def test_track_order_blocks_and_calls(tmp_path, ref, monkeypatch):
	"""Blocks of a few entries, written over several calls, read the same."""

	monkeypatch.setattr(figwig.figwig, '_BLOCK_ENTRIES', 16)
	path = str(tmp_path / 'blocks.fw')
	write_reference(path, ref, order='tracks', calls=7, width=37, n_jobs=1)
	reader = FigWigReader(path)
	assert len(reader._group_index(0)) > 20
	assert_identical(reader.read('chr1', [0], 5000, dtype='float64')[0],
		ref['chr1'])
	assert reader.read_entries(tracks=['atac_plus']).values.shape == (int(
		reader.stats['nonzero'][0]),)


# The tile sums of a value beyond float32 overflow as they are cast, on main
# too.
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_track_order_tracks_encode_together(tmp_path, monkeypatch):
	"""Many tracks' blocks, encoded a task of tracks at a time, give one
	file at any n_jobs, with or without blocks encoded before a call ends,
	and a value beyond float32 raises, naming its track."""

	monkeypatch.setattr(figwig.figwig, '_BLOCK_ENTRIES', 16)
	rng = numpy.random.default_rng(12)
	sizes = {'chr1': 4000, 'chr2': 900}
	tracks = [{'name': 't{}'.format(i), 'dtype': dtype} for i, dtype in
		enumerate(['uint8', 'float32', 'int16', None] * 10)]
	calls = []
	for chrom, length in sizes.items():
		span = length // 3
		for c in range(3):
			key = numpy.unique(rng.integers(0, 40 * span, int(rng.integers(2000,
				6000))))
			ids = key // span
			values = rng.integers(1, 100, len(key)).astype(numpy.float64)
			values[ids % 4 == 1] += 0.5
			calls.append((chrom, c * span + key % span, ids, values))

	def write(path, n_jobs, flagged=None):
		with FigWigWriter(path, sizes, tracks, order='tracks', level=6,
				n_jobs=n_jobs) as writer:
			for chrom, positions, ids, values in calls:
				if flagged is not None:
					values = numpy.where(ids == flagged, 1e39, values)
				writer.write_sparse(chrom, positions, ids, values)

	paths = []
	for n_jobs, entries in ((1, 1 << 20), (1, 50), (4, 1 << 20)):
		monkeypatch.setattr(figwig.figwig, '_BLOCK_JOB_ENTRIES', entries)
		paths.append(str(tmp_path / 'f{}-{}.fw'.format(n_jobs, entries)))
		write(paths[-1], n_jobs)
	data = [pathlib.Path(path).read_bytes() for path in paths]
	assert data[0] == data[1] == data[2]

	# Each block record spans exactly its own entries of its track.
	reader = FigWigReader(paths[0])
	assert reader.stats['nonzero'].sum() == sum(len(c[1]) for c in calls)
	names = list(sizes)
	for t in range(len(tracks)):
		blocks = reader._read_track_index(t)
		for block in blocks:
			chrom = names[int(block['chrom'])]
			mine = numpy.concatenate([positions[ids == t] for c, positions, ids, _
				in calls if c == chrom])
			assert ((mine >= block['first']) & (mine <= block['last'])).sum() == \
				block['n']
	for chrom, positions, ids, values in calls[:2]:
		got = reader.read(chrom, positions, 1, tracks=ids.tolist(), dtype=
			'float64')
		numpy.testing.assert_array_equal(got[numpy.arange(len(ids)), numpy.arange(
			len(ids)), 0], numpy.where(ids % 4 == 1, values.astype(numpy.float32),
			values))

	for n_jobs in (1, 4):
		with pytest.raises(ValueError, match="value of track 't7' lies beyond"):
			write(str(tmp_path / 'bad.fw'), n_jobs, flagged=7)


def test_track_order_writer(tmp_path):
	path = str(tmp_path / 't.fw')
	writer = FigWigWriter(path, {'chr1': 300, 'chr2': 100}, ['a', 'b'],
		order='csr', groups=[['a', 'b']])
	assert writer.order == 'tracks' and writer.level == 0
	assert [track['group'] for track in writer.tracks] == [0, 1]
	writer.write('chr1', [0, 10], [[1.5, 0], [0, 2]], ends=[5, 20], tracks=['a',
		'b'])
	writer.write('chr1', [100], numpy.array([[0, 3, 0, 4]]), tracks='b')
	with pytest.raises(ValueError, match="before the end of what was written"):
		writer.write('chr1', [50], numpy.array([[1, 1]]), tracks='b')
	writer.write('chr1', [50], numpy.array([[1, 1]]), tracks='a')
	writer.write('chr2', [0], numpy.array([[7]]), tracks='a')
	with pytest.raises(ValueError, match="written again after"):
		writer.write('chr1', [200], numpy.array([[1]]), tracks='a')
	writer.close()

	reader = FigWigReader(path)
	y = reader.read(['chr1', 'chr2'], [0, 0], 300, dtype='float64')
	numpy.testing.assert_array_equal(y[0, 0, :5], 1.5)
	numpy.testing.assert_array_equal(y[0, 0, 50:52], 1)
	numpy.testing.assert_array_equal(y[0, 1, 10:20], 2)
	assert y[0, 1, 101] == 3 and y[0, 1, 103] == 4 and y[1, 0, 0] == 7
	assert numpy.isnan(y[1, :, 100:]).all()
	assert y[0].sum() == 1.5 * 5 + 2 + 20 + 7 and numpy.nansum(y[1]) == 7
	assert [track['dtype'] for track in reader.tracks] == ['float32', 'uint8']

	with pytest.raises(ValueError, match="order must be"):
		FigWigWriter(path, {'chr1': 300}, ['a'], order='rows')


def test_corrupt_track_order_files_are_refused_with_the_reason(tmp_path, track_fw):
	data = pathlib.Path(track_fw).read_bytes()
	reader = FigWigReader(track_fw)
	offset = int(reader._directory[0])
	def flipped(start, stop, mask):
		return data[:start] + bytes(b ^ mask for b in data[start:stop]) + data[
			stop:]

	path = str(tmp_path / 'corrupt.fw')
	for content, match in ((data[:len(data) // 2], "may be truncated"), (flipped(
			offset + 8, offset + 48, 0xFF), "does not match its checksum"), (flipped(
			140, 170, 0x55), "it is corrupt, or the file is truncated")):
		pathlib.Path(path).write_bytes(content)
		with pytest.raises(ValueError, match=match):
			FigWigReader(path).read(['chr1', 'chr2'], [0, 0], 3000)


def test_labels_sum_the_same_on_threads(cells, monkeypatch):
	"""Sums per label gather tracks from several groups or tracks, which on
	several threads land in the same cells of the output."""

	monkeypatch.setattr(figwig.figwig, '_BATCH_CHUNKS', 2)
	ref, entries, paths = cells
	rng = numpy.random.default_rng(50)
	chroms, starts = random_windows(rng, 200, 300)
	labels = rng.integers(0, 3, 120)
	for key in (('positions', 8), ('tracks', 1), ('positions', 120)):
		reader = FigWigReader(paths[key])
		one = reader.read(chroms, starts, 300, labels=labels, n_jobs=1)
		for _ in range(5):
			many = reader.read(chroms, starts, 300, labels=labels, n_jobs=8)
			assert_identical(many, one)


def test_labels_over_groups_run_in_bands(cells, tmp_path, monkeypatch):
	"""A read with labels over several groups of integer tracks runs in
	bands of windows, each band over every group: its sums equal a read on
	one thread, which sums a group at a time, and the reference, with bins,
	into float32 straight and into an integer type; float tracks, and a
	read whose sums could round, sum a group at a time; a corrupt chunk
	raises from a band as from a batch."""

	ref, entries, paths = cells
	reader = FigWigReader(paths['positions', 8])
	rng = numpy.random.default_rng(51)
	chroms, starts = random_windows(rng, 300, 320)
	labels = rng.integers(-1, 4, 120)
	planned = []
	plan_bands = FigWigReader._plan_bands
	monkeypatch.setattr(FigWigReader, '_plan_bands', lambda self, *args:
		planned.append(len(plan_bands(self, *args))) or plan_bands(self, *args))
	lengths = numpy.array([CHROM_SIZES[c] for c in chroms])
	want = numpy.zeros((300, 4, 320))
	for j, (c, s) in enumerate(zip(chroms, starts)):
		for k in range(4):
			want[j, k, :max(0, min(320, lengths[j] - s))] = ref[c][labels == k,
				s:s + 320].sum(axis=0)
	for kwargs in ({}, {'bins': 32}, {'dtype': 'float32'}, {'dtype': 'int32'},
			{'bins': 32, 'dtype': 'float32'}):
		one = reader.read(chroms, starts, 320, labels=labels, n_jobs=1, **kwargs)
		many = reader.read(chroms, starts, 320, labels=labels, n_jobs=8,
			**kwargs)
		assert many.dtype == one.dtype
		assert_identical(many, one)
		bins = kwargs.get('bins', 1)
		expected = want.reshape(300, 4, 320 // bins, bins).sum(axis=3)
		if bins == 1 and many.dtype.kind == 'f':
			# Bases past a chromosome's end read as NaN, and count 0 in bins.
			past = numpy.arange(320)[None, :] >= (lengths - starts)[:, None]
			expected[numpy.broadcast_to(past[:, None, :], expected.shape)] = numpy.nan
		numpy.testing.assert_array_equal(many, expected.astype(many.dtype))
	assert len(planned) == 5 and min(planned) > 1

	planned.clear()
	floats = str(tmp_path / 'floats.fw')
	values = numpy.random.default_rng(52).random((1, 24, 3000)).astype(
		numpy.float32)
	write_figwig(floats, {'chr1': 3000}, ['f{}'.format(i) for i in range(24)],
		'chr1', [0], values, tile=64, groups=8)
	got = FigWigReader(floats).read('chr1', numpy.arange(0, 2600, 10), 320,
		labels=numpy.arange(24) % 3, n_jobs=8, dtype='float64')
	numpy.testing.assert_allclose(got[5, 1], values[0, 1::3, 50:370].astype(
		numpy.float64).sum(axis=0), rtol=1e-12)
	assert_identical(FigWigReader(floats).read('chr1', numpy.arange(0, 2600,
		10), 320, labels=numpy.arange(24) % 3, n_jobs=8, dtype='float32'),
		got.astype(numpy.float32))
	assert planned == []

	broken = str(tmp_path / 'broken.fw')
	with FigWigWriter(broken, CHROM_SIZES, ['cell{}'.format(i) for i in range(
			120)], tile=64, groups=8, level=0) as writer:
		for chrom, (positions, which, values) in entries.items():
			writer.write_sparse(chrom, positions, which, values)
	kinds, sizes, raws, offsets, crcs = FigWigReader(broken)._group_index(3)
	tile = int(numpy.flatnonzero(kinds)[5])
	with open(broken, 'r+b') as handle:
		handle.seek(int(offsets[tile]))
		handle.write(b'\xff' * 8)
	monkeypatch.setattr(figwig.figwig, '_CHUNKS_PER_THREAD', 1)
	with pytest.raises(ValueError, match="tile {} of the group of 'cell24' is "
			"corrupt".format(tile)):
		FigWigReader(broken).read(['chr1'] * 40, numpy.arange(0, 4000, 100), 100,
			labels=numpy.zeros(120, dtype=numpy.int64), n_jobs=8)
	assert len(planned) == 1


def test_long_binned_windows_read_in_parts(tmp_path, monkeypatch):
	"""A few long windows summed per bin are read as parts of whole bins on
	the threads, and give one thread's sums of the whole windows, to the
	bit: integer tracks under every nan mode, labels, one track, windows
	past a chromosome's end and a width whose bins do not split evenly, and
	float tracks with NaN, of values that cancel, under every nan mode.
	Labels that leave out every track give an empty result."""

	path = str(tmp_path / 'b.fw')
	rng = numpy.random.default_rng(53)
	values = rng.integers(0, 50, (1, 6, 5000)).astype(numpy.float64)
	values[:, :, rng.integers(0, 5000, 300)] = 0
	write_figwig(path, {'chr1': 5000}, [{'name': 't{}'.format(i), 'dtype':
		'int16' if i % 2 else 'uint8'} for i in range(6)], 'chr1', [0], values,
		tile=64, groups=3)
	reader = FigWigReader(path)
	monkeypatch.setattr(figwig.figwig, '_SPLIT_BYTES', 1)
	whole = FigWigReader._read
	calls = []
	monkeypatch.setattr(FigWigReader, '_read', lambda self, *args: calls.append(
		len(args[1])) or whole(self, *args))
	for starts, width, bins, kwargs in (([0], 4096, 64, {}), ([100, 4100],
			1536, 32, {'nan': 'skip'}), ([700], 4000, 50, {'nan': 'count'}), ([0,
			10], 2560, 128, {'labels': [0, 1, 0, 1, -1, 0]}), ([300], 2048, 16,
			{'tracks': 't2', 'nan': 'skip'})):
		calls.clear()
		one = reader.read('chr1', starts, width, bins=bins, n_jobs=1, **kwargs)
		many = reader.read('chr1', starts, width, bins=bins, n_jobs=8, **kwargs)
		assert len(calls) > 2 + len(starts) and set(calls[2:]) == {1}, calls
		assert many.shape == one.shape and many.dtype == one.dtype
		assert_identical(many, one)

	empty = reader.read('chr1', [0], 4096, bins=64, labels=[-1] * 6, n_jobs=8)
	assert empty.shape == (1, 0, 64)

	floats = str(tmp_path / 'f.fw')
	values = rng.lognormal(0, 4, (1, 4, 5000)) * rng.choice([-1, 1], (1, 4,
		5000))
	values[0, 1, rng.integers(0, 5000, 40)] = numpy.nan
	write_figwig(floats, {'chr1': 5000}, [{'name': 't{}'.format(i), 'dtype':
		'float64' if i % 2 else 'float32'} for i in range(4)], 'chr1', [0],
		values, tile=64)
	reader = FigWigReader(floats)
	for kwargs in ({}, {'nan': 'skip'}, {'nan': 'count'}, {'labels': [0, 1, 0,
			1]}):
		calls.clear()
		one = reader.read('chr1', [0], 4096, bins=16, n_jobs=1, **kwargs)
		many = reader.read('chr1', [0], 4096, bins=16, n_jobs=8, **kwargs)
		assert len(calls) > 3 and set(calls[2:]) == {1}, calls
		assert_identical(many, one)


def test_long_binned_window_parts_are_waited_for(tmp_path, monkeypatch):
	"""An interrupt while a long window's parts are handed to the pool
	propagates only once every part handed over has finished."""

	path = str(tmp_path / 'b.fw')
	rng = numpy.random.default_rng(54)
	write_figwig(path, {'chr1': 5000}, [{'name': 't{}'.format(i), 'dtype':
		'uint8'} for i in range(6)], 'chr1', [0], rng.integers(0, 50, (1, 6,
		5000)).astype(numpy.float64), tile=64, groups=3)
	reader = FigWigReader(path)
	monkeypatch.setattr(figwig.figwig, '_SPLIT_BYTES', 1)
	pool = reader._pool_for(8)
	handed = []

	class Interrupting:
		def submit(self, *args):
			if len(handed) == 2:
				raise KeyboardInterrupt
			handed.append(pool.submit(*args))
			return handed[-1]

	monkeypatch.setattr(FigWigReader, '_pool_for', lambda self, n: Interrupting())
	with pytest.raises(KeyboardInterrupt):
		reader.read('chr1', [0], 4096, bins=64, n_jobs=8)
	assert len(handed) == 2 and all(future.done() for future in handed)


def test_track_order_pieces_with_zeros_are_their_own(tmp_path):
	"""A track-order write_sparse leaves zeros out of its pending pieces:
	a piece with zeros is a copy of its other entries, which its track
	frees when it flushes, and a piece without is a view of the call's."""

	path = str(tmp_path / 'z.fw')
	with FigWigWriter(path, {'chr1': 1000}, [{'name': 'a', 'dtype': 'uint8'},
			{'name': 'b', 'dtype': 'uint8'}], order='tracks') as writer:
		writer.write_sparse('chr1', [1, 2, 3, 5, 6], [0, 0, 0, 1, 1], numpy.array(
			[1, 0, 2, 3, 4]))
		a, b = writer._pending[0], writer._pending[1]
		assert a[3] == 2 and a[1][0].tolist() == [1, 3] and a[1][0].base is None
		assert b[3] == 2 and b[1][0].tolist() == [5, 6] and b[1][0].base is not \
			None
	numpy.testing.assert_array_equal(FigWigReader(path).read('chr1', [0], 8,
		dtype='float64')[0], [[0, 1, 0, 2, 0, 0, 0, 0], [0, 0, 0, 0, 0, 3, 4, 0]])


def test_write_sparse_declared_dtypes_take_any_value_type(tmp_path):
	"""Values of a byte order, float16 or longdouble, which the range kernel
	does not take, are checked as float64, as `_check_values_fit` checks
	them: the same file as from int64 values, and the same error."""

	tracks = [{'name': 'a', 'dtype': 'uint8'}, {'name': 'b', 'dtype': 'int16'}]
	positions, which = [3, 7, 9, 2], [0, 0, 1, 1]
	values = numpy.array([5, 200, -30, 7])
	reference = str(tmp_path / 'r.fw')
	with FigWigWriter(reference, {'chr1': 100}, tracks) as writer:
		writer.write_sparse('chr1', positions, which, values)
	for dtype in ('>i4', '>i8', '>f8', 'float16', 'longdouble'):
		path = str(tmp_path / 'v.fw')
		with FigWigWriter(path, {'chr1': 100}, tracks) as writer:
			writer.write_sparse('chr1', positions, which, values.astype(dtype))
		assert pathlib.Path(path).read_bytes() == pathlib.Path(
			reference).read_bytes(), dtype
		with FigWigWriter(path, {'chr1': 100}, tracks) as writer:
			with pytest.raises(ValueError, match="'a' is uint8, and a value is "
					"outside 0 to 255"):
				writer.write_sparse('chr1', [3], [0], numpy.array([300], dtype=dtype))


def test_track_order_plan_in_slices(tmp_path, monkeypatch):
	"""A track-order read pairs its windows with the blocks of tracks a
	slice of tracks at a time, holding only the windows each track's
	blocks can reach: the same values in slices of a few pairs."""

	path = str(tmp_path / 't.fw')
	rng = numpy.random.default_rng(7)
	sizes = {'chr1': 300_000, 'chr2': 200_000}
	n_tracks = 60
	with FigWigWriter(path, sizes, [{'name': 'r{}'.format(i), 'dtype':
			'uint8'} for i in range(n_tracks)], order='tracks') as writer:
		for chrom, length in sizes.items():
			starts = rng.integers(0, length - 3000, n_tracks)
			ids = numpy.repeat(numpy.arange(n_tracks), 30)
			positions = numpy.repeat(starts, 30) + numpy.tile(numpy.arange(0, 3000,
				100), n_tracks)
			writer.write_sparse(chrom, positions, ids, rng.integers(1, 9,
				len(ids)))
	reader = FigWigReader(path)
	chroms = rng.choice(list(sizes), 200)
	starts = rng.integers(0, 199_000, 200)
	labels = rng.integers(-1, 3, n_tracks)
	for kwargs in ({}, {'labels': labels}, {'sparse': True}):
		whole = reader.read(chroms, starts, 1000, n_jobs=4, **kwargs)
		monkeypatch.setattr(figwig.figwig, '_PLAN_PAIRS', 3)
		sliced = reader.read(chroms, starts, 1000, n_jobs=4, **kwargs)
		monkeypatch.undo()
		if kwargs.get('sparse'):
			for x, y in zip(whole, sliced):
				numpy.testing.assert_array_equal(x, y)
		else:
			assert_identical(whole, sliced)


def test_paired_sums_read_at_once_as_the_batches_would(tmp_path, monkeypatch):
	"""Paired sums read every interval at once only where that gives what
	the batches give: not for intervals of many tiles, which the batches
	take from the tile sums; not with nan='count'; and into an integer type
	only where no sum of these tracks can fall outside it, since a batch
	raises for any sum of its tracks."""

	path = str(tmp_path / 'p.fw')
	values = numpy.zeros((1, 2, 400))
	values[0, 0, 10:50] = 5
	values[0, 0, 200] = 8
	values[0, 1, 10:50] = -3
	write_figwig(path, {'chr1': 400}, [{'name': 'a', 'dtype': 'int16'},
		{'name': 'b', 'dtype': 'int16'}], 'chr1', [0], values, tile=16)
	reader = FigWigReader(path)
	once = []
	whole = FigWigReader._read
	monkeypatch.setattr(FigWigReader, '_read', lambda self, *args, **kwargs: (
		once.append(kwargs.get('pairs') is not None) or whole(self, *args,
		**kwargs)))

	starts, ends = numpy.array([10, 200]), numpy.array([50, 201])
	got = reader.sums('chr1', starts, ends, tracks=['a', 'a'], paired=True)
	assert once[0] and got.tolist() == [200, 8]

	once.clear()
	reader.sums('chr1', [0], [400], tracks=['a'], paired=True)
	assert not any(once)

	once.clear()
	got = reader.sums('chr1', starts, ends, tracks=['a', 'b'], paired=True,
		nan='count')
	assert not any(once)

	once.clear()
	with pytest.raises(ValueError, match="outside what uint32 holds"):
		reader.sums('chr1', starts, ends, tracks=['a', 'b'], paired=True,
			dtype='uint32')
	assert not any(once)


def test_repeated_track_summed_into_float32_as_in_float64(tmp_path,
	monkeypatch):
	"""A track named twice in a sum into float32 gives what the float64
	accumulator gives, whether or not the sums would be exact in float32."""

	path = str(tmp_path / 'd.fw')
	values = numpy.zeros((1, 2, 64))
	values[0, 0] = numpy.arange(64) % 5
	write_figwig(path, {'chr1': 64}, [{'name': 'a', 'dtype': 'uint8'},
		{'name': 'b', 'dtype': 'uint8'}], 'chr1', [0], values, tile=16)
	reader = FigWigReader(path)
	got = reader.read('chr1', [0], 40, tracks=['a', 'a'], bins=10,
		dtype='float32')
	sums = reader.sums('chr1', [0, 5], [30, 60], tracks=['a', 'a'],
		dtype='float32')
	monkeypatch.setattr(FigWigReader, '_exact_sums', lambda *args, **kwargs:
		False)
	assert_identical(got, reader.read('chr1', [0], 40, tracks=['a', 'a'],
		bins=10, dtype='float32'))
	assert_identical(sums, reader.sums('chr1', [0, 5], [30, 60], tracks=['a',
		'a'], dtype='float32'))


def test_write_sparse_checks_declared_dtypes_in_one_pass(tmp_path):
	"""write_sparse checks the entries of tracks with a declared integer
	dtype in one pass: the first entry, in the order given, whose value is
	NaN or not an integer names its track, then the first declared track
	with a value outside its dtype is named, and tracks without a declared
	integer dtype take any value."""

	path = str(tmp_path / 'd.fw')
	tracks = [{'name': 'a', 'dtype': 'uint8'}, {'name': 'b', 'dtype': 'int16'},
		{'name': 'c', 'dtype': 'float32'}, {'name': 'd'}]
	for which, values, message in (
			([0, 1, 1, 0], [3, numpy.nan, 1.5, 2], "'b' is int16, and a value is NaN"),
			([1, 0, 1], [2, 2.5, numpy.nan], "'a' is uint8, and a value is not an "
				"integer"),
			([2, 3, 1, 0], [numpy.nan, 0.5, 40000, 300], "'a' is uint8, and a value "
				"is outside 0 to 255"),
			([2, 3, 1, 0], [numpy.nan, 0.5, -40000, 255], "'b' is int16, and a value "
				"is outside -32768 to 32767"),
			([1, 0], numpy.array([5, 256]), "'a' is uint8, and a value is outside")):
		with pytest.raises(ValueError, match=message):
			with FigWigWriter(path, {'chr1': 100}, tracks, tile=64) as writer:
				writer.write_sparse('chr1', numpy.arange(len(which)) * 3, which,
					numpy.asarray(values))
	with FigWigWriter(path, {'chr1': 100}, tracks, tile=64) as writer:
		writer.write_sparse('chr1', [0, 3, 6, 9, 12], [0, 1, 2, 3, 1],
			numpy.array([255, -32768, numpy.nan, 0.25, 32767]))
	y = FigWigReader(path).read('chr1', [0], 13, dtype='float64')[0]
	assert y[[0, 1, 1, 3], [0, 3, 12, 9]].tolist() == [255, -32768, 32767, 0.25]
	assert numpy.isnan(y[2, 6])


@pytest.mark.parametrize('level', [0, None])
def test_reads_of_few_tracks_pass_over_only_chunks_without_them(tmp_path,
	level):
	"""A read of few of a group's tracks reads what the same tracks give
	from a file of a group per track, through matrix chunks of one present
	track or a few, sparse and dense chunks, as windows set, listed or
	summed, whether the tracks read are present in a chunk or not."""

	tracks = ['t{}'.format(i) for i in range(64)]
	rng = numpy.random.default_rng(41)
	positions, which = [], []
	for t, present in enumerate([[5], [5, 40], list(range(0, 64, 2)), list(range(64)),
			[63], [0, 33]]):
		for g in present:
			p = numpy.sort(rng.choice(64, 6 if len(present) < 64 else 60, replace=False))
			positions.append(t * 64 + p)
			which.append(numpy.full(len(p), g))
	positions, which = numpy.concatenate(positions), numpy.concatenate(which)
	values = rng.integers(1, 9, len(positions))

	def write(name, groups):
		path = str(tmp_path / name)
		with FigWigWriter(path, {'chr1': 6 * 64}, tracks, tile=64, groups=groups,
				level=level) as writer:
			writer.write_sparse('chr1', positions, which, values)
		return FigWigReader(path)

	few, apart = write('few.fw', 64), write('apart.fw', 1)
	kinds = set((few._group_index(0)[0][:6] & 7).tolist())
	assert kinds >= ({2, 3} if level == 0 else {2})
	starts = numpy.array([0, 30, 64, 100, 128, 200, 300, 330])
	for chosen in ([5], [40], [6], [63], [5, 6], [6, 7, 8], [0, 33, 40], [33]):
		for kwargs in ({}, {'sparse': True}, {'labels': numpy.zeros(len(chosen),
				dtype=int)}, {'bins': 8}):
			a = few.read(['chr1'] * len(starts), starts, 48, tracks=chosen, **kwargs)
			b = apart.read(['chr1'] * len(starts), starts, 48, tracks=chosen, **kwargs)
			if kwargs.get('sparse'):
				for x, y in zip(a, b):
					numpy.testing.assert_array_equal(x, y)
			else:
				numpy.testing.assert_array_equal(a, b)
		entries = few.read_entries(tracks=chosen)
		expected = apart.read_entries(tracks=chosen)
		for x, y in zip(entries, expected):
			numpy.testing.assert_array_equal(x, y)


def test_reads_of_few_tracks_check_their_own_offsets(tmp_path):
	"""A read of few of a group's tracks checks each one's offsets where
	they lie in a sparse chunk: a chunk whose one track's offsets run past
	the tile raises on a read of that track, alone or with another, and on a
	read of every track, but not on a read of another track alone."""

	path = str(tmp_path / 'few.fw')
	tracks = ['t{}'.format(i) for i in range(64)]
	with FigWigWriter(path, {'chr1': 64}, tracks, tile=64, groups=64,
			level=0) as writer:
		writer.write_sparse('chr1', numpy.tile([1, 5, 9], 64), numpy.repeat(
			numpy.arange(64), 3), numpy.ones(192))
	reader = FigWigReader(path)
	kinds, _, _, offsets, _ = reader._group_index(0)
	assert kinds[0] & 7 == 2
	# Each track's offsets are three one-byte varints, 1, 4 and 4; track
	# 40's second becomes 100, which keeps the chunk's count of varints.
	at = int(offsets[0]) + 4 + 4 * 64 + 3 * 40 + 1
	with open(path, 'rb') as handle:
		data = bytearray(handle.read())
	assert data[at] == 4
	data[at] = 100
	with open(path, 'wb') as handle:
		handle.write(bytes(data))

	reader = FigWigReader(path)
	y = reader.read('chr1', [0], 64, tracks=[3])[0, 0]
	assert numpy.flatnonzero(y).tolist() == [1, 5, 9]
	for chosen in ([40], [3, 40], None):
		with pytest.raises(ValueError, match="cannot be read"):
			reader.read('chr1', [0], 64, tracks=chosen)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_sparse_reads_past_two_to_the_31(tmp_path, order):
	"""A sparse read of a window wider than 2**31 bases, and the entries of
	a chromosome that long, give offsets past 2**31 exactly, in either
	order."""

	path = str(tmp_path / 'long.fw')
	size = 2 ** 31 + 70000
	positions = numpy.array([5, 2 ** 31 - 1, 2 ** 31, 2 ** 31 + 65537, size - 1])
	with FigWigWriter(path, {'chrL': size, 'chr2': 100}, ['a', 'b'], tile=65536,
			order=order) as writer:
		writer.write_sparse('chrL', positions, [0, 1, 0, 1, 0], [1, 2, 3, 4, 5])
		writer.write_sparse('chr2', [7], [1], [9])
	reader = FigWigReader(path)
	found = reader.read(['chrL'], [0], size, sparse=True)
	assert found.offsets.dtype == numpy.int64
	keep = numpy.lexsort((found.offsets, found.channels))
	assert found.channels[keep].tolist() == [0, 0, 0, 1, 1]
	assert found.offsets[keep].tolist() == [5, 2 ** 31, size - 1, 2 ** 31 - 1,
		2 ** 31 + 65537]
	assert found.values[keep].tolist() == [1, 3, 5, 2, 4]
	entries = reader.read_entries()
	assert entries.positions.tolist() == [5, 2 ** 31, size - 1, 2 ** 31 - 1,
		2 ** 31 + 65537, 7]


def test_write_sparse_checks_in_parts_raise_as_one_pass(tmp_path, monkeypatch):
	"""A call's checks cut into parts on the pool raise what one thread
	raises, with the same message, for a bad entry in any part and bad
	entries in several: values beyond 2**53 or infinite, a track index out
	of range, a position outside the chromosome, and declared dtypes' NaNs,
	fractions and ranges; a call without a bad entry writes the file one
	thread writes."""

	monkeypatch.setattr(figwig.figwig, '_RADIX_PARALLEL', 1)
	tracks = [{'name': 'a', 'dtype': 'uint8'}, {'name': 'b', 'dtype': 'int16'},
		{'name': 'c'}, {'name': 'd'}]
	n = 4000
	positions = numpy.arange(n) * 7
	which = numpy.arange(n) % 4

	def bad(**at):
		values = numpy.full(n, 3.0)
		p, t = positions.copy(), which.copy()
		for name, spots in at.items():
			for i in spots:
				if name == 'nan':
					t[i], values[i] = 0, numpy.nan
				elif name == 'fraction':
					t[i], values[i] = 1, 0.5
				elif name == 'wide':
					t[i], values[i] = 0, 300
				elif name == 'inf':
					values[i] = numpy.inf
				elif name == 'track':
					t[i] = 4
				elif name == 'outside':
					p[i] = 10 ** 6
		return p, t, values

	cases = [bad(nan=[3900]), bad(nan=[3100, 900]), bad(fraction=[2500, 3990]),
		bad(nan=[3500], fraction=[1200]), bad(wide=[3999]), bad(inf=[3998]),
		bad(inf=[1, 3000]), bad(track=[3997]), bad(outside=[3996]),
		bad(outside=[3000, 20])]
	p, t, v = bad()
	v = v.astype(numpy.int64)
	v[3995] = 2 ** 53 + 1
	cases.append((p, t, v))
	v = v.copy()
	v[3995] = -2 ** 53 - 1
	cases.append((p, t, v))

	def message(n_jobs, p, t, v):
		with FigWigWriter(str(tmp_path / 'p.fw'), {'chr1': 7 * n}, tracks, tile=64,
				n_jobs=n_jobs) as writer:
			with pytest.raises((ValueError, TypeError)) as error:
				writer.write_sparse('chr1', p, t, v)
		return str(error.value)

	for k, (p, t, v) in enumerate(cases):
		assert message(1, p, t, v) == message(4, p, t, v), k

	written = []
	for n_jobs in (1, 4):
		path = str(tmp_path / 'ok{}.fw'.format(n_jobs))
		with FigWigWriter(path, {'chr1': 7 * n}, tracks, tile=64,
				n_jobs=n_jobs) as writer:
			writer.write_sparse('chr1', positions, which, numpy.full(n, 3.0))
		written.append(pathlib.Path(path).read_bytes())
	assert written[0] == written[1]


@pytest.mark.parametrize('wave', [1, 1 << 23])
def test_write_checks_and_copies_in_parts_as_one_thread(tmp_path, monkeypatch,
		wave):
	"""A write's checks and its copy of each group's channels, cut into
	parts on the pool, and copied in waves of a block each or of every
	block, raise what one thread raises with the checks in numpy, with the
	same message, for a bad value in any part, and write the file it
	writes: for channels given out of the groups' order, a block that is
	not contiguous, windows running past their chromosome's end with NaN
	there, intervals, and values the compiled passes do not take (float16,
	big-endian)."""

	for name, value in (('_RADIX_PARALLEL', 1), ('_COPY_ON_POOL', 1),
			('_COPY_PART_BYTES', 1), ('_GATHER_BASES', 5), ('_COPY_WAVE_BYTES',
			wave), ('_CHECK_PART_BYTES', 1)):
		monkeypatch.setattr(figwig.figwig, name, value)
	tracks = [{'name': 'a', 'dtype': 'uint8'}, {'name': 'b', 'dtype': 'int16'},
		{'name': 'c'}, {'name': 'd', 'dtype': 'float32'}, {'name': 'e',
		'dtype': 'uint8'}, {'name': 'f'}]
	groups = [['a', 'c'], ['b', 'd', 'e'], ['f']]
	order = ['f', 'e', 'a', 'd', 'c', 'b']
	sizes = {'chr1': 3000, 'chr2': 700, 'chr3': 300, 'chr4': 300, 'chr5': 500}

	def block(**at):
		values = numpy.zeros((3, 6, 200)) + numpy.arange(3, 9)[None, :, None]
		values[:, :, ::7] = 0
		for name, (j, c, p) in at.items():
			values[j, order.index(c), p] = {'nan': numpy.nan, 'fraction': 0.5,
				'wide': 300, 'negative': -2, 'inf': numpy.inf}[name.rstrip('2')]
		return values

	cases = [block(nan=(2, 'a', 190)), block(nan=(0, 'e', 3), fraction=(2, 'b', 150)),
		block(fraction=(1, 'b', 199)), block(wide=(2, 'e', 0)),
		block(negative=(0, 'a', 120), nan2=(2, 'e', 7)), block(inf=(2, 'c', 199)),
		block(inf=(0, 'f', 1), nan=(1, 'a', 2)), block(negative=(2, 'e', 50)),
		block(inf=(2, 'b', 199))]
	big = block().astype(numpy.int64)
	big[2, 3, 100] = 2 ** 53 + 1
	cases.append(big)

	# One thread checks as numpy does, without the compiled passes.
	compiled = figwig.figwig._kernel_values

	def message(n_jobs, values, ends=None):
		monkeypatch.setattr(figwig.figwig, '_kernel_values', compiled if n_jobs >
			1 else lambda dtype: False)
		with FigWigWriter(str(tmp_path / 'p.fw'), sizes, tracks, tile=64,
				groups=groups, n_jobs=n_jobs) as writer:
			with pytest.raises((ValueError, TypeError)) as error:
				writer.write('chr1', [0, 900, 2000], values, ends=ends, tracks=order)
		return str(error.value)

	for k, values in enumerate(cases):
		assert message(1, values) == message(4, values), k

	# Intervals, a value each, which stay in numpy.
	for k, at in enumerate(({'nan': (2, 'a')}, {'negative': (1, 'e')}, {'fraction':
			(0, 'b')}, {'wide': (2, 'e')}, {'negative': (0, 'a'), 'nan2': (2, 'e')})):
		values = block(**{name: (j, c, 0) for name, (j, c) in at.items()})[:, :, 0]
		ends = [100, 1000, 2100]
		assert message(1, values, ends) == message(4, values, ends), k

	strided = numpy.full((3, 6, 400), 2.0, dtype=numpy.float32)[:, :, ::2]
	past = block()
	past[2, :, 101:] = numpy.nan
	past[2, order.index('e'), 101:] = 0
	written = []
	for n_jobs in (1, 4):
		monkeypatch.setattr(figwig.figwig, '_kernel_values', compiled if n_jobs >
			1 else lambda dtype: False)
		path = str(tmp_path / 'ok{}.fw'.format(n_jobs))
		with FigWigWriter(path, sizes, tracks, tile=64, groups=groups,
				n_jobs=n_jobs) as writer:
			writer.write('chr1', [0, 900, 2000], block(), tracks=order)
			writer.write('chr1', [2200, 2500, 2800], strided, tracks=order)
			writer.write('chr2', [0, 250, 599], past, tracks=order)
			for chrom, dtype in (('chr3', 'float16'), ('chr4', '>f4')):
				writer.write(chrom, [0], block()[:1].astype(dtype), tracks=order)
			writer.write('chr5', [0, 10], numpy.full((2, 6), 4, dtype=numpy.int32),
				ends=[5, 400], tracks=order)
		written.append(pathlib.Path(path).read_bytes())
	assert written[0] == written[1]


@pytest.mark.parametrize('dtype', ['uint16', 'int8', 'float32', 'float64'])
def test_a_write_copies_its_block_before_returning(tmp_path, monkeypatch,
		dtype):
	"""A write's block copied on the pool, in pieces whose last one in a
	row is short, of every channel or of some out of order, is the block:
	overwriting the caller's values once each call returns leaves the file
	one thread writes, which encodes inside the call."""

	for name, value in (('_COPY_ON_POOL', 1), ('_COPY_PART_BYTES', 1),
			('_GATHER_BASES', 7), ('_COPY_WAVE_BYTES', 1)):
		monkeypatch.setattr(figwig.figwig, name, value)
	rng = numpy.random.default_rng(5)
	tracks = [{'name': name, 'dtype': dtype} for name in 'abcd']
	sizes = {'chr1': 4000, 'chr2': 4000}
	calls = [('chr1', [0, 300, 1000], None), ('chr2', [64, 2000], ['d', 'b', 'a',
		'c'])]

	written = []
	for n_jobs in (1, 4):
		path = str(tmp_path / '{}.fw'.format(n_jobs))
		with FigWigWriter(path, sizes, tracks, tile=64, groups=[['a', 'b'], ['c',
				'd']], n_jobs=n_jobs) as writer:
			for k, (chrom, starts, order) in enumerate(calls):
				values = numpy.random.default_rng(k).integers(0, 100, (len(starts), 4,
					250)).astype(dtype)
				values[:, :, ::3] = 0
				writer.write(chrom, starts, values, tracks=order)
				values[:] = rng.integers(0, 100, values.shape).astype(dtype)
		written.append(pathlib.Path(path).read_bytes())
	assert written[0] == written[1]


@pytest.mark.parametrize('dtype', ['uint8', 'int8', 'uint16', 'int16', 'int32',
	'float32'])
def test_a_write_cut_into_tasks_is_the_file_one_thread_writes(tmp_path,
		monkeypatch, dtype):
	"""A call's whole tiles cut into tasks, more of them for float values
	and wider integers than for integers of one or two bytes, give the
	file one thread writes, with every value of its type's range."""

	monkeypatch.setattr(figwig.figwig, '_WRITE_TASK_BYTES', 10000)
	info = numpy.iinfo(dtype) if dtype != 'float32' else None
	rng = numpy.random.default_rng(7)
	values = rng.integers(info.min if info else -1000, (info.max if info else
		1000) + 1, (2, 5, 64 * 40), dtype=numpy.int64).astype(dtype)
	values[:, :, rng.random(64 * 40) < 0.3] = 0
	if dtype == 'float32':
		values *= numpy.float32(0.37)

	written = []
	for n_jobs in (1, 8):
		path = str(tmp_path / '{}.fw'.format(n_jobs))
		with FigWigWriter(path, {'chr1': 64 * 100}, ['t{}'.format(i) for i in
				range(5)], tile=64, n_jobs=n_jobs) as writer:
			writer.write('chr1', [0, 64 * 50], values)
		written.append(pathlib.Path(path).read_bytes())
	assert written[0] == written[1]


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_writes_on_their_own_thread_write_the_file_one_thread_writes(tmp_path,
		monkeypatch, order):
	"""Chunks and blocks written on the writes' thread, with every write
	waiting for the one before it, give the file one thread writes, as do
	an append to it and a file that writes entries and then adds it by
	`add_file`; a write that fails raises at close, and the path keeps what
	it held."""

	monkeypatch.setattr(figwig.figwig, '_SPOOL_BYTES', 1)
	rng = numpy.random.default_rng(3)
	sizes = {'chr1': 5000, 'chr2': 3000}
	tracks = ['t{}'.format(i) for i in range(6)]
	positions = numpy.sort(rng.choice(5000, 900, replace=False))
	ids = rng.integers(0, 6, 900)

	def write(path, n_jobs, append=False):
		with FigWigWriter(path, sizes, tracks if not append else None, tile=64,
				order=order if not append else None, n_jobs=n_jobs,
				append=append) as writer:
			if append:
				writer.write_sparse('chr2', positions[:400] % 3000, ids[:400], numpy.full(
					400, 2.0))
			else:
				writer.write_sparse('chr1', positions, ids, rng.integers(1, 9, 900))
		with open(path, 'rb') as handle:
			return handle.read()

	one = write(str(tmp_path / 'one.fw'), 1)
	rng = numpy.random.default_rng(3)
	positions = numpy.sort(rng.choice(5000, 900, replace=False))
	ids = rng.integers(0, 6, 900)
	many = write(str(tmp_path / 'many.fw'), 4)
	assert one == many
	assert write(str(tmp_path / 'one.fw'), 1, True) == write(str(tmp_path /
		'many.fw'), 4, True)

	class Slow:
		"""A file whose writes each take 20 ms, so that the last write is
		still queued when `add_file` copies its chunks."""

		def __init__(self, handle):
			self.handle = handle

		def write(self, data):
			time.sleep(0.02)
			return self.handle.write(data)

		def __getattr__(self, name):
			return getattr(self.handle, name)

	copies = []
	for n_jobs in (1, 4):
		path = str(tmp_path / 'copy{}.fw'.format(n_jobs))
		with FigWigWriter(path, sizes, ['u0', 'u1'], tile=64, order=order,
				n_jobs=n_jobs) as writer:
			writer._file = Slow(writer._file)
			writer.write_sparse('chr1', positions[:300], ids[:300] % 2, numpy.full(
				300, 3.0))
			writer.add_file(str(tmp_path / 'one.fw'))
		copies.append(pathlib.Path(path).read_bytes())
	assert copies[0] == copies[1]

	class Failing:
		"""A file whose third write fails, as a full disk would."""

		def __init__(self, handle):
			self.handle, self.writes = handle, 0

		def write(self, data):
			self.writes += 1
			if self.writes == 3:
				raise OSError(28, 'No space left on device')
			return self.handle.write(data)

		def __getattr__(self, name):
			return getattr(self.handle, name)

	path = str(tmp_path / 'full.fw')
	writer = FigWigWriter(path, sizes, tracks, tile=64, order=order, n_jobs=4)
	writer._file = Failing(writer._file)
	for lo, hi in ((0, 1600), (1600, 3200), (3200, 5000)):
		keep = (positions >= lo) & (positions < hi)
		writer.write_sparse('chr1', positions[keep], ids[keep], numpy.full(int(
			keep.sum()), 1.0))
	with pytest.raises(OSError, match='No space'):
		writer.close()
	assert not os.path.exists(path)
	assert os.listdir(str(tmp_path)).count('full.fw') == 0


###
# The format's second round: groups in any order, exact integers, runs,
# stored chunks, sums per bin, and the writer's and reader's guards


def test_groups_in_any_order_keep_their_tracks(tmp_path):
	"""A group listed in another order than the file's tracks still reads
	each track under its own name."""

	path = str(tmp_path / 'g.fw')
	values = numpy.zeros((1, 3, 1000))
	values[0, 0, :10] = 5
	values[0, 1, 500:] = 7
	values[0, 2, 100] = 1
	write_figwig(path, {'chr1': 1000}, ['a', 'b', 'c'], 'chr1', [0], values,
		groups=[['c', 'b', 'a']], tile=64)
	reader = FigWigReader(path)
	assert [t['group'] for t in reader.tracks] == [0, 0, 0]
	for name, k in (('a', 0), ('b', 1), ('c', 2)):
		numpy.testing.assert_array_equal(reader.read('chr1', [0], 1000,
			tracks=name)[0], values[0, k])
	numpy.testing.assert_array_equal(reader.stats['sum'], [50, 3500, 1])


def test_integers_next_to_floats_stay_exact(tmp_path):
	"""A chunk that holds a fraction and an integer above 2**24 is stored
	as float64, so a uint32 track grouped with a float track keeps its
	integers; a float32 track keeps float32's rounding; integers beyond
	uint32 are inferred float64; and a value beyond float32 raises."""

	path = str(tmp_path / 'e.fw')
	tracks = [{'name': 'counts', 'dtype': 'uint32'}, {'name': 'fold',
		'dtype': 'float32'}, {'name': 'wide'}, {'name': 'exact', 'dtype':
		'float64'}]
	values = numpy.zeros((1, 4, 64))
	values[0, 0, 3] = 16777217
	values[0, 0, 4] = 3000000001
	values[0, 1, 3] = 16777217
	values[0, 1, 5] = 0.1
	values[0, 2, 7] = 4294967297
	values[0, 3, 8] = 0.1
	write_figwig(path, {'chr1': 64}, tracks, 'chr1', [0], values, groups=4,
		tile=64)
	reader = FigWigReader(path)
	assert [t['dtype'] for t in reader.tracks] == ['uint32', 'float32',
		'float64', 'float64']
	kinds, _, _, _, _ = reader._group_index(0)
	assert (kinds[0] >> 3) & 15 == 8
	y = reader.read('chr1', [0], 64, dtype='float64')[0]
	assert y[0, 3] == 16777217 and y[0, 4] == 3000000001
	assert y[1, 3] == 16777216 and y[1, 5] == numpy.float32(0.1)
	assert y[2, 7] == 4294967297 and y[3, 8] == 0.1
	assert reader.read('chr1', [3], 1, tracks='counts')[0, 0] == 16777217
	assert reader.stats['max'].tolist() == [3000000001, 16777216, 4294967297,
		0.1]
	found = reader.read('chr1', [0], 64, sparse=True)
	assert found.values.dtype == numpy.float64 and found.values[0] == 16777217
	entries = reader.read_entries()
	assert entries.values.dtype == numpy.float64 and 3000000001 in \
		entries.values

	# A float32 track with a fraction and a uint32 track in one chunk, with
	# nothing above 2**24 and no float64 value, stays float32.
	values[0, 0, 3:5] = 100
	values[0, 2, 7] = 0
	values[0, 3, 8] = 0
	write_figwig(path, {'chr1': 64}, tracks, 'chr1', [0], values, groups=4,
		tile=64)
	kinds, _, _, _, _ = FigWigReader(path)._group_index(0)
	assert (kinds[0] >> 3) & 15 == 6

	with pytest.raises(ValueError, match="beyond float32's range"):
		write_figwig(path, {'chr1': 64}, ['a'], 'chr1', [0], numpy.full((1, 1,
			64), 1e39), tile=64)
	write_figwig(path, {'chr1': 64}, [{'name': 'a', 'dtype': 'float64'}],
		'chr1', [0], numpy.full((1, 1, 64), 1e39), tile=64)
	assert FigWigReader(path).read('chr1', [0], 1)[0, 0] == 1e39

	# A value too small for float32 is 0, and not counted as nonzero.
	write_figwig(path, {'chr1': 64}, ['a'], 'chr1', [0], numpy.full((1, 1,
		64), 1e-50), tile=64)
	assert FigWigReader(path).stats['nonzero'][0] == 0


def test_negative_zero_reads_as_zero(tmp_path):
	path = str(tmp_path / 'z.fw')
	values = numpy.zeros((1, 1, 128))
	values[0, 0, :64] = -0.0
	values[0, 0, 64:] = numpy.arange(64) * 0.5
	values[0, 0, 70] = -0.0
	write_figwig(path, {'chr1': 128}, ['a'], 'chr1', [0], values, tile=64)
	y = FigWigReader(path).read('chr1', [0], 128)[0, 0]
	assert not numpy.signbit(y).any()


def test_runs_chunks_hold_binned_signal(tmp_path):
	"""Intervals of one value over many bases are stored as runs, read
	back exactly in windows and as entries, and take far less than a
	dense chunk."""

	path = str(tmp_path / 'r.fw')
	rng = numpy.random.default_rng(3)
	length = 50000
	starts = numpy.arange(0, length, 5000)
	ends = numpy.minimum(starts + 5000, length)
	values = rng.normal(size=(len(starts), 2)).astype(numpy.float32)
	values[3, 0] = 0
	with FigWigWriter(path, {'chr1': length}, ['a', 'b'], tile=4096) as writer:
		writer.write('chr1', starts, values, ends=ends)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	assert set((kinds & 7).tolist()) == {4} and (raws < 100).all()
	assert os.path.getsize(path) < 4000

	dense = numpy.repeat(values.T, 5000, axis=1)[:, :length]
	numpy.testing.assert_array_equal(reader.read('chr1', [0], length)[0],
		dense)
	windows = rng.integers(0, length, 300)
	y = reader.read('chr1', windows, 777, dtype='float32')
	for j, start in enumerate(windows):
		piece = dense[:, start:start + 777]
		numpy.testing.assert_array_equal(y[j, :, :piece.shape[1]], piece)
		assert numpy.isnan(y[j, :, piece.shape[1]:]).all()
	found = reader.read('chr1', windows, 777, sparse=True)
	assert_identical(sparse_to_dense(found, 'float32'), numpy.nan_to_num(y))
	entries = reader.read_entries()
	assert len(entries.values) == int((dense != 0).sum())
	y = reader.read('chr1', windows, 777, labels=[0, 0])
	numpy.testing.assert_allclose(numpy.nan_to_num(y[:, 0]), numpy.nan_to_num(
		reader.read('chr1', windows, 777, dtype='float64').sum(axis=1)),
		rtol=1e-6)


def test_small_chunks_are_stored_raw(tmp_path):
	"""A chunk that deflate would grow is stored as it is, which the kind
	byte marks, and the file is smaller than with every chunk deflated."""

	path = str(tmp_path / 's.fw')
	values = numpy.zeros((1, 1, 64 * 40))
	values[0, 0, ::64] = 1
	values[0, 0, 1::64] = 2
	write_figwig(path, {'chr1': 64 * 40}, ['a'], 'chr1', [0], values, tile=64)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	stored = (kinds & 128) > 0
	assert stored.all() and (sizes == raws).all()
	numpy.testing.assert_array_equal(reader.read('chr1', [0], 64 * 40)[0, 0],
		values[0, 0])
	level0 = str(tmp_path / 'l0.fw')
	write_figwig(level0, {'chr1': 64 * 40}, ['a'], 'chr1', [0], values, tile=64,
		level=0)
	# The chunks take the same bytes either way; the index's kind bytes
	# differ, which deflate may put in a byte or two.
	assert abs(os.path.getsize(path) - os.path.getsize(level0)) <= 8


def test_matrix_chunks_in_compressed_files(tmp_path):
	"""With thousands of tracks of which a few have a value in a tile, a
	compressed file stores the tile as a matrix chunk, whose size follows
	the values rather than the tracks."""

	n_tracks = 3000
	path = str(tmp_path / 'm.fw')
	names = ['c{}'.format(i) for i in range(n_tracks)]
	rng = numpy.random.default_rng(5)
	positions = rng.choice(5000, 200, replace=False)
	cells = rng.integers(0, n_tracks, 200)
	with FigWigWriter(path, {'chr1': 5000}, names, tile=256, groups=n_tracks,
			level=1) as writer:
		writer.write_sparse('chr1', positions, cells, numpy.ones(200))
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, _ = reader._group_index(0)
	assert set((kinds[kinds > 0] & 7).tolist()) == {3}
	assert int(sizes.sum()) < 10000
	found = reader.read('chr1', [0], 5000, sparse=True)
	assert sorted(zip(found.channels.tolist(), found.offsets.tolist())) == \
		sorted(zip(cells.tolist(), positions.tolist()))
	y = reader.read('chr1', [0], 5000, labels=numpy.zeros(n_tracks, dtype=int))
	assert y[0, 0].sum() == 200


def test_bins_sum_each_window(fw, ref, scratch_mode):
	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(11)
	chroms, starts = random_windows(rng, 60, 256)
	dense = numpy.nan_to_num(reader.read(chroms, starts, 256, dtype='float64'))
	for bins in (1, 32, 256):
		y = reader.read(chroms, starts, 256, bins=bins)
		assert y.shape == (60, 5, 256 // bins) and y.dtype == numpy.float64
		numpy.testing.assert_allclose(y, dense.reshape(60, 5, -1, bins).sum(-1),
			rtol=1e-5)
	y = reader.read(chroms, starts, 256, bins=64, tracks='atac_plus')
	assert y.shape == (60, 4)
	numpy.testing.assert_allclose(y, dense[:, 0].reshape(60, -1, 64).sum(-1))
	y = reader.read(chroms, starts, 256, bins=64, labels=[0, 0, -1, 1, 1],
		dtype='float64')
	expected = numpy.stack([dense[:, :2].sum(1), dense[:, 3:].sum(1)], 1)
	numpy.testing.assert_allclose(y, expected.reshape(60, 2, -1, 64).sum(-1))
	y = reader.read(chroms, starts, 256, bins=256, tracks=['atac_plus',
		'atac_minus'], dtype='int64')
	numpy.testing.assert_array_equal(y[:, :, 0], dense[:, :2].sum(-1))
	with pytest.raises(ValueError, match="divisor of the width"):
		reader.read(chroms, starts, 256, bins=100)
	with pytest.raises(ValueError, match="divisor of the width"):
		reader.read(chroms, starts, 256, bins=0)
	with pytest.raises(TypeError, match="bins must be an integer"):
		reader.read(chroms, starts, 256, bins=2.0)
	with pytest.raises(ValueError, match="sparse cannot be given"):
		reader.read(chroms, starts, 256, bins=2, sparse=True)
	y = reader.read(chroms, starts, 256, bins=64, n_jobs=1)
	numpy.testing.assert_allclose(y, dense.reshape(60, 5, -1, 64).sum(-1),
		rtol=1e-5)


def test_bins_that_straddle_tiles_on_threads(fw, ref, read_batching,
	monkeypatch):
	"""A bin that straddles a tile boundary is filled from two tiles, so a
	binned read's batches are not cut inside a window, and the threads
	give the one-thread result without a copy of the output per thread;
	a window longer than a batch may grow is cut, and the read then sums
	into a copy per thread."""

	reader = FigWigReader(fw)
	seen = []
	run = reader._run

	def spy(tasks, n_threads, summed=None, copies=False):
		seen.append(copies)
		return run(tasks, n_threads, summed, copies)

	monkeypatch.setattr(reader, '_run', spy)
	width = 4992
	dense = expected(ref, numpy.array(['chr1']), numpy.array([1]), width,
		list(range(5)), numpy.float64)
	for bins in (width, 1664, 96, 3):
		for _ in range(3):
			y = reader.read('chr1', [1], width, bins=bins, dtype='float64',
				n_jobs=4)
			numpy.testing.assert_array_equal(y, dense.reshape(1, 5, -1, bins).sum(
				-1))
	# One window of 78 tiles: cut, and summed into copies, under batches
	# of one or three chunks; whole, and summed straight, under the default.
	assert seen and (all(seen) if read_batching[0] < 78 else not any(seen))

	seen.clear()
	reader.read('chr1', [1, 3], width, labels=[0, 0, 1, 1, 1], dtype='float64',
		n_jobs=4)
	assert seen == [False]
	# Windows of 300 bases that straddle many task cuts under small batches.
	rng = numpy.random.default_rng(18)
	chroms, starts = random_windows(rng, 200, 300)
	inside = starts + 300 <= numpy.array([CHROM_SIZES[c] for c in chroms])
	chroms, starts = chroms[inside], starts[inside]
	dense = expected(ref, chroms, starts, 300, list(range(5)), numpy.float64)
	seen.clear()
	for _ in range(3):
		y = reader.read(chroms, starts, 300, bins=100, dtype='float64', n_jobs=4)
		numpy.testing.assert_array_equal(y, dense.reshape(len(starts), 5, 3,
			100).sum(-1))
	if read_batching[0] >= 10:
		assert seen == [False, False, False]


@pytest.fixture(params=['scratch', 'no_scratch'])
def scratch_mode(request, monkeypatch):
	"""Binned reads decode a chunk into a scratch tile when many pairs
	fall on it and it fits _SCRATCH_BYTES, and bin each pair's bases
	straight into its row otherwise: here with the scratch tile as usual
	and with none, as for a read of thousands of tracks. (Chunks of fewer
	than _SCRATCH_PAIRS pairs take the direct path either way.)"""

	if request.param == 'no_scratch':
		monkeypatch.setattr(figwig.figwig, '_SCRATCH_BYTES', 0)
	return request.param


@pytest.mark.parametrize('n_jobs', [1, 4])
def test_sums_over_intervals_of_any_length(fw, track_fw, ref, read_batching,
	scratch_mode, n_jobs):
	"""sums takes intervals that differ in length and gives each track's
	total over each, in position and in track order, as the dense windows
	sum to; an empty interval sums to 0, and one past a chromosome's end
	counts the bases past it as 0."""

	rng = numpy.random.default_rng(14)
	n = 60
	names = numpy.array(list(CHROM_SIZES))
	chroms = names[rng.integers(0, 3, n)]
	lengths = numpy.array([CHROM_SIZES[c] for c in chroms])
	starts = (rng.random(n) * lengths).astype(numpy.int64)
	ends = starts + rng.integers(0, 700, n)
	ends[:3] = starts[:3]
	ends[3] = CHROM_SIZES[chroms[3]] + 50
	expected_sums = numpy.zeros((n, 5))
	for i in range(n):
		width = int(min(ends[i], CHROM_SIZES[chroms[i]]) - starts[i])
		if width > 0:
			expected_sums[i] = expected(ref, chroms[i:i + 1], starts[i:i + 1],
				width, list(range(5)), numpy.float64)[0].sum(-1)
	for path in (fw, track_fw):
		reader = FigWigReader(path)
		y = reader.sums(chroms, starts, ends, dtype='float64', n_jobs=n_jobs)
		assert y.shape == (n, 5)
		numpy.testing.assert_array_equal(y, expected_sums)
		# Sums of an integer track come back float64, which holds them exactly.
		y = reader.sums(chroms, starts, ends, tracks='atac_plus', n_jobs=n_jobs)
		assert y.shape == (n,) and y.dtype == numpy.float64
		numpy.testing.assert_array_equal(y, expected_sums[:, 0])
		# A float32 output accumulates the tiles' partial sums in float32.
		y = reader.sums(chroms, starts, ends, tracks=[2, 0], dtype='float32',
			n_jobs=n_jobs)
		assert y.dtype == numpy.float32
		numpy.testing.assert_allclose(y, expected_sums[:, [2, 0]], rtol=1e-5,
			atol=1e-2)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('n_jobs', [1, 4])
def test_sums_of_integer_tracks_over_whole_tiles(tmp_path, order, n_jobs):
	"""Sums of integer tracks over intervals that cover whole tiles take
	those tiles from the tile sums: equal to the dense sums whatever the
	output type, with a tile whose sum is 2**24 or more (rounded in its
	float32 tile sum) decoded instead, intervals past a chromosome's end
	counted to it, and a float track among the tracks read as before."""

	rng = numpy.random.default_rng(31)
	sizes = {'chrA': 4000, 'chrB': 1500}
	tracks = [{'name': 'depth'}, {'name': 'signed'}, {'name': 'big'},
		{'name': 'signal', 'dtype': 'float32'}]
	ref = {}
	for chrom, length in sizes.items():
		values = numpy.zeros((4, length))
		values[0] = rng.integers(0, 60, length)
		values[1] = rng.integers(-500, 500, length)
		values[2, ::7] = rng.integers(0, 200, len(values[2, ::7]))
		values[3] = rng.normal(0, 1, length).astype(numpy.float32)
		ref[chrom] = values
	ref['chrA'][2, 640:704] = 300000
	ref['chrA'][2, 640] += 1
	path = str(tmp_path / 'depth.fw')
	with FigWigWriter(path, sizes, tracks, tile=TILE, groups=[['depth',
			'signed'], ['big'], ['signal']], order=order) as writer:
		for chrom, length in sizes.items():
			writer.write(chrom, [0], ref[chrom][None])
	reader = FigWigReader(path)
	assert reader.tile_sums('big', 'chrA')[10] != ref['chrA'][2, 640:704].sum()

	n = 80
	chroms = numpy.array(list(sizes))[rng.integers(0, 2, n)]
	chroms[:4] = 'chrA'
	lengths = numpy.array([sizes[c] for c in chroms])
	starts = (rng.random(n) * lengths).astype(numpy.int64)
	ends = starts + rng.integers(0, 2000, n)
	starts[:4], ends[:4] = [0, 64, 600, 10], [4000, 128, 720, 10]
	ends[4] = lengths[4] + 30
	clipped = numpy.minimum(ends, lengths)
	dense = numpy.array([ref[c][:, s:e].sum(-1) for c, s, e in zip(chroms,
		starts, clipped)])
	assert ((ends // TILE) - (-(-starts // TILE)) > 2).sum() > 20

	for dtype in ('float64', 'float32', 'int64', None):
		y = reader.sums(chroms, starts, ends, tracks=['depth', 'signed', 'big'],
			dtype=dtype, n_jobs=n_jobs)
		assert_identical(y, dense[:, :3].astype(y.dtype))
	assert_identical(reader.sums(chroms, starts, ends, tracks='big', n_jobs=
		n_jobs, nan='skip'), dense[:, 2])
	y = reader.sums(chroms, starts, ends, dtype='float64', n_jobs=n_jobs)
	assert_identical(y[:, :3], dense[:, :3])
	numpy.testing.assert_allclose(y[:, 3], dense[:, 3], rtol=1e-6, atol=1e-4)
	with pytest.raises(ValueError, match="outside what int16 holds"):
		reader.sums(chroms, starts, ends, tracks='depth', dtype='int16')


@pytest.mark.parametrize('n_jobs', [1, 4])
def test_nan_modes_of_sums(fw, track_fw, ref, scratch_mode, n_jobs):
	"""nan='skip' leaves NaN bases out of a sum, 'count' gives the bases
	that are not NaN, and the default makes a sum with a NaN base NaN; in
	both orders, through sums and through bins."""

	rng = numpy.random.default_rng(16)
	n = 40
	names = numpy.array(list(CHROM_SIZES))
	chroms = names[rng.integers(0, 3, n)]
	lengths = numpy.array([CHROM_SIZES[c] for c in chroms])
	starts = (rng.random(n) * lengths).astype(numpy.int64)
	ends = numpy.minimum(starts + rng.integers(1, 600, n), lengths)
	dense = [expected(ref, chroms[i:i + 1], starts[i:i + 1], int(ends[i] -
		starts[i]), list(range(5)), numpy.float64)[0] for i in range(n)]
	skipped = numpy.array([numpy.nansum(d, axis=-1) for d in dense])
	valid = numpy.array([(~numpy.isnan(d)).sum(-1) for d in dense])
	plain = numpy.array([d.sum(-1) for d in dense])
	assert numpy.isnan(plain).any() and (valid < (ends - starts)[:, None]).any()
	for path in (fw, track_fw):
		reader = FigWigReader(path)
		numpy.testing.assert_array_equal(reader.sums(chroms, starts, ends,
			dtype='float64', n_jobs=n_jobs), plain)
		numpy.testing.assert_array_equal(reader.sums(chroms, starts, ends,
			dtype='float64', n_jobs=n_jobs, nan='skip'), skipped)
		numpy.testing.assert_array_equal(reader.sums(chroms, starts, ends,
			dtype='float64', n_jobs=n_jobs, nan='count'), valid)
		y = reader.read(chroms, starts, 300, bins=100, dtype='float64',
			n_jobs=n_jobs, nan='count')
		window = expected(ref, chroms, starts, 300, list(range(5)), numpy.float64)
		inside = (starts[:, None] + numpy.arange(300)[None]) < lengths[:, None]
		counted = (~numpy.isnan(window) & inside[:, None, :]).reshape(n, 5, 3,
			100).sum(-1)
		numpy.testing.assert_array_equal(y, counted)
		with pytest.raises(ValueError, match="nan must be"):
			reader.sums(chroms, starts, ends, nan='ignore')
		with pytest.raises(ValueError, match="give bins too"):
			reader.read(chroms, starts, 300, nan='skip')


def test_sums_into_an_integer_type_are_checked(fw):
	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="outside what uint8 holds"):
		reader.read('chr1', [0], 5000, tracks=['atac_plus', 'atac_minus'],
			labels=[0, 0], dtype='uint8')
	with pytest.raises(ValueError, match="outside what int16 holds"):
		reader.read('chr1', [0], 5000, tracks='atac_plus', bins=5000,
			dtype='int16')
	y = reader.read('chr1', [0], 5000, tracks='atac_plus', bins=5000,
		dtype='int64')
	assert y[0, 0] == reader.stats['sum'][0] - reader.read('chr2', [0], 3001,
		tracks='atac_plus', dtype='int64').sum() - reader.read('chrM', [0], 70,
		tracks='atac_plus', dtype='int64').sum()


def test_many_windows_in_one_tile(fw, ref):
	"""Windows packed into one tile are decoded from a scratch tile, on
	every thread, and read the same values."""

	reader = FigWigReader(fw)
	starts = numpy.concatenate([numpy.full(3000, 128), numpy.arange(100, 180)])
	y = reader.read('chr1', starts, 20, n_jobs=4)
	assert_identical(y, expected(ref, ['chr1'] * len(starts), starts, 20,
		list(range(5)), y.dtype))
	y = reader.read('chr1', starts, 20, labels=[0, 1, 1, 0, 0], n_jobs=4)
	dense = reader.read('chr1', starts, 20, dtype='float64')
	numpy.testing.assert_array_equal(y[:, 0], dense[:, [0, 3, 4]].sum(1))
	assert_identical(y[:, 1], (dense[:, 1] + dense[:, 2]).astype(y.dtype))


def test_write_sparse_that_raises_writes_nothing(tmp_path):
	"""A write_sparse call refused for a tile that write left open leaves
	the writer as it was, so the tile can still be finished by write."""

	path = str(tmp_path / 'o.fw')
	with FigWigWriter(path, {'chr1': 1000}, ['a', 'b'], groups=1, tile=64) \
			as writer:
		writer.write('chr1', [0], numpy.full((1, 2, 30), 2))
		with pytest.raises(ValueError, match="was begun by write"):
			writer.write_sparse('chr1', [40, 200], ['a', 'b'], [9, 9])
		writer.write('chr1', [30], numpy.full((1, 2, 34), 3))
		writer.write_sparse('chr1', [200], 'b', [9])
	y = FigWigReader(path).read('chr1', [0], 1000)[0]
	assert y[0, :30].tolist() == [2] * 30 and y[0, 30:64].tolist() == [3] * 34
	assert y[1, 200] == 9 and y[:, 64:200].sum() == 0 and y[:, 201:].sum() == 0


def test_failed_writer_leaves_the_path_as_it_was(tmp_path):
	path = str(tmp_path / 'p.fw')
	write_figwig(path, {'chr1': 100}, ['a'], 'chr1', [0], numpy.ones((1, 1,
		100)), tile=16)
	before = pathlib.Path(path).read_bytes()
	with pytest.raises(ValueError):
		with FigWigWriter(path, {'chr1': 100}, ['a'], tile=16) as writer:
			writer.write('chr1', [0], numpy.ones((1, 1, 10)))
			writer.write('chr1', [5], numpy.ones((1, 1, 10)))
	with open(path, 'rb') as handle:
		assert handle.read() == before
	assert not any(name.endswith('.partial') for name in os.listdir(tmp_path))

	# A file can be written over itself: the reader holds the old inode
	# until the writer is done.
	reader = FigWigReader(path)
	with FigWigWriter(path, {'chr1': 100}, ['a'], tile=16) as writer:
		writer.write('chr1', [0], reader.read('chr1', [0], 100) * 2)
	assert FigWigReader(path).read('chr1', [0], 100).sum() == 200
	with pytest.raises(ValueError, match="replaced or rewritten"):
		reader.read('chr1', [0], 100)


def test_unclosed_writer_warns(tmp_path):
	import gc
	path = str(tmp_path / 'u.fw')
	writer = FigWigWriter(path, {'chr1': 100}, ['a'], tile=16)
	writer.write('chr1', [0], numpy.ones((1, 1, 10)))
	with pytest.warns(ResourceWarning, match="never closed"):
		del writer
		gc.collect()
	assert not os.path.exists(path)
	assert not any(name.endswith('.partial') for name in os.listdir(tmp_path))


def test_reader_keeps_to_the_file_it_opened(tmp_path):
	path = str(tmp_path / 'c.fw')
	write_figwig(path, {'chr1': 100}, ['a'], 'chr1', [0], numpy.ones((1, 1,
		100)), tile=16)
	reader = FigWigReader(path)
	copy = pickle.loads(pickle.dumps(reader))
	write_figwig(path, {'chr1': 100}, ['a'], 'chr1', [0], numpy.full((1, 1,
		100), 2), tile=16, level=0)
	for r in (reader, copy):
		with pytest.raises(ValueError, match="replaced or rewritten"):
			r.read('chr1', [0], 100)
	os.remove(path)
	with pytest.raises(ValueError, match="cannot be read"):
		reader.read('chr1', [0], 100)

	# An absolute path survives a change of directory.
	write_figwig(path, {'chr1': 100}, ['a'], 'chr1', [0], numpy.ones((1, 1,
		100)), tile=16)
	cwd = os.getcwd()
	os.chdir(tmp_path)
	try:
		reader = FigWigReader('c.fw')
		os.chdir(cwd)
		assert reader.path == os.path.abspath(path)
		assert reader.read('chr1', [0], 100).sum() == 100
	finally:
		os.chdir(cwd)


def test_crafted_counts_raise_value_errors(tmp_path, fw):
	"""A count in the header or the index that the file could not hold
	raises a ValueError before any memory is asked for."""

	with open(fw, 'rb') as handle:
		data = bytearray(handle.read())
	header = numpy.frombuffer(bytes(data[:128]), dtype=figwig.figwig._HEADER)
	index = int(header['index'][0])
	for name, mutate in (('n_runs', lambda d: d.__setitem__(slice(index + 24,
			index + 28), (2 ** 32 - 1).to_bytes(4, 'little'))), ('chrom_length',
			lambda d: d.__setitem__(slice(int(header['chroms'][0]) + 6, int(
			header['chroms'][0]) + 14), (2 ** 63).to_bytes(8, 'little')))):
		copy = bytearray(data)
		mutate(copy)
		path = str(tmp_path / (name + '.fw'))
		with open(path, 'wb') as handle:
			handle.write(bytes(copy))
		with pytest.raises(ValueError):
			FigWigReader(path).read('chr1', [0], 100)

	copy = bytearray(data)
	copy[4:6] = (2).to_bytes(2, 'little')
	path = str(tmp_path / 'v2.fw')
	with open(path, 'wb') as handle:
		handle.write(bytes(copy))
	with pytest.raises(ValueError, match="version 2 of the format.*newer figwig"):
		FigWigReader(path)


def test_track_order_rejects_overlap_across_calls(tmp_path):
	path = str(tmp_path / 't.fw')
	with FigWigWriter(path, {'chr1': 1000}, ['a'], tile=64, order='tracks') \
			as writer:
		values = numpy.zeros((1, 1, 100))
		values[0, 0, 10] = 1
		writer.write('chr1', [0], values)
		with pytest.raises(ValueError, match="before the end of what was"):
			writer.write('chr1', [50], numpy.ones((1, 1, 100)))
		writer.write('chr1', [100], numpy.ones((1, 1, 100)))


def test_index_of_empty_groups_is_small(tmp_path):
	"""A group's index is deflated and holds only the tiles with values,
	so a file of many empty groups on a long genome stays small."""

	path = str(tmp_path / 'i.fw')
	names = ['t{}'.format(i) for i in range(64)]
	with FigWigWriter(path, {'chr1': 2 ** 28}, names, groups=1, tile=4096) \
			as writer:
		writer.write('chr1', [2 ** 27], numpy.ones((1, 64, 10)))
	assert os.path.getsize(path) < 64 * 400
	reader = FigWigReader(path)
	assert reader.read('chr1', [2 ** 27 - 2], 14).sum() == 640
	kinds, sizes, raws, offsets, _ = reader._group_index(5)
	assert sizes.dtype == numpy.uint32 and (kinds > 0).sum() == 1
	copy = pickle.loads(pickle.dumps(reader))
	assert all(index is None for index in copy._index)


def test_indexes_load_on_threads_once_one_is_large(tmp_path, monkeypatch):
	"""Group indexes load on this thread while each spans fewer than
	_INDEX_POOL_TILES tiles, and the rest on up to n_threads and 8 threads
	from the first that spans more; a group whose index cannot be read
	raises either way."""

	path = str(tmp_path / 'i.fw')
	names = ['t{}'.format(i) for i in range(40)]
	with FigWigWriter(path, {'chr1': 2 ** 24}, names, groups=1, tile=256) \
			as writer:
		writer.write('chr1', [2 ** 20], numpy.arange(400).reshape(1, 40, 10))

	asked = []
	pool_for = FigWigReader._pool_for
	monkeypatch.setattr(FigWigReader, '_pool_for', lambda self, n: asked.append(
		n) or pool_for(self, n))
	for threshold, groups, n_threads, expected in ((1 << 17, 40, 32, []), (1, 40,
			32, [8]), (1, 40, 4, [4]), (1, 3, 32, [2]), (1, 2, 32, []), (1, 40, 1,
			[])):
		monkeypatch.setattr(figwig.figwig, '_INDEX_POOL_TILES', threshold)
		reader = FigWigReader(path)
		asked.clear()
		reader._load_indexes(list(range(groups)), n_threads)
		assert asked == expected
		assert all(index is not None for index in reader._index[:groups])
		assert all(index is None for index in reader._index[groups:])
		assert reader.read('chr1', [2 ** 20], 10, n_jobs=8).sum() == \
			400 * 399 // 2

	reader = FigWigReader(path)
	with open(path, 'rb') as handle:
		data = bytearray(handle.read())
	data[int(reader._directory[17]) + 8] ^= 0xFF
	bad = str(tmp_path / 'bad.fw')
	with open(bad, 'wb') as handle:
		handle.write(data)
	for threshold in (1, 1 << 17):
		monkeypatch.setattr(figwig.figwig, '_INDEX_POOL_TILES', threshold)
		for n_jobs in (1, 32):
			with pytest.raises(ValueError, match="checksum"):
				FigWigReader(bad).read('chr1', [2 ** 20], 10, n_jobs=n_jobs)


def test_index_loads_on_threads_raise_the_first_failure(tmp_path, monkeypatch):
	"""Of several groups whose indexes fail to load on threads, the first in
	order raises, as on one thread, whichever thread reaches it last."""

	path = str(tmp_path / 'i.fw')
	with FigWigWriter(path, {'chr1': 2 ** 20}, ['t{}'.format(i) for i in range(
			5)], groups=1, tile=256) as writer:
		writer.write('chr1', [2 ** 19], numpy.ones((1, 5, 10)))

	read_group_index = FigWigReader._read_group_index

	def failing(self, g):
		if g == 2:
			time.sleep(0.3)
		if g in (2, 3):
			raise ValueError("group {} cannot be read".format(g))
		return read_group_index(self, g)

	monkeypatch.setattr(FigWigReader, '_read_group_index', failing)
	monkeypatch.setattr(figwig.figwig, '_INDEX_POOL_TILES', 1)
	with pytest.raises(ValueError, match="group 2 cannot"):
		FigWigReader(path)._load_indexes(list(range(5)), 2)


def test_index_loads_on_threads_stop_at_an_interrupt(tmp_path, monkeypatch):
	"""An interrupt while group indexes load on threads stops the threads
	taking more groups."""

	path = str(tmp_path / 'i.fw')
	with FigWigWriter(path, {'chr1': 2 ** 20}, ['t{}'.format(i) for i in range(
			40)], groups=1, tile=256) as writer:
		writer.write('chr1', [2 ** 19], numpy.ones((1, 40, 10)))

	read_group_index = FigWigReader._read_group_index
	loaded = []

	def slow(self, g):
		time.sleep(0.05)
		loaded.append(g)
		return read_group_index(self, g)

	reader = FigWigReader(path)
	pool = reader._pool_for(2)

	class Interrupting:
		def map(self, fn, items):
			[pool.submit(fn, item) for item in items]
			while len(loaded) < 5:
				time.sleep(0.01)
			raise KeyboardInterrupt

	monkeypatch.setattr(FigWigReader, '_read_group_index', slow)
	monkeypatch.setattr(FigWigReader, '_pool_for', lambda self, n: Interrupting())
	monkeypatch.setattr(figwig.figwig, '_INDEX_POOL_TILES', 1)
	with pytest.raises(KeyboardInterrupt):
		reader._load_indexes(list(range(40)), 2)
	pool.shutdown(wait=True)
	assert len(loaded) < 10, loaded


@pytest.mark.parametrize('sliced,room', [(256, 1 << 30), (1, 1 << 30), (10 **
	9, 1 << 30), (10 ** 9, 0), (10 ** 9, 2000)])
def test_runs_laid_out_at_once_as_one_at_a_time(monkeypatch, sliced, room):
	"""A group's runs of chunks are checked and laid out at once, in batches
	of whatever size, or a slice at a time when they are long, with the
	offsets and coverage of laying them out one at a time, and refused
	exactly when one at a time refuses one of them; with no room for the
	runs' own arrays they are left to be laid out one at a time."""

	monkeypatch.setattr(figwig.figwig, '_SLICED_RUN_TILES', sliced)

	rng = numpy.random.default_rng(3)
	limit = numpy.uint64(1 << 20)

	def one_at_a_time(runs, sizes, n):
		offsets = numpy.zeros(n, dtype=numpy.int64)
		covered = numpy.zeros(n, dtype=numpy.bool_)
		for run in runs:
			first, last = int(run['first']), int(run['last'])
			if first > last or last >= n or covered[first:last + 1].any() or \
					run['offset'] > limit or run['bytes'] > limit - run['offset']:
				return None
			chunk_sizes = sizes[first:last + 1].astype(numpy.int64)
			if int(chunk_sizes.sum()) != int(run['bytes']):
				return None
			covered[first:last + 1] = True
			offsets[first:last + 1] = int(run['offset']) + numpy.cumsum(
				chunk_sizes) - chunk_sizes
		return offsets, covered, (sizes[~covered] != 0).any()

	refused = strays = 0
	for trial in range(2000):
		n = int(rng.integers(1, 200))
		sizes = rng.integers(0, 50, n).astype(numpy.uint32)
		sizes[rng.random(n) < 0.5] = 0
		cuts = numpy.sort(rng.choice(n + 1, min(n + 1, int(rng.integers(1, 12))),
			replace=False))
		spans = [(int(a), int(b) - 1) for a, b in zip(cuts[:-1], cuts[1:])]
		spans = [span for span in spans if rng.random() < 0.8]
		rng.shuffle(spans)
		runs = numpy.zeros(len(spans), dtype=figwig.figwig._RUN)
		at = 64
		for j, (first, last) in enumerate(spans):
			runs[j] = (first, last, at, int(sizes[first:last + 1].sum()))
			at += int(runs[j]['bytes'])
		if len(runs) and trial % 2:
			j = int(rng.integers(len(runs)))
			fault = int(rng.integers(6))
			if fault == 0:
				runs[j]['bytes'] += 1
			elif fault == 1:
				runs[j]['last'] = n + int(rng.integers(3))
			elif fault == 2:
				runs[j]['first'] = runs[j]['last'] + 1
			elif fault == 3:
				runs[j]['offset'] = int(limit) + 1
			elif fault == 4:
				runs[j]['bytes'] = int(limit) - int(runs[j]['offset']) + 1
			elif len(runs) > 1:
				runs[j]['first'] = runs[(j + 1) % len(runs)]['last']

		expected = one_at_a_time(runs, sizes, n)
		total = int(sizes.sum(dtype=numpy.uint64))
		got = figwig.figwig._runs_offsets(runs, sizes, total, n, limit, 24 * len(
			runs) + room)
		if len(runs):
			assert figwig.figwig._runs_offsets(runs, sizes, total, n, limit, 24 *
				len(runs) - 1) is None
		assert (got is None) == (expected is None), trial
		if expected is None:
			refused += 1
		else:
			assert got[0].dtype == numpy.int64 and got[1].dtype == numpy.bool_
			assert numpy.array_equal(got[0], expected[0]), trial
			assert numpy.array_equal(got[1], expected[1]), trial
			assert got[2] == expected[2], trial
			strays += bool(expected[2])
	assert 300 < refused < 1000 and strays > 50


def test_same_stats_whatever_the_call_split(tmp_path):
	"""The sum of a float track is compensated, so splitting the values
	between calls differently gives the same statistics table."""

	rng = numpy.random.default_rng(8)
	values = rng.normal(size=(1, 1, 200000)).astype(numpy.float32) * 1000
	sums = []
	for width in (200000, 7000, 1000):
		path = str(tmp_path / '{}.fw'.format(width))
		starts = numpy.arange(0, 200000, width)
		pieces = numpy.full((len(starts), 1, width), numpy.nan)
		for j, start in enumerate(starts):
			piece = values[0, :, start:start + width]
			pieces[j, :, :piece.shape[1]] = piece
		with FigWigWriter(path, {'chr1': 200000}, ['a'], tile=4096) as writer:
			for j in range(len(starts)):
				writer.write('chr1', starts[j:j + 1], pieces[j:j + 1])
		sums.append(float(FigWigReader(path).stats['sum'][0]))
	assert sums[0] == sums[1] == sums[2]
	assert abs(sums[0] - float(values.astype(numpy.float64).sum())) < 1e-6


def test_encode_tiles_stops_before_a_tile_that_might_not_fit():
	"""The encoder returns the tiles it encoded when the next might not fit
	its buffer, and goes on from there in the next call."""

	tile = 16
	values = numpy.ones((1, 1, 64)) * 3
	buffer = numpy.zeros((1, tile))
	out = numpy.zeros(160, dtype=numpy.uint8)      # one tile at 8 bytes + 16
	bounds = numpy.zeros(5, dtype=numpy.int64)
	kinds = numpy.zeros(4, dtype=numpy.uint8)
	stats = numpy.zeros((1, 5))
	classes = numpy.zeros(1, dtype=numpy.int64)
	tiles, lo, hi = numpy.arange(4), numpy.zeros(4, dtype=numpy.int64), \
		numpy.ones(4, dtype=numpy.int64)
	n = _encode_tiles(tile, tiles, lo, hi, numpy.array([0]), numpy.array([64]),
		values, True, buffer, False, classes, True, False, out, bounds,
		kinds, stats, numpy.zeros((len(kinds), buffer.shape[0]), numpy.float32))
	assert n == 2 and (kinds[:n] > 0).all() and not buffer.any()
	m = _encode_tiles(tile, tiles[n:], lo[n:], hi[n:], numpy.array([0]),
		numpy.array([64]), values, True, buffer, False, classes, True,
		False, out, bounds, kinds, stats, numpy.zeros((len(kinds), buffer.shape[0]), numpy.float32))
	assert m == 2 and stats[0, 1] == 64


###
# Summaries, checksums, appending and merging


def test_tile_sums(either_fw, ref):
	"""Each track's sum over every tile comes from the file's summaries,
	without decoding a chunk, and matches the values."""

	reader = FigWigReader(either_fw)
	sums = reader.tile_sums()
	# A NaN in a tile makes its sum NaN, as it makes the track's sum.
	expected = []
	for chrom, length in CHROM_SIZES.items():
		padded = numpy.pad(ref[chrom], ((0, 0), (0, -length % TILE)))
		expected.append(numpy.nansum(padded.reshape(5, -1, TILE), axis=-1))
	expected = numpy.concatenate(expected, axis=1).astype(numpy.float32)
	assert sums.shape == expected.shape and sums.dtype == numpy.float32
	numpy.testing.assert_allclose(sums, expected, rtol=1e-6)
	assert not numpy.isnan(sums).any()
	numpy.testing.assert_allclose(reader.tile_sums('signal', 'chr2'),
		expected[2, 79:79 + 47], rtol=1e-6)
	numpy.testing.assert_allclose(reader.tile_sums(['empty', 'atac_plus'],
		['chrM', 'chr1']), numpy.concatenate([expected[[4, 0], 126:],
		expected[[4, 0], :79]], axis=1), rtol=1e-6)
	numpy.testing.assert_allclose(sums.sum(axis=1), reader.stats['sum'],
		rtol=1e-5)
	with pytest.raises(ValueError, match="not one of the file's chromosomes"):
		reader.tile_sums(chroms='chr9')


def _grouped_file(path, groups, values, zooms=2):
	"""chr1 of values.shape[1] bases at tile 64, its tracks named by `groups`
	in order and stored in those groups."""

	names = [name for group in groups for name in group]
	with FigWigWriter(path, {'chr1': values.shape[1]}, names, tile=64,
			groups=groups, zooms=zooms) as writer:
		writer.write('chr1', [0], values[None])
	return path


def test_groups_keep_their_summaries_past_the_file_cap(tmp_path, monkeypatch):
	"""Each group keeps its summary and zoom levels while its own tile sums
	fit the cap, however many tracks the file holds; a group past it keeps
	none."""

	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 800)
	values = numpy.random.default_rng(0).integers(0, 5, (6, 6400)).astype(float)
	path = _grouped_file(str(tmp_path / 'f.fw'), [['a'], ['b', 'c'], ['d', 'e',
		'f']], values)
	reader = FigWigReader(path)
	expected = values.reshape(6, 100, 64).sum(axis=2)
	numpy.testing.assert_array_equal(reader.tile_sums(tracks=['a', 'b', 'c']),
		expected[:3])
	numpy.testing.assert_array_equal(reader.tile_sums(tracks=['c', 'a'], level=1),
		expected[[2, 0]].reshape(2, 25, 4).sum(axis=2))
	assert reader.zooms == (4, 16)
	with pytest.raises(ValueError, match="keeps no summary"):
		reader.tile_sums(tracks='d')
	with pytest.raises(ValueError, match="keeps no zoom level 1"):
		reader.tile_sums(tracks='f', level=1)


def test_add_file_and_append_keep_each_groups_summary(tmp_path, monkeypatch):
	"""Merging and appending past the cap keep every summary the files had,
	and a file without summaries loses none of the others'."""

	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 800)
	rng = numpy.random.default_rng(1)
	values = rng.integers(0, 5, (5, 6400)).astype(float)
	expected = values.reshape(5, 100, 64).sum(axis=2)
	one = _grouped_file(str(tmp_path / 'one.fw'), [['a'], ['b']], values[:2])
	two = _grouped_file(str(tmp_path / 'two.fw'), [['c'], ['d']], values[2:4])
	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 0)
	bare = _grouped_file(str(tmp_path / 'bare.fw'), [['e']], values[4:])
	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 800)

	merged = str(tmp_path / 'merged.fw')
	with FigWigWriter(merged, {'chr1': 6400}, [], tile=64, zooms=2) as writer:
		for path in (one, two, bare):
			writer.add_file(path)
	reader = FigWigReader(merged)
	numpy.testing.assert_array_equal(reader.tile_sums(tracks=['a', 'b', 'c',
		'd']), expected[:4])
	numpy.testing.assert_array_equal(reader.tile_sums(tracks=['d', 'a'], level=2),
		numpy.add.reduceat(expected[[3, 0]], numpy.arange(0, 100, 16), axis=1))
	with pytest.raises(ValueError, match="keeps no summary"):
		reader.tile_sums(tracks='e')

	with FigWigWriter(one, None, ['late'], append=True) as writer:
		writer.write('chr1', [0], values[None, 2:3])
	numpy.testing.assert_array_equal(FigWigReader(one).tile_sums(), expected[[0,
		1, 2]])


def test_summaries_deflated_on_threads_are_the_bytes_of_one(tmp_path):
	"""The groups' records, with their summaries and zoom levels, deflated in
	parts on the pool at close, are the bytes one thread writes, for one
	track per group in track order and for groups of four in position
	order."""

	rng = numpy.random.default_rng(3)
	values = (rng.integers(1, 4, (40, 6400)) * (rng.random((40, 6400)) < 0.05)
		).astype(float)
	names = ['t{}'.format(i) for i in range(40)]
	for order, groups in (('tracks', None), ('positions', 4)):
		contents = set()
		for n_jobs in (1, 3, 8):
			path = tmp_path / '{}_{}.fw'.format(order, n_jobs)
			with FigWigWriter(path, {'chr1': 6400}, names, tile=64, groups=groups,
					order=order, zooms=2, n_jobs=n_jobs) as writer:
				writer.write('chr1', [0], values[None])
			contents.add(path.read_bytes())
		assert len(contents) == 1, order
		assert len(FigWigReader(path).zooms) == 2


def test_tile_sums_inflate_each_summary_once(tmp_path, monkeypatch):
	"""A group's tile sums are read from the file once and then kept, the
	least recently read dropped past the cache's bytes; what a call returns
	is its own array, and a pickled reader starts with none kept."""

	values = numpy.random.default_rng(2).integers(0, 5, (3, 6400)).astype(float)
	path = _grouped_file(str(tmp_path / 'f.fw'), [['a'], ['b'], ['c']], values)
	expected = values.reshape(3, 100, 64).sum(axis=2)
	reads = []
	pread = figwig.figwig._pread

	def counted(fd, n, offset):
		reads.append(n)
		return pread(fd, n, offset)

	monkeypatch.setattr(figwig.figwig, '_pread', counted)
	reader = FigWigReader(path)
	first = reader.tile_sums(tracks=['a', 'b'])
	n = len(reads)
	assert n > 0
	first[:] = -1
	numpy.testing.assert_array_equal(reader.tile_sums(tracks=['b', 'a']),
		expected[[1, 0]])
	# Only the check that the file is the one opened reads it again.
	header = figwig.figwig._HEADER.itemsize
	assert set(reads[n:]) == {header}
	assert {t.dtype for t, _ in reader._sums_cache.values()} == {numpy.dtype(
		numpy.uint32)}

	again = pickle.loads(pickle.dumps(reader))
	numpy.testing.assert_array_equal(again.tile_sums(tracks='a'), expected[0])
	assert len(again._sums_cache) == 1

	one = sum(t.nbytes + v.nbytes for t, v in reader._sums_cache.values()) // 2
	monkeypatch.setattr(figwig.figwig, '_SUMMARY_CACHE_BYTES', one)
	small = FigWigReader(path)
	for track in ('a', 'b', 'a'):
		before = len(reads)
		numpy.testing.assert_array_equal(small.tile_sums(tracks=track), expected[
			ord(track) - ord('a')])
		assert set(reads[before:]) - {header}
	assert list(small._sums_cache) == [0]


def test_zooms_come_from_the_first_group_with_a_summary(tmp_path, monkeypatch):
	"""A file whose first group keeps no summary still reports, and merges
	with, the zoom levels its other groups keep."""

	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 800)
	values = numpy.random.default_rng(3).integers(0, 5, (4, 6400)).astype(float)
	path = _grouped_file(str(tmp_path / 'f.fw'), [['x', 'y', 'z'], ['a']],
		values)
	reader = FigWigReader(path)
	assert reader._first_summary_group() == 1 and reader.zooms == (4, 16)
	numpy.testing.assert_array_equal(reader.tile_sums(tracks='a', level=1),
		values[3].reshape(25, 256).sum(axis=1))

	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 0)
	bare = _grouped_file(str(tmp_path / 'bare.fw'), [['e']], values[:1])
	monkeypatch.setattr(figwig.figwig, '_SUMMARY_BYTES', 800)
	assert FigWigReader(bare).zooms == ()
	merged = str(tmp_path / 'merged.fw')
	from figwig.merge import _merge
	_merge([bare, path], merged)
	both = FigWigReader(merged)
	assert both.zooms == (4, 16)
	numpy.testing.assert_array_equal(both.tile_sums(tracks='a', level=2),
		numpy.add.reduceat(values[3].reshape(100, 64).sum(axis=1), numpy.arange(
		0, 100, 16)))


def test_verify_checks_every_chunk(tmp_path):
	"""A flipped byte in an uncompressed chunk passes an ordinary read and
	fails one with verify=True; a compressed chunk fails either way."""

	for level in (0, 6):
		path = str(tmp_path / 'v{}.fw'.format(level))
		values = numpy.arange(2000.0)[None, None]
		write_figwig(path, {'chr1': 2000}, ['a'], 'chr1', [0], values, tile=256,
			level=level)
		with open(path, 'rb') as handle:
			data = bytearray(handle.read())
		data[300] ^= 0x40
		with open(path, 'wb') as handle:
			handle.write(bytes(data))
		with pytest.raises(ValueError, match="checksum|corrupt"):
			FigWigReader(path, verify=True).read('chr1', [0], 2000)
		if level == 0:
			y = FigWigReader(path).read('chr1', [0], 2000)
			assert not numpy.array_equal(y[0, 0], values[0, 0])
	reader = FigWigReader(path, verify=True)
	assert reader.verify
	copy = pickle.loads(pickle.dumps(reader))
	assert copy.verify


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_sums_with_verify_read_the_chunks_of_whole_tiles(tmp_path, order):
	"""A sum of an integer track over whole tiles comes from the tile sums,
	which do not read the chunks; with verify=True it reads and checks them,
	so a flipped byte in an uncompressed chunk under it raises."""

	path = str(tmp_path / 'v.fw')
	values = (numpy.arange(2000) % 50 + 1).astype(numpy.float64)[None, None]
	write_figwig(path, {'chr1': 2000}, [{'name': 'a', 'dtype': 'uint16'}],
		'chr1', [0], values, tile=256, level=0, order=order)
	total = float(values.sum())
	assert FigWigReader(path, verify=True).sums('chr1', [0], [2000]).item() == \
		total
	with open(path, 'rb') as handle:
		data = bytearray(handle.read())
	data[300] ^= 0x40
	with open(path, 'wb') as handle:
		handle.write(bytes(data))
	with pytest.raises(ValueError, match="checksum|corrupt"):
		FigWigReader(path, verify=True).sums('chr1', [0], [2000])
	if order == 'positions':
		assert FigWigReader(path).sums('chr1', [0], [2000]).item() == total


def test_append_adds_tracks_to_a_file(tmp_path, ref):
	"""append=True starts from the file's tracks, whose chunks are copied,
	and adds the new ones after them; the old tracks cannot be written."""

	path = str(tmp_path / 'grow.fw')
	write_reference(path, ref, tile=TILE)
	before = FigWigReader(path)
	old_sums = before.tile_sums()
	with FigWigWriter(path, None, [{'name': 'more', 'assay': 'new'}],
			append=True, n_jobs=2) as writer:
		assert [t['name'] for t in writer.tracks][:5] == [t['name'] for t in
			TRACKS]
		with pytest.raises(ValueError, match="came from another file"):
			writer.write('chr1', [0], numpy.ones((1, 1, 10)), tracks='atac_plus')
		writer.write('chr1', [10], numpy.full((1, 1, 20), 3.0))
		writer.write('chr2', [0], numpy.full((1, 1, 5), 2.0), tracks='more')
	after = FigWigReader(path, verify=True)
	assert [t['name'] for t in after.tracks] == [t['name'] for t in TRACKS] + \
		['more']
	assert [t['group'] for t in after.tracks] == [0, 0, 1, 2, 2, 3]
	assert after.tracks[5]['assay'] == 'new' and after.tracks[5]['dtype'] == \
		'uint8'
	assert after.genome == 'hg38' and after.attributes == before.attributes
	rng = numpy.random.default_rng(9)
	chroms, starts = random_windows(rng, 50, 300)
	y = after.read(chroms, starts, 300, dtype='float64')
	assert_identical(y[:, :5], expected(ref, chroms, starts, 300, list(range(
		5)), numpy.float64))
	numpy.testing.assert_array_equal(after.read('chr1', [0], 40, tracks='more')[
		0], [0] * 10 + [3] * 20 + [0] * 10)
	for field in before.stats.dtype.names:
		numpy.testing.assert_array_equal(before.stats[field], after.stats[field][
			:5])
	numpy.testing.assert_array_equal(after.tile_sums()[:5], old_sums)
	assert after.tile_sums('more', 'chr1')[0] == 60
	entries = after.read_entries(tracks='more')
	assert len(entries.values) == 25

	with pytest.raises(ValueError, match="must be the file's"):
		FigWigWriter(path, None, ['x'], append=True, tile=16)
	with pytest.raises(ValueError, match="must be the file's"):
		FigWigWriter(path, {'chr1': 10}, ['x'], append=True)
	with pytest.raises(ValueError, match="named twice|already one of"):
		FigWigWriter(path, None, ['more'], append=True)
	with pytest.raises(ValueError, match="no tracks"):
		with FigWigWriter(str(tmp_path / 'none.fw'), {'chr1': 10}, None):
			pass


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('how', ['append', 'add_file'])
def test_write_sparse_to_tracks_from_another_file(tmp_path, order, how):
	"""write_sparse to a group that came from another file refuses entries
	the file's index cannot take, as an earlier call's tiles and ends
	refuse them for the writer's own groups: in position order a tile the
	group holds, in track order a base at or before a track's last one. A
	call it refuses writes nothing, and the entries it takes read back."""

	sizes = {'chr1': 1000, 'chr2': 1000}
	refused = [('chr1', [500, 600])]
	taken = [('chr1', [700, 950]), ('chr2', [100, 200])]
	if order == 'positions':
		refused.append(('chr1', [505, 530]))
		taken.append(('chr1', [10, 70]))
	else:
		refused.append(('chr1', [10, 70]))
		taken.append(('chr1', [505, 530]))
	for chrom, positions in refused + taken:
		source = str(tmp_path / 'source.fw')
		with FigWigWriter(source, sizes, ['a', 'b'], tile=64, order=order,
				groups=1) as writer:
			writer.write_sparse('chr1', [500, 520], [0, 1], [1, 2])
		if how == 'append':
			path = source
			writer = FigWigWriter(path, None, None, append=True, n_jobs=2)
		else:
			path = str(tmp_path / 'out.fw')
			writer = FigWigWriter(path, sizes, ['c'], tile=64, order=order,
				n_jobs=2)
			writer.add_file(source)
		with writer:
			if (chrom, positions) in refused:
				with pytest.raises(ValueError, match="holds from the file|before "
						"the end of what was written"):
					writer.write_sparse(chrom, positions, ['a', 'b'], [3, 4])
				continue
			writer.write_sparse(chrom, positions, ['a', 'b'], [3, 4])

		reader = FigWigReader(path, verify=True)
		want = {c: numpy.zeros((2, 1000)) for c in sizes}
		want['chr1'][[0, 1], [500, 520]] = [1, 2]
		want[chrom][[0, 1], positions] += [3, 4]
		for c in sizes:
			numpy.testing.assert_array_equal(reader.read(c, [0], 1000, tracks=['a',
				'b'], dtype='float64')[0], want[c])


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('how', ['write', 'write_sparse'])
def test_track_order_takes_chromosomes_in_order(tmp_path, order, how):
	"""In track order, whose blocks lie in chromosome order, a call on a
	chromosome before one an earlier call wrote is refused and writes
	nothing; in position order it is taken. Either way the file reads back
	what was taken."""

	path = str(tmp_path / 'x.fw')
	with FigWigWriter(path, {'chr1': 1000, 'chr2': 1000}, ['a'], tile=64,
			order=order, n_jobs=2) as writer:

		def put(chrom, at, value):
			if how == 'write':
				writer.write(chrom, [at], numpy.full((1, 1, 5), value))
			else:
				writer.write_sparse(chrom, [at], [0], [value])

		put('chr2', 500, 1.0)
		if order == 'tracks':
			with pytest.raises(ValueError, match="comes before it in chrom_sizes"):
				put('chr1', 10, 2.0)
			put('chr2', 600, 3.0)
		else:
			put('chr1', 10, 2.0)

	reader = FigWigReader(path, verify=True)
	assert reader.read('chr2', [500], 1).item() == 1
	if order == 'tracks':
		assert reader.read('chr2', [600], 1).item() == 3
		assert reader.read('chr1', [10], 1).item() == 0
	else:
		assert reader.read('chr1', [10], 1).item() == 2


def test_append_in_track_order(tmp_path, ref):
	path = str(tmp_path / 'grow_t.fw')
	write_reference(path, ref, order='tracks')
	before = pathlib.Path(path).read_bytes()
	with FigWigWriter(path, None, ['more'], append=True) as writer:
		writer.write_sparse('chr2', [5, 2999], 'more', [4, 5])
	after_bytes = pathlib.Path(path).read_bytes()
	assert after_bytes[128:len(before)] == before[128:]
	after = FigWigReader(path, verify=True)
	assert after.order == 'tracks' and len(after.tracks) == 6
	rng = numpy.random.default_rng(10)
	chroms, starts = random_windows(rng, 50, 300)
	assert_identical(after.read(chroms, starts, 300, tracks=list(range(5)),
		dtype='float64'), expected(ref, chroms, starts, 300, list(range(5)),
		numpy.float64))
	y = after.read('chr2', [0], 3001, tracks='more')[0]
	assert y[5] == 4 and y[2999] == 5 and y.sum() == 9


def test_append_writes_in_place(tmp_path, ref):
	"""append=True extends the file itself: its chunks stay where they are,
	the old tables and index are left behind them, the header is written
	last, a writer that fails leaves the file as it was, bytes and
	modification time, and a reader open across an append that finished is
	told to open the file again."""

	path = str(tmp_path / 'inplace.fw')
	write_reference(path, ref, tile=TILE)
	before = pathlib.Path(path).read_bytes()
	reader = FigWigReader(path)
	rng = numpy.random.default_rng(12)
	chroms, starts = random_windows(rng, 50, 300)
	old = expected(ref, chroms, starts, 300, list(range(5)), numpy.float64)

	with pytest.raises(RuntimeError, match="part way"):
		with FigWigWriter(path, None, ['more'], append=True) as writer:
			writer.write('chr1', [0], numpy.full((1, 1, 2 * TILE), 3.0))
			writer._write(len(writer._inflight))
			writer._file.flush()
			assert os.path.getsize(path) > len(before)
			raise RuntimeError("stopped part way")
	with open(path, 'rb') as handle:
		assert handle.read() == before
	assert_identical(reader.read(chroms, starts, 300, dtype='float64'), old)

	# Bytes past the header's length, as a killed append leaves, are
	# ignored by a reader and written over by the next append.
	with open(path, 'ab') as handle:
		handle.write(b'\xff' * 1000)
	assert_identical(FigWigReader(path).read(chroms, starts, 300,
		dtype='float64'), old)
	with FigWigWriter(path, None, ['more'], append=True) as writer:
		writer.write('chr1', [10], numpy.full((1, 1, 20), 3.0))
	after = pathlib.Path(path).read_bytes()
	assert after[128:len(before)] == before[128:]
	header = numpy.frombuffer(after[:128], dtype=figwig.figwig._HEADER)[0]
	assert int(header['chroms']) > len(before)
	assert int(header['length']) == len(after)
	with pytest.raises(ValueError, match="open it again"):
		reader.read(chroms, starts, 300)

	grown = FigWigReader(path, verify=True)
	assert [t['name'] for t in grown.tracks] == [t['name'] for t in TRACKS] + \
		['more']
	assert_identical(grown.read(chroms, starts, 300, tracks=list(range(5)),
		dtype='float64'), old)
	numpy.testing.assert_array_equal(grown.read('chr1', [0], 40, tracks='more')[
		0], [0] * 10 + [3] * 20 + [0] * 10)

	with FigWigWriter(path, None, ['third'], append=True) as writer:
		writer.write_sparse('chr2', [7], 'third', [9])
	twice = FigWigReader(path, verify=True)
	assert [t['group'] for t in twice.tracks] == [0, 0, 1, 2, 2, 3, 4]
	assert twice.read('chr2', [0], 10, tracks='third')[0, 7] == 9
	assert_identical(twice.read(chroms, starts, 300, tracks=list(range(5)),
		dtype='float64'), old)

	# A copy of the file holds only its chunks, at new offsets; a file with
	# no chunks at all has none to copy.
	empty = str(tmp_path / 'empty.fw')
	with FigWigWriter(empty, CHROM_SIZES, ['nothing'], tile=TILE):
		pass
	copied = str(tmp_path / 'copied.fw')
	with FigWigWriter(copied, CHROM_SIZES, None, tile=TILE) as writer:
		writer.add_file(empty)
		writer.add_file(path)
	assert FigWigReader(copied).tracks[0]['name'] == 'nothing'
	assert os.path.getsize(copied) < os.path.getsize(path)
	reader = FigWigReader(copied, verify=True)
	assert_identical(reader.read(chroms, starts, 300, tracks=list(range(1, 6)),
		dtype='float64'), old)
	assert reader.read('chr2', [0], 10, tracks='third')[0, 7] == 9
	numpy.testing.assert_array_equal(reader.tile_sums()[1:], twice.tile_sums())
	for field in reader.stats.dtype.names:
		numpy.testing.assert_array_equal(reader.stats[field][1:], twice.stats[
			field])


def test_add_file_copies_tracks(tmp_path, ref, cells):
	"""add_file takes another file's tracks whole, in their groups, and
	refuses a file written with another tile, level, order or genome."""

	first = str(tmp_path / 'first.fw')
	write_reference(first, ref)
	_, entries, paths = cells
	merged = str(tmp_path / 'merged.fw')
	with FigWigWriter(merged, CHROM_SIZES, ['own'], tile=TILE) as writer:
		writer.write('chr1', [0], numpy.ones((1, 1, 100)))
		writer.add_file(first)
		with pytest.raises(ValueError, match="already one of the writer's"):
			writer.add_file(first)
		with pytest.raises(ValueError, match="was written with (tile|level)"):
			writer.add_file(paths['positions', 120])
		with pytest.raises(ValueError, match="was written with order tracks"):
			writer.add_file(paths['tracks', 1])
	reader = FigWigReader(merged, verify=True)
	assert [t['name'] for t in reader.tracks] == ['own'] + [t['name'] for t in
		TRACKS]
	assert [t['group'] for t in reader.tracks] == [0, 1, 1, 2, 3, 3]
	rng = numpy.random.default_rng(11)
	chroms, starts = random_windows(rng, 50, 300)
	assert_identical(reader.read(chroms, starts, 300, tracks=list(range(1, 6)),
		dtype='float64'), expected(ref, chroms, starts, 300, list(range(5)),
		numpy.float64))
	assert reader.read('chr1', [0], 100, tracks='own').sum() == 100


###
# Found by the persona test


@pytest.mark.parametrize('fallback', [False, True])
def test_damaged_compressed_chunk_never_reads_wrong(fw, tmp_path, monkeypatch,
	fallback):
	"""A bit flipped anywhere in a compressed chunk is refused or, when the
	flip is invisible, read as before: a chunk whose stream libdeflate
	rejects is inflated by zlib up to its checksum, never short of it. With
	`fallback` every chunk takes that path, as when no C library loads."""

	if fallback:
		monkeypatch.setattr(figwig.figwig, '_libdeflate_inflate', lambda: None)
		monkeypatch.setattr(figwig.figwig, '_zlib_uncompress', lambda: None)
	path = str(tmp_path / 'flipped.fw')
	shutil.copy(fw, path)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, crcs = reader._group_index(0)
	t = int(numpy.argmax(sizes * (sizes != raws)))
	assert sizes[t] > 0 and sizes[t] != raws[t]
	offset, size = int(offsets[t]), int(sizes[t])
	tid = int(numpy.searchsorted(reader._tile_offsets, t, side='right') - 1)
	chrom = list(reader.chrom_sizes)[tid]
	start = (t - int(reader._tile_offsets[tid])) * reader.tile
	width = min(reader.tile, reader.chrom_sizes[chrom] - start)
	good = reader.read(chrom, [start], width, dtype='float64', n_jobs=1)
	with open(path, 'rb') as handle:
		handle.seek(offset)
		original = bytearray(handle.read(size))
	outcomes = {'refused': 0, 'same': 0}
	for i in range(size):
		damaged = bytearray(original)
		damaged[i] ^= 0x10
		with open(path, 'r+b') as handle:
			handle.seek(offset)
			handle.write(damaged)
		try:
			y = FigWigReader(path).read(chrom, [start], width, dtype='float64',
				n_jobs=1)
		except ValueError:
			outcomes['refused'] += 1
			continue
		assert_identical(y, good)
		outcomes['same'] += 1
	assert outcomes['refused'] > size // 2


@pytest.mark.skipif(sys.platform == 'win32', reason="no file modes")
def test_files_are_readable_as_the_umask_allows(tmp_path):
	path = str(tmp_path / 'mode.fw')
	write_figwig(path, {'chr1': 100}, ['x'], 'chr1', [0], numpy.ones((1, 1, 100)))
	mask = os.umask(0)
	os.umask(mask)
	assert os.stat(path).st_mode & 0o777 == 0o666 & ~mask


def test_writer_abandoned_from_a_pool_thread(tmp_path):
	"""A writer dropped with work in flight is finalized on a pool thread;
	its _abandon must not wait for that thread."""

	path = str(tmp_path / 'dropped.fw')
	writer = FigWigWriter(path, {'chr1': 100000}, ['x'], n_jobs=2)
	writer.write('chr1', [0], numpy.ones((1, 1, 100000)))
	partial = writer._partial
	writer._pool.submit(writer._abandon).result()
	assert writer._file is None and not os.path.exists(partial)
	assert not os.path.exists(path)


def test_reader_reads_through_an_append(tmp_path, ref):
	"""A reader open on a file keeps reading while a writer appends to it,
	since the chunks its index names stay where they are, and is told to
	open the file again once the append has closed, or when the file has
	been truncated."""

	path = str(tmp_path / 'during.fw')
	write_reference(path, ref, tile=TILE)
	reader = FigWigReader(path)
	rng = numpy.random.default_rng(13)
	chroms, starts = random_windows(rng, 30, 300)
	before = reader.read(chroms, starts, 300, dtype='float64')
	writer = FigWigWriter(path, None, ['more'], append=True, n_jobs=1)
	writer.write('chr1', [0], numpy.full((1, 1, 4 * TILE), 2.0))
	writer._write(len(writer._inflight))
	writer._file.flush()
	assert os.path.getsize(path) > reader._file_size
	assert_identical(reader.read(chroms, starts, 300, dtype='float64'), before)
	writer.close()
	with pytest.raises(ValueError, match="open it again"):
		reader.read(chroms, starts, 300)

	reader = FigWigReader(path)
	with open(path, 'r+b') as handle:
		handle.truncate(reader._file_size - 1)
	with pytest.raises(ValueError, match="truncated"):
		reader.read(chroms, starts, 300)


def test_messages_say_what_to_do(fw):
	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="no track has an attribute 'strnd'; "
			"the tracks' keys are"):
		reader.select(strnd='+')
	with pytest.raises(ValueError, match="'chr1', 'chr2', 'chrM'"):
		reader.read('chr3', [0], 10)
	with pytest.raises(ValueError, match="'chr1', 'chr2', 'chrM'"):
		reader.tile_sums(chroms='Chr1')
	with pytest.raises(ValueError, match="pass dtype="):
		reader.read('chr1', [0], 10, out=numpy.zeros((1, 5, 10), dtype='float64'))
	with pytest.raises(ValueError, match="give one per window"):
		reader.read('chr1', 0, 10)


def test_chromosome_mismatch_is_described(tmp_path, ref):
	first = str(tmp_path / 'a.fw')
	write_reference(first, ref)
	other = str(tmp_path / 'b.fw')
	write_figwig(other, {'chr1': 5000, 'chr2': 3000, 'chrX': 9}, ['x'], 'chr1',
		[0], numpy.ones((1, 1, 10)), tile=TILE)
	with FigWigWriter(str(tmp_path / 'm.fw'), CHROM_SIZES, None, tile=TILE) as \
			writer:
		writer.add_file(first)
		with pytest.raises(ValueError, match="has a chromosome the writer lacks, "
				"such as 'chrX'; it lacks a chromosome the writer has, such as "
				"'chrM'; 'chr2' is 3000 bases long in it and 3001 in the writer"):
			writer.add_file(other)


@pytest.mark.parametrize('level', [6, 0])
def test_batches_encoded_in_several_goes(tmp_path, monkeypatch, level):
	"""A batch whose chunks outgrow the encoder's buffer is encoded in
	several goes and joined from the parts: float64 chunks, at eight bytes
	per value where the buffer holds four, and entries past _BATCH_BYTES.
	Each part is its own streams, not the front of a buffer the next go
	writes over."""

	path = str(tmp_path / 'parts.fw')
	n = 16 * 40
	y = (numpy.arange(n) + 0.5)[None, None]
	write_figwig(path, {'chr1': n}, [{'name': 't', 'dtype': 'float64'}], 'chr1',
		[0], y, tile=16, level=level)
	reader = FigWigReader(path, verify=True)
	assert_identical(reader.read('chr1', [0], n), y)
	numpy.testing.assert_array_equal(reader.read('chr1', [0], n, bins=16)[0, 0],
		y[0, 0].reshape(-1, 16).sum(-1))

	monkeypatch.setattr(figwig.figwig, '_BATCH_BYTES', 2000)
	rng = numpy.random.default_rng(15)
	positions = numpy.sort(rng.choice(20000, 6000, replace=False))
	values = rng.integers(1, 200, 6000)
	with FigWigWriter(path, {'chr1': 20000}, ['t'], tile=64, level=level) as \
			writer:
		writer.write_sparse('chr1', positions, 't', values)
	expected_track = numpy.zeros(20000, dtype=numpy.int64)
	expected_track[positions] = values
	reader = FigWigReader(path, verify=True)
	numpy.testing.assert_array_equal(reader.read('chr1', [0], 20000,
		dtype='int64')[0, 0], expected_track)
	assert len(reader._runs[0]) >= 1


def test_stored_chunks_in_a_compressed_file_are_checked(tmp_path, ref):
	"""A chunk stored as it is inside a compressed file has no zlib checksum,
	so its CRC is checked on every read, as the compressed chunks' Adler-32
	is; an uncompressed file's chunks are checked only with verify=True."""

	path = str(tmp_path / 'stored.fw')
	rng = numpy.random.default_rng(17)
	# Random bytes do not deflate, so these chunks are stored as they are.
	values = rng.integers(0, 256, (1, 1, 4 * TILE)).astype(numpy.float64)
	write_figwig(path, {'chr1': 4 * TILE}, ['noise'], 'chr1', [0], values,
		tile=TILE, level=6)
	reader = FigWigReader(path)
	kinds, sizes, raws, offsets, crcs = reader._group_index(0)
	assert ((kinds & figwig.figwig._STORED) > 0).all()
	good = reader.read('chr1', [0], 4 * TILE)
	with open(path, 'r+b') as handle:
		handle.seek(int(offsets[1]) + 5)
		byte = handle.read(1)
		handle.seek(int(offsets[1]) + 5)
		handle.write(bytes([byte[0] ^ 0x10]))
	with pytest.raises(ValueError, match="does not match its checksum"):
		FigWigReader(path).read('chr1', [0], 4 * TILE)
	with pytest.raises(ValueError, match="does not match its checksum"):
		FigWigReader(path, verify=True).read('chr1', [0], 4 * TILE)
	assert_identical(FigWigReader(path).read('chr1', [0], TILE), good[:, :,
		:TILE])


def test_append_merges_attributes(tmp_path, ref):
	path = str(tmp_path / 'attrs.fw')
	write_reference(path, ref, tile=TILE)
	before = FigWigReader(path).attributes
	assert before
	with FigWigWriter(path, None, ['more'], append=True, attributes={'batch':
			2, 'lab': 'x'}) as writer:
		writer.write('chr1', [0], numpy.ones((1, 1, 10)))
	after = FigWigReader(path).attributes
	assert after == {**before, 'batch': 2, 'lab': 'x'}


def test_window_that_ends_a_large_chunk_keeps_the_next_tile_open(tmp_path):
	"""A window that completes a tile whose chunk is large (float64 values)
	and runs into the next tile leaves that tile's values in the open
	buffer: the encoder, which stops before a tile that might not fit its
	buffer, must not stop before the tile it only keeps."""

	path = str(tmp_path / 'kept.fw')
	rng = numpy.random.default_rng(28)
	n = 3001
	expected = numpy.zeros(n)
	calls = [(1239, 1293), (1293, 1318), (1318, 1349), (1349, 1600)]
	with FigWigWriter(path, {'chr1': n}, [{'name': 'f64', 'dtype': 'float64'}],
			tile=64, level=6, n_jobs=1) as writer:
		for start, end in calls:
			values = (rng.integers(0, 2 ** 40, end - start) + 0.5) * (rng.random(
				end - start) < 0.5)
			writer.write('chr1', [start], values[None, None])
			expected[start:end] = values
	y = FigWigReader(path, verify=True).read('chr1', [0], n, dtype='float64')
	numpy.testing.assert_array_equal(y[0, 0], expected)


def test_split_tasks_cut_between_tiles_no_window_spans(fw, ref, monkeypatch):
	"""A read of many windows over few chunks is split by pairs across the
	threads; a binned read's pieces are cut only at tile boundaries that
	no window spans, since a window's pairs lie apart in tile order."""

	reader = FigWigReader(fw)
	rng = numpy.random.default_rng(31)
	n = 1200
	starts = rng.integers(0, 100, n)
	chroms = numpy.array(['chr1'] * n)
	dense = expected(ref, chroms, starts, 100, list(range(5)), numpy.float64)
	want = dense.reshape(n, 5, 2, 50).sum(-1)
	monkeypatch.setattr(figwig.figwig, '_CHUNKS_PER_THREAD', 1)
	seen = []
	run = reader._run

	def spy(tasks, n_threads, summed=None, copies=False):
		seen.append((len(tasks), copies))
		return run(tasks, n_threads, summed, copies)

	monkeypatch.setattr(reader, '_run', spy)
	for _ in range(10):
		y = reader.read(chroms, starts, 100, bins=50, dtype='float64', n_jobs=4)
		numpy.testing.assert_array_equal(y, want)
	# Every window spans the one tile boundary, so the pieces are cut
	# inside windows and sum into copies.
	assert seen[0][0] >= 4 and all(copies for _, copies in seen)

	# Windows inside the first tile of two chromosomes: the pieces are cut
	# at the tile boundary between them, which no window spans; no copies.
	seen.clear()
	starts = rng.integers(0, 30, n)
	chroms = numpy.where(numpy.arange(n) % 2 == 0, 'chr1', 'chr2')
	dense = expected(ref, chroms, starts, 30, list(range(5)), numpy.float64)
	y = reader.read(chroms, starts, 30, bins=10, dtype='float64', n_jobs=4)
	numpy.testing.assert_array_equal(y, dense.reshape(n, 5, 3, 10).sum(-1))
	assert seen[0][0] >= 4 and not seen[0][1]


@pytest.mark.parametrize('engine', ['libdeflate', 'table'])
def test_chunk_crcs_with_and_without_libdeflate(monkeypatch, engine):
	"""libdeflate's crc32 and the table kernel it stands in for give zlib's
	values on pieces of every length, from bytes and from arrays."""

	import zlib

	from figwig.figwig import _crcs

	if engine == 'table':
		monkeypatch.setattr(figwig.figwig, '_libdeflate_crc32', lambda: None)
	elif figwig.figwig._libdeflate_crc32() is None:
		pytest.skip("libdeflate is not installed")
	rng = numpy.random.default_rng(1)
	data = rng.integers(0, 256, 300_000, dtype=numpy.uint8)
	cuts = numpy.concatenate([[0, 0], numpy.sort(rng.integers(0, len(data),
		200)), [len(data)]])
	expected = [zlib.crc32(data[a:b].tobytes()) for a, b in zip(cuts[:-1],
		cuts[1:])]
	assert _crcs(data, cuts).tolist() == expected
	assert _crcs(data.tobytes(), cuts).tolist() == expected
	assert _crcs(b'', numpy.array([0, 0])).tolist() == [0]
	for n in range(40):
		piece = data[:n].tobytes()
		assert _crcs(piece, numpy.array([0, n])).tolist() == [zlib.crc32(piece)]


# Dense tracks: short runs decode in place, and a chromosome of dense chunks
# is planned as enough batches for every thread without a chunk being
# inflated twice.


@pytest.fixture(scope='module')
def runs_fw(tmp_path_factory):
	"""A float32 track whose values hold for one to three bases, as
	conservation scores do, stored as runs chunks, beside a dense random
	track, at the default tile."""

	rng = numpy.random.default_rng(5)
	length = 4 * 16384 + 1000
	lengths = rng.integers(1, 4, length)
	values = numpy.repeat(rng.choice([-1.5, 0.0, 0.25, 2.0], length), lengths)[
		:length].astype(numpy.float32)
	dense = rng.normal(size=length).astype(numpy.float32)
	path = str(tmp_path_factory.mktemp('runs') / 'runs.fw')
	with FigWigWriter(path, {'chr1': length}, [{'name': 'cons', 'dtype':
			'float32'}, {'name': 'noise', 'dtype': 'float32'}], groups=[['cons'],
			['noise']], n_jobs=2) as writer:
		writer.write('chr1', [0], numpy.stack([values, dense])[None])
	return path, values, dense


def test_short_runs_read_as_written(runs_fw, read_batching):
	"""Windows, labels, bins, sums and entries of a track of runs a few
	bases long give what the values were, with the chunk kinds the writer
	chose: runs for the scores, dense for the noise."""

	path, values, dense = runs_fw
	reader = FigWigReader(path)
	kinds = reader._group_index(0)[0]
	assert set(((kinds[kinds > 0] & 7)).tolist()) == {4}
	noise = reader._group_index(1)[0]
	assert (noise[:4] & 7).tolist() == [1, 1, 1, 1]    # the last tile is partial
	length = len(values)
	rng = numpy.random.default_rng(6)
	starts = numpy.sort(rng.integers(0, length - 100, 300))
	starts = numpy.append(starts, [16384 - 50, 2 * 16384 - 1, length - 60])
	n = len(starts)
	expected = numpy.stack([numpy.stack([v[s:s + 100] if s + 100 <= length else
		numpy.append(v[s:], numpy.full(s + 100 - length, numpy.nan, numpy.float32))
		for s in starts]) for v in (values, dense)], axis=1)

	for n_jobs in (1, 3):
		got = reader.read('chr1', starts, 100, n_jobs=n_jobs)
		assert_identical(got, expected)
		# Accumulating paths: a label summing both tracks, and bins.
		both = reader.read('chr1', starts, 100, labels=[0, 0], n_jobs=n_jobs)
		assert numpy.allclose(both[:, 0], numpy.nansum(expected, axis=1).astype(
			numpy.float32) + 0 * numpy.where(numpy.isnan(expected).all(axis=1),
			numpy.nan, 0), equal_nan=True, atol=1e-5)
		binned = reader.read('chr1', starts, 100, bins=10, n_jobs=n_jobs)
		assert numpy.allclose(numpy.nan_to_num(binned), numpy.nansum(
			expected.reshape(n, 2, 10, 10), axis=3), atol=1e-5)
		sums = reader.sums('chr1', starts, numpy.minimum(starts + 100, length),
			n_jobs=n_jobs)
		assert numpy.allclose(sums, numpy.nansum(expected, axis=2), atol=1e-5)
	entries = reader.read('chr1', starts[:5], 100, sparse=True)
	rebuilt = numpy.zeros((5, 2, 100), dtype=numpy.float32)
	rebuilt[entries.rows, entries.channels, entries.offsets] = entries.values
	assert_identical(rebuilt, numpy.nan_to_num(expected[:5]))


def test_capped_float_sums_match_every_thread(tmp_path, monkeypatch):
	"""A read takes fewer threads than it asks for when its bytes are few,
	but sums of float tracks that every asked thread would cut a window of
	are summed in a copy per thread, whose floats depend on the threads, so
	that read takes them all: the sums are those of a read without the cap,
	bit for bit."""

	rng = numpy.random.default_rng(3)
	path = str(tmp_path / 'f.fw')
	length = 12_221
	values = rng.lognormal(0, 4, (1, 6, length)) * rng.choice([-1, 1], (1, 6,
		length))
	values[:, :, rng.random(length) < 0.3] = 0
	write_figwig(path, {'chr1': length}, [{'name': 't{}'.format(i), 'dtype':
		'float64'} for i in range(6)], 'chr1', [0], values, tile=16, groups=[[
		't0', 't1', 't2'], ['t3', 't4', 't5']])
	starts = rng.integers(0, 12_000, 30)
	ends = numpy.minimum(starts + rng.integers(1, 800, 30), length)
	reader = FigWigReader(path)
	got = {n_jobs: reader.sums('chr1', starts, ends, n_jobs=n_jobs) for n_jobs
		in (8, 16, 32)}
	monkeypatch.setattr(figwig.figwig, '_THREAD_READ_BYTES', 1)
	for n_jobs, sums in got.items():
		assert_identical(sums, reader.sums('chr1', starts, ends, n_jobs=n_jobs))


def test_dense_chromosome_is_batched_for_every_thread(tmp_path, monkeypatch):
	"""A read of a chromosome of dense chunks plans at least as many
	batches as threads, each chunk in one batch, where one batch of
	_BATCH_BYTES held them all and the threads split its windows."""

	length = 600 * TILE
	rng = numpy.random.default_rng(7)
	values = rng.integers(1, 200, (2, length)).astype(numpy.float32)
	path = str(tmp_path / 'dense.fw')
	with FigWigWriter(path, {'chr1': length}, ['a', 'b'], tile=TILE,
			n_jobs=1) as writer:
		writer.write('chr1', [0], values[None])
	reader = FigWigReader(path)
	seen = []
	run = figwig.figwig.FigWigReader._run

	def recorded(self, tasks, n_threads, summed=None, copies=False):
		seen.append((tasks, n_threads))
		return run(self, tasks, n_threads, summed, copies)

	monkeypatch.setattr(figwig.figwig.FigWigReader, '_run', recorded)
	starts = numpy.arange(0, length - 200, 37)
	got = reader.read('chr1', starts, 200, n_jobs=8)
	numpy.testing.assert_array_equal(got, numpy.stack([values[:, s:s + 200] for
		s in starts]))
	# The read may take fewer threads than it asked for, as few bytes as
	# these are, but plans a batch for each thread it takes.
	tasks, n_threads = seen[-1]
	assert figwig.figwig._MIN_READ_THREADS <= n_threads <= 8
	assert len(tasks) >= n_threads
	tiles = numpy.concatenate([task.gtiles for task in tasks])
	assert len(tiles) == len(numpy.unique(tiles)) == 600


# A reader opened with `tracks` holds those tracks alone; a method's
# `tracks` argument indexes them, and None reads all of them in their order.
# Its reads must be the reads of a reader of the whole file over the same
# tracks, in either order of file.


HELD = [
	(['signal', 'atac_plus'], [2, 0]),
	([3, 1, 4], [3, 1, 4]),
	(numpy.array([4, 0]), [4, 0]),
	('negative', [3]),
	(2, [2]),
	({'assay': 'ATAC-seq'}, [0, 1]),
	({'assay': 'test', 'name': 'empty'}, [4]),
]


@pytest.fixture(params=['positions', 'tracks'])
def either_fw(request):
	return request.getfixturevalue('fw' if request.param == 'positions' else
		'track_fw')


@pytest.mark.parametrize('held, ids', HELD)
def test_reader_tracks_records_and_stats(fw, held, ids):
	full = FigWigReader(fw)
	reader = FigWigReader(fw, tracks=held)
	assert reader.tracks == [full.tracks[i] for i in ids]
	numpy.testing.assert_array_equal(reader.stats, full.stats[ids])
	assert reader.chrom_sizes == full.chrom_sizes
	assert repr(reader).endswith("{} of 5 tracks, 3 chromosomes, position "
		"order)".format(len(ids)))
	assert '5 tracks' in repr(full) and ' of ' not in repr(full)
	# The file's own records are not changed by holding a few of them.
	assert [track['name'] for track in full.tracks] == [track['name'] for track
		in TRACKS]


@pytest.mark.parametrize('held, ids', HELD)
def test_reader_tracks_read(either_fw, ref, held, ids):
	full = FigWigReader(either_fw)
	reader = FigWigReader(either_fw, tracks=held)
	rng = numpy.random.default_rng(3)
	chroms, starts = random_windows(rng, 40, 150)
	y = reader.read(chroms, starts, 150, n_jobs=2)
	assert y.shape == (40, len(ids), 150)
	assert_identical(y, full.read(chroms, starts, 150, tracks=ids, n_jobs=2))
	assert_identical(y, expected(ref, chroms, starts, 150, ids, y.dtype))
	# The read of a single held track, by index and by name, is (n, width).
	last = len(ids) - 1
	one = full.read(chroms, starts, 150, tracks=ids[last])
	assert one.ndim == 2
	assert_identical(reader.read(chroms, starts, 150, tracks=last), one)
	assert_identical(reader.read(chroms, starts, 150, tracks=full.tracks[ids[
		last]]['name']), one)
	assert_identical(read_figwig(reader, chroms, starts, 150), y)


def test_reader_tracks_index_the_held_tracks(either_fw):
	full = FigWigReader(either_fw)
	reader = FigWigReader(either_fw, tracks=['empty', 'signal', 'atac_minus'])
	chroms, starts = random_windows(numpy.random.default_rng(4), 25, 96)

	def both(method, *args, mine, theirs, **kwargs):
		got = getattr(reader, method)(*args, tracks=mine, **kwargs)
		want = getattr(full, method)(*args, tracks=theirs, **kwargs)
		return got, want

	for mine, theirs in [([2, 0], [1, 4]), (['signal', 1], [2, 2]), (numpy.array(
			[1, 2]), [2, 1]), (0, 4)]:
		got, want = both('read', chroms, starts, 96, mine=mine, theirs=theirs)
		assert_identical(got, want)

	got, want = both('read', chroms, starts, 96, mine=[2, 1], theirs=[1, 2],
		bins=8)
	assert_identical(got, want)
	got, want = both('read', chroms, starts, 96, mine=[2, 0, 1], theirs=[1, 4,
		2], labels=[0, 0, 1], dtype=numpy.float64)
	assert_identical(got, want)
	got, want = both('read', chroms, starts, 96, mine=[2, 1], theirs=[1, 2],
		sparse=True)
	for a, b in zip(got[:4], want[:4]):
		numpy.testing.assert_array_equal(a, b)
	assert got.shape == want.shape

	ends = starts + numpy.random.default_rng(5).integers(0, 400, len(starts))
	got, want = both('sums', chroms, starts, ends, mine=[2, 1], theirs=[1, 2])
	assert_identical(got, want)
	got, want = both('sums', chroms, starts, ends, mine=[2, 1] * 12 + [0],
		theirs=[1, 2] * 12 + [4], paired=True)
	assert_identical(got, want)
	got, want = both('tile_sums', mine=[2, 1], theirs=[1, 2], chroms='chr2')
	assert_identical(got, want)


def test_reader_tracks_none_reads_every_held_track(fw):
	full = FigWigReader(fw)
	reader = FigWigReader(fw, tracks=['signal', 'atac_plus'])
	chroms, starts = random_windows(numpy.random.default_rng(6), 10, 64)
	ends = starts + 300
	assert_identical(reader.sums(chroms, starts, ends), full.sums(chroms, starts,
		ends, tracks=[2, 0]))
	assert_identical(reader.tile_sums(), full.tile_sums(tracks=[2, 0]))
	assert_identical(reader.read(chroms, starts, 64, bins=64), full.read(chroms,
		starts, 64, tracks=[2, 0], bins=64))


def test_reader_tracks_read_entries(either_fw):
	full = FigWigReader(either_fw)
	reader = FigWigReader(either_fw, tracks=['negative', 'atac_plus'])
	got = reader.read_entries(chroms=['chr2', 'chr1'])
	want = full.read_entries(tracks=[3, 0], chroms=['chr2', 'chr1'])
	# The track index of each entry is into the reader's own tracks.
	numpy.testing.assert_array_equal(got.tracks, numpy.where(want.tracks == 3,
		0, 1))
	for a, b in [(got.chroms, want.chroms), (got.positions, want.positions), (
			got.values, want.values)]:
		numpy.testing.assert_array_equal(a, b)
	one = reader.read_entries(tracks='atac_plus', chroms='chrM')
	assert set(one.tracks.tolist()) == {1}


def test_reader_tracks_channels_and_items(fw):
	full = FigWigReader(fw)
	reader = FigWigReader(fw, tracks={'assay': 'ATAC-seq'})
	chroms, starts = random_windows(numpy.random.default_rng(8), 12, 50)
	got = reader.read(chroms, starts, 50, channels='strand', items='assay')
	assert got.shape == (12, 1, 2, 50)
	assert_identical(got, full.read(chroms, starts, 50, tracks=[0, 1],
		channels='strand', items='assay'))
	ends = starts + 70
	assert_identical(reader.sums(chroms, starts, ends, channels='strand',
		items='assay'), full.sums(chroms, starts, ends, tracks=[0, 1],
		channels='strand', items='assay'))


def test_reader_tracks_select(fw):
	reader = FigWigReader(fw, tracks=['negative', 'atac_minus', 'atac_plus'])
	numpy.testing.assert_array_equal(reader.select(assay='ATAC-seq'), [1, 2])
	numpy.testing.assert_array_equal(reader.select(strand='+'), [2])
	assert reader.select(dtype='float32').shape == (0,)
	with pytest.raises(ValueError, match="no track has an attribute 'cell'"):
		reader.select(cell='K562')


def test_reader_tracks_pickle(fw):
	reader = FigWigReader(fw, tracks=['signal', 'atac_minus'])
	copy = pickle.loads(pickle.dumps(reader))
	assert copy.tracks == reader.tracks and repr(copy) == repr(reader)
	assert_identical(copy.read('chr1', [10, 4000], 300), reader.read('chr1',
		[10, 4000], 300))
	assert_identical(copy.read('chr1', [10], 300, tracks='atac_minus'),
		reader.read('chr1', [10], 300, tracks=1))


def test_reader_tracks_raise(fw):
	with pytest.raises(ValueError, match="'nothing' is not one of the file's"):
		FigWigReader(fw, tracks=['signal', 'nothing'])
	with pytest.raises(ValueError, match="track 5 is out of range"):
		FigWigReader(fw, tracks=[5])
	with pytest.raises(ValueError, match="at least one track"):
		FigWigReader(fw, tracks=[])
	with pytest.raises(ValueError, match="'signal' is named twice"):
		FigWigReader(fw, tracks=['signal', 'atac_plus', 2])
	with pytest.raises(ValueError, match="no track has the attributes"):
		FigWigReader(fw, tracks={'assay': 'Hi-C'})
	with pytest.raises(ValueError, match="no track has an attribute 'cell'"):
		FigWigReader(fw, tracks={'cell': 'K562'})
	with pytest.raises(TypeError, match="names or indices"):
		FigWigReader(fw, tracks=[1.5])
	with pytest.raises(TypeError, match="a list of them"):
		FigWigReader(fw, tracks=1.5)

	reader = FigWigReader(fw, tracks=['signal', 'atac_plus'])
	with pytest.raises(ValueError, match="'atac_minus' is not one of the "
			"reader's tracks"):
		reader.read('chr1', [0], 10, tracks='atac_minus')
	with pytest.raises(ValueError, match="track 2 is out of range; there are 2"):
		reader.read('chr1', [0], 10, tracks=[2])
	with pytest.raises(ValueError, match="track 2 is out of range"):
		reader.sums('chr1', [0], [10], tracks=[0, 2])
	with pytest.raises(ValueError, match="track 2 is out of range"):
		reader.tile_sums(tracks=2)
	with pytest.raises(ValueError, match="'empty' is not one of the reader's"):
		reader.read_entries(tracks='empty')
	with pytest.raises(ValueError, match="labels must hold one integer per "
			"track read"):
		reader.read('chr1', [0], 10, labels=[0, 0, 0])


# `absent` decides what a window on a chromosome the file does not have
# gives: a ValueError, as before, or zeros.


ABSENT_CHROMS = numpy.array(['chr1', 'chrX', 'chr2', 'chrUn_1', 'chrX', 'chrM'])
ABSENT_STARTS = numpy.array([10, 0, 900, 50, 400, 3])


def test_read_absent_raises_by_default(fw):
	reader = FigWigReader(fw)
	for kwargs in [{}, {'absent': 'raise'}]:
		with pytest.raises(ValueError, match="'chrUn_1' is not one of the file's "
				"chromosomes"):
			reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, **kwargs)
	with pytest.raises(ValueError, match="absent must be 'raise' or 'zero', not "
			"'nan'"):
		reader.read('chr1', [0], 10, absent='nan')
	with pytest.raises(ValueError, match="absent must be"):
		reader.read('chr1', [0], 10, absent=None)


@pytest.mark.parametrize('kwargs', [{}, {'tracks': 'signal'}, {'tracks': [3,
	0], 'dtype': numpy.int32}, {'bins': 20}, {'labels': [0, 1, 0, 1, -1]},
	{'channels': 'strand', 'items': 'assay', 'tracks': [0, 1]}])
def test_read_absent_zero(either_fw, ref, kwargs):
	reader = FigWigReader(either_fw)
	held = numpy.isin(ABSENT_CHROMS, list(CHROM_SIZES))
	got = reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, absent='zero', **kwargs)
	alone = reader.read(ABSENT_CHROMS[held], ABSENT_STARTS[held], 60, **kwargs)
	assert got.shape == (len(ABSENT_CHROMS),) + alone.shape[1:]
	assert got.dtype == alone.dtype
	assert_identical(got[held], alone)
	assert (got[~held] == 0).all()
	# Windows on chromosomes the file has are unchanged by the option.
	assert_identical(reader.read(ABSENT_CHROMS[held], ABSENT_STARTS[held], 60,
		absent='zero', **kwargs), alone)
	if not kwargs:
		assert_identical(got[held], expected(ref, ABSENT_CHROMS[held],
			ABSENT_STARTS[held], 60, list(range(5)), got.dtype))


def test_read_absent_zero_every_window(fw):
	reader = FigWigReader(fw)
	got = reader.read(['chrX', 'chrY'], [0, 100], 40, absent='zero')
	assert got.shape == (2, 5, 40) and got.dtype == numpy.float32
	assert (got == 0).all()
	got = reader.read('chrX', [0, 7, 9], 40, tracks='atac_plus', absent='zero')
	assert got.shape == (3, 40) and got.dtype == numpy.uint16 and (got == 0).all()
	got = reader.read('chrX', [0], 40, sparse=True, absent='zero')
	assert len(got.rows) == 0 and got.shape == (1, 5, 40)


def test_read_absent_zero_sparse(either_fw):
	reader = FigWigReader(either_fw)
	held = numpy.isin(ABSENT_CHROMS, list(CHROM_SIZES))
	got = reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, sparse=True,
		absent='zero')
	alone = reader.read(ABSENT_CHROMS[held], ABSENT_STARTS[held], 60,
		sparse=True)
	assert got.shape == (len(ABSENT_CHROMS), 5, 60)
	numpy.testing.assert_array_equal(got.rows, numpy.flatnonzero(held)[
		alone.rows])
	for a, b in zip(got[1:4], alone[1:4]):
		numpy.testing.assert_array_equal(a, b)
	assert set(got.rows.tolist()) <= set(numpy.flatnonzero(held).tolist())
	assert len(got.rows) > 0


def test_read_absent_zero_out(fw):
	reader = FigWigReader(fw)
	held = numpy.isin(ABSENT_CHROMS, list(CHROM_SIZES))
	out = numpy.full((len(ABSENT_CHROMS), 5, 60), 7.0, dtype=numpy.float32)
	got = reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, out=out, absent='zero')
	assert got is out
	assert (out[~held] == 0).all()
	assert_identical(out[held], reader.read(ABSENT_CHROMS[held], ABSENT_STARTS[
		held], 60))
	with pytest.raises(ValueError, match="out must be float32 of shape "):
		reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, out=numpy.zeros((6, 5, 59),
			dtype=numpy.float32), absent='zero')
	with pytest.raises(ValueError, match="out must be float32 of shape "):
		reader.read(ABSENT_CHROMS, ABSENT_STARTS, 60, out=numpy.zeros((6, 5, 60)),
			absent='zero')


def test_read_absent_zero_held_tracks_and_read_figwig(fw):
	reader = FigWigReader(fw, tracks=['signal', 'atac_plus'])
	held = numpy.isin(ABSENT_CHROMS, list(CHROM_SIZES))
	got = read_figwig(reader, ABSENT_CHROMS, ABSENT_STARTS, 60, absent='zero')
	assert got.shape == (6, 2, 60)
	assert_identical(got[held], FigWigReader(fw).read(ABSENT_CHROMS[held],
		ABSENT_STARTS[held], 60, tracks=[2, 0]))
	assert (got[~held] == 0).all()
	assert_identical(read_figwig(fw, ABSENT_CHROMS, ABSENT_STARTS, 60,
		tracks=[2, 0], absent='zero'), got)
	with pytest.raises(ValueError, match="'chrX' is not one of the file's"):
		read_figwig(fw, ['chrX'], [0], 10)


###
# Dtypes
###

CAST_LENGTH = 4096
CAST_GROUPS = [['f32', 'twin'], ['f64'], ['i32', 'u32', 'i16', 'u8']]
CAST_DTYPES = ['float32', 'float64', 'int32', 'uint32', 'int16', 'uint8',
	'float32']
CAST_NAMES = ['f32', 'f64', 'i32', 'u32', 'i16', 'u8', 'twin']

# The tests marked `cast` run in a CI job of their own, for the kernels they
# compile. A cast to one of these three types uses the kernels of a plain read
# or a sum into it, so it runs with the tests of those.
CAST_PARAMS = [d if d in ('float32', 'float64', 'int64') else pytest.param(d,
	marks=pytest.mark.cast) for d in DTYPES]


def cast_values_reference(x, dtype):
	"""x, float64 values with no NaN, in `dtype` with cast='round', and the
	values capped and rounded, worked out with Python's integers and round()
	for an integer type, numpy's float16 for float16 and numpy's float32
	for float32."""

	dtype = numpy.dtype(dtype)
	flat = x.ravel().tolist()
	stored = numpy.empty(len(flat), dtype=dtype)
	capped = rounded = 0
	for i, v in enumerate(flat):
		if dtype.kind in 'iu':
			info = numpy.iinfo(dtype)
			if v > info.max:
				stored[i], capped = info.max, capped + 1
			elif v < info.min:
				stored[i], capped = info.min, capped + 1
			else:
				stored[i], rounded = round(v), rounded + (round(v) != v)
		elif dtype.itemsize < 8:
			top = float(numpy.finfo(dtype).max)
			if abs(v) > top:
				stored[i], capped = numpy.copysign(top, v), capped + 1
			else:
				stored[i] = v
				rounded += float(stored[i]) != v
		else:
			stored[i] = v
	return stored.reshape(x.shape), capped, rounded


def cast_tracks():
	"""Seven tracks of CAST_LENGTH bases: float32 values of every special
	value but NaN and the infinities, scattered, dense and as a run; a
	float64 track beyond float32's range; int32, uint32, int16 and uint8
	tracks with values beyond narrower types; and a float32 twin of the
	first track's positions, so that their group holds matrix chunks."""

	rng = numpy.random.default_rng(3)
	special = numpy.array([v for v in SPECIAL_VALUES if numpy.isfinite(v)])
	values = numpy.zeros((7, CAST_LENGTH))
	at = rng.choice(CAST_LENGTH, 400, replace=False)
	values[0, at] = rng.choice(special, 400)
	values[0, 1024:1088] = numpy.resize(special, 64)
	values[0, 2048:2112] = 2.5
	values[1, at[:100]] = rng.choice([1e300, -1e300, 1e39, 0.1, 2.5, 1e-300,
		3.3, 70000.5], 100)
	values[1, 3000:3064] = rng.normal(0, 1e5, 64)
	values[2, at[100:200]] = rng.choice([-2 ** 31, 2 ** 31 - 1, -129, 300,
		70000, 2 ** 24 + 1], 100)
	values[3, 500:564] = numpy.arange(64) + 4294967000.0
	values[4, at[200:300]] = rng.choice([-30000, 255, -1, 128], 100)
	values[5, at[300:]] = rng.choice([1, 200, 255], 100)
	values[6, at] = rng.choice(special, 400)
	for i, dtype in enumerate(CAST_DTYPES):
		values[i] = values[i].astype(dtype).astype(numpy.float64)
	values[values == 0] = 0.0
	return values


@pytest.fixture(scope='module', params=['positions', 'tracks'])
def cast_fw(request, tmp_path_factory):
	values = cast_tracks()
	path = str(tmp_path_factory.mktemp('cast') / 'cast.fw')
	tracks = [{'name': n, 'dtype': d} for n, d in zip(CAST_NAMES, CAST_DTYPES)]
	with warnings.catch_warnings():
		# The track-order writer keeps float32 tile sums, which overflow for
		# the float64 track's values beyond float32's range.
		warnings.simplefilter('ignore', RuntimeWarning)
		with FigWigWriter(path, {'chr1': CAST_LENGTH}, tracks, tile=64,
				groups=CAST_GROUPS, order=request.param) as writer:
			writer.write('chr1', [0], values[None])
	return path, values


# Windows of 200 bases every 23, so that many fall on each chunk and are
# read through the scratch tile, and two that run past the end.
CAST_STARTS = numpy.concatenate([numpy.arange(0, CAST_LENGTH - 200, 23),
	[CAST_LENGTH - 50, CAST_LENGTH - 10]])


def cast_truth(values, starts, width):
	"""The windows' values, NaN past the end."""

	truth = numpy.full((len(starts), values.shape[0], width), numpy.nan)
	for j, start in enumerate(starts):
		piece = values[:, start:start + width]
		truth[j, :, :piece.shape[1]] = piece
	return truth


def cast_expected(truth, dtype, sparse=False):
	"""What a read of `truth` with cast='round' gives, and its counts: NaN
	past the end in a float type and 0 in an integer one, or no entry."""

	past = numpy.isnan(truth)
	expected, capped, rounded = cast_values_reference(numpy.where(past, 0,
		truth), dtype)
	if numpy.dtype(dtype).kind == 'f' and not sparse:
		expected[past] = numpy.nan
	return expected, capped, rounded


def dense_of(entries):
	"""A SparseWindows as a dense array, 0 where there is no entry."""

	dense = numpy.zeros(entries.shape, dtype=entries.values.dtype)
	dense[entries.rows, entries.channels, entries.offsets] = entries.values
	return dense


@pytest.mark.parametrize('dtype', CAST_PARAMS)
@pytest.mark.parametrize('scratch', [True, False])
def test_read_cast_round_matches_reference(cast_fw, dtype, scratch,
	monkeypatch):
	"""Every dtype, from every kind of chunk and block, through the scratch
	tile and straight into the output, dense and as entries."""

	path, values = cast_fw
	if not scratch:
		monkeypatch.setattr(figwig.figwig, '_SCRATCH_BYTES', 0)
	reader = FigWigReader(path)
	truth = cast_truth(values, CAST_STARTS, 200)
	expected, capped, rounded = cast_expected(truth, dtype)
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, dtype=dtype,
		cast='round', return_counts=True, n_jobs=2)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (capped, rounded)

	expected, capped, rounded = cast_expected(truth, dtype, sparse=True)
	entries, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200,
		dtype=dtype, cast='round', return_counts=True, sparse=True, n_jobs=2)
	assert entries.values.dtype == numpy.dtype(dtype)
	assert_same_values(dense_of(entries), expected)
	assert (n_capped, n_rounded) == (capped, rounded)
	if numpy.dtype(dtype).kind in 'iu' or dtype == 'float16':
		# A value stored as 0, rounded, capped or underflowed, has no entry.
		assert (entries.values != 0).all()
		assert len(entries.values) == numpy.count_nonzero(expected)


@pytest.mark.cast
def test_read_cast_chunk_kinds(cast_fw):
	"""The position-order file holds every kind of chunk but matrix chunks,
	which the next test reads, so that the test above reads each."""

	path, _ = cast_fw
	reader = FigWigReader(path)
	if reader.order != 'positions':
		pytest.skip("blocks have one kind")
	kinds = set()
	for g in range(len(CAST_GROUPS)):
		kinds |= {int(k & 7) for k in reader._group_index(g)[0]}
	assert kinds == {0, 1, 2, 4}


@pytest.mark.cast
@pytest.mark.parametrize('sparse', [False, True])
def test_read_cast_matrix_chunks(cells, sparse):
	"""float16 stores every value it reads from matrix chunks."""

	ref, _, paths = cells
	reader = FigWigReader(paths['positions', 120])
	assert (reader._group_index(0)[0] & 7 == 3).any()
	rng = numpy.random.default_rng(32)
	chroms, starts = random_windows(rng, 60, 200)
	exact = reader.read(chroms, starts, 200, dtype='float64', sparse=sparse)
	y, n_capped, n_rounded = reader.read(chroms, starts, 200, dtype='float16',
		sparse=sparse, return_counts=True)
	if sparse:
		exact, y = dense_of(exact), dense_of(y)
	assert_same_values(y, exact.astype(numpy.float16))
	assert (n_capped, n_rounded) == (0, 0)


@pytest.mark.cast
@pytest.mark.parametrize('n_jobs', [1, 8])
def test_read_cast_threads_and_batches(cast_fw, n_jobs, read_batching):
	path, values = cast_fw
	reader = FigWigReader(path)
	expected, capped, rounded = cast_expected(cast_truth(values, CAST_STARTS,
		200), 'uint8')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200,
		dtype='uint8', cast='round', return_counts=True, n_jobs=n_jobs)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (capped, rounded)


@pytest.mark.cast
def test_read_cast_track_subsets_and_repeats(cast_fw):
	"""A track read twice is stored and counted in each of its channels."""

	path, values = cast_fw
	reader = FigWigReader(path)
	order = [3, 0, 3, 6]
	truth = cast_truth(values, CAST_STARTS, 200)[:, order]
	expected, capped, rounded = cast_expected(truth, 'int16')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, tracks=order,
		dtype='int16', cast='round', return_counts=True)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (capped, rounded)

	expected, capped, rounded = cast_expected(truth[:, 1], 'float16')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, tracks=0,
		dtype='float16', cast='round', return_counts=True)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (capped, rounded)


@pytest.mark.cast
def test_read_cast_raise_rules(cast_fw):
	"""cast='raise' keeps figwig's rule: an integer type must hold every
	track read, and float16 raises for a value beyond its range."""

	path, values = cast_fw
	reader = FigWigReader(path)
	with pytest.raises(ValueError, match="cannot be read as uint16; pass "
			"cast='round'"):
		reader.read('chr1', [0], 10, tracks='f32', dtype='uint16')
	with pytest.raises(ValueError, match="which int8 does not hold; pass "
			"cast='round'"):
		reader.read('chr1', [0], 10, tracks='i16', dtype='int8')
	with pytest.raises(ValueError, match="lie beyond \\+-65504"):
		reader.read('chr1', CAST_STARTS, 200, tracks='i32', dtype='float16')

	# Values that fit read under 'raise' with nothing counted.
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200,
		tracks=['i16', 'u8'], dtype='int32', return_counts=True)
	assert_same_values(y, numpy.nan_to_num(cast_truth(values, CAST_STARTS,
		200)[:, [4, 5]]).astype(numpy.int32))
	assert (n_capped, n_rounded) == (0, 0)

	# float16 rounds under 'raise' when no value lies beyond its range.
	expected, _, rounded = cast_expected(cast_truth(values, CAST_STARTS, 200)[
		:, 5], 'float16')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, tracks='u8',
		dtype='float16', return_counts=True)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (0, rounded)


def test_read_float32_of_float64_track(cast_fw):
	"""A float64 track read as float32 rounds as it always has, with values
	beyond float32's range infinite, and counted when asked; cast='round'
	caps them."""

	path, values = cast_fw
	reader = FigWigReader(path)
	truth = cast_truth(values, CAST_STARTS, 200)[:, 1]
	with warnings.catch_warnings():
		warnings.simplefilter('ignore', RuntimeWarning)
		as_is = truth.astype(numpy.float32)
	y = reader.read('chr1', CAST_STARTS, 200, tracks='f64', dtype='float32')
	assert_same_values(y, as_is)

	beyond = numpy.abs(numpy.nan_to_num(truth)) > numpy.finfo(numpy.float32).max
	assert beyond.any()
	_, _, rounded = cast_values_reference(numpy.nan_to_num(truth), 'float32')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, tracks='f64',
		dtype='float32', return_counts=True)
	assert_same_values(y, as_is)
	assert (n_capped, n_rounded) == (int(beyond.sum()), rounded)

	expected, capped, rounded = cast_expected(truth, 'float32')
	y, n_capped, n_rounded = reader.read('chr1', CAST_STARTS, 200, tracks='f64',
		dtype='float32', cast='round', return_counts=True)
	assert_same_values(y, expected)
	assert (n_capped, n_rounded) == (capped, rounded)


@pytest.mark.cast
def test_read_cast_nan_into_integer_raises(fw, ref):
	"""An integer type holds no NaN, so a NaN base raises after the read
	even with cast='round'; float16 keeps it."""

	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="1 values read are NaN, which uint8 "
			"does not hold"):
		reader.read('chr1', [700], 100, tracks='signal', dtype='uint8',
			cast='round')
	with pytest.raises(ValueError, match="NaN, which int16 does not hold"):
		reader.read('chr1', [700], 100, tracks='signal', dtype='int16',
			cast='round', sparse=True)
	y = reader.read('chr1', [700], 100, tracks='signal', dtype='float16')
	assert numpy.isnan(y[0, 77]) and numpy.isnan(y).sum() == 1
	y = reader.read('chr1', [800], 100, tracks='signal', dtype='int8',
		cast='round')
	numpy.testing.assert_array_equal(y[0], cast_values_reference(ref['chr1'][2,
		800:900], 'int8')[0])


@pytest.mark.cast
def test_read_cast_past_the_end(cast_fw):
	"""Bases past a chromosome's end are NaN in float16 and 0 in an integer
	type, and are not counted."""

	path, _ = cast_fw
	reader = FigWigReader(path)
	y, n_capped, n_rounded = reader.read('chr1', [CAST_LENGTH - 10], 20,
		tracks='u8', dtype='float16', return_counts=True)
	assert numpy.isnan(y[0, 10:]).all() and not numpy.isnan(y[0, :10]).any()
	assert (n_capped, n_rounded) == (0, 0)
	y = reader.read('chr1', [CAST_LENGTH - 10], 20, tracks='f32', dtype='uint8',
		cast='round')
	assert (y[0, 10:] == 0).all()


@pytest.mark.cast
def test_read_cast_into_out(cast_fw):
	path, values = cast_fw
	reader = FigWigReader(path)
	expected, _, _ = cast_expected(cast_truth(values, CAST_STARTS, 200),
		'float16')
	out = numpy.full(expected.shape, 7, dtype=numpy.float16)
	got = reader.read('chr1', CAST_STARTS, 200, out=out, dtype='float16',
		cast='round')
	assert got is out
	assert_same_values(out, expected)
	with pytest.raises(ValueError, match="out must be"):
		reader.read('chr1', CAST_STARTS, 200, out=out, dtype='uint16',
			cast='round')


@pytest.mark.cast
def test_read_cast_absent_and_items(fw, ref):
	"""absent='zero', channels and items and read_figwig take cast and give
	the counts of the windows they read."""

	reader = FigWigReader(fw)
	chroms = ['chr1', 'chrZ', 'chr2']
	starts = [790, 0, 100]
	y, n_capped, n_rounded = reader.read(chroms, starts, 50, tracks='signal',
		dtype='int8', cast='round', return_counts=True, absent='zero')
	assert y.dtype == numpy.int8 and (y[1] == 0).all()
	held = numpy.stack([ref['chr1'][2, 790:840], ref['chr2'][2, 100:150]])
	expected, capped, rounded = cast_values_reference(held, 'int8')
	numpy.testing.assert_array_equal(y[[0, 2]], expected)
	assert (n_capped, n_rounded) == (capped, rounded)

	got = read_figwig(fw, chroms, starts, 50, tracks='signal', dtype='int8',
		cast='round', return_counts=True, absent='zero')
	assert_same_values(got[0], y)
	assert got[1:] == (n_capped, n_rounded)


@pytest.mark.cast
def test_read_cast_sums_keep_their_rules(fw):
	"""Sums per label or bin refuse float16 and ignore cast."""

	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="32 or 64 bits"):
		reader.read('chr1', [0], 64, bins=8, dtype='float16')
	with pytest.raises(ValueError, match="cannot be read as"):
		reader.read('chr1', [0], 64, bins=8, tracks='signal', dtype='int64',
			cast='round')
	y, n_capped, n_rounded = reader.read('chr1', [0], 64, bins=8,
		return_counts=True)
	assert (n_capped, n_rounded) == (0, 0)


@pytest.mark.cast
def test_read_cast_argument_errors(fw):
	reader = FigWigReader(fw)
	with pytest.raises(ValueError, match="cast must be 'raise' or 'round'"):
		reader.read('chr1', [0], 10, cast='clip')
	with pytest.raises(ValueError, match="bfloat16"):
		reader.read('chr1', [0], 10, dtype='bfloat16')
	with pytest.raises(ValueError, match="at most 64 bits"):
		reader.read('chr1', [0], 10, dtype='complex64')


@pytest.fixture(scope='module')
def alike(tmp_path_factory):
	"""A bigWig and the figwig file of its values."""

	special = numpy.array([v for v in SPECIAL_VALUES if numpy.isfinite(v) and
		v != 0], dtype=numpy.float32)
	rng = numpy.random.default_rng(5)
	values = numpy.zeros((1, 3000), dtype=numpy.float32)
	values[0, rng.choice(3000, 500, replace=False)] = rng.choice(special, 500)
	values[0, 1000:1300] = numpy.resize(special, 300)
	folder = tmp_path_factory.mktemp('alike')
	bw, fw = str(folder / 'v.bw'), str(folder / 'v.fw')
	figwig.write_bigwig(bw, {'chr1': 3000}, 'chr1', [0], values, zooms=0,
		n_jobs=1)
	write_figwig(fw, {'chr1': 3000}, [{'name': 'v', 'dtype': 'float32'}],
		'chr1', [0], values[:, None], tile=64)
	return figwig.BigWigReader(bw), FigWigReader(fw)


@pytest.mark.parametrize('dtype', CAST_PARAMS)
def test_bigwig_and_figwig_read_alike(alike, dtype):
	"""A bigWig and the figwig file of its values give the same values and
	counts at every dtype, as one switches from one to the other."""

	starts = numpy.arange(0, 2800, 37)
	a = alike[0].read('chr1', starts, 200, dtype=dtype, cast='round',
		return_counts=True)
	b = alike[1].read('chr1', starts, 200, tracks='v', dtype=dtype,
		cast='round', return_counts=True)
	assert_same_values(a[0], b[0])
	assert a[1:] == b[1:]


@pytest.mark.parametrize('dtype', ['uint16', 'int32'])
def test_bigwig_and_figwig_refuse_alike(alike, dtype):
	"""Neither reads float32 values into an integer type without a cast."""

	with pytest.raises(ValueError, match="cast='round'"):
		alike[0].read('chr1', [0], 200, dtype=dtype)
	with pytest.raises(ValueError, match="cast='round'"):
		alike[1].read('chr1', [0], 200, tracks='v', dtype=dtype)


##
# Writes that must not leave wrong or unreadable files


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('n_jobs', [1, 8])
def test_write_sparse_keeps_no_reference_to_values(tmp_path, order, n_jobs):
	n = 100_000
	values = numpy.ones(n, dtype=numpy.float64)
	path = tmp_path / 'a.fw'
	with FigWigWriter(path, {'chr1': n}, ['t0'], order=order,
			n_jobs=n_jobs) as writer:
		writer.write_sparse('chr1', numpy.arange(n), 't0', values)
		values[:] = 7

	y = FigWigReader(path).read(['chr1'], [0], n, tracks='t0')
	assert_array_equal(y, numpy.ones((1, n)))


@pytest.mark.parametrize('chroms', ['ACB', 'BAC'])
@pytest.mark.parametrize('method', ['write', 'write_sparse'])
@pytest.mark.parametrize('n_jobs', [1, 8])
def test_chromosomes_written_out_of_order_read_back(tmp_path, chroms, method,
	n_jobs):
	path = tmp_path / 'a.fw'
	sizes = {'A': 100_000, 'B': 100_000, 'C': 100_000}
	with FigWigWriter(path, sizes, ['t0'], n_jobs=n_jobs) as writer:
		for chrom in chroms:
			value = 1 + 'ABC'.index(chrom)
			if method == 'write':
				writer.write(chrom, [0], numpy.full((1, 1, 10), value,
					dtype=numpy.float32))
			else:
				writer.write_sparse(chrom, numpy.arange(10), 't0',
					numpy.full(10, value))

	y = FigWigReader(path).read(['A', 'B', 'C'], [0, 0, 0], 10, tracks='t0')
	assert_array_equal(y, numpy.repeat([[1], [2], [3]], 10, axis=1))


def test_entries_on_both_sides_of_a_held_tile_read_back(tmp_path):
	path = tmp_path / 'a.fw'
	with FigWigWriter(path, {'chr1': 1000}, ['t0'], tile=16) as writer:
		writer.write_sparse('chr1', [20], 't0', [2])
	with FigWigWriter(path, {'chr1': 1000}, None, tile=16, append=True) as writer:
		writer.write_sparse('chr1', [0, 40], 't0', [1, 3])

	y = FigWigReader(path).read(['chr1'], [0], 48, tracks='t0')[0]
	assert_array_equal(numpy.flatnonzero(y), [0, 20, 40])
	assert_array_equal(y[[0, 20, 40]], [1, 2, 3])


@pytest.mark.parametrize('how', ['add_file', 'append'])
def test_entries_in_an_empty_tile_of_an_adopted_run_read_back(tmp_path, how):
	"""A run holds empty tiles too, and entries written to one later must not
	lie in a run of their own inside it."""

	source = tmp_path / 'source.fw'
	with FigWigWriter(source, {'chr1': 1000, 'chr2': 1000}, ['t0'],
			tile=16) as writer:
		writer.write_sparse('chr1', [0, 80, 960], 't0', [1, 4, 5])
		writer.write_sparse('chr2', [40], 't0', [6])

	path = source if how == 'append' else tmp_path / 'a.fw'
	with FigWigWriter(path, {'chr1': 1000, 'chr2': 1000},
			None if how == 'append' else [], tile=16,
			append=how == 'append') as writer:
		if how == 'add_file':
			writer.add_file(source)
		writer.write_sparse('chr1', [32], 't0', [2])
		writer.write_sparse('chr1', [48, 992], 't0', [3, 7])
		writer.write_sparse('chr2', [0], 't0', [8])

	reader = FigWigReader(path)
	y = reader.read(['chr1', 'chr2'], [0, 0], 1000, tracks='t0')
	expected = numpy.zeros((2, 1000))
	expected[0, [0, 32, 48, 80, 960, 992]] = [1, 2, 3, 4, 5, 7]
	expected[1, [0, 40]] = [8, 6]
	assert_array_equal(y, expected)


def test_a_write_that_fails_while_add_file_drains_saves_nothing(tmp_path,
		monkeypatch):
	source = tmp_path / 'source.fw'
	write_figwig(source, {'chr1': 100}, ['s'], 'chr1', [0], numpy.ones((1, 1, 10)))

	def full(self):
		raise OSError(28, 'No space left on device')

	writer = FigWigWriter(tmp_path / 'a.fw', {'chr1': 100}, ['t0'])
	monkeypatch.setattr(FigWigWriter, '_drain', full)
	with pytest.raises(OSError):
		writer.add_file(source)
	with pytest.raises(ValueError, match='nothing was saved'):
		writer.close()
	assert os.listdir(tmp_path) == ['source.fw']


def test_a_damaged_file_refused_by_add_file_leaves_the_writer_usable(tmp_path,
		monkeypatch):
	source = tmp_path / 'source.fw'
	write_figwig(source, {'chr1': 100}, ['s'], 'chr1', [0], numpy.ones((1, 1, 10)))

	def damaged(self, g):
		raise ValueError('damaged')

	path = tmp_path / 'a.fw'
	with FigWigWriter(path, {'chr1': 100}, ['t0']) as writer:
		writer.write_sparse('chr1', [5], 't0', [1])
		with monkeypatch.context() as patch:
			patch.setattr(FigWigReader, '_group_index', damaged)
			with pytest.raises(ValueError, match='damaged'):
				writer.add_file(source)

	assert FigWigReader(path).read(['chr1'], [0], 10, tracks='t0').sum() == 1


def test_a_failed_write_saves_nothing(tmp_path, monkeypatch):
	def full(self, data):
		raise OSError(28, 'No space left on device')

	path = tmp_path / 'a.fw'
	writer = FigWigWriter(path, {'chr1': 100_000}, ['t0'], n_jobs=1)
	monkeypatch.setattr(FigWigWriter, '_put', full)
	values = numpy.ones((1, 1, 50_000), dtype=numpy.float32)
	with pytest.raises(OSError):
		writer.write('chr1', [0], values)
	with pytest.raises(ValueError, match='nothing was saved'):
		writer.write('chr1', [50_000], values)
	with pytest.raises(ValueError, match='nothing was saved'):
		writer.close()
	assert os.listdir(tmp_path) == []


def test_a_refused_write_leaves_the_writer_usable(tmp_path):
	path = tmp_path / 'a.fw'
	with FigWigWriter(path, {'chr1': 100}, ['t0']) as writer:
		with pytest.raises(ValueError):
			writer.write_sparse('chr1', [200], 't0', [1])
		writer.write_sparse('chr1', [5], 't0', [1])

	assert FigWigReader(path).read(['chr1'], [0], 10, tracks='t0').sum() == 1


def test_the_partial_file_is_removed_when_closing_it_fails(tmp_path):
	class Full:
		def __init__(self, file):
			self.file = file

		def close(self):
			self.file.close()
			raise OSError(28, 'No space left on device')

	writer = FigWigWriter(tmp_path / 'a.fw', {'chr1': 100}, ['t0'], n_jobs=1)
	writer._file = Full(writer._file)
	writer._abandon()
	assert os.listdir(tmp_path) == []


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_a_start_near_the_int64_limit_is_refused(tmp_path, order):
	with FigWigWriter(tmp_path / 'a.fw', {'chr1': 100}, ['t0'],
			order=order) as writer:
		with pytest.raises(ValueError):
			writer.write('chr1', [2 ** 63 - 5], numpy.ones((1, 1, 10)))
		writer.write_sparse('chr1', [5], 't0', [1])


def test_a_writer_opened_by_a_relative_path_keeps_it_after_chdir(tmp_path,
		monkeypatch):
	(tmp_path / 'sub').mkdir()
	monkeypatch.chdir(tmp_path)
	writer = FigWigWriter('a.fw', {'chr1': 100}, ['t0'])
	monkeypatch.chdir(tmp_path / 'sub')
	writer.close()
	assert os.path.exists(tmp_path / 'a.fw')
	assert os.listdir(tmp_path / 'sub') == []


def append_target(path):
	"""A small file to append to, and its bytes."""

	with FigWigWriter(path, {'chr1': 4096}, ['base'], tile=64) as writer:
		writer.write('chr1', [0], numpy.arange(4096)[None, None])
	with open(path, 'rb') as handle:
		return handle.read()


def test_an_append_that_starts_as_another_ends_loses_no_tracks(tmp_path,
		monkeypatch):
	"""A writer that read the file before another append closed would go on
	from its old length, over the other's chunks and tables."""

	path = str(tmp_path / 'a.fw')
	append_target(path)
	lock = figwig.figwig._lock_for_appending

	def after_another(handle, given):
		monkeypatch.setattr(figwig.figwig, '_lock_for_appending', lock)
		with FigWigWriter(path, None, ['first'], append=True) as writer:
			writer.write('chr1', [0], numpy.ones((1, 1, 4096)))
		lock(handle, given)

	monkeypatch.setattr(figwig.figwig, '_lock_for_appending', after_another)
	with pytest.raises(ValueError, match="changed as this writer opened it"):
		FigWigWriter(path, None, ['second'], append=True)
	with FigWigWriter(path, None, ['second'], append=True) as writer:
		writer.write('chr1', [0], numpy.full((1, 1, 4096), 2))

	reader = FigWigReader(path, verify=True)
	assert [track['name'] for track in reader.tracks] == ['base', 'first',
		'second']
	y = reader.read('chr1', [0], 4096)[0]
	numpy.testing.assert_array_equal(y, [numpy.arange(4096), numpy.ones(4096),
		numpy.full(4096, 2)])


def test_a_refused_append_lets_go_of_the_file(tmp_path):
	path = str(tmp_path / 'a.fw')
	before = append_target(path)
	with pytest.raises(ValueError, match="base") as info:
		FigWigWriter(path, None, ['base'], append=True)
	with FigWigWriter(path, None, ['other'], append=True) as writer:
		writer.write('chr1', [0], numpy.ones((1, 1, 4096)))
	assert info.value is not None and len(FigWigReader(path).tracks) == 2
	assert len(before) < os.path.getsize(path)


class FailingFile:
	"""A file whose method `name` raises once `armed(self)` says so."""

	def __init__(self, handle, name, armed):
		self.handle, self.name, self.armed = handle, name, armed

	def __getattr__(self, name):
		method = getattr(self.handle, name)
		if name != self.name:
			return method

		def failing(*args):
			if self.armed(self.handle, *args):
				raise OSError(28, "No space left on device")
			return method(*args)
		return failing


@pytest.mark.parametrize('n_jobs', [1, 2])
def test_an_append_whose_header_may_be_written_is_not_cut_back(tmp_path,
		n_jobs):
	"""Once the new header may be on disk, cutting the file to its old length
	would leave a header over missing tables."""

	path = str(tmp_path / 'a.fw')
	append_target(path)
	writer = FigWigWriter(path, None, ['more'], append=True, n_jobs=n_jobs)
	writer.write('chr1', [0], numpy.ones((1, 1, 4096)))

	def armed(handle):
		# The flush after the header, which is 128 bytes, is written first.
		if handle.tell() == 128:
			handle.flush()
			return True
		return False

	writer._file = FailingFile(writer._file, 'flush', armed)
	with pytest.raises(OSError, match="No space left"):
		writer.close()
	y = FigWigReader(path, verify=True).read('chr1', [0], 4096, tracks='base')
	numpy.testing.assert_array_equal(y[0], numpy.arange(4096))
	with pytest.raises(ValueError, match="nothing was saved"):
		writer.close()


def test_a_failed_append_is_cut_back_though_its_last_bytes_cannot_be_written(
		tmp_path):
	"""truncate() flushes what is buffered first, which fails again on a full
	disk, so the file is cut back past the buffer."""

	path = str(tmp_path / 'a.fw')
	before = append_target(path)
	writer = FigWigWriter(path, None, ['more'], append=True, n_jobs=1)
	writer.write('chr1', [0], numpy.random.default_rng(0).random((1, 1, 4096)))
	writer._file.flush()
	assert os.path.getsize(path) > len(before)
	writer._file = FailingFile(writer._file, 'truncate', lambda *args: True)
	writer._abandon()
	with open(path, 'rb') as handle:
		assert handle.read() == before


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_values_that_float32_rounds_to_zero_are_zero(tmp_path, order):
	"""A track kept as float32 holds 0 where float32 rounds a value to 0, and
	a float64 track holds the value, in either order."""

	path = str(tmp_path / 'a.fw')
	tiny = [1e-60, 0.5, -1e-50, 2.0**-149]
	with FigWigWriter(path, {'chr1': 100, 'chr2': 100}, ['a', {'name': 'b',
			'dtype': 'float32'}, {'name': 'c', 'dtype': 'float64'}], order=order,
			groups=1, tile=16) as writer:
		writer.write('chr1', [0], numpy.array([[tiny] * 3]))
		writer.write_sparse('chr2', numpy.tile(numpy.arange(4), 3), numpy.repeat(
			numpy.arange(3), 4), numpy.array(tiny * 3))

	reader = FigWigReader(path)
	assert reader.stats['nonzero'].tolist() == [4, 4, 8]
	assert reader.stats['min'].tolist() == [2.0**-149, 2.0**-149, -1e-50]
	for t, n in enumerate([2, 2, 4]):
		for chrom in ('chr1', 'chr2'):
			found = reader.read(chrom, [0], 4, tracks=[t], sparse=True)
			assert len(found.values) == n and (found.values != 0).all()


@pytest.mark.parametrize('n_jobs', [1, 2])
def test_tile_sums_beyond_float32_do_not_warn(tmp_path, n_jobs):
	path = str(tmp_path / 'a.fw')
	with FigWigWriter(path, {'chr1': 100_000}, ['a'], tile=1024, n_jobs=n_jobs
			) as writer:
		writer.write('chr1', [0, 50_000], numpy.array([[3e38], [1.0]]), ends=[
			50_000, 100_000])
	assert FigWigReader(path).read('chr1', [10], 5).tolist() == [[[numpy.float32(
		3e38)] * 5]]


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_zoom_sums_are_the_sums_of_the_tile_sums(tmp_path, order):
	"""Also where a tile was summed from several pieces."""

	path = str(tmp_path / 'a.fw')
	values = numpy.random.default_rng(0).random(200_000)
	with FigWigWriter(path, {'chr1': 200_100}, ['a'], tile=16384, zooms=1,
			order=order) as writer:
		for a in range(0, 200_000, 5000):
			writer.write('chr1', [a + 100], values[None, None, a:a + 5000])
	reader = FigWigReader(path)
	tiles = reader.tile_sums()[0].astype(numpy.float64)
	assert reader.tile_sums(level=1)[0].tolist() == [tiles[a:a + 4].sum() for a
		in range(0, len(tiles), 4)]


def test_groups_of_names_must_be_lists(tmp_path):
	with pytest.raises((TypeError, ValueError), match="list of lists"):
		FigWigWriter(str(tmp_path / 'a.fw'), {'chr1': 100}, ['atac', 'dnase'],
			groups=['atac', 'dnase'])


def test_a_directory_is_refused_before_anything_is_written(tmp_path):
	with pytest.raises(IsADirectoryError):
		FigWigWriter(str(tmp_path), {'chr1': 100}, ['a'])
	assert os.listdir(tmp_path) == []


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('dtype', [None, 'float32', 'float64', 'int32'])
def test_a_repeated_track_is_summed_twice(tmp_path, order, dtype):
	path = str(tmp_path / 'a.fw')
	values = numpy.zeros((1, 2, 64))
	values[0, 0], values[0, 1] = numpy.arange(64) % 5, numpy.arange(64) % 3
	kind = 'uint8' if dtype == 'int32' else 'float32'
	write_figwig(path, {'chr1': 64}, [{'name': 'a', 'dtype': kind},
		{'name': 'b', 'dtype': kind}], 'chr1', [0], values, tile=16, order=order)
	reader = FigWigReader(path)
	got = reader.sums('chr1', [1, 5], [31, 60], tracks=['a', 'b', 'a'],
		dtype=dtype)
	want = [[values[0, i, a:b].sum() for i in (0, 1, 0)] for a, b in ((1, 31),
		(5, 60))]
	numpy.testing.assert_array_equal(got, want)
	got = reader.read('chr1', [0], 40, tracks=['a', 'b', 'a'], bins=10,
		dtype=dtype)
	numpy.testing.assert_array_equal(got[0], values[0, [0, 1, 0], :40].reshape(3,
		4, 10).sum(axis=-1))


@pytest.mark.parametrize('order', ['positions', 'tracks'])
@pytest.mark.parametrize('dtype', [None, 'float64'])
def test_nan_modes_of_one_base_bins(tmp_path, order, dtype):
	"""`nan=` holds where every bin, or every interval, is one base."""

	path = str(tmp_path / 'a.fw')
	values = numpy.zeros((1, 2, 64))
	values[0, 0, :4] = [numpy.nan, 5, 0, 2]
	values[0, 1, 1] = 7
	write_figwig(path, {'chr1': 64}, [{'name': 'a', 'dtype': 'float32'},
		{'name': 'b', 'dtype': 'uint8'}], 'chr1', [0], values, tile=16,
		order=order)
	reader = FigWigReader(path)
	starts, ends = numpy.arange(4), numpy.arange(4) + 1
	want = {'skip': [[0, 0], [5, 7], [0, 0], [2, 0]], 'count': [[0, 1], [1, 1],
		[1, 1], [1, 1]], 'propagate': [[numpy.nan, 0], [5, 7], [0, 0], [2, 0]]}
	for nan, sums in want.items():
		numpy.testing.assert_array_equal(reader.sums('chr1', starts, ends, nan=nan,
			dtype=dtype), sums)
		numpy.testing.assert_array_equal(reader.read('chr1', [0], 4, bins=1,
			nan=nan, dtype=dtype)[0].T, sums)
		numpy.testing.assert_array_equal(reader.sums('chr1', starts, ends, nan=nan,
			dtype=dtype, tracks=['a'] * 4, paired=True), numpy.array(sums)[:, 0])
	# Bases past the chromosome's end are of no bin.
	numpy.testing.assert_array_equal(reader.read('chr1', [62], 4, bins=1,
		nan='count')[0], [[1, 1, 0, 0]] * 2)
	numpy.testing.assert_array_equal(reader.sums('chr1', starts, ends,
		nan='count', tracks='b', dtype='int32'), [1] * 4)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_paired_sums_take_a_dtype_that_holds_every_track(tmp_path, order):
	"""Not that of the first tracks read alone."""

	path = str(tmp_path / 'a.fw')
	values = numpy.zeros((1, 2, 64))
	values[0, 0, 0], values[0, 1, 0] = 0.5, 2 ** 24 + 1
	write_figwig(path, {'chr1': 64}, [{'name': 'f', 'dtype': 'float32'},
		{'name': 'i', 'dtype': 'uint32'}], 'chr1', [0], values, tile=16,
		groups=1, order=order)
	got = FigWigReader(path).sums('chr1', [0, 0], [1, 1], tracks=['f', 'i'],
		paired=True)
	assert got.dtype == numpy.float64
	numpy.testing.assert_array_equal(got, [0.5, 2 ** 24 + 1])


def test_a_repeated_offset_in_a_chunk_is_refused(tmp_path):
	"""One changed byte of an uncompressed file makes a varint 0, an offset
	named twice, for which sparse='csr' never returned."""

	path = tmp_path / 'a.fw'
	values = numpy.zeros((1, 2, 128))
	values[0, :, [10, 20, 30]], values[0, :, [70, 80]] = 3, 2
	write_figwig(str(path), {'chr1': 128}, [{'name': 'a', 'dtype': 'uint8'},
		{'name': 'b', 'dtype': 'uint8'}], 'chr1', [0], values, tile=64, level=0)
	data = bytearray(path.read_bytes())
	data[data.index(bytes([10, 10, 10])) + 1] = 0
	path.write_bytes(bytes(data))
	reader = FigWigReader(str(path))
	for flags in ({}, {'sparse': True}, {'sparse': 'csr'}, {'tracks': 'a'}):
		if flags.get('sparse') == 'csr':
			pytest.importorskip('scipy')
		with pytest.raises(ValueError):
			reader.read('chr1', [0], 128, **flags)


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_float16_entries_of_windows_that_hold_none(tmp_path, order):
	path = str(tmp_path / 'a.fw')
	values = numpy.zeros((1, 1, 64))
	values[0, 0, 5] = 2
	write_figwig(path, {'chr1': 64}, ['a'], 'chr1', [0], values, tile=16,
		order=order)
	entries = FigWigReader(path).read('chr1', [32, 100], 10, sparse=True,
		dtype='float16')
	assert entries.values.dtype == numpy.float16 and len(entries.values) == 0


def test_a_long_view_in_an_integer_type_checks_its_own_bins_alone(tmp_path,
		monkeypatch):
	"""The parts a long window is read in end past it, where a sum the type
	does not hold is of no bin asked for."""

	monkeypatch.setattr(figwig.figwig, '_SPLIT_TILES', 1)
	monkeypatch.setattr(figwig.figwig, '_SPLIT_BYTES', 1)
	path = str(tmp_path / 'a.fw')
	values = numpy.ones((1, 1, 4096))
	values[0, 0, 1040:] = 60000
	write_figwig(path, {'chr1': 4096}, [{'name': 'a', 'dtype': 'uint16'}],
		'chr1', [0], values, tile=64)
	reader = FigWigReader(path)
	for n_jobs in (1, 2, 3, 4, 7):
		got = reader.read('chr1', [0], 1040, bins=16, dtype='int16',
			n_jobs=n_jobs)
		assert got.dtype == numpy.int16 and (got == 16).all()
		with pytest.raises(ValueError, match="a sum lies outside"):
			reader.read('chr1', [0], 2080, bins=16, dtype='int16', n_jobs=n_jobs)


def test_absent_chromosomes_and_out_are_checked_as_other_reads(tmp_path):
	path = str(tmp_path / 'a.fw')
	write_figwig(path, {'chr1': 64}, ['a'], 'chr1', [0], numpy.ones((1, 1, 64)),
		tile=16)
	reader = FigWigReader(path)
	chroms, starts = ['chr1', 'chrQ'], [0, 0]
	out = numpy.full((2, 1, 8), 9, dtype=numpy.uint8)
	assert reader.read(chroms, starts, 8, absent='zero', out=out) is out
	numpy.testing.assert_array_equal(out[:, 0], [[1] * 8, [0] * 8])
	with pytest.raises(TypeError, match="out must be a numpy array"):
		reader.read(chroms, starts, 8, absent='zero', out=[0])
	with pytest.raises(ValueError, match="C-contiguous"):
		reader.read(chroms, starts, 8, absent='zero', out=numpy.zeros((2, 1, 16),
			dtype=numpy.uint8)[..., ::2])
	with pytest.raises(ValueError, match="out cannot be given with sparse"):
		reader.read(chroms, starts, 8, absent='zero', out=out, sparse=True)
	with pytest.raises(ValueError, match="before"):
		reader.read(chroms, [0, -1], 8, absent='zero')


def test_small_arguments_of_figwig_reads(tmp_path):
	path = str(tmp_path / 'a.fw')
	write_figwig(path, {'chr1': 64}, ['a', 'b'], 'chr1', [0], numpy.ones((1, 2,
		64)), tile=16)
	reader = FigWigReader(path)
	with pytest.raises(ValueError, match="zoom level"):
		reader.tile_sums(level=40)
	other = numpy.dtype('f8').newbyteorder()
	with pytest.raises(ValueError, match="byte order"):
		reader.sums('chr1', [0], [8], dtype=other)
	numpy.testing.assert_array_equal(reader.sums('chr1', [0], [8], tracks=(name
		for name in 'ab')), [[8, 8]])
	numpy.testing.assert_array_equal(reader.read('chr1', [0], 8, tracks=(name
		for name in 'ab'), bins=8), [[[8], [8]]])


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_tile_sums_past_float32_are_infinite_without_a_warning(tmp_path, order):
	path = str(tmp_path / 'a.fw')
	values = numpy.zeros((1, 1, 128))
	values[0, 0, [0, 20]] = 1e200, -1e200
	write_figwig(path, {'chr1': 128}, [{'name': 'a', 'dtype': 'float64'}],
		'chr1', [0], values, tile=16, order=order, zooms=1)
	reader = FigWigReader(path)
	assert reader.tile_sums()[0, :2].tolist() == [numpy.inf, -numpy.inf]
	assert_identical(reader.read('chr1', [0], 128), values)
