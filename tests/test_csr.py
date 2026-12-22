# test_csr.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""`FigWigReader.read(..., sparse='csr')` against the dense read and the
entries of the same windows."""

import sys

import numpy
import pytest
import scipy.sparse

import figwig
import figwig._csr
import figwig.figwig

from figwig import FigWigReader
from figwig import read_figwig
from figwig import write_figwig
from figwig._csr import _merge_rows


LENGTHS = {'chr1': 3000, 'chr2': 700}
DTYPES = ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64',
	'int64', 'float32', 'float64']
OWN = ['uint8', 'uint16', 'uint32', 'int8', 'int16', 'int32', 'float32',
	'float64']


def signal(rng, n, dtype, density, run):
	"""n values, `density` of them in runs of `run` nonzero ones."""

	y = numpy.repeat(rng.random(n // run + 1) < density, run)[:n] * 1.0
	if dtype[0] == 'f':
		y *= numpy.repeat(rng.normal(0, 200, n // run + 1), run)[:n]
	else:
		info = numpy.iinfo(dtype)
		y *= numpy.repeat(rng.integers(max(info.min, -90000), min(info.max, 90000),
			n // run + 1, endpoint=True), run)[:n]
	return y.astype(dtype).astype('float64')


@pytest.fixture(scope='module', params=[('positions', None), ('positions', 0),
	('tracks', None)], ids=['positions', 'uncompressed', 'tracks'])
def mixed(request, tmp_path_factory):
	"""A file of 40 tracks in 10 groups, a group per dtype and kind of
	signal, so that its chunks are of every kind; one group holds NaN."""

	rng = numpy.random.default_rng(0)
	shapes = [(0.6, 1), (0.02, 1), (0.3, 50)]
	tracks, groups = [], []
	values = {chrom: [] for chrom in LENGTHS}
	for g in range(10):
		dtype = OWN[g % len(OWN)]
		density, run = shapes[g % 3]
		groups.append(['{}.{}'.format(g, t) for t in range(4)])
		for t in range(4):
			tracks.append({'name': '{}.{}'.format(g, t), 'dtype': dtype})
			for chrom, n in LENGTHS.items():
				# Group 4 has one track with bases, and few of them: its chunks
				# are nothing at all or, uncompressed, matrices.
				quiet = g == 4 and (t > 0 or chrom == 'chr2')
				values[chrom].append(signal(rng, n, dtype, 0 if quiet else density,
					run))
	values['chr1'][4 * 4][:] = 0
	values['chr1'][4 * 4][[700, 705, 2000]] = [4, -7, 9]
	values['chr1'][6 * 4][::97] = numpy.nan
	path = str(tmp_path_factory.mktemp('csr') / 'mixed.fw')
	order, level = request.param
	with figwig.FigWigWriter(path, LENGTHS, tracks, tile=256, groups=groups,
			order=order, level=level) as writer:
		for chrom in LENGTHS:
			writer.write(chrom, [0], numpy.array(values[chrom])[None])
	return path


@pytest.fixture(params=[False, True], ids=['one_piece', 'small_pieces'])
def pieces(request, monkeypatch):
	"""Reads as they are, or in the smallest batches, pieces, maps, copies
	and merges, a thread for each."""

	if request.param:
		monkeypatch.setattr(figwig.figwig, '_CSR_BATCH_BYTES', 1)
		monkeypatch.setattr(figwig.figwig, '_CSR_BLOCK_BYTES', 1)
		monkeypatch.setattr(figwig.figwig, '_ASSEMBLE_PER_THREAD', 1)
		monkeypatch.setattr(figwig._csr, '_PIECE_ENTRIES', 1)
		monkeypatch.setattr(figwig._csr, '_MAP_BYTES', 1)
		monkeypatch.setattr(figwig._csr, '_MERGE_ENTRIES', 1)
	return request.param


def windows(n, seed=1):
	rng = numpy.random.default_rng(seed)
	chroms = rng.choice(list(LENGTHS), n)
	return chroms, numpy.array([rng.integers(0, LENGTHS[c]) for c in chroms])


def assert_same(a, b):
	"""Two matrices alike to the byte and the type, and well formed."""

	assert isinstance(a, scipy.sparse.csr_array) and a.shape == b.shape
	assert a.data.dtype == b.data.dtype
	assert a.indices.dtype == b.indices.dtype == a.indptr.dtype
	numpy.testing.assert_array_equal(a.indptr, b.indptr)
	numpy.testing.assert_array_equal(a.indices, b.indices)
	assert a.data.tobytes() == b.data.tobytes()
	a.check_format(full_check=True)
	assert a.has_canonical_format


@pytest.mark.parametrize('mixed', [('positions', 0)], indirect=True)
def test_mixed_file_has_every_kind_of_chunk(mixed):
	reader = FigWigReader(mixed)
	kinds = numpy.concatenate([reader._group_index(g)[0] for g in range(10)])
	assert set((kinds & 7).tolist()) == {0, 1, 2, 3, 4}


@pytest.mark.parametrize('n_jobs', [1, 4])
@pytest.mark.parametrize('tracks', [None, 'shuffled', 'twice', 'few', '0.1'])
def test_csr_matches_dense_and_entries(mixed, pieces, tracks, n_jobs):
	reader = FigWigReader(mixed)
	order = numpy.random.default_rng(2).permutation(40).tolist()
	tracks = {'shuffled': order, 'twice': order[:9] + order[3:6], 'few': [
		order[0]]}.get(tracks, tracks)
	chroms, starts = windows(70)
	X = reader.read(chroms, starts, 300, tracks=tracks, sparse='csr',
		n_jobs=n_jobs)
	assert_same(X, reader.read(chroms, starts, 300, tracks=tracks, sparse=True,
		n_jobs=n_jobs).to_scipy())

	dense = reader.read(chroms, starts, 300, tracks=tracks, n_jobs=n_jobs)
	dense = dense.reshape(70, -1, 300)
	past = starts[:, None] + numpy.arange(300) >= numpy.array([LENGTHS[c] for c in
		chroms])[:, None]
	dense[numpy.broadcast_to(past[:, None], dense.shape)] = 0
	assert X.nnz > 0 and X.dtype == dense.dtype
	numpy.testing.assert_array_equal(X.toarray(), dense.reshape(70, -1))


@pytest.mark.parametrize('level', [0, None])
@pytest.mark.parametrize('tracks', [None, 'shuffled', 'few'])
def test_csr_of_cells(tmp_path, tracks, level):
	"""One group of 300 tracks with a few bases each, whose uncompressed
	chunks are matrices, in windows that start on a nonzero base, end on
	one or end just before one, and lie in one tile, so that no other pair
	of theirs has its entries sorted."""

	rng = numpy.random.default_rng(6)
	y = numpy.zeros((300, 2048))
	y[rng.integers(0, 300, 400), rng.integers(0, 2048, 400)] = rng.integers(1, 9,
		400)
	path = str(tmp_path / 'cells.fw')
	names = [str(t) for t in range(300)]
	with figwig.FigWigWriter(path, {'chr1': 2048}, names, tile=512, groups=[
			names], level=level) as writer:
		writer.write('chr1', [0], y[None])
	reader = FigWigReader(path)
	assert len(reader._groups) == 1
	if level == 0:
		assert set((reader._group_index(0)[0] & 7).tolist()) == {3}

	order = rng.permutation(300).tolist()
	ids = {'shuffled': order, 'few': order[:4], None: list(range(300))}[tracks]
	at = numpy.flatnonzero(y[ids].any(axis=0))
	starts = numpy.concatenate([at, at - 99, at - 100]).clip(0, 1948)
	X = reader.read('chr1', starts, 100, tracks=ids, sparse='csr')
	expected = numpy.stack([y[ids, s:s + 100] for s in starts.tolist()])
	numpy.testing.assert_array_equal(X.toarray(), expected.reshape(len(starts),
		-1))
	assert X.nnz > 0 and X.has_canonical_format


@pytest.mark.parametrize('dtype', DTYPES)
def test_csr_casts_and_counts(mixed, dtype):
	"""Every type, with the values capped and rounded and those that become 0
	left out, as the entries have them."""

	reader = FigWigReader(mixed)
	tracks = [t for t in range(40) if t // 4 != 6]
	chroms, starts = windows(40)
	kwargs = dict(tracks=tracks, dtype=dtype, cast='round', return_counts=True)
	X, n_capped, n_rounded = reader.read(chroms, starts, 200, sparse='csr',
		**kwargs)
	entries, capped, rounded = reader.read(chroms, starts, 200, sparse=True,
		**kwargs)
	assert_same(X, entries.to_scipy())
	assert (n_capped, n_rounded) == (capped, rounded)
	assert X.dtype == dtype and (dtype == 'float64' or n_capped + n_rounded > 0)


def test_csr_nan_into_an_integer_raises(mixed):
	reader = FigWigReader(mixed)
	assert numpy.isnan(reader.read('chr1', [0], 300, tracks=[24], sparse='csr')
		.data).any()
	with pytest.raises(ValueError, match="are NaN, which int16"):
		reader.read('chr1', [0], 300, tracks=[24], sparse='csr', dtype='int16',
			cast='round')


def test_csr_windows_without_entries(mixed):
	"""No windows, windows on zeros or on absent chromosomes, among others and
	alone."""

	reader = FigWigReader(mixed)
	X = reader.read([], [], 10, sparse='csr')
	assert X.shape == (0, 400) and X.nnz == 0
	X = reader.read('chr1', [5, 9], 40, tracks=[17, 18], sparse='csr')
	assert X.shape == (2, 80) and X.nnz == 0 and X.dtype == 'int16'
	chroms, starts = ['chrX', 'chr1', 'chrX', 'chr2', 'chrX'], [0, 3, 9, 90, 1]
	X = reader.read(chroms, starts, 80, sparse='csr', absent='zero')
	assert X.nnz > 0
	assert_same(X, reader.read(chroms, starts, 80, sparse=True,
		absent='zero').to_scipy())
	X = reader.read('chrX', [0, 4], 80, sparse='csr', absent='zero')
	assert X.shape == (2, 3200) and X.nnz == 0


def test_csr_of_a_reader_of_some_tracks(mixed):
	some = FigWigReader(mixed, tracks=[30, 2, 9])
	chroms, starts = windows(20)
	X = read_figwig(some, chroms, starts, 100, sparse='csr')
	assert_same(X, read_figwig(mixed, chroms, starts, 100, tracks=[30, 2, 9],
		sparse=True).to_scipy())


@pytest.mark.parametrize('order', ['positions', 'tracks'])
def test_csr_columns_past_int32(tmp_path, order):
	path = str(tmp_path / 'wide.fw')
	values = numpy.zeros((1, 3, 90))
	values[0, :, 20:60] = numpy.arange(1, 4)[:, None]
	write_figwig(path, {'chr1': 90}, [{'name': n, 'dtype': 'uint8'} for n in
		'abc'], 'chr1', [0], values, tile=32, order=order)
	width = 2 ** 30
	X = FigWigReader(path).read('chr1', [0, 30], width, sparse='csr')
	assert X.shape == (2, 3 * width) and X.indices.dtype == numpy.int64
	assert X.indices.tolist() == [c * width + p for c in range(3) for p in range(
		20, 60)] + [c * width + p for c in range(3) for p in range(30)]
	assert X.data.tolist() == [1] * 40 + [2] * 40 + [3] * 40 + [1] * 30 + [2
		] * 30 + [3] * 30


def test_merge_rows_sorts_runs():
	"""Rows of any number of ascending runs, of which only the shared ones
	are touched."""

	rng = numpy.random.default_rng(4)
	for _ in range(50):
		rows = []
		for _ in range(6):
			order = rng.permutation(int(rng.integers(0, 60)))
			rows.append(numpy.concatenate([order[:0]] + [numpy.sort(part) for part in
				numpy.array_split(order, int(rng.integers(1, 8)))]))
		bounds = numpy.cumsum([0] + [len(row) for row in rows])
		columns = numpy.concatenate(rows).astype(numpy.int32)
		values = (columns * 3).astype(numpy.uint32)
		shared = numpy.array([1, 1, 0, 1, 1, 1], dtype=numpy.uint8)
		_merge_rows(bounds, shared, columns, values, 0, 6)
		expected = [numpy.sort(row) if s else row for row, s in zip(rows, shared)]
		numpy.testing.assert_array_equal(columns, numpy.concatenate(expected))
		numpy.testing.assert_array_equal(values, columns * 3)


def test_csr_refuses(mixed, monkeypatch):
	reader = FigWigReader(mixed)
	with pytest.raises(ValueError, match="sparse must be True, False or 'csr'"):
		reader.read('chr1', [0], 100, sparse='coo')
	with pytest.raises(ValueError, match="do not support float16"):
		reader.read('chr1', [0], 100, tracks=[0], sparse='csr', dtype='float16')
	with pytest.raises(ValueError, match="cannot be given with labels or bins"):
		reader.read('chr1', [0], 100, bins=10, sparse='csr')
	with pytest.raises(ValueError, match="out cannot be given"):
		reader.read('chr1', [0], 100, sparse='csr', out=numpy.zeros(1))
	monkeypatch.setitem(sys.modules, 'scipy.sparse', None)
	with pytest.raises(ImportError, match=r"sparse='csr' needs scipy"):
		reader.read('chr1', [0], 100, sparse='csr')
