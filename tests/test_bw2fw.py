# test_bw2fw.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Tests for `figwig bw2fw`, which writes bigWigs as the tracks of one
figwig file. The oracle is `read_bigwig` with `missing=0.0` on the same
windows."""

import os
import pathlib
import sys
import subprocess

import numpy
import pytest

import figwig.bw2fw

from figwig import FigWigReader
from figwig import read_bigwig
from figwig import read_figwig
from figwig import write_bigwig

from figwig.__main__ import main

from .summary_files import read_regions
from .summary_reference import read_index

ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
	MKL_NUM_THREADS="1")
CHROM_SIZES = {'chr1': 300_000, 'chr2': 120_000, 'chrM': 16_569}


def assert_identical(a, b):
	assert a.shape == b.shape and a.dtype == b.dtype
	nan_a, nan_b = numpy.isnan(a), numpy.isnan(b)
	numpy.testing.assert_array_equal(nan_a, nan_b)
	numpy.testing.assert_array_equal(a[~nan_a], b[~nan_b])


@pytest.fixture(scope='session')
def bigwigs(tmp_path_factory):
	"""Three bigWigs on the same chromosomes: per-base counts, a float signal
	in intervals, and a dense track of windows."""

	rng = numpy.random.default_rng(10)
	directory = tmp_path_factory.mktemp('bw')
	paths = [str(directory / name) for name in ('counts.bw', 'signal.bigWig',
		'dense.bigwig')]

	chroms, starts, values = [], [], []
	for chrom, length in CHROM_SIZES.items():
		positions = numpy.sort(rng.choice(length, length // 200, replace=False))
		chroms += [chrom] * len(positions)
		starts.append(positions)
		values.append(rng.integers(1, 300, len(positions)))
	write_bigwig(paths[0], CHROM_SIZES, chroms, numpy.concatenate(starts),
		numpy.concatenate(values)[:, None].astype(numpy.float32), zooms=0)

	chroms, starts, ends, values = [], [], [], []
	for chrom, length in CHROM_SIZES.items():
		bounds = numpy.sort(rng.choice(length, 400, replace=False))
		chroms += [chrom] * (len(bounds) - 1)
		starts.append(bounds[:-1])
		ends.append(bounds[1:])
		values.append(rng.normal(0, 2, len(bounds) - 1))
	write_bigwig(paths[1], CHROM_SIZES, chroms, numpy.concatenate(starts),
		numpy.concatenate(values).astype(numpy.float32),
		ends=numpy.concatenate(ends), zooms=0)

	chroms = ['chr1'] * 3 + ['chr2']
	starts = [0, 70_000, 299_000, 50_000]
	windows = rng.integers(0, 70000, (4, 1000)).astype(numpy.float32)
	windows[2, 300:] = 0
	write_bigwig(paths[2], CHROM_SIZES, chroms, starts, windows, zooms=0)
	return paths


def random_windows(rng, n, width):
	chroms = rng.choice(list(CHROM_SIZES), size=n)
	lengths = numpy.array([CHROM_SIZES[chrom] for chrom in chroms])
	starts = rng.integers(0, lengths)
	return chroms, starts.astype(numpy.int64)


def test_tracks_read_as_the_bigwigs_do(tmp_path, bigwigs):
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out, '-t', '1024', '-p', '2'] + bigwigs)

	reader = FigWigReader(out)
	assert [track['name'] for track in reader.tracks] == ['counts', 'signal',
		'dense']
	assert [track['dtype'] for track in reader.tracks] == ['uint16', 'float32',
		'uint32']
	assert reader.chrom_sizes == CHROM_SIZES
	assert reader.tile == 1024

	rng = numpy.random.default_rng(11)
	chroms, starts = random_windows(rng, 300, 500)
	expected = read_bigwig(bigwigs, chroms, starts, 500)
	assert_identical(read_figwig(out, chroms, starts, 500, dtype='float32'),
		expected)
	for chrom, length in CHROM_SIZES.items():
		assert_identical(reader.read(chrom, [0], length, dtype='float32'),
			read_bigwig(bigwigs, chrom, [0], length))


def test_metadata_table_names_and_describes_tracks(tmp_path, bigwigs):
	table = tmp_path / 'meta.tsv'
	table.write_text("file\tname\tassay\tstrand\tdtype\n"
		"counts.bw\tK562 ATAC\tATAC-seq\t+\tuint32\n"
		"{}\t\tDNase-seq\t\t\n"
		"dense.bigwig\tdense\tpredictions\t-\t\n".format(bigwigs[1]))
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out, '-m', str(table), '-g', 'hg38', '--groups', '1',
		'-l', '1'] + bigwigs)

	reader = FigWigReader(out)
	assert reader.genome == 'hg38'
	assert [track['name'] for track in reader.tracks] == ['K562 ATAC', 'signal',
		'dense']
	assert [track['dtype'] for track in reader.tracks] == ['uint32', 'float32',
		'uint32']
	assert [track['group'] for track in reader.tracks] == [0, 1, 2]
	assert reader.tracks[0]['assay'] == 'ATAC-seq' and reader.tracks[0][
		'strand'] == '+'
	assert reader.tracks[1]['assay'] == 'DNase-seq' and 'strand' not in \
		reader.tracks[1]
	assert 'file' not in reader.tracks[0]


def test_csv_table(tmp_path, bigwigs):
	table = tmp_path / 'meta.csv'
	table.write_text("path,cell\ncounts.bw,K562\nsignal.bigWig,HepG2\n")
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out, '-m', str(table)] + bigwigs[:2])
	assert [track['cell'] for track in FigWigReader(out).tracks] == ['K562',
		'HepG2']


def test_rows_sharing_a_base_name_are_told_apart_by_their_paths(tmp_path,
		bigwigs, monkeypatch):
	"""A path spelled another way than in the table is still that file, and
	not another file of the same base name."""

	for name, source in (('d1', bigwigs[0]), ('d2', bigwigs[2])):
		(tmp_path / name).mkdir()
		(tmp_path / name / 'x.bw').write_bytes(pathlib.Path(source).read_bytes())
	table = tmp_path / 'meta.tsv'
	table.write_text("file\tname\nd1/x.bw\tone\nd2/x.bw\ttwo\n")
	monkeypatch.chdir(tmp_path)
	for given in ('d2/x.bw', './d2/x.bw', 'd1/../d2/x.bw', str(tmp_path / 'd2' /
			'x.bw')):
		main(['bw2fw', '-o', 'out.fw', '--force', '-m', str(table), given])
		assert FigWigReader('out.fw').tracks[0]['name'] == 'two', given


def test_table_without_a_row_for_an_input_fails(tmp_path, bigwigs):
	table = tmp_path / 'meta.tsv'
	table.write_text("file\tcell\ncounts.bw\tK562\n")
	with pytest.raises(SystemExit, match="has no row for"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-m', str(table)] +
			bigwigs[:2])

	table.write_text("file\tcell\ncounts.bw\tK562\textra\n")
	with pytest.raises(SystemExit, match="expected 2 columns"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-m', str(table)] +
			bigwigs[:1])

	table.write_text("")
	with pytest.raises(SystemExit, match="needs a header row"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-m', str(table)] +
			bigwigs[:1])

	table.write_text("file\tfile\ncounts.bw\tK562\n")
	with pytest.raises(SystemExit, match="name each column once"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-m', str(table)] +
			bigwigs[:1])


def test_sizes_file_sets_the_chromosomes(tmp_path, bigwigs):
	sizes = tmp_path / 'sizes.txt'
	sizes.write_text("chr2\t120000\nchrZ\t5000\n")
	out = str(tmp_path / 'out.fw')
	with pytest.warns(UserWarning, match="not in the sizes file"):
		main(['bw2fw', '-o', out, '-s', str(sizes)] + bigwigs[:1])
	reader = FigWigReader(out)
	assert reader.chrom_sizes == {'chr2': 120_000, 'chrZ': 5000}
	assert_identical(reader.read('chr2', [0], 120_000, dtype='float32'),
		read_bigwig(bigwigs[0], 'chr2', [0], 120_000)[:, None])
	numpy.testing.assert_array_equal(reader.read('chrZ', [0], 5000), 0)


def test_bigwigs_must_agree_on_lengths(tmp_path, bigwigs, dense_bw):
	with pytest.raises(SystemExit, match="length of"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), bigwigs[0], dense_bw[0]])


def test_declared_dtype(tmp_path, bigwigs):
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out, '--dtype', 'uint16', bigwigs[0]])
	assert FigWigReader(out).tracks[0]['dtype'] == 'uint16'
	with pytest.raises(SystemExit, match="not an integer"):
		main(['bw2fw', '-o', out, '--force', '--dtype', 'uint16', bigwigs[1]])
	assert FigWigReader(out).tracks[0]['dtype'] == 'uint16'


def test_existing_output_is_refused_without_force(tmp_path, bigwigs):
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out] + bigwigs[:2])
	with pytest.raises(SystemExit, match="exists; --append adds tracks to it, "
			"and --force writes over it"):
		main(['bw2fw', '-o', out, bigwigs[2]])
	assert len(FigWigReader(out).tracks) == 2
	main(['bw2fw', '-o', out, '--force', bigwigs[2]])
	assert len(FigWigReader(out).tracks) == 1
	with pytest.raises(SystemExit, match="-p"):
		main(['bw2fw', '-o', out, '--force', '-p', '0', bigwigs[2]])


def test_chromosomes_absent_from_a_bigwig_are_zero(tmp_path, bigwigs):
	"""A bigWig without a chromosome that another has gives zeros there,
	without a warning escaping."""

	short = str(tmp_path / 'short.bw')
	write_bigwig(short, {'chr1': 300_000}, 'chr1', [10], [[3.0]], zooms=0)
	out = str(tmp_path / 'out.fw')
	main(['bw2fw', '-o', out, bigwigs[0], short])
	reader = FigWigReader(out)
	assert reader.chrom_sizes == CHROM_SIZES
	numpy.testing.assert_array_equal(reader.read('chr2', [0], 1000,
		tracks='short'), 0)
	assert reader.read('chr1', [10], 1, tracks='short')[0, 0] == 3


def test_missing_input_fails(tmp_path):
	with pytest.raises(SystemExit, match="is not a file"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), str(tmp_path / 'no.bw')])


def test_sizes_sharing_no_chromosome_are_refused(tmp_path, bigwigs):
	"""A sizes file with none of a bigWig's chromosomes, another assembly's
	or names without the chr prefix, would drop every value: an error that
	names both sides, not an empty file with a warning."""

	sizes = tmp_path / 'other.sizes'
	sizes.write_text('chrZ\t1000\n1\t2000\n')
	with pytest.raises(SystemExit, match="none of the chromosomes of .* is in "
			"the sizes file: it has chr1.*and the sizes have chrZ, 1"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-s', str(sizes),
			bigwigs[0]])
	assert not (tmp_path / 'out.fw').exists()


def test_bad_arguments_fail_cleanly(tmp_path, bigwigs):
	with pytest.raises(SystemExit, match="power of two"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-t', '100', bigwigs[0]])
	with pytest.raises(SystemExit, match="level must be"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-l', '99', bigwigs[0]])


def test_helpers(bigwigs):
	assert figwig.bw2fw._track_name('/a/b/x.bw') == 'x'
	assert figwig.bw2fw._track_name('x.bigWig') == 'x'
	assert figwig.bw2fw._track_name('x.txt') == 'x.txt'
	tracks = figwig.bw2fw._tracks_from_table(bigwigs, None, 'uint8')
	assert tracks == [{'name': 'counts', 'dtype': 'uint8'}, {'name': 'signal',
		'dtype': 'uint8'}, {'name': 'dense', 'dtype': 'uint8'}]


def test_command_line(tmp_path, bigwigs):
	out = str(tmp_path / 'out.fw')
	result = subprocess.run([sys.executable, '-m', 'figwig', 'bw2fw', '-o', out,
		'-v'] + bigwigs, env=ENV, capture_output=True, text=True, timeout=600)
	assert result.returncode == 0, result.stderr
	assert 'group 1 of 1' in result.stderr
	assert len(FigWigReader(out).tracks) == 3


def test_sizes_must_agree_with_the_bigwigs(tmp_path, bigwigs):
	sizes = tmp_path / 'sizes.txt'
	sizes.write_text("chr1\t5000\nchr2\t130000\nchrM\t70\n")
	with pytest.raises(SystemExit, match="on one assembly"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-s', str(sizes)] +
			bigwigs[:1])


def test_nan_intervals_are_kept(tmp_path):
	"""An interval whose value is NaN is NaN in the figwig file, and with
	--missing nan the bases no interval covers are NaN too."""

	from .writers import write_bigwig
	bw = tmp_path / 'n.bw'
	write_bigwig(bw, {'chr1': 300}, [('chr1', 10, 20, float('nan')), ('chr1',
		100, 110, 2.0), ('chr1', 200, 210, 0.0)])
	bw = str(bw)
	out = str(tmp_path / 'n.fw')
	main(['bw2fw', '-o', out, bw])
	y = FigWigReader(out).read('chr1', [0], 300, tracks=0)[0]
	assert numpy.isnan(y[10:20]).all() and y[100] == 2 and y[0] == 0
	assert FigWigReader(out).tracks[0]['dtype'] == 'float32'
	main(['bw2fw', '-o', out, '--force', '--missing', 'nan', bw])
	y = FigWigReader(out).read('chr1', [0], 300, tracks=0)[0]
	assert numpy.isnan(y[:100]).all() and y[200] == 0 and y[100] == 2


@pytest.mark.skipif(sys.platform == 'win32', reason="pyBigWig does not build")
def test_a_bigwig_with_infinite_values_is_refused(tmp_path):
	"""ENCODE's signal p-value bigWigs can hold inf; bw2fw refuses them with a
	message, since no figwig file holds an infinite value."""

	import pyBigWig
	bw = str(tmp_path / 'inf.bw')
	handle = pyBigWig.open(bw, 'w')
	handle.addHeader([('chr1', 1000)])
	handle.addEntries(['chr1', 'chr1', 'chr1'], [10, 20, 30], ends=[11, 21, 31],
		values=[1.0, float('inf'), 2.0])
	handle.close()
	assert numpy.isinf(read_bigwig(bw, ['chr1'], [0], 40)[0]).any()
	out = str(tmp_path / 'inf.fw')
	with pytest.raises(SystemExit, match="finite or NaN"):
		main(['bw2fw', '-o', out, bw])
	assert not os.path.exists(out)


def test_missing_is_recorded_for_fw2bw(tmp_path, bigwigs):
	"""The file's `missing` attribute says what bw2fw wrote for uncovered
	bases, which fw2bw follows by default."""

	out = str(tmp_path / 'm.fw')
	main(['bw2fw', '-o', out, bigwigs[0]])
	assert FigWigReader(out).attributes['missing'] == '0.0'
	main(['bw2fw', '-o', out, '--force', '--missing', 'nan', bigwigs[0]])
	assert FigWigReader(out).attributes['missing'] == 'nan'
	main(['bw2fw', '-o', out, '--force', '--missing', '-1', bigwigs[0]])
	assert FigWigReader(out).attributes['missing'] == '-1.0'


def test_append_adds_bigwigs_to_a_file(tmp_path, bigwigs):
	out = str(tmp_path / 'grow.fw')
	main(['bw2fw', '-o', out] + bigwigs[:2])
	main(['bw2fw', '-o', out, '--append'] + bigwigs[2:])
	reader = FigWigReader(out)
	assert len(reader.tracks) == 3 and [t['group'] for t in reader.tracks] == \
		[0, 0, 1]
	for i, bigwig in enumerate(bigwigs):
		assert_identical(reader.read('chr1', [0], 5000, tracks=i,
			dtype='float32'), read_bigwig(bigwig, 'chr1', [0], 5000))
	with pytest.raises(SystemExit, match="cannot be given with --append"):
		main(['bw2fw', '-o', out, '--append', '-t', '64', bigwigs[0]])
	with pytest.raises(SystemExit, match="does not exist"):
		main(['bw2fw', '-o', str(tmp_path / 'no.fw'), '--append', bigwigs[0]])


def test_missing_inputs_are_messages(tmp_path, bigwigs):
	out = str(tmp_path / 'out.fw')
	with pytest.raises(SystemExit, match="No such file|not a file|cannot"):
		main(['bw2fw', '-o', out, '-s', str(tmp_path / 'none.sizes'), bigwigs[0]])
	with pytest.raises(SystemExit, match="No such file|not a file|cannot"):
		main(['bw2fw', '-o', out, '-m', str(tmp_path / 'none.tsv'), bigwigs[0]])
	table = tmp_path / 'spaces.tsv'
	table.write_text("file name assay\n{} a ATAC\n".format(bigwigs[0]))
	with pytest.raises(SystemExit, match="one column; a table is tab-separated"):
		main(['bw2fw', '-o', out, '-m', str(table), bigwigs[0]])


def test_summary_index_is_written_when_asked(tmp_path, bigwigs, small_windows,
	watched):
	"""The default of -z is 0, so the index has one level a group, and the read of
	each chromosome alone, 2 to 19 bins of 29 in windows of 8, goes through it."""

	indexed, plain = str(tmp_path / 'indexed.fw'), str(tmp_path / 'plain.fw')
	main(['bw2fw', '-o', indexed, '--summary-index'] + bigwigs[:2])
	main(['bw2fw', '-o', plain] + bigwigs[:2])
	assert any(level.window_bins for group in read_index(indexed).groups for level in
		group.levels)
	assert read_index(plain) is None
	assert FigWigReader(indexed).tile_sums().tobytes() == \
		FigWigReader(plain).tile_sums().tobytes()
	regions, used = read_regions(indexed, watched)
	assert used and regions == read_regions(plain, watched)[0]


def test_summary_index_cannot_be_asked_of_an_append(tmp_path, bigwigs):
	out = str(tmp_path / 'grow.fw')
	main(['bw2fw', '-o', out, bigwigs[0]])
	with pytest.raises(SystemExit, match="--summary-index is not supported with "
			"--append"):
		main(['bw2fw', '-o', out, '--append', '--summary-index', bigwigs[1]])


MANY_SIZES = {'chr1': 50_003, 'chr2': 20_011, 'chrM': 16_569}


@pytest.fixture(scope='module')
def many_bigwigs(tmp_path_factory):
	"""19 different bigWigs, more than two groups of the default 8 tracks:
	per-base counts, float intervals, intervals with NaN values, and large
	integer intervals in turn, one without any data and one without data on
	chr2. Returns (paths, values), values[i][chrom] being file i's dense
	float32 values with 0 where no interval is."""

	from figwig import BigWigWriter

	directory = tmp_path_factory.mktemp('many')
	paths, values = [], []
	for i in range(19):
		rng = numpy.random.default_rng(500 + i)
		path = str(directory / 'track{:02d}.bw'.format(i))
		dense = {chrom: numpy.zeros(length, dtype=numpy.float32) for chrom,
			length in MANY_SIZES.items()}
		if i == 5:
			with BigWigWriter(path, MANY_SIZES, zooms=0):
				pass
			paths.append(path)
			values.append(dense)
			continue

		chroms, starts, ends, items = [], [], [], []
		for chrom, length in MANY_SIZES.items():
			if i == 11 and chrom == 'chr2':
				continue
			if i % 4 == 0:
				positions = numpy.sort(rng.choice(length, length // 50, replace=False))
				counts = rng.integers(1, 200, len(positions)).astype(numpy.float32)
				dense[chrom][positions] = counts
				chroms += [chrom] * len(positions)
				starts.append(positions)
				ends.append(positions + 1)
				items.append(counts)
				continue
			bounds = numpy.sort(rng.choice(length, 2 * (length // 300),
				replace=False)).reshape(-1, 2)
			if i % 4 == 1:
				interval_values = rng.normal(0, 3, len(bounds))
			elif i % 4 == 2:
				interval_values = rng.normal(5, 1, len(bounds))
				interval_values[rng.random(len(bounds)) < 0.2] = numpy.nan
			else:
				interval_values = rng.integers(1, 100_000, len(bounds))
			interval_values = interval_values.astype(numpy.float32)
			for (start, end), value in zip(bounds, interval_values):
				dense[chrom][start:end] = value
			chroms += [chrom] * len(bounds)
			starts.append(bounds[:, 0])
			ends.append(bounds[:, 1])
			items.append(interval_values)
		if i % 4 == 2:
			# figwig's writer leaves NaN values out, so pybigtools writes these.
			from . import writers
			writers.write_bigwig(path, MANY_SIZES, [(chrom, int(start), int(end), float(
				value)) for chrom, start, end, value in zip(chroms, numpy.concatenate(
				starts), numpy.concatenate(ends), numpy.concatenate(items))])
		else:
			write_bigwig(path, MANY_SIZES, chroms, numpy.concatenate(starts),
				numpy.concatenate(items), ends=numpy.concatenate(ends), zooms=0)
		paths.append(path)
		values.append(dense)
	return paths, values


def test_bigwigs_of_several_groups_cut_into_pieces(tmp_path, many_bigwigs,
		monkeypatch):
	"""19 bigWigs make groups of 8, 8 and 3 tracks, each track the values of
	its bigWig. Read in pieces of 3,000 bases as windows of 1,000, so that
	every chromosome is several pieces cut inside tiles of 1,024 bases, and
	each piece is read while the last is written, on four threads, the file
	is byte for byte the one read in a piece per chromosome on one thread."""

	paths, values = many_bigwigs
	whole = str(tmp_path / 'whole.fw')
	main(['bw2fw', '-o', whole, '-t', '1024', '-p', '1'] + paths)

	reader = FigWigReader(whole)
	assert [track['name'] for track in reader.tracks] == ['track{:02d}'.format(i)
		for i in range(19)]
	assert [track['group'] for track in reader.tracks] == [0] * 8 + [1] * 8 + \
		[2] * 3
	assert reader.chrom_sizes == MANY_SIZES
	for chrom, length in MANY_SIZES.items():
		assert_identical(reader.read(chrom, [0], length, dtype='float32')[0],
			numpy.stack([value[chrom] for value in values]))

	# A loader's random windows of every track read as they do from the bigWigs.
	rng = numpy.random.default_rng(12)
	chroms = rng.choice(list(MANY_SIZES), size=200)
	starts = rng.integers(0, [MANY_SIZES[chrom] for chrom in chroms])
	assert_identical(read_figwig(whole, chroms, starts, 1000, dtype='float32',
		n_jobs=4), read_bigwig(paths, chroms, starts, 1000, keep_nan=True))

	monkeypatch.setattr(figwig.bw2fw, '_PIECE', 3000)
	monkeypatch.setattr(figwig.bw2fw, '_PIECE_BYTES', 1)
	monkeypatch.setattr(figwig.bw2fw, '_WINDOW', 1000)
	pieces = str(tmp_path / 'pieces.fw')
	main(['bw2fw', '-o', pieces, '-t', '1024', '-p', '4'] + paths)
	with open(whole, 'rb') as a, open(pieces, 'rb') as b:
		assert a.read() == b.read()


def test_a_nonzero_missing_value_at_odd_chromosome_lengths(tmp_path):
	sizes = {'chr1': 70_000, 'chr2': 65_537}
	paths = [str(tmp_path / 'a.bw'), str(tmp_path / 'b.bw')]
	values = numpy.ones((1, 10), dtype=numpy.float32)
	write_bigwig(paths[0], sizes, ['chr1'], [0], values)
	write_bigwig(paths[1], sizes, ['chr2'], [0], values)
	out = str(tmp_path / 'm.fw')
	main(['bw2fw', '-o', out, '--missing', '2.5'] + paths)

	reader = FigWigReader(out)
	for chrom, length in sizes.items():
		y = reader.read([chrom], [0], length, dtype='float32')[0]
		for k, path in enumerate(paths):
			assert_identical(y[k], read_bigwig(path, chrom, [0], length,
				missing=2.5)[0])


def test_append_keeps_the_recorded_missing_value(tmp_path, bigwigs):
	out = str(tmp_path / 'grow.fw')
	main(['bw2fw', '-o', out, '--missing', 'nan', bigwigs[0]])
	main(['bw2fw', '-o', out, '--append', bigwigs[1]])
	reader = FigWigReader(out)
	assert reader.attributes['missing'] == 'nan'
	assert_identical(reader.read('chr1', [0], 5000, tracks=1, dtype='float32'),
		read_bigwig(bigwigs[1], 'chr1', [0], 5000, missing=numpy.nan))
	with pytest.raises(SystemExit, match='differs from the nan'):
		main(['bw2fw', '-o', out, '--append', '--missing', '0', bigwigs[2]])


def test_append_takes_a_negative_zero_as_the_recorded_zero(tmp_path, bigwigs):
	out = str(tmp_path / 'grow.fw')
	main(['bw2fw', '-o', out, bigwigs[0]])
	main(['bw2fw', '-o', out, '--append', '--missing', '-0.0', bigwigs[1]])
	assert FigWigReader(out).attributes['missing'] == '0.0'


def test_a_fasta_without_pyfaidx_names_the_extra(tmp_path, bigwigs,
		monkeypatch):
	monkeypatch.setitem(sys.modules, 'pyfaidx', None)
	fasta = tmp_path / 'g.fa'
	fasta.write_text(">chr1\nACGT\n")
	with pytest.raises(SystemExit, match=r"pip install 'figwig\[bam2bw\]'"):
		main(['bw2fw', '-o', str(tmp_path / 'out.fw'), '-s', str(fasta),
			bigwigs[0]])


def test_an_output_that_is_an_input_is_refused(tmp_path):
	path = tmp_path / 'a.bw'
	write_bigwig(path, {'chr1': 100}, 'chr1', [0], [[1.0, 2.0]])
	table = tmp_path / 'm.tsv'
	table.write_text('path\tname\na.bw\tx\n')
	before = path.read_bytes(), table.read_text()
	for output in (path, table, tmp_path / '.' / 'a.bw'):
		for flags in ([], ['--force']):
			with pytest.raises(SystemExit, match="is also an input"):
				main(['bw2fw', str(path), '-m', str(table), '-o', str(output)] + flags)
	assert (path.read_bytes(), table.read_text()) == before


@pytest.mark.parametrize('rows', [
	'a.bw\tx\na.bw\ty\n',             # a repeated row
	'one/a.bw\tx\ntwo/a.bw\ty\n',     # two files of its base name
	'{0}/a.bw\tx\n{0}/./a.bw\ty\n',   # its path in two spellings
])
def test_a_table_with_two_rows_for_an_input_is_refused(tmp_path, rows):
	path = tmp_path / 'a.bw'
	write_bigwig(path, {'chr1': 100}, 'chr1', [0], [[1.0, 2.0]])
	table = tmp_path / 'm.tsv'
	table.write_text('path\tname\n' + rows.format(tmp_path))
	with pytest.raises(SystemExit, match="has 2 rows for"):
		main(['bw2fw', str(path), '-m', str(table), '-o', str(tmp_path / 'o.fw')])
	assert not (tmp_path / 'o.fw').exists()
	# Rows of other files are no matter, and its own path comes first.
	table.write_text('path\tname\nb.bw\tp\nb.bw\tq\none/a.bw\tr\n{}\ts\n'.format(
		path))
	main(['bw2fw', str(path), '-m', str(table), '-o', str(tmp_path / 'o.fw')])
	assert FigWigReader(tmp_path / 'o.fw').tracks[0]['name'] == 's'
