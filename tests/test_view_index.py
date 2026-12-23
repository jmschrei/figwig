# test_view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""`figwig view-index`: the file it writes reads as its input does, its view
index says what "The view index" of docs/format.rst says, read by ranges
with view_reference.py, and what cannot have one is refused."""

import io
import os
import zlib

import kaitaistruct
import numpy
import pytest

from figwig import FigWigReader
from figwig import FigWigWriter
from figwig.__main__ import main
from figwig.view_index import MAX_GROUP_TRACKS

from . import format_reference
from .kaitai_figwig import Figwig
from .view_reference import View


# A chromosome of two pages of level 1, one shorter than a page that ends
# inside a bin, one without values and one shorter than a bin.
CHROMS = {'chr1': 17_500_000, 'chr2': 1_100_500, 'bare': 3_000_000, 'tiny': 700}
GROUPS = [['a', 'b', 'gaps'], ['c'], ['nothing']]
NAMES = [name for group in GROUPS for name in group]
WIDTH = 1 << 16


def write(path, tile=16384, level=6, **kwargs):
	"""Three groups whose chunks interleave, with counts, floats, NaN and
	stretches of zeros."""

	rng = numpy.random.default_rng(0)
	tracks = [{'name': name, 'dtype': 'float32' if name in ('b', 'gaps') else
		None} for name in NAMES]
	with FigWigWriter(path, CHROMS, tracks, genome='toy', tile=tile,
			groups=GROUPS, level=level, zooms=2, n_jobs=2, **kwargs) as writer:
		for chrom, length in CHROMS.items():
			if chrom == 'bare':
				continue
			starts = [0, 16 * WIDTH, 256 * WIDTH] if chrom == 'chr1' else [0]
			for start in starts:
				width = min(WIDTH, length - start)
				values = numpy.zeros((1, 5, width))
				values[0, 0] = rng.poisson(0.3, width)
				values[0, 1] = rng.normal(size=width).astype('f4')
				values[0, 2, ::7] = 0.25
				values[0, 2, 100:3000] = numpy.nan
				values[0, 3, width // 3:width // 2] = 40000
				for rows, group in (([0, 1, 2], GROUPS[0]), ([3], GROUPS[1])):
					writer.write(chrom, [start], values[:, rows], tracks=group)
	return path


class Ranges:
	"""A file read by ranges, counting the requests."""

	def __init__(self, path):
		with open(path, 'rb') as handle:
			self.data = handle.read()
		self.requests = []

	def __call__(self, offset, size):
		self.requests.append((offset, size))
		return self.data[offset:offset + size]


@pytest.fixture(scope='module', params=[(16384, 6), (1024, 0), (65536, 6)],
	ids=['tile16384', 'stored', 'tile65536'])
def pair(request, tmp_path_factory):
	"""(a file, the file `figwig view-index` writes from it)."""

	root = tmp_path_factory.mktemp('view')
	path = write(root / 'plain.fw', *request.param)
	assert len(FigWigReader(path)._groups) == 3
	out = root / 'view.fw'
	main(['view-index', str(path), str(out), '-p', '2'])
	return path, out


def assert_reads_alike(a, b):
	a, b = FigWigReader(a, verify=True), FigWigReader(b, verify=True)
	assert a.tracks == b.tracks and a.chrom_sizes == b.chrom_sizes
	assert a.genome == b.genome and a.attributes == b.attributes
	assert a.stats.tobytes() == b.stats.tobytes() and a.zooms == b.zooms
	for level in range(len(a.zooms) + 1):
		assert numpy.array_equal(a.tile_sums(level=level), b.tile_sums(level=level))
	for chrom in CHROMS:
		x, y = (r.read_entries(chroms=[chrom]) for r in (a, b))
		assert numpy.array_equal(x.positions, y.positions)
		assert numpy.array_equal(x.tracks, y.tracks)
		assert numpy.array_equal(x.values, y.values, equal_nan=True)


def test_the_file_reads_as_its_input(pair):
	assert_reads_alike(*pair)
	assert FigWigReader(pair[0])._optional == 1
	assert FigWigReader(pair[1])._optional == 5


def test_the_specifications_reader_reads_the_file(pair):
	plain, view = (format_reference.File(path) for path in pair)
	for g, (a, b) in enumerate(zip(plain.groups, view.groups)):
		assert len(b.runs) == min(len(a.runs), 1)
		for field in a.live:
			assert a.live[field].tolist() == b.live[field].tolist()
		for k in range(len(a.live['tile'])):
			assert plain.chunk(g, k) == view.chunk(g, k)


@pytest.mark.parametrize('g', range(3))
def test_pages_find_every_chunk(pair, g):
	"""The pages name the live tiles of each chromosome, with what the
	group's record says of each chunk and where it lies."""

	reader = FigWigReader(pair[1])
	index = reader._group_index(g)
	view = View(Ranges(pair[1]), g)
	assert view.chroms == CHROMS
	first = 0
	for chrom, length in CHROMS.items():
		n = -(-length // reader.tile)
		live = numpy.flatnonzero(index[0][first:first + n])
		found = view.chunks(chrom, 0, length)
		assert [chunk.tile for chunk in found] == live.tolist()
		kinds, sizes, raws, offsets, crcs = (field[first + live].tolist() for field
			in index)
		assert [chunk[1:] for chunk in found] == list(zip(kinds, offsets, sizes,
			raws, crcs))
		first += n


@pytest.mark.parametrize('level', range(3))
def test_sums_are_the_sums_of_the_bases(pair, level):
	"""Every bin of every level holds the float32 sum of its bases that are
	not NaN, a chromosome's last bin those it has."""

	reader = FigWigReader(pair[0])
	size = 1024 * 16 ** level
	for g, group in enumerate(GROUPS):
		view = View(Ranges(pair[1]), g)
		for chrom, length in CHROMS.items():
			first, sums = view.sums(chrom, 0, length, level)
			starts = numpy.arange(0, length, size)
			expected = reader.sums([chrom] * len(starts), starts, numpy.minimum(
				starts + size, length), tracks=group, nan='skip', dtype='float64')
			assert first == 0 and sums.shape == (len(group), len(starts))
			numpy.testing.assert_allclose(sums, expected.T, rtol=1e-6, atol=1e-3)


def test_a_viewer_reads_a_region_in_three_requests(pair):
	"""The first 16 KB open the file, one request brings a region's pages and
	one its chunks, at any place: over a page's edge, a chromosome's end and
	a stretch without values, which needs none."""

	reader = FigWigReader(pair[0])
	for chrom, start, end, n_requests in (('chr1', 1000, 41_000, 3),
			('chr1', (1 << 20) - 20_000, (1 << 20) + 20_000, 3),
			('chr1', 5_000_000, 5_040_000, 1), ('chr2', 0, 70_000, 3),
			('chr2', 1_080_000, 1_100_500, 1), ('bare', 0, 40_000, 1),
			('tiny', 0, 700, 3)):
		ranges = Ranges(pair[1])
		view = View(ranges)
		assert ranges.requests == [(0, 16384)]
		expected = reader.read([chrom], [start], end - start, tracks=GROUPS[0])[0]
		assert numpy.array_equal(view.bases(chrom, start, end).astype('f4'),
			expected.astype('f4'), equal_nan=True)
		assert len(ranges.requests) == n_requests, (chrom, start)


def test_kaitai_parses_the_view_index(pair):
	data = pair[1].read_bytes()
	stream = kaitaistruct.KaitaiStream(io.BytesIO(data))
	assert Figwig(stream).header.has_view_index
	head = Figwig.ViewIndex(stream).head
	assert (head.version, head.len_fixed, head.n_groups, head.length) == (1, 64, 3,
		len(data))
	assert (head.n_levels, head.bin, head.page_bins, head.factor) == (3, 1024,
		1024, 16)
	assert [(c.name, c.length) for c in head.chroms] == list(CHROMS.items())
	raw = data[128:128 + head.len_head]
	assert zlib.crc32(raw[:12] + bytes(4) + raw[16:]) == head.crc
	for g, group in enumerate(head.groups):
		view = View(Ranges(pair[1]), g)
		for field in view.group._fields:
			assert getattr(group, field) == getattr(view.group, field), field
		assert list(group.directory.lengths) == numpy.diff(view.starts).tolist()
		pages = [page for level in range(3) for chrom, length in CHROMS.items() for
			page in view.pages(chrom, 0, length, level).values()]
		at = group.pages_offset
		for length, page in zip(group.directory.lengths, pages):
			assert (length == 0) == (page is None)
			if page is not None:
				stream.seek(at)
				parsed = Figwig.ViewPage(length, group.n_tracks, stream)
				body = parsed.body
				assert parsed.crc == zlib.crc32(data[at:at + length - 4])
				assert body.chunks_start == page.chunks_start
				for field in ('tiles', 'kinds', 'sizes', 'raws', 'crcs'):
					assert list(getattr(body, field)) == getattr(page, field).tolist()
				assert body.n_bins == page.sums.shape[1]
				assert numpy.array_equal(numpy.array(body.sums, 'f4'),
					page.sums.ravel())
			at += length


def test_the_bytes_do_not_depend_on_threads(pair, tmp_path):
	main(['view-index', str(pair[0]), str(tmp_path / 'one.fw')])
	assert (tmp_path / 'one.fw').read_bytes() == pair[1].read_bytes()


def test_writing_again_in_place_gives_the_same_bytes(pair, tmp_path):
	"""A file's own view index is left out of its copy, and the output may be
	the input."""

	path = tmp_path / 'again.fw'
	path.write_bytes(pair[1].read_bytes())
	main(['view-index', str(path), str(path)])
	assert path.read_bytes() == pair[1].read_bytes()


def test_info_counts_the_view_index(pair, capsys):
	main(['info', '-b', str(pair[1])])
	fields = dict(line.split('\t')[:2] for line in capsys.readouterr(
		).out.split('\n') if '\t' in line)
	assert int(fields['view index bytes']) > 0
	assert fields['unused bytes'] == '0'
	main(['info', '-b', str(pair[0])])
	assert 'view index' not in capsys.readouterr().out


def test_an_append_leaves_the_index_as_unused_bytes(pair, tmp_path, capsys):
	path = tmp_path / 'grown.fw'
	path.write_bytes(pair[1].read_bytes())
	with FigWigWriter(path, None, ['late'], append=True) as writer:
		writer.write('tiny', [0], numpy.ones((1, 1, 700)))
	reader = FigWigReader(path, verify=True)
	assert reader._optional == 1 and len(reader.tracks) == 6
	with pytest.raises(format_reference.FormatError, match='announces none'):
		View(Ranges(path))
	main(['info', '-b', str(path)])
	assert 'view index' not in capsys.readouterr().out
	main(['view-index', str(path), str(path)])
	assert View(Ranges(path), 3).sums('tiny', 0, 700)[1].tolist() == [[700]]
	assert numpy.array_equal(FigWigReader(path).stats, reader.stats)


def test_a_summary_index_is_left_out(tmp_path, summary_signal):
	"""The offsets of a regional summary index are of the file it was written
	in, so the copy announces none, and its summaries are read whole."""

	path, out = summary_signal['positions'][1], tmp_path / 'view.fw'
	assert FigWigReader(path)._optional == 3
	main(['view-index', str(path), str(out)])
	a, b = FigWigReader(path), FigWigReader(out)
	assert b._optional == 5
	assert numpy.array_equal(a.tile_sums(), b.tile_sums())


def test_a_damaged_index_is_refused_and_not_counted(pair, tmp_path, capsys):
	"""A changed byte of the head, a directory or a page fails its checksum,
	and figwig reads the file all the same."""

	data = pair[1].read_bytes()
	view = View(Ranges(pair[1]))
	path = tmp_path / 'damaged.fw'
	for at, message in ((128 + 70, 'head'), (view.group.directory_offset + 5,
			'directory'), (view.group.pages_offset + 5, 'page')):
		damaged = bytearray(data)
		damaged[at] ^= 255
		path.write_bytes(damaged)
		with pytest.raises(format_reference.FormatError, match=message):
			View(Ranges(path)).pages('chr1', 0, 1000)
		assert_reads_alike(pair[0], path)
	damaged = bytearray(data)
	damaged[128 + 70] ^= 255
	path.write_bytes(damaged)
	main(['info', '-b', str(path)])
	assert 'view index' not in capsys.readouterr().out


def test_a_head_past_the_first_request_is_fetched(tmp_path):
	"""A genome of thousands of sequences has a head of more than 16 KB."""

	chroms = {'contig_{:05d}'.format(i): 2000 + i for i in range(1500)}
	path = tmp_path / 'contigs.fw'
	with FigWigWriter(path, chroms, ['a'], tile=1024) as writer:
		writer.write('contig_01200', [10], numpy.full((1, 1, 50), 3))
	main(['view-index', str(path), str(path)])
	ranges = Ranges(path)
	view = View(ranges)
	assert view.chroms == chroms and len(ranges.requests) > 1
	assert view.sums('contig_01200', 0, 3200)[1].tolist() == [[150, 0, 0, 0]]
	assert view.sums('contig_00003', 0, 2003)[1].tolist() == [[0, 0]]


def test_what_cannot_have_a_view_index_is_refused(tmp_path):
	path, out = str(tmp_path / 'in.fw'), str(tmp_path / 'out.fw')

	def refused(match, *flags):
		with pytest.raises(SystemExit, match=match):
			main(['view-index', path, out, *flags])
		assert sorted(os.listdir(tmp_path)) == present

	present = []
	refused('is not a file')
	present = ['in.fw']
	write(path, order='tracks')
	refused('is in track order')
	names = ['t{}'.format(i) for i in range(MAX_GROUP_TRACKS + 1)]
	with FigWigWriter(path, {'chr1': 100}, names, groups=len(names)):
		pass
	refused('has a group of 65 tracks')
	with FigWigWriter(path, {'chr1': 100}, names, groups=len(names) - 1):
		pass
	refused('-p must', '-p', '0')
	main(['view-index', path, out])
	present = ['in.fw', 'out.fw']
	refused('exists; -f writes over it')
	main(['view-index', path, out, '-f', '-v'])


def test_a_write_that_fails_leaves_nothing(pair, tmp_path, monkeypatch):
	def fail(*args):
		raise OSError('the disk is full')

	monkeypatch.setattr('figwig.view_index._copy', fail)
	with pytest.raises(SystemExit, match='the disk is full'):
		main(['view-index', str(pair[0]), str(tmp_path / 'out.fw')])
	assert os.listdir(tmp_path) == []
