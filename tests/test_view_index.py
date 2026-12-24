# test_view_index.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""`figwig view-index`: the index it writes beside a file says what
docs/view_index.rst says, read by ranges with view_reference.py, the file is
only read, and what cannot have an index is refused."""

import hashlib
import os
import struct
import zlib

import numpy
import pytest
from kaitaistruct import BytesIO
from kaitaistruct import KaitaiStream

import figwig.bam2bw
import figwig.view_index

from figwig import FigWigReader
from figwig import FigWigWriter
from figwig import view_index
from figwig.__main__ import main
from figwig.view_index import MAX_GROUP_TRACKS
from figwig.view_index import _LIKE
from figwig.view_index import _bins
from figwig.view_index import _codes
from figwig.view_index import _drawn
from figwig.view_index import _keep_chunks

from . import format_reference
from .kaitai_view_index import FigwigViewIndex
from .view_reference import View
from .view_reference import parse_page


# A chromosome of two pages of level 1, one shorter than a page that ends
# inside a bin, one without values and one shorter than a bin.
CHROMS = {'chr1': 17_500_000, 'chr2': 1_100_500, 'bare': 3_000_000, 'tiny': 700}
GROUPS = [['a', 'b', 'gaps'], ['c'], ['nothing']]
NAMES = [name for group in GROUPS for name in group]
WIDTH = 1 << 16


def write(path, tile=16384, level=6, **kwargs):
	"""Three groups whose chunks interleave, with counts, values below 0, NaN,
	stretches of zeros and, in 'c', bins of values below 0 and of NaN alone."""

	rng = numpy.random.default_rng(0)
	tracks = [{'name': name, 'dtype': 'float32' if name in ('b', 'gaps', 'c')
		else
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
				values[0, 3, width // 2:width * 3 // 4] = -2.5
				values[0, 3, width * 3 // 4:] = numpy.nan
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
def path(request, tmp_path_factory):
	"""A file with its index beside it."""

	path = write(tmp_path_factory.mktemp('view') / 'plain.fw', *request.param)
	assert len(FigWigReader(path)._groups) == 3
	main(['view-index', str(path), '-p', '2'])
	return path


def beside(path):
	return path.with_name(path.name + '.fwi')


def view_of(path, group=0):
	return View(Ranges(beside(path)), Ranges(path), group)


def test_the_figwig_file_is_only_read(tmp_path):
	"""Its bytes and its time stay as they are, it reads the same with the
	index beside it, gone or damaged, and commands that read or write figwig
	files take no notice of the index."""

	path = write(tmp_path / 'plain.fw')
	before = path.read_bytes(), path.stat().st_mtime_ns
	expected = FigWigReader(path).read(['chr1'], [0], 90_000)
	main(['view-index', str(path), '-p', '2'])
	for damage in (None, b'damaged', b''):
		if damage is not None:
			beside(path).write_bytes(damage)
		assert (path.read_bytes(), path.stat().st_mtime_ns) == before
		reader = FigWigReader(path, verify=True)
		assert numpy.array_equal(reader.read(['chr1'], [0], 90_000), expected,
			equal_nan=True)
		format_reference.File(path)
	main(['merge', str(path), '-o', str(tmp_path / 'merged.fw')])
	assert numpy.array_equal(FigWigReader(tmp_path / 'merged.fw').read(['chr1'],
		[0], 90_000), expected, equal_nan=True)


@pytest.mark.parametrize('g', range(3))
def test_pages_find_every_chunk(path, g):
	"""The pages name the live tiles of each chromosome, with what the
	group's record says of each chunk and where it lies."""

	reader, view = FigWigReader(path), view_of(path, g)
	kinds, sizes, _, offsets, _ = reader._group_index(g)
	assert view.chroms == CHROMS
	assert view.header == path.read_bytes()[:128]
	assert (view.tile, view.codec) == (reader.tile, reader._codec)
	first = 0
	for chrom, length in CHROMS.items():
		n = -(-length // reader.tile)
		live = numpy.flatnonzero(kinds[first:first + n])
		found = view.chunks(chrom, 0, length)
		assert [chunk.tile for chunk in found] == live.tolist()
		assert [chunk[1:] for chunk in found] == list(zip(*(field[first + live
			].tolist() for field in (kinds, offsets, sizes))))
		first += n


def test_a_page_whose_chunks_lie_apart_has_a_run_for_each(tmp_path):
	"""Two groups written a tile at a time lie in turns in the file."""

	path = tmp_path / 'turns.fw'
	with FigWigWriter(path, {'chr1': 200_000}, ['a', 'b'], groups=1) as writer:
		for k in range(6):
			for track in ('a', 'b'):
				writer.write('chr1', [k * 16384], numpy.random.default_rng(k).poisson(
					2, (1, 1, 16384)), tracks=[track])
	main(['view-index', str(path)])
	view = view_of(path)
	page = view.pages('chr1', 0, 1)[0]
	assert page.run_firsts.tolist() == list(range(6))
	assert numpy.array_equal(view.bases('chr1', 9000, 90_000), FigWigReader(path
		).read(['chr1'], [9000], 81_000, tracks=['a'])[0])


@pytest.mark.parametrize('level', range(3))
def test_bins_hold_what_their_bases_do(path, level):
	"""Every bin of every level against its bases: the sum, largest and
	smallest of those that are not NaN, to the 8 bits a value keeps, and their
	number, a chromosome's last bin with the bases it has."""

	reader = FigWigReader(path)
	seen = set()
	for g, group in enumerate(GROUPS):
		view = view_of(path, g)
		size = view.bin_size(level)
		assert size in [bins * 16 ** level for bins in (1024, 4096)]
		for chrom, length in CHROMS.items():
			bases = reader.read([chrom], [0], length, tracks=group,
				dtype='float64')[0]
			n = -(-length // size)
			padded = numpy.full((len(group), n * size), numpy.nan)
			padded[:, :length] = bases
			padded = padded.reshape(len(group), n, size)
			counts = (padded == padded).sum(axis=2)
			first, bins = view.bins(chrom, 0, length, level)
			assert first == 0 and bins.sums.shape == counts.shape
			assert numpy.array_equal(bins.counts, counts)
			near = dict(rtol=2 ** -8, atol=1e-9)
			numpy.testing.assert_allclose(bins.sums, numpy.nansum(padded, axis=2),
				**near)
			empty = counts == 0
			largest = numpy.where(empty, 0, numpy.where(padded == padded, padded,
				-numpy.inf).max(axis=2))
			smallest = numpy.where(empty, 0, numpy.where(padded == padded, padded,
				numpy.inf).min(axis=2))
			numpy.testing.assert_allclose(bins.maxima, largest, **near)
			# A page without minima says only that nothing is below 0.
			numpy.testing.assert_allclose(numpy.minimum(bins.minima, 0),
				numpy.minimum(smallest, 0), **near)
			seen |= {name for name, any_of in (('empty', empty), ('below',
				largest < 0), ('partial', ~empty & (counts < size))) if any_of.any()}
			for page in view.pages(chrom, 0, length, level).values():
				if page is not None and page.minima is not None:
					seen.add('minima')
	assert {'partial', 'minima'} <= seen
	if level == 0:
		assert {'empty', 'below'} <= seen


def test_a_page_holds_minima_and_counts_only_where_they_say_something(tmp_path):
	"""The first page has neither, the second values below 0, the third NaN."""

	path = tmp_path / 'fields.fw'
	with FigWigWriter(path, {'chr1': 3 << 20}, [{'name': 'a', 'dtype':
			'float32'}]) as writer:
		for k, value in enumerate((3, -3, numpy.nan)):
			row = numpy.random.default_rng(k).normal(9, 1, (1, 1, 1 << 20))
			row[0, 0, 5000] = value
			writer.write('chr1', [k << 20], row)
	main(['view-index', str(path)])
	view = view_of(path)
	pages = view.pages('chr1', 0, 3 << 20)
	assert [(page.minima is not None, page.counts is not None) for page in
		pages.values()] == [(False, False), (True, False), (False, True)]
	assert pages[1].minima[0, 4] == -3 and pages[1].minima[0, 5] > 0
	assert pages[2].counts[0, 3:6].tolist() == [1024, 1023, 1024]


def test_codes_round_to_the_nearest():
	"""A sum is the nearest float32 whose lower 16 bits are 0, and the
	largest stay finite."""

	largest = float(numpy.finfo('f4').max)
	values = numpy.array([0, 1, -1, 255, 256, 257, 1.00390625, -3.3, 1e-20, 511.9,
		largest, -largest, 1e300, -1e300])
	read = (_codes(values).astype('<u4') << 16).view('<f4').astype('f8')
	assert read[:6].tolist() == [0, 1, -1, 255, 256, 258]
	near = values[:10]
	assert (numpy.abs(read[:10] - near) <= numpy.abs(near) * 2 ** -8).all()
	assert numpy.isfinite(read).all()
	assert (numpy.abs(read[10:]) > 3.38e38).all()


def test_a_sum_past_every_float_is_the_largest():
	"""Infinities stand for no value in the largest and smallest alone."""

	kept = numpy.array([[[numpy.inf, 0]], [[1.7e308, -numpy.inf]], [[0,
		numpy.inf]], [[0, 1024]]])
	assert _drawn(kept)[:, 0].tolist() == [[0x7f7f, 0], [0x7f7f, 0], [0, 0]]


def test_bins_are_wider_where_the_bases_take_few_bytes(tmp_path):
	"""1,024 bases a bin in a file of many bytes a base, 4,096 in one of few,
	and less where a page would hold more than 65,536 tiles."""

	def bin_of(density, tile=16384):
		path = tmp_path / 'track.fw'
		values = numpy.random.default_rng(0).normal(size=(1, 1, 1 << 20))
		values *= numpy.random.default_rng(1).random(1 << 20) < density
		with FigWigWriter(path, {'chr1': 1 << 20}, ['a'], tile=tile) as writer:
			writer.write('chr1', [0], values)
		main(['view-index', str(path), '--force'])
		return view_of(path).bin

	assert [bin_of(1), bin_of(0.0001), bin_of(0.0001, 64), bin_of(0.0001, 32),
		bin_of(0.0001, 16)] == [1024, 4096, 4096, 2048, 1024]


def test_a_viewer_reads_a_region_in_three_requests(path):
	"""The first 8 KB open the file, one request brings a region's pages and
	one its chunks, at any place: over a page's edge, a chromosome's end and
	a stretch without values, which needs none."""

	reader = FigWigReader(path)
	for chrom, start, end, n_requests in (('chr1', 1000, 41_000, 3),
			('chr1', (1 << 20) - 20_000, (1 << 20) + 20_000, 3),
			('chr1', 9_000_000, 9_040_000, 1), ('chr2', 0, 70_000, 3),
			('bare', 0, 40_000, 1), ('tiny', 0, 700, 3)):
		expected = reader.read([chrom], [start], end - start, tracks=GROUPS[0])[0]
		index, file = Ranges(beside(path)), Ranges(path)
		view = View(index, file)
		assert index.requests == [(0, 8192)]
		assert numpy.array_equal(view.bases(chrom, start, end).astype('f4'),
			expected.astype('f4'), equal_nan=True)
		# A page that lies on past the region has chunks and none to read.
		assert len(index.requests) + len(file.requests) in (n_requests, 2 if
			n_requests == 1 else n_requests), (chrom, start)


def test_kaitai_parses_the_view_index(path):
	"""docs/figwig_view_index.ksy, through its compiled parser, against the
	reference reader."""

	data = beside(path).read_bytes()
	index = FigwigViewIndex.from_bytes(data)
	reader = FigWigReader(path)
	assert (index.version, index.len_fixed, index.len_index) == (1, 64, len(data))
	assert (index.n_levels, index.page_bins, index.factor) == (3, 1024, 16)
	assert (index.tile, index.codec) == (reader.tile, reader._codec)
	assert index.header == path.read_bytes()[:128]
	assert [(c.name, c.length) for c in index.chroms.entries] == list(CHROMS.items())
	raw = data[:index.len_head]
	assert zlib.crc32(raw[:12] + bytes(4) + raw[16:]) == index.crc
	assert len(index.groups) == index.n_groups == 3
	present = set()
	for g, group in enumerate(index.groups):
		view = view_of(path, g)
		assert index.bin == view.bin
		for field in view.group._fields:
			assert getattr(group, field) == getattr(view.group, field), field
		lengths = numpy.diff(view.starts).tolist()
		assert [length.value for length in group.directory.lengths.values] == lengths
		pages = [page for level in (2, 1, 0) for chrom, length in CHROMS.items()
			for page in view.pages(chrom, 0, length, level).values()]
		assert len(group.pages) == len(pages)
		at = group.pages_offset
		for length, page, other in zip(lengths, pages, group.pages):
			if length == 0:
				assert page is None and not hasattr(other, 'body')
				continue
			assert other.crc == zlib.crc32(data[at:at + length - 4])
			body = other.body
			present.add(body.fields)
			for field in ('run_offsets', 'run_firsts', 'kinds'):
				assert list(getattr(body, field)) == getattr(page, field).tolist()
			assert [size.value for size in body.sizes.values] == page.sizes.tolist()
			assert body.n_bins == page.sums.shape[1]
			assert body.has_minima == (page.minima is not None)
			assert body.has_counts == (page.counts is not None)
			for field in ('sums', 'maxima') + ('minima',) * body.has_minima:
				assert [struct.unpack('<f', struct.pack('<I', code << 16))[0] for code
					in getattr(body, field)] == getattr(page, field).ravel().tolist()
			if body.has_counts:
				assert [n.value for n in body.counts.values] == page.counts.ravel(
					).tolist()
			at += length
	assert 3 in present


def test_a_reader_passes_over_fields_it_does_not_know():
	"""A later writer adds a field under a new bit, after the others."""

	def page(fields, tail):
		body = struct.pack('<IIIIII', 1, 2, 0, 0, fields, 0) + numpy.array([
			0x3f80, 0, 0x3f80, 0], '<u2').tobytes() + bytes(1) + tail
		stream = zlib.compress(body)
		return stream + struct.pack('<I', zlib.crc32(stream))

	for parsed in (parse_page(page(4, b'later'), 1), parse_page(page(0, b''), 1)):
		assert parsed.sums.tolist() == parsed.maxima.tolist() == [[1, 0]]
		assert parsed.minima is None and parsed.counts is None
	body = FigwigViewIndex.Page(len(page(4, b'later')), 1, KaitaiStream(BytesIO(
		page(4, b'later')))).body
	assert body.maxima == [0x3f80, 0] and not body.has_counts
	with pytest.raises(format_reference.FormatError, match='longer'):
		parse_page(page(0, b'later'), 1)


def test_the_bytes_do_not_depend_on_threads(path):
	digests = set()
	for cores in ('1', '2', '7'):
		main(['view-index', str(path), '--force', '-p', cores])
		digests.add(hashlib.sha256(beside(path).read_bytes()).digest())
	assert len(digests) == 1


def test_an_append_makes_the_index_stale(tmp_path):
	"""The header it holds is no longer the file's, and the command writes a
	new one."""

	path = write(tmp_path / 'grown.fw')
	main(['view-index', str(path)])
	assert view_of(path).header == path.read_bytes()[:128]
	with FigWigWriter(path, None, ['late'], append=True) as writer:
		writer.write('tiny', [0], numpy.ones((1, 1, 700)))
	assert view_of(path).header != path.read_bytes()[:128]
	main(['view-index', str(path), '--force'])
	assert view_of(path).header == path.read_bytes()[:128]
	bins = view_of(path, 3).bins('tiny', 0, 700)[1]
	assert [field.tolist() for field in bins] == [[[700]], [[1]], [[0]], [[700]]]


def test_a_damaged_index_is_refused(path):
	"""A changed byte of the head, a directory or a page fails its checksum."""

	data, view = beside(path).read_bytes(), view_of(path)
	for at, message in ((70, 'head'), (view.group.directory_offset + 5,
			'directory'), (int(view.starts[view.first_page[0, 'chr1']]) + 5, 'page')):
		damaged = Ranges(beside(path))
		damaged.data = data[:at] + bytes([data[at] ^ 255]) + data[at + 1:]
		with pytest.raises(format_reference.FormatError, match=message):
			View(damaged, Ranges(path)).pages('chr1', 0, 1000)


def test_a_head_past_the_first_request_is_fetched(tmp_path):
	"""A genome of thousands of sequences has a head of more than 8 KB."""

	chroms = {'contig_{:05d}'.format(i): 2000 + i * 7919 % 9973 for i in
		range(3000)}
	path = tmp_path / 'contigs.fw'
	with FigWigWriter(path, chroms, ['a'], tile=1024) as writer:
		writer.write('contig_01200', [10], numpy.full((1, 1, 50), 3))
	main(['view-index', str(path)])
	ranges = Ranges(beside(path))
	view = View(ranges, Ranges(path))
	assert view.chroms == chroms and len(ranges.requests) > 1
	assert view.bins('contig_01200', 0, 100)[1].sums[0, 0] == 150
	assert view.bins('contig_00003', 0, 100)[1].sums[0, 0] == 0


def test_what_cannot_have_a_view_index_is_refused(tmp_path):
	path = str(tmp_path / 'in.fw')

	def refused(match, *flags):
		with pytest.raises(SystemExit, match=match):
			main(['view-index', path, *flags])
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
	main(['view-index', path, '-v'])
	present = ['in.fw', 'in.fw.fwi']
	refused('in.fw.fwi exists; --force writes over it')
	main(['view-index', path, '--force'])
	assert sorted(os.listdir(tmp_path)) == present


def test_a_write_that_fails_leaves_the_index_that_was_there(path, monkeypatch):
	def fail(*args):
		raise OSError('the disk is full')

	present, before = sorted(os.listdir(path.parent)), beside(path).read_bytes()
	monkeypatch.setattr('figwig.view_index.os.replace', fail)
	with pytest.raises(SystemExit, match='the disk is full'):
		main(['view-index', str(path), '--force'])
	assert sorted(os.listdir(path.parent)) == present
	assert beside(path).read_bytes() == before


def test_a_file_written_again_meanwhile_is_refused(tmp_path, monkeypatch):
	path = write(tmp_path / 'plain.fw')
	pages = view_index._pages

	def meanwhile(*args):
		found = pages(*args)
		with FigWigWriter(path, {'chr1': 100}, ['other']):
			pass
		return found

	monkeypatch.setattr(view_index, '_pages', meanwhile)
	with pytest.raises(SystemExit, match='was rewritten while it was read'):
		main(['view-index', str(path)])
	assert os.listdir(tmp_path) == ['plain.fw']


def test_many_files_are_indexed_at_once(tmp_path, capfd):
	"""The files get the indexes they get one at a time, on any number of
	cores, and one that cannot have an index does not stop the others."""

	paths = []
	for k in range(5):
		paths.append(str(tmp_path / '{}.fw'.format(k)))
		with FigWigWriter(paths[-1], {'chr1': 5_000_000}, ['a']) as writer:
			writer.write('chr1', [k * 1_000_000], numpy.random.default_rng(k).poisson(
				1, (1, 1, 50_000)))
	indexes = []
	for cores in ('1', '3', '9'):
		main(['view-index', *paths, '-p', cores, '--force'])
		indexes.append([beside(tmp_path / '{}.fw'.format(k)).read_bytes() for k in
			range(5)])
	assert indexes[0] == indexes[1] == indexes[2]

	with pytest.raises(SystemExit, match='0.fw.fwi exists; --force writes over it'):
		main(['view-index', *paths])
	with pytest.raises(SystemExit, match='0.fw.fwi exists; --force writes over it'):
		main(['view-index', paths[0], paths[0] + '.fwi'])
	for path in paths:
		os.remove(path + '.fwi')
	with open(paths[1], 'r+b') as handle:
		handle.truncate(1000)
	for cores in ('1', '8'):
		with pytest.raises(SystemExit) as failure:
			main(['view-index', *paths, '-p', cores, '--force'])
		assert '1.fw' in str(failure.value) and '1 of 5 files have no new index.' in \
			str(failure.value)
		assert sorted(name for name in os.listdir(tmp_path) if name.endswith('.fwi')
			) == ['0.fw.fwi', '2.fw.fwi', '3.fw.fwi', '4.fw.fwi']


def _killed(path, n_jobs, verbose):
	"""Stands in for `_write_beside` in a process that the system kills."""

	os._exit(9)


def test_a_killed_process_ends_the_command(tmp_path, monkeypatch):
	"""It does not wait for an index that nothing writes any more."""

	paths = [str(write(tmp_path / '{}.fw'.format(k))) for k in range(2)]
	monkeypatch.setattr('figwig.view_index._write_beside', _killed)
	with pytest.raises(SystemExit) as failure:
		main(['view-index', *paths, '-p', '8'])
	for path in paths:
		assert path + ' has no new index: a process was killed' in str(
			failure.value)
	assert '2 of 2 files have no new index.' in str(failure.value)


KINDS = {'dense': 1, 'sparse': 2, 'matrix': 3, 'runs': 4}


def signal(kind, dtype, tracks, n):
	"""(tracks, n) values that are stored as chunks of `kind`."""

	rng = numpy.random.default_rng(3)
	large = {'uint8': 200, 'uint16': 60_000, 'uint32': 4e9, 'int8': -100,
		'int16': -30_000, 'int32': -2e9, 'float32': 0.3, 'float64': 1e-300}[dtype]
	values = rng.random((tracks, n)) * large
	if dtype not in ('float32', 'float64'):
		values = numpy.trunc(values)
	if kind == 'runs':
		values = numpy.repeat(values[:, ::500], 500, axis=1)[:, :n]
	elif kind != 'dense':
		values[rng.random((tracks, n)) > (0.0005 if kind == 'matrix' else 0.01)] = 0
	if kind == 'matrix':
		values[numpy.arange(tracks) % 16 > 0] = 0
	return values


@pytest.mark.parametrize('dtype', ['uint8', 'uint16', 'uint32', 'int8', 'int16',
	'int32', 'float32', 'float64'])
@pytest.mark.parametrize('kind', KINDS)
def test_bins_of_every_kind_and_type(tmp_path, kind, dtype):
	"""What the kernels find against numpy over the values, with NaN left out,
	for tiles longer and shorter than a bin."""

	tracks, n = 48 if kind == 'matrix' else 2, 40_000
	values = signal(kind, dtype, tracks, n)
	if dtype.startswith('float'):
		values[0, 1000:1600] = numpy.nan
	names = ['t{}'.format(i) for i in range(tracks)]
	for tile in (16384, 256):
		path = tmp_path / '{}.fw'.format(tile)
		with FigWigWriter(path, {'chr1': n}, [{'name': name, 'dtype': dtype} for
				name in names], groups=tracks, tile=tile, level=0 if kind == 'matrix'
				else 6) as writer:
			writer.write('chr1', [0], values[None])
		reader = FigWigReader(path)
		if tile == 16384:
			assert KINDS[kind] in (reader._group_index(0)[0] & 7).tolist()
		fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
		try:
			for size in (1024, 4096):
				kinds, sizes, raws, offsets, crcs = (field.astype('i8') for field in
					reader._group_index(0))
				live = numpy.flatnonzero(kinds)
				widths = numpy.full(-(-n // size), size)
				widths[-1] = n - size * (len(widths) - 1)
				kept = _bins(reader, fd, tracks, (live * tile, kinds[live].astype(
					'u1'), *(field[live] for field in (sizes, raws, offsets, crcs))),
					widths, size)
				padded = numpy.full((tracks, len(widths) * size), numpy.nan)
				padded[:, :n] = values
				padded = padded.reshape(tracks, -1, size)
				there = padded == padded
				for found, expected in zip(kept, (numpy.where(there, padded, 0).sum(
						axis=2), numpy.where(there, padded, -numpy.inf).max(axis=2),
						numpy.where(there, padded, numpy.inf).min(axis=2), widths -
						there.sum(axis=2))):
					numpy.testing.assert_allclose(found, expected, rtol=1e-6,
						atol=1e-300)
		finally:
			os.close(fd)


def test_a_chromosomes_end_is_no_data(tmp_path):
	"""A dense last tile has zeros past the chromosome's end, which are not
	among its values."""

	path = tmp_path / 'end.fw'
	values = -numpy.random.default_rng(0).integers(1, 100, 1010)
	with FigWigWriter(path, {'chr1': 1010}, ['a'], tile=64) as writer:
		writer.write('chr1', [0], values[None, None])
	assert int(FigWigReader(path)._group_index(0)[0][-1]) & 7 == KINDS['dense']
	main(['view-index', str(path)])
	bins = view_of(path).bins('chr1', 0, 1010)[1]
	assert bins.maxima.tolist() == [[values.max()]]
	assert bins.minima.tolist() == [[values.min()]]
	assert bins.counts.tolist() == [[1010]]


def test_a_corrupt_chunk_is_refused(tmp_path, monkeypatch):
	"""Whatever an inflated chunk's bytes are, the kernel stops or sums within
	its arrays, and the command says which file it was."""

	rng = numpy.random.default_rng(0)
	refused = 0
	for kind, dtype in (('sparse', 'uint8'), ('runs', 'float32'), ('matrix',
			'uint16'), ('dense', 'float32')):
		tracks = 48 if kind == 'matrix' else 2
		path = tmp_path / '{}.fw'.format(kind)
		with FigWigWriter(path, {'chr1': 16384}, ['t{}'.format(i) for i in range(
				tracks)], groups=tracks, level=0) as writer:
			writer.write('chr1', [0], signal(kind, dtype, tracks, 16384)[None])
		reader = FigWigReader(path)
		kinds, sizes, raws, offsets, _ = reader._group_index(0)
		chunk = path.read_bytes()[int(offsets[0]):int(offsets[0]) + int(sizes[0])]
		for k in range(300):
			data = numpy.frombuffer(chunk + bytes(8), dtype='u1').copy()
			data[rng.integers(0, 60 if k % 2 else len(chunk), 3)] = rng.integers(0,
				256, 3)
			length = len(chunk) if k % 3 else int(rng.integers(0, len(chunk)))
			out = numpy.zeros((tracks, 16, 5))
			code = int(kinds[0]) >> 3 & 15
			refused += _keep_chunks(_LIKE[code], code, 16384, data, numpy.array([0]), numpy.array([length]),
				kinds[:1], numpy.array([0]), 16384, tracks, 10, out) >= 0
	assert refused > 300
	monkeypatch.setattr('figwig.view_index._keep_chunks', lambda *args: 0)
	with pytest.raises(SystemExit, match='dense.fw holds a corrupt chunk'):
		main(['view-index', str(path)])


def test_a_negative_number_of_cores_counts_back_from_the_cpus(tmp_path,
		monkeypatch):
	given = []
	monkeypatch.setattr(figwig.bam2bw, '_cpu_count', lambda: 6)
	monkeypatch.setattr(figwig.view_index, '_write_all', lambda paths, n_jobs,
		verbose: given.append(n_jobs) or [])
	path = tmp_path / 'a.fw'
	path.write_bytes(b'')
	for parallel in ('3', '-1', '-2', '-9'):
		main(['view-index', str(path), '-p', parallel])
	assert given == [3, 6, 5, 1]
