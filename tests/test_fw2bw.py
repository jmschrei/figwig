# test_fw2bw.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Tests for `figwig fw2bw`, which writes a figwig file's tracks as
bigWigs, and for the round trip back through `figwig bw2fw`."""

import os
import sys
import time
import threading
import subprocess

import numpy
import pytest

import figwig.fw2bw

from figwig import BigWigReader
from figwig import FigWigReader
from figwig import FigWigWriter
from figwig import read_bigwig

from figwig.__main__ import main

from .test_figwig import CHROM_SIZES
from .test_figwig import reference_tracks
from .test_figwig import write_reference

ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
	MKL_NUM_THREADS="1")


@pytest.fixture(scope='session')
def fw(tmp_path_factory):
	path = str(tmp_path_factory.mktemp('fw') / 'reference.fw')
	write_reference(path, reference_tracks())
	return path


def expected_bigwig(ref, chrom, track):
	"""What a bigWig of this track reads as: the values, with NaN as 0 and
	float32 rounding."""

	values = numpy.nan_to_num(ref[chrom][track]).astype(numpy.float32)
	return values


def test_every_track_becomes_a_bigwig(tmp_path, fw):
	ref = reference_tracks()
	main(['fw2bw', fw, '-o', str(tmp_path / 'bw'), '-p', '2'])
	names = ['atac_plus', 'atac_minus', 'signal', 'negative', 'empty']
	assert sorted(os.listdir(tmp_path / 'bw')) == sorted([name + '.bw' for name
		in names] + ['reference.tsv'])

	for i, name in enumerate(names[:4]):
		path = str(tmp_path / 'bw' / (name + '.bw'))
		for chrom, length in CHROM_SIZES.items():
			y = read_bigwig(path, chrom, [0], length)[0]
			numpy.testing.assert_array_equal(y, expected_bigwig(ref, chrom, i))

	# A track without values gives a bigWig without data blocks, as pyBigWig
	# writes one, which reads as missing everywhere and converts back to an
	# empty track.
	empty = str(tmp_path / 'bw' / 'empty.bw')
	assert BigWigReader(empty).chrom_sizes == CHROM_SIZES
	assert (read_bigwig(empty, 'chr1', [0, 50], 100) == 0).all()
	main(['bw2fw', empty, '-o', str(tmp_path / 'empty.fw')])
	back = FigWigReader(str(tmp_path / 'empty.fw'))
	assert back.stats['nonzero'].tolist() == [0] and back.chrom_sizes == \
		CHROM_SIZES
	assert (back.read('chr1', [0], CHROM_SIZES['chr1']) == 0).all()

	with open(tmp_path / 'bw' / 'reference.tsv') as handle:
		lines = handle.read().splitlines()
	assert lines[0] == 'file\tname\tdtype\tassay\tstrand'
	assert lines[1] == 'atac_plus.bw\tatac_plus\tuint16\tATAC-seq\t+'
	assert lines[3] == 'signal.bw\tsignal\tfloat32\tDNase-seq\t'


def test_round_trip_through_bw2fw(tmp_path, fw):
	main(['fw2bw', fw, '-o', str(tmp_path / 'bw')])
	back = str(tmp_path / 'back.fw')
	bigwigs = [str(tmp_path / 'bw' / (name + '.bw')) for name in ('atac_plus',
		'atac_minus', 'signal', 'negative')]
	main(['bw2fw', '-o', back, '-m', str(tmp_path / 'bw' / 'reference.tsv'),
		'-t', '64', '-g', 'hg38'] + bigwigs)

	original, copy = FigWigReader(fw), FigWigReader(back)
	assert copy.chrom_sizes == original.chrom_sizes
	assert len(copy.tracks) == 4
	for a, b in zip(original.tracks, copy.tracks):
		assert a['name'] == b['name'] and a['dtype'] == b['dtype']
		assert a.get('assay') == b.get('assay')
		assert a.get('strand') == b.get('strand')

	for chrom, length in CHROM_SIZES.items():
		a = original.read(chrom, [0], length, tracks=[0, 1, 2, 3], dtype='float32')
		b = copy.read(chrom, [0], length, dtype='float32')
		numpy.testing.assert_array_equal(numpy.nan_to_num(a), b)


def test_tracks_and_select(tmp_path, fw):
	main(['fw2bw', fw, '-o', str(tmp_path / 'a'), '-t', 'signal', 'empty'])
	assert sorted(os.listdir(tmp_path / 'a')) == ['empty.bw', 'reference.tsv',
		'signal.bw']

	main(['fw2bw', fw, '-o', str(tmp_path / 'b'), '--select', 'assay=ATAC-seq'])
	assert sorted(os.listdir(tmp_path / 'b')) == ['atac_minus.bw',
		'atac_plus.bw', 'reference.tsv']

	main(['fw2bw', fw, '-o', str(tmp_path / 'c'), '--select', 'assay=ATAC-seq',
		'strand=-'])
	assert sorted(os.listdir(tmp_path / 'c')) == ['atac_minus.bw',
		'reference.tsv']

	with pytest.raises(SystemExit, match="not both"):
		main(['fw2bw', fw, '-o', str(tmp_path / 'd'), '--select', 'a=b', '-t',
			'signal'])
	with pytest.raises(SystemExit, match="no track has"):
		main(['fw2bw', fw, '-o', str(tmp_path / 'd'), '--select', 'assay=none'])
	with pytest.raises(SystemExit, match="KEY=VALUE"):
		main(['fw2bw', fw, '-o', str(tmp_path / 'd'), '--select', 'assay'])
	with pytest.raises(SystemExit, match="not one of the file's tracks"):
		main(['fw2bw', fw, '-o', str(tmp_path / 'd'), '-t', 'nope'])
	with pytest.raises(SystemExit, match="is not a file"):
		main(['fw2bw', str(tmp_path / 'nope.fw'), '-o', str(tmp_path / 'd')])


def test_zooms_and_level(tmp_path, fw):
	main(['fw2bw', fw, '-o', str(tmp_path / 'z'), '-t', 'atac_plus', '-z', '2',
		'-l', '1'])
	import pybigtools
	bw = pybigtools.open(str(tmp_path / 'z' / 'atac_plus.bw'))
	assert len(bw.zooms()) >= 1


def test_bigwig_name_replaces_separators():
	assert figwig.fw2bw._bigwig_name({'name': 'a/b'}) == 'a_b.bw'
	assert figwig.fw2bw._bigwig_name({'name': 'plain'}) == 'plain.bw'


def test_text():
	assert figwig.fw2bw._text('x') == 'x'
	assert figwig.fw2bw._text(3) == '3'
	assert figwig.fw2bw._text(True) == 'true'
	assert figwig.fw2bw._text(None) == ''


def test_command_line(tmp_path, fw):
	result = subprocess.run([sys.executable, '-m', 'figwig', 'fw2bw', fw, '-o',
		str(tmp_path / 'cli'), '-v'], env=ENV, capture_output=True, text=True,
		timeout=600)
	assert result.returncode == 0, result.stderr
	assert 'group 0: ' in result.stderr and 'chrM' not in result.stderr
	assert len(os.listdir(tmp_path / 'cli')) == 6
	again = ['fw2bw', fw, '-o', str(tmp_path / 'cli')]
	with pytest.raises(SystemExit, match="exists; --force writes over it"):
		main(again)
	main(again + ['--force'])


def test_failed_conversion_leaves_no_bigwig(tmp_path, fw, monkeypatch):
	"""Each bigWig is written beside its name and moved there when
	complete, so a conversion that fails leaves neither it nor its partial
	file behind."""

	import figwig.writer

	def fail(self, *args, **kwargs):
		raise ValueError("stopped part way")

	monkeypatch.setattr(figwig.writer.BigWigWriter, 'write', fail)
	out = tmp_path / 'failed'
	with pytest.raises(SystemExit, match="stopped part way"):
		main(['fw2bw', fw, '-o', str(out)])
	assert sorted(os.listdir(out)) == []


def watched_writer():
	"""(the class, the leads): a BigWigWriter whose group's first one is slowed,
	and a list that takes how many pieces each write starts past the last that
	the group's slowest bigWig finished."""

	lock = threading.Lock()
	active, leads = [], []

	class Watched(figwig.fw2bw.BigWigWriter):
		def __init__(self, *args, **kwargs):
			super().__init__(*args, **kwargs)
			self.started = self.finished = 0
			self.busy = False
			with lock:
				active.append(self)

		def write(self, *args, **kwargs):
			with lock:
				assert not self.busy, 'two writes at once'
				self.busy = True
				self.started += 1
				leads.append(self.started - min(w.finished for w in active))
				slow = self is active[0]
			if slow:
				time.sleep(0.01)
			try:
				return super().write(*args, **kwargs)
			finally:
				with lock:
					self.busy = False
					self.finished += 1

		def close(self):
			with lock:
				active.remove(self)
			return super().close()

	return Watched, leads


@pytest.mark.parametrize('ahead', [1, 3])
def test_bigwigs_written_on_their_own_threads_are_one_threads(tmp_path, fw,
		monkeypatch, ahead):
	"""Each track's bigWig, written on a thread of its own with the pieces of
	its group in order, and up to `ahead` pieces at once, has the bytes one
	thread writes, over chromosomes of many pieces: no bigWig takes two
	writes at once, and none starts a piece `ahead` past the last its
	group's slowest bigWig finished, though that one is slowed."""

	monkeypatch.setattr(figwig.fw2bw, '_PIECE', 1 << 9)
	monkeypatch.setattr(figwig.fw2bw, '_WINDOW', 1 << 7)
	monkeypatch.setattr(figwig.fw2bw, '_AHEAD', ahead)
	Watched, leads = watched_writer()
	written = []
	for threads in ('1', '4'):
		out = tmp_path / ('bw' + threads)
		with monkeypatch.context() as patch:
			if threads != '1':
				patch.setattr(figwig.fw2bw, 'BigWigWriter', Watched)
			main(['fw2bw', fw, '-o', str(out), '-p', threads])
		written.append({name: (out / name).read_bytes() for name in os.listdir(
			out)})
	assert written[0] == written[1]
	assert len(written[0]) == 6
	assert 0 < max(leads) <= ahead


def test_bigwigs_of_a_group_of_more_tracks_than_threads_take_no_more(
		tmp_path, monkeypatch):
	"""A group of more tracks than -p has its bigWigs written at most -p at a
	time, and still more than one at a time, none taking two writes at once,
	with the bytes one thread writes."""

	path = str(tmp_path / 'one_group.fw')
	write_reference(path, reference_tracks(), groups=5)
	monkeypatch.setattr(figwig.fw2bw, '_PIECE', 1 << 9)
	monkeypatch.setattr(figwig.fw2bw, '_WINDOW', 1 << 7)
	lock = threading.Lock()
	writing, most = [0], [0]

	class Counted(figwig.fw2bw.BigWigWriter):
		"""A bigWig writer that counts the writes running at once."""

		busy = False

		def write(self, *args, **kwargs):
			with lock:
				assert not self.busy, 'two writes at once'
				self.busy = True
				writing[0] += 1
				most[0] = max(most[0], writing[0])
			time.sleep(0.005)
			try:
				return super().write(*args, **kwargs)
			finally:
				with lock:
					self.busy = False
					writing[0] -= 1

	written = []
	for threads in ('1', '2'):
		out = tmp_path / ('bw' + threads)
		with monkeypatch.context() as patch:
			if threads != '1':
				patch.setattr(figwig.fw2bw, 'BigWigWriter', Counted)
			main(['fw2bw', path, '-o', str(out), '-p', threads])
		written.append({name: (out / name).read_bytes() for name in os.listdir(
			out)})
	assert written[0] == written[1]
	assert len(written[0]) == 6
	assert most[0] == 2


def test_bigwigs_of_a_group_of_as_many_tracks_as_threads_run_ahead(tmp_path,
		monkeypatch):
	"""A group of as many tracks as -p writes each track's bigWig on a
	thread of its own: the others start a second piece while a slowed one
	is still on the first."""

	path = str(tmp_path / 'one_group.fw')
	write_reference(path, reference_tracks(), groups=5)
	monkeypatch.setattr(figwig.fw2bw, '_PIECE', 1 << 9)
	monkeypatch.setattr(figwig.fw2bw, '_WINDOW', 1 << 7)
	monkeypatch.setattr(figwig.fw2bw, '_AHEAD', 2)
	Watched, leads = watched_writer()
	monkeypatch.setattr(figwig.fw2bw, 'BigWigWriter', Watched)
	main(['fw2bw', path, '-o', str(tmp_path / 'bw'), '-p', '5'])
	assert max(leads) == 2


def test_every_track_gets_its_own_file(tmp_path):
	"""The name a repeated one is given can itself be another track's."""

	path = str(tmp_path / 'c.fw')
	names = ['x_y.2', 'x/y', 'x_y']
	with FigWigWriter(path, {'chr1': 1000}, names) as writer:
		writer.write('chr1', [0], numpy.stack([numpy.full(10, k + 1) for k in
			range(3)])[None])

	main(['fw2bw', path, '-o', str(tmp_path / 'out')])
	written = sorted(str(p) for p in (tmp_path / 'out').glob('*.bw'))
	assert len(written) == 3
	assert sorted(read_bigwig(p, 'chr1', [0], 1)[0, 0] for p in written) == [1,
		2, 3]


@pytest.mark.parametrize('flags, message', [(['-l', '77'], "level must be"),
	(['-z', '-1'], "zooms")])
def test_a_writer_that_cannot_be_opened_gives_its_message(tmp_path, fw, flags,
		message):
	out = tmp_path / 'out'
	with pytest.raises(SystemExit, match=message):
		main(['fw2bw', fw, '-o', str(out)] + flags)
	assert os.listdir(out) == []


@pytest.mark.parametrize('threads', ['1', '3'])
def test_a_large_group_is_read_a_part_at_a_time(tmp_path, monkeypatch, threads):
	"""The pieces of a group shrink with its tracks, and a group of more
	tracks than are written at once takes several passes, with the bytes one
	pass of large pieces writes."""

	length, n = 5000, 23
	path = str(tmp_path / 'many.fw')
	values = numpy.random.default_rng(0).poisson(0.05, (1, n, length))
	with FigWigWriter(path, {'chr1': length, 'chr2': 300}, ['t{}'.format(i) for i
			in range(n)], groups=n, tile=64) as writer:
		writer.write('chr1', [0], values)
	monkeypatch.setattr(figwig.fw2bw, '_WINDOW', 128)

	written, shapes = [], []
	read = FigWigReader.read

	def watched(self, *args, **kwargs):
		out = read(self, *args, **kwargs)
		shapes.append(out.shape)
		return out

	monkeypatch.setattr(FigWigReader, 'read', watched)
	for name, piece_bytes, at_once in (('whole', 1 << 28, 512), ('parts', 4 *
			128 * 3 * 8, 8)):
		monkeypatch.setattr(figwig.fw2bw, '_PIECE_BYTES', piece_bytes)
		monkeypatch.setattr(figwig.fw2bw, '_TRACKS_AT_ONCE', at_once)
		shapes.clear()
		main(['fw2bw', path, '-o', str(tmp_path / name), '-p', threads])
		written.append({f: (tmp_path / name / f).read_bytes() for f in
			os.listdir(tmp_path / name)})
	assert max(shape[1] for shape in shapes) == 8
	assert max(numpy.prod(shape) * 4 for shape in shapes) <= 4 * 128 * 3 * 8
	assert len(written[0]) == n + 1 and written[0] == written[1]


@pytest.mark.skipif(sys.platform == 'win32', reason="symbolic links need a "
	"privilege on Windows")
def test_outputs_that_are_links_are_written_through(tmp_path):
	"""A bigWig's and a view index's temporary file is beside the file the
	link leads to, which may be on another disk, and takes that one's place."""

	for name in ('far', 'near'):
		(tmp_path / name).mkdir()
	path = tmp_path / 'near' / 'a.fw'
	with FigWigWriter(path, {'chr1': 100}, ['x'], groups=1) as writer:
		writer.write('chr1', [5], [[[3.0]]])
	links = [tmp_path / 'near' / name for name in ('x.bw', 'a.fw.fwi')]
	for link in links:
		(tmp_path / 'far' / link.name).write_bytes(b'old')
		link.symlink_to(tmp_path / 'far' / link.name)
	main(['fw2bw', str(path), '-o', str(tmp_path / 'near'), '--force'])
	main(['view-index', str(path), '--force'])
	for link in links:
		assert link.is_symlink() and (tmp_path / 'far' / link.name).read_bytes(
			) != b'old'
	assert sorted(os.listdir(tmp_path / 'far')) == ['a.fw.fwi', 'x.bw']


@pytest.mark.parametrize('blocked', ['c.bw', 'many.tsv'])
def test_a_failed_conversion_keeps_the_files_of_every_group(tmp_path,
		monkeypatch, blocked):
	"""A folder in the place of one output is refused before any is written,
	and a failure in the last group leaves the first group's old files."""

	path, out = str(tmp_path / 'many.fw'), tmp_path / 'out'
	with FigWigWriter(path, {'chr1': 300}, ['a', 'b', 'c'], groups=1) as writer:
		writer.write('chr1', [0], numpy.ones((1, 3, 300)))
	out.mkdir()
	for name in ('a.bw', 'b.bw'):
		(out / name).write_bytes(b'old')
	(out / blocked).mkdir()
	with pytest.raises(SystemExit, match=blocked):
		main(['fw2bw', path, '-o', str(out), '--force'])
	assert sorted(os.listdir(out)) == sorted(['a.bw', 'b.bw', blocked])

	(out / blocked).rmdir()
	read = FigWigReader.read

	def fail(self, *args, **kwargs):
		if kwargs['tracks'] == [2]:
			raise OSError('the disk is gone')
		return read(self, *args, **kwargs)

	monkeypatch.setattr(FigWigReader, 'read', fail)
	with pytest.raises(SystemExit, match='the disk is gone'):
		main(['fw2bw', path, '-o', str(out), '--force'])
	assert sorted(os.listdir(out)) == ['a.bw', 'b.bw']
	assert all((out / name).read_bytes() == b'old' for name in os.listdir(out))
