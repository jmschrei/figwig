# test_bam2fw.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""Tests for `figwig bam2fw`, against `figwig bam2bw` on the same inputs.

`figwig bam2fw` counts what `figwig bam2bw` counts, so each file's tracks in
the figwig file must read as the bigWigs `figwig bam2bw` writes from that
file alone, under the same options.
"""

import argparse
import errno
import gzip
import os
import sys
import time
import subprocess

from pathlib import Path

import tempfile
import zlib

import numpy
import pytest

if sys.platform == 'win32':
	pytest.skip("pysam does not build on Windows", allow_module_level=True)

import figwig.bam2bw  # noqa: E402
import figwig.bam2fw  # noqa: E402

from figwig import BigWigReader  # noqa: E402
from figwig import FigWigReader  # noqa: E402

from figwig.__main__ import main  # noqa: E402

from .reads import write_bam  # noqa: E402
from .reads import write_chrom_sizes  # noqa: E402
from .reads import write_intervals  # noqa: E402
from .summary_files import read_regions  # noqa: E402
from .summary_reference import read_index  # noqa: E402

ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
	MKL_NUM_THREADS="1")

CHROM_SIZES = [("chr1", 1000), ("chr2", 500), ("chr3", 200)]
BAM_CHROM_SIZES = CHROM_SIZES + [("chrUN", 100)]

READS = [
	("chr1", 100, 50, False),
	("chr1", 100, 50, False),
	("chr1", 200, 30, False),
	("chr1", 300, 40, True),
	("chr1", 300, 40, True),
	("chr1", 400, 20, True),
	("chr2", 50, 25, False),
	("chr2", 80, 10, True),
	("chrUN", 10, 10, False),
]
OTHER_READS = [
	("chr1", 120, 50, False),
	("chr1", 980, 30, True),
	("chr2", 5, 25, False),
	("chr2", 490, 10, True),
	("chr3", 0, 10, False),
]
UNMAPPED = [("chr1", 500, 20)]
INTERVALS = [
	("chr1", 100, 150),
	("chr1", 100, 150),
	("chr1", 200, 230),
	("chr2", 50, 75),
	("chrUN", 10, 20),
]


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
	return tmp_path_factory.mktemp("data")


@pytest.fixture(scope="session")
def sizes(data_dir):
	return str(write_chrom_sizes(data_dir / "test.chrom.sizes", CHROM_SIZES))


@pytest.fixture(scope="session")
def bam(data_dir):
	return str(write_bam(data_dir / "test.bam", BAM_CHROM_SIZES, READS,
		unmapped=UNMAPPED))


@pytest.fixture(scope="session")
def other_bam(data_dir):
	return str(write_bam(data_dir / "other.bam", BAM_CHROM_SIZES, OTHER_READS))


@pytest.fixture(scope="session")
def tsv_gz(data_dir):
	return str(write_intervals(data_dir / "test.tsv.gz", INTERVALS))


def bam2bw(tmp_path, filename, sizes, *flags):
	"""`figwig bam2bw` on one file, as the bigWigs it wrote."""

	os.makedirs(tmp_path, exist_ok=True)
	name = str(tmp_path / ("bw_" + os.path.basename(filename)))
	figwig.bam2bw.main([filename, "-s", sizes, "-n", name] + list(flags),
		prog="figwig bam2bw")
	if "-u" in flags:
		return [name + ".bw"]
	return [name + ".+.bw", name + ".-.bw"]


def bam2fw(tmp_path, filenames, sizes, *flags):
	os.makedirs(tmp_path, exist_ok=True)
	name = str(tmp_path / "out")
	main(["bam2fw"] + list(filenames) + ["-s", sizes, "-n", name] + list(flags))
	return name + ".fw"


def bigwig_values(path, chrom, length):
	"""A bigWig's values over a chromosome, as zeros for a bigWig without
	data blocks, which `figwig bam2bw` writes for a strand with no counts
	and `BigWigReader` does not open."""

	reader = BigWigReader(path)
	if reader._data_index == 0:
		return numpy.zeros(length, dtype=numpy.float32)
	return reader.read(chrom, [0], length)[0]


def assert_tracks_match_bigwigs(path, names, bigwigs):
	reader = FigWigReader(path)
	for chrom, length in CHROM_SIZES:
		expected = numpy.stack([bigwig_values(bigwig, chrom, length) for bigwig
			in bigwigs])[None]
		y = reader.read(chrom, [0], length, tracks=names, dtype="float32")
		numpy.testing.assert_array_equal(y, expected)


@pytest.mark.parametrize("flags", [(), ("-u",), ("-3p",), ("-ps", "4", "-ns",
	"-5"), ("-sf", "0.5",), ("-r",), ("-sf", "2", "-r"), ("-f", "-u")])
def test_counts_what_bam2bw_counts(tmp_path, bam, sizes, flags):
	bigwigs = bam2bw(tmp_path, bam, sizes, *flags)
	path = bam2fw(tmp_path, [bam], sizes, *flags)
	names = ["test"] if "-u" in flags else ["test.+", "test.-"]
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == names
	assert reader.chrom_sizes == dict(CHROM_SIZES)
	assert_tracks_match_bigwigs(path, names, bigwigs)

	if "-sf" in flags or "-r" in flags:
		assert reader.tracks[0]["dtype"] == "float32"
	else:
		assert reader.tracks[0]["dtype"] == "uint8"
	if "-u" not in flags:
		assert reader.tracks[0]["strand"] == "+" and reader.tracks[1]["strand"] \
			== "-"
		assert [track["group"] for track in reader.tracks] == [0, 0]


@pytest.mark.parametrize("flags", [(), ("-r",)])
def test_each_file_is_its_own_tracks(tmp_path, bam, other_bam, sizes, flags):
	"""The read depth of -r is each file's own too."""

	path = bam2fw(tmp_path, [bam, other_bam], sizes, *flags)
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == ["test.+", "test.-",
		"other.+", "other.-"]
	assert [track["group"] for track in reader.tracks] == [0, 0, 1, 1]
	assert_tracks_match_bigwigs(path, ["test.+", "test.-"], bam2bw(tmp_path, bam,
		sizes, *flags))
	assert_tracks_match_bigwigs(path, ["other.+", "other.-"], bam2bw(tmp_path,
		other_bam, sizes, *flags))


def test_fragments_file(tmp_path, tsv_gz, sizes):
	path = bam2fw(tmp_path, [tsv_gz], sizes, "-f")
	assert_tracks_match_bigwigs(path, ["test.+", "test.-"], bam2bw(tmp_path,
		tsv_gz, sizes, "-f"))


def test_metadata_table(tmp_path, bam, other_bam, sizes):
	table = tmp_path / "meta.tsv"
	table.write_text("file\tname\tassay\tbiosample\n"
		"test.bam\tK562_ATAC\tATAC-seq\tK562\n"
		"{}\t\tDNase-seq\tHepG2\n".format(other_bam))
	path = bam2fw(tmp_path, [bam, other_bam], sizes, "-m", str(table), "-g",
		"hg38", "-t", "256", "--dtype", "uint16", "-l", "0")
	reader = FigWigReader(path)
	assert reader.genome == "hg38" and reader.tile == 256
	assert [track["name"] for track in reader.tracks] == ["K562_ATAC.+",
		"K562_ATAC.-", "other.+", "other.-"]
	assert reader.tracks[0]["assay"] == "ATAC-seq"
	assert reader.tracks[1]["biosample"] == "K562"
	assert reader.tracks[2]["biosample"] == "HepG2"
	assert [track["dtype"] for track in reader.tracks] == ["uint16"] * 4
	assert_tracks_match_bigwigs(path, ["K562_ATAC.+", "K562_ATAC.-"], bam2bw(
		tmp_path, bam, sizes))


def test_discarded_entries_are_reported(tmp_path, bam, sizes, capsys):
	bam2fw(tmp_path, [bam], sizes, "-ps", "700")
	out = capsys.readouterr().out
	assert "fell outside the provided chromosome sizes" in out


def test_errors(tmp_path, bam, sizes):
	with pytest.raises(SystemExit, match="Filenames must end in"):
		bam2fw(tmp_path, [str(tmp_path / "x.txt")], sizes)
	table = tmp_path / "meta.tsv"
	table.write_text("file\tcell\nnope.bam\tK562\n")
	with pytest.raises(SystemExit, match="has no row for"):
		bam2fw(tmp_path, [bam], sizes, "-m", str(table))
	with pytest.raises(SystemExit, match="outside 0 to 255"):
		bam2fw(tmp_path, [bam], sizes, "--dtype", "uint8", "-sf", "200")
	with pytest.raises(SystemExit, match="No such file|not a file|cannot"):
		bam2fw(tmp_path, [bam], str(tmp_path / "none.sizes"))
	# An input that is not a BAM, or is cut short, is pysam's message, not
	# its traceback; a path that does not exist is said to be none.
	fake = tmp_path / "fake.bam"
	fake.write_text("not a bam\n")
	with pytest.raises(SystemExit, match="does not contain alignment data"):
		bam2fw(tmp_path, [str(fake)], sizes)
	with open(bam, "rb") as handle:
		fake.write_bytes(handle.read(os.path.getsize(bam) - 40))
	with pytest.raises(SystemExit, match="truncated|cut short|EOF"):
		bam2fw(tmp_path, [str(fake)], sizes)
	with pytest.raises(SystemExit, match="none.bam is not a file"):
		bam2fw(tmp_path, [str(tmp_path / "none.bam")], sizes)
	path = bam2fw(tmp_path, [bam], sizes)
	with pytest.raises(SystemExit, match="exists; --force writes over it"):
		bam2fw(tmp_path, [bam], sizes)
	assert bam2fw(tmp_path, [bam], sizes, "--force") == path


def test_bam_header_is_checked_against_the_sizes(tmp_path, bam):
	"""A chromosome the BAM's header and the sizes both name must have one
	length, and the BAM must share a chromosome with the sizes: an hg19 BAM
	against hg38 sizes placed every read at its hg19 position, and sizes of
	other names dropped every read, both with exit 0. ``figwig bam2bw``
	warns instead, keeping bam2bw 0.5.1's behaviour."""

	other = write_chrom_sizes(tmp_path / "other.sizes", [("chr1", 1001),
		("chr2", 500)])
	with pytest.raises(SystemExit, match="aligns to a chr1 of 1,000 bases, but "
			"the sizes give it 1,001: the reads and the sizes must be on one "
			"assembly"):
		bam2fw(tmp_path, [bam], str(other))
	renamed = write_chrom_sizes(tmp_path / "renamed.sizes", [("1", 1000),
		("2", 500)])
	with pytest.raises(SystemExit, match="none of the chromosomes of .* is in "
			"the sizes: it has chr1, chr2, chr3, ... and the sizes have 1, 2"):
		bam2fw(tmp_path, [bam], str(renamed))
	# A sizes file that names some of the BAM's chromosomes, at their
	# lengths, still converts; the others' reads are left out and reported.
	subset = write_chrom_sizes(tmp_path / "subset.sizes", [("chr2", 500)])
	path = bam2fw(tmp_path, [bam], str(subset))
	assert list(FigWigReader(path).chrom_sizes) == ["chr2"]



def test_helpers():
	assert figwig.bam2fw._base_name("/a/b/x.tsv.gz") == "x"
	assert figwig.bam2fw._base_name("x.bam") == "x"
	assert figwig.bam2fw._base_name("x.other") == "x.other"
	tracks, groups = figwig.bam2fw._tracks_for_files(["a.bam", "b.bam"], None,
		True, "uint32")
	assert tracks == [{"name": "a", "dtype": "uint32"}, {"name": "b", "dtype":
		"uint32"}]
	assert groups == [["a"], ["b"]]


# --barcode-column: a fragments file as one track per cell.

FRAGMENTS = [
	("chr1", 100, 150, "AAAC-1", 2),
	("chr1", 100, 150, "AAAG-1", 1),
	("chr1", 120, 160, "AAAC-1", 1),
	("chr1", 200, 230, "CCCT-1", 1),
	("chr2", 50, 75, "AAAG-1", 3),
	("chr2", 60, 75, "AAAC-1", 1),
	("chr2", 480, 510, "CCCT-1", 1),
	("chrUN", 10, 20, "AAAC-1", 1),
]
BARCODES = ["AAAC-1", "AAAG-1", "CCCT-1"]


@pytest.fixture(scope="session")
def fragments(data_dir):
	path = data_dir / "cells.tsv"
	with open(path, "w") as handle:
		handle.write("# id=test\n#\n")
		for fields in FRAGMENTS:
			handle.write("\t".join(map(str, fields)) + "\n")
	return str(path)


@pytest.fixture(scope="session")
def fragments_gz(data_dir):
	return str(write_intervals(data_dir / "cells.tsv.gz", FRAGMENTS))


@pytest.fixture(scope="session")
def per_cell_bigwigs(tmp_path_factory, data_dir, sizes):
	"""`figwig bam2bw -f -u` on each barcode's fragments alone, per flag
	set: the oracle for a track of the per-cell file."""

	import functools

	@functools.lru_cache(maxsize=None)
	def bigwigs(flags):
		out = tmp_path_factory.mktemp("percell")
		paths = {}
		for barcode in BARCODES:
			path = write_intervals(out / (barcode + ".tsv"), [fields for fields in
				FRAGMENTS if fields[3] == barcode])
			paths[barcode] = bam2bw(out, str(path), sizes, "-u", *flags)[0]
		return paths

	return bigwigs


@pytest.mark.parametrize("flags", [("-f",), (), ("-3p",), ("-f", "-ps", "4",
	"-ns", "-5"), ("-f", "-sf", "0.5")])
def test_barcode_column_counts_each_cell(tmp_path, fragments, sizes,
		per_cell_bigwigs, flags):
	path = bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", *flags)
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == BARCODES
	assert [track["group"] for track in reader.tracks] == [0, 0, 0]
	assert "strand" not in reader.tracks[0]
	bigwigs = per_cell_bigwigs(flags)
	for barcode in BARCODES:
		assert_tracks_match_bigwigs(path, [barcode], [bigwigs[barcode]])


def test_barcode_column_read_depth_is_the_files(tmp_path, fragments, sizes):
	path = bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-f")
	scaled = bam2fw(tmp_path / "r", [fragments], sizes, "--barcode-column", "4",
		"-f", "-r")
	counts, reader = FigWigReader(path), FigWigReader(scaled)
	depth = counts.stats["sum"].sum()
	for chrom, length in CHROM_SIZES:
		expected = counts.read(chrom, [0], length, dtype="float64") / depth
		numpy.testing.assert_allclose(reader.read(chrom, [0], length,
			dtype="float64"), expected, rtol=1e-6)


def test_cells_table_picks_names_and_attributes(tmp_path, fragments, sizes,
		per_cell_bigwigs, capsys):
	table = tmp_path / "cells.csv"
	table.write_text("barcode,name,cell_type,dtype\n"
		"CCCT-1,,B,\nAAAC-1,mono_1,CD14 Mono,uint16\nGGGG-1,,T,\n")
	path = bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-f",
		"--cells", str(table), "-v")
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == ["CCCT-1", "mono_1",
		"GGGG-1"]
	assert [track["cell_type"] for track in reader.tracks] == ["B", "CD14 Mono",
		"T"]
	assert [track["dtype"] for track in reader.tracks] == ["uint8", "uint16",
		"uint8"]
	assert reader.stats["sum"][2] == 0
	bigwigs = per_cell_bigwigs(("-f",))
	assert_tracks_match_bigwigs(path, ["CCCT-1"], [bigwigs["CCCT-1"]])
	assert_tracks_match_bigwigs(path, ["mono_1"], [bigwigs["AAAC-1"]])
	out = capsys.readouterr().out
	assert "2 fragments of {} have barcodes not in --cells".format(fragments) in out
	assert "chrUN encountered in input but not in FASTA/chrom sizes." in out


def test_groups_and_several_files(tmp_path, fragments, fragments_gz, sizes):
	table = tmp_path / "files.tsv"
	table.write_text("file\tname\tsample\ncells.tsv\tA\tpbmc\ncells.tsv.gz\t\t"
		"pbmc2\n")
	path = bam2fw(tmp_path, [fragments, fragments_gz], sizes, "--barcode-column",
		"4", "-f", "--groups", "2", "-m", str(table))
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == ["A." + b for b in
		BARCODES] + ["cells." + b for b in BARCODES]
	assert [track["group"] for track in reader.tracks] == [0, 0, 1, 2, 2, 3]
	assert [track["sample"] for track in reader.tracks] == ["pbmc"] * 3 + [
		"pbmc2"] * 3
	y = reader.read("chr1", [0], 1000, dtype="float32")
	numpy.testing.assert_array_equal(y[0, :3], y[0, 3:])


@pytest.mark.parametrize("threads", ["1", "3"])
def test_several_files_in_a_group_each(tmp_path, fragments, fragments_gz, sizes,
		threads):
	# Each file's cells are one group, written as already sorted entries,
	# so the second file's tracks lie at slots other than their ids.
	table = tmp_path / "files.tsv"
	table.write_text("file\tname\ncells.tsv\tA\ncells.tsv.gz\tB\n")
	path = bam2fw(tmp_path, [fragments, fragments_gz], sizes, "--barcode-column",
		"4", "-f", "-p", threads, "-m", str(table))
	reader = FigWigReader(path)
	assert [track["group"] for track in reader.tracks] == [0, 0, 0, 1, 1, 1]
	y = reader.read("chr1", [0], 1000, dtype="float32")
	assert y.sum() > 0
	numpy.testing.assert_array_equal(y[0, :3], y[0, 3:])
	numpy.testing.assert_array_equal(reader.stats["sum"][:3], reader.stats[
		"sum"][3:])


def test_threads_and_units_give_the_same_file(tmp_path, fragments, fragments_gz,
		sizes, monkeypatch):
	one = bam2fw(tmp_path / "one", [fragments], sizes, "--barcode-column", "4",
		"-f", "-p", "1")
	# Units of 64 bytes of text, so that barcodes are found across units
	# and numbered afterwards.
	monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BYTES", 64)
	units = bam2fw(tmp_path / "units", [fragments], sizes, "--barcode-column",
		"4", "-f", "-p", "3")
	# A plain-gzip file is read as a stream whatever -p is.
	stream = bam2fw(tmp_path / "gz", [fragments_gz], sizes, "--barcode-column",
		"4", "-f", "-p", "3")
	assert Path(one).read_bytes() == Path(units).read_bytes()
	assert [t["name"] for t in FigWigReader(stream).tracks] == BARCODES
	reader, other = FigWigReader(one), FigWigReader(stream)
	numpy.testing.assert_array_equal(reader.stats["sum"], other.stats["sum"])


def test_barcode_column_errors(tmp_path, fragments, bam, sizes):
	with pytest.raises(SystemExit, match="column number from 4"):
		bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "2")
	with pytest.raises(SystemExit, match="reads BED/tsv files of fragments"):
		bam2fw(tmp_path, [bam], sizes, "--barcode-column", "4")
	with pytest.raises(SystemExit, match="does not hold a chromosome, a start, "
			"an end and a barcode in column 6"):
		bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "6")
	table = tmp_path / "cells.tsv"
	table.write_text("barcode\nAAAC-1\nAAAC-1\n")
	with pytest.raises(SystemExit, match="lists a barcode more than once"):
		bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "--cells",
			str(table))
	elsewhere = tmp_path / "elsewhere.tsv"
	elsewhere.write_text("chrZ\t1\t5\tAAAC-1\n")
	with pytest.raises(SystemExit, match=r"1 of the 1 lines of .* \(100%\) are "
			r"on chromosomes not in .*, and were left out: chrZ \(1\)\."):
		bam2fw(tmp_path, [str(elsewhere)], sizes, "--barcode-column", "4")
	table.write_text("barcode\nTTTT-1\n")
	path = bam2fw(tmp_path / "listed", [fragments], sizes, "--barcode-column",
		"4", "--cells", str(table))
	assert FigWigReader(path).stats["sum"].tolist() == [0]
	bad = tmp_path / "bad.tsv"
	bad.write_text("chr1\t100\tx\tAAAC-1\n")
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		bam2fw(tmp_path, [str(bad)], sizes, "--barcode-column", "4")
	bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-ps", "700",
		"-f")


def test_barcode_column_discards_and_reports(tmp_path, fragments, sizes, capsys):
	path = bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-f")
	out = capsys.readouterr().out
	assert "1 entries fell outside the provided chromosome sizes" in out
	assert "chr2: 1" in out
	reader = FigWigReader(path)
	assert reader.read("chr2", [480], 20, tracks="CCCT-1")[0, 0] == 1


def test_key_packing_with_many_chromosomes(tmp_path):
	"""The key holds the chromosome above the cell above the position; 3,000
	chromosomes take 12 bits of it, and the counts must still land on the
	right chromosome, cell and base."""

	chrom_sizes = [("c{}".format(k), 50_000) for k in range(3000)]
	sizes = str(write_chrom_sizes(tmp_path / "many.chrom.sizes", chrom_sizes))
	rng = numpy.random.default_rng(0)
	rows = []
	for _ in range(2000):
		chrom = "c{}".format(rng.integers(3000))
		start = int(rng.integers(49_000))
		rows.append((chrom, start, start + 100, "B{}".format(rng.integers(50))))
	path = write_intervals(tmp_path / "many.tsv", rows)
	out = bam2fw(tmp_path, [str(path)], sizes, "--barcode-column", "4", "-f")
	reader = FigWigReader(out)
	names = [track["name"] for track in reader.tracks]
	assert names == list(dict.fromkeys(barcode for *_, barcode in rows))
	chosen = set(rng.choice(3000, 20, replace=False).tolist()) | {int(
		rows[0][0][1:])}
	expected = {k: numpy.zeros((50, 50_000), dtype=numpy.int64) for k in chosen}
	totals = numpy.zeros(50, dtype=numpy.int64)
	for chrom, start, end, barcode in rows:
		totals[names.index(barcode)] += 2
		if int(chrom[1:]) in chosen:
			expected[int(chrom[1:])][names.index(barcode), [start, end - 1]] += 1
	for k in chosen:
		y = reader.read("c{}".format(k), [0], 50_000, dtype="int64")[0]
		numpy.testing.assert_array_equal(y, expected[k])
	numpy.testing.assert_array_equal(reader.stats["sum"], totals)


def test_too_many_cells_for_the_key(tmp_path, fragments, sizes, monkeypatch):
	"""With 3 chromosomes the key keeps 2 bits for them; 37 key bits leave 3
	for the cell, so 8 cells."""

	import figwig._cells

	monkeypatch.setattr(figwig._cells, "_KEY_BITS", 37)
	rows = [("chr1", 10 * k, 10 * k + 5, "B{}".format(k)) for k in range(9)]
	path = str(write_intervals(tmp_path / "nine.tsv", rows))
	with pytest.raises(SystemExit, match="holds more than 8 barcodes"):
		bam2fw(tmp_path, [path], sizes, "--barcode-column", "4")
	table = tmp_path / "cells.tsv"
	table.write_text("barcode\n" + "".join("B{}\n".format(k) for k in range(9)))
	with pytest.raises(SystemExit, match="--cells lists 9 barcodes, more than "
			"the 8"):
		bam2fw(tmp_path, [path], sizes, "--barcode-column", "4", "--cells",
			str(table))
	out = bam2fw(tmp_path, [str(write_intervals(tmp_path / "eight.tsv",
		rows[:8]))], sizes, "--barcode-column", "4")
	assert len(FigWigReader(out).tracks) == 8


@pytest.mark.parametrize("with_cells", [False, True])
@pytest.mark.parametrize("n_chroms", [1, 2, 3, 4, 8, 9, 32, 33])
def test_barcode_column_keeps_every_chromosome(tmp_path, n_chroms, with_cells):
	"""A key's chromosome part is the slot shifted past the cell and the
	position, and the cuts between chromosomes include one past the last
	slot, which is 2**63 and wraps in int64 when the number of chromosomes
	is a power of two (issue 37). Every chromosome has its own counts."""

	chroms = ["chr{}".format(i + 1) for i in range(n_chroms)]
	sizes = str(write_chrom_sizes(tmp_path / "sizes.txt", [(chrom, 1000) for
		chrom in chroms]))
	rows = []
	for i, chrom in enumerate(chroms):
		rows += [(chrom, 100 + 10 * j, 200 + 10 * j, "AAAC-1") for j in
			range(i % 3 + 1)]
		rows += [(chrom, 300, 400, "CCCG-1")] * (i % 2 + 1)
	fragments = str(write_intervals(tmp_path / "fragments.tsv", rows))
	flags = ["--barcode-column", "4", "-f", "-u"]
	if with_cells:
		table = tmp_path / "cells.tsv"
		table.write_text("barcode\nAAAC-1\nCCCG-1\n")
		flags += ["--cells", str(table)]

	path = bam2fw(tmp_path, [fragments], sizes, *flags)
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == ["AAAC-1", "CCCG-1"]
	for i, chrom in enumerate(chroms):
		y = reader.read([chrom], [0], 1000, dtype="int64")[0]
		# Each end of a fragment counts once, so two per fragment.
		assert y.sum(axis=1).tolist() == [2 * (i % 3 + 1), 2 * (i % 2 + 1)], chrom


def test_malformed_fragments_files(tmp_path, sizes):
	import pysam

	def convert(name, text, *flags, binary=False):
		path = tmp_path / name
		if binary:
			path.write_bytes(text)
		else:
			path.write_text(text)
		return bam2fw(tmp_path / name.replace(".", "_"), [str(path)], sizes,
			"--barcode-column", "4", "-f", *flags)

	with pytest.raises(SystemExit, match="no fragment of .* was counted: the "
			"file holds none"):
		convert("empty.tsv", "")
	with pytest.raises(SystemExit, match="the file holds none"):
		convert("comments.tsv", "# id=x\n#\n\n")
	out = convert("crlf.tsv", "chr1\t100\t150\tAAAC-1\t1\r\nchr1\t200\t250\t"
		"AAAG-1\t2\r\n")
	assert FigWigReader(out).stats["sum"].tolist() == [2, 2]
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		convert("utf8.tsv", b"chr1\t100\t150\tAAAC\xc3\xa9-1\t1\n", binary=True)
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		convert("huge.tsv", "chr1\t1000000000000000000\t150\tAAAC-1\t1\n")
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		convert("float.tsv", "chr1\t100.0\t150\tAAAC-1\t1\n")
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		convert("short.tsv", "chr1\t100\t150\n")
	with pytest.raises(SystemExit, match="does not hold a chromosome"):
		convert("bare_cr.tsv", "chr1\t100\t150\tAAAC-1\t1\rchr1\t200\t250\t"
			"AAAC-1\t1\n")
	out = convert("negative.tsv", "chr1\t-5\t3\tAAAC-1\t1\nchr1\t5\t3\tAAAC-1\t1\n")
	assert FigWigReader(out).stats["sum"].tolist() == [3]

	# A gzip file cut inside a member, plain or BGZF, and a BGZF file cut at
	# a block boundary, which lacks the empty block that ends one.
	lines = "".join("chr1\t{}\t{}\tB{}\t1\n".format(k, k + 50, k % 7) for k in
		range(20_000))
	(tmp_path / "whole.tsv").write_text(lines)
	bgzf = str(tmp_path / "whole.tsv.gz")
	pysam.tabix_compress(str(tmp_path / "whole.tsv"), bgzf)
	with open(bgzf, "rb") as handle:
		data = handle.read()
	assert len(data) > 2 * 28
	# Without its end block, a BGZF file is refused before it is read; the
	# cut inside a member is what the gzip stream finds otherwise.
	with pytest.raises(SystemExit, match="ends without the empty block that "
			"ends a BGZF file, so it was cut short"):
		convert("half.tsv.gz", data[:len(data) // 2], binary=True)
	with pytest.raises(SystemExit, match="ends without the empty block"):
		convert("blocks.tsv.gz", data[:-28], "-p", "2", binary=True)
	with pytest.raises(SystemExit, match="is cut short, or is not a gzip file"):
		convert("half_marked.tsv.gz", data[:len(data) // 2] + data[-28:],
			binary=True)
	with pytest.raises(SystemExit, match="is cut short, or is not a gzip file"):
		convert("half_marked.tsv.gz", data[:len(data) // 2] + data[-28:], "-p",
			"2", binary=True)
	import gzip
	plain = gzip.compress(lines.encode())
	with pytest.raises(SystemExit, match="is cut short, or is not a gzip file"):
		convert("plain.tsv.gz", plain[:len(plain) // 2], binary=True)
	with pytest.raises(SystemExit, match="is cut short, or is not a gzip file"):
		convert("garbage.tsv.gz", b"\x1f\x8b\x08\x00" + bytes(100), binary=True)


def test_bgzf_blocks_as_units(tmp_path, sizes, monkeypatch):
	"""A BGZF file of several blocks, scanned a block per unit, with lines
	cut by block ends and barcodes found in every unit."""

	import pysam

	rng = numpy.random.default_rng(1)
	rows = [("chr1", int(k), int(k) + 10, "B{}".format(rng.integers(40))) for k
		in sorted(rng.integers(0, 990, 30_000))]
	path = write_intervals(tmp_path / "blocks.tsv", rows)
	bgzf = str(tmp_path / "blocks.tsv.gz")
	pysam.tabix_compress(str(path), bgzf)
	assert os.path.getsize(bgzf) > 3 * 65_536 // 4
	one = bam2fw(tmp_path / "one", [str(path)], sizes, "--barcode-column", "4",
		"-f")
	# In units of the default size, then of a block.
	for name in ("default", "block"):
		units = bam2fw(tmp_path / name, [bgzf], sizes, "--barcode-column", "4",
			"-f", "-p", "3")
		assert Path(units).read_bytes() == Path(one).read_bytes()
		monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BLOCKS", 1)
	table = tmp_path / "cells.tsv"
	table.write_text("barcode\n" + "".join("B{}\n".format(k) for k in
		range(0, 40, 2)))
	listed = bam2fw(tmp_path / "listed", [bgzf], sizes, "--barcode-column", "4",
		"-f", "-p", "3", "--cells", str(table))
	reader, other = FigWigReader(one), FigWigReader(listed)
	names = [track["name"] for track in reader.tracks]
	numpy.testing.assert_array_equal(other.stats["sum"], reader.stats["sum"][[
		names.index("B{}".format(k)) for k in range(0, 40, 2)]])


def test_barcode_column_other_options(tmp_path, fragments, sizes):
	table = tmp_path / "cells.tsv"
	table.write_text("barcode\tname\nAAAC-1\tx\nAAAG-1\tx\n")
	with pytest.raises(SystemExit, match="x"):
		bam2fw(tmp_path / "dup", [fragments], sizes, "--barcode-column", "4",
			"--cells", str(table))
	table.write_text("barcode\nCCCT-1\nAAAC-1\n")
	path = bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-f",
		"-u", "-r", "--cells", str(table), "-z", "2", "-t", "256", "-l", "0",
		"--dtype", "float32", "-g", "hg38")
	reader = FigWigReader(path)
	assert reader.tile == 256 and reader.genome == "hg38" and reader.zooms == (
		4, 16)
	assert [track["dtype"] for track in reader.tracks] == ["float32"] * 2
	# -r divides by the depth of the cells kept: CCCT-1 and AAAC-1 together.
	plain = FigWigReader(bam2fw(tmp_path / "plain", [fragments], sizes,
		"--barcode-column", "4", "-f", "--cells", str(table)))
	depth = plain.stats["sum"].sum()
	numpy.testing.assert_allclose(reader.stats["sum"], plain.stats["sum"] / depth,
		rtol=1e-6)
	with pytest.raises(SystemExit, match="--mate_pairs only supports BAM/SAM"):
		bam2fw(tmp_path / "mp", [fragments], sizes, "--barcode-column", "4", "-mp")


def test_default_groups_stay_within_a_chunk(tmp_path, sizes, monkeypatch):
	"""Every cell of a file goes in one group unless a chunk could not hold
	the group's values, tracks times tile; then the cells are cut into the
	fewest groups that fit (64 values at a tile of 16: 4 cells each)."""

	monkeypatch.setattr(figwig.bam2fw, "_CHUNK_VALUES", 64)
	rows = [("chr1", 10 * k, 10 * k + 5, "B{}".format(k)) for k in range(10)]
	path = str(write_intervals(tmp_path / "ten.tsv", rows))
	out = bam2fw(tmp_path, [path], sizes, "--barcode-column", "4", "-t", "16")
	assert [track["group"] for track in FigWigReader(out).tracks] == [0, 0, 0, 0,
		1, 1, 1, 1, 2, 2]
	out = bam2fw(tmp_path / "three", [path], sizes, "--barcode-column", "4",
		"-t", "16", "--groups", "3")
	assert [track["group"] for track in FigWigReader(out).tracks] == [0, 0, 0,
		1, 1, 1, 2, 2, 2, 3]


def test_default_groups_are_ones_the_writer_takes():
	"""The default group of cells at any tile holds fewer than 2**29 values
	per chunk, which FigWigWriter requires."""

	for tile in (16, 1024, 16384, 65536):
		assert max(figwig.bam2fw._CHUNK_VALUES // tile, 1) * tile < 2 ** 29


def test_entries_arrive_in_the_writers_order(tmp_path, sizes):
	"""The scanner's keys sort into the order the writer encodes in, tile by
	tile and cell by cell, so bam2fw hands them over presorted; the file must
	be the one the same entries make through the sorting path, given in any
	order, and a duplicate must still be named by the position given."""

	from figwig import FigWigWriter

	rng = numpy.random.default_rng(2)
	rows = [("chr1", int(k), int(k) + 7, "B{}".format(rng.integers(30))) for k
		in sorted(rng.integers(0, 990, 5000))]
	rows += [("chr2", int(k), int(k) + 7, "B{}".format(rng.integers(30))) for k
		in sorted(rng.integers(0, 490, 2000))]
	path = str(write_intervals(tmp_path / "many.tsv", rows))
	out = bam2fw(tmp_path, [path], sizes, "--barcode-column", "4", "-f", "-t",
		"256")
	reader = FigWigReader(out)
	names = [track["name"] for track in reader.tracks]

	entries = {}
	for chrom, start, end, barcode in rows:
		for position in (start, end - 1):
			entries[(chrom, position, barcode)] = entries.get((chrom, position,
				barcode), 0) + 1
	keys = list(entries)
	rng.shuffle(keys)
	other = str(tmp_path / "shuffled.fw")
	with FigWigWriter(other, CHROM_SIZES, names, tile=256, level=1,
			groups=len(names)) as writer:
		for chrom in ("chr1", "chr2"):
			these = [key for key in keys if key[0] == chrom]
			writer.write_sparse(chrom, [key[1] for key in these], [key[2] for
				key in these], [entries[key] for key in these])
	assert Path(out).read_bytes() == Path(other).read_bytes()

	with FigWigWriter(str(tmp_path / "dup.fw"), CHROM_SIZES, ["a", "b"],
			groups=2) as writer:
		with pytest.raises(ValueError, match="entries 1 and 2 both name base 5"):
			writer.write_sparse("chr1", [3, 5, 5], [0, 1, 1], [1, 1, 1])
		writer._sorted_entries = True
		with pytest.raises(ValueError, match="entry 2 on 'chr1' is at 2000, "
				"outside the chromosome"):
			writer.write_sparse("chr1", [3, 5, 2000], [0, 1, 1], [1, 1, 1])
		writer.write_sparse("chr1", [3, 5], [0, 1], [1, 1])


def test_infinite_scale_factor_is_refused(tmp_path, fragments, sizes):
	"""The presorted hand-off promises finite values, so it is not used
	when the scale factor is not finite, and the writer refuses as it would
	any infinite value."""

	with pytest.raises(SystemExit, match="values must be finite or NaN"):
		bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-f", "-sf",
			"inf")
	path = bam2fw(tmp_path / "zero", [fragments], sizes, "--barcode-column", "4",
		"-f", "-sf", "0")
	assert FigWigReader(path).stats["sum"].tolist() == [0, 0, 0]


# --coverage: every base from a read's start to its end.

COVERAGE_READS = [
	("chr1", 100, 50, False),
	("chr1", 100, 50, False),
	("chr1", 120, 30, True),
	("chr1", 140, 40, False),
	("chr1", 980, 30, True),
	("chr2", 0, 25, False),
	("chr2", 490, 20, True),
	("chr3", 0, 10, False),
	("chrUN", 10, 10, False),
]


@pytest.fixture(scope="session")
def coverage_bam(data_dir):
	return str(write_bam(data_dir / "coverage.bam", BAM_CHROM_SIZES,
		COVERAGE_READS))


@pytest.fixture(scope="session")
def coverage_bed(data_dir):
	return str(write_intervals(data_dir / "coverage.bed", [(chrom, start, start +
		length) for chrom, start, length, _ in COVERAGE_READS]))


def pileup(pos_shift=0, neg_shift=0, stranded=True):
	"""Every base from each read's shifted start to its shifted end, per
	strand, clipped to the chromosome: the oracle for --coverage."""

	expected = {chrom: {"+": numpy.zeros(n), "-": numpy.zeros(n)} for chrom, n
		in CHROM_SIZES}
	for chrom, start, length, reverse in COVERAGE_READS:
		if chrom not in expected:
			continue
		a, b = start + pos_shift, start + length + neg_shift
		expected[chrom]["-" if reverse and stranded else "+"][max(a, 0):max(
			b, 0)] += 1
	return expected


def assert_coverage(bigwigs, expected, strands, scale=1.0):
	for chrom, length in CHROM_SIZES:
		for path, strand in zip(bigwigs, strands):
			numpy.testing.assert_array_equal(bigwig_values(path, chrom, length),
				(expected[chrom][strand] * scale).astype(numpy.float32))


@pytest.mark.parametrize("flags, shifts", [((), (0, 0)), (("-u",), (0, 0)),
	(("-ps", "4", "-ns", "-5"), (4, -5)), (("-p", "2"), (0, 0))])
def test_coverage_is_the_pileup_of_read_spans(tmp_path, coverage_bam, sizes,
		flags, shifts):
	stranded = "-u" not in flags
	bigwigs = bam2bw(tmp_path, coverage_bam, sizes, "-c", *flags)
	expected = pileup(*shifts, stranded=stranded)
	strands = ["+", "-"] if stranded else ["+"]
	assert_coverage(bigwigs, expected, strands)

	path = bam2fw(tmp_path, [coverage_bam], sizes, "-c", *flags)
	reader = FigWigReader(path)
	names = ["coverage"] if "-u" in flags else ["coverage.+", "coverage.-"]
	assert [track["name"] for track in reader.tracks] == names
	assert [track["group"] for track in reader.tracks] == list(range(len(names)))
	assert reader.tracks[0]["dtype"] == "uint8"
	assert_tracks_match_bigwigs(path, names, bigwigs)


def test_coverage_of_a_bed_file_and_of_a_sam_file(tmp_path, coverage_bam,
		coverage_bed, sizes):
	import pysam

	expected = pileup(stranded=False)
	assert_coverage(bam2bw(tmp_path, coverage_bed, sizes, "-c", "-u"), expected,
		["+"])
	assert_coverage(bam2bw(tmp_path / "threads", coverage_bed, sizes, "-c", "-u",
		"-p", "2"), expected, ["+"])
	sam = str(tmp_path / "coverage.sam")
	pysam.view("-h", "-o", sam, coverage_bam, catch_stdout=False)
	assert_coverage(bam2bw(tmp_path / "sam", sam, sizes, "-c"), pileup(),
		["+", "-"])


def test_coverage_scaling_and_depth(tmp_path, coverage_bam, sizes):
	expected = pileup()
	assert_coverage(bam2bw(tmp_path, coverage_bam, sizes, "-c", "-sf", "0.5"),
		expected, ["+", "-"], scale=0.5)
	# The depth is the reads that start inside their chromosome: every read
	# but the one on chrUN, 8.
	assert_coverage(bam2bw(tmp_path / "r", coverage_bam, sizes, "-c", "-r"),
		expected, ["+", "-"], scale=1 / 8)
	path = bam2fw(tmp_path / "fw", [coverage_bam], sizes, "-c", "-r", "-sf",
		"2")
	reader = FigWigReader(path)
	for chrom, length in CHROM_SIZES:
		y = reader.read(chrom, [0], length, dtype="float64")
		numpy.testing.assert_allclose(y[0, 0], expected[chrom]["+"] * 2 / 8)


def chunks_of(path, group):
	"""A group's kind bytes and chunks, tile by tile, wherever in the file
	they lie."""

	kinds, sizes, _, offsets, _ = FigWigReader(path)._group_index(group)
	with open(path, "rb") as handle:
		data = handle.read()
	return kinds.tolist(), [data[o:o + n] for o, n in zip(offsets.tolist(),
		sizes.tolist())]


@pytest.mark.parametrize("spacing", [0, 8, 16, 1 << 30])
@pytest.mark.parametrize("flags, shifts", [((), (0, 0)), (("-u", "-ps", "4",
	"-ns", "-5"), (4, -5)), (("-sf", "0.5"), (0, 0))])
def test_coverage_in_pieces_is_the_file_of_one_piece(tmp_path, coverage_bam,
		sizes, monkeypatch, flags, shifts, spacing):
	"""bam2fw -c on threads writes a chromosome's coverage a piece at a
	time, a whole number of tiles each, as a dense window or, for a stretch
	of pieces of few runs (here every piece, some, or none), as its runs;
	on one thread as intervals. Pieces of 64 bases over tiles of 16, which runs cross and
	some of which hold no run, give the file one piece per chromosome
	gives, byte for byte, every tile the chunk the intervals give, though
	the two groups' chunks may lie in another order, and the pileup."""

	monkeypatch.setattr(figwig.bam2fw, "_RUN_SPACING", spacing)
	flags = ("-c", "-t", "16") + flags
	intervals = bam2fw(tmp_path / "intervals", [coverage_bam], sizes, *flags)
	whole = bam2fw(tmp_path / "whole", [coverage_bam], sizes, "-p", "2", *flags)
	monkeypatch.setattr(figwig.bam2fw, "_COVERAGE_PIECE", 64)
	pieces = bam2fw(tmp_path / "pieces", [coverage_bam], sizes, "-p", "2",
		*flags)
	assert Path(whole).read_bytes() == Path(pieces).read_bytes()
	for g in range(len(FigWigReader(pieces).tracks)):
		assert chunks_of(intervals, g) == chunks_of(pieces, g)

	expected = pileup(*shifts, stranded="-u" not in flags)
	scale = 0.5 if "-sf" in flags else 1.0
	reader = FigWigReader(pieces)
	for chrom, length in CHROM_SIZES:
		y = reader.read(chrom, [0], length, dtype="float64")[0]
		for k, strand in enumerate(["+"] if "-u" in flags else ["+", "-"]):
			numpy.testing.assert_array_equal(y[k], expected[chrom][strand] * scale)


def test_coverage_mixes_runs_and_windows(tmp_path, sizes, monkeypatch):
	"""On threads, stretches of pieces of few runs between pieces of many go
	in as runs, each stretch in one call, and the others as windows; the
	file is the one a single thread writes as intervals, byte for byte."""

	monkeypatch.setattr(figwig._window, "bam2fw_window", lambda *args: None)
	reads = []
	for piece in range(15):
		if piece % 4 == 2:
			reads += [("chr1", 64 * piece + 3 * k, 2, False) for k in range(20)]
		else:
			reads.append(("chr1", 64 * piece + 5, 10, False))
	bam = str(write_bam(tmp_path / "mix.bam", BAM_CHROM_SIZES, reads))
	monkeypatch.setattr(figwig.bam2fw, "_COVERAGE_PIECE", 64)
	monkeypatch.setattr(figwig.bam2fw, "_RUN_SPACING", 32)
	calls = []
	original = figwig.bam2fw._dense_runs

	def counted(*args):
		calls.append(1)
		return original(*args)

	monkeypatch.setattr(figwig.bam2fw, "_dense_runs", counted)
	one = bam2fw(tmp_path / "one", [bam], sizes, "-c", "-u", "-t", "16")
	assert calls == []
	threaded = bam2fw(tmp_path / "threaded", [bam], sizes, "-c", "-u", "-t", "16",
		"-p", "2")
	assert len(calls) == 4
	assert Path(one).read_bytes() == Path(threaded).read_bytes()


@pytest.mark.parametrize("piece", [64, 1 << 22])
@pytest.mark.parametrize("spacing", [0, 32, 1 << 30])
@pytest.mark.parametrize("stranded", [False, True])
def test_coverage_of_several_files_on_threads_is_the_file_of_one_thread(
		tmp_path, coverage_bam, sizes, monkeypatch, piece, spacing, stranded):
	"""bam2fw -c of two files, a group per track, writes on threads the file
	one thread writes, byte for byte: a chromosome's last run may end inside
	a tile, on a tile's end or at the chromosome's end, and its last piece
	may go in as a window or as runs, and the tile it ends in is written at
	the same point of the file either way."""

	reads = [("chr1", 100, 30, False), ("chr1", 592, 16, False), ("chr2", 300, 9,
		True), ("chr2", 480, 20, False), ("chr3", 184, 16, True)]
	other = str(write_bam(tmp_path / "other.bam", BAM_CHROM_SIZES, reads))
	monkeypatch.setattr(figwig.bam2fw, "_COVERAGE_PIECE", piece)
	monkeypatch.setattr(figwig.bam2fw, "_RUN_SPACING", spacing)
	flags = ("-c", "-t", "16") + (() if stranded else ("-u",))
	one = bam2fw(tmp_path / "one", [coverage_bam, other], sizes, *flags)
	with open(one, "rb") as handle:
		expected = handle.read()
	for p in ("2", "4"):
		threaded = bam2fw(tmp_path / p, [coverage_bam, other], sizes, "-p", p,
			*flags)
		with open(threaded, "rb") as handle:
			assert handle.read() == expected


def test_coverage_reports_the_bases_clipped_away(tmp_path, coverage_bam, sizes,
		capsys):
	bam2bw(tmp_path, coverage_bam, sizes, "-c")
	out = capsys.readouterr().out
	# chr1:980+30 runs 10 bases past 1000, chr2:490+20 runs 10 past 500.
	assert "20 entries fell outside the provided chromosome sizes" in out
	assert "chr1: 10" in out and "chr2: 10" in out


def test_coverage_refuses_what_it_cannot_mean(tmp_path, coverage_bam, fragments,
		sizes):
	# argparse refuses -c with -f or -3p, with its own message on stderr.
	with pytest.raises(SystemExit):
		bam2bw(tmp_path, coverage_bam, sizes, "-c", "-f")
	with pytest.raises(SystemExit):
		bam2bw(tmp_path, coverage_bam, sizes, "-c", "-3p")
	with pytest.raises(ValueError, match="--coverage does not take --mate_pairs"):
		bam2bw(tmp_path, coverage_bam, sizes, "-c", "-mp")
	with pytest.raises(SystemExit, match="--coverage is not taken with it"):
		bam2fw(tmp_path, [fragments], sizes, "--barcode-column", "4", "-c")


def write_cigars(path, records):
	"""A BAM of one read per (chromosome, start, CIGAR string, reverse)."""

	import pysam

	header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": chrom,
		"LN": length} for chrom, length in BAM_CHROM_SIZES]}
	with pysam.AlignmentFile(path, "wb", header=header) as handle:
		for k, (chrom, start, cigar, reverse) in enumerate(records):
			read = pysam.AlignedSegment(handle.header)
			read.query_name = "r{}".format(k)
			read.reference_id = handle.get_tid(chrom)
			read.reference_start = start
			read.cigarstring = cigar
			read.flag = 16 if reverse else 0
			read.mapping_quality = 60
			read.query_sequence = "A" * read.query_length
			handle.write(read)


def test_coverage_counts_aligned_blocks(tmp_path, sizes):
	"""A spliced read covers its two exons and not the intron, a deletion is
	not covered, an insertion and soft clips consume no reference, and the
	shifts move the first base and the end: pysam's blocks, as deepTools
	counts them, from the kernel and from the pysam loop alike."""

	import pysam

	records = [("chr1", 100, "20M30N20M", False), ("chr1", 200, "10M5D10M", True),
		("chr1", 300, "5S10M3I10M5S", False), ("chr1", 400, "30M", False),
		("chr2", 10, "40I", False)]
	path = str(tmp_path / "blocks.bam")
	write_cigars(path, records)
	pysam.index(path)
	sam = str(tmp_path / "blocks.sam")
	pysam.view("-h", "-o", sam, path, catch_stdout=False)

	expected = {"+": numpy.zeros(1000), "-": numpy.zeros(1000)}
	expected["+"][100:120] += 1
	expected["+"][150:170] += 1
	expected["-"][200:210] += 1
	expected["-"][215:225] += 1
	expected["+"][300:320] += 1
	expected["+"][400:430] += 1
	for source in (path, sam):
		for strand, bigwig in zip("+-", bam2bw(tmp_path / ("out_" + os.path.basename(
				source)[-3:]), source, sizes, "-c")):
			numpy.testing.assert_array_equal(bigwig_values(bigwig, "chr1", 1000),
				expected[strand].astype(numpy.float32))
	shifted = {"+": numpy.zeros(1000), "-": numpy.zeros(1000)}
	shifted["+"][104:120] += 1
	shifted["+"][150:165] += 1
	shifted["-"][204:210] += 1
	shifted["-"][215:220] += 1
	shifted["+"][304:315] += 1
	shifted["+"][404:425] += 1
	for strand, bigwig in zip("+-", bam2bw(tmp_path / "shift", path, sizes, "-c",
			"-ps", "4", "-ns", "-5")):
		numpy.testing.assert_array_equal(bigwig_values(bigwig, "chr1", 1000),
			shifted[strand].astype(numpy.float32))
	# A shift that empties a read leaves it uncovered rather than negative.
	for strand, bigwig in zip("+-", bam2bw(tmp_path / "empty", path, sizes, "-c",
			"-ps", "40")):
		values = bigwig_values(bigwig, "chr1", 1000)
		assert values.min() >= 0 and values[440:470].sum() == 0


@pytest.mark.parametrize("path", ["indexed", "kernel", "pysam"])
def test_read_depth_of_coverage_counts_reads(tmp_path, sizes, monkeypatch,
		capsys, path):
	"""-r with -c divides by the reads, one for each read whose first block
	starts inside its chromosome, however many blocks its deletions and
	skipped introns cut it into: through the indexed reader in regions of 64
	bases, which the spliced read crosses, the record kernel and the pysam
	loop alike, for bam2bw and bam2fw."""

	import pysam
	import figwig._indexed

	records = [("chr1", 100, "20M30N20M", False), ("chr1", 200, "10M5D10M",
		False), ("chr1", 300, "5S10M3I10M5S", False), ("chr1", 400, "30M", False),
		("chr2", 10, "40I", False), ("chr2", 20, "10M2N10M2D10M", False)]
	path_bam = str(tmp_path / "reads.bam")
	write_cigars(path_bam, records)
	pysam.index(path_bam)
	source = path_bam
	if path == "indexed":
		monkeypatch.setattr(figwig._indexed, "_regions", fixed_regions(64))
	elif path == "kernel":
		monkeypatch.setattr(figwig._indexed, "_MIN_CORES", 1 << 20)
	else:
		source = str(tmp_path / "reads.sam")
		pysam.view("-h", "-o", source, path_bam, catch_stdout=False)

	# Five reads have an aligned block; "40I" has none.
	capsys.readouterr()
	plain, = bam2bw(tmp_path / "plain", source, sizes, "-c", "-u")
	divided, = bam2bw(tmp_path / "divided", source, sizes, "-c", "-u", "-r", "-v")
	assert "Dividing through by a read depth of 5." in capsys.readouterr().out
	for chrom, length in CHROM_SIZES:
		numpy.testing.assert_array_equal(bigwig_values(divided, chrom, length),
			bigwig_values(plain, chrom, length) / numpy.float32(5))

	bam2fw(tmp_path / "fw", [source], sizes, "-c", "-u", "-r", "-v", "--force")
	assert "through by a read depth of 5." in capsys.readouterr().out


def test_coverage_through_pysam_is_the_kernels_bigwig(tmp_path, sizes):
	"""A SAM, which pysam's loop reads, gives the bigWigs of the same reads
	as a BAM, which the record kernel reads, to the byte: a block is a run
	of M, = and X operations split only at D and N, so an insertion, a
	padding or a change between = and X does not split it, and the shifts
	move the run's ends, emptying a read they reach across whole."""

	import hashlib
	import pysam

	cigars = ["5S10M3I10M5S", "10=1X10=", "4=2X3M", "3H10M2P10M3H", "10M5D10M",
		"10M100N10M", "10M2I5D10M", "6M1I1D6M", "2S1M1I1M1I1M2S", "1M"]
	records = sorted(("chr1", 60 + 35 * k + 3 * reverse, cigar, reverse) for k,
		cigar in enumerate(cigars) for reverse in (False, True))
	path = str(tmp_path / "ops.bam")
	write_cigars(path, records)
	sam = str(tmp_path / "ops.sam")
	pysam.view("-h", "-o", sam, path, catch_stdout=False)

	def digests(paths):
		return [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]

	for k, flags in enumerate([("-c", "-u"), ("-c",), ("-c", "-u", "-ps", "4",
			"-ns=-5"), ("-c", "-ps", "2", "-ns=-3")]):
		kernel = bam2bw(tmp_path / "bam{}".format(k), path, sizes, *flags)
		loop = bam2bw(tmp_path / "sam{}".format(k), sam, sizes, *flags)
		assert digests(kernel) == digests(loop), flags


# --coverage, the edges: the run decoder itself, inputs the other paths
# take, batches, clipping at both ends, several files, the options.

def test_coverage_runs_from_events():
	"""Overlapping reads, coverage that returns to 0 in the middle, runs
	clipped at both ends of the chromosome, a read wholly outside it, and
	the number of bases clipped away, straight from the counted events."""

	from figwig.bam2bw import _coverage_runs
	from figwig.bam2bw import _read_count

	def events(spans):
		keys = []
		for start, end in spans:
			keys += [4 * start, 4 * end + 2]
		positions, counts = numpy.unique(numpy.array(keys), return_counts=True)
		return positions, counts

	positions, counts = events([(10, 20), (15, 25), (15, 25), (40, 50)])
	starts, ends, values, lost = _coverage_runs(positions, counts, 100)
	assert starts.tolist() == [10, 15, 20, 40]
	assert ends.tolist() == [15, 20, 25, 50]
	assert values.tolist() == [1, 3, 2, 1] and lost == 0

	positions, counts = events([(-5, 5), (95, 105), (200, 210), (-20, -10)])
	starts, ends, values, lost = _coverage_runs(positions, counts, 100)
	assert starts.tolist() == [0, 95] and ends.tolist() == [5, 100]
	assert values.tolist() == [1, 1]
	assert lost == 5 + 5 + 10 + 10
	assert _read_count(positions, counts, 100) == 1

	empty = numpy.empty(0, dtype=numpy.int64)
	assert _coverage_runs(empty, empty, 100)[3] == 0
	assert len(_coverage_runs(empty, empty, 100)[0]) == 0


def fixed_regions(width):
	"""A stand-in for figwig._indexed._regions: regions of `width` bases,
	finer than the 16 kb windows the real one cuts on."""

	def regions(files, chrom, size, longest=None):
		bounds = list(range(0, max(size, 1), width)) + [max(size, 1)]
		return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
	return regions


@pytest.fixture(autouse=True)
def indexed_at_any_size(monkeypatch):
	"""The test files are far smaller than the inputs -c reads through the
	indexed reader, which takes every size here, as it takes a large file."""

	import figwig._indexed

	monkeypatch.setattr(figwig._indexed, "_MIN_CORES", 1)
	monkeypatch.setattr(figwig._indexed, "_MIN_MAPPED", 0)
	monkeypatch.setattr(figwig._indexed, "_MIN_BYTES", 0)
	monkeypatch.setattr(figwig._indexed, "_MIN_FILE_MAPPED", 0)


def test_indexed_coverage_writes_the_summary_index(tmp_path, indexed_bams,
		sizes, small_windows):
	import figwig._summary_index

	_, indexed = indexed_bams
	out = bam2fw(tmp_path, [indexed], sizes, "-c", "-p", "4", "--summary-index")
	assert FigWigReader(out)._optional & figwig._summary_index.OPTIONAL_BIT


def test_indexed_coverage_only_from_its_sizes(tmp_path, indexed_bams, sizes,
		monkeypatch, capsys):
	"""-c reads through the indexed reader on `_MIN_CORES` cores or more:
	bam2bw from `_MIN_BYTES` and `_MIN_MAPPED` mapped reads in its files'
	indexes, both summed, and bam2fw when each of its files has `_MIN_BYTES`
	and `_MIN_FILE_MAPPED` mapped reads; otherwise the whole-file reader
	gives the output."""

	import pysam
	import figwig._indexed

	_, indexed = indexed_bams
	small = sorted_indexed(tmp_path / "small.bam", BAM_CHROM_SIZES, [("chr1", 10 *
		i, 30, bool(i % 2)) for i in range(40)])
	mapped, few = (sum(s.mapped for s in pysam.AlignmentFile(path)
		.get_index_statistics()) for path in (indexed, small))
	calls = []
	original = figwig._indexed._indexed_coverage

	def counted(*args, **kwargs):
		calls.append(1)
		return original(*args, **kwargs)

	monkeypatch.setattr(figwig._indexed, "_indexed_coverage", counted)

	def took(command, files, cores=1, **minimums):
		for name, value in minimums.items():
			monkeypatch.setattr(figwig._indexed, name, value)
		calls.clear()
		if command == "bam2bw":
			figwig.bam2bw.main(files + ["-s", sizes, "-n", str(tmp_path / "out"),
				"-c", "-p", str(cores)])
		else:
			bam2fw(tmp_path, files, sizes, "-c", "--force", "-p", str(cores))
		capsys.readouterr()
		return len(calls) > 0

	assert took("bam2bw", [indexed], _MIN_MAPPED=mapped)
	assert not took("bam2bw", [indexed], _MIN_MAPPED=mapped + 1)
	assert took("bam2bw", [indexed, indexed], _MIN_MAPPED=2 * mapped)
	assert not took("bam2bw", [indexed, indexed], _MIN_MAPPED=2 * mapped + 1)
	size = os.path.getsize(indexed)
	assert took("bam2bw", [indexed, indexed], _MIN_MAPPED=0, _MIN_BYTES=2 * size)
	assert not took("bam2bw", [indexed, indexed], _MIN_BYTES=2 * size + 1)
	monkeypatch.setattr(figwig._indexed, "_MIN_BYTES", 0)

	size, least = os.path.getsize(indexed), os.path.getsize(small)
	assert took("bam2fw", [indexed], _MIN_BYTES=size)
	assert not took("bam2fw", [indexed], _MIN_BYTES=size + 1)
	assert took("bam2fw", [indexed, small], _MIN_BYTES=least)
	assert not took("bam2fw", [indexed, small], _MIN_BYTES=least + 1)
	assert took("bam2fw", [indexed, small], _MIN_BYTES=0, _MIN_FILE_MAPPED=few)
	assert not took("bam2fw", [indexed, small], _MIN_FILE_MAPPED=few + 1)

	monkeypatch.setattr(figwig._indexed, "_MIN_FILE_MAPPED", 0)
	monkeypatch.setattr(figwig._indexed, "_MIN_MAPPED", 0)
	for command in ("bam2bw", "bam2fw"):
		assert not took(command, [indexed], cores=1, _MIN_CORES=2)
		assert took(command, [indexed], cores=2)


@pytest.fixture(scope="session")
def indexed_bams(data_dir):
	"""Random reads of every CIGAR shape and flag, several reaching past a
	chromosome's end or on a chromosome the sizes leave out, as written (no
	index, unsorted) and as a coordinate-sorted, indexed copy."""

	import pysam

	rng = numpy.random.default_rng(23)
	reads = []
	for i in range(400):
		chrom, size = BAM_CHROM_SIZES[rng.integers(0, len(BAM_CHROM_SIZES))]
		start = int(rng.integers(0, size))
		a, b = int(rng.integers(1, 40)), int(rng.integers(1, 40))
		shape = rng.integers(0, 4)
		cigar = [[(0, a)], [(0, a), (3, int(rng.integers(1, 300))), (0, b)],
			[(0, a), (2, int(rng.integers(1, 20))), (0, b)], [(4, 3), (0, a), (1, 2),
			(0, b), (4, 5)]][shape]
		flag = int(rng.choice([0, 0, 0, 1024, 256, 2048, 512]))
		reads.append((chrom, start, a, bool(rng.integers(0, 2)), cigar, flag, int(
			rng.integers(0, 61))))
	unmapped = [("chr1", 500, 30), ("chr2", 10, 20)]
	written = write_bam(data_dir / "random.bam", BAM_CHROM_SIZES, reads,
		unmapped=unmapped)
	indexed = str(data_dir / "random_sorted.bam")
	pysam.sort("-o", indexed, str(written))
	pysam.index(indexed)
	return str(written), indexed


def assert_same_figwig_values(a, b):
	ra, rb = FigWigReader(a), FigWigReader(b)
	assert len(ra.tracks) == len(rb.tracks)
	for chrom, length in CHROM_SIZES:
		numpy.testing.assert_array_equal(ra.read(chrom, [0], length), rb.read(chrom,
			[0], length))


@pytest.mark.parametrize("flags", [(), ("-u",), ("-ps", "3", "-ns", "-2"), ("-ps",
	"-7", "-ns", "9", "-u"), ("-r",), ("-sf", "0.5", "-p", "4"), ("-u", "-r",
	"-p", "3"), ("-u", "-p", "8"), ("-ps", "-7", "-ns", "9", "-sf", "2", "-p",
	"12")])
def test_indexed_coverage_is_the_whole_file_coverage(tmp_path, indexed_bams,
		sizes, flags, monkeypatch, capsys):
	"""-c of a sorted, indexed BAM is read region by region (here regions of
	64 bases, which most reads cross) and gives the bigWigs and figwig file
	the whole-file reader gives the same reads unsorted, and the same lines."""

	import figwig._indexed

	unsorted, indexed = indexed_bams
	monkeypatch.setattr(figwig._indexed, "_regions", fixed_regions(64))
	calls = []
	original = figwig._indexed._indexed_coverage

	def counted(*args, **kwargs):
		calls.append(1)
		return original(*args, **kwargs)

	monkeypatch.setattr(figwig._indexed, "_indexed_coverage", counted)
	flags = ("-c",) + flags
	capsys.readouterr()
	whole = bam2bw(tmp_path / "whole", unsorted, sizes, *flags)
	whole_lines = capsys.readouterr().out
	assert calls == []
	by_region = bam2bw(tmp_path / "indexed", indexed, sizes, *flags)
	assert calls and capsys.readouterr().out == whole_lines
	assert "entries fell outside" in whole_lines
	for a, b in zip(whole, by_region):
		assert Path(a).read_bytes() == Path(b).read_bytes()

	calls.clear()
	whole = bam2fw(tmp_path / "fw_whole", [unsorted], sizes, *flags)
	whole_lines = capsys.readouterr().out
	assert calls == []
	by_region = bam2fw(tmp_path / "fw_indexed", [indexed], sizes, *flags)
	assert calls and capsys.readouterr().out == whole_lines
	assert_same_figwig_values(whole, by_region)


@pytest.mark.parametrize("flags", [("-u",), ("-ps", "-40", "-ns", "300"), ("-u",
	"-ps", "-30000", "-ns", "40000")])
def test_indexed_coverage_over_index_windows(tmp_path, monkeypatch, flags):
	"""On chromosomes of many 16 kb index windows and many BGZF blocks, with
	regions of at most 32 kb cut sooner every 2 kB of the BAM and reads
	whose splices span tens of kb, each region reads from the index's offset
	for its first base to the first read of a 16 kb bin past its end, and
	gives what the whole file does."""

	import pysam
	import figwig._indexed

	monkeypatch.setattr(figwig._indexed, "_REGION", 1 << 15)
	monkeypatch.setattr(figwig._indexed, "_REGION_BYTES", 1 << 11)
	monkeypatch.setattr(figwig.bam2fw, "_COVERAGE_PIECE", 32768)
	chrom_sizes = [("big", 200000), ("small", 30000)]
	rng = numpy.random.default_rng(29)
	reads = []
	for _ in range(40000):
		chrom, size = chrom_sizes[int(rng.integers(0, 2))]
		start = int(rng.integers(0, size - 100))
		a, b = int(rng.integers(5, 60)), int(rng.integers(5, 60))
		splice = int(rng.integers(1, 60000)) if rng.random() < 0.05 else 0
		cigar = [(0, a), (3, splice), (0, b)] if splice else [(0, a + b)]
		reads.append((chrom, start, a + b, bool(rng.integers(0, 2)), cigar))
	written = write_bam(tmp_path / "long.bam", chrom_sizes, reads, seed=31)
	os.makedirs(tmp_path / "sorted")
	indexed = str(tmp_path / "sorted" / "long.bam")
	pysam.sort("-o", indexed, str(written))
	pysam.index(indexed)
	sizes_path = str(write_chrom_sizes(tmp_path / "long.sizes", chrom_sizes))

	whole = bam2bw(tmp_path / "whole", str(written), sizes_path, "-c", *flags)
	by_region = bam2bw(tmp_path / "indexed", indexed, sizes_path, "-c", *flags)
	for a, b in zip(whole, by_region):
		assert Path(a).read_bytes() == Path(b).read_bytes()

	# Pieces of 32 kb, which runs of the shifted reads cross, are written
	# as the whole-file path writes them: the same bytes for one track.
	whole = bam2fw(tmp_path / "fw_whole", [str(written)], sizes_path, "-c", *flags)
	by_region = bam2fw(tmp_path / "fw_indexed", [indexed], sizes_path, "-c",
		*flags)
	ra, rb = FigWigReader(whole), FigWigReader(by_region)
	for chrom, length in chrom_sizes:
		numpy.testing.assert_array_equal(ra.read(chrom, [0], length), rb.read(chrom,
			[0], length))
	if "-u" in flags:
		assert Path(whole).read_bytes() == Path(by_region).read_bytes()


def test_indexed_coverage_keeps_to_its_cores(tmp_path, indexed_bams, sizes,
		monkeypatch):
	"""On one core every region is read on the main thread, between writes,
	and bam2fw writes runs; on two, regions are read on another thread; on
	eight, bam2fw writes each region's depth."""

	import threading
	import figwig._indexed

	unsorted, indexed = indexed_bams
	monkeypatch.setattr(figwig._indexed, "_regions", fixed_regions(64))
	calls = []
	for name in ("_region_runs", "_region_dense"):
		original = getattr(figwig._indexed, name)

		def recorded(*args, _name=name, _original=original):
			calls.append((_name, threading.current_thread() is
				threading.main_thread()))
			return _original(*args)

		monkeypatch.setattr(figwig._indexed, name, recorded)

	bam2bw(tmp_path / "bw1", indexed, sizes, "-c")
	bam2fw(tmp_path / "fw1", [indexed], sizes, "-c")
	assert calls and set(calls) == {("_region_runs", True)}
	calls.clear()
	bam2bw(tmp_path / "bw2", indexed, sizes, "-c", "-p", "2")
	bam2fw(tmp_path / "fw2", [indexed], sizes, "-c", "-p", "2")
	assert calls and set(calls) == {("_region_runs", False)}
	calls.clear()
	bam2bw(tmp_path / "bw8", indexed, sizes, "-c", "-p", "8")
	bam2fw(tmp_path / "fw8", [indexed], sizes, "-c", "-p", "8")
	assert {name for name, _ in calls} == {"_region_runs", "_region_dense"}
	assert not any(main for _, main in calls)


@pytest.mark.parametrize("spacing", [1, 8, 16, 1 << 30])
@pytest.mark.parametrize("flags", [("-u",), ("-ps", "-7", "-ns", "9", "-sf",
	"2")])
def test_indexed_depth_goes_to_the_writer_as_runs_or_windows(tmp_path,
		indexed_bams, sizes, monkeypatch, spacing, flags):
	"""On threads, a region's depth goes to the writer as one window or, when
	it changes value less often than once per `_RUN_SPACING` bases, as runs;
	either gives the whole file's values, and for one track, with regions of
	whole tiles as the index's 16 kb windows are of the default tile, the
	same chunks."""

	import figwig._indexed

	unsorted, indexed = indexed_bams
	monkeypatch.setattr(figwig._indexed, "_regions", fixed_regions(64))
	monkeypatch.setattr(figwig._indexed, "_RUN_SPACING", spacing)
	flags = ("-c", "-t", "16") + flags
	whole = bam2fw(tmp_path / "whole", [unsorted], sizes, *flags)
	got = bam2fw(tmp_path / "got", [indexed], sizes, "-p", "8", *flags)
	assert_same_figwig_values(whole, got)
	if "-u" in flags:
		assert chunks_of(whole, 0) == chunks_of(got, 0)


@pytest.mark.parametrize("seed", range(4))
def test_sparse_regions_are_the_runs_of_their_depth(seed):
	"""The runs of a strand's depth over a region, found without its window,
	are the window's runs of one nonzero value, and count its changes of
	value: reads that touch, overlap, start before the chromosome or end
	past it, with the start events and the coverage lost of the first and
	last regions."""

	from figwig._indexed import _changes, _dense_kernel, _sparse_kernel

	rng = numpy.random.default_rng(seed)
	size = 1000
	starts = rng.integers(-50, size + 20, 60)
	ends = starts + rng.integers(1, 80, 60)
	starts[:10] = ends[10:20]
	bias = 1 << 33
	keys = numpy.sort(numpy.concatenate([bias + 4 * starts, bias + 4 * ends +
		2])).astype(numpy.int64)
	for beg, end in [(0, 300), (250, 700), (650, size), (0, size), (400, 400),
			(990, size)]:
		for first in (beg == 0, False):
			for last in (end == size, False):
				count_lo, count_hi = 0 if first else beg, size if last else end
				out = numpy.empty(end - beg, dtype=numpy.int32)
				counted, lost = _dense_kernel()(keys, 0, len(keys), beg, size, first,
					last, count_lo, count_hi, out)
				runs = [numpy.empty(len(keys), dtype=dtype) for dtype in ("int64",
					"int64", "int32")]
				n, c, gone = _sparse_kernel()(keys, 0, len(keys), beg, end, size,
					first, last, count_lo, count_hi, *runs)
				assert (c, gone) == (counted, lost)
				if end == beg:
					assert n == 0
					continue

				edges = numpy.flatnonzero(out[1:] != out[:-1]) + 1
				lefts = numpy.concatenate([[0], edges])
				rights = numpy.concatenate([edges, [len(out)]])
				kept = out[lefts] != 0
				assert runs[0][:n].tolist() == (beg + lefts[kept]).tolist()
				assert runs[1][:n].tolist() == (beg + rights[kept]).tolist()
				assert runs[2][:n].tolist() == out[lefts[kept]].tolist()
				assert _changes(runs[0][:n], runs[1][:n], beg, end) == len(edges) + 1
				assert n > 0


def test_mapped_reads_from_the_pseudo_bins(tmp_path, indexed_bams):
	"""The mapped reads read from the pseudo-bins alone are pysam's; a BAM
	without a .bai, with one older than it, or with one cut short inside
	its references has 0 (the full parse then refuses a .bai cut later)."""

	import shutil
	import pysam
	from figwig._indexed import _mapped_reads

	unsorted, indexed = indexed_bams
	small = sorted_indexed(tmp_path / "small.bam", BAM_CHROM_SIZES, [("chr1", 10 *
		i, 30, bool(i % 2)) for i in range(40)])
	for path in (indexed, small):
		assert _mapped_reads(path) == sum(s.mapped for s in pysam.AlignmentFile(
			path).get_index_statistics()) > 0
	assert _mapped_reads(unsorted) == 0

	copy = str(tmp_path / "copy.bam")
	shutil.copy(indexed, copy)
	index = Path(indexed + ".bai").read_bytes()
	for cut in (len(index) - 9, len(index) // 2, 12):
		with open(copy + ".bai", "wb") as handle:
			handle.write(index[:cut])
		assert _mapped_reads(copy) == 0
	with open(copy + ".bai", "wb") as handle:
		handle.write(index)
	assert _mapped_reads(copy) == _mapped_reads(indexed)
	os.utime(copy + ".bai", (1, 1))
	assert _mapped_reads(copy) == 0


def test_bam2bw_reads_on_every_core(tmp_path, indexed_bams, sizes, monkeypatch):
	"""bam2bw -c reads regions on all its cores, its bigWig writer taking
	little of the time; bam2fw -c leaves the figwig writer its share."""

	import figwig._indexed

	_, indexed = indexed_bams
	threads = []
	original = figwig._indexed._indexed_coverage

	def recorded(files, chrom_sizes, args, n, *rest, **kwargs):
		threads.append(n)
		return original(files, chrom_sizes, args, n, *rest, **kwargs)

	monkeypatch.setattr(figwig._indexed, "_indexed_coverage", recorded)
	bam2bw(tmp_path / "bw", indexed, sizes, "-c", "-p", "8")
	bam2fw(tmp_path / "fw", [indexed], sizes, "-c", "-p", "8")
	assert threads == [8, figwig._indexed._shares(8)[0]] == [8, 6]


def test_reading_and_writing_share_the_cores():
	"""While regions are read the writer takes a quarter of the cores, at
	least one, and the regions the rest; one core does both in turn on the
	main thread."""

	from figwig._indexed import _shares

	assert _shares(1) == (0, 1)
	for cores in range(2, 70):
		readers, writer = _shares(cores)
		assert readers + writer == cores and readers >= 1
		assert writer == max(1, cores // 4)


def test_regions_follow_the_bam_bytes(tmp_path, monkeypatch):
	"""Regions cover each chromosome from 0 to its end on 16 kb windows,
	at most _REGION long, and are cut finer where the reads are dense; a
	chromosome without reads, or not in the BAM, is one region."""

	import pysam
	import figwig._indexed

	monkeypatch.setattr(figwig._indexed, "_REGION", 1 << 16)
	monkeypatch.setattr(figwig._indexed, "_REGION_BYTES", 1 << 13)
	chrom_sizes = [("dense", 300000), ("empty", 200000)]
	reads = [("dense", int(p), 50, False) for p in numpy.linspace(0, 299900,
		600).astype(int)]
	reads += [("dense", int(p), 50, False) for p in numpy.linspace(20000, 40000,
		6000).astype(int)]
	written = write_bam(tmp_path / "r.bam", chrom_sizes, reads)
	indexed = str(tmp_path / "r_sorted.bam")
	pysam.sort("-o", indexed, str(written))
	pysam.index(indexed)
	sizes_path = str(write_chrom_sizes(tmp_path / "r.sizes", chrom_sizes))
	args = figwig.bam2bw._parser("t").parse_args([indexed, "-s", sizes_path, "-n",
		"x", "-c"])
	files = figwig._indexed._open_files([indexed], chrom_sizes, args)
	dense = figwig._indexed._regions(files, "dense", 300000)
	assert dense[0][0] == 0 and dense[-1][1] == 300000
	assert all(b == c for (_, b), (c, _) in zip(dense, dense[1:]))
	assert all(a % (1 << 14) == 0 and b - a <= 1 << 16 for a, b in dense)
	within = [b - a for a, b in dense if 16384 <= a < 40000]
	assert within and max(within) < 1 << 16
	assert figwig._indexed._regions(files, "empty", 200000) == [(0, 200000)]
	assert figwig._indexed._regions(files, "absent", 200000) == [(0, 200000)]


def sorted_indexed(path, chrom_sizes, reads, **kwargs):
	"""`write_bam`'s file, coordinate-sorted and indexed beside it; the file
	as written is unsorted/<its name>, under the same name so that bam2fw
	names its tracks alike."""

	import pysam

	os.makedirs(path.parent / "unsorted", exist_ok=True)
	written = write_bam(path.parent / "unsorted" / path.name, chrom_sizes, reads,
		**kwargs)
	pysam.sort("-o", str(path), str(written))
	pysam.index(str(path))
	return str(path)


def test_indexed_coverage_keeps_earlier_output_when_it_fails(tmp_path, sizes):
	"""bam2bw -c writes its bigWigs beside their paths and moves them there
	only once done, so a read the indexed path hands back that the
	whole-file reader then refuses leaves an earlier output as it was."""

	reads = [("chr1", 10 * i, 30, bool(i % 2)) for i in range(40)]
	good = sorted_indexed(tmp_path / "good.bam", BAM_CHROM_SIZES, reads)
	bad = sorted_indexed(tmp_path / "bad.bam", BAM_CHROM_SIZES, reads + [("chr1",
		500, 30, False, [])])
	name = str(tmp_path / "out")
	figwig.bam2bw.main([good, "-s", sizes, "-n", name, "-c"])
	before = [Path(name + suffix).read_bytes() for suffix in (".+.bw", ".-.bw")]
	with pytest.raises(Exception):
		figwig.bam2bw.main([bad, "-s", sizes, "-n", name, "-c"])
	assert [Path(name + suffix).read_bytes() for suffix in (".+.bw", ".-.bw")] == \
		before
	assert sorted(os.listdir(tmp_path)) == sorted(["good.bam", "good.bam.bai",
		"bad.bam", "bad.bam.bai", "unsorted", "out.+.bw", "out.-.bw"])


@pytest.mark.parametrize("command", ["bam2bw", "bam2fw"])
@pytest.mark.parametrize("flags", [(), ("-r",)])
def test_indexed_coverage_reports_once_when_it_falls_back(tmp_path, sizes,
		command, flags, capsys):
	"""With -v, a read the record kernel hands to pysam sends the whole file
	back to the old reader, which prints the chromosomes missing from the
	sizes; the indexed path has printed nothing before then."""

	reads = [("chr1", 10 * i, 30, False) for i in range(40)]
	reads += [("chrUN", 5, 30, False), ("chr2", 50, 30, False, [(4, 30), (3,
		10)])]
	path = sorted_indexed(tmp_path / "r.bam", BAM_CHROM_SIZES, reads)
	unsorted = str(tmp_path / "unsorted" / "r.bam")
	capsys.readouterr()
	run = bam2bw if command == "bam2bw" else (lambda t, f, s, *a: bam2fw(t, [f],
		s, *a))
	run(tmp_path / "whole", unsorted, sizes, "-c", "-v", *flags)
	whole = capsys.readouterr().out
	run(tmp_path / "indexed", path, sizes, "-c", "-v", *flags)
	indexed = capsys.readouterr().out
	assert whole.count("chrUN encountered") == 1
	assert indexed == whole


def test_indexed_coverage_takes_indexes_of_empty_references(tmp_path, sizes):
	"""A reference without reads has no pseudo-bin in a .bai, and counts as
	none mapped, so -v keeps the indexed path."""

	import figwig._indexed
	reads = [("chr1", 10 * i, 30, False) for i in range(40)]
	path = sorted_indexed(tmp_path / "r.bam", BAM_CHROM_SIZES + [("chrEmpty",
		1000)], reads)
	args = figwig.bam2bw._parser("t").parse_args([path, "-s", sizes, "-n", "x",
		"-c", "-v"])
	files = figwig._indexed._open_files([path], CHROM_SIZES, args)
	assert files is not None
	assert [mapped for _, _, mapped, _, _ in files[0].index][-1] == 0


def test_indexed_coverage_refuses_another_bams_index(tmp_path, sizes):
	"""An index made for another BAM of the same header, newer than this
	one, points past its end, and the coverage is the whole file's."""

	import figwig._indexed
	import shutil
	import time

	rng = numpy.random.default_rng(5)
	big = [("chr1", int(p), 30, bool(p % 2)) for p in rng.integers(0, 960,
		20000)]
	small = [("chr2", int(p), 30, bool(p % 2)) for p in rng.integers(0, 460,
		300)]
	other = sorted_indexed(tmp_path / "big.bam", BAM_CHROM_SIZES, big, seed=3)
	path = sorted_indexed(tmp_path / "small.bam", BAM_CHROM_SIZES, small)
	time.sleep(0.01)
	shutil.copy(other + ".bai", path + ".bai")
	os.utime(path + ".bai", (os.path.getmtime(path) + 1,) * 2)
	args = figwig.bam2bw._parser("t").parse_args([path, "-s", sizes, "-n", "x",
		"-c"])
	assert figwig._indexed._open_files([path], CHROM_SIZES, args) is None
	whole = bam2bw(tmp_path / "whole", str(tmp_path / "unsorted" / "small.bam"),
		sizes, "-c", "-u")
	got = bam2bw(tmp_path / "got", path, sizes, "-c", "-u")
	assert Path(whole[0]).read_bytes() == Path(got[0]).read_bytes()


def test_indexed_coverage_scales_only_covered_bases(tmp_path, indexed_bams,
		sizes):
	"""bam2fw -c on threads scales each region's depth where it is nonzero,
	as the runs are scaled, so -sf nan leaves the uncovered bases 0."""

	unsorted, indexed = indexed_bams
	whole = bam2fw(tmp_path / "whole", [unsorted], sizes, "-c", "-u", "-sf",
		"nan")
	got = bam2fw(tmp_path / "got", [indexed], sizes, "-c", "-u", "-sf", "nan",
		"-p", "8")
	assert_same_figwig_values(whole, got)


def test_indexed_coverage_falls_back(tmp_path, indexed_bams, sizes, monkeypatch):
	"""A BAM whose index is older than it, and one the record kernel hands
	to pysam part of the way through, are read as before, with the same
	result; an index cut short is refused."""

	import shutil
	import figwig._indexed

	unsorted, indexed = indexed_bams
	monkeypatch.setattr(figwig._indexed, "_regions", fixed_regions(64))
	whole = bam2bw(tmp_path / "whole", unsorted, sizes, "-c")

	stale = str(tmp_path / "stale.bam")
	shutil.copy(indexed + ".bai", stale + ".bai")
	shutil.copy(indexed, stale)
	os.utime(stale + ".bai", (1, 1))
	assert figwig._indexed._index_path(stale) is None

	# An index cut short is not taken; pysam crashes opening some of them,
	# so the parser is called alone. The last 8 bytes are optional.
	with open(indexed + ".bai", "rb") as handle:
		index = handle.read()
	cut = str(tmp_path / "cut.bai")
	for n in range(0, len(index) - 8):
		with open(cut, "wb") as handle:
			handle.write(index[:n])
		assert figwig._indexed._read_index(cut, len(BAM_CHROM_SIZES)) is None
	assert figwig._indexed._read_index(indexed + ".bai", len(BAM_CHROM_SIZES)
		) is not None
	# A negative count of chunks in the first reference's first bin.
	with open(cut, "wb") as handle:
		handle.write(index[:16] + (-1).to_bytes(4, "little", signed=True) +
			index[20:])
	assert figwig._indexed._read_index(cut, len(BAM_CHROM_SIZES)) is None
	# A chunk that begins past 2**63, which int64 offsets cannot hold.
	with open(cut, "wb") as handle:
		handle.write(index[:20] + (1 << 63).to_bytes(8, "little") + index[28:])
	assert figwig._indexed._read_index(cut, len(BAM_CHROM_SIZES)) is None

	original = figwig._indexed._region_keys
	seen = []

	def fails_later(*args):
		seen.append(1)
		if len(seen) == 5:
			raise figwig._indexed._Fallback()
		return original(*args)

	monkeypatch.setattr(figwig._indexed, "_region_keys", fails_later)
	for path in (stale, indexed):
		got = bam2bw(tmp_path / ("out_" + os.path.basename(path)), path, sizes,
			"-c")
		for a, b in zip(whole, got):
			for chrom, length in CHROM_SIZES:
				numpy.testing.assert_array_equal(bigwig_values(a, chrom, length),
					bigwig_values(b, chrom, length))
	assert len(seen) >= 5
	fw_whole = bam2fw(tmp_path / "fw_whole", [unsorted], sizes, "-c")
	seen.clear()
	assert_same_figwig_values(fw_whole, bam2fw(tmp_path / "fw_fallback",
		[indexed], sizes, "-c"))
	assert len(seen) >= 5


def test_coverage_of_bgzf_and_gzip_beds_and_of_several_files(tmp_path,
		coverage_bed, coverage_bam, sizes):
	import gzip
	import pysam

	expected = pileup(stranded=False)
	bgzf = str(tmp_path / "coverage.bed.gz")
	pysam.tabix_compress(coverage_bed, bgzf)
	plain = str(tmp_path / "plain.bed.gz")
	with open(coverage_bed, "rb") as src, gzip.open(plain, "wb") as dst:
		dst.write(src.read())
	for name, path, flags in [("bgzf", bgzf, ("-p", "3")), ("plain", plain, ("-p",
			"3")), ("bgzf1", bgzf, ())]:
		assert_coverage(bam2bw(tmp_path / name, path, sizes, "-c", "-u", *flags),
			expected, ["+"])

	# Several inputs are pooled by bam2bw and kept apart by bam2fw.
	bigwigs = bam2bw(tmp_path / "pooled", coverage_bam, sizes, "-c")
	doubled = {chrom: {s: 2 * v for s, v in strands.items()} for chrom, strands
		in pileup().items()}
	main(["bam2bw", coverage_bam, coverage_bam, "-s", sizes, "-n", str(tmp_path /
		"both"), "-c"], fast_exit=False)
	assert_coverage([str(tmp_path / "both.+.bw"), str(tmp_path / "both.-.bw")],
		doubled, ["+", "-"])
	table = tmp_path / "files.tsv"
	table.write_text("file\tname\tassay\ncoverage.bam\tA\tChIP-seq\ncoverage.bed\t\t"
		"ATAC-seq\n")
	path = bam2fw(tmp_path / "fw", [coverage_bam, coverage_bed], sizes, "-c",
		"-m", str(table), "--dtype", "uint16", "-z", "1", "-t", "256")
	reader = FigWigReader(path)
	assert [track["name"] for track in reader.tracks] == ["A.+", "A.-",
		"coverage.+", "coverage.-"]
	assert [track["group"] for track in reader.tracks] == [0, 1, 2, 3]
	assert reader.tracks[0]["assay"] == "ChIP-seq"
	assert [track["dtype"] for track in reader.tracks] == ["uint16"] * 4
	assert reader.zooms == (4,)
	assert_tracks_match_bigwigs(path, ["A.+", "A.-"], bigwigs)
	assert_tracks_match_bigwigs(path, ["coverage.+"], bam2bw(tmp_path / "bed",
		coverage_bed, sizes, "-c", "-u"))


def test_coverage_shifts_clip_and_skip(tmp_path, coverage_bam, sizes, capsys):
	"""A shift that pushes a read before 0 is clipped there and reported; a
	read it empties is skipped; and the depth counts the reads whose first
	base lies inside the chromosome, from the kernel and the pysam loop."""

	import pysam

	sam = str(tmp_path / "coverage.sam")
	pysam.view("-h", "-o", sam, coverage_bam, catch_stdout=False)
	expected = pileup(-150, 0)
	for name, source in (("bam", coverage_bam), ("sam", sam)):
		bigwigs = bam2bw(tmp_path / name, source, sizes, "-c", "-ps", "-150")
		assert_coverage(bigwigs, expected, ["+", "-"])
		out = capsys.readouterr().out
		# chr1's reads at 100 (two) and 120 start 50 and 30 before 0, chr2's
		# at 0 starts 150 before it, chr1:980 runs 10 past 1000 and chr2:490
		# 10 past 500.
		assert "entries fell outside" in out
	# With -r the depth is the reads that start inside: chr1 at 980
	# (shifted to 830) and chr2 at 490 (to 340); the others are shifted
	# before 0, so 2 reads.
	bigwigs = bam2bw(tmp_path / "r", coverage_bam, sizes, "-c", "-ps", "-150",
		"-r")
	assert_coverage(bigwigs, expected, ["+", "-"], scale=1 / 2)
	# A shift past every read's end empties them all: no data at all.
	bigwigs = bam2bw(tmp_path / "none", coverage_bam, sizes, "-c", "-ps", "2000")
	for chrom, length in CHROM_SIZES:
		for bigwig in bigwigs:
			assert bigwig_values(bigwig, chrom, length).sum() == 0


def test_coverage_through_small_write_batches(tmp_path, coverage_bam, sizes,
		monkeypatch):
	"""The runs are written in batches of _WRITE_ITEMS items that may end
	inside a chromosome; batches of three items give the same file as one."""

	import figwig.bam2bw

	whole = bam2bw(tmp_path / "whole", coverage_bam, sizes, "-c")
	monkeypatch.setattr(figwig.bam2bw, "_WRITE_ITEMS", 3)
	small = bam2bw(tmp_path / "small", coverage_bam, sizes, "-c")
	for a, b in zip(whole, small):
		assert Path(a).read_bytes() == Path(b).read_bytes()


def test_coverage_of_an_empty_input_and_a_zero_scale(tmp_path, sizes):
	bam = str(write_bam(tmp_path / "empty.bam", BAM_CHROM_SIZES, [], unmapped=[(
		"chr1", 5, 20)]))
	bigwigs = bam2bw(tmp_path / "bw", bam, sizes, "-c")
	for bigwig in bigwigs:
		assert BigWigReader(bigwig)._data_index == 0
	path = bam2fw(tmp_path / "fw", [bam], sizes, "-c")
	reader = FigWigReader(path)
	assert reader.stats["sum"].tolist() == [0, 0]
	bed = str(write_intervals(tmp_path / "zero.bed", [("chr1", 10, 10), ("chr1",
		20, 15), ("chr1", 30, 40)]))
	bigwig, = bam2bw(tmp_path / "zero", bed, sizes, "-c", "-u")
	values = bigwig_values(bigwig, "chr1", 1000)
	assert values.sum() == 10 and values[30:40].min() == 1


def test_coverage_command_line(tmp_path, coverage_bam, sizes):
	name = str(tmp_path / "cli")
	result = subprocess.run([sys.executable, "-m", "figwig", "bam2bw", coverage_bam,
		"-s", sizes, "-n", name, "-c", "-u", "-v", "-z", "2", "-p", "2"], env=ENV,
		capture_output=True, text=True, timeout=600)
	assert result.returncode == 0, result.stderr
	assert "20 entries fell outside" in result.stdout
	assert_coverage([name + ".bw"], pileup(stranded=False), ["+"])
	result = subprocess.run([sys.executable, "-m", "figwig", "bam2fw", coverage_bam,
		"-s", sizes, "-n", name, "-c", "-v", "-p", "2"], env=ENV,
		capture_output=True, text=True, timeout=600)
	assert result.returncode == 0, result.stderr
	assert len(FigWigReader(name + ".fw").tracks) == 2


def test_summary_index_is_written_when_asked(tmp_path, bam, sizes, small_windows,
	watched):
	"""With -t 16 the 1,900 bases are 115 bins, 15 windows of 8, and a read of
	chr2 alone is 5 of them, through the index."""

	indexed = bam2fw(tmp_path / "indexed", [bam], sizes, "-u", "-t", "16",
		"--summary-index")
	plain = bam2fw(tmp_path / "plain", [bam], sizes, "-u", "-t", "16")
	assert any(level.window_bins for group in read_index(indexed).groups for level in
		group.levels)
	assert read_index(plain) is None
	assert FigWigReader(indexed).tile_sums().tobytes() == \
		FigWigReader(plain).tile_sums().tobytes()
	regions, used = read_regions(indexed, watched)
	assert used and regions == read_regions(plain, watched)[0]


def test_summary_index_is_written_for_cells_too(tmp_path, fragments, sizes,
	small_windows, watched):
	"""The cells' writer is a second call of FigWigWriter in bam2fw."""

	path = bam2fw(tmp_path / "indexed", [fragments], sizes, "--barcode-column", "4",
		"-f", "-t", "16", "--summary-index")
	plain = bam2fw(tmp_path / "plain", [fragments], sizes, "--barcode-column", "4",
		"-f", "-t", "16")
	assert any(level.window_bins for group in read_index(path).groups for level in
		group.levels)
	regions, used = read_regions(path, watched)
	assert used and regions == read_regions(plain, watched)[0]


# The lines of a BED/tsv file, and the mapped reads of a BAM, SAM or CRAM file,
# on chromosomes the sizes do not name are left out, as bam2bw 0.5.1 leaves them
# out, and every reader counts them so that they are reported on stderr.
# bam2fw refuses a file with nothing kept; bam2bw, a drop-in for bam2bw 0.5.1,
# says so and goes on.

# FRAGMENTS with Ensembl's names, and one line on a chromosome that both name
# alike, as a 10x file and Ensembl's sizes share the GenBank contigs.
RENAMED = [(chrom[3:],) + tuple(rest) for chrom, *rest in FRAGMENTS]
SHARED = ("chr3", 0, 10, "AAAC-1", 1)


def write_lines(path, entries):
	path.write_text("".join("\t".join(map(str, fields)) + "\n" for fields in
		entries))
	return str(path)


def renamed_message(path, sizes, total):
	return ("8 of the {} lines of {} ({}%) are on chromosomes not in {}, and "
		"were left out: 1 (4), 2 (3), UN (1). The sizes name these chromosomes "
		"differently ('1' is 'chr1', '2' is 'chr2'): give sizes that name the "
		"chromosomes as the file does.").format(total, path, {8: "100",
		9: "88.89"}[total], sizes)


@pytest.mark.parametrize("route", ["stream", "units", "per-line"])
@pytest.mark.parametrize("cells", [False, True])
def test_chromosomes_named_the_other_way(tmp_path, sizes, route, cells,
		monkeypatch, capsys):
	"""A file with no line kept is refused, and one with a single line kept is
	converted with a warning."""

	entries = list(RENAMED)
	if route == "per-line":
		if cells:
			pytest.skip("--barcode-column has no per-line loop")
		# A byte the scanner declines sends the file to the per-line loop.
		entries[0] = entries[0][:3] + ("AAAC\x7f",) + entries[0][4:]
	flags = ["-p", "1"]
	if route == "units":
		monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BYTES", 64)
		flags = ["-p", "3"]
	if cells:
		flags += ["--barcode-column", "4"]

	path = write_lines(tmp_path / "none.tsv", entries)
	with pytest.raises(SystemExit) as refused:
		bam2fw(tmp_path, [path], sizes, "-f", "-u", *flags)
	assert str(refused.value) == "figwig bam2fw: " + renamed_message(path, sizes,
		8)
	assert not os.path.exists(tmp_path / "out.fw")
	capsys.readouterr()

	path = write_lines(tmp_path / "one.tsv", entries + [SHARED])
	out = bam2fw(tmp_path, [path], sizes, "-f", "-u", *flags)
	assert FigWigReader(out).stats["sum"].sum() == 2
	assert capsys.readouterr().err == ("figwig bam2fw: warning: " +
		renamed_message(path, sizes, 9) + "\n")


@pytest.mark.parametrize("route", ["stream", "units", "per-line"])
@pytest.mark.parametrize("cells", [False, True])
def test_lines_left_out_are_reported(tmp_path, sizes, route, cells, monkeypatch,
		capsys):
	entries = list(FRAGMENTS)
	if route == "per-line":
		if cells:
			pytest.skip("--barcode-column has no per-line loop")
		entries[0] = ("chr1", "100.0", 150, "AAAC-1", 2)
	path = write_lines(tmp_path / "contig.tsv", entries)
	flags = ["-p", "1"]
	if route == "units":
		monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BYTES", 64)
		flags = ["-p", "3"]
	if cells:
		flags += ["--barcode-column", "4"]

	out = bam2fw(tmp_path, [path], sizes, "-f", "-u", *flags)
	# 7 fragments kept, but for the end of one past chr2.
	assert FigWigReader(out).stats["sum"].sum() == 2 * 7 - 1
	captured = capsys.readouterr()
	assert captured.err == ("figwig bam2fw: warning: 1 of the 8 lines of {} "
		"(12.5%) are on chromosomes not in {}, and were left out: chrUN (1).\n"
		.format(path, sizes))
	assert "warning" not in captured.out


def test_no_line_kept_is_refused(tmp_path, sizes):
	path = write_lines(tmp_path / "elsewhere.tsv", [("chrZ", 1, 5)])
	with pytest.raises(SystemExit, match=r"1 of the 1 lines of .* \(100%\) are "
			r"on chromosomes not in .*, and were left out: chrZ \(1\)\.$"):
		bam2fw(tmp_path, [path], sizes, "-u")


def test_bam2bw_reports_chromosomes_named_the_other_way(tmp_path, sizes,
		capsys):
	"""bam2bw writes what bam2bw 0.5.1 writes, and says what it left out."""

	path = write_lines(tmp_path / "renamed.tsv", RENAMED + [SHARED])
	bigwig, = bam2bw(tmp_path, path, sizes, "-f", "-u")
	assert BigWigReader(bigwig).read("chr3", [0], 10)[0].tolist() == [1] + \
		[0] * 8 + [1]
	err = capsys.readouterr().err
	assert err == "figwig bam2bw: warning: " + renamed_message(path, sizes, 9) + (
		"\n")


def test_bam2bw_writes_a_file_with_no_line_kept(tmp_path, sizes, capsys):
	path = write_lines(tmp_path / "renamed.tsv", RENAMED)
	bigwig, = bam2bw(tmp_path, path, sizes, "-f", "-u")
	assert os.path.exists(bigwig)
	assert capsys.readouterr().err == ("figwig bam2bw: warning: " +
		renamed_message(path, sizes, 8) + "\n")


def test_lines_left_out_of_files_read_in_processes(tmp_path, sizes, capsys):
	"""Gzipped files without BGZF blocks are read in processes of their own, and
	each is reported with its own count, in the order given."""

	paths = []
	for k in range(3):
		path = tmp_path / "part{}.tsv.gz".format(k)
		lines = [("chr1", 5, 9)] * 4 + [("chrUN", 5, 9)] * k
		path.write_bytes(gzip.compress("".join("{}\t{}\t{}\n".format(*line) for
			line in lines).encode()))
		paths.append(str(path))
	bam2fw(tmp_path, paths, sizes, "-u", "-p", "4")
	assert [line.split(" are on ")[0] for line in capsys.readouterr().err
		.splitlines()] == ["figwig bam2fw: warning: {} of the {} lines of {} ({}%)"
		.format(k, 4 + k, paths[k], share) for k, share in ((1, 20), (2, 33.33))]


def test_left_out_message_order_and_share():
	"""Chromosomes with equal counts are listed by name, whatever order the
	threads found them in, and a share is 100% only when no line is kept and
	never written with an exponent."""

	def say(total, missing):
		return figwig.bam2bw._left_out("f.bed", "s", [("chr1", 9)], (total,
			missing))

	message, refuse = say(9, {"c": 1, "a": 1, "b": 3})
	assert message == ("5 of the 9 lines of f.bed (55.56%) are on chromosomes not "
		"in s, and were left out: b (3), a (1), c (1).") and not refuse
	message, refuse = say(10 ** 7, {"a": 10 ** 7 - 1})
	assert "(>99.99%)" in message and not refuse
	message, refuse = say(10 ** 7, {"a": 2})
	assert "(<0.01%)" in message and not refuse
	message, refuse = say(10 ** 7, {"a": 10 ** 7})
	assert "(100%)" in message and refuse
	assert say(9, {}) == say(0, {}) == (None, False)


def test_files_without_lines_left_out_say_nothing(tmp_path, sizes, bam, capsys):
	path = write_lines(tmp_path / "kept.tsv", FRAGMENTS[:-1])
	bam2fw(tmp_path / "tsv", [path], sizes, "-f", "-u")
	bam2fw(tmp_path / "cells", [path], sizes, "-f", "--barcode-column", "4")
	bam2bw(tmp_path / "bw", path, sizes, "-f", "-u")
	kept = str(write_bam(tmp_path / "kept.bam", BAM_CHROM_SIZES, READS[:-1],
		unmapped=UNMAPPED))
	bam2fw(tmp_path / "bam", [kept], sizes)
	bam2bw(tmp_path / "bw", kept, sizes)
	assert "warning" not in capsys.readouterr().err


# A header with the main chromosomes named the other way and a contig named as
# the sizes name it, as a 10x BAM has against Ensembl's sizes, and one
# read on that contig.
OTHER_NAMES = [("1", 1000), ("2", 500), ("chr3", 200)]
BAM_READS = [("1", 10 * i, 30, bool(i % 2)) for i in range(20)] + [("2", 10 *
	i, 30, False) for i in range(5)]
CONTIG_READ = ("chr3", 50, 30, False)


def as_cram(path):
	"""A copy of the BAM at `path` as a CRAM beside it, whose sequences are
	stored against a reference that is then deleted."""

	import pysam

	fasta = path[:-4] + ".reference.fa"
	with pysam.AlignmentFile(path) as source:
		with open(fasta, "w") as handle:
			for name, length in zip(source.references, source.lengths):
				handle.write(">{}\n{}\n".format(name, "C" * length))
		with pysam.AlignmentFile(path[:-3] + "cram", "wc", template=source,
				reference_filename=fasta) as target:
			for read in source:
				target.write(read)
	os.remove(fasta)
	os.remove(fasta + ".fai")
	return path[:-3] + "cram"


@pytest.mark.parametrize("command", ["bam2bw", "bam2fw"])
@pytest.mark.parametrize("route", ["one thread", "threads", "pysam", "sam",
	"cram", "mate pairs", "coverage", "indexed"])
def test_reads_left_out_of_a_bam(tmp_path, sizes, command, route, capsys,
		monkeypatch):
	"""Every reader of BAM, SAM and CRAM files counts the mapped reads on
	chromosomes the sizes do not name, and not the unmapped ones. With one
	read kept the file is converted with a warning; with none, though the
	header shares a chromosome, bam2fw refuses it and bam2bw warns."""

	import pysam
	import figwig._indexed

	flags = {"one thread": ["-p", "1"], "threads": ["-p", "4"], "mate pairs":
		["-mp"], "coverage": ["-c"], "indexed": ["-c"]}.get(route, [])
	indexed = []
	original = figwig._indexed._indexed_coverage
	monkeypatch.setattr(figwig._indexed, "_indexed_coverage", lambda *args,
		**kwargs: indexed.append(1) or original(*args, **kwargs))
	if route == "pysam":
		monkeypatch.setattr(figwig.bam2bw, "count_bam_reads", lambda *args: None)

	for name, reads, share in (("one", BAM_READS + [CONTIG_READ], "25 of the 26 "
			"mapped reads of {} (96.15%)"), ("none", BAM_READS, "25 of the 25 mapped "
			"reads of {} (100%)")):
		folder = tmp_path / name
		folder.mkdir()
		path = sorted_indexed(folder / "reads.bam", OTHER_NAMES, reads,
			unmapped=[("1", 500, 20), ("chr3", 60, 20)])
		if route != "indexed":
			path = str(folder / "unsorted" / "reads.bam")
		if route == "sam":
			with pysam.AlignmentFile(path) as source, pysam.AlignmentFile(path[:-3] +
					"sam", "w", template=source) as target:
				for read in source:
					target.write(read)
			path = path[:-3] + "sam"
		if route == "cram":
			path = as_cram(path)
		message = ("figwig {}: {}{} are on chromosomes not in {}, and were left "
			"out: 1 (20), 2 (5). The sizes name these chromosomes differently ('1' "
			"is 'chr1', '2' is 'chr2'): give sizes that name the chromosomes as the "
			"file does.").format(command, "{}", share.format(path), sizes)
		capsys.readouterr()
		if command == "bam2bw":
			assert os.path.exists(bam2bw(folder, path, sizes, "-u", *flags)[0])
		elif name == "none":
			with pytest.raises(SystemExit) as refused:
				bam2fw(folder, [path], sizes, "-u", *flags)
			assert str(refused.value) == message.format("")
			assert not os.path.exists(folder / "out.fw")
			assert len(indexed) == (route == "indexed")
			continue
		else:
			out = bam2fw(folder, [path], sizes, "-u", *flags)
			assert FigWigReader(out).stats["sum"].sum() == {"mate pairs": 0,
				"coverage": 30, "indexed": 30}.get(route, 1)
		assert capsys.readouterr().err == message.format("warning: ") + "\n"
	assert bool(indexed) == (route == "indexed")


def test_index_of_another_bam_does_not_refuse(tmp_path, sizes, capsys):
	"""An index whose reads are all on chromosomes the sizes do not name is
	not enough to refuse a file: its reads are counted from the file."""

	import shutil

	path = sorted_indexed(tmp_path / "reads.bam", OTHER_NAMES, [("chr3", 50, 30,
		False)] * 3)
	other = sorted_indexed(tmp_path / "other.bam", OTHER_NAMES, BAM_READS[:3])
	shutil.copy(other + ".bai", path + ".bai")
	out = bam2fw(tmp_path, [path], sizes, "-c", "-u")
	assert FigWigReader(out).stats["sum"].tolist() == [90]
	assert "warning" not in capsys.readouterr().err


@pytest.mark.parametrize("threads", ["1", "4"])
def test_reads_left_out_across_batches(tmp_path, sizes, capsys, monkeypatch,
		threads):
	"""The counts add up over the batches of blocks a BAM is read in."""

	monkeypatch.setattr(figwig.bam2bw, "_BGZF_BATCH", 1)
	reads = [("1" if i % 3 else "chr3", i % 150, 40, False) for i in range(6000)]
	path = str(write_bam(tmp_path / "long.bam", OTHER_NAMES, reads, seed=1))
	assert os.path.getsize(path) > 1 << 16
	bam2bw(tmp_path, path, sizes, "-p", threads)
	assert ("4,000 of the 6,000 mapped reads of {} (66.67%)".format(path) in
		capsys.readouterr().err)


def test_reads_mapped_to_no_chromosome_are_left_out(tmp_path, sizes, capsys,
		monkeypatch):
	"""A read flagged as mapped with no reference is counted under SAM's name
	for none, by the block reader and by the pysam loop."""

	import pysam

	path = str(tmp_path / "none.bam")
	with pysam.AlignmentFile(path, "wb", header={"HD": {"VN": "1.6"}, "SQ": [
			{"SN": "chr1", "LN": 1000}]}) as handle:
		for tid in (0, -1, -1):
			read = pysam.AlignedSegment()
			read.query_name, read.query_sequence = "r", "A" * 10
			read.reference_id, read.reference_start = tid, 5 if tid == 0 else -1
			read.cigartuples = [(0, 10)]
			read.flag = 0
			handle.write(read)
	errors = []
	for loop in (False, True):
		if loop:
			monkeypatch.setattr(figwig.bam2bw, "count_bam_reads", lambda *args: None)
		bam2bw(tmp_path, path, sizes)
		errors.append(capsys.readouterr().err)
	assert errors[0] == errors[1] == ("figwig bam2bw: warning: 2 of the 3 mapped "
		"reads of {} (66.67%) are on chromosomes not in {}, and were left out: * "
		"(2).\n".format(path, sizes))


@pytest.mark.parametrize("flags", [[], ["-u", "-f"], ["-3p", "-ps", "4"],
	["-c"], ["-c", "-r", "-u"], ["-p", "4"]])
def test_cram_gives_what_its_bam_gives(tmp_path, indexed_bams, sizes, flags,
		monkeypatch):
	"""A CRAM is read without the reference its sequences are stored
	against, which is gone, into the same bigWigs and tracks as its BAM."""

	import shutil

	monkeypatch.setenv("REF_PATH", str(tmp_path / "none"))
	monkeypatch.setenv("REF_CACHE", str(tmp_path / "none"))
	bam = str(tmp_path / "reads.bam")
	shutil.copy(indexed_bams[0], bam)
	cram = as_cram(bam)
	decoded = subprocess.run([sys.executable, "-c", "import pysam, sys; "
		"list(pysam.AlignmentFile(sys.argv[1], 'rc').fetch(until_eof=True))", cram],
		capture_output=True)
	assert decoded.returncode != 0

	for ours, theirs in zip(bam2bw(tmp_path, cram, sizes, *flags), bam2bw(
			tmp_path, bam, sizes, *flags)):
		assert Path(ours).read_bytes() == Path(theirs).read_bytes()
	outputs = [bam2fw(tmp_path / kind, [path], sizes, *flags) for kind, path in
		(("cram", cram), ("bam", bam))]
	assert Path(outputs[0]).read_bytes() == Path(outputs[1]).read_bytes()


def test_cram_mate_pairs_and_several_files(tmp_path, sizes):
	"""-mp takes a CRAM, and CRAMs beside a BAM are read in processes."""

	import pysam

	bam = str(tmp_path / "pairs.bam")
	with pysam.AlignmentFile(bam, "wb", header={"HD": {"VN": "1.6"}, "SQ": [
			{"SN": "chr1", "LN": 1000}]}) as handle:
		for i in range(20):
			for first in (True, False):
				read = pysam.AlignedSegment()
				read.query_name, read.query_sequence = "p%d" % i, "A" * 20
				read.reference_id = read.next_reference_id = 0
				read.reference_start = 10 * i + (0 if first else 100)
				read.next_reference_start = 10 * i + (100 if first else 0)
				read.cigartuples = [(0, 20)]
				read.flag = 99 if first else 147
				handle.write(read)
	cram = as_cram(bam)
	for ours, theirs in zip(bam2bw(tmp_path, cram, sizes, "-mp"), bam2bw(
			tmp_path, bam, sizes, "-mp")):
		assert Path(ours).read_bytes() == Path(theirs).read_bytes()
	pairs = bam2bw(tmp_path, cram, sizes, "-mp", "-u")[0]
	assert BigWigReader(pairs).read("chr1", [0], 1000).sum() == 20

	other = str(write_bam(tmp_path / "other.bam", BAM_CHROM_SIZES, READS[:-1]))
	third = as_cram(str(write_bam(tmp_path / "third.bam", BAM_CHROM_SIZES,
		OTHER_READS)))
	mixed = FigWigReader(bam2fw(tmp_path / "mixed", [cram, other, third], sizes,
		"-u", "-p", "3"))
	assert [track["name"] for track in mixed.tracks] == ["pairs", "other", "third"]
	assert mixed.stats["sum"].tolist() == [40, 8, 4]


def test_cram_header_is_checked_against_the_sizes(tmp_path, capsys):
	"""A CRAM of another assembly is refused by bam2fw and warned of by the
	bam2bw command, from its header, as a BAM is."""

	cram = as_cram(str(write_bam(tmp_path / "r.bam", BAM_CHROM_SIZES, READS)))
	other = tmp_path / "other.sizes"
	other.write_text("chr1\t1001\nchr2\t500\nchr3\t200\nchrUN\t100\n")
	with pytest.raises(SystemExit, match="must be on one assembly"):
		bam2fw(tmp_path, [cram], str(other))
	main(["bam2bw", cram, "-s", str(other), "-n", str(tmp_path / "o")])
	assert "must be on one assembly" in capsys.readouterr().err


def test_crams_are_shared_among_processes(tmp_path):
	"""pysam's loop runs on one core, so several CRAMs take a process each."""

	paths = [str(tmp_path / name) for name in ("a.cram", "b.cram", "c.bam")]
	for path in paths:
		Path(path).touch()
	args = argparse.Namespace(filename=paths, mate_pairs=False)
	assert figwig.bam2bw._plan(args, 4) == ([2], [0, 1], 2, 2)


## Fragments counted a chromosome at a time (`figwig._stream`)

import figwig._stream  # noqa: E402
import figwig._window  # noqa: E402

STREAM_SIZES = [("chrB", 1000), ("chrA", 700), ("chrC", 90), ("chrD", 5000)]


def stream_rows(seed=0, n=400, order=("chrB", "chrA", "chrC", "chrD")):
	"""Fragments grouped by chromosome in `order`, by default that of the
	sizes, and sorted within each; their ends cross tile boundaries, and
	some are outside the chromosome or become so with a shift."""

	rng = numpy.random.default_rng(seed)
	lengths = dict(STREAM_SIZES)
	rows = []
	for chrom in order:
		size = lengths[chrom]
		starts = numpy.sort(rng.integers(-3, size + 3, n))
		for start in starts:
			rows.append((chrom, int(start), int(start) + int(rng.integers(1, 60)),
				"cell", 1))
		# A hot base and a run of repeats.
		rows += [(chrom, 5, 40, "cell", 1)] * 7
	return rows


@pytest.fixture
def stream_sizes(tmp_path_factory):
	path = tmp_path_factory.mktemp("stream") / "stream.chrom.sizes"
	return str(write_chrom_sizes(path, STREAM_SIZES))


@pytest.fixture(autouse=True)
def temporary_folder(tmp_path_factory, monkeypatch):
	"""A folder of each test's own for temporary files, so that the tests that
	check that none is left do not find those of tests running beside them."""

	monkeypatch.setattr(tempfile, "tempdir", str(tmp_path_factory.mktemp(
		"temporary")))


@pytest.fixture
def spy(monkeypatch):
	"""The chromosomes `count_chromosomes` emitted, in order, and how often
	it was called."""

	record = {"calls": 0, "emitted": []}
	original = figwig._stream.count_chromosomes
	# The sliding window takes sorted files before this path does.
	monkeypatch.setattr(figwig._window, "bam2fw_window", lambda *args: None)

	def wrapper(filename, args, chroms, sizes, idx, name, threads, emit):
		record["calls"] += 1

		def watch(chrom, dense, parts):
			record["emitted"].append((chrom, dense is not None))
			emit(chrom, dense, parts)

		return original(filename, args, chroms, sizes, idx, name, threads, watch)

	monkeypatch.setattr(figwig._stream, "count_chromosomes", wrapper)
	return record


def read_everything(path):
	reader = FigWigReader(path)
	out = {}
	for chrom, length in reader.chrom_sizes.items():
		out[chrom] = reader.read(chrom, [0], length)
	return [t["name"] for t in reader.tracks], out


def whole_file_path(tmp_path, filenames, sizes, monkeypatch, *flags):
	"""The file the whole-file reader writes."""

	with monkeypatch.context() as patch:
		patch.setattr(figwig._window, "bam2fw_window", lambda *args: None)
		patch.setattr(figwig._stream, "bam2fw_counts", lambda *args: False)
		return bam2fw(tmp_path / "whole", filenames, sizes, *flags)


def assert_same_values(a, b):
	names_a, values_a = read_everything(a)
	names_b, values_b = read_everything(b)
	assert names_a == names_b
	assert list(values_a) == list(values_b)
	for chrom in values_a:
		assert values_a[chrom].dtype == values_b[chrom].dtype
		numpy.testing.assert_array_equal(values_a[chrom], values_b[chrom])


@pytest.mark.parametrize("flags", [("-f",), ("-f", "-u"), ("-f", "-ps", "4",
	"-ns", "-4"), ("-f", "-ps", "-6", "-ns", "9", "-u"), ("-3p",), (),
	("-f", "-sf", "2.5"), ("-f", "-u", "-t", "16")])
@pytest.mark.parametrize("name,cores", [("rows.tsv", "1"), ("rows.tsv.gz",
	"1"), ("rows.tsv.gz", "3"), ("rows.tsv", "3")])
def test_stream_is_the_whole_file_reader(tmp_path, stream_sizes, monkeypatch,
		spy, flags, name, cores):
	path = str(write_intervals(tmp_path / name, stream_rows()))
	flags = flags + ("-t", "16") if "-t" not in flags else flags
	flags = flags + ("-p", cores)
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, *flags)
	assert spy["calls"] == 1
	assert [chrom for chrom, _ in spy["emitted"]] == ["chrB", "chrA", "chrC",
		"chrD"]
	assert_same_values(streamed, whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, *flags))


@pytest.mark.parametrize("order", [("chrC", "chrA", "chrD", "chrB"), ("chrD",
	"chrC", "chrB", "chrA"), ("chrA", "chrC", "chrB"), ("chrB", "chrC", "chrA"),
	("chrC",)])
@pytest.mark.parametrize("cores", ["1", "3"])
def test_chromosomes_out_of_the_order_of_the_sizes(tmp_path, stream_sizes,
		monkeypatch, spy, order, cores):
	"""The chromosomes of a file in another order than the sizes' are read in
	the order of the sizes, once, and the file is the one of the whole-file
	reader."""

	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(11,
		order=order)))
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-p",
		cores)
	assert [chrom for chrom, _ in spy["emitted"]] == [chrom for chrom, _ in
		STREAM_SIZES if chrom in order]
	assert_same_values(streamed, whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, "-f", "-p", cores))
	with open(streamed, "rb") as a, open(str(tmp_path / "whole" / "out.fw"),
			"rb") as b:
		assert a.read() == b.read()
	assert [name for name in os.listdir(tempfile.gettempdir()) if name.startswith(
		"figwig-bam2fw-")] == []


@pytest.mark.parametrize("bases", [0, 10**9])
def test_dense_and_sorted_counting_agree(tmp_path, stream_sizes, monkeypatch,
		spy, bases):
	"""Every chromosome is counted in an array, or every one by sorting its
	keys."""

	monkeypatch.setattr(figwig._stream, "_SPARSE_BASES", bases)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(1)))
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-ns",
		"2", "-p", "1")
	assert {dense for _, dense in spy["emitted"]} == {bases > 0}
	assert_same_values(streamed, whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, "-f", "-ns", "2", "-p", "1"))


@pytest.mark.parametrize("bases", [0, 10**9])
@pytest.mark.parametrize("cores", ["1", "3"])
def test_chromosomes_written_in_slices(tmp_path, stream_sizes, monkeypatch,
		capsys, bases, cores):
	"""A chromosome extracted a tile at a time, from an array or from its keys,
	gives the file and the discarded entries of one extracted whole."""

	monkeypatch.setattr(figwig._stream, "_SPARSE_BASES", bases)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(6)))
	flags = ("-f", "-t", "1024", "-sf", "2.5", "-p", cores)
	whole = bam2fw(tmp_path / "one", [path], stream_sizes, *flags)
	said = capsys.readouterr().out
	monkeypatch.setattr(figwig._stream, "_SLICE", 1024)
	sliced = bam2fw(tmp_path / "many", [path], stream_sizes, *flags)
	assert capsys.readouterr().out == said
	assert "discarded" in said
	with open(sliced, "rb") as a, open(whole, "rb") as b:
		assert a.read() == b.read()


def test_dense_counts_turn_into_64_bit(tmp_path, stream_sizes, monkeypatch):
	monkeypatch.setattr(figwig._window, "bam2fw_window", lambda *args: None)
	monkeypatch.setattr(figwig._stream, "_SPARSE_BASES", 10**9)
	monkeypatch.setattr(figwig._stream, "_LIMIT", 50)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(2)))
	seen = []
	original = figwig._stream._write_counts

	def watch(writer, track, chrom, size, counts, *args):
		seen.append(counts.dtype)
		return original(writer, track, chrom, size, counts, *args)

	monkeypatch.setattr(figwig._stream, "_write_counts", watch)
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-p", "1")
	assert numpy.dtype("uint64") in seen
	assert_same_values(streamed, whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, "-f", "-p", "1"))


def test_stream_across_blocks_and_units(tmp_path, stream_sizes, monkeypatch):
	"""Blocks and units that end in the middle of a chromosome, and a
	chromosome that starts in the middle of one."""

	rows = stream_rows(3, n=900)
	plain = str(write_intervals(tmp_path / "rows.tsv", rows))
	import pysam
	os.makedirs(tmp_path / "gz")
	bgzf = str(tmp_path / "gz" / "rows.tsv.gz")
	pysam.tabix_compress(plain, bgzf)
	whole = whole_file_path(tmp_path, [plain], stream_sizes, monkeypatch, "-f",
		"-p", "1")
	monkeypatch.setattr(figwig.bam2bw, "_INTERVAL_BLOCK", 100)
	small = bam2fw(tmp_path / "blocks", [plain], stream_sizes, "-f", "-p", "1")
	assert_same_values(small, whole)
	monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BLOCKS", 1)
	units = bam2fw(tmp_path / "units", [bgzf], stream_sizes, "-f", "-p", "4")
	assert_same_values(units, whole)


def test_stream_several_files(tmp_path, stream_sizes, monkeypatch, spy):
	first = str(write_intervals(tmp_path / "first.tsv", stream_rows(4)))
	import pysam
	second = str(write_intervals(tmp_path / "second.tsv", stream_rows(5,
		order=("chrA", "chrD"))))
	pysam.tabix_compress(second, second + ".gz")
	second += ".gz"
	streamed = bam2fw(tmp_path / "stream", [first, second], stream_sizes, "-f",
		"-p", "2")
	assert spy["calls"] == 2
	assert_same_values(streamed, whole_file_path(tmp_path, [first, second],
		stream_sizes, monkeypatch, "-f", "-p", "2"))
	# A gzip file that is not BGZF is read on one thread by a process of the
	# pool, beside the others, and the files go through the whole-file reader.
	plain_gz = str(write_intervals(tmp_path / "plain.tsv.gz", stream_rows(6)))
	bam2fw(tmp_path / "pooled", [first, plain_gz], stream_sizes, "-f", "-p", "2")
	assert spy["calls"] == 2


def test_stream_reports_what_is_outside_the_sizes(tmp_path, stream_sizes,
		monkeypatch, capsys):
	rows = stream_rows(6) + [("chrB", 5000, 5010, "cell", 1)]
	rows.sort(key=lambda row: ["chrB", "chrA", "chrC", "chrD"].index(row[0]))
	path = str(write_intervals(tmp_path / "rows.tsv", rows))
	bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-ns", "3")
	streamed = capsys.readouterr().out
	whole_file_path(tmp_path, [path], stream_sizes, monkeypatch, "-f", "-ns",
		"3")
	whole = capsys.readouterr().out
	assert "fell outside" in streamed
	assert sorted(streamed.split(" (")[1].split(", ")) == sorted(whole.split(
		" (")[1].split(", "))
	assert streamed.split(" ")[0] == whole.split(" ")[0]


def test_stream_names_chromosomes_not_in_the_sizes(tmp_path, stream_sizes,
		capsys):
	rows = stream_rows(7) + [("chrZ", 5, 50, "cell", 1)]
	path = str(write_intervals(tmp_path / "rows.tsv", rows))
	bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-v")
	assert "chrZ encountered in input but not in FASTA/chrom sizes." in \
		capsys.readouterr().out


def test_unsorted_file_is_read_as_a_whole(tmp_path, stream_sizes, monkeypatch,
		spy, capsys):
	"""A chromosome that comes back leaves nothing of the streamed attempt,
	and the file is counted as before."""

	rows = stream_rows(8)
	rows = rows[:200] + [("chrA", 10, 30, "cell", 1)] + rows[200:]
	path = str(write_intervals(tmp_path / "rows.tsv", rows))
	out = str(tmp_path / "out")
	main(["bam2fw", path, "-s", stream_sizes, "-n", out, "-f", "-p", "2", "-v"])
	assert spy["calls"] == 1
	assert "counting" in capsys.readouterr().out
	assert_same_values(out + ".fw", whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, "-f", "-p", "2"))
	assert [name for name in os.listdir(tmp_path) if name.startswith("out")] == [
		"out.fw"]


def test_unsorted_positions_within_chromosomes_are_streamed(tmp_path,
		stream_sizes, monkeypatch, spy):
	rng = numpy.random.default_rng(9)
	rows = stream_rows(9)
	groups = {}
	for row in rows:
		groups.setdefault(row[0], []).append(row)
	rows = []
	for chrom, group in groups.items():
		rng.shuffle(group)
		rows += group
	path = str(write_intervals(tmp_path / "rows.tsv.gz", rows))
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-p", "2")
	assert len(spy["emitted"]) == 4
	assert_same_values(streamed, whole_file_path(tmp_path, [path],
		stream_sizes, monkeypatch, "-f", "-p", "2"))


def test_stream_leaves_other_runs_to_the_whole_file_reader(tmp_path, bam,
		other_bam, sizes, tsv_gz, monkeypatch, spy):
	bam2fw(tmp_path / "bam", [bam], sizes, "-f")
	bam2fw(tmp_path / "depth", [tsv_gz], sizes, "-f", "-r")
	bam2fw(tmp_path / "coverage", [tsv_gz], sizes, "-c", "-r")
	bam2fw(tmp_path / "mixed", [tsv_gz, other_bam], sizes, "-f")
	assert spy["calls"] == 0
	bam2fw(tmp_path / "tsv", [tsv_gz], sizes, "-f")
	assert spy["calls"] == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_stream_falls_back_on_lines_only_the_per_line_loop_reads(tmp_path,
		stream_sizes, monkeypatch, spy):
	rows = stream_rows(10)
	rows.insert(30, ("chrC", "12.0", "40.0", "cell", 1))
	path = str(write_intervals(tmp_path / "rows.tsv", rows))
	out = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-p", "1")
	assert_same_values(out, whole_file_path(tmp_path, [path], stream_sizes,
		monkeypatch, "-f", "-p", "1"))


def test_stream_memory_does_not_follow_the_fragments(tmp_path, stream_sizes):
	"""Peak memory of counting a chromosome, a hundred times over, with
	tracemalloc: the second hundred thousand fragments cost nothing."""

	import tracemalloc

	args = figwig.bam2fw._parser("figwig bam2fw").parse_args(["x.tsv", "-s",
		"y", "-n", "z", "-f", "-p", "1"])
	chroms, sizes = ["chrA"], [100_000]

	def peak(n):
		rng = numpy.random.default_rng(0)
		starts = numpy.sort(rng.integers(0, 99_000, n))
		rows = [("chrA", int(s), int(s) + 50) for s in starts]
		path = str(write_intervals(tmp_path / "{}.tsv".format(n), rows))
		tracemalloc.start()
		figwig._stream.count_chromosomes(path, args, chroms, sizes, 0, "x", 1,
			lambda *args: None)
		_, high = tracemalloc.get_traced_memory()
		tracemalloc.stop()
		return high

	small, large = peak(20_000), peak(200_000)
	assert large < 2 * small + 2_000_000


@pytest.mark.parametrize("flags", [("-u",), (), ("-u", "-ps", "-2", "-ns", "3"),
	("-u", "-sf", "2.5"), ("-u", "-t", "1024")])
@pytest.mark.parametrize("cores", ["1", "3"])
@pytest.mark.parametrize("bases", [0, 10**9])
def test_stream_coverage(tmp_path, stream_sizes, monkeypatch, spy, capsys, flags,
		cores, bases):
	"""Coverage counted a chromosome at a time, in an array of events or by
	sorting them, gives the file and the message of the whole-file reader."""

	monkeypatch.setattr(figwig._stream, "_SPARSE_BASES", bases)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(7)))
	flags = ("-c",) + flags + ("-p", cores)
	whole = whole_file_path(tmp_path, [path], stream_sizes, monkeypatch, *flags)
	said = capsys.readouterr().out
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, *flags)
	assert spy["calls"] == 1
	assert {dense for _, dense in spy["emitted"]} == {bases > 0}
	assert capsys.readouterr().out == said
	with open(streamed, "rb") as a, open(whole, "rb") as b:
		assert a.read() == b.read()


@pytest.mark.parametrize("flags", [("-u",), ()])
def test_stream_coverage_out_of_order_and_64_bit(tmp_path, stream_sizes,
		monkeypatch, flags):
	monkeypatch.setattr(figwig._stream, "_SPARSE_BASES", 10**9)
	monkeypatch.setattr(figwig._stream, "_EVENT_LIMIT", 50)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(8,
		order=("chrD", "chrA", "chrB"))))
	second = str(write_intervals(tmp_path / "more.tsv", stream_rows(9)))
	flags = ("-c",) + flags + ("-p", "3")
	streamed = bam2fw(tmp_path / "stream", [path, second], stream_sizes, *flags)
	whole = whole_file_path(tmp_path, [path, second], stream_sizes, monkeypatch,
		*flags)
	with open(streamed, "rb") as a, open(whole, "rb") as b:
		assert a.read() == b.read()


def cell_rows(seed, n=300):
	"""Fragments of a few hundred cells, grouped by no chromosome order."""

	rng = numpy.random.default_rng(seed)
	rows = []
	for _ in range(n):
		chrom, size = STREAM_SIZES[int(rng.integers(len(STREAM_SIZES)))]
		start = int(rng.integers(-3, size))
		rows.append((chrom, start, start + int(rng.integers(1, 60)),
			"cell{}".format(int(rng.integers(40))), 1))
	return rows


@pytest.mark.parametrize("flags", [("-f",), ("-f", "-r", "-sf", "2.5"), (),
	("-f", "--groups", "7"), ("-f", "--cells")])
@pytest.mark.parametrize("cores", ["1", "3"])
@pytest.mark.parametrize("name", ["rows.tsv", "rows.tsv.gz"])
def test_barcode_keys_on_disk(tmp_path, stream_sizes, monkeypatch, capsys,
		flags, cores, name):
	"""Keys kept in files give the file and the messages of keys held in
	memory, and leave nothing behind."""

	import pysam
	rows = sorted(cell_rows(1), key=lambda row: (row[0], row[1]))
	plain = str(write_intervals(tmp_path / "rows.tsv", rows))
	other = str(write_intervals(tmp_path / "other.tsv", sorted(cell_rows(2),
		key=lambda row: (row[0], row[1]))))
	path = plain
	if name.endswith(".gz"):
		path = str(tmp_path / name)
		pysam.tabix_compress(plain, path)
	if "--cells" in flags:
		cells = tmp_path / "cells.tsv"
		cells.write_text("barcode\n" + "".join("cell{}\n".format(k) for k in
			range(0, 40, 2)))
		flags = flags + (str(cells),)
	flags = ("--barcode-column", "4", "-p", cores) + flags
	monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BLOCKS", 1)

	held = bam2fw(tmp_path / "held", [path, other], stream_sizes, *flags)
	said = capsys.readouterr().out
	monkeypatch.setattr(figwig._cells, "_HELD_KEYS", 100)
	spilled = bam2fw(tmp_path / "spilled", [path, other], stream_sizes, *flags)
	assert capsys.readouterr().out == said
	with open(spilled, "rb") as a, open(held, "rb") as b:
		assert a.read() == b.read()
	assert [name for name in os.listdir(tempfile.gettempdir()) if name.startswith(
		"figwig-cells-")] == []


@pytest.mark.parametrize("cores", ["1", "3"])
def test_plain_gzip_out_of_order_is_read_again(tmp_path, stream_sizes,
		monkeypatch, spy, cores):
	"""A gzip file that is not BGZF cannot be read from the middle, so each
	chromosome is kept until the file ends."""

	order = ("chrD", "chrA", "chrB")
	path = str(write_intervals(tmp_path / "rows.tsv.gz", stream_rows(12,
		order=order)))
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, "-f", "-p",
		cores)
	assert [chrom for chrom, _ in spy["emitted"]][-len(order):] == list(order)
	whole = whole_file_path(tmp_path, [path], stream_sizes, monkeypatch, "-f",
		"-p", cores)
	with open(streamed, "rb") as a, open(whole, "rb") as b:
		assert a.read() == b.read()


@pytest.mark.parametrize("end", [True, False])
@pytest.mark.parametrize("compressed", [True, False])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_segments_in_the_order_of_the_sizes(tmp_path, end, compressed, seed):
	"""Files of many BGZF blocks, with chromosomes of one line and of many:
	the segments hold every line once, a chromosome at a time."""

	import pysam
	from figwig._order import plan
	from figwig._order import units

	rng = numpy.random.default_rng(seed)
	chroms = ["chr{}".format(k) for k in range(1, 13)]
	present = sorted(rng.choice(chroms, 9, replace=False).tolist()) + ["un1",
		"un2"]
	lines = ["# a header\n"]
	for chrom in present:
		n = int(rng.choice([1, 2, 3000, 40000]))
		lines += ["{}\t{}\t{}\tAAAC-1\t1\n".format(chrom, k, k + 7) for k in
			range(n)]
	text = "".join(lines)
	if not end:
		text = text[:-1]
	path = tmp_path / "rows.tsv"
	path.write_text(text)
	if compressed:
		packed = str(tmp_path / "rows.tsv.gz")
		pysam.tabix_compress(str(path), packed)
		path = packed

	segments = plan(str(path), compressed, chroms)
	assert segments is not None
	got = bytearray()
	with open(path, "rb") as handle:
		for unit in units(handle, compressed, segments):
			if isinstance(unit, tuple):
				data, spans = unit
				for at, size in spans:
					got += zlib.decompress(bytes(data[at:at + size]), 31)
			else:
				got += unit

	expected = [line for chrom in chroms + ["un1", "un2"] for line in
		text.splitlines() if line.split("\t")[0] == chrom]
	assert [line for line in got.decode().splitlines() if line and line[0]
		!= "#"] == expected


def test_no_segments_for_files_in_order_or_not_grouped(tmp_path):
	from figwig._order import plan

	for k, order in enumerate((["chrA", "chrB"], ["chrB", "chrA", "chrB"])):
		path = tmp_path / "{}.tsv".format(k)
		path.write_text("".join("{}\t1\t5\n".format(chrom) for chrom in order))
		assert plan(str(path), False, ["chrA", "chrB"]) is None


@pytest.mark.parametrize("cores", ["1", "3"])
@pytest.mark.parametrize("flags", [(), ("-f", "-u"), ("-c", "-u")])
def test_a_chromosome_interleaved_within_a_block(tmp_path, stream_sizes,
		monkeypatch, flags, cores):
	"""A file that leaves a chromosome and comes back to it within one block,
	ending on it, is read as a whole."""

	path = str(write_intervals(tmp_path / "rows.tsv", [("chrB", 10, 20),
		("chrA", 30, 40), ("chrB", 50, 60)]))
	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, *flags, "-p",
		cores)
	whole = whole_file_path(tmp_path, [path], stream_sizes, monkeypatch,
		*flags, "-p", cores)
	with open(streamed, "rb") as a, open(whole, "rb") as b:
		assert a.read() == b.read()


@pytest.mark.parametrize("cores", ["1", "3"])
def test_discarded_entries_are_listed_in_the_order_of_the_sizes(tmp_path,
		stream_sizes, capsys, cores):
	"""Also from a gzip file whose chromosomes come in another order."""

	path = str(write_intervals(tmp_path / "rows.tsv.gz", [("chrA", -5, 20),
		("chrB", -5, 20)]))
	bam2fw(tmp_path / "stream", [path], stream_sizes, "-p", cores)
	assert "(chrB: 1, chrA: 1)" in capsys.readouterr().out


def test_sizes_with_many_sequences_are_read_as_a_whole(tmp_path, stream_sizes,
		monkeypatch, spy):
	monkeypatch.setattr(figwig._stream, "_MOST_CHROMS", len(STREAM_SIZES) - 1)
	path = str(write_intervals(tmp_path / "rows.tsv", stream_rows(13)))
	bam2fw(tmp_path / "stream", [path], stream_sizes)
	assert spy["emitted"] == []


@pytest.mark.skipif(sys.platform == "win32", reason="needs a file size limit")
def test_barcode_keys_that_do_not_fit_on_disk_raise(monkeypatch):
	"""A key file cut short by a full disk is an error, not fewer counts."""

	import resource
	from figwig._cells import _Held
	from figwig._cells import _Keys

	monkeypatch.setattr(figwig._cells, "_HELD_KEYS", 1)
	keys = _Keys(_Held(), 40, True)
	soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
	resource.setrlimit(resource.RLIMIT_FSIZE, (1000, hard))
	try:
		with pytest.raises(OSError, match="figwig-cells-"):
			keys.add(numpy.arange(200, dtype=numpy.int64))
	finally:
		resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


# How a file reaches `count_chromosomes`: read in blocks on one core, in units
# on threads, as a gzip stream, with its chromosomes read in the order of the
# sizes, or twice with each chromosome kept in a temporary file.
LEFT_OUT_ROUTES = ["blocks", "units", "bgzf units", "gzip", "gzip on threads",
	"bgzf then gzip", "reordered", "reordered bgzf", "spilled"]


def write_route(folder, rows, route, monkeypatch):
	"""The rows as a file that `route` reads, and the flags for it."""

	import pysam

	folder.mkdir()
	plain = str(write_intervals(folder / "rows.tsv", rows))
	monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BYTES", 500)
	monkeypatch.setattr(figwig.bam2bw, "_IV_UNIT_BLOCKS", 1)
	monkeypatch.setattr(figwig.bam2bw, "_INTERVAL_BLOCK", 100)
	cores = "1" if route in ("blocks", "gzip", "spilled") else "3"
	path = plain + ".gz"
	if route in ("blocks", "units", "reordered"):
		path = plain
	elif route in ("bgzf units", "reordered bgzf"):
		pysam.tabix_compress(plain, path)
	elif route == "bgzf then gzip":
		text = Path(plain).read_bytes()
		cut = text.index(b"\n", len(text) // 2) + 1
		Path(plain).write_bytes(text[:cut])
		pysam.tabix_compress(plain, path)
		with open(path, "ab") as handle:
			handle.write(gzip.compress(text[cut:]))
	else:
		Path(path).write_bytes(gzip.compress(Path(plain).read_bytes()))
	return path, ("-p", cores)


@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize("route", LEFT_OUT_ROUTES)
def test_stream_reports_lines_left_out(tmp_path, stream_sizes, monkeypatch, spy,
		capsys, route, coverage):
	"""A file counted a chromosome at a time gives the warning, and the bytes,
	of the whole-file reader."""

	order = ("chrA", "chrB", "chrD") if route in ("reordered", "reordered bgzf",
		"spilled") else ("chrB", "chrA", "chrD")
	rows = stream_rows(12, n=5000 if "bgzf" in route else 400, order=order)
	kept = len(rows)
	middle = [row[0] for row in rows].index(order[1])
	rows[middle:middle] = [("B", 5, 50, "cell", 1)] * 300
	rows += [("chrZ", 5, 50, "cell", 1)] * 2
	path, flags = write_route(tmp_path / "in", rows, route, monkeypatch)
	flags += ("-c", "-u") if coverage else ("-f",)

	streamed = bam2fw(tmp_path / "stream", [path], stream_sizes, *flags)
	assert spy["calls"] == (2 if route == "spilled" else 1)
	message = capsys.readouterr().err
	assert message.startswith("figwig bam2fw: warning: 302 of the {:,} lines of {} "
		"(".format(kept + 302, path))
	assert "left out: B (300), chrZ (2). The sizes name these chromosomes " \
		"differently ('B' is 'chrB')" in message
	assert message.count("\n") == 1

	whole = whole_file_path(tmp_path, [path], stream_sizes, monkeypatch, *flags)
	assert capsys.readouterr().err == message
	assert Path(streamed).read_bytes() == Path(whole).read_bytes()


@pytest.mark.parametrize("coverage", [False, True])
@pytest.mark.parametrize("route", [route for route in LEFT_OUT_ROUTES if route
	not in ("reordered", "reordered bgzf", "spilled")])
def test_stream_refuses_a_file_with_no_line_kept(tmp_path, stream_sizes,
		monkeypatch, spy, route, coverage):
	"""The file at the output's path is left as it was, and the refusal does
	not read the file a second time."""

	rows = [(row[0][3:],) + row[1:] for row in stream_rows(13, n=5000 if "bgzf" in
		route else 400)]
	path, flags = write_route(tmp_path / "in", rows, route, monkeypatch)
	monkeypatch.setattr(figwig.bam2bw, "read_files", None)
	out = tmp_path / "out" / "out.fw"
	out.parent.mkdir()
	out.write_bytes(b"before")
	flags += ("-c", "-u") if coverage else ("-f",)
	with pytest.raises(SystemExit, match=r"^figwig bam2fw: {0:,} of the {0:,} "
			r"lines of .* \(100%\) are on chromosomes not in .*'B' is 'chrB'".format(
			len(rows))):
		main(["bam2fw", path, "-s", stream_sizes, "-n", str(out)[:-3], "--force",
			*flags])
	assert spy["calls"] == 1 and spy["emitted"] == []
	assert out.read_bytes() == b"before"
	assert os.listdir(out.parent) == ["out.fw"]


@pytest.mark.parametrize("cores", ["1", "3"])
def test_stream_lines_left_out_of_several_files(tmp_path, stream_sizes, spy,
		capsys, cores):
	"""Each file has a warning of its own, and one with no line kept refuses
	them all once the ones before it are counted."""

	paths = []
	for k, extra in enumerate((1, 0, 3)):
		paths.append(str(write_intervals(tmp_path / "f{}.tsv".format(k),
			stream_rows(k) + [("chrZ", 5, 50, "cell", 1)] * extra)))
	bam2fw(tmp_path / "all", paths, stream_sizes, "-f", "-p", cores)
	assert spy["calls"] == 3
	assert [line.split(" are on ")[0].split(" (")[0] for line in
		capsys.readouterr().err.splitlines()] == ["figwig bam2fw: warning: {} of "
		"the {:,} lines of {}".format(n, len(stream_rows()) + n, paths[k]) for k, n
		in ((0, 1), (2, 3))]

	paths[1] = str(write_intervals(tmp_path / "none.tsv", [("chrZ", 5, 50, "cell",
		1)]))
	with pytest.raises(SystemExit, match="1 of the 1 lines of .*none.tsv"):
		bam2fw(tmp_path / "none", paths, stream_sizes, "-f", "-p", cores)
	assert os.listdir(tmp_path / "none") == []


@pytest.mark.parametrize("route", [route for route in LEFT_OUT_ROUTES if route
	!= "bgzf then gzip"])
def test_lines_left_out_with_barcode_keys_on_disk(tmp_path, stream_sizes,
		monkeypatch, capsys, route):
	"""--barcode-column gives one warning whether its keys are kept in memory
	or on disk. It refuses a BGZF file that goes on as plain gzip."""

	import figwig._cells

	rows = stream_rows(14, n=5000 if "bgzf" in route else 400)
	kept = len(rows)
	rows[50:50] = [("B", 5, 50, "cell", 1)] * 300
	path, flags = write_route(tmp_path / "in", rows, route, monkeypatch)
	outputs = []
	for held in (1 << 26, 100):
		monkeypatch.setattr(figwig._cells, "_HELD_KEYS", held)
		outputs.append(Path(bam2fw(tmp_path / str(held), [path], stream_sizes, "-f",
			"--barcode-column", "4", *flags)).read_bytes())
		assert "warning: 300 of the {:,} lines of {} (".format(kept + 300, path) in \
			capsys.readouterr().err
	assert outputs[0] == outputs[1]


def test_a_chromosome_named_twice_in_the_sizes_is_refused(tmp_path):
	(tmp_path / 's.tsv').write_text('chr1\t100\nchr1\t200\n')
	(tmp_path / 'f.tsv').write_text('chr1\t1\t20\n')
	with pytest.raises(SystemExit, match='named twice'):
		main(['bam2fw', str(tmp_path / 'f.tsv'), '-s', str(tmp_path / 's.tsv'),
			'-n', str(tmp_path / 'a'), '-u', '-f'])


@pytest.mark.parametrize('command', ['bam2fw', 'bam2bw'])
def test_a_cut_short_gzip_file_is_a_message(tmp_path, command):
	data = gzip.compress(b'chr1\t1\t20\n' * 10_000)
	(tmp_path / 'f.tsv.gz').write_bytes(data[:len(data) // 2])
	(tmp_path / 's.tsv').write_text('chr1\t100\n')
	with pytest.raises(SystemExit, match='end-of-stream'):
		main([command, str(tmp_path / 'f.tsv.gz'), '-s', str(tmp_path / 's.tsv'),
			'-n', str(tmp_path / 'a'), '-u', '-f'])


@pytest.mark.parametrize('flags', [['-u'], [], ['-u', '-c']])
def test_the_metadata_dtype_column_sets_each_files_dtype(tmp_path, flags):
	(tmp_path / 's.tsv').write_text('chr1\t100\n')
	for name in ('a.tsv', 'b.tsv'):
		(tmp_path / name).write_text('chr1\t1\t20\n')
	(tmp_path / 'm.tsv').write_text('file\tdtype\na.tsv\tfloat32\nb.tsv\t\n')
	main(['bam2fw', str(tmp_path / 'a.tsv'), str(tmp_path / 'b.tsv'), '-s',
		str(tmp_path / 's.tsv'), '-n', str(tmp_path / 'out'), '-m',
		str(tmp_path / 'm.tsv'), '--dtype', 'uint16'] + flags)

	tracks = FigWigReader(str(tmp_path / 'out.fw')).tracks
	per_file = len(tracks) // 2
	assert [track['dtype'] for track in tracks] == ['float32'] * per_file + [
		'uint16'] * per_file
	assert all('dtype' not in track or track['dtype'] in ('float32', 'uint16')
		for track in tracks)


def window_reads(rng, sorted_reads):
	"""Reads on STREAM_SIZES's chromosomes, a few of them spliced far ahead."""

	rows = []
	for tid, (_, size) in enumerate(STREAM_SIZES):
		for _ in range(int(rng.choice([0, 3, 200]))):
			start = int(rng.integers(size))
			length = int(rng.integers(2, 40))
			reverse = bool(rng.random() < 0.5)
			cigar = [(0, length)]
			if rng.random() < 0.2:
				cigar = [(0, 1), (3, int(rng.integers(1, 3000))), (0, length - 1)]
			rows.append((tid, start, length, reverse, cigar))

	if sorted_reads:
		rows.sort(key=lambda row: row[:2])
	else:
		rng.shuffle(rows)
	return [(STREAM_SIZES[tid][0], start, length, reverse, cigar) for tid, start,
		length, reverse, cigar in rows]


@pytest.mark.parametrize("flags", [(), ("-u",), ("-c",), ("-c", "-u", "-sf",
	"2.5"), ("-ps", "-12", "-ns", "11"), ("-c", "-ps", "18", "-ns", "-12")])
@pytest.mark.parametrize("kind", ["bam", "bed"])
@pytest.mark.parametrize("sorted_reads", [True, False])
def test_sliding_window_matches_the_whole_file_reader(tmp_path, stream_sizes,
		monkeypatch, flags, kind, sorted_reads):
	"""With slices and a window far smaller than a chromosome, so that keys
	wait ahead of the window and runs cross slices, the values are the
	whole-file reader's, whether or not the file is sorted."""

	monkeypatch.setattr(figwig._window, "_SLICE", 64)
	monkeypatch.setattr(figwig._window, "_WINDOW", 256)
	monkeypatch.setattr(figwig._window, "_MARGIN", 200)
	monkeypatch.setattr(figwig._window, "_STEP", 64)

	used = []
	original = figwig._window.bam2fw_window

	def spy_window(*args):
		lines = original(*args)
		used.append(lines is not None)
		return lines

	for seed in range(5):
		rng = numpy.random.default_rng(seed)
		reads = window_reads(rng, sorted_reads)
		if kind == "bam":
			path = str(write_bam(tmp_path / "r{}.bam".format(seed), STREAM_SIZES,
				reads))
		else:
			path = str(write_intervals(tmp_path / "r{}.bed".format(seed), [(chrom,
				start, start + length) for chrom, start, length, _, _ in reads]))

		args = flags + ("-t", "64", "-p", "3")
		monkeypatch.setattr(figwig._window, "bam2fw_window", spy_window)
		window = bam2fw(tmp_path / "window{}".format(seed), [path], stream_sizes,
			*args)
		monkeypatch.setattr(figwig._window, "bam2fw_window", original)
		whole = whole_file_path(tmp_path / str(seed), [path], stream_sizes,
			monkeypatch, *args)
		assert_same_values(window, whole)

	if sorted_reads:
		assert used == [True] * 5


@pytest.mark.parametrize("flags", [(), ("-c",)])
def test_files_counted_beside_each_other_give_the_same_bytes(tmp_path,
		stream_sizes, monkeypatch, flags):
	"""Several files give the same figwig file at every -p, the values of the
	whole-file reader, and no temporary folder is left behind."""

	paths = [str(write_bam(tmp_path / "r{}.bam".format(seed), STREAM_SIZES,
		window_reads(numpy.random.default_rng(seed), True))) for seed in range(4)]

	used = []
	original = figwig._window.bam2fw_window

	def spy_window(*args):
		lines = original(*args)
		used.append(lines is not None)
		return lines

	monkeypatch.setattr(figwig._window, "_APART", 0)
	written = []
	for cores in ("1", "4", "8"):
		monkeypatch.setattr(figwig._window, "bam2fw_window", spy_window)
		out = bam2fw(tmp_path / "p{}".format(cores), paths, stream_sizes, *flags,
			"-t", "64", "-p", cores)
		written.append(out)
	monkeypatch.setattr(figwig._window, "bam2fw_window", original)

	assert used == [True] * 3
	assert not list(tmp_path.rglob(".figwig-parts-*"))
	contents = []
	for path in written:
		with open(path, "rb") as handle:
			contents.append(handle.read())
	first, *rest = contents
	assert all(other == first for other in rest)
	whole = whole_file_path(tmp_path / "whole", paths, stream_sizes, monkeypatch,
		*flags, "-t", "64", "-p", "4")
	assert_same_values(written[-1], whole)


@pytest.mark.parametrize("groups", [(), ("--groups", "3")])
@pytest.mark.parametrize("listed", [True, False])
@pytest.mark.parametrize("held", [1 << 25, 100])
def test_barcode_counts_a_stretch_at_a_time(tmp_path, stream_sizes, monkeypatch,
		groups, listed, held):
	"""Counting the cells a few tiles at a time, from memory or from disk,
	writes the values that whole chromosomes at a time do."""

	import figwig._cells

	rng = numpy.random.default_rng(0)
	rows = []
	for chrom, size in STREAM_SIZES:
		starts = numpy.sort(rng.integers(0, size - 20, 500))
		rows.extend((chrom, int(start), int(start) + 10, "cell{}".format(cell), 1)
			for start, cell in zip(starts, rng.integers(0, 8, len(starts))))
	path = str(write_intervals(tmp_path / "f.tsv.gz", rows))

	flags = ["-f", "--barcode-column", "4", "-t", "64", "-p", "3", *groups]
	if listed:
		table = tmp_path / "cells.tsv"
		table.write_text("barcode\n" + "".join("cell{}\n".format(k) for k in
			range(8)))
		flags += ["--cells", str(table)]

	whole = bam2fw(tmp_path / "whole", [path], stream_sizes, *flags)
	monkeypatch.setattr(figwig._cells, "_BUCKET_BITS", 7)
	monkeypatch.setattr(figwig._cells, "_HELD_KEYS", held)
	parts = bam2fw(tmp_path / "parts", [path], stream_sizes, *flags)
	assert_same_values(whole, parts)


@pytest.mark.parametrize("flags", [(), ("-c",)])
def test_files_counted_at_once_on_a_cold_start_use_the_window(tmp_path,
		stream_sizes, monkeypatch, flags):
	"""Two files whose threads both reach the kernels first are still counted
	in the window."""

	paths = [str(write_intervals(tmp_path / "f{}.bed".format(k), stream_rows(k)))
		for k in range(2)]
	monkeypatch.setattr(figwig._window, "_APART", 0)
	monkeypatch.setattr(figwig._window, "_compiled", [])
	jit = figwig._window._jit

	def slow_jit(func):
		time.sleep(0.05)
		return jit(func)

	monkeypatch.setattr(figwig._window, "_jit", slow_jit)

	used = []
	original = figwig._window.bam2fw_window

	def spy_window(*args):
		lines = original(*args)
		used.append(lines is not None)
		return lines

	monkeypatch.setattr(figwig._window, "bam2fw_window", spy_window)
	bam2fw(tmp_path, paths, stream_sizes, "-t", "64", "-p", "4", *flags)

	assert used == [True]


def test_entries_left_out_are_listed_in_the_order_first_met(tmp_path,
		stream_sizes, capsys):
	"""A BAM's chromosomes are listed by the first strand that lost an entry,
	as the whole-file reader lists them, not in the order of the sizes."""

	path = str(write_bam(tmp_path / "r.bam", STREAM_SIZES, [("chrB", 900, 50,
		True, [(0, 50)]), ("chrA", 650, 50, False, [(0, 50)])]))
	bam2fw(tmp_path, [path], stream_sizes, "-ps", "100", "-ns", "100")

	assert "discarded (chrA: 1, chrB: 1)" in capsys.readouterr().out


def test_coverage_bytes_do_not_depend_on_the_threads(tmp_path):
	"""Slices of many runs are written as windows at -p 1 too. It takes two
	strands and more than one slice for the two ways to lay out the file
	differently."""

	size = 3_000_000
	rng = numpy.random.default_rng(0)
	reads = [("chr1", int(start), 50, bool(reverse), [(0, 50)]) for start,
		reverse in zip(numpy.sort(rng.integers(0, size - 100, 20000)),
		rng.random(20000) < 0.5)]
	path = str(write_bam(tmp_path / "r.bam", [("chr1", size)], reads))
	sizes = tmp_path / "s.sizes"
	sizes.write_text("chr1\t{}\n".format(size))
	written = []
	for cores in ("1", "4"):
		out = bam2fw(tmp_path / "p{}".format(cores), [path], str(sizes), "-c",
			"-p", cores)
		with open(out, "rb") as handle:
			written.append(handle.read())

	assert written[0] == written[1]


def test_a_value_refused_names_the_track_of_the_whole_chromosome(tmp_path,
		stream_sizes, monkeypatch, capsys):
	"""Counting a few tiles at a time, a value that does not fit --dtype is
	reported for the first such track of the chromosome, not of the stretch."""

	import figwig._cells

	monkeypatch.setattr(figwig._cells, "_BUCKET_BITS", 7)
	path = str(write_intervals(tmp_path / "f.tsv", [("chrD", start, start + 10,
		cell, 1) for start, cell in [(100, "late")] * 3 + [(900, "early")] * 3]))
	table = tmp_path / "cells.tsv"
	table.write_text("barcode\nearly\nlate\n")

	with pytest.raises(SystemExit) as error:
		bam2fw(tmp_path, [path], stream_sizes, "--barcode-column", "4", "--cells",
			str(table), "--dtype", "uint8", "-sf", "100", "-t", "64")

	message = str(error.value) + capsys.readouterr().err
	assert "early" in message and "late" not in message


def both_commands(tmp_path, *flags):
	"""The arguments of each counting command with `flags` and an output."""

	return [[command, *flags, "-n", str(tmp_path / command)] for command in
		("bam2bw", "bam2fw")]


def run_command(argv):
	if argv[0] == "bam2bw":
		main_of = figwig.__main__.main
		main_of(argv, fast_exit=False)
	else:
		main(argv)


def test_a_shift_of_minus_three_is_a_value(tmp_path, sizes):
	path = str(write_bam(tmp_path / "r.bam", BAM_CHROM_SIZES, READS))
	spaced = bam2fw(tmp_path / "spaced", [path], sizes, "-ps", "-3", "-ns", "-3")
	joined = bam2fw(tmp_path / "joined", [path], sizes, "-ps=-3", "-ns=-3")
	for chrom, length in CHROM_SIZES:
		numpy.testing.assert_array_equal(FigWigReader(spaced).read(chrom, [0],
			length), FigWigReader(joined).read(chrom, [0], length))


@pytest.mark.parametrize("flags", [[], ["-c"]])
def test_a_fragments_file_cut_between_blocks_is_warned_of(tmp_path, sizes,
		capsys, flags):
	"""Each block before the cut reads as a whole file of its own, so nothing
	but the missing end block tells that the rest is gone."""

	import pysam

	lines = "".join("chr1\t{}\t{}\n".format(a, a + 40) for a in range(0, 900, 3))
	path = str(tmp_path / "f.tsv.gz")
	with pysam.BGZFile(path, "wb") as handle:
		handle.write(lines.encode())
	whole = Path(path).read_bytes()
	for command in both_commands(tmp_path, path, "-s", sizes, "-u", *flags):
		run_command(command)
	assert "cut short" not in capsys.readouterr().err

	Path(path).write_bytes(whole[:-28])
	for command in both_commands(tmp_path / "cut", path, "-s", sizes, "-u",
			*flags):
		(tmp_path / "cut").mkdir(exist_ok=True)
		run_command(command)
		err = capsys.readouterr().err
		assert "warning: {} ends without the empty block".format(path) in err


def test_a_corrupt_gzip_file_is_a_message(tmp_path, sizes):
	import pysam

	rng = numpy.random.default_rng(0)
	path = str(tmp_path / "f.tsv.gz")
	with pysam.BGZFile(path, "wb") as handle:
		for a in rng.integers(0, 900, 20_000):
			handle.write("chr1\t{}\t{}\n".format(a, a + 40).encode())
	data = bytearray(Path(path).read_bytes())
	for at in range(30, 60):
		data[at] ^= 0xFF
	Path(path).write_bytes(bytes(data))
	for command in both_commands(tmp_path, path, "-s", sizes, "-u"):
		with pytest.raises(SystemExit) as info:
			run_command(command)
		assert "f.tsv.gz" in str(info.value)


def test_coverage_that_loses_nothing_says_nothing(tmp_path, sizes, capsys):
	path = str(write_bam(tmp_path / "r.bam", CHROM_SIZES, [("chr1", 100, 20,
		False), ("chr2", 100, 20, False)]))
	for command in both_commands(tmp_path, path, "-s", sizes, "-c"):
		run_command(command)
		assert "fell outside" not in capsys.readouterr().out


def test_a_cram_without_an_index_prints_nothing(tmp_path, sizes):
	path = as_cram(str(write_bam(tmp_path / "r.bam", BAM_CHROM_SIZES, READS)))
	for command in both_commands(tmp_path, path, "-s", sizes):
		result = subprocess.run([sys.executable, "-m", "figwig", *command],
			env=ENV, capture_output=True, text=True, timeout=600)
		assert result.returncode == 0 and "cram_index_load" not in result.stderr


@pytest.mark.parametrize("kind", ["bam", "tsv"])
def test_a_full_disk_is_not_tried_again(tmp_path, sizes, monkeypatch, kind):
	"""The reader that meets it stops: another would read the files again, all
	in memory, to fail on the same disk."""

	if kind == "bam":
		path = str(write_bam(tmp_path / "r.bam", BAM_CHROM_SIZES, READS))
	else:
		path = str(write_intervals(tmp_path / "r.tsv.gz", INTERVALS))

	def full(self, *args, **kwargs):
		self._abandon()
		raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

	def read(*args, **kwargs):
		raise AssertionError("the input was read again")

	monkeypatch.setattr(figwig.bam2fw.FigWigWriter, "close", full)
	monkeypatch.setattr(figwig.bam2bw, "read_files", read)
	with pytest.raises(SystemExit, match="out.fw could not be written: No space"):
		bam2fw(tmp_path, [path], sizes)
	assert not list(tmp_path.glob("*.fw*"))


def test_a_missing_output_folder_is_named_before_reading(tmp_path, sizes,
		monkeypatch):
	path = str(write_bam(tmp_path / "r.bam", BAM_CHROM_SIZES, READS))

	def read(*args, **kwargs):
		raise AssertionError("the input was read")

	monkeypatch.setattr(figwig.bam2bw, "read_files", read)
	for command in ("bam2bw", "bam2fw"):
		with pytest.raises(SystemExit, match="absent does not exist"):
			run_command([command, path, "-s", sizes, "-n", str(tmp_path / "absent"
				/ "x")])


@pytest.mark.parametrize('command', ['bam2bw', 'bam2fw'])
def test_a_gzip_file_with_a_wrong_checksum_is_named(tmp_path, command):
	data = bytearray(gzip.compress(b'chr1\t10\t20\n' * 50))
	data[-6] ^= 1
	path, sizes = tmp_path / 'bad.tsv.gz', tmp_path / 'sizes.txt'
	path.write_bytes(data)
	sizes.write_text('chr1\t1000\n')
	with pytest.raises(SystemExit, match='bad.tsv.gz cannot be decompressed'):
		main([command, str(path), '-s', str(sizes), '-f', '-n', str(tmp_path /
			'out')])
