figwig bw2fw, fw2bw, bam2fw, fiberbam2fw, reorder, merge, info and view-index
=============================================================================

Six commands move tracks between bigWigs, reads and :doc:`figwig files
<figwig>`, between a figwig file's two orders, and between figwig files,
and ``figwig info`` prints what a file holds. Each converter but ``merge``
takes ``-p``, the number of threads to read and compress on (1 by
default), and every converter takes ``-v``, which prints a line per group
of tracks and a summary of the output on stderr; ``-t`` is the tile in
``bw2fw``, ``bam2fw``, ``fiberbam2fw`` and ``reorder`` and the track list in ``fw2bw``, and
``-m`` takes a tab-separated table, or a comma-separated one when its name
ends in ``.csv``. Every converter refuses to write over an output that
exists unless ``--force`` is given (``--force`` for ``bam2fw``, whose ``-f``
means fragments, and ``fiberbam2fw``), every converter writes its output beside its path and
moves it into place when complete, so a conversion that fails or is
killed leaves no half-written output, a missing input is a message rather
than a traceback, and Ctrl-C exits with 130.

figwig bw2fw
------------

.. code-block:: bash

    figwig bw2fw -o k562.fw -g hg38 -p 8 atac.+.bw atac.-.bw dnase.bw
    figwig bw2fw -o k562.fw -m tracks.tsv -p 8 atac.+.bw atac.-.bw dnase.bw
    figwig bw2fw -o k562.fw --append -p 8 h3k27ac.bw

``figwig bw2fw`` writes bigWigs as the tracks of one figwig file, in the
order given, each named after its file without the ``.bw``, ``.bigWig`` or
``.bigwig`` extension. The chromosomes are every chromosome of the bigWigs,
in order of first appearance, and the bigWigs must agree on each one's
length; ``-s`` gives a chrom_sizes, ``.fai`` or FASTA file to take them
from instead, which must agree with the bigWigs on the length of every
chromosome they share, so that a bigWig on another assembly is refused: a
bigWig without one of the file's chromosomes is zero there, and a
chromosome of a bigWig that the file leaves out is named in a warning,
since its values are dropped. ``-g`` records the reference genome, as a
name or a URL. ``-t`` sets the tile size, ``--groups`` the consecutive
tracks stored together (8 by default; group tracks of one kind together,
since a count track grouped with a float track is stored and decoded with
it), ``--dtype`` one dtype for every track, ``-l`` the compression
level (6 by default), with 0 for uncompressed chunks, which costs four bytes per base of
a dense float track, and ``-z`` the number of zoom levels to keep beside
the tile sums (none by default; ``bam2fw`` takes it too, and ``reorder``
and ``merge`` keep the input's), and ``--summary-index`` to write the
optional regional summary index (:ref:`regional summaries <regional-summaries>`; off by default,
not with ``--append``; ``bam2fw`` takes it too). Each piece of a chromosome is read on one thread of
its own while the piece before it is encoded and compressed on ``-p``
threads, and the arrays read are handed to the writer without a copy.
``--append`` adds the
bigWigs as tracks to the figwig file at the output, in place, in new
groups after its tracks; its chromosomes, tile and level are kept, and
``-s``, ``-t`` and ``-l`` are refused with it; a chromosome of a bigWig
that the file does not have is left out with a warning. The defaults
suit count tracks, which read fastest in one group of many; for dense
float tracks read in short windows, such as conservation or fold-change
signal, ``-t 1024 --groups 1`` reads short windows 1.4 to 1.7 times faster
on 1 to 32 threads, for a file 29% larger and a whole chromosome read more
slowly on 1 and 8 threads (:doc:`benchmarks`).

``-m`` takes a metadata table: tab-separated, or comma-separated with a
``.csv`` extension, with a header and one row per bigWig, matched on its
first column by the path given on the command line or its base name. A
``name`` column names the track, a ``dtype`` column sets its dtype, and
every other column becomes an attribute of the track, kept as the string it
was:

.. code-block:: text

    file        name      assay     biosample  strand
    atac.+.bw   atac.+    ATAC-seq  K562       +
    atac.-.bw   atac.-    ATAC-seq  K562       -
    dnase.bw    dnase     DNase-seq K562

A bigWig's values read from the figwig file as ``read_bigwig`` gives them
with ``missing=0.0`` and ``keep_nan=True``: a base no interval covers is
0, and an interval whose value is NaN, as the gaps of a Hi-C insulation or
compartment track are, is NaN, which makes the track float32. ``--missing
nan`` writes the bases no interval covers as NaN instead, for tracks whose
zeros mean something other than their gaps, such as the 0% sites of a
methylation track against its unsequenced sites, the unaligned bases of
a conservation track, or the explicit 0.0 intervals of a fold-change or
p-value track, which the default drops (``bw2fw`` then ``fw2bw`` with
``--missing nan`` on both is lossless, except that an interval whose value is
NaN comes back as a gap); the track is then float32, which
costs a compressed
file little (0.4% on nine chr22 annotation tracks, nothing measurable on
a genome-wide fold-change track) and doubles an uncompressed one. The
convention is recorded as the file's ``missing`` attribute (``'0.0'``,
``'nan'`` or the value given), which ``fw2bw`` follows by default.
``--append`` writes the new tracks by the file's value and refuses another.
A value
is equal as a number: -0.0 reads as 0. A bigWig holding an infinite value,
as some ENCODE signal p-value tracks do, is refused with a message, since
no figwig file holds one; clip it first. An empty cell of the table is no
attribute.

figwig fw2bw
------------

.. code-block:: bash

    figwig fw2bw k562.fw -o bigwigs -p 8
    figwig fw2bw k562.fw -o bigwigs --select assay=ATAC-seq
    figwig fw2bw k562.fw -o bigwigs -t atac.+ atac.-

``figwig fw2bw`` writes a figwig file's tracks as bigWigs, ``<track
name>.bw`` in the directory ``-o`` names, with a metadata table beside them
named after the figwig file, ``k562.tsv`` here, whose columns are ``file``,
``name``, ``dtype`` and every attribute the tracks have. ``figwig bw2fw -m``
reads that table, so the two commands round-trip a file's tracks, names and
attributes. ``-t`` names the tracks to write and ``--select`` takes
``KEY=VALUE`` pairs that their attributes must have. ``-z N`` writes N
zoom levels into the bigWigs, for a genome browser, each level adding to
the file (none by default), and ``-l`` sets the bigWigs' compression level (6
by default). A
track's bases that are 0, and a float track's NaN, are left out of its
bigWig, as ``BigWigWriter.write`` leaves them out with
``missing=0.0``, so reading the bigWig with ``read_bigwig`` gives the same
numbers as reading the track, with NaN as 0; ``--missing nan`` leaves the
NaN bases out and writes the zeros, for a file ``bw2fw --missing nan``
made. Without ``--missing``, ``fw2bw`` follows the file's ``missing``
attribute when ``bw2fw`` recorded one, so a round trip through the two
needs the flag on neither. Two tracks whose names make the same file name
(``a/b`` and ``a_b``) get one file each, the second with its track index
appended (``a_b.1.bw``), and the table says which file is whose.

figwig bam2fw
-------------

.. code-block:: bash

    figwig bam2fw -s hg38.chrom.sizes -n k562 -p 8 atac.bam dnase.bam
    figwig bam2fw -s hg38.chrom.sizes -n k562 -m files.tsv -g hg38 -p 8 atac.bam dnase.bam
    figwig bam2fw -s hg38.chrom.sizes -n k562 -f -u -p 8 fragments.tsv.gz
    figwig bam2fw -s hg38.chrom.sizes -n pbmc -f -p 8 --barcode-column 4 --cells cells.tsv fragments.tsv.gz

``figwig bam2fw`` takes what :doc:`figwig bam2bw <bam2bw>` takes, SAM/BAM/CRAM
files of reads or BED/tsv files of fragments and the same options for what
to count, and reads them the same way, on ``-p`` cores. Each BAM's header is checked against ``-s`` first: a chromosome both
name must have one length, and the BAM must share a chromosome with the
sizes, or the file is refused as another assembly's or another naming's
(``figwig bam2bw`` warns and goes on, as bam2bw does). The mapped reads, or
a BED/tsv file's lines, on chromosomes the sizes do not list are left out,
and a warning on stderr gives their number, their share of the file and the
chromosomes with the most of them, and says when the sizes name those the
other way (``1`` against ``chr1``, ``MT`` against ``chrM``). A file with
nothing kept is refused. Both hold with ``--barcode-column`` too. Where ``figwig
bam2bw`` pools every file into one pair of bigWigs, ``figwig bam2fw``
writes each file as its own pair of tracks, ``<name>.+`` and ``<name>.-``,
in one group, or one track with ``-u``, into ``<-n>.fw``. ``<name>`` is the
file's name without its extension unless the metadata table's ``name``
column gives another; a ``dtype`` column sets the dtype of the file's tracks
over ``--dtype``, the table's other columns become their attributes, and stranded tracks carry a ``strand`` attribute. ``-r``
divides each file's counts by that file's read depth. Counts are written
as entries with ``write_sparse``, which encodes them on the ``-p``
threads, at compression level 1, like ``figwig bam2bw``'s, unless ``-l``
says otherwise. A file's tracks read from the figwig file exactly as the bigWigs
``figwig bam2bw`` writes from that file alone read with ``read_bigwig``. It
needs the ``bam2bw`` extra and runs on Linux and macOS. With ``-c`` each
file's tracks hold the coverage of its reads' aligned bases, as
:doc:`figwig bam2bw -c <bam2bw>` counts it, written as runs, each track its
own group, since a stretch of one value costs a runs chunk a few bytes
where entries would cost one per base; ``-c`` is not taken with
``--barcode-column``. Sorted, indexed BAM files of 128 MiB and 50,000
mapped reads or more are read a region at a time on every core when ``-p``
is 8 or more, as :doc:`bam2bw` describes, into tracks of the same values.
BAM files and BED/tsv files of fragments that are sorted by chromosome and
start are counted in a window of 4 Mb that slides along each chromosome, so
that memory does not grow with their reads. Several such files of 256 MiB or
more in all are counted at once, each into a temporary figwig file beside the
output that is then copied into it, so the output's folder needs about twice
the output's size while the command runs. A file that turns out not to be
sorted, and any run with ``-r``, ``-mp``, a SAM or CRAM file, or a shift of
262,144 bases or more, is counted as follows instead.

BED/tsv files of fragments whose lines are grouped by chromosome are counted a
chromosome at a time, with or without ``-c``, so that no fragment is held once
its chromosome is written: a chromosome is held as its keys, or once they are
many as a dense array of 4 bytes per base, and no more than two chromosomes are
held at once; with ``-c`` the runs of the one being written are held too.
Holding every fragment takes about 47 bytes each at the peak with ``-p 8``. The
chromosomes of a BGZF or uncompressed file are read in the order of ``-s``,
whatever their order in the file. In a gzip file that is not BGZF, chromosomes
out of that order mean the file is read twice, the second time keeping each
chromosome in a temporary file until the file ends. A file is read as a whole if
it returns to a chromosome it has left or has a line that only the per-line loop
reads, is given with ``-mp``, with ``-r`` (other than with ``--barcode-column``)
or beside a BAM, is a gzip file that is not BGZF beside other files at ``-p 2``
or more, or, without ``--barcode-column``, has a ``-s`` of more than 5,000
sequences. With ``--barcode-column``, past 33 million recorded positions the keys
are kept in files under ``TMPDIR``, 8 bytes each, so ``TMPDIR`` needs that much
room. The cells are counted and written 4 Mb of the genome at a time, or a
chromosome at a time where a file's cells take more than one group.

``--barcode-column N`` writes a fragments file as one track per cell
instead: column ``N`` (from 1; 4 in a Cell Ranger fragments file) holds
the barcode, each barcode becomes a track named by it, in order of first
appearance, every cell of a file goes in one group, or in as few groups as
keep each chunk under 2**29 values (32,767 cells at the default tile;
``--groups`` for smaller ones), and there is one track per cell rather
than a pair, since fragments have no strand. ``--cells`` gives a table, tab-separated or
``.csv`` with a header, whose first column lists the barcodes to keep, in
the order their tracks take: a ``name`` column names a cell's track,
``dtype`` sets its dtype, every other column, such as a cell type, becomes
an attribute of it, and fragments of barcodes not in the table are left
out (``-v`` counts them). A Cell Ranger fragments file holds the
fragments of every barcode, hundreds of thousands of which are not cells,
so ``--cells`` with the called cells is the usual call. The file is read
in BGZF units on the ``-p`` threads, as ``figwig bam2bw`` reads it, and
each cell's fragment ends (``-f``, the usual choice; ``-ps`` and ``-ns``
shift them) go in as entries, holding 8 bytes per end while the file is
scanned and four to six times that at the peak. With several files each file's cells are its own group, named
``<name>.<barcode>``, with the file's attributes from ``-m`` and the
cell's from ``--cells``. :doc:`benchmarks` times the conversion against
the other ways of making a per-cell file.

.. code-block:: text

    usage: figwig bam2fw [-h] -s SIZES [-u] [-f | -3p | -c] [-ps POS_SHIFT]
                         [-ns NEG_SHIFT] [-mp] [--rna5 {read1,read2}]
                         [--opposite_strand] [-sf SCALE_FACTOR] [-r] [-p PARALLEL]
                         -n NAME [-m METADATA] [-g GENOME]
                         [--barcode-column BARCODE_COLUMN] [--cells CELLS]
                         [--groups GROUPS] [-t TILE] [--dtype DTYPE] [-z ZOOMS]
                         [-l LEVEL] [--summary-index] [--force] [-v]
                         filename [filename ...]

figwig fiberbam2fw
------------------

.. code-block:: bash

    figwig fiberbam2fw -n fibers -g hg38 -p 4 fibers.bam
    figwig fiberbam2fw -n fibers -m files.tsv -p 4 --threshold 125 a.bam b.bam
    figwig fiberbam2fw -n fibers -c m6a,nuc --primary-only fibers.bam

``figwig fiberbam2fw`` writes the reads of a coordinate-sorted Fiber-seq
BAM as five tracks each, on reference coordinates, into ``<-n>.fw``. A
Fiber-seq read is one chromatin fiber, and its signal is per read and per
base. The channels are

- ``m6a``: the probability (the ML tag, 0 to 255) that each A of the
  molecule, and each T whose opposite A is methylated, carries an m6A, from
  the ``A+a`` and ``T-a`` blocks of MM;
- ``cpg``: the probability of 5mC at each CpG, from ``C+m``;
- ``nuc``: 1 over each nucleosome of the ``ns`` and ``nl`` tags;
- ``msp``: 1 over each methyltransferase-sensitive patch, the stretches
  between nucleosomes, of ``as`` and ``al``;
- ``fire``: the FIRE quality ``aq`` over each MSP that has one above 0.

Tracks are named ``<read>.<channel>`` and carry the attributes ``read``
(the track's alignment: the read's name, with ``@<chrom>:<start>`` added to
a second alignment of the same read, such as a supplementary one),
``read_name``, ``channel``, ``chrom``, ``start`` and ``end`` (the reference
span, base 0, end exclusive), ``strand``, ``mapq``, ``flag``, ``length``
(the molecule's), the tags named by ``--tags`` (``HP``, ``RG``, ``rq`` and
``ec`` by default) and the ``sample`` of the read group's ``SM``, and the
per-channel counts: ``m6a_calls`` and ``cpg_calls`` (every call in MM,
including those of probability 0), ``m6a_unplaced`` and ``cpg_unplaced``
(calls on a base with no reference base, an insertion or a soft clip),
``at_bases`` (A and T in the molecule, the denominator of an m6A rate),
``nuc_calls``, ``msp_calls`` and ``fire_calls`` (intervals), and
``n_values`` (nonzero bases written). The file's own attributes record the
files, channels, threshold, filters and how many alignments each filter left
out. A table given to ``-m``, as for ``bam2fw``, puts a ``name`` prefix
before a file's tracks and its other columns on them. Several files go one
after another into one file and must agree on their chromosomes, which are
those of the header; with several files, each file's tracks are prefixed
by its name.

Every track is ``uint8``. The tracks of a channel over 1,024 consecutive
reads (``--group-size``) are one group, in position order, the layout
:ref:`reads, cells and channels as tracks <reads-cells-channels>` describes,
so ``read(..., channels="channel", items="read")`` gives (windows, reads,
channels, width) and ``sums(..., paired=True)`` a total per read over its own
span. A call of probability 0 is not written, which a base without a call
shares, and ``m6a_calls`` and ``n_values`` tell them apart.
``--threshold T`` writes 1 for each call of probability at least ``T``
instead (fibertools calls m6A at 125) and leaves the others out. ``-c`` picks the
channels, ``--primary-only`` leaves out supplementary alignments, which carry
the whole read's MM and are placed by their own alignment, so that a read
split across two loci has a track on each, ``--min-mapq`` the alignments
below a quality; secondary alignments, unmapped ones and those with none of
the tags the channels need are always left out. The tags follow
fibertools: ``MM`` and ``ML``, and ``ns``, ``nl``, ``as``, ``al`` and
``aq`` in molecule coordinates, or an ``MA`` tag with ``AQ``, whose starts
count from 1.

MM counts bases along the original molecule, which for a reverse-strand
alignment is the reverse complement of SEQ, and ``ns`` and ``as`` are
offsets along that molecule too; both are mapped to the reference through
the alignment, a footprint covering the reference from its first to its last
base that has one. The file's values equal ``ft extract --all``'s for every
call it lists and every footprint, and htslib's reading of MM and ML at
every probability (see the checks in :doc:`benchmarks`). An alignment whose MM names
more bases than the read holds, whose ML is shorter than its MM, whose MM is
malformed, that carries 6mA on a base and strand other than ``A+`` or
``T-``, or that has no sequence or is hard-clipped (so that the bases MM
counts are not there), has the calls it cannot place left out, with one
warning that names the first such read; its footprints are still written,
a hard clip counted into the molecule's length. A file that is not coordinate sorted, or has a read past the
end of its header's chromosome, is refused. Blocks of reads are inflated
and parsed on up to 8 of the ``-p`` threads, and the file does not depend
on ``-p``. It needs the ``bam2bw`` extra and runs on Linux and macOS.
:doc:`benchmarks` gives the time, memory and size.

.. code-block:: text

    usage: figwig fiberbam2fw [-h] -n NAME [-p PARALLEL] [-m METADATA] [-g GENOME]
                              [-c CHANNELS] [--threshold THRESHOLD] [--tags TAGS]
                              [--primary-only] [--min-mapq MIN_MAPQ]
                              [--group-size GROUP_SIZE] [-t TILE] [-z ZOOMS]
                              [-l LEVEL] [--force] [-v]
                              filename [filename ...]

figwig reorder
--------------

.. code-block:: bash

    figwig reorder k562.fw k562_by_track.fw --order tracks -p 8
    figwig reorder pbmc_by_cell.fw pbmc.fw --order positions --groups 10246 -l 0 -p 8

``figwig reorder`` reads every nonzero base of a figwig file, chromosome by
chromosome, and writes it again in the order asked for, with the same
tracks, attributes and genome: ``tracks`` (or ``csr``) for reading a few
tracks over the genome, ``positions`` (or ``csc``) for reading windows
across many tracks. In position order ``-t`` sets the tile size and
``--groups`` the consecutive tracks per group, which default to the
input's when it is in position order and to 16,384 and 8 otherwise; ``-l``
sets the compression level, which defaults to the input's when the output
is in the input's order, and otherwise to 6 in position order and 0 in
track order, so a file reordered to track order is uncompressed, and
1.6 to 4.7 times larger, unless ``-l`` says otherwise. The output has a
regional summary index when the header of the input announces one, unless
``--no-summary-index`` says otherwise, and ``--summary-index`` writes one for
an input that has none. The output may
be the input's own path, and no other existing file unless ``--force`` is
given: the input is read
whole before the output takes its place. The values are read in the
narrowest type that holds every track exactly, so a uint32 track beside a
float track keeps its integers.

figwig merge
------------

.. code-block:: bash

    figwig merge -o all.fw k562.fw hepg2.fw gm12878.fw

``figwig merge`` writes the tracks of several figwig files into one, in
the order given, each file's groups after the one before's, with their
attributes, dtypes, statistics and summaries. The files must have been
written with the same chromosomes, tile, compression level and order, and
their track names must differ; ``figwig reorder`` writes a file again with
another tile, level or order first. The chunks are copied as they are, so
a merge costs a read and a write of the bytes and no decoding, and
leaves out the tables and indexes a file appended to in place left
behind. The output has a regional summary index when the header of the first
file announces one, unless ``--no-summary-index`` says otherwise, and
``--summary-index`` writes one when it does not; it is written anew over the
merged tracks, not copied.
The output may be one of the inputs, and no other existing file
unless ``--force`` is given. ``-g`` records a reference genome; without it the
merged file takes the genome the files name, and files that name different
genomes are refused. The first file's attributes are kept. Files that record
different ``missing`` values are refused, since ``fw2bw`` writes every track
of a file by one.

figwig info
-----------

.. code-block:: bash

    figwig info k562.fw
    figwig info -b k562.fw

``figwig info`` prints a file's path, format version, the figwig that
wrote it, zoom levels, genome, order, tile, compression level, chromosomes, groups,
tracks, size in bytes and attributes, one per line, then a tab-separated
table of its tracks with their name, dtype, group, nonzero bases (NaN
bases are not counted), sum and every attribute. A control character in a
name or attribute is escaped and a nested attribute is printed as JSON, so
every value takes one line. ``-b`` also counts the
bytes its chunks take, its tables and index take, those of its regional summary
index, the bytes nothing uses, which an append in place leaves behind (an
index it could not use, stale or damaged, among them) and ``merge`` drops, and any bytes
past the end the header names, which a killed append leaves and the next
append writes over; it reads every group's index, a few milliseconds per
group. A file of thousands of tracks prints a line per track.

.. _figwig-view-index:

figwig view-index
-----------------

.. code-block:: bash

    figwig bw2fw atac.bw -o atac.fw --groups 1 -p 8
    figwig view-index atac.fw -p 8                    # writes atac.fw.fwi
    figwig view-index *.fw -p 32                      # an index beside each file

``figwig view-index`` writes the view index of a figwig file in position order,
for viewers such as genome browsers that draw one region at a time and read by
ranges, over HTTP or from a disk. A request for the index's first 8 KB brings the
chromosomes and where every page of the index lies, a second brings the pages of
a region, with what the tracks hold in bins, and a third, for a view of single
bases, its chunks from the figwig file. Without the index a viewer reads most of a
group's index to find one chunk, and has nothing between a base and a tile.

The index is a small file beside the figwig file, at its path with ``.fwi`` after
it. The figwig file is only read: one that is already on a server stays as it is,
with the ``.fwi`` file put next to it, and every reader reads it with or without
one. figwig itself does not use the index.

A bin holds the sum and the largest of each track's values, the smallest where a
track has values below 0, and the number of bases with data where it has NaN, so
that a viewer can draw a mean over the bases with data and still show a narrow
peak. For a track with data at few bases, such as methylation or the use of splice
sites, write the figwig file with ``figwig bw2fw --missing nan``: without it the
bases no interval covers are 0, and count as data.

The bins are 1,024, 16,384 and 262,144 bases, or four times as many in a file
whose bases take few bytes: there, reading the bases of a megabase costs a viewer
less than fine bins would add to every file. A value is kept to within 1/256, which
is enough to draw. Each page holds every track of a group, so a file for a viewer
is best written with ``--groups 1``, and groups of more than 64 tracks are refused,
as is a file in track order. After an append the ``.fwi`` file is stale, which a
viewer sees from the header it holds; run the command again with ``--force``.

The time a viewer that starts with nothing takes to draw a region of four hg38
tracks at the default tile, in Chromium with a reader in JavaScript, on a link
slowed to 250 ms a request and 350 KB/s, at the median of 5 regions of chr1: an
ATAC-seq fold change (ENCFF093IIW, 975 MB), the ends (147 MB) and the coverage
(182 MB) of 114 million ATAC-seq fragments from ``bam2fw``, and the methylation of 28
million CpGs with NaN between them (GSM5649520, 165 MB). Each has the time without
the index, where the viewer reads the group's index as far as it is needed, and the
tile sums for views of 5 Mb and more, and then with it.

=============  ================  ================  ================  ================
view           fold change       read ends         coverage          methylation
=============  ================  ================  ================  ================
40 kb          3.0 s, 0.9 s      2.7 s, 0.8 s      2.8 s, 0.8 s      2.7 s, 0.8 s
250 kb         3.4 s, 1.3 s      2.7 s, 0.9 s      2.8 s, 0.9 s      2.8 s, 0.9 s
1 Mb           4.3 s, 0.6 s      2.9 s, 0.6 s      3.0 s, 0.6 s      2.9 s, 0.6 s
5 Mb           3.5 s, 0.6 s      2.7 s, 0.6 s      3.3 s, 0.6 s      3.5 s, 0.6 s
50 Mb          3.5 s, 0.6 s      2.7 s, 0.6 s      3.3 s, 0.6 s      3.5 s, 0.6 s
=============  ================  ================  ================  ================

The viewer read 580 to 1,150 KB for a view without the index and 17 to 200 KB with
it, in 3 or 4 requests and in 2, or 3 for bases. On a link of 850 ms a request and
920 KB/s the same views took 4.1 to 4.7 s without, and with it 2.6 to 2.8 s for bases
and 1.7 s for bins. A pan took as long with the index as without up to 250 kb, and no
request at 1 Mb of these four tracks. At 5 and 50 Mb it took one request, where a viewer without
the index has read the sums of the whole genome by then and needs none. From the
same machine, with nothing slowed, a view took 2 to 9 ms with the index and 6 to 26 ms
without.

Many files drawn at once share the link, half of them of all the fragments and half
of a hundredth, ends and coverage in turn, with a single run each without the index:

=============  ====================  ====================  ====================  ====================
files          40 kb, without        40 kb, with           1 Mb, without         1 Mb, with
=============  ====================  ====================  ====================  ====================
8              12 s                  1.1 s                 12 s                  1.1 s
40             56 s                  2.5 s                 58 s                  2.5 s
100            139 s                 5.8 s                 145 s                 5.8 s
=============  ====================  ====================  ====================  ====================

The size of an index follows the genome more than the file, so it is a small part of
a deep track and a larger one of a shallow track: 0.2 to 3 MB in wide bins and 6 to
10 MB in fine ones for the human tracks measured. Of 67 tracks of under 15 MB as bigWigs
the largest share was 48%, of a file of 0.5 MB. Writing it, on 1 and 8 threads, with the
peak memory:

=============================  ==========  ================  ================  ================
file                           size        index             1 thread          8 threads
=============================  ==========  ================  ================  ================
ATAC-seq fold change           975 MB      8.5 MB (0.9%)     4.3 s, 145 MB     0.9 s, 228 MB
coverage, 114M fragments       182 MB      8.1 MB (4.5%)     1.9 s, 134 MB     0.7 s, 138 MB
methylation, 28M CpGs          165 MB      9.6 MB (5.8%)     5.5 s, 152 MB     1.1 s, 258 MB
read ends, 114M fragments      147 MB      5.9 MB (4.0%)     1.8 s, 134 MB     0.7 s, 136 MB
8 coverage tracks, 1.4M each   82 MB       11.9 MB (14.6%)   2.0 s, 158 MB     1.1 s, 152 MB
coverage, 11M fragments        38 MB       2.0 MB (5.2%)     0.8 s, 124 MB     0.5 s, 124 MB
RNA-seq coverage               38 MB       0.9 MB (2.3%)     0.7 s, 118 MB     0.5 s, 126 MB
read ends, 11M fragments       31 MB       1.4 MB (4.5%)     0.7 s, 122 MB     0.4 s, 124 MB
coverage, 1.1M fragments       8.9 MB      1.4 MB (15.8%)    0.5 s, 120 MB     0.4 s, 120 MB
read ends, 1.1M fragments      7.0 MB      0.8 MB (11.7%)    0.6 s, 120 MB     0.4 s, 118 MB
csRNA-seq, values below 0      6.9 MB      0.9 MB (12.4%)    0.5 s, 120 MB     0.5 s, 118 MB
=============================  ==========  ================  ================  ================

The first run after an installation also compiles, on one core whatever ``-p`` is,
3 to 4 s here. About 0.4 s of each time is starting the command, so many files are
best given to one: 40 files of 7 to 38 MB took 2.7 s and 230 MB on 8 cores, and 1.1 s
and 680 MB on 32. With 8 cores or more it reads several files at a
time, on a process for every 4 cores. A file that cannot have an index is named at
the end, and the others get theirs, unless a process is killed for want of memory,
which stops those not yet written and names them.

The layout is on :doc:`view_index`, with what a viewer can do to read it fast, and in
``docs/figwig_view_index.ksy`` for `Kaitai Struct <https://kaitai.io>`_.

.. code-block:: text

    usage: figwig view-index [-h] [-p PARALLEL] [--force] [-v] figwig [figwig ...]
