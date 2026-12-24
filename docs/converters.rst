Converters
==========

These commands move tracks between bigWigs, reads and :doc:`figwig files
<figwig>`. :doc:`figwig bam2bw <bam2bw>`, which turns reads into bigWigs, has a
page of its own.

===========================  ==================================================
command                      what it does
===========================  ==================================================
``figwig bw2fw``             bigWigs into the tracks of one figwig file
``figwig fw2bw``             a figwig file's tracks into bigWigs
``figwig bam2fw``            reads or fragments into tracks of counts, a pair per
                             file or one per cell
``figwig fiberbam2fw``       a Fiber-seq BAM into a track per read and channel
``figwig reorder``           a figwig file into the other order, or another tile
                             or grouping
``figwig merge``             several figwig files into one
``figwig info``              prints what a figwig file holds
``figwig view-index``        an index beside a figwig file, for genome browsers
===========================  ==================================================

What they share:

- ``-p`` is the number of threads, 1 by default; a negative number counts back
  from the number of CPUs, so ``-1`` is all of them. ``merge`` and ``info`` take
  none.
- An output that exists is refused unless ``--force`` is given, and
  ``bw2fw`` never takes one of its inputs as its output. An output is
  written beside its path and moved into place when it is complete, so a
  conversion that fails leaves nothing there, and one that is killed at most a
  ``.partial`` file or a hidden ``.figwig-parts`` folder beside it, to delete.
- ``-v`` prints progress and a summary on stderr. Ctrl-C exits with 130.
- ``-t`` is the tile size, ``-l`` the compression level (0 stores the chunks
  uncompressed) and ``-z`` the number of zoom levels, which :doc:`figwig`
  describes. In ``fw2bw``, ``-t`` names tracks, and ``-l`` and ``-z`` are the
  bigWigs'.
- ``-g`` records the reference genome in the file, as a name or a URL.
- ``figwig --version`` prints figwig's version.

.. _metadata-tables:

``-m`` takes a metadata table: tab-separated, or comma-separated when its name
ends in ``.csv``, with a header and one row per input, matched on its first column
by the path given on the command line or its base name. Where files in different
folders share a base name, give their paths. A ``name`` column names
the track, a ``dtype`` column sets its dtype, and every other column becomes an
attribute of the track, kept as the string it was. An empty cell is no attribute.

.. code-block:: text

    file        name      assay     biosample  strand
    atac.+.bw   atac.+    ATAC-seq  K562       +
    atac.-.bw   atac.-    ATAC-seq  K562       -
    dnase.bw    dnase     DNase-seq K562

figwig bw2fw
------------

.. code-block:: bash

    figwig bw2fw -o k562.fw -g hg38 -p 8 atac.+.bw atac.-.bw dnase.bw
    figwig bw2fw -o k562.fw -m tracks.tsv -p 8 atac.+.bw atac.-.bw dnase.bw
    figwig bw2fw -o k562.fw --append -p 8 h3k27ac.bw

``figwig bw2fw`` writes bigWigs as the tracks of one figwig file, in the order
given, each named after its file unless ``-m`` names it. The chromosomes are
every chromosome of the bigWigs, in order of first appearance, or those of the
chrom_sizes, ``.fai`` or FASTA file that ``-s`` gives. The bigWigs and the sizes
must agree on the length of each chromosome they share, so a bigWig on another
assembly is refused. A bigWig without one of the file's chromosomes is 0 there,
and a chromosome that the file leaves out is named in a warning.

``--groups`` is the number of consecutive tracks stored together, 8 by default,
and ``--dtype`` one dtype for every track. Group tracks of one kind: a count track
grouped with a float track is stored and decoded with it. The defaults suit count
tracks. For dense float tracks read in short windows, such as conservation or
fold change, ``-t 1024 --groups 1`` reads faster, from a larger file
(:doc:`benchmarks`). ``--summary-index`` writes the :ref:`regional summary index
<regional-summaries>`.

``--append`` adds the bigWigs as tracks to the file at the output, in place, in
new groups after its own. The file's chromosomes, tile and level are kept, so
``-s``, ``-t``, ``-l`` and ``--summary-index`` are refused with it.

A track reads from the figwig file as ``read_bigwig`` reads its bigWig with
``missing=0.0`` and ``keep_nan=True``: a base no interval covers is 0, and an
interval whose value is NaN is NaN, which makes the track float32. ``--missing
nan`` writes the uncovered bases as NaN too, for tracks whose zeros mean something
other than their gaps: the 0% sites of a methylation track, the unaligned bases of
a conservation track, or the explicit 0.0 intervals of a fold-change or p-value
track, which the default drops. ``bw2fw`` then ``fw2bw`` is then lossless, except
that an interval whose value is NaN comes back as a gap. The track is float32,
which costs a compressed file little and doubles an uncompressed one. The value is
recorded as the file's ``missing`` attribute, which ``fw2bw`` follows; ``--append``
uses it and refuses another.

A bigWig holding an infinite value, as some ENCODE signal p-value tracks do, is
refused, since no figwig file holds one; clip it first.

figwig fw2bw
------------

.. code-block:: bash

    figwig fw2bw k562.fw -o bigwigs -p 8
    figwig fw2bw k562.fw -o bigwigs --select assay=ATAC-seq
    figwig fw2bw k562.fw -o bigwigs -t atac.+ atac.-

``figwig fw2bw`` writes a figwig file's tracks as bigWigs, ``<track name>.bw`` in
the directory ``-o`` names, with a metadata table named after the figwig file,
``k562.tsv`` here, that ``figwig bw2fw -m`` reads. The two commands therefore
round-trip a file's tracks, names and attributes. ``-t`` names the tracks to
write, and ``--select`` takes ``KEY=VALUE`` pairs that their attributes must have.
Pass ``-z 10`` for a genome browser; no zoom levels are written by default.

Bases that are 0, and a float track's NaN, are left out of the bigWigs, so reading
one with ``read_bigwig`` gives the track's numbers with NaN as 0. A bigWig holds
float32 values, so integers above 2**24 and a float64 track's values are rounded to
the nearest float32. ``--missing nan``
leaves out the NaN bases and writes the zeros. It is the default for a file that
``bw2fw --missing nan`` made. Two tracks whose names make one file name (``a/b``
and ``a_b``) get a file each, the second with its track index appended
(``a_b.1.bw``), and the table says which file is whose.

figwig bam2fw
-------------

.. code-block:: bash

    figwig bam2fw -s hg38.chrom.sizes -n k562 -p 8 atac.bam dnase.bam
    figwig bam2fw -s hg38.chrom.sizes -n k562 -m files.tsv -g hg38 -p 8 atac.bam dnase.bam
    figwig bam2fw -s hg38.chrom.sizes -n k562 -f -u -p 8 fragments.tsv.gz
    figwig bam2fw -s hg38.chrom.sizes -n pbmc -f -p 8 --barcode-column 4 --cells cells.tsv fragments.tsv.gz

``figwig bam2fw`` takes the inputs of :doc:`figwig bam2bw <bam2bw>` and its options
for what to count, and gives the same values. Where ``bam2bw`` pools its inputs,
``bam2fw`` writes each as its own tracks, ``<name>.+`` and ``<name>.-`` with a
``strand`` attribute, or one track with ``-u``, into ``<-n>.fw``. ``<name>`` is the
file's name without its extension unless ``-m`` gives another. ``-r`` divides each
file's counts by that file's read depth. The compression level is 1 by default. It
needs the ``bam2bw`` extra and runs on Linux and macOS.

A BAM must share a chromosome with ``-s`` and agree with it on the length of every
chromosome they share, or it is refused as another assembly's or another naming's,
where ``bam2bw`` warns and goes on. Mapped reads and lines on chromosomes the
sizes do not list are left out with the warning that :doc:`bam2bw` describes, and
a file with nothing kept is refused.

Memory and temporary files
^^^^^^^^^^^^^^^^^^^^^^^^^^

Sort BAM and fragments files by chromosome and start. They are then counted in a
window that slides along each chromosome, and memory does not grow with the reads:
a 12 GB BAM took 0.62 GB at ``-p 8``. Several sorted files of 256 MiB or more in
all are counted at once, each into a temporary file beside the output, whose
folder needs about twice the output's size while the command runs.

Fragments files that are only grouped by chromosome are counted a chromosome at a
time. Other inputs are held whole: unsorted files, SAM and CRAM files, ``-r``,
``-mp``, shifts of 262,144 bases or more, a file that returns to a chromosome it
has left, and, for fragments, a ``-s`` of more than 5,000 sequences. A fragment
held takes about 47 bytes at the peak. A gzip file that is not BGZF is read twice
where its chromosomes are not in the order of ``-s``; compress it with ``bgzip``.
With ``--barcode-column``, past 33 million fragment ends the keys go to files under
``TMPDIR``, 8 bytes each.

A track per cell
^^^^^^^^^^^^^^^^

``--barcode-column N`` writes a fragments file as one track per cell. Column ``N``,
from 1, holds the barcode: 4 in a Cell Ranger fragments file. Each barcode is a
track named by it, and the cells of a file are one group, or as few groups as keep
a chunk under 2**29 values, 32,767 cells at the default tile. Pass ``-f`` to count
both ends of each fragment.

``--cells`` gives a table whose first column lists the barcodes to keep, in the
order their tracks take. A ``name`` column names a cell's track, ``dtype`` sets its
dtype, and every other column, such as a cell type, is an attribute. Pass the
called cells: a Cell Ranger fragments file holds hundreds of thousands of barcodes
that are not cells. Fragments of barcodes not in the table are left out, and
``-v`` counts them. With several files, tracks are named ``<name>.<barcode>`` and
each file's cells are a group of their own. ``-c`` is not taken here.

figwig fiberbam2fw
------------------

.. code-block:: bash

    figwig fiberbam2fw -n fibers -g hg38 -p 4 fibers.bam
    figwig fiberbam2fw -n fibers -m files.tsv -p 4 --threshold 125 a.bam b.bam
    figwig fiberbam2fw -n fibers -c m6a,nuc --primary-only fibers.bam

``figwig fiberbam2fw`` writes the reads of a coordinate-sorted Fiber-seq BAM, each
one chromatin fiber, as five uint8 tracks per alignment on reference coordinates,
into ``<-n>.fw``:

- ``m6a``: the probability (the ML tag, 0 to 255) that each A of the molecule, and
  each T whose opposite A is methylated, carries an m6A, from the ``A+a`` and
  ``T-a`` blocks of MM;
- ``cpg``: the probability of 5mC at each CpG, from ``C+m``;
- ``nuc``: 1 over each nucleosome of the ``ns`` and ``nl`` tags;
- ``msp``: 1 over each methyltransferase-sensitive patch, the stretches between
  nucleosomes, of ``as`` and ``al``;
- ``fire``: the FIRE quality ``aq`` over each MSP that has one above 0.

The tags follow fibertools: ``ns``, ``nl``, ``as``, ``al`` and ``aq`` in molecule
coordinates, or an ``MA`` tag with ``AQ``. The values equal those of ``ft extract
--all`` and of htslib's reading of MM and ML (:doc:`benchmarks`, with the time,
memory and size). The command needs the ``bam2bw`` extra and runs on Linux and
macOS.

``-c`` picks the channels. ``--threshold T`` writes 1 for each m6A or 5mC call of
probability at least ``T`` and leaves the others out; fibertools calls m6A at 125.
``--min-mapq`` leaves out alignments below a quality, and ``--primary-only``
supplementary ones, which otherwise have tracks of their own. Secondary and
unmapped alignments, and those without any tag the channels need, are always left
out.

The tracks of one channel over 1,024 consecutive reads (``--group-size``) are a
group, the layout that :ref:`reads, cells and channels as tracks
<reads-cells-channels>` describes. ``read(..., channels="channel", items="read")``
therefore gives (windows, reads, channels, width), and ``sums(..., paired=True)`` a
total per read over its own span. Several files go into one file, one after
another, with each file's tracks prefixed by its name or by the ``name`` column of
``-m``, and must agree on their chromosomes.

Tracks are named ``<read>.<channel>``, and each carries these attributes:

=========================================  ===========================================
attribute                                  meaning
=========================================  ===========================================
``read``, ``read_name``                    the alignment, and the read's name; ``read``
                                           adds ``@<chrom>:<start>`` to a second
                                           alignment of a read
``channel``                                the channel
``chrom``, ``start``, ``end``, ``strand``  the reference span, 0-based and half-open
``mapq``, ``flag``, ``length``             the alignment's, and the molecule's length
``--tags``                                 the SAM tags named, ``HP``, ``RG``, ``rq``
                                           and ``ec`` by default
``sample``                                 the ``SM`` of the read group
``m6a_calls``, ``cpg_calls``               every call in MM, with those of probability
                                           0, which the track does not store
``m6a_unplaced``, ``cpg_unplaced``         calls on a base with no reference base
``at_bases``                               A and T in the molecule, the denominator of
                                           an m6A rate
``nuc_calls``, ``msp_calls``,              the intervals of the channel
``fire_calls``
``n_values``                               the nonzero bases written
=========================================  ===========================================

A file that is not coordinate sorted, or has a read past the end of its
chromosome, is refused. The calls of an alignment that cannot be placed are left
out, with one warning that names the first such read: an MM that is malformed or
names more bases than the read holds, an ML shorter than its MM, 6mA on a base and
strand other than ``A+`` or ``T-``, no sequence, or a hard clip. Its footprints are
still written. The file's attributes record how many alignments each filter left
out.

figwig reorder
--------------

.. code-block:: bash

    figwig reorder k562.fw k562_by_track.fw --order tracks -p 8
    figwig reorder pbmc_by_cell.fw pbmc.fw --order positions --groups 10246 -l 0 -p 8

``figwig reorder`` writes a figwig file again with the same tracks, attributes and
genome, in the order asked for: ``positions`` (or ``csc``) for reading windows
across many tracks, or ``tracks`` (or ``csr``) for reading a few tracks over the
genome. In position order ``-t`` and ``--groups`` change the tile and the grouping,
and default to the input's, or to 16,384 and 8 for an input in track order. ``-l``
defaults to the input's when the order stays the same, and otherwise to 6 in
position order and 0 in track order, so a file reordered to track order is
uncompressed and 1.6 to 4.7 times larger unless ``-l`` is given.

The output may be the input's own path. An input with a :ref:`regional summary
index <regional-summaries>` gives an output with one; ``--summary-index`` and
``--no-summary-index`` choose.

figwig merge
------------

.. code-block:: bash

    figwig merge -o all.fw k562.fw hepg2.fw gm12878.fw

``figwig merge`` writes the tracks of several figwig files into one, in the order
given, with their attributes and statistics. It copies the chunks without decoding
them, so the files must have the same chromosomes, tile, compression level and
order, and distinct track names; ``figwig reorder`` changes a file's tile, level or
order first. It also drops the bytes that an append in place leaves unused. The
output may be one of the inputs.

The merged file takes the first file's attributes and the genome the files name.
Files that name different genomes are refused unless ``-g`` gives one, and so are
files that record different ``missing`` values. The output has a regional summary
index when the first file has one, unless ``--no-summary-index`` is given.

figwig info
-----------

.. code-block:: bash

    figwig info k562.fw
    figwig info -b k562.fw

``figwig info`` prints a file's version, genome, order, tile, level, zoom levels,
chromosomes, size and attributes, one per line, then a tab-separated table with
each track's name, dtype, group, nonzero bases, sum and attributes. ``-b`` also
counts the bytes of the chunks, of the tables and index, of a regional summary
index, and those nothing uses, which an append in place or a killed one leaves.

.. _figwig-view-index:

figwig view-index
-----------------

.. code-block:: bash

    figwig bw2fw atac.bw -o atac.fw --groups 1 -p 8
    figwig view-index atac.fw -p 8                    # writes atac.fw.fwi
    figwig view-index *.fw -p 32 --force              # an index beside each file

``figwig view-index`` writes an index for viewers, such as genome browsers, that
draw one region at a time and read by ranges, over HTTP or from a disk. With it a
viewer finds a region's chunks, and what each track holds there in bins, in two or
three small requests. Without it, a viewer reads most of a group's index to find
one chunk, and has nothing between a base and a tile. :doc:`benchmarks` has the
times and sizes, and :doc:`view_index` the layout, which
``docs/figwig_view_index.ksy`` defines for `Kaitai Struct <https://kaitai.io>`__.

The index is a small file at the figwig file's path with ``.fwi`` after it. The
figwig file is only read, so one that is already on a server stays as it is.
figwig itself does not use the index. After an append the index is stale; run the
command again with ``--force``.

Write a file for a viewer with ``--groups 1``, since each page of the index holds
every track of a group; groups of more than 64 tracks, and files in track order,
are refused. A bin holds the sum and the largest value, to within 1/256, and the
number of bases with data, so for a track with data at few bases, such as
methylation, write the figwig file with ``bw2fw --missing nan``: otherwise the
bases no interval covers are 0 and count as data.

Give many files to one command. With 8 cores or more it indexes several at a
time, and starts and compiles once. A file that cannot have an index is named at
the end, and the others get theirs.
