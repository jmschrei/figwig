figwig bam2bw
=============

``figwig bam2bw`` turns SAM/BAM/CRAM files of reads, or BED/tsv files of fragments,
into bigWigs of per-base counts. It is `bam2bw
<https://github.com/jmschrei/bam2bw>`_ 0.5.1 with the same arguments, the same
output files and the same messages, except that ``-p`` is a number of cores,
``-c`` is new, and a BAM whose header disagrees with the sizes is reported
first (below).
It reads files the way the winner of a speed search over bam2bw's code reads
them, and writes them with :class:`~figwig.BigWigWriter`. It runs on Linux
and macOS, since pysam does not support Windows, and needs the ``bam2bw``
extra, which adds pysam, pyfaidx, biopython, tqdm, isal and deflate:

.. code-block:: bash

    pip install "figwig[bam2bw]"

    figwig bam2bw my.bam -s hg38.chrom.sizes -n test-run -p 2                  # test-run.+.bw, test-run.-.bw
    figwig bam2bw fragments.tsv.gz -s hg38.chrom.sizes -n test-run -f -u -p 2  # test-run.bw

By default it counts the 5' end of every mapped read at each base, and writes
the counts of the two strands to two bigWigs, ``<name>.+.bw`` and
``<name>.-.bw``. A BED/tsv file is read as a chromosome, a start and an end,
with no strand, so its counts all go to ``<name>.+.bw`` unless ``-u`` is
given. Several input files are pooled. Reads on chromosomes that the
sizes file does not list are left out, and counts that fall outside a
chromosome, after a shift, are left out and reported, as bam2bw does; a
BAM whose header gives a chromosome another length than the sizes, or
shares no chromosome with them, is reported on stderr first, since that
is what another assembly's or another naming's sizes look like
(``figwig bam2fw`` refuses it instead). The mapped reads of a BAM, SAM
or CRAM file, or the lines of a BED/tsv file, on chromosomes the sizes do not list
are left out and reported on stderr, with their number, their share of the
file and the chromosomes that have the most of them, and the report says
when the sizes name those the other way (``1`` against ``chr1``, ``MT``
against ``chrM``); ``figwig bam2fw`` refuses a file with nothing kept.
Every mapped record
counts, including duplicates, secondary and supplementary alignments and QC
failures, at any mapping quality, so a BAM should be filtered first if they
should not (``samtools view -b -F 0xF04 -q 30``, say). ``-ps`` is added to
each read's or interval's start and ``-ns`` to its end, so when 5' ends are
counted they shift the plus and minus strands; ATAC-seq's Tn5 correction is
usually ``-ps 4 -ns -5``.

``-c`` counts every aligned base of each read instead of one end: the
CIGAR's M, = and X runs, so a deletion or a skipped intron is not
covered, as pysam's ``get_blocks()`` and deepTools' ``bamCoverage`` count
them, and every base of each interval of a BED/tsv file. The shifts then
move a read's first base (``-ps``) and its end (``-ns``), and a shift that
empties a read leaves it uncovered. The coverage is written as intervals
of one value, a bedGraph section per stretch, which is far smaller than a
value per base; ``-r`` divides by the reads that start inside their
chromosome, one for each read however many blocks its deletions and
skipped introns cut it into, and the bases a read extends past its
chromosome's end are the entries reported as discarded. ``-c`` is not
taken with ``-f``, ``-3p`` or ``-mp``. On the 2.4 GB ATAC-seq BAM its
bigWig held the same value at every base as ``bamCoverage --binSize 1``
(:doc:`benchmarks`).

No zoom levels are written unless ``-z`` is given, so a bigWig meant for a
genome browser needs ``-z 10``, say. They cost space on sparse count tracks:
on the per-base counts of 401,000 ATAC-seq fragments, ``-z 10`` made the
bigWig 10 times larger, 20.4 MB against 2.0 MB.

.. code-block:: text

    usage: figwig bam2bw [-h] -s SIZES [-u] [-f | -3p | -c] [-ps POS_SHIFT]
                         [-ns NEG_SHIFT] [-mp] [--rna5 {read1,read2}]
                         [--opposite_strand] [-sf SCALE_FACTOR] [-r] [-p PARALLEL]
                         -n NAME [-z ZOOMS] [-v]
                         filename [filename ...]

    positional arguments:
      filename              The SAM/BAM/CRAM or tsv/tsv.gz file to be processed.

    options:
      -h, --help            show this help message and exit
      -s, --sizes SIZES     A chrom_sizes, .fai, or FASTA file. Only the first two
                            columns of a chrom_sizes/.fai file are read. A
                            compressed FASTA must be BGZF, not gzip.
      -u, --unstranded      Have only one, unstranded, output.
      -f, --fragments       The data is fragments and so both ends should be
                            recorded.
      -3p, --three_prime    Record the 3' end of each read instead of the 5' end.
      -c, --coverage        Count every aligned base of each read (its CIGAR's
                            M, = and X runs, so a deletion or a skipped intron
                            is not covered), or every base of each interval of
                            a BED/tsv file, instead of one end: the coverage
                            deepTools' bamCoverage gives at 1 bp bins. The
                            shifts move the first base (-ps) and the end (-ns);
                            a shift that empties a read leaves it uncovered.
                            Not with --mate_pairs.
      -ps, --pos_shift POS_SHIFT
                            A shift to apply to positive strand reads.
      -ns, --neg_shift NEG_SHIFT
                            A shift to apply to negative strand reads.
      -mp, --mate_pairs     Treat paired-end reads as a single RNA/fragment tag
                            instead of counting each mate independently: buffer
                            reads by name, and once both mates of a pair are seen,
                            record one jointly-determined position (see --rna5 and
                            --opposite_strand). BAM/SAM/CRAM input
                            only.
      --rna5 {read1,read2}  Which mate carries the 5' end of the RNA/fragment. The
                            other mate's own 5' end is used as the RNA's 3' end.
                            Only used with --mate_pairs.
      --opposite_strand     Report the strand of the mate opposite the one chosen
                            by --rna5, instead of that mate's own strand. Only
                            used with --mate_pairs.
      -sf, --scale_factor SCALE_FACTOR
                            A scaling factor to multiply each position by.
      -r, --read_depth      Whether to divide through by total (pre-scaled) read
                            depth.
      -p, --parallel PARALLEL
                            The number of cores to use, or a negative number to
                            count back from the number of CPUs: -1 is all of them.
      -n, --name NAME
      -z, --zooms ZOOMS     The number of zooms to store in the bigwig.
      -v, --verbose

How it reads
------------

A BAM file's BGZF blocks are inflated by libdeflate on the ``-p`` threads, and
its records are walked by a numba kernel rather than through pysam's objects;
the kernel writes one integer key per counted position, and sorting the keys
and counting the runs of equal keys gives each chromosome's counts. The keys
are counted a group of chromosomes at a time while the file is still being
read, and dropped once counted, so that for a coordinate-sorted BAM the array
that holds them is the size of its largest chromosome's rather than the whole
file's. A BED/tsv file is scanned by a numba kernel, on the ``-p`` threads when
it is BGZF or not compressed.

A file these readers would not read exactly as htslib, or bam2bw's own loop
over lines, would read it is read by bam2bw's pysam or line loop instead, so
that its result, or its error, is bam2bw's: a SAM file, ``--mate_pairs``, a
remote file, or a malformed record or line.

A CRAM file, which bam2bw 0.5.1 does not take, is read by the pysam loop too,
and gives the files a BAM of the same reads gives. Only the reads' names,
flags, positions and CIGARs are decoded, none of which needs the reference
genome, so no FASTA is asked for and none is looked for or downloaded. ``-p``
gives up to four threads to decoding it, but the loop over its reads runs on
one core, so a BAM is read several times faster.

With ``-c``, a coordinate-sorted BAM file whose ``.bai`` is no older than it
is read a region of a chromosome at a time instead, on every core, and each
chromosome's coverage goes to the writer while the next is read. A region
is read from the block the index gives for its first base, through the same
kernels, until the reads start past it, so every read that covers its bases
is counted; the index cuts the regions at 16 MiB of the file at most. Nothing
holds the whole file's keys, so the peak memory is that of the regions in
flight, which grows with ``-p``. This takes ``-p`` of 8 or more, and for
``figwig bam2bw`` 128 MiB and 5 million mapped reads in its files, summed,
from their indexes, for ``figwig bam2fw`` 128 MiB and 50,000 mapped reads
in each file: on fewer cores, and below these sizes, the
whole-file reader was as fast or faster (:doc:`benchmarks`). Those inputs,
a file without an index or not sorted by coordinate, and one the region
reader cannot read exactly as the whole-file reader would (a malformed
record or block) go through the whole-file reader. The bigWigs are the
same to the byte either way.

``-p`` is a number of cores, where bam2bw takes it as a number of processes,
one per file at most. Files the fast readers take are read one after another,
each on every core: three BAMs of 2.4, 1.8 and 0.45 GB took 7.1 s at ``-p 3``,
against 11.1 s with a process per file on one core each. Files that are read
on one thread whatever ``-p`` is (SAM, CRAM, ``--mate_pairs``, remote files, and
gzipped BED/tsv files that are not BGZF) are read by a pool of processes, one
per file up to ``-p``, while the other files are read on the cores the pool
leaves. A negative ``-p`` counts back from the number of CPUs, so that ``-1`` is
all of them, and ``-p 0`` is an error.

Speed
-----

On a 2.4 GB ATAC-seq BAM, ``figwig bam2bw`` took 4.65 s at ``-p 2``, against
bam2bw 0.5.1's 58.48 s, and held 910 MB at its peak, against 3,039 MB.
``-p`` is 1 unless given; on that BAM the time fell to 1.74 s at ``-p 8`` and
1.54 s at ``-p 16``, and was 1.82 s at ``-p 32``. On a collection of 591 public test
files, in the runs where bam2bw took a second or more, ``figwig bam2bw`` was a
median 3.2 times faster, and it gave the same exit code, messages and decoded
entries in all 3,781 runs that bam2bw completed. :doc:`benchmarks` has the
setup, the plots of every run and the memory, and :doc:`threads` how ``-p`` is
used.

How it writes
-------------

The counts are written by :class:`~figwig.BigWigWriter`, as single bases
(varStep sections), with libdeflate at level 1 on up to ``-p`` threads, so the
bigWigs hold bam2bw's entries but not its bytes, and are the same whatever
``-p`` is. ``-z`` writes figwig's zoom levels rather than pyBigWig's. The
entries and messages were checked against bam2bw 0.5.1's on the speed search's
own cases: a 2.4 GB ATAC-seq BAM and 18.9 million scATAC fragments, four
synthetic BAM and SAM files, nine other real invocations covering
``--mate_pairs``, ``-3p``, ``-z``, shifts, scaling, three BAMs at once and a
FASTA as the sizes, and 51 malformed BAMs, each at six settings of ``-p``,
``-v``, ``-f`` and ``-u``.
