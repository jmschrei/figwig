figwig bam2bw
=============

``figwig bam2bw`` turns SAM/BAM/CRAM files of reads, or BED/tsv files of
fragments, into bigWigs of per-base counts. It is `bam2bw
<https://github.com/jmschrei/bam2bw>`_ 0.5.1 with the same arguments, the same
output files and the same messages, except that ``-p`` is a number of cores,
``-c`` and CRAM input are new, and reads on chromosomes the sizes do not list are
reported (below). A BGZF fragments file without the empty block that ends one gets a
warning, since it may have been cut short, and a damaged gzip file or an output folder
that does not exist is a message. It runs on Linux
and macOS, since pysam does not support Windows, and needs the ``bam2bw``
extra, which adds pysam, pyfaidx, biopython, tqdm, isal and deflate:

.. code-block:: bash

    pip install "figwig[bam2bw]"

    figwig bam2bw my.bam -s hg38.chrom.sizes -n test-run -p 2                  # test-run.+.bw, test-run.-.bw
    figwig bam2bw fragments.tsv.gz -s hg38.chrom.sizes -n test-run -f -u -p 2  # test-run.bw

By default it counts the 5' end of every mapped read at each base, and writes the
counts of the two strands to two bigWigs, ``<name>.+.bw`` and ``<name>.-.bw``. A
BED/tsv file is read as a chromosome, a start and an end, with no strand, so its
counts all go to ``<name>.+.bw`` unless ``-u`` is given. Several input files are
pooled.

Every mapped record counts, including duplicates, secondary and supplementary
alignments and QC failures, at any mapping quality, so filter a BAM first if they
should not (``samtools view -b -F 0xF04 -q 30``, say). ``-ps`` is added to each
read's or interval's start and ``-ns`` to its end, so when 5' ends are counted they
shift the plus and minus strands; ATAC-seq's Tn5 correction is usually ``-ps 4 -ns
-5``.

Mapped reads, or lines of a BED/tsv file, on chromosomes the sizes do not list are
left out. A warning on stderr gives their number, their share of the file and the
chromosomes with the most of them, and says when the sizes name those the other way
(``1`` against ``chr1``, ``MT`` against ``chrM``). A BAM whose header gives a
chromosome another length than the sizes, or shares no chromosome with them, is
reported before it is read. Counts that a shift puts outside a chromosome are left
out and reported.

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
                            --opposite_strand). BAM/SAM/CRAM input only.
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

Cores and memory
----------------

``-p`` is a number of cores, where bam2bw takes it as a number of processes, one per
file at most. Files are read one after another, each on every core, except those
that are read on one core whatever ``-p`` is:

- SAM files, ``--mate_pairs`` and remote files, which go through bam2bw's own loop;
- CRAM files, which go through the same loop, with up to four threads decoding;
- gzipped BED/tsv files that are not BGZF. Compress them with ``bgzip`` instead.

These are read by a pool of processes, one per file up to ``-p``, beside the others.
A file with a malformed record or line is read again by bam2bw's loop, so that the
result, or the error, is bam2bw's.
A negative ``-p`` counts back from the number of CPUs, so that ``-1`` is all of them,
and ``-p 0`` is an error.

A CRAM file, which bam2bw 0.5.1 does not take, gives the files a BAM of the same
reads gives. No reference genome is needed, since the reads' sequences are not
decoded. A BAM is read several times faster.

For a coordinate-sorted BAM the memory is that of its largest chromosome's reads
rather than the whole file's. With ``-c`` and a ``-p`` of 8 or more, sorted BAM files
whose ``.bai`` is no older than they are, of 128 MiB and 5 million mapped reads in
all, are read a region at a time on every core, holding only the regions being read;
``figwig bam2fw`` does the same for files of 128 MiB and 50,000 mapped reads each.
The bigWigs are the same to the byte either way.

Speed
-----

On a 2.4 GB ATAC-seq BAM, ``figwig bam2bw`` took 4.65 s at ``-p 2``, against
bam2bw 0.5.1's 58.48 s, and held 910 MB at its peak, against 3,039 MB.
``-p`` is 1 unless given; on that BAM the time fell to 1.55 s at ``-p 8`` and was
1.53 s at ``-p 32``. On a collection of 591 public test
files, in the runs where bam2bw took a second or more, ``figwig bam2bw`` was a
median 3.2 times faster, and it gave the same exit code, messages and decoded
entries in all 3,781 runs that bam2bw completed. :doc:`benchmarks` has the
setup, the plots of every run and the memory.

What differs from bam2bw
------------------------

The bigWigs hold bam2bw's entries but not its bytes: they are compressed by
libdeflate at level 1, and ``-z`` writes figwig's zoom levels rather than
pyBigWig's. Compare decoded values, not checksums. They are the same whatever
``-p`` is.
