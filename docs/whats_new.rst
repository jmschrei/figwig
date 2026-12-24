.. currentmodule:: figwig


===============
Release History
===============


Unreleased
==========

These changes read bigWigs and figwig files into any integer type, float16, float32 or float64, storing each value in that type as it is decoded, read bigWigs onto a GPU, and fix cases that wrote or read wrong data without an error. A read that succeeds gives the same values as in 0.3.2. Some calls and commands that succeeded in 0.3.2 now raise; see Upgrading from 0.3 below, and Fixes.

Upgrading from 0.3
------------------

These changes are not backward compatible. Each is a line to change:

	- A window on a chromosome a bigWig does not have raises, as it does for a figwig file, where it was ``missing`` with a warning. Pass ``absent="zero"`` to read it as ``missing``, for files that leave out chromosomes without data and loci on contigs a file lacks. A name in another scheme (``1`` for ``chr1``) now raises too.

	- Everything after ``width`` is keyword-only in ``BigWigReader.read``, ``read_bigwig``, ``FigWigReader.read`` and ``read_figwig``, whose third arguments differed. Write ``reader.read(chroms, starts, 1000, tracks=[...])``, ``out=out`` and ``n_jobs=4``.

	- ``figwig bw2fw``, ``fw2bw``, ``merge`` and ``reorder`` no longer take ``-f`` for ``--force``, since ``-f`` means ``--fragments`` in ``bam2bw`` and ``bam2fw``. Write ``--force``.

	- ``bam2fw -m`` applies a ``dtype`` column that it ignored. Remove the column to keep the dtypes it chose.

Reading
-------

	- ``BigWigReader.read`` and ``read_bigwig`` take ``device=``, which gives the output as a ``cupy.ndarray`` on that GPU, as figwig reads do. See :doc:`reading`.

	- Figwig reads of a few large chunks use more threads: one per 128 KB of chunks before compression where that is more than one per 64 chunks. On 8 threads, 64 windows of 2,114 bp over 48 tracks in one group take 3.8 ms instead of 18.9 ms, and 16 windows over groups of 8 take 1.7 ms instead of 5.6 ms.

	- BigWig reads of a few hundred windows are cut into enough tasks for their threads. On 8 threads, 128 windows of 2,114 bp take 2.5 ms instead of 5.4 ms from an ENCODE ATAC bigWig and 3.0 ms instead of 6.6 ms from a phyloP one. Some reads of a few dozen windows from files of small blocks, or from many files on many threads, take up to a few ms longer.

	- ``BigWigReader.read``, ``read_bigwig``, ``FigWigReader.read`` and ``read_figwig`` take ``dtype``, ``cast`` and ``return_counts``, with the same rules for both kinds of file. Each value is stored in the output's type as it is decoded, so a uint8 or float16 read takes no more memory than its output, with no float32 or float64 copy on the way. An integer type that does not hold every value raises unless ``cast="round"``, which caps each value to the type's range and rounds it to the nearest integer, ties to even; a bigWig holds float32 values, so an integer read of one needs ``cast="round"``. float16 rounds each value to the nearest float16 and raises for one beyond +-65504 unless ``cast="round"`` caps it. ``return_counts=True`` also returns the number of bases capped and the number rounded. See :doc:`reading` and :doc:`figwig`.

	- ``FigWigReader.read`` takes float16 for a read of values, where it raised. Sums per label or bin still refuse it.

	- ``SparseWindows.to_scipy()`` gives the entries of ``FigWigReader.read(..., sparse=True)`` as a scipy CSR matrix with one row per window, the dense read reshaped to (windows, tracks x width), without building the dense array. It needs scipy, which the new ``scipy`` extra installs. See :doc:`figwig`.

	- ``FigWigReader.read`` and ``read_figwig`` take ``sparse="csr"``, which reads that matrix straight from the file. Against ``read(..., sparse=True).to_scipy()`` on 8 threads it takes about half the time and a tenth of the memory for 1,024 windows of 10,246 cells (63 ms and 47 MB, for a matrix of 34 MB). See :doc:`benchmarks`.

	- A read of many bigWigs that number their chromosomes alike sorts its windows once rather than once per file.

	- A read of distinct tracks from a file in position order no longer builds a dict of them, which took about half of a small read of 100,000 tracks.

Writing
-------

	- ``BigWigWriter`` no longer cuts windows with a few percent of their bases missing into a block every few dozen bases. Writing 30 million bases of which 5% are 0 takes 0.56 s on 8 threads instead of 16.5 s, and the file is 209 MB instead of 252 MB; at 3% it takes 0.55 s instead of 10.3 s. Windows with 0.5% to 2% of their bases missing, whose files are cut as before, are written faster too: 0.70 s instead of 3.2 s at 1%.

	- ``figwig bam2fw`` counts BED/tsv files of fragments whose lines are grouped by chromosome a chromosome at a time, with or without ``-c``, and ``--barcode-column`` keeps a large file's keys in ``TMPDIR``, where ``figwig bam2fw`` held every fragment until the file ended, about 47 bytes each at the peak at ``-p 8``. On 200 million fragments at ``-p 8``, peak memory is 1.7 GB instead of 9.2 GB and the run takes 5.1 s instead of 7.3 s; with ``-c``, 2.3 GB instead of 9.8 GB in about the same time. Without ``--barcode-column``, a ``-s`` of more than 5,000 sequences is read as before, as are other inputs.

	- ``figwig bam2fw`` also counts BAM files and BED/tsv fragments files sorted by chromosome and start in a window that slides along each chromosome, counts several of them at once, and with ``--barcode-column`` counts and writes 4 Mb of the genome at a time, so that memory no longer grows with the reads. ``figwig bam2fw`` and ``figwig bam2bw`` inflate BGZF fragments files with libdeflate, on one thread too, and where they read such a file whole, give the freed memory back to the system once its keys are joined (Linux). A 12 GB BAM at ``-p 8`` peaks at 0.62 GB instead of 3.7 GB; six BAMs at ``-p 8`` take 3.9 s and 0.91 GB instead of 4.5 s and 2.4 GB; 200 million fragments with ``-f --barcode-column`` at ``-p 8`` peak at 1.1 GB instead of 3.9 GB (14.7 GB in 0.3.2). On one thread, six BAMs take 28 s instead of 26 s. The values and messages are the same; the files' bytes may differ.

Converters and commands
-----------------------

	- ``figwig bam2bw`` and ``figwig bam2fw`` warn on stderr when lines of a BED/tsv file, or mapped reads of a BAM, SAM or CRAM file, are on chromosomes the sizes do not list, with their number, their share of the file and the chromosomes that have the most of them, and say when the sizes name those the other way (``1`` against ``chr1``, ``MT`` against ``chrM``). Before, only ``-v`` listed their names, and the commands ended as if they had worked. A 10x fragments file of 10.9 million fragments, converted with the sizes of Ensembl's FASTA index (``1`` where the file has ``chr1``), kept the 2,595 fragments on the GenBank contigs both name alike and exited 0 without a word; a BAM was checked only for sharing no chromosome at all with the sizes, which one such contig satisfies. The files written are the same to the byte. Thanks @odessiarose!

	- ``figwig bam2fw`` refuses a file when none of its lines or mapped reads is on a chromosome of the sizes, as it refuses a BAM whose header shares none with them. With ``--barcode-column`` the message replaces ``no fragment of X is on a chromosome of SIZES``. ``figwig bam2bw`` warns and goes on, as bam2bw 0.5.1 would. Thanks @odessiarose!

	- ``figwig bam2bw`` and ``figwig bam2fw`` take CRAM files, with every option they take for a BAM, and write what a BAM of the same reads gives. No reference genome is needed or looked for, since the reads' sequences are not decoded. pysam reads them, so a BAM is faster.

	- The per-line loop that reads BED/tsv files the fast readers decline now closes its file.

	- The commands that take chromosome sizes from a FASTA file, ``bam2bw``, ``bam2fw`` and ``bw2fw`` among them, close it once they have read the lengths. It stayed open until Python's garbage collector ran, which on Python 3.14 could warn of an unclosed file.

	- ``figwig view-index`` writes an optional index beside a figwig file, ``atac.fw.fwi`` for ``atac.fw``, for viewers that read one region at a time, over HTTP or from a disk. The figwig format and its files do not change. Finding one region's chunks took most of its group's index, 648 KB for a genome-wide ATAC-seq track, and there was nothing between a base and a tile. With the index a viewer reads any region in 2 or 3 requests, 38 KB for 40 kb of that track in place of 680 KB, and has the sum, the largest and smallest value and the number of bases with data in bins of 1,024 bases and coarser. The index takes 0.9% of that track's size, and a larger share of a small file, up to 48% of the 67 small tracks measured, for one of 0.5 MB. One command indexes many files at a time. The layout is on :doc:`view_index`, and in ``docs/figwig_view_index.ksy``. Thanks @grandrews7! (#69)

	- ``figwig fw2bw`` reads a group of many tracks in smaller pieces and writes at most 512 of its bigWigs at a time. 200 sparse tracks in one group peak at under 2 GB instead of 6.8 GB, and a group of more than 512 tracks, such as the cells of ``bam2fw --barcode-column``, is converted where it was refused. The bigWigs are the same to the byte, and are moved into place together once the last is complete, so that a conversion that fails leaves the ones that were there.

	- ``figwig view-index`` takes any negative ``-p``, counted back from the number of CPUs, as the other commands do.

Documentation
-------------

	- The guide pages, the README and the bundled skill are shorter, describe the current behavior, and no longer repeat each other. Run ``figwig install-skill --force`` to update an installed copy of the skill.

Platforms
---------

	- figwig's kernels check each entry they load from numba's on-disk cache, and compile again any whose code is for another signature, writing the right code over it. numba saves an entry with no lock between processes, so two processes that compiled two signatures of one kernel at once, on an empty cache, could file one signature with the other's code; a later read that compiled a kernel calling it failed with a numba ``TypingError``, and a call of it with "can't unbox array", until the cache was cleared. A cache already holding such an entry is repaired the first time the entry is loaded.

Tests
-----

	- CI compiles the slowest kernels once each, on every core, before the tests start, where pytest's workers compiled many of them twice, and runs the tests of reads with ``cast`` as a job of their own beside the rest. A change to one file of kernels compiles again only that file's kernels and those of the files that import it, and a run whose tests fail keeps what it compiled. ``tests/kernel_cache.py`` does this, and ``python tests/kernel_cache.py compile rest`` before ``uv run pytest -n 8`` does the same on an empty cache elsewhere. ``write_sparse`` is now tested in every element type and kind of chunk.
	- The tests of ``bam2bw`` are tables of flags and the counts they give, checked on every chromosome and strand, and tests that repeated a stricter one are gone. Damaged headers are now tested past their own checksum, each for the message that refuses it, and so is a file cut short while it is being read.

	- The writer's comparison with pyBigWig's fixedStep files passes with pyBigWig 0.3.29 and later, which no longer put the end of each call's last block 6 bases past its last item. figwig never did, so there the whole files are now compared, and are the same bytes. ``uv.lock`` moves to pyBigWig 0.3.30, and CI's job with the lowest dependencies stays on 0.3.26.

Fixes
-----

	- A track named twice in a figwig sum, by ``sums`` or by ``read`` with ``bins``, gave 0 the second time for every dtype but float64, so also for float32 tracks by default.

	- ``nan='skip'`` and ``nan='count'`` were ignored for bins of one base and for ``sums`` whose longest interval is one base: a NaN stayed in the sum, and the count was 1 less the base's value.

	- ``FigWigReader.sums(paired=True)`` without a ``dtype`` took that of the first tracks it read, so sums of integer tracks beside float32 ones could be rounded to float32. The sums are float64 when any track is an integer or float64 track, as without ``paired``.

	- ``read(sparse='csr')`` of a damaged uncompressed figwig file whose offsets repeat never returned, and other reads dropped a base. A chunk with a repeated offset raises a ``ValueError``.

	- ``read(sparse=True, dtype='float16')`` raised ``NotImplementedError`` where no window held an entry, and a long window summed per bin into an integer type could be refused for bins past its end, depending on ``n_jobs``.

	- ``FigWigReader.read(absent='zero')`` with a window on an absent chromosome checks ``out`` and the starts as any other read does. ``tile_sums`` of a level past 12, sums into a ``dtype`` in the other byte order, and ``zooms`` of a file with a damaged index raise a ``ValueError``, and ``tracks`` may be a generator in ``sums``.

	- Figwig reads with ``device=`` from several threads on one reader shared a pinned buffer, and returned other threads' values.

	- ``FigWigWriter.write_sparse`` kept a float64 array of sorted entries after returning, so that changing the array changed what was written.

	- A figwig file in position order whose chromosomes were written out of order, such as ``chr1``, ``chr3``, ``chr2``, or that had entries written on both sides of, or between, tiles it already held, was saved and could not be opened.

	- A ``BigWigReader`` whose file had been replaced or rewritten returned values from the wrong places. It now raises.

	- A write that failed partway, as on a full disk, left the writer usable, and ``close`` then saved a broken or partial file. The writer now closes, ``close`` raises, and nothing is saved.

	- ``BigWigWriter`` and ``write_bigwig``, and so ``figwig bam2bw``, write beside the path and move the file into place when it is complete, as ``FigWigWriter`` does. They emptied the path first, so a refused argument or a failed write destroyed the file that was there. The folder must be writable, and a file without write permission is still refused. The new file has the mode of the one it replaces, in figwig files too, but a hard link to the old one keeps the old values.

	- An output path that is a symbolic link stays one, and the file it leads to is replaced, where a figwig file replaced the link.

	- ``figwig bw2fw`` refuses an output that is one of its inputs, which ``--force`` wrote over. A metadata table (``-m``) with more than one row for a file, repeated or of the same base name, raises, where the last or the first was taken. ``figwig install-skill`` into the package's own folder is a message rather than a traceback.

	- ``write_bigwig`` given one path twice kept only the last channel. It now raises.

	- ``figwig merge`` kept the first file's ``missing`` attribute, by which ``fw2bw`` then wrote every track. It now refuses files that record different values, and ``bw2fw --append`` writes the new tracks by the file's value and refuses another.

	- ``figwig fw2bw`` could give two tracks one file name, and ``figwig bw2fw --missing`` with a nonzero number failed where a chromosome a bigWig lacks is not a multiple of 65,536 bases long.

	- ``figwig bam2fw -c --summary-index`` wrote no index for large BAMs.

	- A window starting near 2**63 was accepted by a track-order writer, which saved an unreadable file.

	- Figwig ``paired=True`` sums, and reads with ``absent="zero"`` of windows on chromosomes the file lacks, returned arrays on the current GPU whatever ``device=`` named.

	- A process forked while another thread was reading a ``BigWigReader``'s or ``FigWigReader``'s index, or starting the shared thread pool, hung at its next read.

	- A ``BigWigReader`` opened by a relative path failed after a ``chdir``, and a ``FigWigWriter`` opened by one wrote its file in the directory it was closed from.

	- ``figwig bam2bw`` and ``figwig bam2fw`` take ``-ps -3``, and ``-ns`` likewise, where only ``-ps=-3`` worked. With ``-c``, neither prints that 0 entries fell outside the chromosomes, and a CRAM file without an index no longer prints an htslib error.

	- A chromosome named twice in the sizes given to ``figwig bam2fw``, and a gzip file cut short given to it or to ``bam2bw``, are messages rather than tracebacks.

	- A ``dtype`` in the other byte order to a read, such as ``">f4"`` on x86, and ``bins`` that do not divide the width on a read with ``device=``, raise a ``ValueError`` that says so.

	- The tests of the README's table run from the source distribution.

	- ``figwig bw2fw``, ``fw2bw`` and ``reorder`` take a negative ``-p``, counted back from the number of CPUs, as ``bam2bw`` does.

	- Two ``FigWigWriter(..., append=True)`` on one file, the second opened as the first closed, could both succeed and lose the first one's tracks, or leave a file that did not open if the second then failed. The second now raises.

	- An append that failed as its new header was written cut the file back under that header, which left it unreadable; one that ran out of disk as it closed was not cut back; and one refused for its arguments kept the file locked while its exception was held, as in a notebook.

	- ``BigWigWriter.close`` returned as if it had worked when the last bytes of the file could not be written. It now raises, and so does every later ``close`` of a writer of either kind whose ``close`` failed.

	- ``figwig fiberbam2fw`` read a numeric modification code in an MM tag, such as ``C+21839`` for 4mC, as one code per digit, and gave the m6A and 5mC calls after it the wrong probabilities. It also never ended when given ``-t 0``.

	- A metadata table with rows for two files of one base name, ``d1/x.bw`` and ``d2/x.bw``, gave ``./d2/x.bw``, or its absolute path, the row of ``d1/x.bw``. It is now matched by its path first.

	- A track kept in track order stored a value that float32 rounds to 0, such as 1e-60, as a nonzero base of value 0, counted in ``stats`` and returned by sparse reads.

	- The zoom levels of a figwig file whose tiles were each written in several pieces are now the sums of the tile sums the file holds, as :doc:`format` says; they differed in about the seventh digit.

	- A ``FigWigWriter`` with several threads warned of an overflow, and failed where warnings are errors, when a tile's sum passed float32's range. It refuses a directory as its path before writing rather than at ``close``, and says that ``groups`` is a list of lists when given a list of names.

	- ``figwig bam2fw`` and ``figwig bam2bw`` warn of a BGZF fragments file without the empty block that ends one, as a file cut short between two blocks is, whose counts are only of what is left; ``--barcode-column`` refused it already. A damaged gzip file is a message rather than a traceback, and so is an output folder that does not exist, which is found before the input is read. ``bam2fw`` stops at a full disk, where it read the input again up to twice before saying so.

	- ``figwig fw2bw`` ended in a ``KeyError`` when a bigWig could not be opened or its ``-l`` or ``-z`` was out of range, and ``figwig bw2fw -s genome.fa`` in a ``ModuleNotFoundError`` without the ``bam2bw`` extra. Both are messages.

	- ``figwig bam2fw -m`` ignored a ``dtype`` column, which now sets the dtype of its file's tracks over ``--dtype``, as it does for ``bw2fw`` and ``bam2fw --cells``. A table that holds one now gives tracks of that dtype.


Version 0.3.2
=============

figwig 0.3.2 adds readers of some of a figwig file's tracks and a way to read windows on chromosomes a file does not have. It is back-compatible: a reader opened as before, and a read without the new argument, behave and time as in 0.3.1.

Reading
-------

	- ``FigWigReader(path, tracks=...)`` opens a reader that holds some of a file's tracks, by name, index or a dict of attributes for ``select``. ``tracks``, ``stats`` and ``select`` list only those, every method's ``tracks=`` indexes them, and a read without ``tracks`` reads them all, so code that reads every track of the reader it is given no longer has to take the whole file.

	- ``FigWigReader.read`` and ``read_figwig`` take ``absent="zero"``, which reads a window on a chromosome the file does not have as 0, or as no entries with ``sparse=True``, where it raised a ``ValueError``, as it still does by default.

Tests
-----

	- ``tests/test_pipeline.py`` follows a fragments file through ``bam2bw``, ``bw2fw``, ``bam2fw`` and ``fw2bw`` to the arrays a loader reads, against counts made with numpy, where each command had been tested only against the one before it.

	- Tests that a read of 300 bigWigs puts file i in channel i, that ``bw2fw`` of 19 bigWigs in groups and in pieces matches a one-piece write byte for byte, that a bigWig read after a fork does not hang, and that figwig reads match numpy at each extreme of six read-planner thresholds.

Version 0.3.1
=============

figwig 0.3.1 adds ``figwig fiberbam2fw``, which converts a Fiber-seq BAM into a figwig file, and fixes reads and ``bw2fw`` conversions of more than about a thousand bigWigs at once. It is back-compatible: no public API changes, and the files the other commands write are the same to the byte.

Converters and commands
-----------------------

	- ``figwig fiberbam2fw`` writes a coordinate-sorted Fiber-seq BAM as one figwig file with five tracks per read, on reference coordinates: the m6A and 5mC probabilities of its MM and ML tags, and its nucleosomes, MSPs and FIRE qualities (the ``ns``, ``nl``, ``as``, ``al`` and ``aq`` tags, or ``MA`` and ``AQ``). Each alignment's span, strand, mapping quality, flag, length and tags are attributes of its tracks, and ``read(..., channels="channel", items="read")`` gives (windows, reads, channels, width). The values match ``ft extract --all`` and htslib's reading of MM and ML. The 99,685 alignments of a K562 BAM convert in 13 s on 4 threads (AMD EPYC 9575F) into 605 MB, where the BAM is 886 MB. See :doc:`converters`.

	- ``write_sparse`` checks the range of declared integer dtypes and cuts its batches faster, which takes the 498,425 tracks of that conversion from 15.6 s to 8.5 s on 16 threads. The file is the same to the byte.

Reading
-------

	- ``read_bigwig`` and ``BigWigReader.read`` hold a file open only from its first batch to its last, where they held every file open for the whole call, so a read or a ``figwig bw2fw`` of 1,024 bigWigs stopped with ``[Errno 24] Too many open files`` at the usual limit. A process at its limit now gets an ``OSError`` that names ``ulimit -n``. Read times are unchanged.

Benchmarks
----------

	- ``benchmarks/readme_table/run.py`` measures the rows of the README's table of read time, write time and size by assay against the tool most people use for each, and ``--update-readme`` rewrites the table from ``benchmarks/readme_table/results.json``.

Version 0.3.0
=============

figwig 0.3.0 keeps the tile sums and zoom levels of every group of a figwig file that can hold them, past the 350 tracks where 0.2.0 kept none, adds an optional regional summary index for genome-browser views, and makes reads, writes and the converters faster on threads. It fixes ``figwig bam2bw -c -r`` and ``bam2fw -c -r``, which divided by aligned blocks rather than reads and so give other values now, and writes that could leave a file no reader could open. The format stays version 1: figwig 0.2.0 reads the files 0.3.0 writes, and 0.3.0 reads 0.2.0's.

Reading
-------

	- ``oob=`` on ``BigWigReader.read`` and ``read_bigwig`` sets the value of bases past the end of a chromosome, as in pybigtools' ``values()``. The default stays NaN. Thanks @casblaauw!

	- A bigWig read with ISA-L types its inflate kernel once per call rather than on every call under the GIL: 1,000 windows of 2,048 bp read in 9.4 ms on 8 threads of the benchmarks' server, where they took 10.8 ms.

	- The ISA-L kernel knows the inflate state of ISA-L 2.32.1, which python-isal 1.9 bundles, as it knew 2.31.1's (python-isal 1.8), so ``engine='auto'`` reads with ISA-L under either, where python-isal 1.9 read with zlib.

figwig files
------------

	- A figwig file keeps the tile sums and zoom levels of each group whose sums take at most 256 MiB, where it kept none once the whole file's passed that, about 350 genome-wide tracks on hg38 at the default tile. ``add_file``, ``figwig merge`` and ``append=True`` keep the summary each group had, and ``figwig merge`` and ``FigWigReader.zooms`` take their zoom levels from the first file or group that keeps a summary. Large groups of sparse tracks pay for it: the K562 Hi-C map at 10 kb in groups of 1,024 bins writes in 0.90 s on 8 threads of the benchmarks' server, where it took 0.69 s, in a file 6.7% larger. Files that kept every summary are written to the same bytes where zlib compresses the summaries (below), and the format is unchanged, so figwig 0.2.0 reads the new files.

	- A figwig file's tile sums and zoom levels are compressed by libdeflate where it is the writer's engine, as the chunks are, and by zlib otherwise; every reader reads both. The 10,246 cells of the benchmarks page's PBMC file write in track order, a group and a summary each, in 24.9 s on one thread of the benchmarks' server, where they took 58.5 s, in a file 0.4% smaller.

	- ``tile_sums`` keeps the tile sums it inflates, up to 1 GiB per reader: a 10 Mb view of one sample's two count tracks takes 0.23 ms after the first on one thread of the benchmarks' server, where it took 3.1 ms.

	- ``FigWigWriter`` and ``write_figwig`` accept ``summary_index=True`` (default ``False``), which writes an optional index, only when every group keeps its summary, that lets a reader decode the summary of one region without inflating a whole level. ``FigWigReader`` uses it automatically for selected-chromosome ``tile_sums`` and exact integer ``sums``: ``tile_sums`` of a chromosome that is 20 Mb of 300 takes 19 ms on one thread of the benchmarks' server, where it took 225 ms, in a file 1.9% larger. The format stays version 1 and readers that do not know the index read the file as before. See :ref:`regional-summaries` and :doc:`benchmarks`. Thanks @tuner!

	- ``sums`` over a track stored as runs, such as the coverage ``figwig bam2fw -c`` writes, decodes only the changes of value before each interval and takes whole tiles from the file's tile sums where they are exact for integer tracks: the coverage of ENCODE ATAC-seq BAM ENCFF877LRY sums over 78,733 gene bodies in 0.47 s on one thread of the benchmarks' server, where it took 7.9 s. The sums are the same to the bit.

	- ``write_sparse``, and so ``figwig reorder``, stores a tile as a dense or runs chunk when either takes fewer bytes than a sparse one, as ``write`` does: reordering the ATAC-seq coverage file gives 79 MB of runs chunks, where it gave 119 MB of sparse chunks. Scattered entries, such as cells' cut sites, are stored as before.

	- ``is_figwig(path)`` tells whether a path is a figwig file from the magic number in its first four bytes, so that code taking either a figwig file or bigWigs can choose its reader: it is False for a bigWig, a missing path or a directory. Thanks @casblaauw!

	- ``write_sparse`` and track-order writes run faster on threads, by a radix sort of the entries, tasks of packed pieces that are planned, encoded and checksummed in compiled calls without the GIL, and a thread of the writer's own that writes the file: the 3,882 Nagano single-cell Hi-C cells at 10 kb write in 15.1 s on 8 threads of the benchmarks' server, where they took 27.6 s. The files are the same to the byte. An ``OSError`` from writing the file, such as a full disk, is raised by a later call or by ``close``.

	- ``write`` encodes intervals on the writer's threads and checks and copies windows in parts on the pool: 256 tracks over 20 Mb of chr1 write in 1.98 s on 32 threads of the benchmarks' server, where they took 6.6 s. The files are the same to the byte. On 32 threads a call holds up to two waves of copies of 4 MiB per thread, about 150 MB more at that size.

	- A sparse read sorts its entries by a counting sort on the threads, ``read_entries`` reads its chromosomes together, and a read of fewer than one in 16 of a group's tracks skips the chunks none of them touches: the 38.6 million entries of chromosome 1 in the 10 kb Hi-C file read in 0.13 s on 8 threads of the benchmarks' server, where they took 0.52 s. The entries are the same, in the same order.

	- ``sums`` over tracks of several groups runs every group's batches at once, and a read takes one thread per 256 KiB of chunks it decodes, at least 4, so that a file of many small groups no longer sums on one thread whatever ``n_jobs`` is: 1,024 tracks in groups of 8 over 20 Mb of chr1 sum over 4,096 intervals in 0.44 s on 32 threads of the benchmarks' server, where they took 3.1 s. A reader inflates group indexes, summaries and zoom levels with libdeflate where it is installed.

	- ``sums(..., paired=True)`` over integer tracks and intervals of a few tiles each reads every interval at once, and over other tracks sums its batches side by side in at most 4 shares in position order: the 90,543 Fiber-seq reads of the benchmarks page, each over its own span, sum in 0.15 s on 8 threads of the benchmarks' server, where they took 1.5 s. A read with labels over several groups of integer tracks runs in bands of windows side by side, where it ran a group at a time.

	- A few long windows summed per bin, as a genome browser's views are, are read as parts of whole bins on the threads: a session of views over four dense conservation tracks takes 0.20 s on 8 threads of the benchmarks' server, where it took 0.53 s. A part's float sums can differ from those of one thread in rounding.

	- A track-order read plans every track's windows at once, and a track-order writer encodes its blocks in compiled calls: every Fiber-seq read's sparse values over 1,024 windows read in 0.047 s on 8 threads of the benchmarks' server, where they took 6.8 s.

	- A file of many tracks opens faster, and so does a writer for one: a writer of the 90,543 Fiber-seq reads opens in 0.060 s, where it took 0.151 s.

	- ``write`` copies a call's values for its threads in a vectorized loop and cuts integer values of one or two bytes into tasks by their own size, where it counted four bytes a value: 6 uint16 count tracks over chr1 write in 0.49 s on 8 and on 32 threads of the benchmarks' server, where they took 0.81 and 0.89 s. The files are the same to the byte.

	- A first call compiles fewer copies of the kernels: kernels no longer pass each other constants that numba types as literals, the two passes of a sparse read pass arrays of one width, and a plain read compiles its decoders for its own output type alone. A process that reads and writes every way compiles for 87 s on the benchmarks' server with an empty numba cache, where it took 132 s, and ``read_entries`` alone for 20 s, where it took 69 s. The values read and the bytes written are the same.

	- ``FigWigWriter`` refuses a group of 2**29 values per chunk (tracks times tile), whose dense float64 chunk does not fit its u4 size, where it wrote a file no reader could open; ``figwig bam2fw --barcode-column`` puts at most 32,767 cells in a group at the default tile, where it put 32,768.

	- ``write_sparse`` refuses entries in a tile that a group from ``append=True`` or ``add_file`` already holds and, in track order, entries at or before a track's last base; in track order ``write`` and ``write_sparse`` also refuse a call on a chromosome before one an earlier call wrote, which figwig 0.2.0 took too. Each went into a file whose index could not be read. Position order still takes chromosomes in any order.

	- ``sums`` on a reader with ``verify=True`` checks every chunk under its intervals, where for integer tracks it took the tiles an interval covers whole from the tile sums without checking their chunks.

Converters and commands
-----------------------

	- ``--summary-index`` on ``figwig bw2fw`` and ``bam2fw`` writes the regional summary index, and ``figwig reorder`` and ``merge`` write one when the header of their input (of the first file, for ``merge``) announces one, unless ``--no-summary-index``, or when ``--summary-index`` is given. ``figwig info -b`` counts the index apart from a file's unused bytes.

	- ``figwig bam2fw -c`` on threads writes each 4 Mb of coverage as one dense window whose tiles the writer encodes on its threads, and sparse stretches, such as RNA-seq's, as runs: the 2.4 GB ATAC-seq BAM takes 7.2 s on 8 threads of the benchmarks' server, where it took 14.2 s. The file is the same to the byte, and one thread writes it as before.

	- ``figwig bam2bw -c`` and ``figwig bam2fw -c`` read a coordinate-sorted BAM file with a ``.bai`` no older than it a region at a time on every core, at ``-p 8`` or more, for ``bam2bw`` from 128 MiB and 5 million mapped reads in its files, for ``bam2fw`` from 128 MiB and 50,000 mapped reads in each file; other files, and files the region reader cannot read exactly as the whole-file reader would, go through the whole-file reader as before. The 2.4 GB ATAC-seq BAM takes 1.05 s with ``bam2bw -c -u -p 32`` on the benchmarks' server, where it took 2.5 s, and the peak memory at ``-p 8`` falls from 2.0 to 0.54 GB. The bigWigs and unstranded figwig files are the same to the byte; a stranded figwig file holds the same values, with its two strands' chunks interleaved, so its index holds slightly more runs.

	- ``figwig bam2fw --barcode-column`` no longer loses the counts of the last chromosome when the sizes file has 2, 4, 8, 16, ... chromosomes, where a cut between chromosomes wrapped to a negative number in int64 with no error or warning. Files written before with such a count are missing that chromosome and have to be written again; for other counts the files are the same to the byte. Thanks @martinappberg!

	- ``figwig fw2bw`` reads the next piece of a group while the bigWig writers take the last and writes the bigWigs of a group of at most ``-p`` tracks each on a thread of its own, and ``figwig bw2fw`` and bigWig reads check values and share threads with less overhead: twelve bigWigs convert from their figwig file in 10.3 s at ``-p 8``, where they took 17.8 s. The files are the same to the byte.

	- ``figwig reorder`` into track order hands the writer each chromosome's entries as already sorted: the read depth of the HCT116 ATAC-seq BAM reorders in 39 s on one thread, where it took 57 s, at a peak of 7.9 GB, where it took 14.0 GB. The file is the same to the byte.

	- ``figwig bam2bw -c -r`` and ``figwig bam2fw -c -r`` divide by the reads, as ``-r`` without ``-c`` and deepTools' CPM count them, where they divided by the aligned blocks, so that a read cut by a deletion or a skipped intron counted once per block: a K562 RNA-seq BAM of 31.5 million mapped reads was divided by 42.6 million. Outputs without ``-r`` are the same to the byte.

	- ``figwig bam2bw -c`` and ``figwig bam2fw -c`` cut a SAM file's reads, and those a BAM file's record kernel hands to pysam, into the kernel's blocks, runs of M, = and X split only at D and N, where pysam's ``get_blocks()`` also split them at insertions: a SAM file gives the bigWigs of the same reads as a BAM to the byte, and ``-ps``/``-ns`` empty a read they reach across whole, where they emptied only its first or last operation.

	- ``figwig install-skill`` over an installed copy without ``--force`` prints the message saying to use it and exits with status 1, where it printed a traceback.

Packaging
---------

	- The ``bam2bw`` and ``dev`` extras require python-isal 1.8, as the ``isal`` extra does, where they took 1.0 or later, with which ISA-L reads fall back to zlib.

Documentation
-------------

	- The bundled Claude Code skill has a reference for Hi-C contact matrices, ``references/hi-c.md``: one track per bin with chromosomes measured in bins, both triangles and a ``diagonal`` track, writing cooler's pixels, single-cell layouts and the limits Hi-C sizes reach. The reading reference also says that ``bins=`` sums count bases past a chromosome's end as 0, where the general rule read as NaN.

	- The benchmarks page's count-track tables have a row for zarrs 0.2.3, the Rust codec pipeline for zarr-python: it writes the same arrays 1.1 to 3.5 times faster than zarr-python and reads one window per call at zarr-python's one-thread speed.


Version 0.2.0
=============

figwig 0.2.0 adds the figwig file format: any number of tracks over one genome in one file, read in windows from any subset of them, with converters from bigWigs and BAMs and a Claude Code skill that covers it; and faster bigWig reading and writing. The bigWig API only gains keywords, and files written by 0.1.0 read as before.

figwig files
------------

	- A new file format, the figwig file (``.fw``), holds the per-base values of any number of tracks over one genome in one file, with a JSON record of attributes per track and the name of the genome, and is read many windows at a time from any subset of its tracks into one ``(windows, tracks, width)`` array in the tracks' own dtype. ``FigWigReader``, ``read_figwig``, ``FigWigWriter`` and ``write_figwig`` mirror the bigWig API with a ``tracks=`` argument; ``select(**attributes)`` gives the tracks whose records match, ``stats`` each track's sum, nonzero bases, minimum and maximum over its nonzero bases. Version 1 of the format is specified and frozen on the format page, with a reference reader written from the page alone and a Kaitai Struct definition in the repository; a reader refuses a file of a later version, or one with a required feature it does not know.

	- Layout. Every track lies on a grid of ``tile`` bases, and the tiles of a group of tracks are one chunk, stored as nothing, dense, sparse, runs or a per-tile matrix, whichever is smallest, in the narrowest element type that holds the values exactly, compressed with zlib or libdeflate on ``n_jobs`` threads (``level=0`` keeps chunks raw). The index holds only the tiles with values, so a file of 100,000 single-track groups opens in a tenth of a second. ``order='tracks'`` stores each track's nonzero bases in blocks per chromosome instead, for reading a few tracks over the genome, and ``figwig reorder`` rewrites a file in the other order.

	- Reads. ``read(..., sparse=True)`` returns the nonzero bases as entries, ``labels=`` sums the tracks per label, which turns cells into pseudobulks, ``bins=`` sums each window per bin, ``read_entries`` returns every nonzero base of tracks over chromosomes, and ``channels=``/``items=`` arrange the tracks read by two attributes. ``sums(chroms, starts, ends, nan=, paired=)`` sums intervals of any lengths, with NaN bases propagated, skipped or counted. ``tile_sums`` gives each track's sum per tile from the file's summaries, and ``tile_sums(level=k)`` the zoom levels a file written with ``zooms=`` keeps, without decoding a chunk. A dense read whose output would pass 8 GiB raises instead of allocating it.

	- Writes. ``write`` takes windows or intervals of whole groups and ``write_sparse`` nonzero bases as entries, both encoded and compressed on the ``n_jobs`` threads. A track's dtype is declared or inferred; a float32 track keeps float32's rounding, and a value beyond float32, a 64-bit integer beyond 2**53 or an infinite value is refused before anything is written. The file is written beside its path and moved there at ``close``, so a failed write leaves the path as it was. ``append=True`` adds tracks to a file in place under its lock, and ``add_file`` and ``figwig merge`` copy the tracks of files written with the same chromosomes, tile, level and order.

	- Integrity. Every chunk carries a CRC-32 that ``verify=True`` checks, the header, tables and index records carry CRC-32s checked at open, and every count and pointer is bounded against the file before its bytes are read, so a damaged, crafted or truncated file raises ``ValueError`` rather than crashing. A reader checks on every read that the file at its path is the one it opened.

	- ``device="cuda"`` on ``read``, ``sums`` and ``read_figwig`` lands the output in GPU memory as a ``cupy.ndarray``, which PyTorch, JAX and TensorFlow take without a copy through DLPack; the new ``cuda`` extra adds cupy.

	- Dense float tracks, such as conservation or fold change, read 3 to 6 times faster and write up to twice as fast on many threads: three chr22 conservation tracks, 8,192 windows of 2,048 bp, read in 0.50, 0.07 and 0.03 s on 1, 8 and 32 threads of the benchmarks' server, against 0.80, 0.12 and 0.11 s from their bigWigs.

	- A first call compiles a quarter fewer kernel specializations, since the kernels pass constants to each other as plain values rather than literals that numba compiled a copy per value for: about 85 s for a process that reads and writes every way, where it was 116 s.

Converters and commands
-----------------------

	- ``figwig bw2fw`` writes bigWigs as the tracks of one figwig file, named and given attributes by a metadata table, with ``--missing nan`` for tracks whose zeros are measurements, ``--append`` and ``-z`` zoom levels; ``figwig fw2bw`` writes a file's tracks back as bigWigs with such a table; ``figwig bam2fw`` takes what ``figwig bam2bw`` takes and writes each input file as its own stranded pair of tracks, or with ``--barcode-column N`` a fragments file as one track per cell, ``--cells`` listing the cells to keep with their attributes: the 257.6 million fragments of the 10x PBMC experiment become its 10,246 called cells in 9 s on 8 threads of the benchmarks' server. ``figwig merge`` and ``figwig info`` complete the set. Every command refuses to write over an existing output without ``-f``, writes beside its path and moves the output into place when complete, and prints a message rather than a traceback for an input that is missing, not a BAM or cut short.

	- ``-c/--coverage`` on ``figwig bam2bw`` and ``figwig bam2fw`` counts every aligned base of each read (the CIGAR's M, = and X runs, as pysam's ``get_blocks()`` and deepTools' ``bamCoverage`` count them), or every base of each BED/tsv interval, in place of one end, with ``-ps``/``-ns`` moving a read's first base and its end and ``-r`` dividing by the reads; ``bam2fw -c`` writes the coverage as runs, each track its own group. On the 2.4 GB ATAC-seq BAM and ten more experiments the bigWig holds the same value at every base as ``bamCoverage --binSize 1``, 3 to 8 times faster; the 2.4 GB BAM takes 3.4 s on 8 threads of the benchmarks' server against deepTools' 14.9 s.

	- ``figwig bam2fw`` and ``figwig bam2bw`` check each BAM's header against the sizes before reading: a shared chromosome of another length, or no shared chromosome, is refused by ``bam2fw`` and reported on stderr by ``bam2bw``, which goes on as bam2bw 0.5.1 does; an hg19 BAM against hg38 sizes converted silently before. ``figwig bw2fw -s`` refuses a sizes file that shares no chromosome with a bigWig, where it wrote a file of zeros. An empty track survives the round trip through ``fw2bw`` and ``bw2fw``: ``BigWigReader`` opens a bigWig without a data index, which it refused as unreadable.

Reading
-------

	- The bigWig reader takes a file whose index leaves lie in natural chromosome order (chr1, chr2, ..., chr10), which it refused as unsorted where pyBigWig read it. ``keep_nan=`` on ``BigWigReader.read`` and ``read_bigwig`` reads an interval whose value is NaN as NaN rather than ``missing``.

	- ``engine='auto'``, ``'zlib'`` or ``'isal'`` on ``read`` and ``read_bigwig``: with python-isal 1.8 built on ISA-L 2.31.1 installed (the new ``isal`` extra, which the ``bam2bw`` extra includes), data blocks inflate through ISA-L from the numba kernel without the GIL, 1.3 to 1.5 times faster on the benchmarks' bigWigs on 1 to 8 threads; every engine gives the same values. Thanks @YaoxiangLi!

Writing
-------

	- The kernel that summarizes items into a zoom level holds its open record in locals, so levels summarized on different threads no longer share a cache line, which made the kernel many times slower in some processes. The files written are unchanged. Thanks @YaoxiangLi!

	- With threads, ``BigWigWriter`` plans, encodes and summarizes each batch on threads of its own, so the calling thread only takes the next call's values, and sorted, valid input is confirmed in one compiled pass. The files written are unchanged byte for byte; writing the benchmarks' tracks with libdeflate and no zoom levels on 8 threads takes 1.4 to 1.5 times less. Thanks @YaoxiangLi!

Claude Code skill
-----------------

	- The skill covers figwig files and the converters, routes by task and by symptom, lists every error message in ``references/errors.md``, and ``references/recipes.md`` walks through whole jobs: a training set from many bigWigs or BAMs, genome-wide predictions, a single-cell file, summaries over peaks, a lossless signal round trip and reads as tracks. Re-run ``figwig install-skill --force`` to pick it up.

Tests
-----

	- The test suite runs in a quarter of the time, on several cores with ``uv run pytest -n 8`` (pytest-xdist is in the dev extra), and CI keeps numba's compiled kernels between runs.


Version 0.1.0
=============

Reading
-------

	- Initial release. ``BigWigReader(path).read(chroms, starts, width, out=None, n_jobs=8, missing=0.0)`` reads the per-base values of many windows of one width into a float32 numpy array of shape ``(n, width)``, on up to ``n_jobs`` threads, or one per CPU with ``n_jobs=-1``. ``read_bigwig`` does the same in one call, and given a list of bigWigs reads them all into one array of shape ``(n, len(bigwigs), width)``, with every file's batches on one pool of threads.

	- The values are those pybigtools' ``values(chrom, start, end, missing=missing)`` gives: ``missing``, 0 unless given, where no interval covers a base or an interval's value is NaN, and NaN past the end of a chromosome. A window on a chromosome that the file does not have, which writers leave out when it has no data, is ``missing`` throughout, and a warning names the chromosomes.

	- bedGraph, varStep and fixedStep sections are read, compressed or not, including pyBigWig's fixedStep blocks whose index entries overlap by a few bases. A file or data block that figwig does not read, such as a bigBed, a big-endian bigWig, a corrupt or truncated index, or a block with overlapping intervals, raises a ``ValueError`` that says what it found.

	- A ``BigWigReader`` can be read from several threads at once and pickled, so it can be part of a PyTorch Dataset read by DataLoader workers under any start method.

	- The reader began inside tangermeme's ``extract_loci`` (tangermeme #107).

Writing
-------

	- ``write_bigwig(paths, chrom_sizes, chroms, starts, values, ends=None, missing=0.0)`` writes what ``read_bigwig`` reads: windows on any chromosomes, in any order, with values of shape ``(n, width)`` for one file, or ``(n, len(paths), width)`` for several, channel ``i`` to the ``i``-th file. With ``ends``, it writes intervals and one value for each. Bases and intervals whose value is ``missing`` or NaN are left out, so that reading with the same ``missing`` gives the values back, and bases past the end of a chromosome, which ``read_bigwig`` gives as NaN, are accepted there. ``BigWigWriter(path, chrom_sizes, zooms=10, level=6, engine='auto', n_jobs=8)`` writes the same values a batch at a time with ``write(chroms, starts, values, ends=None, missing=0.0)``, each call after the last. Values are converted and laid out about a million at a time, however many one call holds. Data blocks are compressed on up to ``n_jobs`` threads by zlib's ``compress2()``, or by libdeflate when the ``deflate`` package is installed (the new ``fast`` extra), both called without the GIL, except on Windows, where neither library can be loaded and Python's zlib module compresses the blocks; ``engine='isal'`` uses ISA-L. Zoom levels are built when the writer is closed.

	- Each window, or each 65,536 bases of a wider one, is written as whichever section type takes it in the fewest bytes: fixedStep for runs of bases, varStep for scattered bases, or bedGraph for stretches of one value. Intervals are written as bedGraph, as they are given.

	- Written files are laid out as libBigWig, pyBigWig's writer, lays them out, and a file of intervals, or of single bases as windows of width 1, written with ``missing=numpy.nan``, without zoom levels and with zlib at level 6, is pyBigWig's byte for byte. Where libBigWig writes a wrong value, figwig writes the correct one: the header's maximum when the first value is the largest or no value is positive, the end of the last fixedStep block of each call, which libBigWig puts 6 bases past it, and the sum and sum of squares of the last zoom record of each zoom block, which libBigWig leaves at 0. libBigWig's empty blocks are not written, and zoom levels go on past a level that is no smaller than the one before it, where libBigWig stops.

figwig bam2bw
-------------

	- ``figwig bam2bw``, a command, is bam2bw 0.5.1 with the same arguments, outputs and messages, reading files as the winner of a speed search over bam2bw's code reads them, a BAM file with libdeflate and a numba kernel on the ``-p`` threads and a BED/tsv file with a numba kernel, and writing the counts with ``BigWigWriter``, with libdeflate at level 1. Its bigWigs hold bam2bw's entries, but not its bytes, and ``-z`` writes figwig's zoom levels. ``-p`` is a number of cores: files are read one after another, each on every core, and files read on one thread (SAM, ``--mate_pairs``, remote files, gzipped BED/tsv files that are not BGZF) by a pool of processes alongside them. It needs the new ``bam2bw`` extra. A BAM file's keys, one per counted read end, are counted a group of chromosomes at a time while the file is read and then dropped, so that for a coordinate-sorted BAM the array that holds them is the size of its largest chromosome's rather than the whole file's.

Claude Code skill
-----------------

	- ``figwig install-skill`` installs figwig's Claude Code skill, which teaches a coding agent to read and write bigWigs with figwig and to convert reads with ``figwig bam2bw``: the signatures and shapes, the rules a write follows, the error messages and their causes, and the measured gain from threads. It copies the skill into ``~/.claude/skills/figwig``, or ``-d DIRECTORY/figwig``; ``--symlink`` links to the package's copy instead, and ``--force`` replaces an installed copy, which an upgrade of figwig needs to pick up a changed skill.

Platforms
---------

	- Tested on Linux with Python 3.10 to 3.14, and on macOS and Windows with Python 3.10 and 3.13. On Windows, which has no ``os.pread`` and where neither zlib's library nor libdeflate's functions can be loaded, blocks are read by seeking the file, and decompressed and compressed by Python's zlib module, with the same values. ``figwig bam2bw`` runs on Linux and macOS, since pysam does not support Windows.
