Threads, memory and the first call
==================================

figwig's speed comes from threads that run in parallel: zlib, libdeflate, ISA-L
and figwig's numba kernels all run without Python's GIL. This page says how many
threads to ask for, what memory a call takes, and why a first call is slow. The
measurements are from :doc:`benchmarks`, on a 2x AMD EPYC 9575F;
``benchmarks/compare_readers.py`` and ``benchmarks/compare_writers.py`` in the
repository measure another machine.

How many threads
----------------

``n_jobs`` is the most threads a call uses, 8 by default in Python, and -1 is one
per CPU the process may run on. The commands that read or
write values on threads take ``-p``, 1 by default. No result
depends on it, except a float sum, which can differ in its last bits.

======================================  =============================================
task                                    where the gain ends
======================================  =============================================
a read of 1,000 windows or fewer        2 to 4 threads
a read of 100,000 windows or more       8 to 32 threads
writing a bigWig, libdeflate            8 to 16 threads
writing a bigWig, zlib                  32 threads or more
``bam2bw``, ``bam2fw``                  8 cores; 32 with ``-c`` on a large, sorted,
                                        indexed BAM
``bw2fw``                               8 threads; more are slower from 24 tracks on
``fw2bw``                               32 threads, for many tracks
======================================  =============================================

Threads multiply across processes: 8 DataLoader workers at the default
``n_jobs=8`` start up to 64 threads. Keep the number of processes times ``n_jobs``
within the cores that are free. DataLoader workers already read in parallel, so
each reads its batch on one thread (``n_jobs=1``), as in :doc:`reading`. For many
``bam2bw`` files, run several processes at a low ``-p`` rather than one at a high
``-p``, each with ``OPENBLAS_NUM_THREADS=1``: numpy's OpenBLAS otherwise starts a
thread per CPU when it is imported, which costs several CPU-seconds per process
on a many-core machine.

Reading
-------

A bigWig read sorts its windows, finds the data blocks they overlap in the file's
index, and shares batches of 32 to 256 blocks among the threads. A block that
several windows of a batch share is decompressed once. A read uses more threads
only when its windows span more batches. One ``BigWigReader``, opened once and
warmed up, read random windows of 1,000 bp from the 238 MB ATAC-seq bigWig, given
unsorted, in these times (the median of five):

=================  ==========  ===========  ===========  ============  ============
windows per read   1 thread    2 threads    4 threads    8 threads     32 threads
=================  ==========  ===========  ===========  ============  ============
100                2.4 ms      2.1 ms       2.1 ms       2.1 ms        2.1 ms
1,000              20 ms       13 ms        9.2 ms       10 ms         10 ms
10,000             161 ms      94 ms        56 ms        46 ms         46 ms
100,000            526 ms      287 ms       157 ms       97 ms         64 ms
=================  ==========  ===========  ===========  ============  ============

One wide bigWig window is read on one thread. Read a whole chromosome as many
windows, whose rows can lie in one array:

.. code-block:: python

    import numpy
    from figwig import BigWigReader

    bw = BigWigReader("signal.bw")
    width = 100_000
    starts = numpy.arange(0, bw.chrom_sizes["chr22"], width)
    y = bw.read("chr22", starts, width).reshape(-1)[:bw.chrom_sizes["chr22"]]

A figwig file is read in batches of chunks the same way. A read takes one thread
per 64 chunks it touches, or per 128 KB of them before compression where that
gives more, up to ``n_jobs``, so a batch of 64 windows of count tracks runs on the
calling thread and a read of 8,192 on 8. On six genome-wide count tracks, 8,192
windows took 0.12 s on one thread and 0.019 s on 8, and nothing more was gained
past 8; on three dense conservation tracks they took 0.51, 0.069 and 0.029 s on 1,
8 and 32 threads.

One ``BigWigReader`` or ``FigWigReader`` can be read from several threads at once,
and holds no open file between reads.

Writing
-------

A bigWig writer takes a call's values in batches of about a million items, lays
each batch out as data blocks on one thread and encodes and compresses them on up
to ``n_jobs`` others. Zoom levels are built when the writer is closed, with the
same threads, in another pass over the data.

A ``FigWigWriter`` encodes and compresses tiles on its threads and writes them in
order on a thread of its own. A tile that a call fills only part of waits for the
next call, so calls that cover many whole tiles gain most.

Memory
------

=================================  ==================================================
call                               memory
=================================  ==================================================
a dense read                       the output, ``n * width`` times the bytes of its
                                   dtype, for each file or track, and a few MB per
                                   thread; ``out=`` reuses one array from read to read
a figwig read past 8 GiB           refused unless ``out=`` is given
a ``FigWigReader``                 21 bytes per tile of the genome for each group
                                   read, 4.0 MB for hg38 at the default tile
``sparse=True``                    about 65 bytes per entry; ``sparse="csr"`` 5 to 12
sums in track order                a copy of the output per thread
``BigWigWriter``                   0.5 GB for a track of 15.9 million counts, 0.6 to
                                   1.0 GB with zoom levels, whatever a call's size
``FigWigWriter.write``             0.5 GB and two to three times the call's values:
                                   write a few hundred MB at a time
``FigWigWriter.write_sparse``      about 60 bytes per entry of the call
=================================  ==================================================

:doc:`benchmarks` has the memory of ``bam2bw`` and ``bam2fw``.

The first call
--------------

The first call of each kind in a new environment compiles figwig's numba kernels,
with nothing printed meanwhile. That took 1.1 s for the bigWig reader, 1.8 s for
``figwig bam2bw``, 8 s for a write of a figwig file, 3.6 s for a read in track
order and about 20 s for a dense, sparse or summed read in position order. Kinds
of call share kernels: a process that read and wrote every way compiled for 87 s
in all. numba caches the kernels on disk, and later processes load them in a tenth
of a second. The cache is next to the installed package, or in the user's cache
directory when the package directory cannot be written; ``NUMBA_CACHE_DIR``
chooses another.

Processes that start together on an empty cache each compile the same kernels. So
make one small read of each kind in one process before starting DataLoader
workers or ``pytest -n``, and before timing figwig.

Platforms
---------

figwig runs on little-endian machines under Python 3.10 to 3.14. Its tests run on
Linux under each of those versions, and on macOS and Windows under 3.10 and 3.13.
On Windows neither zlib's library nor libdeflate's functions can be loaded and
Python has no ``os.pread``: blocks go through Python's zlib module and the file is
read under a lock, with the same values and more slowly, ``engine='auto'`` is zlib
for writing, and ``engine='libdeflate'`` raises a ``ValueError``.
