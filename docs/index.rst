figwig
======

Fast, multithreaded readers and writers of bigWig and figwig files, into and out of
numpy.

figwig reads the per-base values of thousands of genomic windows in one call,
straight into a numpy array, from one bigWig or several, and writes bigWigs from
windows, intervals or per-base counts. A :doc:`figwig file <figwig>` (``.fw``) holds
many tracks in one file: signal tracks, single cells, Hi-C matrices or single
molecules, read across any subset of them in one call. The :doc:`commands
<converters>` turn reads, fragments and bigWigs into either. It depends only on numpy
and numba. A bigWig it cannot read with certainty raises a ``ValueError`` that says
what it found, so that a pipeline can fall back to another reader.

==============================================================  ==========================================  ============================================
task                                                            figwig                                      fastest other tool
==============================================================  ==========================================  ============================================
read 167,750 windows of 1,000 bp from an ATAC-seq bigWig        0.103 s on 8 threads                        1.25 s, pybigtools
read 8,192 windows of 2,048 bp from 48 count tracks             0.071 s on 8 threads, from one figwig file  0.19 s from 48 bigWigs, figwig; 4.0 s, zarr
write 15.9 million per-base counts                              0.14 s on 8 threads                         4.20 s, pyBigWig
write 21.2 million intervals with zoom levels                   0.45 s on 8 threads                         5.47 s, pybigtools
convert a 2.4 GB ATAC-seq BAM to two stranded bigWigs           4.65 s and 910 MB at ``-p 2``               58.48 s and 3,039 MB, bam2bw 0.5.1
==============================================================  ==========================================  ============================================

:doc:`benchmarks` has the setup and every comparison. The reading example uses two public ENCODE bigWigs, ENCFF830RWF (238 MB) and
ENCFF989SAK (645 MB), which download from
``https://www.encodeproject.org/files/<accession>/@@download/<accession>.bigWig``.

.. code-block:: python

    import numpy
    from figwig import BigWigReader
    from figwig import read_bigwig

    chroms = numpy.array(["chr1", "chr1", "chr2"])
    starts = numpy.array([1_000_000, 2_500_000, 300_000])

    bw = BigWigReader("ENCFF830RWF.bigWig")
    y = bw.read(chroms, starts, width=1000, n_jobs=8)   # (3, 1000) float32

    y = read_bigwig(["ENCFF830RWF.bigWig", "ENCFF989SAK.bigWig"], chroms,
        starts, width=1000)                              # (3, 2, 1000) float32

.. code-block:: python

    import numpy
    from figwig import BigWigWriter
    from figwig import write_bigwig

    chrom_sizes = {"chr1": 248_956_422, "chr2": 242_193_529}
    chroms = numpy.array(["chr1", "chr1", "chr2"])
    starts = numpy.array([1_000_000, 2_500_000, 300_000])
    y_hat = numpy.random.default_rng(0).random((3, 2, 1000), dtype=numpy.float32)

    write_bigwig(["plus.bw", "minus.bw"], chrom_sizes, chroms, starts, y_hat)

    with BigWigWriter("out.bw", chrom_sizes) as bw:
        bw.write("chr1", [100, 250], [1.5, 2.0], ends=[200, 300])  # intervals
        bw.write("chr1", [1000, 1005], [[3], [1]])                  # single bases
        bw.write("chr2", [5000], y_hat[:1, 0])                      # a window

.. code-block:: python

    import numpy
    from figwig import FigWigReader
    from figwig import FigWigWriter

    chrom_sizes = {"chr1": 248_956_422, "chr2": 242_193_529}
    tracks = [{"name": "atac.+", "strand": "+"}, {"name": "atac.-", "strand": "-"}]
    chroms = numpy.array(["chr2", "chr1", "chr1"])
    starts = numpy.array([300_000, 2_500_000, 1_000_000])
    counts = numpy.random.default_rng(0).poisson(0.1, (3, 2, 2114))

    with FigWigWriter("example.fw", chrom_sizes, tracks, genome="hg38") as fw:
        fw.write(chroms, starts, counts)

    fw = FigWigReader("example.fw")
    y = fw.read(chroms, starts, width=2114, tracks=fw.select(strand="+"))   # (3, 1, 2114) uint8

Installation
============

.. code-block:: bash

    pip install figwig

Or, with `uv <https://docs.astral.sh/uv/>`_:

.. code-block:: bash

    uv add figwig

It needs Python 3.10 or later, numpy 1.23 or later, and numba 0.58 or later. The
extras are installed as ``pip install "figwig[fast,isal]"``:

==========  =================================================================
extra       adds
==========  =================================================================
``fast``    libdeflate, which writes bigWigs several times faster and reads
            figwig files about twice as fast
``isal``    ISA-L, which reads bigWigs 1.3 to 1.6 times faster
``bam2bw``  what ``figwig bam2bw``, ``bam2fw`` and ``fiberbam2fw`` need, and
            the two above; Linux and macOS, since pysam does not support
            Windows
``scipy``   scipy, for ``sparse="csr"`` reads of figwig files
``cuda``    cupy for CUDA 12, for ``device="cuda"``; install ``cupy-cuda13x``
            or ``cupy-cuda11x`` for CUDA 13 or 11
==========  =================================================================

Development install
-------------------

.. code-block:: bash

    git clone https://github.com/jmschrei/figwig.git
    cd figwig
    uv sync --extra dev
    uv run pytest -n 8    # the tests on 8 cores; the first run compiles the kernels

Claude Code skill
=================

figwig ships a `Claude Code <https://claude.com/claude-code>`_ skill that teaches a
coding agent to use it in any project. ``figwig install-skill`` copies it into
``~/.claude/skills/figwig``:

.. code-block:: bash

    figwig install-skill                 # into ~/.claude/skills
    figwig install-skill -d DIRECTORY    # into DIRECTORY/figwig
    figwig install-skill --force         # replace an installed copy

After upgrading figwig, run it with ``--force`` to pick up a changed skill.
``--symlink`` links to the copy inside the installed package instead, so that the
skill follows the package.

.. toctree::
   :maxdepth: 1
   :caption: User guide

   reading
   writing
   figwig
   threads

.. toctree::
   :maxdepth: 1
   :caption: Commands

   bam2bw
   converters

.. toctree::
   :maxdepth: 1
   :caption: API

   api/bigwig
   api/writer
   api/figwig

.. toctree::
   :maxdepth: 1
   :caption: Reference

   benchmarks
   format
   view_index
   whats_new
