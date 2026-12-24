figwig files
============

A figwig file (``.fw``) holds the per-base values of many tracks over one genome:
the strands of an assay, every experiment of a cell type, a model's predictions,
the cells of a single-cell experiment, or the bins of a Hi-C matrix. It is read as
figwig reads bigWigs, many windows in one call, but from any subset of its tracks
at once, into an array of shape ``(windows, tracks, width)`` in the integer type
the values were written in. Each track carries a JSON record of attributes, such
as its assay, biosample and strand, and the file names its reference genome.

A file is written in one of two orders, chosen for how it will be read:

- *Position order*, the default, is for reading windows across many tracks. The
  genome is cut into tiles of 16,384 bases, and the tiles of a *group* of tracks at
  one position are stored as one compressed *chunk*. A chunk without data takes no
  space, and the others take whichever of four layouts is smallest, in the
  narrowest type that holds their values.
- *Track order* is for reading a few of many tracks. Each track's nonzero bases lie
  in blocks per chromosome.

:doc:`format` specifies the layout byte by byte, for writing another reader or
writer. :doc:`converters` describes the commands that make figwig files from
bigWigs, reads and fragments.

The examples on this page read ``k562.fw``, six genome-wide count tracks
converted from bigWigs with ``figwig bw2fw`` and a metadata table: the two
strands of the 5' ends of ENCODE ATAC-seq BAM ENCFF877LRY, the two strands
of PRO-cap ENCFF994CSC and ENCFF253HUA, and the unstranded cut counts of
ATAC-seq ENCFF830RWF and DNase-seq ENCFF989SAK. They take 971 MB as bigWigs and
227 MB as one figwig file.

Reading
-------

.. code-block:: python

    import numpy
    from figwig import FigWigReader

    fw = FigWigReader("k562.fw")
    print(fw.genome, len(fw.chrom_sizes), fw.tile)
    # hg38 195 16384
    print([track["name"] for track in fw.tracks])
    # ['atac.+', 'atac.-', 'procap.+', 'procap.-', 'atac_cuts', 'dnase']

    chroms = numpy.array(["chr1", "chr1", "chr2"])
    starts = numpy.array([1_000_000, 2_500_000, 300_000])
    y = fw.read(chroms, starts, width=2114)
    print(y.shape, y.dtype)
    # (3, 6, 2114) uint16

    y = fw.read(chroms, starts, width=2114, tracks=["atac.+", "atac.-"])
    print(y.shape, y.dtype)
    # (3, 2, 2114) uint16

    y = fw.read(chroms, starts, width=2114, tracks="dnase")
    print(y.shape, y.dtype)
    # (3, 2114) uint16

Coordinates are 0-based and half-open, as in BED files, and the windows may come in
any order and overlap. ``tracks`` is a list of names or indices, in the order the
output's channels take, or one name or index for an output of shape ``(n, width)``.
``read_figwig`` reads from a path or a reader in one call, and ``is_figwig(path)``
says whether a file is a figwig file rather than a bigWig. ``fw.attributes`` is the
file's own attributes, ``fw.order`` its order, and ``fw.written_by`` the version of
figwig that wrote it.

=========================================  ===========================================
base                                       value
=========================================  ===========================================
written                                    its value
never written                              0
past the end of its chromosome             NaN in a float output, 0 in an integer one
on a chromosome the file does not have     raises, or 0 with ``absent="zero"``
=========================================  ===========================================

The output's dtype is the tracks' own when they share one, and otherwise the
narrowest type that holds every one of them exactly: float32 for a uint16 track
read with a float32 one, float64 for a uint32 one. ``dtype=`` asks for another, any
integer type, float16, float32 or float64, with ``cast="round"`` and
``return_counts=True`` as for a bigWig (:doc:`reading`): an integer type that
cannot hold a track's values raises unless ``cast="round"`` caps and rounds them,
and a NaN read into one raises.

A reader reads the file's tables when it is opened and each group's index on the
first read that touches it. It can be read from several threads and pickled to
DataLoader workers, as :doc:`reading` shows for bigWigs, and each worker reads the
index again. A reader raises if the file at its path has been replaced since it was
opened.

Reading onto a GPU
^^^^^^^^^^^^^^^^^^

``device="cuda"`` (or ``"cuda:1"``, or a device index) on ``read``, ``sums`` and
``read_figwig`` gives the output in that GPU's memory, as a ``cupy.ndarray``. It
needs the ``cuda`` extra, which is ``cupy-cuda12x``; install ``cupy-cuda13x`` or
``cupy-cuda11x`` for CUDA 13 or 11. Every framework takes the array without a copy
through DLPack:

.. code-block:: python

    y = fw.read(chroms, starts, 2048, dtype="float32", device="cuda")   # fw as above
    torch.from_dlpack(y)                                 # PyTorch
    jax.dlpack.from_dlpack(y)                            # JAX
    tf.experimental.dlpack.from_dlpack(y.__dlpack__())   # TensorFlow
    y                                                    # CuPy, as it is

The read itself runs on the CPU. Tracks with under 0.2 percent of their bases
nonzero, as single cells have, are moved as entries and scattered on the device;
denser ones are decoded into a pinned host buffer, kept on the reader for the next
read of the same shape, and copied. The array is complete when the call returns.
``out=`` may be a cupy array of the output's shape and dtype.

Without cupy, ``out=`` fills a numpy view of a pinned torch tensor, which saves the
copy into a staging buffer:

.. code-block:: python

    import numpy
    import torch
    from figwig import FigWigReader

    fw = FigWigReader("k562.fw")
    buffer = torch.empty((64, 6, 2114), dtype=torch.int32, pin_memory=True)
    chroms = numpy.full(64, "chr1")
    starts = numpy.arange(1_000_000, 1_064_000, 1000)
    fw.read(chroms, starts, width=2114, out=buffer.numpy(), dtype="int32")
    y = buffer.to("cuda", non_blocking=True).float()

The transfer to the GPU, not the read, is most of the time for a large dense output,
so read as uint8 or uint16 where the tracks allow it and cast on the device. Do not
read into a buffer again until its copy is done (``torch.cuda.synchronize()``).

Selecting tracks by their attributes
------------------------------------

.. code-block:: python

    from figwig import FigWigReader

    fw = FigWigReader("k562.fw")
    print(fw.tracks[0])
    # {'name': 'atac.+', 'dtype': 'uint8', 'assay': 'ATAC-seq', 'biosample': 'K562', 'strand': '+', 'group': 0}
    print(fw.select(assay="ATAC-seq"))
    # [0 1 4]
    print(fw.select(assay="ATAC-seq", biosample="K562"))
    # [0 1]
    y = fw.read("chr1", [1_000_000], width=2114, tracks=fw.select(strand="-"))

``select`` returns the indices of the tracks whose records match every keyword, in
the file's order. It returns an empty array, which ``read`` refuses, when no track
matches, and raises when no track has the key at all. A value read from a metadata
table is a string, so ``select(replicate=1)`` does not match ``"1"``. ``figwig info
k562.fw`` prints the records as a table. ``fw.stats`` is a structured array with
each track's ``sum``, ``nonzero`` bases, ``min`` and ``max``, over its nonzero
bases, which a count model normalizes by:

.. code-block:: python

    print(fw.stats["sum"][fw.select(biosample="K562", assay="ATAC-seq")])
    # [22410840. 22410840.]

A reader of a few tracks
------------------------

.. code-block:: python

    atac = FigWigReader("k562.fw", tracks={"assay": "ATAC-seq"})
    print([track["name"] for track in atac.tracks])
    # ['atac.+', 'atac.-', 'atac_cuts']
    y = atac.read("chr1", [1_000_000], width=2114)
    print(y.shape)
    # (1, 3, 2114)
    y = atac.read("chr1", [1_000_000], width=2114, tracks=[1, 0])
    print([atac.tracks[i]["name"] for i in [1, 0]], y.shape)
    # ['atac.-', 'atac.+'] (1, 2, 2114)

    stranded = FigWigReader("k562.fw", tracks=["procap.+", "procap.-"])

``FigWigReader(path, tracks=...)`` opens a reader that acts as if the file held only
those tracks, given by name or index, or chosen by a dict of attributes as
``select`` takes them. ``tracks``, ``stats`` and ``select`` list them alone, every
method's ``tracks`` argument indexes them, and a read without ``tracks`` reads all
of them. Hand it to code that reads every track of the reader it is given, such as
a data loader.

Sparse reads
------------

A read of thousands of tracks that are mostly zero, such as cells, should not come
back dense: 64 windows of 2,114 bp over 10,000 cells are 1.4 GB of zeros as uint8.
``sparse=True`` returns the nonzero bases as a ``SparseWindows``, and
``sparse="csr"`` as a scipy CSR matrix. Here ``chroms`` and ``starts`` are 64
windows, and ``pbmc_cells.fw`` holds a track per cell:

.. code-block:: python

    cells_fw = FigWigReader("pbmc_cells.fw")
    cells = cells_fw.select(cell_type="CD14 Mono")
    found = cells_fw.read(chroms, starts, width=2114, tracks=cells, sparse=True)
    print(found.shape, len(found.values))
    # (64, 1543, 2114) 9631
    print(found.rows[:3], found.channels[:3], found.offsets[:3], found.values[:3])
    # [0 0 0] [4 4 9] [1207 1208 86] [1 1 2]

    X = cells_fw.read(chroms, starts, width=2114, tracks=cells, sparse="csr")
    print(X.shape, X.nnz)
    # (64, 3261902) 9631

An entry is a window's row, the track's channel, the base's offset in the window
and its value, sorted by row, channel and offset. ``shape`` is the dense array's. In
the matrix a row is a window, and base ``b`` of track ``c`` is column ``c * width +
b``. ``sparse="csr"`` needs the ``scipy`` extra, and is faster than
``found.to_scipy()``, which gives the same matrix, in a third to a twelfth of the memory
(:doc:`benchmarks`).
It takes neither float16 nor ``device=``. A base past the end of its chromosome has
no entry. For a matrix of positions by tracks, use
``scipy.sparse.coo_array((values, (rows * width + offsets, channels)), shape=(n *
width, channels))``.

``read_entries(tracks, chroms)`` gives every nonzero base of some tracks over whole
chromosomes, as a ``SparseEntries`` of chromosome index, position, track index and
value. That is the read a file in track order is laid out for:

.. code-block:: python

    found = fw.read_entries("dnase", "chr21")
    print(found.positions[:3], found.values[:3])

A dense read whose output would pass 8 GiB raises unless ``out`` is given.

Sums per label, per bin and over intervals
------------------------------------------

``labels`` sums the tracks of each label into one channel, which turns cells into
pseudobulks in the read itself. It takes one integer per track read, from 0, with
-1 leaving a track out. ``bins`` sums each window over bins of that many bases, and
must divide ``width``. The two can be given together:

.. code-block:: python

    types = sorted({track["cell_type"] for track in cells_fw.tracks})
    labels = numpy.array([types.index(track["cell_type"]) for track in cells_fw.tracks])
    y = cells_fw.read(chroms, starts, width=2114, labels=labels)
    print(y.shape, y.dtype)
    # (64, 7, 2114) float64

    y = fw.read(chroms, starts, width=196_608, bins=128)
    print(y.shape, y.dtype)
    # (64, 6, 1536) float64
    counts = fw.read(chroms, starts, width=2114, bins=2114)[:, :, 0]   # window totals

``sums`` takes intervals that differ in length, such as peaks, genes or cCREs, and
gives each track's total over each:

.. code-block:: python

    chroms, starts, ends = numpy.loadtxt("peaks.bed", dtype=str, usecols=(0, 1, 2)).T
    starts, ends = starts.astype(int), ends.astype(int)
    totals = fw.sums(chroms, starts, ends, tracks=["atac.+", "atac.-"])
    print(totals.shape, totals.dtype)
    # (172732, 2) float64
    means = totals / (ends - starts)[:, None]

Sums are float64 for integer tracks, since counts pass float32's 2**24 in a few
windows, and float32 for float32 tracks, unless ``dtype`` says otherwise. A sum
that overflows an integer ``dtype`` raises. Bases past the end of a chromosome
count as 0 in ``bins`` and ``sums``.

With ``paired=True``, ``sums`` takes one track per interval and sums interval ``i``
over track ``i`` alone, for tracks that are reads, each summed over its own span.

**Means differ from other tools'.** A sum counts every base of an interval, so a
mean is the sum over the interval's length. pyBigWig's ``stats(type="mean")``,
pybigtools and deepTools average over the bases an interval covers, which a figwig
file cannot tell from 0 unless it was written with ``bw2fw --missing nan``. In such
a file ``nan`` says what a NaN base does to a sum: ``"propagate"``, the default,
makes it NaN, ``"skip"`` leaves the base out, and ``"count"`` counts the bases that
are not NaN. The mean over covered bases is then:

.. code-block:: python

    covered = fw.sums(chroms, starts, ends, nan="skip") / fw.sums(chroms, starts, ends, nan="count")

``read`` takes ``nan`` with ``bins`` the same way.

Tile sums and zoom levels
-------------------------

The file keeps each track's sum over every tile, and ``tile_sums`` gives them
without decoding a chunk, for a genome-wide profile or a total per chromosome:

.. code-block:: python

    sums = fw.tile_sums()                          # (6, tiles over the genome) float32
    chr1 = fw.tile_sums("atac.+", "chr1")          # (15196,) at 16,384 bases per tile
    per_mb = chr1[:15168].reshape(-1, 64).sum(-1)  # 1 Mb bins

Tile ``k`` of a chromosome holds bases ``[k * tile, (k + 1) * tile)``, and a
chromosome of length ``L`` has ``ceil(L / tile)`` tiles. NaN bases are left out of
the sums. A group keeps its sums while they take at most 256 MiB, about 350 tracks
on hg38 at the default tile, so a group of thousands of cells keeps none, and
``tile_sums`` raises.

A file written with ``zooms=k``, or ``-z`` on the commands, also keeps ``k`` coarser
levels, which ``tile_sums(level=j)`` returns: level ``j`` is the sum over bins of
``4**j`` tiles, in float64. ``fw.zooms`` lists the levels' tiles per bin. They cost
a few hundred kilobytes per level for six tracks, and none is written by default.

.. _regional-summaries:

Regional summaries
^^^^^^^^^^^^^^^^^^

A level's sums are one compressed stream, so reading one chromosome's inflates the
whole genome's. ``summary_index=True`` on ``FigWigWriter`` or ``write_figwig``, or
``--summary-index`` on ``bw2fw``, ``bam2fw``, ``reorder`` and ``merge``, writes an
index with which a reader inflates only the parts it needs:

.. code-block:: python

    with FigWigWriter("tracks.fw", chrom_sizes, tracks, tile=1024,
            zooms=4, summary_index=True) as writer:
        writer.write("chr1", [0], values)

    reader = FigWigReader("tracks.fw")               # a reader needs no flag
    chr1 = reader.tile_sums(chroms="chr1", level=1)

``tile_sums`` of some chromosomes, and ``sums`` of integer tracks, get faster, by
more the smaller the part of the genome; ``tile_sums`` of the whole genome gets
slower, and raw reads do not change (:doc:`benchmarks`). The values are the same.
The index adds a few percent to the file. A level too small to gain from it gets
none, and so does a file with a group that keeps no sums. It cannot be written with
``append=True``, and an append to an indexed file drops the index; ``figwig reorder
--order positions --summary-index``, or the order the file has, writes it again.

Writing
-------

.. code-block:: python

    import numpy
    from figwig import FigWigWriter
    from figwig import read_figwig

    chrom_sizes = {"chr1": 248_956_422, "chr2": 242_193_529}
    tracks = [
        {"name": "atac.+", "assay": "ATAC-seq", "strand": "+"},
        {"name": "atac.-", "assay": "ATAC-seq", "strand": "-"},
    ]
    counts = numpy.random.default_rng(0).poisson(0.1, (3, 2, 2114))
    chroms = numpy.array(["chr2", "chr1", "chr1"])
    starts = numpy.array([300_000, 2_500_000, 1_000_000])

    with FigWigWriter("example.fw", chrom_sizes, tracks, genome="hg38") as fw:
        fw.write(chroms, starts, counts)

    y = read_figwig("example.fw", chroms, starts, width=2114)
    print(y.dtype, numpy.array_equal(y, counts))
    # uint8 True

``write`` takes windows as ``read`` gives them, ``(n, tracks, width)``, or intervals
with ``ends``, ``(n, tracks)``. ``write_figwig`` writes one call's worth to a new
file. The rules are:

- A call covers whole groups of tracks. ``tracks=`` names them when it does not
  cover every track.
- Items may come in any order within a call but must not overlap. Within a group, a
  call's items come after earlier calls' on the same chromosome, and a group cannot
  return to a chromosome it has left.
- A window may run past the end of its chromosome only where its values are NaN
  or 0.
- Values are finite or NaN, and -0.0 is 0. ENCODE's signal p-value bigWigs can hold
  infinite values; clip them first.

A call refused by these rules writes nothing, and a write that fails partway closes
the writer and saves nothing. The file is written beside its path and moved there
when the writer closes, so a reader of that path never sees part of a file. The
chunks depend on the values and on which calls wrote which groups, not on the
number of threads; a float track's ``sum`` in ``stats`` can differ in its last bits
with either.

Tracks and their dtypes
^^^^^^^^^^^^^^^^^^^^^^^

``tracks`` are names, or dicts with a ``name``, an optional ``dtype`` and any
JSON-serializable attributes; ``group`` is set by the writer, and NaN is not JSON.
``genome`` is a name or a URL, and ``attributes`` a dict for the whole file.

A track's ``dtype`` is what ``read`` returns it as. Given, it is checked against
every value written. Left out, it is set when the writer closes to the narrowest
type that holds the track's values: an integer type, float32 where a value is not
an integer, or float64 where its integers fit neither int32 nor uint32. Each chunk is stored as
narrowly as its own values allow either way, so declaring ``uint32`` costs nothing
on disk. A track that is not float64 rounds its fractions to float32, so a value
below about 1e-45 becomes 0. Declare a track
``float64`` if it mixes fractions with integers above 2**24, or holds values beyond
float32's range.

Tiles, groups and levels
^^^^^^^^^^^^^^^^^^^^^^^^

A read of any track in a group decodes the whole group's chunk, and a chunk's
element type is chosen for the whole group. Group the tracks that are read
together, and of one kind: a count track grouped with a conservation track is
stored and decoded as floats. ``groups`` is a number of consecutive tracks, or a
list of lists of names.

====================================  ================================================
tracks                                layout
====================================  ================================================
count tracks                          the defaults, a tile of 16,384 and groups of 8,
                                      or one group of every track
dense float signal in short windows   ``tile=1024, groups=1``: 1.4 to 1.7 times faster
                                      than the defaults, for a file 29% larger
cells                                 one group of every cell
reads, one track per read             groups of about 1,000 consecutive reads
a few tracks over whole chromosomes   ``order="tracks"``
====================================  ================================================

``level`` is the compression level, 6 by default in position order; it barely
changes the size or the reads. ``level=0`` stores every chunk uncompressed, which
reads fastest: the six count tracks are 412 MB at level 0. Chunks are compressed and
inflated with libdeflate when the ``deflate`` package is installed (the ``fast``
extra), which reads about twice as fast as zlib.

Writing nonzero bases
^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from figwig import FigWigWriter

    tracks = [{"name": barcode, "dtype": "uint8", "cell_type": cell_type}
        for barcode, cell_type in zip(barcodes, cell_types)]
    with FigWigWriter("pbmc_cells.fw", chrom_sizes, tracks, genome="hg38",
            groups=len(tracks), level=0) as fw:
        for chrom in chrom_sizes:                    # cut sites of every cell
            fw.write_sparse(chrom, positions[chrom], cells[chrom], counts[chrom])

    with FigWigWriter("pbmc_by_cell.fw", chrom_sizes, tracks, genome="hg38",
            order="tracks") as fw:
        for chrom in chrom_sizes:
            fw.write_sparse(chrom, positions[chrom], cells[chrom], counts[chrom])

``write_sparse`` takes entries, one nonzero base each: a chromosome, a position, a
track and a value. That is the form of fragment files, of a sparse matrix's
triplets and of what ``read`` gives with ``sparse=True``. ``figwig bam2fw
--barcode-column`` writes a file of cells from a fragments file without this code.

No two entries may name one base of one track, so sum duplicates first. Entries
come after a group's earlier items on a chromosome, and in position order the
windows and entries of one tile must come in one call. A call takes about 60 bytes
of memory per entry besides the arrays given, so write a chromosome at a time.

``order="tracks"`` (or ``"csr"``) stores each track's nonzero bases in blocks,
uncompressed unless ``level`` is given. Both orders take the same calls and return
the same arrays, and ``figwig reorder`` rewrites a file in the other.

Adding tracks to a file
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    with FigWigWriter("k562.fw", None, [{"name": "h3k27ac", "assay": "ChIP-seq"}],
            append=True) as fw:
        for chrom, starts, values in batches:
            fw.write(chrom, starts, values)

    with FigWigWriter("all.fw", chrom_sizes, None, tile=16384) as fw:
        fw.add_file("k562.fw")
        fw.add_file("hepg2.fw")

``append=True`` adds tracks to the file at the path, in place, in new groups after
its own. The new chunks go after the file's end and the header is written last, so
until the writer closes the file reads as it did, and a writer that fails or is
killed leaves it readable. The file's chromosomes, tile, level and order are kept,
and ``attributes`` adds to the file's. A second writer appending at the same time is
refused (on Windows, which has no such lock, do not start one), and a reader already
open must be opened again once the append closes. Each append writes the tables and
the whole index again and leaves the old ones behind as unused bytes, so add many
tracks in one append rather than one at a time; ``figwig merge`` of the file into a
new path drops the unused bytes.

``add_file`` copies every track of another file with the same chromosomes, tile,
level and order, without decoding it. ``write`` cannot write to tracks that came
from a file, and ``write_sparse`` adds entries to them only in tiles their group
does not hold, or in track order after each track's last base. It does not carry over
that file's zoom levels or summary index: the new file has the writer's own ``zooms``
(0 by default) and ``summary_index``. ``figwig merge`` keeps the first file's, and
``figwig reorder`` the file's.

Checksums
^^^^^^^^^

The tables and indexes are checked against their CRC-32 when they are read, and
compressed chunks against their zlib checksum. ``FigWigReader(path, verify=True)``
also checks each chunk against its own CRC-32, for uncompressed files and for the
rare damage that zlib's checksum misses. ``sums`` then reads every chunk under its
intervals, where it otherwise takes whole tiles from the tile sums.

.. _reads-cells-channels:

Reads, cells and channels as tracks
-----------------------------------

A dimension that is not a track in the bigWig sense is stored as tracks whose
attributes name it: a Fiber-seq experiment is a track per read and channel,
``{"name": "r17.m6a", "read": "r17", "channel": "m6a", "strand": "+"}``.
``select(channel="m6a")`` or ``select(read="r17")`` picks a slice, and ``read(...,
channels="channel", items="read")`` arranges the tracks into (windows, reads,
channels, width), with items and channels in the order of their first appearance.
Each item needs every channel once. ``bins`` and ``sums`` arrange the same way.
``figwig fiberbam2fw`` writes a Fiber-seq BAM in this layout (:doc:`converters`).

Group the tracks by channel over runs of consecutive reads, sorted by start, about
a thousand to a group, so that a window decodes only the groups whose reads overlap
it. A chunk holds fewer than 2**29 values, tracks times tile, which rules out one
group of every read, and a group per read costs a planning step per group on every
read. A read may also be its own "chromosome", of its length, with one track per
channel and its genome coordinates in the file's attributes.

Limits
------

- A figwig file has no "no data": a base that was not written and a base written as
  0 are the same. ``bw2fw --missing nan`` keeps them apart, as a float32 track.
- Values are at most float64. There are no string or categorical tracks.
- The reader does not read over HTTP. A viewer that does can use the :doc:`view
  index <view_index>`. For a genome browser that reads bigWigs, use ``figwig fw2bw
  -z 10``.
- For one track of sparse, low-depth counts a figwig file can be larger than the
  bigWig figwig writes. It is smaller for dense floats, deep counts and coverage,
  and for many tracks in one file.
- A file of thousands of groups, all read at once, holds an index for each, 4.0 MB
  for hg38 at the default tile. Use larger groups, or track order.

The header names the format's version, 1, whose layout is frozen. A later figwig
reads every file an earlier one wrote, and a reader refuses a file of a later
version with a message that says so.
