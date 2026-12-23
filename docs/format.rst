The figwig file format, version 1
=================================

This page is the specification of the figwig file: every byte of a
version 1 file, what a reader must check, and what a writer must produce.
:doc:`figwig` says what the format is for and how to use it from Python;
this page is for writing another reader or writer, or for checking this
one. Two artifacts accompany it in the repository and are tested against
the files the package writes: ``tests/format_reference.py``, a reader
written from this page alone with numpy and zlib, whose every table,
record and value ``tests/test_format.py`` compares with the package's; and
``docs/figwig.ksy``, a `Kaitai Struct <https://kaitai.io>`_ definition of
the same layout, from which parsers in other languages can be compiled,
whose compiled Python parser ``tests/test_kaitai.py`` runs over the same
files.

An optional regional summary index (header ``optional`` bit 1, described in
"The regional summary index" below, with usage in :ref:`regional
summaries <regional-summaries>`)
lets a reader decode the summaries of a region without inflating a whole
level. It is an addition of the kind the next paragraph describes: version 1
readers ignore it and read the file as they read any other. An optional view index
(bit 2 when it is inside the file, "The view index" below, written by :ref:`figwig view-index
<figwig-view-index>`) is another, for viewers that read one region at a time over
a network.

**Stability.** Version 1 is frozen: the layout on this page does not
change. A file that needs another layout carries another ``version`` in
its header, and a reader of version 1 refuses it. An addition that a
version 1 reader can ignore is announced by a bit of the header's
``optional`` field, and one it must know by a bit of ``required``, which a
reader refuses when it does not know the bit. No ``required`` bit is
defined, and three ``optional`` bits are.

The words *must* and *may* below are requirements on readers and writers;
*the writer* means the one in this package, whose choices among the
layouts the format allows are described where they matter, so that a file
can be rebuilt byte for byte.

Conventions
-----------

Every integer and float is little-endian. ``u1``, ``u2``, ``u4`` and
``u8`` are unsigned integers of that many bytes, ``i1``, ``i2`` and ``i4``
two's-complement signed ones, ``f4`` and ``f8`` IEEE 754 binary32 and
binary64. An *offset* counts bytes from the start of the file. *Padding to
n bytes* appends zero bytes until the length is a multiple of n; padding
bytes are zero when written and are ignored when read.

A *varint* is an unsigned integer in LEB128: seven bits per byte, the
least significant seven first, with the high bit of every byte set except
the last. The format uses varints only for offsets within a tile and
differences between them, which are below 2**16, so a varint takes at most
three bytes, and a reader may refuse a longer one.

A *CRC-32* is the cyclic redundancy check of gzip, PNG and
``zlib.crc32``: polynomial 0xEDB88320 in reflected form, initial value
0xFFFFFFFF, final complement. A *zlib stream* is RFC 1950: a two-byte
header, RFC 1951 DEFLATE data at any compression level, and the Adler-32
of the uncompressed bytes, which a reader checks by inflating to the end
of the stream. A stream with bytes after its end is invalid.

Multi-byte values inside a chunk are aligned to 4 bytes at most: a sparse
or matrix chunk's values follow padding to 4, so an ``f8`` or ``u8``
there may lie on an address that is not a multiple of 8, and a reader in
a language that cares must copy or use unaligned loads. A dense chunk's
values start at the chunk's first byte.

A *tile* is ``tile`` consecutive bases of one chromosome, where ``tile``
is the header's, a power of two from 16 to 65,536. Chromosome *c* of
length *L* has ``ceil(L / tile)`` tiles, and the last one extends past
the chromosome's end; every base past the end holds 0. Tiles are numbered
over the genome: tile 0 is the first tile of the first chromosome of the
chromosome table, and the first tile of chromosome *c* is the number of
tiles of the chromosomes before it. A genome has at most 2**26 tiles.

Layout
------

A file is, in this order:

1. the 128-byte header;
2. the data region: chunks, in position order, or blocks, in track order,
   in any order and with any unused bytes between them, from offset 128 to
   the chromosome table; when the file has a regional summary index, the
   writer places its structures after the last chunk or block, ending at the
   chromosome table; when it has a view index, the index's head lies at 128,
   before the chunks;
3. the chromosome table, at ``chroms``;
4. the statistics table, at ``tracks``;
5. the metadata, at ``metadata``, of ``metadata_length`` bytes;
6. the index, at ``index``: a directory of one offset per group, then one
   record per group, back to back, ending at ``length``.

Bytes at or after ``length`` are not part of the file and are ignored. The
four tables lie in the order above, each starting where the one before
ends as the writer lays them out, and ``tables_crc`` covers the bytes from
``chroms`` to the end of the directory, so a reader checks all four before
it reads any of them.

Every structure below is found through an offset in the header or the
index, or, for the regional summary index, in the metadata, or, for the
view index, in its head at offset 128, never by
scanning, and the data region may hold bytes nothing
points to (see "Appending and merging"). A reader must not assume that
the chunks are contiguous, that they are in tile order in the file, that
a chunk starts on any alignment, or that the data region ends where the
chromosome table starts.

The header
----------

.. list-table::
   :header-rows: 1
   :widths: 6 20 6 68

   * - offset
     - field
     - type
     - meaning
   * - 0
     - ``magic``
     - u4
     - the bytes ``FIGW``, which read as 0x57474946
   * - 4
     - ``version``
     - u2
     - 1
   * - 6
     - ``flags``
     - u2
     - bit 0 set for track order, clear for position order; every other bit is unknown in version 1 and a reader must refuse a file with one set
   * - 8
     - ``tile``
     - u4
     - bases per tile, a power of two from 16 to 65,536
   * - 12
     - ``codec``
     - u2
     - 0: every chunk and block is stored as its bytes; 1: each is a zlib stream unless its kind byte says it is stored
   * - 14
     - ``level``
     - u2
     - the compression level the chunks were written at, 0 with codec 0; it does not affect reading, and the writer only appends to or merges files of equal level
   * - 16
     - ``n_chroms``
     - u4
     - entries of the chromosome table, at least 1
   * - 20
     - ``n_tracks``
     - u4
     - tracks, at least 1
   * - 24
     - ``n_groups``
     - u4
     - groups, at least 1, and equal to ``n_tracks`` in track order
   * - 28
     - ``tables_crc``
     - u4
     - CRC-32 of the bytes from ``chroms`` to ``index + 8 * n_groups``
   * - 32
     - ``chroms``
     - u8
     - offset of the chromosome table
   * - 40
     - ``tracks``
     - u8
     - offset of the statistics table, which has one record per track
   * - 48
     - ``index``
     - u8
     - offset of the index
   * - 56
     - ``data``
     - u8
     - 128, where the data region starts
   * - 64
     - ``metadata``
     - u8
     - offset of the metadata
   * - 72
     - ``metadata_length``
     - u8
     - bytes of the metadata
   * - 80
     - ``zooms``
     - u8
     - 0, reserved; the zoom levels lie in the index records
   * - 88
     - ``length``
     - u8
     - the bytes of the file the format uses, from 128 to the file's size
   * - 96
     - ``required``
     - u4
     - feature bits a reader must know; none is defined, so a reader must refuse a file with any bit set
   * - 100
     - ``optional``
     - u4
     - feature bits a reader may ignore; bit 0 says each index record ends with a zoom section, and the writer sets it in every file; bit 1 says the file has a regional summary index, found through the metadata ("The regional summary index"); bit 2 says it has a view index inside it, right after the header ("The view index"); a reader that does not know the bit, or any other, ignores it
   * - 104
     - ``header_crc``
     - u4
     - CRC-32 of these 128 bytes with this field as 0
   * - 108
     - padding
     - 20 bytes
     - 0

A reader checks, in this order: the magic; ``header_crc``; ``version``;
``required``; ``flags``; ``tile``; ``codec``; that ``length`` is at least
128 and at most the file's size; that ``128 <= chroms <= tracks <=
metadata <= index <= length``; that the three counts are nonzero and
``index + 8 * n_groups <= length``; then ``tables_crc``. Only then does it
read the tables.

The chromosome table
--------------------

``n_chroms`` entries, back to back, each: ``len`` (u2), the chromosome's
name in UTF-8 of ``len`` bytes, and its length in bases (u8). Names are
non-empty and distinct; a length is from 1 to 2**32 - 1. The entry's place
in the table is the chromosome's *id*, which the index uses, and the order
of the table is the file's chromosome order, which fixes the tile
numbering. The table ends at ``tracks``.

The statistics table
--------------------

``n_tracks`` records of 32 bytes, one per track in track order:

.. list-table::
   :header-rows: 1
   :widths: 14 6 80

   * - field
     - type
     - meaning
   * - ``sum``
     - f8
     - the sum of the track's values over every base that is not NaN
   * - ``nonzero``
     - u8
     - the bases whose value is neither 0 nor NaN
   * - ``min``
     - f8
     - the smallest value over the bases whose value is neither 0 nor NaN
   * - ``max``
     - f8
     - the largest, likewise

A track with no nonzero base has ``min`` and ``max`` 0, and a track whose
every nonzero value is positive has a positive ``min``: the 0 of a base
without a value, which the format cannot tell from a written 0, is no part
of either. The writer
accumulates ``sum`` with Neumaier's compensated summation, so its last
bits may differ between writers, and between writes of the same values in
different calls; a reader must not use it as an identity. The table ends
at ``metadata``.

The metadata
------------

``metadata_length`` bytes of UTF-8 encoding one JSON object. The format
defines five keys, and one more for the regional summary index below; a
writer that appends to a file keeps every other key of the file's metadata
as it was, so other software may add its own.

.. list-table::
   :header-rows: 1
   :widths: 14 86

   * - key
     - value
   * - ``tracks``
     - a list of ``n_tracks`` objects in track order, each with ``name``, a non-empty string distinct among the tracks; ``dtype``, one of ``uint8``, ``uint16``, ``uint32``, ``int8``, ``int16``, ``int32``, ``float32``, ``float64``; ``group``, an integer from 0 to ``n_groups - 1``; and any other keys, the track's attributes
   * - ``attributes``
     - an object, the file's attributes
   * - ``genome``
     - a string naming the reference genome, or ``null``
   * - ``order``
     - ``"positions"`` or ``"tracks"``; informational, since the header's ``flags`` decide
   * - ``figwig``
     - a string, the version of the package that wrote the file; informational
   * - ``org.figwig.summary-restarts``
     - optional: the locator of the regional summary index, an object of ``version`` (2), ``offset`` (the root's) and ``length`` (256); present only in a file with a regional summary index, and kept by an append, which clears ``optional`` bit 1

The ``group`` keys define the groups: group *g* holds the tracks whose
``group`` is *g*, in track order, and that order is the order of a group's
tracks within its chunks (a track's *slot*). Every group holds at least
one track; in track order every group holds exactly one, and the writer
numbers them so that track *t* is group *t*. A reader refuses a metadata
that is not an object, whose ``attributes`` is not an object, or whose
``tracks`` does not describe ``n_tracks`` tracks as above.

A track's ``dtype`` is the type a reader presents its values in, and
every value stored for the track is exactly representable in it: an
integer type holds no fraction and no NaN, ``float32`` holds binary32
values. The element type of a chunk (below) is the storage type of one
tile for every track of the group, chosen per tile, and may be narrower
or wider than a track's ``dtype``: a ``uint8`` track's tile may lie in a
``u1`` chunk, in an ``f8`` chunk when a ``float64`` track of the group has
a value in the tile, or in a *one* chunk; the values are the same in any.

The writer serializes the object with Python's ``json.dumps(document,
allow_nan=False)``: keys in insertion order, the five keys above after any
carried over (the locator among them), in the order ``figwig``, ``genome``, ``attributes``,
``order``, ``tracks``; a track's record in the order its keys were given,
with ``dtype`` and ``group`` added at the end when they were not;
separators ``", "`` and ``": "``; non-ASCII characters as ``\uXXXX``
escapes; no NaN or infinity, which are not JSON. Any serialization of the
same object is a valid file; that one makes a rebuild byte-identical.

The index
---------

The index starts with the *directory*: ``n_groups`` offsets (u8), the
offset of each group's record. The records follow the directory back to
back, in group order, and the last ends at ``length``, but a reader finds
each record through the directory, which ``tables_crc`` covers. A record
holds the group's chunks or blocks, then its summary, then, when the
header's ``optional`` bit 0 is set, its zoom section.

A position-order record
~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 10 72

   * - field
     - type
     - meaning
   * - ``n_runs``
     - u4
     - the runs that follow
   * - ``crc``
     - u4
     - CRC-32 of the bytes from the first run to the end of the live stream: the runs, ``n_live``, ``n_bytes`` and the stream
   * - runs
     - 32 bytes each
     - ``first`` (u8), ``last`` (u8), ``offset`` (u8), ``bytes`` (u8): the chunks of the live tiles ``first`` to ``last`` lie back to back in the file from ``offset`` for ``bytes`` bytes
   * - ``n_live``
     - u4
     - the live tiles: the tiles that hold a chunk
   * - ``n_bytes``
     - u4
     - bytes of the zlib stream that follows
   * - live stream
     - ``n_bytes``
     - a zlib stream inflating to ``17 * n_live`` bytes: five arrays, one after another, each with one entry per live tile: ``tile`` (u4), ``kind`` (u1), ``size`` (u4), ``raw`` (u4), ``crc`` (u4)

The live tiles are listed in ascending tile number, each at most once,
and every tile number is below the genome's tile count. A tile that is not
listed holds only zeros in every track of the group. For a listed tile,
``kind`` is its chunk's kind byte (below), whose kind is never 0; ``size``
the chunk's bytes in the file; ``raw`` its bytes once decoded, a multiple
of 8; and ``crc`` the CRC-32 of its ``size`` bytes as they lie in the
file. ``size`` and ``raw`` are nonzero, equal when the codec is 0 or the
kind byte's stored bit is set; ``raw`` is at most ``8 * tracks * tile +
16 * tracks + 64`` for a group of ``tracks`` tracks, the largest a chunk
of the group can be, and ``size`` at most that plus 64.

A run covers the tiles ``first`` to ``last`` inclusive: its chunks are
those of the live tiles in that range, in tile order, each starting where
the one before ends, so the offset of a live tile's chunk is its run's
``offset`` plus the ``size`` of the run's earlier live tiles, and a run's
``bytes`` is the sum of its chunks' sizes. Runs do not overlap in tile
range or in the file, and every live tile lies in exactly one run; a run
may cover tiles that are not live, which take no bytes. The writer makes a
new run each time a group's chunks stop being contiguous in the file,
which happens when another group's chunks are written in between, so a
group written in one stretch has one run.

To find the chunk of tile *T* of a group, then: search the live tiles for
*T* (they are sorted); if it is absent the tile is zeros; otherwise, with
*k* its index among the live tiles, find the run with ``first <= T <=
last``, let *k0* be the index of the first live tile at or above the run's
``first``, and the chunk lies at ``offset + sum(size[k0:k])`` for
``size[k]`` bytes. A reader that reads many tiles computes every live
tile's offset once by walking the runs in turn, as the package's does.

A track-order record
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 10 72

   * - field
     - type
     - meaning
   * - ``n_blocks``
     - u4
     - the block records that follow
   * - ``crc``
     - u4
     - CRC-32 of the block records' bytes
   * - block records
     - 40 bytes each
     - ``chrom`` (u4, a chromosome id), ``first`` and ``last`` (u4, the positions of the block's first and last entry on the chromosome), ``n`` (u4, entries, from 1 to 65,536), ``offset`` (u8), ``size`` (u4, bytes in the file), ``raw`` (u4, bytes once decoded, a multiple of 8), ``kind`` (u4, the kind byte, below 256), ``crc`` (u4, CRC-32 of the ``size`` bytes in the file)

The records are sorted by chromosome id then ``first``, and on one
chromosome each block's ``first`` is past the one before's ``last``, so a
track's entries on a chromosome ascend across its blocks. ``last`` is below
the chromosome's length. A block's kind byte has kind 1 and an element
code; its stored bit is never set, so in a codec 1 file every block is a
zlib stream, even one that compression made larger, and in a codec 0 file
``size`` equals ``raw``. ``raw`` is at most ``12 * n + 64``.

The summary
~~~~~~~~~~~

Either record continues with the group's summary: ``n_sum`` (u4),
``n_sum_bytes`` (u4), ``crc`` (u4, the CRC-32 of the stream's
``n_sum_bytes`` bytes), and a zlib stream of ``n_sum_bytes`` bytes inflating
to ``n_sum * (4 + 4 * tracks)`` bytes: the numbers of ``n_sum`` tiles (u4
each, ascending, all below the genome's tile count), then for each of those
tiles in turn the sum of each of the group's tracks over the tile (f4,
``tracks`` of them per tile). A tile's sum of a track is the sum of the
track's values over the tile's bases that are not NaN, rounded to f4; the
listed tiles are those where at least one track's sum is not 0. The
writer adds a tile's values in binary64 in base order and rounds once,
or, for a tile written in several calls, adds the calls' f4 sums in
binary64 and rounds again; another writer's sums may differ in the last
bit, and a reader must not expect to reproduce them. The writer keeps a
group's summary while the group's ``tracks * n_tiles * 4`` is at most 2**28
bytes, and otherwise writes ``n_sum`` 0, ``n_sum_bytes`` 0 and ``crc`` 0
for the group, which a reader must accept as "no summary", so that one file
may hold groups of both kinds; figwig 0.2.0 and earlier applied the bound
to the file's ``n_tracks``, and kept no summary at all past it. A group with a summary
and no listed tile has ``n_sum`` 0 and a zlib stream of no bytes (8 bytes
long, with its CRC-32).

The zoom section
~~~~~~~~~~~~~~~~

When the header's ``optional`` bit 0 is set, which the writer always sets,
the summary is followed by ``n_zooms`` (u4, at most 12) and ``n_zooms``
levels, level *k* counted from 1:

.. list-table::
   :header-rows: 1
   :widths: 18 10 72

   * - field
     - type
     - meaning
   * - ``factor``
     - u4
     - ``4 ** k``, tiles per bin
   * - ``n``
     - u4
     - bins listed
   * - ``n_bytes``
     - u4
     - bytes of the stream
   * - ``crc``
     - u4
     - CRC-32 of the stream's ``n_bytes`` bytes
   * - stream
     - ``n_bytes``
     - a zlib stream inflating to ``n * (4 + 8 * tracks)`` bytes: ``n`` bin numbers (u4, ascending), then each bin's sum per track of the group (f8)

Bins are numbered over the genome as tiles are: a chromosome of *t* tiles
has ``ceil(t / factor)`` bins, each of ``factor`` consecutive tiles of that
chromosome, so no bin crosses a chromosome, and a chromosome's bins follow
the bins of the chromosomes before it. With chromosomes of 5 and 2 tiles,
level 1 (``factor`` 4) has bins 0 and 1 for tiles 0-3 and 4 of the first
chromosome and bin 2 for tiles 5-6 of the second; level 2 (``factor`` 16)
has bins 0 and 1. A bin's sum of a track is the sum of the f4 tile sums
of the summary over the bin's tiles, in f8; the listed bins are those that
hold a listed tile. A file written without zoom levels has ``n_zooms`` 0,
and a group without a summary has no levels either.

.. _regional-summary-index:

The regional summary index
~~~~~~~~~~~~~~~~~~~~~~~~~~

A group's summary and each of its zoom levels are one zlib stream, which a
reader cannot enter in the middle. The regional summary index lets a writer
restart the compressor inside those streams and record where, so that a
reader that wants the bins of one region inflates only the pieces that hold
them. It is optional, for readers and for writers: the streams below stay
the streams of "The summary" and "The zoom section", inflating to the same
bytes, though not compressed to the same bytes: a restarted stream is longer,
and the record holds its length and CRC-32 as it does those of any stream. A
reader that ignores the index reads them whole as before. The format version
stays 1; the index is
announced by ``optional`` bit 1 of the header and found through the
``org.figwig.summary-restarts`` key of the metadata, whose value is the
object ``{"version": 2, "offset": ROOT, "length": 256}``. The extension has
its own version, 2 here, so that it can change without a new format
version.

A reader finds the index only when ``optional`` bit 1 is set and the key is
present. It uses the ordinary streams for a locator without the bit, for one
that is not an object or has a ``version`` it does not know, and for an index
that is *stale*, whose root
holds a copy of the header that differs from the file's header (an append
changes the header and clears the bit, and a writer that left the bit set
would still be caught by the copy). For a locator it does know whose
structures fail a check below, the reader refuses the file as corrupt, since
the file claims an index that it cannot trust.

All integers are little-endian. Offsets are absolute u8 byte offsets, except
a fragment's, which is a u4 offset from the first byte of its zlib stream.
The root, the group directory, the level catalogs and the descriptor pages
lie in the data region, from ``ROOT`` (at least 128) to ``chroms``, do not
overlap one another, and are not reached through a group's record: records
stay back to back through ``length`` as "The index" says.

**The root** is 256 bytes at ``ROOT``:

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - offset
     - field
     - meaning
   * - 0
     - magic
     - the 8 bytes ``FWRSUM1`` and a zero byte
   * - 8
     - ``version``, ``len_root``
     - u2 each: 2 and 256
   * - 12
     - ``crc``
     - u4, the CRC-32 of the 256 bytes with this field as 0
   * - 16
     - ``directory_offset``
     - u8, ``ROOT + 256``
   * - 24
     - ``n_groups``
     - u4, the header's
   * - 28
     - ``descriptors_per_page``
     - u4, 102
   * - 32
     - ``window_target``
     - u4, 32768
   * - 36
     - reserved
     - 28 bytes, zero
   * - 64
     - ``header_snapshot``
     - the 128 bytes of the file's final header
   * - 192
     - reserved
     - 64 bytes, zero

**The group directory** is ``n_groups`` locators of 32 bytes from
``directory_offset``; group *g*'s is at ``directory_offset + 32 * g``:
``levels_offset`` (u8, the offset of its catalog), ``n_levels`` (u4, from 1 to
13: the summary, then
the group's zoom levels in order, so more than 1 only when ``optional`` bit
0 is set), ``levels_crc`` (u4, the CRC-32 of the catalog), ``group`` and
``n_tracks`` (u4 each, equal to the group's number and track count in the
metadata), ``crc`` (u4, the CRC-32 of the 32 bytes with this field as 0)
and ``reserved`` (u4, zero). A reader checks a locator's CRC-32 before it follows
``levels_offset``.

**A level catalog** is ``n_levels`` entries of 32 bytes: ``source_offset`` (u8),
``index_offset`` (u8), ``source_rows``, ``source_bytes`` and ``source_crc`` (u4
each) and ``window_bins`` (u4). The entry's position is the level: 0 is the
summary, with f4 sums, and level *k* from 1 has ``factor`` ``4 ** k`` and f8
sums. ``source_rows``, ``source_bytes`` and ``source_crc`` are the level's
``n_sum`` or ``n``, ``n_sum_bytes`` or ``n_bytes`` and ``crc`` of the group's
record, and ``source_offset`` is the offset of the stream's first byte, which
lies, whole, inside the group's record. A level with ``source_bytes`` 0 is
absent, and one with ``source_rows`` 0 and a stream of 8 bytes is present and
empty; a reader checks the stream's CRC-32 and Adler-32 before it returns zeros
for it.

``index_offset`` and ``window_bins`` both 0 make an *ordinary* level, which a
reader reads whole. Otherwise the level is *restarted*: ``window_bins`` is a
power of two of at most 2,048, ``source_rows`` is nonzero, and ``index_offset``
is the offset of the level's descriptor pages.

**Windows and descriptor pages.** Bins are numbered over the genome as in
"The zoom section", for the summary as for the zoom levels, and a level has
*B* bins in all: the sum over the chromosomes of ``ceil(tiles / factor)``. A
*window* is ``window_bins`` consecutive bin numbers, window *j* being the bins
``j * window_bins`` up to ``(j + 1) * window_bins`` or *B*; windows do not
respect chromosomes, though bins do. A restarted level has
``ceil(B / window_bins)`` windows, listed in order in pages: page *p* is at
``index_offset + 4096 * p`` and holds the windows from ``102 * p`` on,
``count`` of them, the smaller of 102 and the windows left, in
``16 + 40 * count`` bytes: the 4 bytes ``FWRP``, ``first_window`` (u4,
``102 * p``), ``count`` (u4), ``crc`` (u4, the CRC-32 of the page's bytes with
this field as 0), and ``count`` descriptors of 40 bytes, ten u4 each:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - field
     - meaning
   * - ``n_rows``
     - the rows of the level's stream whose bin numbers lie in the window, at most ``window_bins`` and at most the bins the window holds
   * - ``first_source_row``
     - the number of rows of the level before the window's first; ``first_source_row + n_rows`` is at most the level's ``source_rows``
   * - ``ids_offset``, ``ids_bytes``, ``ids_crc``, ``ids_raw_crc``
     - the bin-number fragment: its offset in the stream, its length, the CRC-32 of its compressed bytes and of its ``4 * n_rows`` decoded bytes
   * - ``sums_offset``, ``sums_bytes``, ``sums_crc``, ``sums_raw_crc``
     - the same for the sums fragment, which decodes to ``n_rows * tracks * w`` bytes, ``w`` 4 for the summary and 8 for a zoom level

A window with no rows has all ten fields 0. For the others, the rows are
those of the stream's rows whose bin numbers lie in the window, in the
stream's order, so the bin numbers of a fragment ascend, are at least
``j * window_bins`` and below the smaller of ``(j + 1) * window_bins`` and *B*, and the
sums keep the group's slot order. Both fragments lie between the
stream's 2-byte header and its 4-byte trailer, at positive length and at
most ``2 * decoded + 64`` bytes; a window's bin-number fragment ends before
its sums fragment starts; no two fragments overlap; and the windows with
rows follow one another in ``first_source_row`` and in both offsets. A writer
lays a level out so; a reader checks these within a page, and the CRC-32 values
of the fragments catch what it does not.

**The restarts.** The stream of a restarted level is one zlib stream of the
bytes the ordinary stream holds, in the same order: all the bin numbers, then
all the sums. The compressor has a 32 KiB window, no preset dictionary, and
is flushed with ``Z_FULL_FLUSH`` after the bin numbers of each window that
has rows, in window order, and then after the sums of each, so that every
fragment starts where the compressor's history was reset (the 2 bytes of the
zlib header, for the first) and ends with the flush marker ``00 00 ff ff``;
the stream then ends as any zlib stream does. A reader inflates a fragment
by itself: raw DEFLATE with no dictionary, the fragment followed by the two
bytes ``03 00`` (an empty final block), which supply the end of the stream
and not any check. It requires the marker, an end of stream reached, no
input left over, exactly the decoded length the descriptor implies,
and both CRC-32 values, and it limits the output as it inflates, since
checking the length afterwards would allow a fragment to expand without
bound. A flush that does not reset the history (``Z_SYNC_FLUSH``) cannot be
used.

A reader that reads fragments does not check the whole stream's CRC-32 and
Adler-32, since it does not read the rest of the stream: a corrupt fragment
that is never requested is found when it or the whole stream is read. A
reader may also read a level whole, with those checks, which it should when
a query wants at least about half of the level's windows.

**Checks.** A reader that uses the index checks, before it reads or allocates
by a value, and whether or not it verifies chunks:

- the locator: an object whose ``version`` it knows (otherwise it uses the
  ordinary streams), with ``length`` 256 and an ``offset`` of at least 128 and
  at most 256 bytes before ``chroms``, and at most 16 MiB before it;
- the root: its magic, ``version``, ``len_root``, CRC-32 and zero bytes, then
  that its ``header_snapshot`` is the file's header (otherwise the index is stale
  and it uses the ordinary streams), that ``directory_offset`` is ``ROOT + 256``,
  that ``n_groups`` is the header's, and that ``descriptors_per_page`` and
  ``window_target`` are 102 and 32768;
- each group's locator, when it reads the group: its CRC-32, that ``group`` and
  ``n_tracks`` match the metadata, that ``n_levels`` is from 1 to 13 and more
  than 1 only with ``optional`` bit 0, that the catalog lies in the data region
  and has the CRC-32 the locator holds;
- the catalog: that the streams lie in the group's record where "The summary" and
  "The zoom section" put them and end where the record ends, that ``n_zooms`` is
  ``n_levels - 1``, that each level's ``source_rows`` is at most its bins and an
  absent or empty level is as above, that an ordinary level has no
  ``index_offset``, that a restarted level's ``window_bins`` is a power of two of
  at most 2,048 whose windows fit the 32 KiB target, and that the catalog and the
  pages of the group lie in the data region and do not overlap one another;
- the stream of a level it reads: that the record's header for it (``n_sum`` or
  ``n``, ``n_sum_bytes`` or ``n_bytes``, ``crc``) is what the catalog holds, and
  that its zlib header is deflate with no preset dictionary and a valid check
  value, with a window of 32 KiB for a restarted level;
- each page it reads: its magic, ``first_window``, ``count``, CRC-32 and
  descriptors against the rules above;
- each fragment it reads: its two CRC-32 values, its marker, its decoded length,
  and that the bin numbers ascend and lie in the window.

**What a writer chooses.** The index is written only for a file in which
every group keeps its summary (see "The summary"), and a level is
restarted only if it passes these tests; otherwise it stays ordinary. A
level with no rows, one with a decoded size at most 64 KiB whose compressed
size is also at most 64 KiB, and one whose row of ``4 + w * tracks`` bytes
exceeds 32 KiB stay ordinary. ``window_bins`` is the largest power of two at
most 2,048 for which ``window_bins * (4 + w * tracks)`` is at most 32,768. The pages of
all levels of the file take at most 16 MiB with the root, the directory and
the catalogs; the writer divides what remains after those equally among the
groups, and a group spends its share on its levels from the finest, a
level whose pages would exceed what is left staying ordinary. If no level
is restarted, the writer writes no index, no key and no bit. The root, the
directory and the pages are written before the header, and the root holds
the header's final bytes, so that a header that names an index is never ahead
of it. An append (see "Appending and merging") leaves the index's bytes as unused
bytes and clears the bit; a merge into a new file does not copy it, and its
writer writes one of its own if asked.

.. _view-index:

The view index
~~~~~~~~~~~~~~

A viewer draws one region of a track at a time and may read the file over a
network, where each request costs a round trip. The view index gives it, in a
few KB at its start, where to find a page about any stretch of a chromosome, and
in that page where the stretch's chunks lie and the tracks' sums over bins finer
than a tile. It is optional, for readers and for writers, is for files in
position order, and has its own version, 1 here. It lies in one of two places,
with the same bytes but for its head:

- in a file of its own, named as the figwig file with ``.fwi`` after it, which
  holds nothing else. The figwig file is as it was and does not announce it.
- inside the figwig file, from offset 128, right after the header, which
  announces it by ``optional`` bit 2. It is then part of the data region, and
  a reader that ignores it reads the file as any other.

All integers are little-endian, and offsets count from the index's first byte
unless said otherwise.

**The head** starts the index:

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - offset
     - field
     - meaning
   * - 0
     - magic
     - the 8 bytes ``FWVIEW1`` and a zero byte
   * - 8
     - ``version``, ``len_fixed``
     - u2 each: 1 and 64
   * - 12
     - ``crc``
     - u4, the CRC-32 of the head's ``len_head`` bytes with this field as 0
   * - 16
     - ``len_head``
     - u4, the bytes of the head, to the end of the chromosomes below
   * - 20
     - ``n_levels``
     - u4, 3
   * - 24
     - ``len_index``
     - u8, the bytes of the whole index
   * - 32
     - ``chunks_offset``
     - u8, the offset in the figwig file from which the pages count where chunks lie
   * - 40
     - ``bin``
     - u4, the bases per bin of level 0: 1,024, 2,048 or 4,096
   * - 44
     - ``page_bins``
     - u4, the bins per page, 1,024
   * - 48
     - ``factor``
     - u4, the bins of a level that make one of the next, 16
   * - 52
     - ``len_chroms``
     - u4, the bytes of the chromosomes below
   * - 56
     - reserved
     - 8 bytes, zero
   * - 64
     - header
     - the 128 bytes of the figwig file's header, from which a viewer takes the tile, the codec and the numbers of groups and chromosomes

Then come an entry of 40 bytes per group: ``directory_offset`` (u8),
``pages_offset`` (u8, where the group's first page starts), ``len_pages`` (u8,
the bytes of all its pages), ``len_directory`` (u4), ``directory_crc`` (u4, the
CRC-32 of those bytes), ``n_pages`` (u4) and ``n_tracks`` (u4, the group's
tracks). Then the chromosomes, a zlib stream of ``len_chroms`` bytes that
inflates to the entries of the chromosome table. A viewer that asks for the first
6 KiB of the index of a file of one group has, for the genome-wide tracks
measured, of up to 455 sequences, all of this and the group's directory.

**Levels and pages.** A bin of level *k* is ``bin * factor ** k`` bases: 1,024,
16,384 and 262,144, or four times as many in a sparse file. Bins are numbered from 0 on each
chromosome, the last one ending with the chromosome. A page of a level covers
``page_bins`` of its bins, so 2**20 to 2**22 bases of level 0, and pages do not
cross chromosomes: a chromosome of *L* bases has
``ceil(L / (bin * factor ** k * page_bins))`` pages in level *k*. A group's
pages are numbered from the coarsest level to level 0, within a level in the
order of the chromosomes, then along the chromosome, so that a request for the
head brings some of the coarsest pages with it.

**A group's directory** is a zlib stream of ``n_pages`` u4, the bytes of each
page, with their bytes set apart: the lowest byte of every one, then the next
byte of each, and so on, which deflates best. The pages lie back to back from
``pages_offset`` in that order, so a page starts at ``pages_offset`` plus the
lengths before its own, and neighboring pages are read by one request. A page
over no live tile has length 0, takes no bytes, and stands for no chunks and
sums of 0.

**A page** is a zlib stream and then the CRC-32 (u4) of its bytes, both counted
in the page's length. The stream inflates to these fields, each at a multiple of
its element's size:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - field
     - meaning
   * - ``n_tiles``
     - u4, the tiles that start in the page, up to the chromosome's last; 0 in levels past 0
   * - ``n_bins``
     - u4, the page's bins: ``page_bins``, or fewer in a chromosome's last page
   * - ``n_runs``
     - u4, the page's runs of chunks that lie back to back in the file, 1 for most pages
   * - ``n_chunks``
     - u4, the page's live tiles, those with a chunk
   * - ``run_offsets``
     - ``n_runs`` u8, where each run's first chunk starts, counted from ``chunks_offset``
   * - ``run_firsts``
     - ``n_runs`` u4, ascending from 0, the place of each run's first chunk among the page's chunks
   * - ``sums``
     - u2, ``n_bins`` for each of the group's ``n_tracks`` tracks in slot order, a track's bins together: the sum over the bin's bases that are not NaN, as the upper 16 bits of an f4 whose lower 16 are 0
   * - ``kinds``
     - ``n_tiles`` u1, the kind byte of each tile's chunk, 0 for a tile without one; ``n_chunks`` of them are not 0
   * - ``sizes``
     - ``n_chunks`` u4, the bytes of each chunk in the file, in the order of the tiles, with their bytes set apart as the directory's are

A chunk starts at its run's offset plus the ``sizes`` between the run's first
chunk and its own. A sum has a sign, the 8 bits of an f4's exponent and 7 of its
mantissa, and is within 1/256 of the sum of the bases, less than half a pixel of
a track 100 pixels high; it is for drawing, and the tile sums and the bases
remain the exact ones. A sum beyond the range of an f4 is the largest it holds.

**Checks.** A reader checks the magic and the version, and that the header in
the index is the file's, and otherwise ignores the index, which is of another
state of the file. A viewer that has not read the file's header can compare its
``length`` with the file's size, which HTTP gives in the ``Content-Range`` of
any range it answers; that finds an append, not a file written again at the same
size. Then it checks each CRC-32 before it uses the bytes under it, and that
each stream inflates to the length its counts give. A page holds neither the
chunks' decoded sizes, which their zlib streams end by themselves, nor their
CRC-32: a compressed chunk is covered by its zlib stream's own checksum, and
that of a chunk stored as it is lies in the group's record, which remains the
authority on the chunks.

**Reading a view.** One request opens the index, one brings the pages of level 0
that a region touches, and one its chunks, for the bases themselves; a view of
sums needs the first two. The page on either side adds a few KB to the second and
no round trip, and spares a pan its own. A viewer can draw the sums of
the pages while the chunks are on their way.

**What a writer chooses.** The index is written by ``figwig view-index``: beside
the file, which it only reads, or in a copy of it, where the index follows the
header, the rest of the data region follows the index, and every offset of the
tables and the index moves by the same number of bytes. ``bin`` is 1,024 where the
file's chunks take 32 bytes or more per track and 1,024 bases, and 4,096 in a
sparser file, whose bases take a viewer few bytes themselves, unless a page would
then span more than 65,536 tiles: it is 2,048 at a tile of 32 and 1,024 at 16. Groups of more
than 64 tracks are refused, since a page holds the sums of every track of its
group. The copy has no regional summary index, whose offsets are those of the
file it was written in: it clears bit 1 and keeps the metadata key, as an append
does. An append clears bit 2, which leaves the index's bytes unused, and ``figwig
merge`` and ``reorder`` write files without one.

Chunks
------

The kind byte
~~~~~~~~~~~~~

A chunk's or block's *kind byte* has three fields:

.. list-table::
   :header-rows: 1
   :widths: 10 90

   * - bits
     - field
   * - 0 to 2
     - the kind: 0 zero, 1 dense, 2 sparse, 3 matrix, 4 runs; a block is always 1
   * - 3 to 6
     - the element code: 0 ``u1``, 1 ``u2``, 2 ``u4``, 3 ``i1``, 4 ``i2``, 5 ``i4``, 6 ``f4``, 7 *one*, 8 ``f8``
   * - 7
     - stored: in a codec 1 file, the chunk's bytes are its decoded bytes, not a zlib stream; never set in a codec 0 file or on a block

Kind 0 is never written in a live entry: a tile of zeros is left out of
the live list, and the writer never writes a live chunk whose values are
all 0, though a reader accepts one. The element type is the type of every
stored value of the chunk, for all of its tracks; *one* stores no values,
every nonzero base having the value 1, and is only used by sparse and
matrix chunks. A reader refuses a kind above 4, a code above 8, a dense
or runs chunk with the one code, and a block whose kind is not 1.

Bytes in the file
~~~~~~~~~~~~~~~~~

A chunk's *decoded bytes* are its payload, as laid out below, padded to 8
bytes; their length is the live entry's ``raw``, which is therefore, with
``pad4`` and ``pad8`` rounding up to a multiple of 4 and 8:

- dense: ``pad8(tracks * tile * w)``;
- sparse and runs: ``pad8(pad4(4 + 4 * tracks + sum(lengths)) + total * w)``;
- matrix: ``pad8(pad4(8 + 8 * n_present + 2 * total) + total * w)``;
- a block: ``pad8(pad8(4 * n) + n * w)``.

In a codec 0 file the
chunk lies in the file as those bytes. In a codec 1 file it lies as one
zlib stream of them, unless the writer found the stream no shorter than
the bytes, in which case the chunk lies as its decoded bytes and its kind
byte carries the stored bit. ``size`` is the chunk's bytes in the file
either way, and ``crc`` is the CRC-32 of those bytes, which a reader
checks on every read of a stored chunk inside a codec 1 file, the one case
where no zlib checksum covers it, and on every chunk when asked to verify.

In the layouts that follow, ``tracks`` is the number of tracks of the
chunk's group, ``tile`` the header's, and an *offset* a base's position
within the tile, from 0 to ``tile - 1``. ``w`` is the element type's
width in bytes: 1, 2, 4, 1, 2, 4, 4, 0 and 8 for codes 0 to 8.

Dense, kind 1
~~~~~~~~~~~~~

Every value of the tile, track after track in slot order: ``tracks *
tile`` values of the element type, ``tracks * tile * w`` bytes. A track's
bases past the chromosome's end are 0.

Sparse, kind 2
~~~~~~~~~~~~~~

The nonzero bases of each track, with their values:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - field
     - meaning
   * - ``total`` (u4)
     - nonzero bases over every track of the group
   * - ``lengths`` (``tracks`` u4)
     - for each track in slot order, the bytes its offsets take below; 0 for a track with no nonzero base
   * - offsets
     - for each track in slot order, back to back with nothing between tracks, its nonzero offsets strictly ascending, the first as a varint, each later one as a varint of its difference from the one before; a track's offsets take exactly ``lengths[slot]`` bytes, and the number of its bases is the number of its bytes whose high bit is clear
   * - padding
     - to a multiple of 4 bytes, counted from the first byte of the chunk
   * - values
     - ``total`` values of the element type, each track's in turn, in the order of its offsets; none for the one code

The offsets of all tracks add up to ``total``. A NaN base counts as a
nonzero base and is stored with the value NaN, which makes the chunk
``f4`` or ``f8``.

Runs, kind 4
~~~~~~~~~~~~

The same layout as sparse, with another meaning: a track's offsets are the
bases where its value changes, strictly ascending, and its values the
value from each of those bases up to the next change, or to the end of
the tile. A track's value is 0 before its first change, so its first
change has a nonzero value, a track that starts the tile with a nonzero
value has its first offset at 0, and a run that returns to 0 is a change
whose value is 0, so a runs chunk's values include zeros and never use the
one code. ``total`` is the number of changes over every track, and two
consecutive changes of a track have different values, NaN counting as one
value. A reader need not check the values; a writer must not repeat one.

Matrix, kind 3
~~~~~~~~~~~~~~

For a group of many tracks of which few have a value in the tile:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - field
     - meaning
   * - ``n_present`` (u4)
     - tracks with a nonzero base in the tile, at most ``tracks``
   * - ``present`` (``n_present`` u4)
     - their slots, strictly ascending
   * - ``ptr`` (``n_present + 1`` u4)
     - ``ptr[j]`` is the index of present track *j*'s first entry below, ``ptr[0]`` is 0, ``ptr[n_present]`` is the number of entries in all, and the pointers do not decrease; the writer lists only tracks with an entry, and a reader accepts a present track with none
   * - offsets (u2 each)
     - ``ptr[n_present]`` offsets, those of each present track in turn, strictly ascending within a track
   * - padding
     - to a multiple of 4 bytes, counted from the first byte of the chunk
   * - values
     - ``ptr[n_present]`` values of the element type, in the order of the offsets; none for the one code

What a writer stores
~~~~~~~~~~~~~~~~~~~~

A value is a finite number or NaN; a writer refuses infinity, and stores
negative zero as 0. The values a chunk holds are the track's values *as
the track keeps them*: a track of ``dtype`` ``float32``, and any fraction of
a track of an integer ``dtype`` or of one whose ``dtype`` was inferred, is
rounded to binary32 before it is encoded or summed; an integer of an
integer track is kept exact, and the writer refuses an integer beyond
2**53; a ``float64`` track keeps every value. A value beyond binary32's
range is refused for every track but a ``float64`` one.

The writer stores a tile in whichever of the four kinds takes the fewest
decoded bytes (in a codec 1 file counting the per-track ``lengths`` of a
sparse or runs chunk at a sixty-fourth of their size, since mostly-zero
counts deflate to little), in the narrowest element type that holds every
stored value of the tile: ``u1``, ``u2`` or ``u4`` for integers from 0,
``i1``, ``i2`` or ``i4`` when one is negative, *one* when every nonzero
value is 1 (and the kind allows it), ``f4`` when a value is not an integer
or a NaN is present, and ``f8`` when a value of a ``float64`` track is
present, or an integer of an integer track lies beyond 2**24, which ``f4``
would round. A reader must accept any kind and any element type that
holds the values, whatever a writer's policy.

A tile written through ``write_sparse`` is stored as the kind ``write``
would choose for the rows its entries fill, but for how a runs chunk is
weighed: ``write`` counts the changes of the values it is given, before
they are rounded as the track keeps them, and each NaN base as one;
``write_sparse`` counts the changes the chunk would hold, so it may choose
runs where ``write`` does not.

Blocks
------

In track order, each track's nonzero bases on each chromosome lie in
blocks of 1 to 65,536 entries, in ascending position, each block's decoded
bytes being: ``n`` positions on the chromosome (u4 each, ascending), padding
to 8 bytes, ``n`` values of the element type, padding to 8 bytes. A value is
never 0; NaN is stored. The element code is chosen per block as for a
chunk, the one code included: a block whose every value is 1 holds its
positions and no values. The tile grid still applies to a track-order
file: the header's ``tile`` sets the tiles its summary and zoom levels sum
over.

Appending and merging
---------------------

A file is appended to in place: the new tracks' chunks are written from
the old ``length`` on, then new tables and a new index, and the header is
written last, after the rest has reached the disk, so that until the
header changes the file reads as it did, and a writer that fails leaves
the old header, whose ``length`` cuts the file back to what it was. The old
tables and index are then unused bytes inside the data region, between the
old chunks and the new, which no run, record or offset points to; a merge
into a new file copies each run's and block's bytes and drops them. A
reader that counts a file's bytes may report them, as ``figwig info -b``
does, but must not read them. An append clears ``optional`` bits 1 and 2 and
keeps the metadata key, so a reader finds neither index in the appended file. A merge
writes a new file, with an index of its own if its writer was asked for one.

Limits
------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - what
     - limit
   * - chromosome length
     - 1 to 2**32 - 1 bases
   * - chromosome name
     - 1 to 65,535 bytes of UTF-8
   * - tiles over the genome
     - 2**26
   * - tile
     - a power of two from 16 to 65,536 bases
   * - tracks of a group
     - fewer than ``2**29 / tile``, so that a dense chunk of ``f8`` fits a u4 size: 32,767 at the default tile of 16,384. Files of figwig 0.2.0 may hold ``2**29 / tile``, and a reader takes them
   * - values
     - finite binary64 or NaN; integers exact to 2**53
   * - entries per block
     - 65,536
   * - zoom levels
     - 12
   * - summary kept
     - per group, while the group's ``tracks * n_tiles * 4 <= 2**28`` bytes
   * - regional summary index
     - 16 MiB of structures; windows of at most 2,048 bins and 32 KiB decoded; 102 descriptors per page
   * - view index
     - groups of at most 64 tracks, by the writer; 3 levels; pages of 1,024 bins, of 1,024 to 4,096 bases in level 0
   * - run bytes
     - the writer starts a new run past 2**40 bytes

Reader conformance
------------------

A reader of version 1:

- checks the header as "The header" says, and the tables' CRC-32, before
  reading a table;
- checks the chromosome table, the statistics table's extent, the
  metadata's JSON and its track records, and the directory's extent;
- checks each group's record against its CRC-32 before using its runs,
  live tiles or blocks, and each summary and zoom stream against its
  CRC-32;
- checks every count and size against ``length`` before reading or
  allocating by it, and that every zlib stream inflates to exactly the
  length the format implies, with no bytes left over;
- derives chunk offsets from the runs as "A position-order record" says,
  and refuses a record whose runs overlap, leave a live tile uncovered, or
  do not add up;
- checks the CRC-32 of a stored chunk inside a codec 1 file on every read;
- checks a chunk's payload as it decodes it: the kind and code, the length
  against the formula of "Bytes in the file" (at least that long), each
  track's varints filling exactly its ``lengths`` bytes and adding up to
  ``total``, offsets below ``tile`` (the package's reader checks that
  sparse offsets ascend only through their sum staying below ``tile``,
  and matrix offsets strictly), matrix slots ascending and in range with
  pointers in range, and a block's positions strictly ascending and
  matching its record's ``first`` and ``last``;
- treats every failure as a corrupt or unsupported file, never as a value.

A reader may ignore the regional summary index and read every summary and
zoom stream whole; one that uses it follows "The regional summary index". The
same holds for the view index and "The view index".

A reader may skip the check of a track's varints it does not read, since
their byte count is all it needs to step over them, and may ignore the
``level``, ``order`` and ``figwig`` fields.

Appendix: a small file
----------------------

One chromosome of 20 bases, one track, a tile of 16, codec 0, no zoom
levels, and two nonzero bases: base 3 with the value 2 and base 17 with the
value 1. The first tile is a sparse ``u1`` chunk; the second is a sparse
chunk with the one code and no values. Offsets are decimal, bytes
hexadecimal.

.. code-block:: text

      0  46 49 47 57                                      magic FIGW
      4  01 00                                            version 1
      6  00 00                                            flags: position order
      8  10 00 00 00                                      tile 16
     12  00 00                                            codec 0
     14  00 00                                            level 0
     16  01 00 00 00                                      n_chroms 1
     20  01 00 00 00                                      n_tracks 1
     24  01 00 00 00                                      n_groups 1
     28  a5 32 d4 b7                                      tables_crc
     32  a0 00 00 00 00 00 00 00                          chroms 160
     40  ae 00 00 00 00 00 00 00                          tracks 174
     48  52 01 00 00 00 00 00 00                          index 338
     56  80 00 00 00 00 00 00 00                          data 128
     64  ce 00 00 00 00 00 00 00                          metadata 206
     72  84 00 00 00 00 00 00 00                          metadata_length 132
     80  00 00 00 00 00 00 00 00                          zooms 0
     88  cb 01 00 00 00 00 00 00                          length 459
     96  00 00 00 00                                      required 0
    100  01 00 00 00                                      optional 1
    104  68 84 ff c5                                      header_crc
    108  00 .. 00                                         20 bytes of padding
    128  01 00 00 00  01 00 00 00  03 00 00 00  02 00 00 00
           chunk of tile 0, kind byte 0x02 (sparse, u1): total 1; lengths [1];
           the varint 3; padding to 4; the value 2; padding to 8
    144  01 00 00 00  01 00 00 00  01 00 00 00  00 00 00 00
           chunk of tile 1, kind byte 0x3a (sparse, one): total 1; lengths [1];
           the varint 1 (base 17 is offset 1 of tile 1); padding; no values
    160  04 00  63 68 72 31  14 00 00 00 00 00 00 00      chromosome table: "chr1", 20
    174  00 00 00 00 00 00 08 40  02 00 00 00 00 00 00 00  statistics: sum 3.0, nonzero 2,
         00 00 00 00 00 00 f0 3f  00 00 00 00 00 00 00 40  min 1.0, max 2.0
    206  7b 22 66 69 67 77 69 67 22 3a 20 22 30 2e 31 2e 30 22 ...
           {"figwig": "0.1.0", "genome": null, "attributes": {}, "order":
           "positions", "tracks": [{"name": "a", "dtype": "uint8", "group": 0}]}
    338  5a 01 00 00 00 00 00 00                          directory: record of group 0 at 346
    346  01 00 00 00  f3 19 12 87                         n_runs 1, crc
    354  00 00 00 00 00 00 00 00  01 00 00 00 00 00 00 00  run: first 0, last 1,
         80 00 00 00 00 00 00 00  20 00 00 00 00 00 00 00  offset 128, bytes 32
    386  02 00 00 00  1d 00 00 00                         n_live 2, n_bytes 29
    394  78 9c 63 60 60 60 60 04 62 26 2b 01 20 89 8c 0f 47 7e f8 6b 3a ed 8e 28 00 22 19 05 43
           the live stream, inflating to:
           00 00 00 00  01 00 00 00    tiles 0, 1
           02  3a                      kind bytes
           10 00 00 00  10 00 00 00    sizes 16, 16
           10 00 00 00  10 00 00 00    raws 16, 16
           c3 59 f0 fd  35 96 dc 15    crcs
    423  02 00 00 00  14 00 00 00  59 8e 00 d9            summary: n_sum 2, n_sum_bytes 20, crc
    435  78 9c 63 60 60 60 60 64 00 03 07 06 86 06 7b 00 02 9b 01 01
           the summary stream, inflating to:
           00 00 00 00  01 00 00 00    tiles 0, 1
           00 00 00 40  00 00 80 3f    sums 2.0, 1.0
    455  00 00 00 00                                      zoom section: n_zooms 0
    459                                                   length

Appendix: three chunks
----------------------

The decoded bytes of one chunk of each remaining kind, from a tile of 64
bases (16 for the dense one), as ``figwig``'s writer produces them; the
sparse kind is in the file above.

A dense ``u2`` chunk, kind byte 0x09, of one track whose values are 0,
100, 200, ... 1500 over a tile of 16: the 16 values and nothing else,
32 bytes:

.. code-block:: text

    00 00 64 00 c8 00 2c 01 90 01 f4 01 58 02 bc 02 20 03 84 03 e8 03 4c 04 b0 04 14 05 78 05 dc 05

A runs ``f4`` chunk, kind byte 0x34, of two tracks over a tile of 64: the
first is 3 on every base, the second 2.5 on bases 10-19 and 40-49, 40
bytes:

.. code-block:: text

    05 00 00 00              total: 5 changes
    01 00 00 00 04 00 00 00  lengths: track 0's varints take 1 byte, track 1's 4
    00                       track 0: a change at 0
    0a 0a 14 0a              track 1: changes at 10, 20, 40, 50 (deltas 10, 10, 20, 10)
    00 00 00                 padding to 4
    00 00 40 40              3.0, the value of track 0 from base 0
    00 00 20 40 00 00 00 00  2.5 from base 10, 0 from base 20,
    00 00 20 40 00 00 00 00  2.5 from base 40, 0 from base 50
    00 00 00 00              padding to 8

A matrix ``u1`` chunk, kind byte 0x03, of a group of 32 tracks in a codec 0
file, of which slot 5 has the values 7 at base 3 and 9 at base 44, and
slot 20 the value 2 at base 63, 40 bytes:

.. code-block:: text

    02 00 00 00              n_present: 2
    05 00 00 00 14 00 00 00  present slots 5 and 20
    00 00 00 00 02 00 00 00 03 00 00 00
                             ptr: slot 5's entries are 0 and 1, slot 20's is 2, 3 in all
    03 00 2c 00 3f 00        offsets 3, 44, 63 as u2
    00 00                    padding to 4
    07 09 02                 the values
    00 00 00 00 00           padding to 8
