The view index
==============

The view index is a file beside a :doc:`figwig file <figwig>`, named as it is
with ``.fwi`` after it, for viewers that draw one region of a track at a time and
may read over a network, where each request costs a round trip. It gives them,
in a few KB at its start, where to find a page about any stretch of a
chromosome, and in that page where the stretch's chunks lie in the figwig file
and what each track holds in bins finer than a tile.

:ref:`figwig view-index <figwig-view-index>` writes it, and this page is its layout.
It is not a part of the :doc:`figwig format <format>`: a figwig file is the same
with and without an index, does not say whether it has one, and is read without
it as before. An index can be deleted and written again at any time.

``docs/figwig_view_index.ksy`` in the repository is a `Kaitai Struct
<https://kaitai.io>`_ definition of it, apart from that of the figwig file, and
``tests/view_reference.py`` a reader written from this page, in about 200 lines of
Python that take functions making range requests. The tests compare both with
the files.

The layout below is version 1. All integers are little-endian, and offsets count
from the index's first byte unless said otherwise.

The head
--------

.. list-table::
   :header-rows: 1
   :widths: 10 24 66

   * - offset
     - field
     - meaning
   * - 0
     - magic
     - the 8 bytes ``FWINDEX`` and a zero byte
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
     - u8, the bytes of the file
   * - 32
     - ``bin``
     - u4, the bases per bin of level 0: 1,024, 2,048 or 4,096
   * - 36
     - ``page_bins``
     - u4, the bins per page, 1,024
   * - 40
     - ``factor``
     - u4, the bins of a level that make one of the next, 16
   * - 44
     - ``tile``
     - u4, the bases per tile of the figwig file
   * - 48
     - ``codec``
     - u4, the figwig file's codec: 1 where its chunks are zlib streams, 0 where they are stored as they are
   * - 52
     - ``n_groups``, ``n_chroms``
     - u4 each, the figwig file's groups and chromosomes
   * - 60
     - ``len_chroms``
     - u4, the bytes of the chromosomes below
   * - 64
     - header
     - the 128 bytes of the figwig file's header, by which an index is known to be of this state of the file

Then come an entry of 40 bytes per group: ``directory_offset`` (u8),
``pages_offset`` (u8, where the group's first page starts), ``len_pages`` (u8,
the bytes of all its pages), ``len_directory`` (u4), ``directory_crc`` (u4, the
CRC-32 of those bytes), ``n_pages`` (u4) and ``n_tracks`` (u4, the group's
tracks). Then the chromosomes, a zlib stream of ``len_chroms`` bytes that
inflates to an entry for each: ``len_name`` (u2), the name in UTF-8 and the
length in bases (u8).

A viewer that asks for the first 8 KiB of the index of a file of one group has all
of this and the group's directory for the genome-wide human tracks measured, of 24
to 455 sequences. The most was 8.4 KB, for a deep track on 456 sequences, so a
viewer of such files asks for 10 KiB; one that gets too few bytes asks again.

Levels and pages
----------------

A bin of level *k* is ``bin * factor ** k`` bases: 1,024, 16,384 and 262,144, or
four times as many in a sparse file. Bins are numbered from 0 on each chromosome,
the last one ending with the chromosome. A page of a level covers ``page_bins`` of
its bins, so 2**20 to 2**22 bases of level 0, and pages do not cross chromosomes: a
chromosome of *L* bases has ``ceil(L / (bin * factor ** k * page_bins))`` pages in
level *k*. A group's pages are numbered from the coarsest level to level 0, within
a level in the order of the chromosomes, then along the chromosome, so that a
request for the head brings some of the coarsest pages with it.

A group's directory is a zlib stream of ``n_pages`` u4, the bytes of each page,
*in planes*: the lowest byte of every value, then the next byte of each, and so
on, which deflates best. The pages lie back to back from ``pages_offset`` in that
order, so a page starts at ``pages_offset`` plus the lengths before its own, and
neighboring pages are read by one request. A page over no live tile has length 0
and takes no bytes: it has no chunks, and all its bases are 0.

A page
------

A page is a zlib stream and then the CRC-32 (u4) of its bytes, both counted in the
page's length. The stream inflates to these fields, each at a multiple of its
element's size. An array of *bins* has ``n_bins`` values for each of the group's
``n_tracks`` tracks in slot order, a track's bins together.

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
     - u4, the page's runs of chunks that lie back to back in the figwig file, 1 for most pages
   * - ``n_chunks``
     - u4, the page's live tiles, those with a chunk
   * - ``fields``
     - u4, bit 0 set where the page has ``minima``, bit 1 where it has ``counts``
   * - reserved
     - u4, zero
   * - ``run_offsets``
     - ``n_runs`` u8, where each run's first chunk starts in the figwig file
   * - ``run_firsts``
     - ``n_runs`` u4, ascending from 0, the place of each run's first chunk among the page's chunks
   * - ``sums``
     - u2, bins: the sum of the bin's values that are not NaN
   * - ``maxima``
     - u2, bins: the largest of them, 0 in a bin of NaN alone
   * - ``minima``
     - u2, bins: the smallest of them, 0 in a bin of NaN alone; left out of a page without a value below 0
   * - ``kinds``
     - ``n_tiles`` u1, the kind byte of each tile's chunk, 0 for a tile without one; ``n_chunks`` of them are not 0
   * - ``sizes``
     - ``n_chunks`` u4 in planes, the bytes of each chunk in the figwig file, in the order of the tiles
   * - ``counts``
     - u4 in planes, bins: the bases of the bin that are not NaN; left out of a page without a NaN, where they are all of the bin's

A chunk starts at its run's offset plus the ``sizes`` between the run's first
chunk and its own, and is laid out as :doc:`format` says for its kind byte.

The u2 of ``sums``, ``maxima`` and ``minima`` are the upper 16 bits of an f4 whose
lower 16 are 0: a sign, 8 bits of exponent and 7 of mantissa. A value is within
1/256 of the exact one, less than half a pixel of a track 100 pixels high, and
whole numbers up to 256 are exact. They are for drawing, and the tile sums and
the bases of the figwig file remain the exact ones. A sum beyond the range of an
f4 is the largest it holds. ``counts`` are exact.

The mean of a bin is its sum over its count. NaN is a base without data, as
``figwig bw2fw --missing nan`` writes where a bigWig has no interval; a base that
the figwig file holds as 0 counts as one with data.

A later writer may add a field after these under another bit of ``fields``. A
reader ignores bits it does not know, and the bytes past the fields it does.

Checks
------

A reader checks the magic and the version, and that the header in the index is the
figwig file's, and otherwise ignores the index, which is of another state of the
file. A viewer that has not read the file's header can compare its ``length``, at
byte 88 of it, with the file's size, which HTTP gives in the ``Content-Range`` of
any range it answers; that finds an append, not a file written again at the same
size. Then it checks each CRC-32 before it uses the bytes under it, and that each
stream inflates to the length its counts give.

A page holds neither the chunks' decoded sizes, which their zlib streams end by
themselves, nor their CRC-32: a compressed chunk is covered by its zlib stream's
own checksum, and that of a chunk stored as it is lies in the figwig file's index,
which remains the authority on the chunks.

Reading a view
--------------

One request opens the index, one brings the pages of level 0 that a region
touches, and one its chunks from the figwig file, for the bases themselves; a view
of bins needs the first two. What a viewer can do beyond that:

- keep each track's first 8 KiB with its list of tracks, on the server or in the
  page, which saves every cold view a request;
- ask for the page on either side of a region in the same request, a few KB more,
  so that a pan needs no page of its own;
- draw the bins of the pages while the chunks of a view of bases are on their way;
- draw the largest value behind the mean, since a narrow peak all but disappears
  from the mean of a wide bin;
- keep the pages it has read, or let the browser's cache keep them.

What the writer chooses
-----------------------

``bin`` is 1,024 where the file's chunks take 32 bytes or more per track and 1,024
bases, and 4,096 in a sparser file, whose bases take a viewer few bytes themselves,
unless a page would then span more than 65,536 tiles: it is 2,048 at a tile of 32 and
1,024 at 16. Files in track order are refused, and so are groups of more than 64
tracks, since a page holds the bins of every track of its group.
