meta:
  id: figwig_view_index
  title: The view index of a figwig file
  file-extension: fwi
  endian: le
  ks-version: '0.10'
doc: |
  The view index of a figwig file, a file of its own beside it, for viewers
  that read one region at a time: where the region's chunks lie in the figwig
  file, and what each track holds in bins. docs/view_index.rst is the
  normative specification. The figwig file itself is docs/figwig.ksy, which
  does not know of the index. tests/test_view_index.py parses indexes with
  the parser compiled from this file and compares them with the reference
  reader.
seq:
  - id: magic
    contents: ['FWINDEX', 0]
  - id: version
    type: u2
    doc: The index's own version, 1.
  - id: len_fixed
    type: u2
    doc: Bytes before the header, 64.
  - id: crc
    type: u4
    doc: CRC-32 of the first len_head bytes with this field as 0.
  - id: len_head
    type: u4
    doc: Bytes of the head, to the end of the chromosomes.
  - id: n_levels
    type: u4
    doc: 3.
  - id: len_index
    type: u8
    doc: Bytes of the file.
  - id: bin
    type: u4
    doc: Bases per bin of level 0, 1024, 2048 or 4096.
  - id: page_bins
    type: u4
    doc: Bins per page, 1024.
  - id: factor
    type: u4
    doc: Bins of a level per bin of the next, 16.
  - id: tile
    type: u4
    doc: Bases per tile of the figwig file.
  - id: codec
    type: u4
    doc: The figwig file's codec, 1 where its chunks are zlib streams.
  - id: n_groups
    type: u4
  - id: n_chroms
    type: u4
  - id: len_chroms
    type: u4
    doc: Bytes of the chromosomes' zlib stream.
  - id: header
    size: 128
    doc: The figwig file's header, byte for byte; an index whose copy differs from the file's is stale.
  - id: groups
    type: group
    repeat: expr
    repeat-expr: n_groups
  - id: chroms
    size: len_chroms
    process: zlib
    type: chroms(n_chroms)
types:
  chroms:
    params:
      - id: n_chroms
        type: u4
    seq:
      - id: entries
        type: chrom
        repeat: expr
        repeat-expr: n_chroms
  chrom:
    seq:
      - id: len_name
        type: u2
      - id: name
        size: len_name
        type: str
        encoding: UTF-8
      - id: length
        type: u8
        doc: Bases of the chromosome.
  group:
    doc: A group's 40-byte entry in the head.
    seq:
      - id: directory_offset
        type: u8
      - id: pages_offset
        type: u8
        doc: Offset of the group's first page.
      - id: len_pages
        type: u8
        doc: Bytes of all the group's pages.
      - id: len_directory
        type: u4
        doc: Bytes of the directory's zlib stream.
      - id: directory_crc
        type: u4
        doc: CRC-32 of the directory's zlib stream.
      - id: n_pages
        type: u4
        doc: Pages of all levels.
      - id: n_tracks
        type: u4
    instances:
      directory:
        pos: directory_offset
        size: len_directory
        process: zlib
        type: directory(n_pages)
      pages:
        pos: pages_offset
        type: page(directory.lengths.values[_index].value, n_tracks)
        repeat: expr
        repeat-expr: n_pages
        doc: Every page, from the coarsest level to level 0, by chromosome within a level, then along the chromosome.
  directory:
    params:
      - id: n_pages
        type: u4
    seq:
      - id: lengths
        type: planes(n_pages)
        doc: Each page's bytes, 0 for a page over no live tile. A page starts where the one before it ends.
  page:
    doc: A page, len_page bytes long by the directory, of a group of n_tracks tracks; empty where len_page is 0.
    params:
      - id: len_page
        type: u4
      - id: n_tracks
        type: u4
    seq:
      - id: body
        size: len_page - 4
        process: zlib
        type: page_body(n_tracks)
        if: len_page > 0
      - id: crc
        type: u4
        if: len_page > 0
        doc: CRC-32 of the zlib stream before it.
  page_body:
    doc: |
      A page's fields. An array of bins holds n_bins values for each track, a
      track's bins together. Its u2 are the upper 16 bits of an f4 whose lower
      16 are 0. Bytes past the last field known here belong to fields that a
      later writer added under other bits of "fields", and are ignored.
    params:
      - id: n_tracks
        type: u4
    seq:
      - id: n_tiles
        type: u4
        doc: Tiles that start in the page; 0 in levels past the first.
      - id: n_bins
        type: u4
      - id: n_runs
        type: u4
        doc: Runs of chunks that lie back to back.
      - id: n_chunks
        type: u4
        doc: Tiles with a chunk, those whose kind byte is not 0.
      - id: fields
        type: u4
        doc: Bit 0 says the page has minima, bit 1 that it has counts.
      - id: reserved
        type: u4
      - id: run_offsets
        type: u8
        repeat: expr
        repeat-expr: n_runs
        doc: Where each run's first chunk starts in the figwig file.
      - id: run_firsts
        type: u4
        repeat: expr
        repeat-expr: n_runs
        doc: The place of each run's first chunk among the page's chunks.
      - id: sums
        type: u2
        repeat: expr
        repeat-expr: n_tracks * n_bins
        doc: The sum of each bin's values that are not NaN.
      - id: maxima
        type: u2
        repeat: expr
        repeat-expr: n_tracks * n_bins
        doc: The largest of each bin's values that are not NaN, 0 where all are.
      - id: minima
        type: u2
        repeat: expr
        repeat-expr: n_tracks * n_bins
        if: has_minima
        doc: The smallest of them. A page without has no value below 0.
      - id: kinds
        type: u1
        repeat: expr
        repeat-expr: n_tiles
        doc: The kind byte of each tile's chunk, 0 for a tile without one.
      - id: sizes
        size: 4 * n_chunks
        type: planes(n_chunks)
        doc: The chunks' bytes in the figwig file.
      - id: counts
        size: 4 * n_tracks * n_bins
        type: planes(n_tracks * n_bins)
        if: has_counts
        doc: The bases of each bin that are not NaN. A page without has no NaN.
    instances:
      has_minima:
        value: fields & 1 != 0
      has_counts:
        value: fields & 2 != 0
  planes:
    doc: |
      n u4 with their bytes set apart: the lowest byte of every one, then the
      next byte of each, and so on. "values" puts them together.
    params:
      - id: n
        type: u4
    seq:
      - id: planes
        type: u1
        repeat: expr
        repeat-expr: 4 * n
    instances:
      values:
        pos: 0
        type: plane_value(_index)
        repeat: expr
        repeat-expr: n
  plane_value:
    params:
      - id: k
        type: s4
    instances:
      value:
        value: '_parent.planes[k] | _parent.planes[k + _parent.n] << 8 | _parent.planes[k + 2 * _parent.n] << 16 | _parent.planes[k + 3 * _parent.n] << 24'
