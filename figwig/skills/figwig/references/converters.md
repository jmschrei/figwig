# Converting: bw2fw, fw2bw, bam2fw, fiberbam2fw, reorder, merge, info, view-index

```bash
figwig bw2fw -o k562.fw -m tracks.tsv -g hg38 -p 8 atac.+.bw atac.-.bw dnase.bw   # bigWigs -> one file
figwig bw2fw -o k562.fw --append -p 8 h3k27ac.bw                                  # add tracks in place
figwig bw2fw -o wgbs.fw --missing nan -p 8 methylation.bw                         # keep 0 apart from no data
figwig fw2bw k562.fw -o bigwigs -p 8 [--select assay=ATAC-seq | -t atac.+ atac.-]  # tracks -> bigwigs/<name>.bw + k562.tsv
figwig bam2fw -s hg38.chrom.sizes -n k562 -m files.tsv -p 8 a.bam b.bam           # reads -> k562.fw, a pair of tracks per file
figwig bam2fw -s hg38.chrom.sizes -n pbmc -f -p 8 --barcode-column 4 --cells cells.tsv fragments.tsv.gz   # a track per cell
figwig fiberbam2fw -n fibers -g hg38 -p 4 fibers.bam                              # Fiber-seq BAM -> five tracks per read
figwig reorder k562.fw by_track.fw --order tracks                                 # or positions, -t, --groups, -l
figwig merge -o all.fw k562.fw hepg2.fw                                           # copy files' tracks into one
figwig info k562.fw [-b]                                                          # genome, order, tile, chromosomes, size, a track table
figwig view-index -p 8 k562.fw hepg2.fw                                           # k562.fw.fwi, hepg2.fw.fwi: indexes for genome browsers
```

## Common to every command

- An existing output is refused unless `--force` (`-f` means `--fragments`,
  in `bam2bw` and `bam2fw`); `--append` adds to one instead. Outputs are
  written beside their path and moved into place when complete, so a
  failed conversion leaves nothing there; a killed one may leave a
  `.partial` file or a hidden `.figwig-parts` folder beside it, to delete. `-p` (1 by default) is
  threads; `merge` takes none. `-v` prints a line per group and a summary
  on stderr. A missing input is a message, Ctrl-C exits 130.
- `-m` is a metadata table: tab-separated (or `.csv`), a header, one row
  per input, matched on its first column by the input's path or base name.
  A `name` column names the track, `dtype` sets its dtype, and every other
  column is an attribute kept as a string (an empty cell is no attribute).
  A space-separated table fails with "the table has one column".
- `fw2bw` writes the same table beside its bigWigs, named after the file,
  so `bw2fw -m` reads it back: names and attributes round-trip.

## bw2fw

- Chromosomes come from the bigWigs, which must agree on lengths; `-s
  sizes` sets them instead, must agree with every bigWig on the
  chromosomes they share (an hg19 bigWig with hg38 sizes is refused), must
  share at least one with every bigWig (`1` against `chr1` is refused rather
  than written as zeros), warns about chromosomes it drops, and a bigWig
  lacking one is 0 there. Use `-s`
  to give files that will be merged the same chromosome set.
- `-t` tile, `--groups` tracks per group, `--dtype` one dtype for all,
  `-l` level (0 for raw chunks), `-z` zoom levels beside the tile sums
  (`bam2fw` takes it too; `reorder` and `merge` keep the input's).
  `--summary-index` writes the regional summary index (`bam2fw` takes it
  too; `reorder` and `merge` keep an input's unless `--no-summary-index`;
  not with `--append`). `--append` keeps the file's chromosomes, tile and
  level and refuses `-s`,
  `-t`, `-l`; a chromosome the file lacks is dropped with a warning.
- Values equal `read_bigwig(..., missing=0.0, keep_nan=True)` on the
  bigWig: uncovered bases 0, NaN intervals NaN (the track is then float32).
- A file records one `--missing`: `--append` uses it and refuses another, and
  `merge` refuses files that record different ones.
- `--missing nan` makes uncovered bases NaN too, for tracks whose zeros are
  measurements (methylation, conservation) or whose explicit 0.0 intervals
  must survive (fold change, p-value): `bw2fw` then `fw2bw` with `--missing
  nan` on both is lossless, where the defaults drop 0.0 intervals. The
  convention is recorded as the file's `missing` attribute, which `fw2bw`
  follows by default; a float32 track costs a compressed file under 1% and
  doubles an uncompressed one.
- A bigWig with an infinite value (some ENCODE p-value tracks) is refused;
  clip it first.

## fw2bw

`<track name>.bw` per track in `-o`; a name another track already has
gets the track's index (`atac.5.bw`) and the table says which is whose.
Zeros and a float track's NaN are left out, as `BigWigWriter` leaves them
out with `missing=0.0`, and integers above 2**24 are rounded to float32;
`--missing nan` leaves NaN out and writes the
zeros, for a file made with `bw2fw --missing
nan`. `-z N` writes N zoom levels (0 by default; a browser wants 10). There
is no bedGraph export: `fw2bw` then `bigWigToBedGraph`, or `read_entries`.

## bam2fw

`figwig bam2bw`'s counting flags (`-u`, `-f`, `-3p`, `-c`, `-ps`, `-ns`, `-sf`, `-r`,
`-mp`; `references/bam2bw.md`), read the same way on `-p` cores, but each input
file becomes its own pair of tracks `<name>.+` and `<name>.-` (one with
`-u`) in one group, named by the table's `name` column or the file name;
the table's other columns are the tracks' attributes, plus `strand`. `-r`
divides by each file's own depth. Counts are written as entries at level 1
(`-l` otherwise); with `-c` (aligned-base coverage) as runs, each track its
own group. Each BAM's header is checked against `-s` first: a chromosome
both name must have one length and the BAM must share a chromosome with
the sizes, or the file is refused as another assembly's or naming's
(`figwig bam2bw` warns and goes on, as bam2bw does). Mapped reads and
BED/tsv lines on chromosomes not in `-s` are left out with a warning on
stderr that gives their number and percentage; a file with nothing kept is
refused. Read the
warning: exit status 0 does not mean most of the file was kept. Needs the
`bam2bw` extra; Linux and macOS.

Sort BAM and fragments files by chromosome and start: they are then counted in a
sliding window whose memory does not grow with the reads (a 12 GB BAM at `-p 8`
in about 0.6 GB). Unsorted files, SAM, CRAM, `-r` and `-mp` hold much more.
Several sorted files of 256 MiB or more in all are counted at once, through
temporary files beside the output, whose folder needs about twice the output's
size free.

`--barcode-column 4` (the column, from 1; 4 in a Cell Ranger fragments
file) writes a fragments file as one track per cell, named by its barcode,
every cell of a file in one group, or the fewest groups that keep a chunk
under 2**29 values (32,767 cells at the default tile; `--groups N` for smaller
ones), no strand. `--cells cells.tsv` (tab-separated or `.csv`, a header, barcodes in
the first column) keeps only those cells, in that order, with a `name`
column as track name, `dtype` as dtype and every other column (a cell type)
as an attribute; a raw 10x file holds hundreds of thousands of non-cell
barcodes, so pass the called cells. Fragments of unlisted barcodes are left
out (`-v` counts them). Use `-f` to count both ends, as for any fragments
file. Past 33 million fragment ends the keys go to `TMPDIR` (8 bytes each), so
memory stops growing with the reads: with `-f`, 1.1 GB for 200 million
fragments of 10,246 cells at `-p 8` and 2.3 GB at `-p 32`, and more with several
groups. Several files give `<name>.<barcode>` tracks, a group per file.

## fiberbam2fw

A coordinate-sorted Fiber-seq BAM (MM/ML, `ns`/`nl`/`as`/`al`/`aq` or
`MA`/`AQ`) into five tracks per alignment, `<read>.<channel>`, uint8, on
reference coordinates; the chromosomes are the header's. Channels (`-c` picks):
`m6a` and `cpg` hold the ML probability (0-255) at each A/T (`A+a`, `T-a`) and
CpG (`C+m`), a call of 0 is not written (`--threshold 125` writes 1 where it
is reached, the rest nothing), `nuc` and `msp` hold 1 over each footprint,
`fire` the `aq` quality over each MSP. Attributes on every track: `read`
(unique per alignment; `@chrom:start` is added to a second alignment of a
read), `read_name`, `channel`, `chrom`, `start`, `end`, `strand`, `mapq`,
`flag`, `length`, `--tags` (`HP,RG,rq,ec`), `sample` (the read group's SM),
and per-channel counts (`m6a_calls`, `m6a_unplaced`, `at_bases`, `cpg_calls`,
`nuc_calls`, `msp_calls`, `fire_calls`, `n_values`). Groups are 1,024
consecutive reads of one channel (`--group-size`), so
`read(..., channels="channel", items="read")` gives (windows, reads,
channels, width). `--primary-only` drops supplementary alignments (each has
its own tracks otherwise), `--min-mapq`; secondary, unmapped and untagged
alignments are always left out (counted in the file's `fiberbam2fw`
attribute). `-m` and several files work as in `bam2fw`. Unsorted input, or
a read past its chromosome's header length, is refused; an unplaceable MM
(skip past the read, short ML, 6mA on T+ or A-, hard clip or no SEQ) is
warned about once and its calls are left out. It matches `ft extract --all`
and htslib's MM/ML reading; the output does not depend on `-p`. Memory is
1.6 GB at `-p 4` on 8,647 alignments with the default `--group-size 1024`
and 0.85 GB at 256.

## reorder and merge

- `reorder` reads every nonzero base and writes it in the order asked:
  `tracks`/`csr` or `positions`/`csc`. `-t` and `--groups` default to the
  input's (16,384 and 8 from track order); `-l` to the input's from
  position order to position order, else 6 in position order and 0 in
  track order, so a reordering to track order is raw and 1.6 to 4.7x larger
  unless `-l` is given. The output
  may be the input itself.
- `merge` copies chunks, no decoding, from files written with the same
  chromosomes, tile, level and order (`reorder` one first otherwise) and
  distinct track names; it drops the dead bytes an append left. `-g`
  records a genome where the files disagree; the output may be an input.
- `info -b` counts chunk bytes, table and index bytes, a regional summary
  index's bytes, and the bytes nothing uses (an append's leftovers, which
  `merge` drops, an appended file's old summary index among them) and any past
  the header's length (a killed append, written over by the next).

## view-index

Writes a view index beside each position-order file (`k562.fw.fwi`), for a viewer
that reads ranges over HTTP or from a disk. The `.fw` is only read, and reads the
same with or without one; figwig itself does not use it. Give many files to one
command: it reads several at a time from `-p 8` on. The first run after an
installation compiles for some seconds on one core.
The index's first 8 KB open it, one request brings a region's pages (chunk
locations; each bin's sum and largest value to within 1/256, its smallest where
values are below 0, its bases that are not NaN; bins of 1,024 bp, or 4,096 in a sparse
file, and coarser), one more its chunks. For a mean over the bases with data
(methylation, splice sites), convert with `bw2fw --missing nan`. Write the input
with `--groups 1`; groups over 64 tracks and track order are refused. An append
makes the `.fwi` stale: run it last, or again with `--force`.
