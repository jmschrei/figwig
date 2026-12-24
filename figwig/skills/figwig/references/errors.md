# Errors and warnings

Messages are quoted up to the first value they fill in. A call a writer's
checks refuse writes nothing, and the writer stays usable; a write that fails
partway, as on a full disk, closes it and leaves the path as it was.

## Any call

| Message | Cause → fix |
|---|---|
| `unrecognized arguments: -f` (`bw2fw`, `fw2bw`, `merge`, `reorder`) | since 0.4.0 `-f` means only `--fragments` → `--force` |
| numba `TypingError: … Invalid use of type(CPUDispatcher(<function …>)) with parameters …`, `TypeError: can't unbox array from PyObject into native value` | figwig 0.3.2 or earlier, whose processes could save one kernel version over another in numba's cache when they compiled at the same time → upgrade, or delete the cache's `.nbi`/`.nbc` files (`figwig/__pycache__`, or `NUMBA_CACHE_DIR`) |

## Reading bigWigs

| Message | Cause → fix |
|---|---|
| `X is not a bigWig file.` | not a bigWig, or one figwig wrote whose writer never reached `close` (an exception in the `with` block) → write it again |
| `X is a bigBed file; figwig reads bigWig files.`, `X is a big-endian file, which figwig does not read.` | → pybigtools or pyBigWig |
| `The chromosome tree of X cannot be read…`, `The data index of X cannot be read…` | corrupt or truncated → download again, or fall back (`references/reading.md`) |
| `N windows overlap data blocks that figwig cannot read in X: …` | a block that does not decompress, an unknown section type, overlapping or unsorted intervals → pybigtools, which sums overlaps |
| `N windows start before 0 or end past 2**32 - 1, such as chr1:-5-5.` | → `numpy.maximum(starts, 0)` |
| `starts must be integers, not float64.` | a pandas column that held a NaN → `.astype("int64")` |
| `chroms must have one name per start, or be a single name.` | |
| `out must be a writeable, C-contiguous float32 array of shape (n, width).` | a list of files needs `(n, len(files), width)` |
| `FileNotFoundError` (`BigWigReader`) or `cannot be read: No such file or directory` (`FigWigReader`) on an `https://` path | neither reads URLs → download first |
| `has been replaced or rewritten since this reader opened it` | the file at the path changed → open the reader again |
| `N windows are on chromosomes not in X: …` | no data there → `absent='zero'`; `1` against `chr1` → rename in the call |
| `takes 4 positional arguments but N were given` (`BigWigReader.read`, `FigWigReader.read`, `read_bigwig`, `read_figwig`) | since 0.4.0 everything after `width` is keyword-only → `tracks=`, `out=`, `n_jobs=` |

## Writing bigWigs

| Message | Cause → fix |
|---|---|
| `an earlier write failed, so the writer is closed and nothing was saved` | fix the first error and write the file again |
| `paths must be different files` | `write_bigwig` was given one path twice |
| `records missing … and … records` (`merge`), `--missing … differs from` (`bw2fw --append`) | a file records one `missing` → convert with the same `--missing` |
| `chromosome 'chr10' is written after 'chr9', but comes before it in chrom_sizes.` | calls not in `chrom_sizes` order (ENCODE's is name order) → loop over `writer.chrom_sizes`, or build `chrom_sizes` in writing order |
| `window 0 on 'chr1' starts at 50, before the end of what was written on it before, 101.` | → sort batches by position |
| `window 1 on 'chr1', at 5, starts before window 0 ends, at 10; they must not overlap.` | the full width counts even where values are `missing` or NaN → average overlaps, write single bases (`(n, 1)` values) or intervals |
| `window 0 on 'chr2' runs past the end of its chromosome, at 5000, where its values must be NaN.` | → set the values past the end to NaN |
| `chromosome 'chrX' is not one of the writer's chromosomes.` | → add it to `chrom_sizes`, or drop the items |
| `values must be finite or NaN, but … holds an infinite value.`, `… holds values outside float32's range.` | → replace or rescale; NaN leaves a base out |
| `values must have one row per start, of shape (n, width), not (n,); pass ends to write intervals.` | → `values[:, None]` for single bases, or `ends` |
| `values must have one channel per path, of shape (n, 1, width), not (n, width).` | a list of paths → one path, or `values[:, None]` |
| `values must hold one value per interval, of shape (n,), not …` | 2-D values with `ends` |
| `engine='libdeflate' needs the deflate package: pip install deflate.`, `engine='libdeflate' needs libdeflate's functions, which could not be loaded…` (Windows) | → the `fast` extra, or `engine='zlib'` |
| `level must be from 0 to 9 with engine 'zlib', not 12.` | zlib 0-9, libdeflate 0-12, isal 0-3 |
| `engine='isal' requires figwig[isal].` (reading) | → the `isal` extra, or `engine='auto'`, which reads with zlib without it |
| `engine must be 'auto', 'zlib' or 'isal', not 'libdeflate'.` (reading) | the reader's engines are the inflaters; libdeflate is a writer engine |
| `this BigWigWriter has been closed.` | `write` after `close` |

## figwig bam2bw and bam2fw

| Message | Cause → fix |
|---|---|
| `Filenames must end in one of .bam, .sam, .cram, .tsv, .tsv.gz, .bed, .bed.gz.` | → rename, `.txt.gz` to `.tsv.gz` |
| `-p/--parallel must be a number of cores, or negative to count back from the number of CPUs, not 0.` | → `-p 8`, or `-p -1` |
| `--mate_pairs only supports BAM/SAM/CRAM input files.` | → drop `-mp` on BED/tsv |
| `--coverage does not take --mate_pairs`, `argument -f/--fragments: not allowed with argument -c/--coverage`, `--barcode-column counts each cell's fragment ends; --coverage is not taken with it` | `-c` with a mode that fixes one position per read or pair, or with per-cell counting → one of `-c`, `-f`, `-3p`, `-mp` |
| the minus-strand bigWig is empty | BED/tsv has no strand → `-u` |
| `X encountered in input but not in FASTA/chrom sizes.` (with `-v`) | expected for decoys and unplaced contigs; otherwise a naming mismatch or the wrong assembly |
| `--barcode-column is a column number from 4`, `--barcode-column reads BED/tsv files of fragments, not X` | columns 1-3 are coordinates; a BAM has no barcode column |
| `the line '...' does not hold a chromosome, a start, an end and a barcode in column N` | too few columns, or a coordinate that is not an integer; there is no per-line fallback in cell mode |
| `N of the M lines of X (P%) are on ...`, `N of the M mapped reads of X (P%) are on chromosomes not in SIZES, and were left out: ...` | a warning, or `bam2fw`'s refusal when nothing is kept → expected for a few contigs; for most of the file, `22` against `chr22` (the message says so) or the wrong assembly: give the sizes the file was aligned to |
| `X is cut short, or is not a gzip file: ...`, `X ends without the empty block that ends a BGZF file, so it was cut short` | a truncated download; `--barcode-column` refuses it, and otherwise the second is a warning on stderr (`may have been cut short`), as a cut file counts only what is left → download the file again |
| `X cannot be decompressed, so it is damaged` | a damaged gzip file → download it again |
| `no fragment of X was counted: the file holds none`, `… none has a barcode in --cells` | an empty file, or only `#` lines; or barcodes spelled otherwise than in the file, such as without its `-1` suffix |
| `lists a barcode more than once`, `--cells lists N barcodes, more than the M ...`, `holds more than N barcodes, which is the most a file with M chromosomes can keep apart` | a duplicate row in `--cells`; too many cells for the key layout → give `--cells` the cells to keep, or fewer chromosomes in `-s` |

## figwig files

| Message | Cause → fix |
|---|---|
| `tracks must make up whole groups` | a `write` named some tracks of a group |
| `written again after the group of ... moved on from it`, `starts at ..., before the end of what was written on it before` | a group returned to an earlier chromosome, or items out of order across calls |
| `chromosome 'chr1' is written after 'chr2', but comes before it in chrom_sizes; in track order …` | track order takes each track's chromosomes in `chrom_sizes` order across calls → loop over `writer.chrom_sizes` |
| `a window may run past the end only where its values are NaN or 0` | |
| `track ... is uint16, and a value is ...`, `lies beyond float32's range` | a declared dtype the values do not fit → a wider one, or none |
| `values must be finite or NaN, but one is infinite`, `an integer lies beyond 2**53, which a figwig file cannot hold exactly` | in `write`, `write_sparse` or a bigWig given to `bw2fw` → clip or scale first |
| `entries ... both name base ...` | duplicate (track, position) entries in `write_sparse` → sum them first |
| `which an earlier call already wrote`, `was begun by write` | `write` and `write_sparse` on one tile in two calls |
| `came from another file, whose tracks cannot be written to` | `write` to a track `append` or `add_file` copied in |
| `falls in tile N of 'chr1', which the group of 'x' holds from the file it came from` | `write_sparse` to a tile a copied-in group already holds → put those entries in a new file, or write the file again with them |
| `is being appended to by another writer`, `changed as this writer opened it` | two `append=True` writers → wait for the first to close, and open the writer again |
| `FigWigWriter(...) was never closed, and its values were not written.` (a `ResourceWarning`; the path is left as it was) | a `write` without `close` or a `with` block → use `with` |
| `was written with order\|tile\|level ... where this writer has`, `was written with other chromosomes or lengths: it has ...` | `add_file` or `merge` of unlike files → `reorder` one, or `bw2fw -s` the same sizes |
| `none of the chromosomes of x.bw is in the sizes file: it has chr1, chr2, ... and the sizes have 1, 2, ...` | `bw2fw -s` with another assembly's sizes, or names without `chr` → a sizes file naming the bigWig's chromosomes |
| `X is compressed with gzip, and only BGZF is supported` | a BAM compressed with plain gzip → `gzip -dc x.bam \| bgzip > new.bam` |
| `figwig bam2fw: file does not contain alignment data`, `no BGZF EOF marker; file may be truncated` (pysam's words, passed on), `x.bam is not a file.` | the input is not a BAM, is cut short, or the path is wrong |
| `x.bam aligns to a chr1 of 249,250,621 bases, but the sizes give it 248,956,422: the reads and the sizes must be on one assembly`, `none of the chromosomes of x.bam is in the sizes` (`bam2fw` refuses; `figwig bam2bw: warning: ...` goes on, leaving the reads outside the sizes out) | `-s` is another assembly's sizes (hg19 reads, hg38 sizes) or another naming's → the assembly the BAM was aligned to |
| `the dense output would take ... GiB` | → `sparse=True`, `labels=`, fewer windows or `out=` |
| `to_scipy needs scipy`, `sparse='csr' needs scipy`, `sparse='csr' cannot be given with device=`, `to_scipy takes entries in host memory`, `scipy's sparse arrays do not support float16` | → `pip install "figwig[scipy]"`; read without `device=`; `dtype="float32"` |
| `a sum lies outside what ... holds`, `has values from ... to ..., which uint8 does not hold`, `pass dtype= to read as another type` | `dtype=` or `out=` too narrow or of another type |
| `... and cannot be read as uint16; pass cast='round'`, `a bigWig holds float32 values, which uint8 does not hold exactly`, `values read lie beyond +-65504, which float16 does not hold` | an integer `dtype=` of float values, or float16 of large ones → `cast="round"` caps and rounds; `return_counts=True` says how many |
| `values read are NaN, which int16 does not hold`, `keep_nan=True keeps NaN, which ... does not hold`, `missing is nan, which ...`, `oob is nan, which ... does not hold` | NaN into an integer `dtype=` → a float dtype, or `missing=0.0` / `oob=0.0` for a bigWig |
| `cast must be 'raise' or 'round'` | |
| `is not one of the file's chromosomes, 'chr1', ...` | the file holds only the chromosomes it was written with → `read(..., absent="zero")` reads such windows as 0 |
| `is not one of the reader's tracks`, `track 2 is out of range; there are 2 tracks` | a reader opened with `tracks=` indexes only the tracks it holds; `FigWigReader(path)` for the others |
| `no track has an attribute` | `select` with a key no track has; the message names the keys |
| `nan must be 'propagate', 'skip' or 'count'`, `nan= applies to sums: give bins too` | |
| `ends must hold one end per start`, `an interval's end is before its start`, `paired=True needs one track per interval` | `sums` arguments |
| `has no attribute 'read'`, `has no track with channel=...`, `are both channel=... of read=...` | `channels=`/`items=`: a track without the attribute, a missing item × channel, or two tracks for one |
| `keeps no summary of the group of`, `keeps no zoom level k of the group of` | the group's tile sums passed 256 MiB (in a file from figwig 0.2.0 or earlier, the whole file's); the file was written without `zooms=k` (`reader.zooms`) |
| `has been replaced or rewritten since this reader opened it`, `has been truncated` | a conversion or a closed append changed the file → open the reader again |
| `it is version ... of the format, and this figwig reads version 1`, `needs a feature this figwig does not know (bits ...)`, `its flags hold a bit this figwig does not know` | a newer figwig wrote it → upgrade |
| `... does not match its checksum` (tables, index, header, or a chunk with `verify=True`), `cannot be read as a figwig file`, `a chunk of ... cannot be read`, `is not a regular file` | damaged, truncated, crafted, or not a file; always `ValueError` |
| `exists; --append adds tracks to it, and --force writes over it`, `exists; --force writes over it` | a command onto an existing output |
| `... has no row for ... in its first column ... The table has one column; a table is tab-separated, or comma-separated with a .csv extension.` | a space-separated metadata table |
| `... has N rows for ... in its first column` | a metadata table with a repeated row, or with several files of one base name → one row per file, named by its path |
| `the output X is also an input` (`bw2fw`) | → another `-o`; `--force` does not allow it |
