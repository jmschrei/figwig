# Threads, memory and the first call

Speedups move with the CPU, the file and the load; the rules below are
stable, and the last section measures the numbers where they matter.

## Reading

- `n_jobs` is the most threads a read uses; a small read uses fewer. A bigWig
  read of a few dozen windows gets one or two, and 1,000 windows gain little past
  4. A figwig read takes one per 64 chunks it touches, or per 128 KB of them
  before compression. Read every window in one call where they fit: gains then
  continue to 8 to 32 threads, near 8 for sparse count tracks and to 32 for dense
  float ones.
- A reused reader beats a path, which re-reads the index on every call.
- In DataLoader workers pass `n_jobs=1`; `num_workers` is the parallelism.
- A read is slower than expected → it decodes whole groups and tiles
  (`references/figwig-writing.md`): the group holds tracks you do not read, the
  tile is much wider than the window, or a file in track order is read across
  many tracks.

## Writing

- bigWigs: gains end near 8 threads with libdeflate, and past 32 with zlib. Zoom
  levels add a pass over the data that can take several times the write itself.
- figwig files: aim for calls of a few hundred MB that cover whole tiles. The
  track-order writer and `bw2fw` stop gaining near 8 threads.
- `figwig bam2bw` and `bam2fw`: gains end near `-p 8`, except `-c` on a large
  sorted, indexed BAM, which gains to 32.

## Memory

- A dense output is `n × channels × width × itemsize`: 8,192 windows × 48
  tracks × 2,048 bases is 3.2 GB as float32. `out=` reuses one array.
- `sparse=True` costs about 65 bytes per entry at the peak, `sparse="csr"` 5 to 12;
  a `write_sparse` call about 60 per entry, so write a chromosome at a time.
- A `FigWigReader` keeps 21 bytes per tile of the genome for each group read.
- Sums in track order take a copy of the output per thread; position order none.
- A bigWig write's working memory does not grow with the size of a call. A
  `FigWigWriter` holds about 0.5 GB plus two to three times one call's values.
- `bam2bw` holds the reads of the largest chromosome of a sorted BAM, and of the
  whole file otherwise; `bam2fw` a sliding window of a sorted file
  (`references/converters.md`).
- Threads multiply across processes: 8 workers at `n_jobs=8` is 64
  threads. Keep processes × `n_jobs` within the free cores, and set
  `OPENBLAS_NUM_THREADS=1` for many short processes (numpy's OpenBLAS
  otherwise starts a thread per CPU at import).

## The first call

The first call in a fresh environment compiles numba kernels, printing nothing: a
second or two for the bigWig reader and `figwig bam2bw`, about 20 s for the first
dense figwig read and up to 20 s more for each further kind (sparse, another output
dtype, sums, `read_entries`), a few seconds for a track-order read or a write. numba
caches them next to the installed package, or in the user's cache directory where
that is read-only (`NUMBA_CACHE_DIR` chooses another), and later processes load them
in a fraction of a second. Make a small call of each kind in one process before
timing and before starting DataLoader workers or `pytest -n`, which would otherwise
each compile the same kernels.

## Measuring on the target machine

```python
import time
import numpy
from figwig import BigWigReader

bw = BigWigReader("signal.bw")
chroms = numpy.full(10_000, "chr1")
starts = numpy.random.default_rng(0).integers(0, 200_000_000, 10_000)
bw.read(chroms[:100], starts[:100], 1000)   # loads the kernels and the index
for n_jobs in (1, 2, 4, 8, 16):
	start = time.perf_counter()
	bw.read(chroms, starts, 1000, n_jobs=n_jobs)
	print(n_jobs, round(time.perf_counter() - start, 3))
```

Use the real window count and width, and `FigWigReader` the same way. The
repository's `benchmarks/compare_readers.py`, `compare_writers.py` and
`compare_formats.py` time figwig against the other libraries and formats.
