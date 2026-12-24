# figwig.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""figwig files: many per-base tracks in one file, read in windows.

A figwig file holds the per-base values of any number of tracks over one
genome, with a JSON record of attributes for each track and for the file,
and is read the way `BigWigReader` reads a bigWig: many windows of one
width at a time, into one array of shape (windows, tracks, width), or as a
sparse list of the nonzero bases, or summed per label of each track, or
summed per bin of each window.

A file is written in one of two orders. In position order, every track is
cut on one grid of tiles of `tile` bases, so a window's tiles are found by
division rather than by a tree search; the tiles of a group of tracks at
one position are one chunk, so a window read decodes each chunk once for
every track in it; a chunk whose values are all zero takes no space; and
the other chunks hold their values densely, as nonzero bases per track, as
runs of one value, or as a sparse matrix of the tracks present, in the
narrowest integer that holds them. That is the order for reading windows
across many tracks. In track order, each track's nonzero bases lie in
blocks per chromosome, so one track's values over the genome are a few
slices, and a window read searches each requested track's blocks. That is
the order for reading a few of many tracks, such as cells of a single-cell
experiment.

The file is, in order: a 128-byte header; the chunks or blocks, as they
were written; the chromosome table; a table of each track's sum, nonzero
bases, minimum and maximum; the metadata, a JSON document holding the
genome, the file's attributes and every track's record; and the index, one
record per group of tracks holding, in position order, the runs of tiles
that lie back to back in the file and, deflated, the kind byte and the
compressed and uncompressed sizes of every tile that holds values, and in
track order the blocks of each track. `_figwig_kernels` describes the
chunks and blocks; `docs/format.rst` gives every field.
"""

from __future__ import annotations

import contextlib
import bisect
import collections
import ctypes
import errno
import itertools
import json
import os
import stat
import struct
import tempfile
import threading
import warnings
import zlib

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from typing import NamedTuple
from typing import TYPE_CHECKING

import numpy

from ._cast import _HALF as _CAST_HALF
from ._cast import _INTEGER as _CAST_INTEGER
from ._cast import _Conversion
from ._cast import _cast_values
from ._cast import _check_cast
from ._cast import _check_dtype
from ._csr import _ASSEMBLE_PER_THREAD
from ._csr import _CSR_BATCH_BYTES
from ._csr import _CSR_BLOCK_BYTES
from ._csr import _Store
from ._csr import _assemble
from ._csr import _csr_blocks
from ._csr import _csr_tiles
from ._figwig_kernels import _BLOCK_ENTRIES
from ._figwig_kernels import _CRC_TABLES
from ._figwig_kernels import _crcs_of
from ._figwig_kernels import _crcs_of_libdeflate
from ._figwig_kernels import _deflate_live
from ._figwig_kernels import _entries_plan
from ._figwig_kernels import _entries_task
from ._figwig_kernels import _entry_ranges
from ._figwig_kernels import _key_segments
from ._figwig_kernels import _fold_batch
from ._figwig_kernels import _fold_exact
from ._figwig_kernels import _any_infinite
from ._figwig_kernels import _fit_flags
from ._figwig_kernels import _gather_block
from ._figwig_kernels import _value_range
from ._figwig_kernels import _declared_ranges
from ._figwig_kernels import _tile_cuts
from ._figwig_kernels import _CODE_MASK
from ._figwig_kernels import _CODE_SHIFT
from ._figwig_kernels import _F64
from ._figwig_kernels import _FLAG_FRACTION
from ._figwig_kernels import _FLAG_OVERFLOW
from ._figwig_kernels import _FLAG_WIDE
from ._figwig_kernels import _FLOAT32
from ._figwig_kernels import _FLOAT64
from ._figwig_kernels import _INTEGER
from ._figwig_kernels import _KIND_MASK
from ._figwig_kernels import _RUNS
from ._figwig_kernels import _STORED
from ._figwig_kernels import _check_blocks
from ._figwig_kernels import _check_chunks
from ._figwig_kernels import _encode_tracks_blocks
from ._figwig_kernels import _tracks_tile_sums
from ._figwig_kernels import _encode_dense_tiles
from ._figwig_kernels import _encode_pieces
from ._figwig_kernels import _encode_tiles
from ._figwig_kernels import _entry_decode
from ._figwig_kernels import _entry_gather
from ._figwig_kernels import _entry_keys
from ._figwig_kernels import _inflate_chunks
from ._figwig_kernels import _batch_cuts
from ._figwig_kernels import _bucket_ascending
from ._figwig_kernels import _bucket_counts
from ._figwig_kernels import _bucket_scatter
from ._figwig_kernels import _bucket_starts
from ._figwig_kernels import _bucket_sort
from ._figwig_kernels import _inflate_chunks_libdeflate
from ._figwig_kernels import _pread_runs
from ._figwig_kernels import _list_tiles
from ._figwig_kernels import _read_blocks
from ._figwig_kernels import _read_tiles
from ._figwig_kernels import _check_chunks_few
from ._figwig_kernels import _load_chunks
from ._figwig_kernels import _read_groups
from ._figwig_kernels import _radix_counts
from ._figwig_kernels import _radix_scatter
from ._figwig_kernels import _radix_scatter_values
from ._figwig_kernels import _radix_starts
from ._kernels import _compiled
from ._kernels import _libc_pread
from ._kernels import _libdeflate
from ._kernels import _libdeflate_crc32
from ._kernels import _libdeflate_inflate
from ._kernels import _pread
from ._kernels import _pread_into
from ._kernels import _zlib_uncompress
from .bigwig import _check_n_jobs
from .bigwig import _chrom_codes
from .bigwig import _ForkLock
from .bigwig import _Windows
from .writer import _FAILED
from .writer import _all_or_nothing
from .writer import _check_chrom_sizes
from .writer import _check_engine
from .writer import _compress_blocks
from .writer import _temporary_path
from . import _summary_index
from ._summary_index import _Layout
from ._summary_index import _SummaryIndex
from ._summary_index import _SummaryIndexError
from ._summary_index import _SummaryIndexReader
from ._summary_index import _merge_ranges

if TYPE_CHECKING:
	import scipy.sparse


_FIGWIG_MAGIC = int.from_bytes(b'FIGW', 'little')
_VERSION = 1
_CODEC_NONE, _CODEC_ZLIB = 0, 1
_FLAG_TRACKS = 1
_ORDERS = {'positions': 'positions', 'csc': 'positions', 'tracks': 'tracks',
	'csr': 'tracks'}

# Tiles are a power of two of bases from 16 to 65536, so that a sparse
# chunk's offsets fit uint16; a group's chunk must fit a uint32 size, so a
# group holds fewer than 2**29 values per chunk, whose float64 values take
# fewer than 2**32 bytes; and a genome's tiles are capped so that an index
# stays a few hundred megabytes at most.
_MIN_TILE, _MAX_TILE = 16, 65536
_DEFAULT_TILE = 16384
_DEFAULT_GROUPS = 8
_MAX_GROUP_BASES = (1 << 29) - 1
_MAX_TILES = 1 << 26

# The largest double that float32 rounds to 0: half its smallest subnormal.
_FLOAT32_ZERO = 2.0**-150
_MAX_NAME_BYTES = 65535
_MAX_CHROM_LENGTH = 2 ** 32 - 1

# The most bytes of chunks before compression that one task encodes or
# decodes, the most and the fewest chunks one read task takes, how many
# tasks each thread of a write should get, the chunks a read needs per
# thread before it uses another, the most bytes a dense read allocates
# before asking for a sparse or summed one instead, and the most bytes of
# scratch a read task decodes a chunk into.
_BATCH_BYTES = 1 << 25
_BATCH_CHUNKS = 256
_MIN_BATCH_CHUNKS = 4
_BATCHES_PER_THREAD = 8
# Batches per thread a read of few large chunks is cut into, and the bytes
# of dense tiles one task of a write call takes: enough tasks for every
# thread, few enough that each one's planning, dispatch and bookkeeping,
# 0.1 to 0.4 ms on the calling thread, stays small. A call of three dense
# float tracks over 4 Mb was two tasks whatever the pool's size, and 32
# threads wrote it no faster than 8; cut into tasks of a tile each it was
# slower again, from the bookkeeping.
_READ_BATCHES_PER_THREAD = 2
_WRITE_TASK_BYTES = 1 << 22
_ENTRIES_PER_BATCH = 1 << 20
_CHUNKS_PER_THREAD = 64
_THREAD_CHUNK_BYTES = 1 << 17
# A position-order read takes no more threads than one per _THREAD_READ_BYTES
# of its chunks and per _THREAD_OUT_BYTES of a dense output, but at least
# _MIN_READ_THREADS where it asked for that many.
_THREAD_READ_BYTES = 1 << 18
_THREAD_OUT_BYTES = 1 << 21
_MIN_READ_THREADS = 4

# A read of several groups cuts a group's batches from its own share of the
# threads, or where that is smaller, from the whole read's share, up to this
# many bytes a thread.
_GROUP_BATCH_BYTES = 1 << 17
_SPLIT_PAIRS = 1024
_MAX_DENSE_BYTES = 1 << 33
_SCRATCH_BYTES = 1 << 28

# The most bits a pass of write_sparse's radix sort takes from its keys, and
# the entries from which its passes are cut among the pool's threads.
_RADIX_BITS = 16
_RADIX_PARALLEL = 1 << 18

# The most bytes that a write_sparse pass cut into parts on the pool takes
# in rows of its own, one per part (the tracks present, declared ranges).
_PRESENT_BYTES = 1 << 26

# write_sparse sorts its keys by numpy's merge sort, not the radix sort,
# where they hold at most _MERGE_RUNS descents, or on one thread where at
# most one in _MERGE_FAR is below the key _MERGE_REACH before it and either
# at most one in _MERGE_DESCENTS is below the key before it or there are
# fewer than _MERGE_SMALL keys.
_MERGE_RUNS = 8
_MERGE_REACH = 4096
_MERGE_FAR = 16
_MERGE_DESCENTS = 64
_MERGE_SMALL = 1 << 14

# A read of fewer than one in _FEW_TRACKS of a group's tracks passes over
# the chunks that none of them is in, and checks only those tracks' bytes.
_FEW_TRACKS = 16
_NO_PAIRS = numpy.zeros(0, dtype=numpy.int64)

# A read's planner cuts a group's chunks into batches in Python up to this
# many chunks, where the kernel's call costs more than the loop.
_PLAN_LOOP_CHUNKS = 8

# The entries of a sparse read from which its counting sort takes another
# thread, and the bytes per entry its threads' rows of buckets past the
# first may take.
_GATHER_PER_THREAD = 1 << 18
_GATHER_ROW_BYTES = 1

# read_entries reads chromosomes together while a sparse read's sort key of
# window, track and offset stays below _SPARSE_KEYS, and its plan holds at
# most _ENTRIES_PAIRS (tile, group) pairs or one chromosome's.
_SPARSE_KEYS = 1 << 63
_ENTRIES_PAIRS = 1 << 20

# A group keeps each of its tracks' sum over every tile, for summaries
# without a read of the chunks, when those sums take at most this many bytes.
_SUMMARY_BYTES = 1 << 28
# The writer holds the groups' tile sums in memory up to this many bytes and
# spills them to a temporary file beyond it.
_SUMMARY_SPILL_BYTES = 1 << 30
_SpilledSums = collections.namedtuple('_SpilledSums', 'offset n tracks')
# A reader keeps the tile sums it has inflated, the least recently read
# dropped first, up to this many bytes.
_SUMMARY_CACHE_BYTES = 1 << 30
_PAIRED_TRACKS = 16  # distinct tracks per read of paired sums
_INTERVAL_BYTES = 1 << 21  # an interval encoding task's buffer, at least
_POOL_BYTES = 1 << 20  # chunk bytes of a read of one task per group for the pool
_JSON_TRACKS = 4096  # tracks per check that their attributes are JSON
_PACK_ENTRIES = 1 << 16  # entries per entries task, at least, when packed
_INDEX_POOL_TILES = 1 << 17  # tiles or blocks of a group index that starts threads
_SLICED_RUN_TILES = 256  # tiles per run of an index laid out a run at a time
_INDEX_THREADS = 8  # threads that load group indexes at once, at most
_SPLIT_TILES = 4  # tiles of a part of a long binned window, at least
_SPLIT_BYTES = 1 << 21  # chunk bytes of a part of a long binned window, at least
_BLOCK_JOB_ENTRIES = 1 << 20  # entries a writer without a pool encodes at once
_BLOCK_TASK_ENTRIES = 1 << 18  # entries of a packed task of tracks' blocks, at most
_PLAN_PAIRS = 1 << 22  # (window, run) pairs a track-order plan takes at once
_PAIRED_TILES = 4  # tiles per interval of paired sums read at once, on average
_PACK_ROWS = 1 << 14  # tracks of a packed entries task's pieces, at most
_ENTRIES_GO_BYTES = _BATCH_BYTES  # an entries task's buffer, less one tile
_COPY_ON_POOL = 1 << 22  # bytes of a write's block above which its copy is made on the pool
_COPY_PART_BYTES = 1 << 21  # bytes of such a copy per part, at least
_GATHER_BASES = 1 << 16  # bases of a row per piece of such a copy
_COPY_WAVE_BYTES = 1 << 22  # bytes of a write's copies per thread in a wave
_CHECK_PART_BYTES = 1 << 25  # bytes of a write's values per part of a check, at least
_SPOOL_BYTES = 1 << 26  # bytes a writer queues for its writes' thread, at most
_SPOOL_THREADS = 'figwig-writes'

# Whether a tile whose few tracks have values may be stored as a matrix
# chunk, which a compressed file chooses only when the sparse chunk's
# per-track counts, mostly zero, would not deflate to less.
_MATRIX_CHUNKS = True

_DTYPES = ('uint8', 'uint16', 'uint32', 'int8', 'int16', 'int32', 'float32',
	'float64')
_RESERVED = ('name', 'dtype', 'group')
_CLASSES = {'float32': _FLOAT32, 'float64': _FLOAT64}

_HEADER = numpy.dtype([('magic', '<u4'), ('version', '<u2'), ('flags', '<u2'),
	('tile', '<u4'), ('codec', '<u2'), ('level', '<u2'), ('n_chroms', '<u4'),
	('n_tracks', '<u4'), ('n_groups', '<u4'), ('tables_crc', '<u4'),
	('chroms', '<u8'), ('tracks', '<u8'), ('index', '<u8'), ('data', '<u8'),
	('metadata', '<u8'), ('metadata_length', '<u8'), ('zooms', '<u8'),
	('length', '<u8'), ('required', '<u4'), ('optional', '<u4'),
	('header_crc', '<u4'), ('padding', 'V20')])
# Feature bits a reader must know to read the file (`required`) or may
# ignore (`optional`). No required bit is defined, so a reader refuses any
# set. Optional bit 0 announces each group's zoom section, bit 1 the
# regional summary index (`_summary_index.OPTIONAL_BIT`); other optional
# bits are ignored.
_KNOWN_REQUIRED = 0
_OPTIONAL_ZOOMS = 1
_MAX_ZOOMS = 12  # levels, each 4 times coarser than the last
# The metadata keys the format itself writes; any other key of a file's
# metadata is kept as it is through an append.
_METADATA_KEYS = ('figwig', 'genome', 'attributes', 'order', 'tracks')
_STATS = numpy.dtype([('sum', '<f8'), ('nonzero', '<u8'), ('min', '<f8'),
	('max', '<f8')])
_RUN = numpy.dtype([('first', '<u8'), ('last', '<u8'), ('offset', '<u8'),
	('bytes', '<u8')])
_BLOCK = numpy.dtype([('chrom', '<u4'), ('first', '<u4'), ('last', '<u4'),
	('n', '<u4'), ('offset', '<u8'), ('size', '<u4'), ('raw', '<u4'),
	('kind', '<u4'), ('crc', '<u4')])
_LIVE = numpy.dtype([('tile', '<u4'), ('kind', 'u1'), ('size', '<u4'),
	('raw', '<u4'), ('crc', '<u4')])
_LIVE_FIELDS = ('tile', 'kind', 'size', 'raw', 'crc')


def _csr_array(asker):
	"""scipy's CSR class, for `asker`, what in the call needs it."""

	try:
		from scipy.sparse import csr_array
	except ImportError as e:
		raise ImportError("{} needs scipy: install figwig[scipy].".format(
			asker)) from e
	return csr_array


def _check_csr_dtype(dtype):
	if dtype == numpy.float16:
		raise ValueError("scipy's sparse arrays do not support float16; read "
			"with dtype='float32'.")


def _index_dtype(largest):
	"""The type of a CSR matrix's indices, none of them above `largest`."""

	return numpy.int32 if largest <= numpy.iinfo(numpy.int32).max else \
		numpy.int64


class SparseWindows(NamedTuple):
	"""The nonzero bases of a read of windows, as entries.

	Entry k is base offsets[k] of window rows[k] in channel channels[k], with
	the value values[k]. `shape` is (windows, channels, width), the shape of
	the dense array the same read would give. Entries are sorted by row,
	channel and offset. `to_scipy` gives them as a scipy matrix with a row
	per window, and `torch.sparse_coo_tensor` takes them as they are.
	"""

	rows: numpy.ndarray
	channels: numpy.ndarray
	offsets: numpy.ndarray
	values: numpy.ndarray
	shape: tuple

	def to_scipy(self) -> scipy.sparse.csr_array:
		"""The entries as a scipy CSR matrix with one row per window.

		Row j is window j with its channels laid end to end, so that base b
		of channel c is column c * width + b, and the matrix equals the
		dense read reshaped to (windows, channels * width). A window without
		entries is an empty row, and a NaN value is an entry. A base past
		the end of its chromosome has no entry and so reads as 0, where a
		dense read into a float type gives NaN. A read with `sparse='csr'`
		gives the same matrix without holding the entries.

		The entries are already in the matrix's order, so nothing is sorted,
		and the matrix's data is `values` itself, not a copy. Its indices are
		int32 where they fit and int64 otherwise. scipy has no arithmetic for
		float16, so entries read as float16 raise.

		Returns
		-------
		X: scipy.sparse.csr_array, shape=(windows, channels * width)
			The value of every base of every window, of the dtype of `values`.
		"""

		csr_array = _csr_array("to_scipy")
		if not isinstance(self.values, numpy.ndarray):
			raise TypeError("to_scipy takes entries in host memory, not {}; read "
				"without device=.".format(type(self.values).__name__))
		_check_csr_dtype(self.values.dtype)

		n, n_channels, width = self.shape
		index = _index_dtype(max(n_channels * width, len(self.values)))
		columns = (self.channels * width + self.offsets).astype(index)
		bounds = numpy.searchsorted(self.rows, numpy.arange(n + 1)).astype(index)
		return csr_array((self.values, columns, bounds), shape=(n, n_channels *
			width))


class SparseEntries(NamedTuple):
	"""The nonzero bases of tracks over chromosomes, as entries.

	Entry k is base positions[k] of chromosome chroms[k], an index into the
	reader's `chrom_sizes`, in track tracks[k], an index into its `tracks`,
	with the value values[k]. Entries are sorted by chromosome, track and
	position.
	"""

	chroms: numpy.ndarray
	positions: numpy.ndarray
	tracks: numpy.ndarray
	values: numpy.ndarray


def _check_tile(tile):
	if isinstance(tile, bool) or not isinstance(tile, (int, numpy.integer)):
		raise TypeError("tile must be an integer.")
	if not _MIN_TILE <= tile <= _MAX_TILE or tile & (tile - 1) != 0:
		raise ValueError("tile must be a power of two from {} to {}, not {}."
			.format(_MIN_TILE, _MAX_TILE, tile))

	return int(tile)


def _check_order(order):
	if not isinstance(order, str) or order not in _ORDERS:
		raise ValueError("order must be 'positions' (or 'csc') or 'tracks' (or "
			"'csr'), not {!r}.".format(order))

	return _ORDERS[order]


def _json(document, what):
	"""`document` as JSON, or a TypeError or ValueError saying why not; NaN
	and infinities are refused, since they are not JSON."""

	try:
		return json.dumps(document, allow_nan=False)
	except TypeError as e:
		raise TypeError("{} must be JSON serializable: {}".format(what, e)) \
			from None
	except ValueError:
		raise ValueError("{} must be JSON serializable: NaN and infinity are not "
			"JSON.".format(what)) from None


def _check_tracks(tracks, empty_ok=False):
	"""The `tracks` argument as a list of dicts with a `name`, a `dtype` that
	may be None, and the attributes given."""

	if tracks is None and empty_ok:
		tracks = []
	if isinstance(tracks, (str, dict)) or not hasattr(tracks, '__iter__'):
		raise TypeError("tracks must be a list of names or of dicts, not {}."
			.format(type(tracks).__name__))

	records, names = [], set()
	try:
		_check_each_track(tracks, records, names)
	except (TypeError, ValueError):
		# An earlier track whose attributes are not JSON is reported first,
		# as checking each track in turn finds it.
		_json_each(records)
		raise
	# The attributes are checked as JSON a slice of tracks at a time, and
	# each in turn only when a slice fails, to name the track.
	for a in range(0, len(records), _JSON_TRACKS):
		try:
			json.dumps(records[a:a + _JSON_TRACKS], allow_nan=False)
		except (TypeError, ValueError):
			_json_each(records)

	if len(records) == 0 and not empty_ok:
		raise ValueError("tracks must hold at least one track.")

	return records


def _json_each(records):
	"""Raise the error of the first track whose attributes are not JSON."""

	for track in records:
		_json(track, "the attributes of track {!r}".format(track['name']))


def _check_each_track(tracks, records, names):
	"""Check each track, appending its record to `records` and its name to
	`names`, all but the JSON of its attributes."""

	# A dtype is looked up once for each distinct value given, since numpy
	# takes microseconds a lookup and a file may hold a track per cell.
	known = {}
	for track in tracks:
		if isinstance(track, str):
			track = {'name': track}
		elif isinstance(track, dict):
			track = dict(track)
		else:
			raise TypeError("each track must be a name or a dict, not {}.".format(
				type(track).__name__))

		name = track.get('name')
		if not isinstance(name, str) or len(name) == 0:
			raise ValueError("each track needs a non-empty string 'name', not "
				"{!r}.".format(name))
		if name in names:
			raise ValueError("track {!r} is named twice.".format(name))
		if 'group' in track:
			raise ValueError("track {!r} has a 'group' key, which the writer "
				"assigns from `groups`.".format(name))

		dtype = track.get('dtype')
		if dtype is not None:
			try:
				found = known.get(dtype)
			except TypeError:
				found = None
			if found is None:
				try:
					found = numpy.dtype(dtype).name
				except TypeError:
					raise TypeError("the dtype of track {!r} is not a dtype: {!r}."
						.format(name, dtype)) from None
				try:
					known[dtype] = found
				except TypeError:
					pass
			dtype = found
			if dtype not in _DTYPES:
				raise ValueError("the dtype of track {!r} must be one of {}, not "
					"{!r}.".format(name, ', '.join(_DTYPES), dtype))

		track['dtype'] = dtype
		records.append(track)
		names.add(name)


def _check_groups(groups, tracks):
	"""The group of each track, as a list of arrays of track ids, each in
	the file's track order, which is the order a group's tracks take in
	its chunks."""

	n = len(tracks)
	if groups is None:
		groups = _DEFAULT_GROUPS

	if isinstance(groups, bool):
		raise TypeError("groups must be an integer or a list of lists of names.")
	if isinstance(groups, (int, numpy.integer)):
		if groups < 1:
			raise ValueError("groups must be at least 1 when it is a number of "
				"tracks per group.")
		return [numpy.arange(a, min(n, a + int(groups))) for a in range(0, n,
			int(groups))]

	ids = {track['name']: i for i, track in enumerate(tracks)}
	try:
		members = [None if isinstance(group, str) else list(group) for group in
			groups]
	except TypeError:
		members = [None]
	if None in members:
		raise TypeError("groups must be an integer or a list of lists of names.")

	# Every member is looked up at once, and the first error in the order
	# of the groups and their members is raised: an empty group, a name
	# that is not a track's, or a track named before.
	names = [name for group in members for name in group]
	index = numpy.fromiter(map(ids.get, names, itertools.repeat(-1)),
		dtype=numpy.int64, count=len(names))
	sizes = numpy.array([len(group) for group in members], dtype=numpy.int64)
	firsts = numpy.concatenate([[0], numpy.cumsum(sizes)])
	known = index >= 0
	repeated = numpy.zeros(len(index), dtype=numpy.bool_)
	if known.any():
		_, first = numpy.unique(index[known], return_index=True)
		repeated[numpy.flatnonzero(known)] = True
		repeated[numpy.flatnonzero(known)[first]] = False
	bad = numpy.flatnonzero(~known | repeated)
	empty = numpy.flatnonzero(sizes == 0)
	at = int(bad[0]) if len(bad) else len(index)
	if len(empty) and firsts[empty[0]] <= at:
		raise ValueError("a group must hold at least one track.")
	if at < len(index):
		if not known[at]:
			raise ValueError("group member {!r} is not one of the tracks."
				.format(names[at]))
		raise ValueError("track {!r} is in two groups.".format(names[at]))

	if len(index) != n:
		seen = numpy.zeros(n, dtype=numpy.bool_)
		seen[index] = True
		raise ValueError("every track must be in a group; {!r} is not.".format(
			tracks[int(numpy.argmin(seen))]['name']))

	return [numpy.sort(index[a:b]) for a, b in zip(firsts[:-1], firsts[1:])]


def _check_attributes(attributes):
	if attributes is None:
		return {}
	if not isinstance(attributes, dict):
		raise TypeError("attributes must be a dict, not {}.".format(
			type(attributes).__name__))

	_json(attributes, "attributes")
	return dict(attributes)


def _tile_offsets(lengths, tile):
	"""The first tile of each chromosome in the file's tile numbering, and
	the number of tiles in all."""

	counts = (lengths + tile - 1) // tile
	offsets = numpy.concatenate([[0], numpy.cumsum(counts)])
	return offsets[:-1], int(offsets[-1])


def _zoom_grid(lengths, tile, factor):
	"""The first bin of each chromosome at a zoom level of `factor` tiles
	per bin, and the number of bins in all: a chromosome of n tiles has
	ceil(n / factor) bins, and a bin never crosses a chromosome."""

	counts = -(-((lengths + tile - 1) // tile) // factor)
	offsets = numpy.concatenate([[0], numpy.cumsum(counts)])
	return offsets[:-1], int(offsets[-1])


def _check_zooms(zooms):
	if isinstance(zooms, bool) or not isinstance(zooms, (int, numpy.integer)):
		raise TypeError("zooms must be an integer, the number of zoom levels, "
			"not {}.".format(type(zooms).__name__))
	if not 0 <= zooms <= _MAX_ZOOMS:
		raise ValueError("zooms must be from 0 to {}, not {}.".format(_MAX_ZOOMS,
			zooms))
	return int(zooms)


def _infer_dtype(nonzero, low, high, flags):
	"""The narrowest dtype that holds a track's values: float32 for a
	fraction, float64 for an integer beyond int32 and uint32, which float32
	would round, and otherwise the narrowest integer type."""

	flags = int(flags)
	if flags & _FLAG_FRACTION:
		return 'float32'
	if flags & _FLAG_WIDE:
		return 'float64'
	if nonzero == 0:
		return 'uint8'
	if low >= 0:
		return 'uint8' if high <= 255 else 'uint16' if high <= 65535 else \
			'uint32'
	if low >= -128 and high <= 127:
		return 'int8'
	if low >= -32768 and high <= 32767:
		return 'int16'
	if high <= 2147483647:
		return 'int32'
	return 'float64'


def _infer_dtypes(stats):
	"""`_infer_dtype` of each row of a (tracks, 6) statistics array, at
	once, as indices into _INFERRED."""

	nonzero, low, high = stats[:, 1], stats[:, 2], stats[:, 3]
	flags = stats[:, 4].astype(numpy.int64)
	signed = numpy.select([(low >= -128) & (high <= 127), (low >= -32768) & (
		high <= 32767), high <= 2147483647], [1, 2, 3], 4)
	code = numpy.select([(flags & _FLAG_FRACTION) > 0, (flags & _FLAG_WIDE) > 0,
		nonzero == 0, (low >= 0) & (high <= 255), (low >= 0) & (high <= 65535),
		low >= 0], [5, 4, 0, 0, 6, 7], signed)
	return code


_INFERRED = ('uint8', 'int8', 'int16', 'int32', 'float64', 'float32', 'uint16',
	'uint32')


def _positions(positions, name, copy=True):
	"""`positions` as a 1-D int64 array, the array itself when it is one
	and `copy` is off."""

	positions = numpy.asarray(positions)
	if positions.ndim != 1:
		raise ValueError("{} must be one-dimensional, not of shape {}: give one "
			"per window, as a list or array.".format(name, positions.shape))
	if positions.size and positions.dtype.kind not in 'iu':
		raise TypeError("{} must be integers, not {}.".format(name,
			positions.dtype))

	return positions.astype(numpy.int64, copy=copy)


def _track_indices(tracks, track_ids, n_tracks, whose):
	"""The tracks `tracks` names, by name or index, one or a list, as (ids,
	whether one track was named); `whose` says whose tracks they are in a
	message."""

	single = isinstance(tracks, (str, int, numpy.integer)) and not isinstance(
		tracks, bool)
	items = [tracks] if single else tracks
	if isinstance(items, (str, dict)) or not hasattr(items, '__iter__'):
		raise TypeError("tracks must be a name, an index, or a list of them, "
			"not {}.".format(type(tracks).__name__))

	# An array of indices, as a contact map's rows are read, is checked at
	# once; the first out of range is the one named.
	if isinstance(items, numpy.ndarray) and items.ndim == 1 and \
			items.dtype.kind in 'iu':
		outside = (items < 0) | (items >= n_tracks)
		if outside.any():
			raise ValueError("track {} is out of range; there are {} tracks."
				.format(items[int(numpy.argmax(outside))], n_tracks))
		return items.astype(numpy.int64), single

	ids = []
	for item in items:
		if isinstance(item, str):
			if item not in track_ids:
				raise ValueError("{!r} is not one of {} tracks.".format(item, whose))
			ids.append(track_ids[item])
		elif isinstance(item, (int, numpy.integer)) and not isinstance(item,
				bool):
			if not 0 <= item < n_tracks:
				raise ValueError("track {} is out of range; there are {} tracks."
					.format(item, n_tracks))
			ids.append(int(item))
		else:
			raise TypeError("tracks must be names or indices, not {}.".format(
				type(item).__name__))
	return numpy.array(ids, dtype=numpy.int64), single


def _check_exact(values, pool=None, parts=1):
	"""Raise for a 64-bit integer array with a value beyond 2**53, which
	float64, and so the file, cannot hold exactly, and for an infinite
	value, which no figwig file holds: a base is a finite value or NaN. A
	native C-contiguous array is checked in `parts` pieces on the pool."""

	values = numpy.asarray(values)
	split = pool is not None and parts > 1 and values.ndim >= 1 and \
		values.dtype.isnative and values.flags.c_contiguous
	if values.dtype.kind in 'iu' and values.dtype.itemsize == 8 and values.size:
		if split:
			flat = values.reshape(-1)
			cuts = numpy.arange(parts + 1, dtype=numpy.int64) * len(flat) // parts
			found = [None] * parts
			_each(pool, parts, lambda c: found.__setitem__(c, _value_range(flat,
				cuts[c], cuts[c + 1])))
			low, high = min(int(f[0]) for f in found), max(int(f[1]) for f in found)
		else:
			low, high = int(values.min()), int(values.max())
		if high > 2 ** 53 or low < -2 ** 53:
			raise ValueError("an integer lies beyond 2**53, which a figwig file "
				"cannot hold exactly; scale or clip the values first.")
	if values.dtype.kind == 'f' and values.size and _has_infinity(values, pool if
			split else None, parts):
		raise ValueError("values must be finite or NaN, but one is infinite; "
			"clip the values first.")


def _has_infinity(values, pool=None, parts=1):
	"""Whether a float array holds an infinite value: one pass of a kernel
	over a C-contiguous float32 or float64 array, without the boolean array
	`numpy.isinf` makes, in `parts` pieces on the pool when given one, and
	numpy's test for anything else."""

	if values.dtype.char in 'fd' and values.dtype.isnative and \
			values.flags.c_contiguous:
		flat = values.reshape(-1)
		if pool is None or parts == 1:
			return bool(_any_infinite(flat))
		cuts = numpy.arange(parts + 1, dtype=numpy.int64) * len(flat) // parts
		found = [False] * parts
		_each(pool, parts, lambda c: found.__setitem__(c, bool(_any_infinite(flat[
			cuts[c]:cuts[c + 1]]))))
		return any(found)
	return bool(numpy.isinf(values).any())


def _check_values_fit(name, dtype, values):
	"""Raise if the values of a track with a declared dtype do not fit it."""

	if dtype is None or dtype in ('float32', 'float64'):
		return

	block = values.astype(numpy.float64, copy=False)
	if numpy.isnan(block).any():
		raise ValueError("track {!r} is {}, and a value is NaN.".format(name,
			dtype))
	if (block != numpy.floor(block)).any():
		raise ValueError("track {!r} is {}, and a value is not an integer."
			.format(name, dtype))

	info = numpy.iinfo(dtype)
	if block.size and (block.min() < info.min or block.max() > info.max):
		raise ValueError("track {!r} is {}, and a value is outside {} to {}."
			.format(name, dtype, info.min, info.max))


def _kernel_values(dtype):
	"""Whether a compiled pass takes values of this dtype as they are:
	native integers and float32 or float64, not float16 or longdouble."""

	return dtype.isnative and (dtype.kind in 'iu' and dtype.itemsize in (1, 2, 4,
		8) or dtype.char in 'fd')


def _header_crc(header_bytes):
	"""The CRC-32 of a header's 128 bytes with its own CRC field as 0."""

	at = _HEADER.fields['header_crc'][1]
	return zlib.crc32(header_bytes[:at] + bytes(4) + header_bytes[at + 4:])


def _chromosome_difference(theirs, ours):
	"""How two chromosome tables differ, in a few words."""

	only_theirs = [name for name in theirs if name not in ours]
	only_ours = [name for name in ours if name not in theirs]
	lengths = [name for name in theirs if name in ours and theirs[name] !=
		ours[name]]
	parts = []
	if only_theirs:
		parts.append("it has {} the writer lacks, such as {!r}".format(
			"{} chromosomes".format(len(only_theirs)) if len(only_theirs) > 1
			else "a chromosome", only_theirs[0]))
	if only_ours:
		parts.append("it lacks {} the writer has, such as {!r}".format(
			"{} chromosomes".format(len(only_ours)) if len(only_ours) > 1 else
			"a chromosome", only_ours[0]))
	if lengths:
		parts.append("{!r} is {} bases long in it and {} in the writer".format(
			lengths[0], theirs[lengths[0]], ours[lengths[0]]))
	return '; '.join(parts)


def _unknown_chromosome(name, chrom_sizes):
	"""The message for a chromosome name the file does not have."""

	names = list(chrom_sizes)
	shown = ', '.join(map(repr, names[:6]))
	if len(names) > 6:
		shown += ", ... ({} in all)".format(len(names))
	return "chromosome {!r} is not one of the file's chromosomes, {}.".format(
		name, shown)


def _lock_for_appending(handle, path):
	"""Take the file's lock while appending to it, so that a second writer
	appending at once, which would write its chunks over the first's, is
	refused; the lock goes with the handle when it closes."""

	try:
		import fcntl
	except ImportError:
		return
	try:
		fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
	except OSError:
		handle.close()
		raise ValueError("{} is being appended to by another writer.".format(
			path)) from None


class FigWigWriter:
	"""Write a figwig file, a batch of windows, intervals or nonzero bases at
	a time, on several threads.

	`FigWigWriter` takes the values of several tracks at once with `write`,
	as the windows `FigWigReader.read` reads, of shape (n, tracks, width),
	or as intervals, and the nonzero bases of tracks with `write_sparse`,
	and writes them as they come, so that tracks larger than memory, such as
	a model's predictions over a genome, can be written a batch at a time.
	Use it as a context manager, or call `close` when every value has been
	written; the tables and the index are written there, and the file is
	then moved into place: until `close` returns, the path holds what it
	held before, and a writer that fails or is abandoned leaves it so. A
	path that is a symbolic link stays one, and the file it leads to is
	replaced.

	`order` decides the layout. In position order, the default, tracks are
	written in groups whose tiles are stored together: a read of any track
	in a group decodes the whole group's chunk, so the tracks of a group
	should be those read together, such as the two strands of an assay, and
	a file for hundreds of tracks read a few at a time wants small groups,
	or track order. Each `write` or `write_sparse` call covers whole groups,
	and within a group its items come in position order on each chromosome,
	after the items of earlier calls, and must not overlap; a group may move
	to a new chromosome in any order, but cannot return to one it has left,
	and the tile a call ends in is sealed by `write_sparse`, so that
	windows and nonzero bases of one tile come in one call. Writing several
	groups in turn on one chromosome is allowed, and costs nothing but a
	longer index and a slower first read of each group.

	Each tile of a group is encoded as the writer reaches it: as nothing
	when every value is zero, and otherwise densely, as nonzero bases per
	track, as runs of one value, or as a sparse matrix of the tracks
	present, whichever takes the fewest bytes, in the narrowest integer type
	that holds the tile's values, float32 where they are not integers, or
	float64 where float32 would change an integer of an integer track or a
	value of a float64 track. A tile that `write` fills only part of waits
	for the next call. The chunks are compressed on up to `n_jobs` threads
	while the calling thread encodes the next batch, with zlib or
	libdeflate, as `BigWigWriter` compresses its blocks, and a chunk that
	compression would grow is stored as it is. The chunks do not depend on
	the number of threads or on how the values were split between calls,
	only on the values and on which calls wrote which groups; the sum in the
	statistics table, a compensated float64, may differ in its last bits
	between splits.

	In track order, every track is its own group, and its nonzero bases on
	each chromosome are stored in blocks of up to 65,536, in position
	order. Windows and intervals are reduced to their nonzero bases, and
	each track's bases must come in position order on each chromosome
	across calls. The blocks are stored uncompressed unless `level` is
	given, since a window read over many tracks decodes a block of each.

	A track's `dtype` is what `FigWigReader.read` returns its values as.
	Given, it is checked against every value written; left out, it is set
	when the writer closes, to the narrowest type that holds the track's
	values: an integer type, float32 where a value is not an integer, and
	float64 where an integer lies beyond int32 and uint32. Either way each
	chunk is stored as narrowly as its own values allow. A float32 track's
	values are what float32 makes of them, as are fractions of a track left
	undeclared; a value beyond float32's range is an error for either.

	Tracks of another figwig file written with the same chromosomes, tile,
	compression level and order can be added whole with `add_file`, which
	copies its chunks rather than decoding them, and `append=True` adds
	tracks to the file at `path` itself, in place: its chunks stay where
	they are, the new ones go after its end, and new tables, index and
	header are written at `close`. The old tables and index are left as
	unused bytes, so many tracks take less space added in one append than
	one at a time. Each group keeps its tracks'
	sums over every tile, for `FigWigReader.tile_sums`, as long as the
	group's sums take at most 256 MiB, the writer holding those past 1 GiB in
	a temporary file beside `path` until `close`; and the file keeps a
	CRC-32 of every chunk, which `FigWigReader(path, verify=True)` checks.

	Parameters
	----------
	path: str or os.PathLike
		The file to write. It is written beside its final name and moved
		there when the writer closes, or, with `append=True`, extended in
		place.

	chrom_sizes: dict, list of (str, int), or None
		The chromosomes and their lengths: a dict such as
		`BigWigReader.chrom_sizes`, or a list of (name, length) pairs. None
		with `append=True` takes the file's.

	tracks: list of str or of dict, or None
		The tracks, in order: a name for each, or a dict with a 'name', an
		optional 'dtype' (one of uint8, uint16, uint32, int8, int16, int32,
		float32 or float64), and any JSON-serializable attributes, such as
		the assay, the biosample or the strand, which `FigWigReader.select`
		matches. None, or an empty list, is allowed when tracks come from
		`append` or `add_file`.

	genome: str or None, optional
		The reference genome the coordinates are on, as a name such as
		'hg38' or a URL to its sequence. Default is None.

	attributes: dict or None, optional
		JSON-serializable attributes of the file as a whole, such as how it
		was made. Default is None.

	tile: int, optional
		The bases per tile in position order, a power of two from 16 to
		65536. Smaller tiles decode less for each window and compress a
		little less well; the genome may hold at most 2**26 tiles. Default
		is 16384.

	groups: int or list of lists of str, optional
		In position order, the tracks whose tiles are stored together: a
		number of consecutive tracks per group, or a list of groups of track
		names that holds every track once; within a chunk a group's tracks
		lie in the file's track order whatever order the list gives them. In
		track order every track is its own group, whatever is given. Default
		is 8.

	level: int or None, optional
		The compression level, as `BigWigWriter` takes it, or 0 to store the
		chunks without compressing them, which decodes fastest and costs
		four bytes per base of a dense float track. None is 6 in position
		order and 0 in track order. Default is None.

	engine: str, optional
		What compresses the chunks: 'zlib', 'libdeflate', 'isal' or 'auto';
		see `BigWigWriter`. The tile sums and zoom levels are compressed at
		level 6 by libdeflate when it is the engine, and by zlib otherwise.
		Default is 'auto'.

	n_jobs: int, optional
		The most threads that encode and compress at once, besides the
		calling thread, or -1 for one per CPU. Default is 8.

	order: str, optional
		'positions' (or 'csc'), the layout for reading windows across many
		tracks, or 'tracks' (or 'csr'), the layout for reading a few tracks
		over the genome. Default is 'positions'.

	append: bool, optional
		Whether to add `tracks` to the figwig file at `path`, in place: its
		chunks stay where they are, and the new chunks, the tables, the
		index and last the header are written after them, so that until
		`close` returns the file reads as it did, a writer that fails cuts
		it back to what it was, and its old tables and index are left
		behind as dead bytes, which `figwig merge` into a new path drops.
		Its chromosomes, tile, level and order are taken, and `chrom_sizes`,
		`tile`, `level` and `order` must agree with them or be left at None.
		Default is False.

	zooms: int or None, optional
		The number of zoom levels to keep beside the tile sums, from 0 to
		12: level k holds
		each track's sum over bins of 4**k tiles, in float64, which
		`FigWigReader.tile_sums(level=k)` returns without decoding a chunk,
		for coarse genome-wide profiles. A group keeps its levels while it
		keeps its tile sums (its tracks x tiles x 4 bytes at most 256 MiB).
		None is the file's with `append=True` and 0 otherwise. Default is
		None.

	summary_index: bool, optional
		Write the optional regional summary index, which lets a reader that
		supports it inflate only the pieces of the summaries and zoom levels
		that a region needs. They hold the same values, in zlib streams
		restarted at the edges of windows of bins. Small levels and levels
		beyond the index's allocation budget stay ordinary. Not supported with
		`append=True`; an ordinary append clears the feature bit and keeps the
		stale metadata locator. Default is False. The layout is "The regional
		summary index" of docs/format.rst.
	"""

	def __init__(self, path: str | os.PathLike, chrom_sizes: dict | list | None,
		tracks: list | None, genome: str | None = None, attributes: dict | None =
		None, tile: int | None = None, groups: int | list = _DEFAULT_GROUPS,
		level: int | None = None, engine: str = 'auto', n_jobs: int = 8,
		order: str | None = None, append: bool = False, zooms: int | None = None,
		summary_index: bool = False):
		self._file = None
		self._process = os.getpid()
		if not isinstance(summary_index, bool):
			raise TypeError('summary_index must be a bool.')
		if append and summary_index:
			raise ValueError('summary_index=True is not supported with append=True.')
		self.summary_index = summary_index
		self._index_builder = None
		self._pool = None
		self._spool = None
		self._sums_file = None
		self._partial = None
		self._length = None
		self._times = None
		self._written = False
		self._failed = False
		self._mutating = False
		self._adopted = set()
		self._metadata = {}

		source = None
		if append:
			source = FigWigReader(path)
			if zooms is None:
				zooms = len(source.zooms)
			for given, own, name in ((chrom_sizes, source.chrom_sizes,
					'chrom_sizes'), (tile, source.tile, 'tile'), (level, source._level,
					'level'), (order, source.order, 'order')):
				if given is not None and (dict(_check_chrom_sizes(given)) if name
						== 'chrom_sizes' else _ORDERS.get(given, given) if name == 'order'
						else given) != own:
					raise ValueError("{} must be the file's with append=True, {!r}, "
						"or None.".format(name, own))
			chrom_sizes, tile, level, order = source.chrom_sizes, source.tile, \
				source._level, source.order
			if genome is None:
				genome = source.genome
			self._metadata = {key: value for key, value in source._metadata.items()
				if key not in _METADATA_KEYS}
			if attributes is None:
				attributes = source.attributes
			elif isinstance(attributes, dict):
				attributes = {**source.attributes, **attributes}
		if tile is None:
			tile = _DEFAULT_TILE
		if order is None:
			order = 'positions'

		self.chrom_sizes = dict(_check_chrom_sizes(chrom_sizes))
		self._chrom_list = list(self.chrom_sizes.items())
		for name, length in self._chrom_list:
			if len(name.encode()) > _MAX_NAME_BYTES:
				raise ValueError("chromosome name {!r} is longer than {} bytes."
					.format(name[:40] + '...', _MAX_NAME_BYTES))
			if length > _MAX_CHROM_LENGTH:
				raise ValueError("chromosome {!r} is {} bases long; a figwig file "
					"holds chromosomes of up to {}.".format(name, length,
					_MAX_CHROM_LENGTH))
		self._tids = {name: i for i, name in enumerate(self.chrom_sizes)}
		self._lengths = numpy.array(list(self.chrom_sizes.values()),
			dtype=numpy.int64)

		self.order = _check_order(order)
		self.tracks = _check_tracks(tracks, empty_ok=True)
		self._integer_tracks = None
		self._integer_limits_of = None
		if self.order == 'tracks':
			self._groups = [numpy.array([i]) for i in range(len(self.tracks))]
		else:
			self._groups = _check_groups(groups, self.tracks) if self.tracks else []
		self.tile = _check_tile(tile)
		# Each group's bookkeeping as arrays, since a file of a track per
		# read or cell has as many groups as tracks.
		sizes = numpy.array([len(group) for group in self._groups],
			dtype=numpy.int64)
		wide = numpy.flatnonzero(sizes * self.tile > _MAX_GROUP_BASES)
		if len(wide) > 0:
			raise ValueError("a group of {} tracks at a tile of {} bases "
				"holds 2**29 or more values per chunk; use smaller groups "
				"or tiles.".format(int(sizes[wide[0]]), self.tile))

		self._track_ids = {track['name']: i for i, track in enumerate(self.tracks)}
		self._group_of = numpy.zeros(len(self.tracks), dtype=numpy.int64)
		self._slot_of = numpy.zeros(len(self.tracks), dtype=numpy.int64)
		members = numpy.concatenate(self._groups).astype(numpy.int64) if \
			self._groups else numpy.zeros(0, dtype=numpy.int64)
		owners = numpy.repeat(numpy.arange(len(self._groups)), sizes)
		self._group_of[members] = owners
		self._slot_of[members] = numpy.arange(len(members)) - numpy.repeat(
			numpy.cumsum(sizes) - sizes, sizes)
		for i, g in zip(members.tolist(), owners.tolist()):
			self.tracks[i]['group'] = g
		classes = numpy.array([_CLASSES.get(track['dtype'], _INTEGER) for track in
			self.tracks], dtype=numpy.int64)
		self._classes = [classes[group] for group in self._groups]

		if genome is not None and not isinstance(genome, str):
			raise TypeError("genome must be a string or None, not {}.".format(
				type(genome).__name__))

		self.genome = genome
		self.attributes = _check_attributes(attributes)
		if level is None:
			level = 6 if self.order == 'positions' else 0
		self.engine, self.level = _check_engine(engine, level)
		self._matrix = _MATRIX_CHUNKS
		self.n_jobs = _check_n_jobs(n_jobs)
		self.path = os.fspath(path)
		# The file is replaced at close, after any chdir.
		if not os.path.isabs(self.path):
			self.path = os.path.join(os.getcwd(), self.path)

		self._tile_offsets, self._n_tiles = _tile_offsets(self._lengths,
			self.tile)
		if self._n_tiles > _MAX_TILES:
			raise ValueError("the genome has {:,} tiles of {} bases; a figwig "
				"file holds at most {:,} tiles, so use a tile of {} or more."
				.format(self._n_tiles, self.tile, _MAX_TILES, _smallest_tile(
				self._lengths)))

		n_groups = len(self._groups)
		self._live = [[] for _ in range(n_groups)]
		self._runs = [[] for _ in range(n_groups)]
		self._blocks = [[] for _ in range(n_groups)]
		self._sums = [[] for _ in range(n_groups)]
		self._sums_held = 0
		self._sums_lock = threading.Lock()
		self._pending = [None] * n_groups
		self._buffers = [None] * n_groups
		self._item_types = [None] * n_groups
		self._open = [None] * n_groups
		self._sealed = [None] * n_groups
		self._last = [None] * n_groups
		self._done = [set() for _ in range(n_groups)]
		self._held = [None] * n_groups
		self._stats = numpy.zeros((len(self.tracks), 6), dtype=numpy.float64)
		self._stats[:, 2] = numpy.inf
		self._stats[:, 3] = -numpy.inf
		self._inflight = []
		self._spooled, self._spooled_bytes = collections.deque(), 0
		self._folds = []
		self._block_jobs = []
		self._block_entries = 0
		self._copies = True
		self._sorted_entries = False
		self._keeps = [len(group) * self._n_tiles * 4 <= _SUMMARY_BYTES for group
			in self._groups]
		self.zooms = _check_zooms(0 if zooms is None else zooms)
		self._zoom_grids = [_zoom_grid(self._lengths, self.tile, 4 ** (k + 1))
			for k in range(self.zooms)]

		if source is None:
			if os.path.isdir(self.path):
				raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR),
					self.path)
			self._target = os.path.realpath(self.path)
			self._partial = _temporary_path(self.path)
			self._file = open(self._partial, 'w+b')
			self._file.write(bytes(_HEADER.itemsize))
			self._end = _HEADER.itemsize
		else:
			# The file itself: the new chunks go after what the header says
			# is its end, and the tables, the index and last the header are
			# written at close, so the file reads as it did until then.
			self._length = source._file_size
			self._times = os.stat(self.path)
			handle = open(self.path, 'r+b')
			_lock_for_appending(handle, self.path)
			try:
				source._check_file()
			except ValueError:
				handle.close()
				raise ValueError("{} changed as this writer opened it, as when "
					"another writer's append ends; open the writer again.".format(
					self.path)) from None
			self._file = handle
			self._file.seek(self._length)
			self._end = self._length

		if self.n_jobs > 1:
			self._pool = ThreadPoolExecutor(self.n_jobs)
			# Chunks and blocks are written in order on a thread of their own,
			# so that the calling thread does not wait on the file between
			# batches.
			self._spool = ThreadPoolExecutor(1, thread_name_prefix=_SPOOL_THREADS)

		if source is not None:
			try:
				self._adopt(source, first=True)
			except BaseException:
				# The lock goes with the file, not with this writer, which the
				# exception's traceback may keep.
				self._abandon()
				raise

	def __repr__(self):
		return "FigWigWriter({!r}, {} tracks, {} order)".format(self.path,
			len(self.tracks), self.order[:-1])

	def __enter__(self):
		return self

	def __exit__(self, exc_type, exc, traceback):
		if exc_type is None:
			self.close()
		else:
			self._abandon()

	def __del__(self):
		# The file is the parent's to finish where a process was forked.
		if getattr(self, '_file', None) is not None and self._process == \
				os.getpid():
			if self._written:
				warnings.warn("FigWigWriter({!r}) was never closed, and its values "
					"were not written.".format(self.path), ResourceWarning,
					stacklevel=2)
			self._abandon()

	def _abandon(self):
		"""Stop without finishing the file: the partial file is removed, or
		the file appended to is cut back to its length, and the path holds
		what it held before the writer was made."""

		if self._pool is not None:
			# Nothing is waited for: close has already collected what it
			# needs, and a writer dropped with work in flight may be
			# finalized on one of the pool's own threads.
			self._pool.shutdown(wait=False, cancel_futures=True)
			self._pool = None
		if self._spool is not None:
			# A write that runs on after the file is cut back would extend it
			# again, so the one running is waited for, unless this is its
			# own thread.
			self._spool.shutdown(wait=not threading.current_thread().name.startswith(
				_SPOOL_THREADS), cancel_futures=True)
			self._spool = None
		if self._file is not None:
			if self._length is not None:
				# Cut back to the file as it was, with its modification time,
				# since its bytes are what they were and a reader open on it
				# need not be told otherwise. What is still buffered goes
				# first, whether or not it can be written, as on a full disk.
				try:
					fd = os.dup(self._file.fileno())
					try:
						with contextlib.suppress(OSError):
							self._file.close()
						os.ftruncate(fd, self._length)
					finally:
						os.close(fd)
					os.utime(self.path, ns=(self._times.st_atime_ns,
						self._times.st_mtime_ns))
				except OSError:
					pass
			try:
				self._file.close()
			except OSError:
				pass
			self._file = None
		if self._partial is not None:
			try:
				os.remove(self._partial)
			except OSError:
				pass
			self._partial = None
		if self._sums_file is not None:
			self._sums_file.close()
			self._sums_file = None

	def _select(self, tracks):
		"""The tracks a call names, as (track ids in channel order, whether a
		single track was named)."""

		if tracks is None:
			# Every track of this writer's own, leaving out those that came
			# from another file.
			return numpy.array([i for i in range(len(self.tracks)) if int(
				self._group_of[i]) not in self._adopted], dtype=numpy.int64), False
		ids, single = _track_indices(tracks, self._track_ids, len(self.tracks),
			"the writer's")
		return numpy.array(ids, dtype=numpy.int64), single

	def _whole_groups(self, ids):
		"""The groups the track ids make up, as {group: {track id: channel}},
		raising if a group is only partly among them."""

		if len(ids) != len(set(ids.tolist())):
			raise ValueError("a track is named twice in tracks.")

		groups = {}
		for channel, i in enumerate(ids.tolist()):
			groups.setdefault(int(self._group_of[i]), {})[i] = channel

		for g, members in groups.items():
			if g in self._adopted:
				raise ValueError("track {!r} came from another file, whose tracks "
					"cannot be written to.".format(self.tracks[list(members)[0]][
					'name']))
			if len(members) != len(self._groups[g]):
				missing = [self.tracks[i]['name'] for i in self._groups[g] if i
					not in members]
				raise ValueError("tracks must make up whole groups: {!r} is in "
					"the group of {!r}, which is not among them.".format(
					missing[0], self.tracks[list(members)[0]]['name']))

		return groups

	@_all_or_nothing
	def add_file(self, path: str | os.PathLike):
		"""Add every track of another figwig file, by copying its chunks.

		The file must have been written with this writer's chromosomes,
		tile, compression level and order, and its track names must not be
		this writer's. Its tracks come after those written so far, in their
		own groups, with their attributes, dtypes, statistics and tile sums,
		and cannot be written to here. Only its chunks are copied, so a file grown by
		`append=True` loses the tables and indexes it left behind.

		Parameters
		----------
		path: str or os.PathLike
			The figwig file whose tracks to add.
		"""

		if self._file is None:
			raise ValueError("the writer is closed.")
		self._adopt(FigWigReader(path), first=False)

	def _adopt(self, source, first):
		"""Take over the tracks, groups, runs or blocks, live tiles,
		summaries and statistics of `source`: with `first`, the file being
		appended to in place, whose chunks stay where they are and whose
		tracks come before this writer's own; otherwise another file, whose
		chunks are copied in and whose tracks come after."""

		if source.chrom_sizes != self.chrom_sizes:
			raise ValueError("{} was written with other chromosomes or lengths: "
				"{}.".format(source.path, _chromosome_difference(
				source.chrom_sizes, self.chrom_sizes)))
		for name, theirs, ours in (('order', source.order, self.order), ('tile',
				source.tile, self.tile), ('level', source._level, self.level)):
			if theirs != ours:
				raise ValueError("{} was written with {} {} where this writer has "
					"{}; figwig reorder writes it again with another.".format(
					source.path, name, theirs, ours))
		taken = set(self._track_ids) & {track['name'] for track in source.tracks}
		if taken:
			raise ValueError("track {!r} of {} is already one of the writer's."
				.format(sorted(taken)[0], source.path))

		# A file appended to keeps its chunks where they are; another file's
		# are copied whole, and its runs and blocks keep their layout, moved
		# to where the copy landed.
		# A batch still in flight is written here, but a source that
		# `_copy_chunks` refuses leaves the writer as it was.
		self._mutating = True
		self._drain()
		self._mutating = False
		extents = None if first else self._copy_chunks(source)

		n_groups, n_tracks = len(source._groups), len(source.tracks)
		if first:
			base_group, base_track = 0, 0
			for track in self.tracks:
				track['group'] += n_groups
			self._groups = [group + n_tracks for group in self._groups]
			self._group_of = self._group_of + n_groups
			self._adopted = {g + n_groups for g in self._adopted}
		else:
			base_group, base_track = len(self._groups), len(self.tracks)

		records = []
		for track in source.tracks:
			record = dict(track)
			record['group'] += base_group
			records.append(record)
		stats = numpy.zeros((n_tracks, 6), dtype=numpy.float64)
		stats[:, 0] = source.stats['sum']
		stats[:, 1] = source.stats['nonzero']
		stats[:, 2] = numpy.where(source.stats['nonzero'] > 0, source.stats['min'],
			numpy.inf)
		stats[:, 3] = numpy.where(source.stats['nonzero'] > 0, source.stats['max'],
			-numpy.inf)
		groups, classes, live, runs, blocks, sums = [], [], [], [], [], []
		# What the file holds, which entries written to its groups must not
		# fall on: in position order its live tiles, and in track order the
		# end of each track's last block, as an earlier call would leave it.
		held, lasts = [], []
		for g, group in enumerate(source._groups):
			members = group + base_track
			groups.append(members)
			classes.append(numpy.array([_CLASSES.get(records[i - base_track][
				'dtype'], _INTEGER) for i in members], dtype=numpy.int64))
			if self.order == 'tracks':
				found = source._group_index(g).copy()
				if extents is not None:
					found['offset'] = _moved(found['offset'], found['size'], extents)
				blocks.append([found])
				live.append([])
				runs.append([])
				held.append(None)
				lasts.append((int(found['chrom'][-1]), int(found['last'][-1]) + 1) if
					len(found) else None)
			else:
				kinds, sizes, raws, offsets, crcs = source._group_index(g)
				tiles = numpy.flatnonzero(kinds)
				record = numpy.zeros(len(tiles), dtype=_LIVE)
				record['tile'], record['kind'], record['size'] = tiles, kinds[tiles], \
					sizes[tiles]
				record['raw'], record['crc'] = raws[tiles], crcs[tiles]
				live.append([record])
				held.append(tiles.astype(numpy.int64))
				lasts.append(None)
				found = source._runs[g]
				at = found['offset'] if extents is None else _moved(found['offset'],
					found['bytes'], extents)
				runs.append([[int(r['first']), int(r['last']), int(at[k]), int(r[
					'bytes'])] for k, r in enumerate(found)])
				blocks.append([])
			summary = source._tile_sums_of(g, cache=False)
			sums.append([] if summary is None else [summary])

		def splice(own, new):
			return new + own if first else own + new

		self.tracks = splice(self.tracks, records)
		self._integer_tracks = None
		self._integer_limits_of = None
		self._track_ids = {track['name']: i for i, track in enumerate(self.tracks)}
		self._stats = numpy.concatenate([stats, self._stats] if first else [
			self._stats, stats])
		self._group_of = numpy.concatenate([source._group_of + base_group,
			self._group_of] if first else [self._group_of, source._group_of +
			base_group])
		self._slot_of = numpy.concatenate([source._slot_of, self._slot_of] if
			first else [self._slot_of, source._slot_of])
		self._groups = splice(self._groups, groups)
		self._classes = splice(self._classes, classes)
		self._live = splice(self._live, live)
		self._runs = splice(self._runs, runs)
		self._blocks = splice(self._blocks, blocks)
		self._sums = splice(self._sums, sums)
		self._keeps = splice(self._keeps, [bool(sums[k]) for k in range(n_groups)])
		with self._sums_lock:
			self._sums_held += sum(tiles.nbytes + values.nbytes for pieces in sums for
				tiles, values in pieces)
			self._spill_sums()
		for name in ('_pending', '_buffers', '_open', '_sealed', '_item_types'):
			setattr(self, name, splice(getattr(self, name), [None] * n_groups))
		self._last = splice(self._last, lasts)
		self._held = splice(self._held, held)
		self._done = splice(self._done, [set() for _ in range(n_groups)])
		self._adopted |= set(range(base_group, base_group + n_groups))

	def _copy_chunks(self, source):
		"""Copy every chunk of `source` into the file, each stretch of
		adjacent chunks in one piece, and return where the stretches lay and
		landed, for `_moved`: a file appended to in place holds its old
		tables and index between its chunks, which the copy leaves out."""

		ranges = []
		for g in range(len(source._groups)):
			index = source._group_index(g)
			found = index if source.order == 'tracks' else source._runs[g]
			ranges.append(numpy.stack([found['offset'].astype(numpy.int64), found[
				'size' if source.order == 'tracks' else 'bytes'].astype(
				numpy.int64)], axis=1))
		ranges = numpy.concatenate(ranges) if ranges else numpy.zeros((0, 2),
			dtype=numpy.int64)
		ranges = ranges[ranges[:, 1] > 0]
		ranges = ranges[numpy.argsort(ranges[:, 0], kind='stable')]
		starts, ends = ranges[:, 0], ranges[:, 0] + ranges[:, 1]
		if (starts[1:] < ends[:-1]).any():
			raise ValueError("{} cannot be read as a figwig file: two of its "
				"chunks overlap.".format(source.path))
		new = numpy.concatenate([[True], starts[1:] > ends[:-1]]) if len(
			starts) else numpy.zeros(0, dtype=numpy.bool_)
		firsts = numpy.flatnonzero(new)
		starts = starts[firsts]
		if len(firsts):
			ends = ends[numpy.append(firsts[1:], len(ends)) - 1]
		dests = numpy.zeros(len(starts), dtype=numpy.int64)

		self._mutating = True
		self._settle_writes()
		fd = _open_read(source.path)
		try:
			for k in range(len(starts)):
				dests[k] = self._file.tell()
				position = int(starts[k])
				while position < ends[k]:
					piece = _pread(fd, min(1 << 24, int(ends[k]) - position), position)
					if not piece:
						raise ValueError("{} ends inside its chunks.".format(
							source.path))
					self._file.write(piece)
					position += len(piece)
		finally:
			os.close(fd)
			self._end = self._file.tell()

		return starts, dests

	def _check_chroms(self, chroms, n):
		names, codes = _chrom_codes(chroms, n)
		unknown = [name for name in names if name not in self._tids]
		if len(unknown) > 0:
			raise ValueError("chromosome {!r} is not one of the writer's "
				"chromosomes.".format(unknown[0]))

		tids = numpy.array([self._tids[name] for name in names],
			dtype=numpy.int64)[codes]
		return names, codes, tids

	def _check_order_of(self, g, tids, starts, ends, bounds, describe, order,
		entries=False):
		"""Raise if a group's items on the chromosomes of a call, sorted,
		come before what was written to it earlier, or, for entries, fall in
		a tile that `write` left open."""

		last, done, sealed = self._last[g], self._done[g], self._sealed[g]
		open_ = self._open[g]
		for a, b in zip(bounds[:-1], bounds[1:]):
			tid = int(tids[a])
			if last is not None and tid != last[0]:
				done = done | {last[0]}
			if tid in done:
				raise ValueError("chromosome {!r} is written again after the "
					"group of {!r} moved on from it.".format(self._chrom_list[tid][
					0], self.tracks[self._groups[g][0]]['name']))
			# A track's blocks lie in chromosome order, which the index keeps.
			if self.order == 'tracks' and last is not None and tid < last[0]:
				raise ValueError("chromosome {!r} is written after {!r}, but comes "
					"before it in chrom_sizes; in track order each track's "
					"chromosomes come in that order.".format(self._chrom_list[tid][0],
					self._chrom_list[last[0]][0]))
			if last is not None and tid == last[0] and starts[a] < last[1]:
				raise ValueError("{} starts at {}, before the end of what was "
					"written on it before, {}.".format(describe(a if order is None
					else int(order[a])), starts[a], last[1]))
			if sealed is not None and tid == sealed[0] and starts[a] // self.tile \
					<= sealed[1]:
				raise ValueError("{} falls in tile {} of {!r}, which an earlier "
					"call already wrote; the windows and nonzero bases of one "
					"tile must come in one call.".format(describe(a if order is
					None else int(order[a])), starts[a] // self.tile,
					self._chrom_list[tid][0]))
			if entries and open_ is not None and tid == open_[0] and starts[a] \
					// self.tile == open_[1]:
				raise ValueError("tile {} of {!r} was begun by write, and "
					"write_sparse cannot add to it; the windows and nonzero bases "
					"of one tile must come in one call.".format(open_[1],
					self._chrom_list[tid][0]))
			last = (tid, int(ends[b - 1]))

	@_all_or_nothing
	def write(self, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
		numpy.ndarray, values, ends: list[int] | numpy.ndarray | None = None,
		tracks: str | int | list | None = None):
		"""Write the values of windows, or of intervals, for whole groups of
		tracks.

		Without `ends`, item j is the window [starts[j], starts[j] + width)
		on chroms[j], and values[j], of shape (tracks, width), holds the
		value of each of its bases in each track, as `FigWigReader.read`
		returns them. With `ends`, item j is the interval [starts[j],
		ends[j]), and values[j], of shape (tracks,), is the value of every
		base in it in each track. Positions are 0-based and ends exclusive,
		as in BED files.

		Items may be given in any order, and are sorted by chromosome and
		start, but must not overlap. Within each group, the items of a call
		come after those of earlier calls on the same chromosome, and a
		group cannot return to a chromosome it has left; in track order a
		later call cannot take a chromosome that comes before one an earlier
		call wrote in `chrom_sizes`. A window may run
		past the end of its chromosome only where its values are NaN or 0,
		as reads give them there.

		A base that is not written is 0. NaN is a value for a float track,
		and an error for an integer one. In track order, the items' nonzero
		bases are what is written.

		Parameters
		----------
		chroms: str, list of str, or numpy.ndarray of str
			The chromosome of each item, or one name for every item.

		starts: list of int or numpy.ndarray of int, shape=(n,)
			The start of each item.

		values: array-like of numbers
			The values: of shape (n, tracks, width) for windows and (n,
			tracks) for intervals, with one channel for each track named by
			`tracks`, in its order; or (n, width) and (n,) when `tracks` is
			one name or index.

		ends: list of int or numpy.ndarray of int, shape=(n,), or None, optional
			The end of each interval. If None, the items are windows. Default
			is None.

		tracks: str, int, list of str or int, or None, optional
			The tracks the channels of `values` are for, which must make up
			whole groups. None is every track given to this writer, in order,
			leaving out those that came from another file. Default is None.
		"""

		if self._file is None:
			raise ValueError("the writer is closed.")

		ids, single = self._select(tracks)
		if len(ids) == 0:
			raise ValueError("tracks must name at least one track.")
		groups = self._whole_groups(ids)

		values = numpy.asarray(values)
		_check_exact(values, self._pool, self._check_parts(values.nbytes))
		if values.dtype.kind not in 'iuf':
			raise TypeError("values must be numbers, not {}.".format(values.dtype))

		starts = _positions(starts, 'starts')
		n = len(starts)
		item = 'window' if ends is None else 'interval'
		if single and ends is None and values.ndim == 2:
			values = values[:, None, :]
		elif single and ends is not None and values.ndim == 1:
			values = values[:, None]
		expected = 2 if ends is not None else 3
		if values.ndim != expected or values.shape[0] != n or values.shape[1] \
				!= len(ids):
			raise ValueError("values must be of shape (n, tracks{}) with one "
				"{} per start and one channel per track, ({}, {}{}), not {}."
				.format('' if ends is not None else ', width', item, n, len(ids),
				'' if ends is not None else ', width', values.shape))

		names, codes, tids = self._check_chroms(chroms, n)
		if n == 0:
			return
		lengths = self._lengths[tids]

		def describe(j):
			return "{} {} on {!r}".format(item, j, names[codes[j]])

		if starts.min() < 0:
			j = int(numpy.argmax(starts < 0))
			raise ValueError("{} starts before 0, at {}.".format(describe(j),
				starts[j]))

		if ends is None:
			width = values.shape[2]
			if width < 1:
				raise ValueError("windows must be at least one base wide.")
			# Held at the int64 limit, so that a huge start is past the end of
			# its chromosome rather than wrapping round to before it.
			ends = starts + numpy.minimum(width, numpy.iinfo(numpy.int64).max - starts)
		else:
			ends = _positions(ends, 'ends')
			if ends.shape != starts.shape:
				raise ValueError("ends must have one end per start.")
			if (ends <= starts).any():
				j = int(numpy.argmax(ends <= starts))
				raise ValueError("{} ends at {}, at or before its start, {}."
					.format(describe(j), ends[j], starts[j]))

		over = numpy.flatnonzero(ends > lengths)
		if len(over) > 0:
			if values.ndim == 2:
				j = int(over[0])
				raise ValueError("{} ends at {}, past its length, {}.".format(
					describe(j), ends[j], lengths[j]))

			# A window past the end is accepted where its values are NaN or
			# 0, as reads give them there, and is cut there.
			for j in over.tolist():
				tail = values[j, :, max(0, lengths[j] - starts[j]):].astype(
					numpy.float64)
				if not (numpy.isnan(tail) | (tail == 0)).all():
					raise ValueError("{} ends at {}, past its length, {}; a "
						"window may run past the end only where its values are "
						"NaN or 0.".format(describe(j), ends[j], lengths[j]))
			ends = numpy.minimum(ends, lengths)
			if (ends <= starts).any():
				j = int(numpy.argmax(ends <= starts))
				raise ValueError("{} starts at {}, at or past its length, {}."
					.format(describe(j), starts[j], lengths[j]))

		# Items that already come in order, as counts from a sorted BAM do,
		# are not sorted again.
		keys = (tids << 32) | starts
		order = None
		if (keys[1:] <= keys[:-1]).any():
			order = numpy.lexsort((starts, tids))
			tids, starts, ends = tids[order], starts[order], ends[order]
			values = values[order]

		overlap = (tids[1:] == tids[:-1]) & (starts[1:] < ends[:-1])
		if overlap.any():
			k = int(numpy.argmax(overlap)) + 1
			j = k if order is None else int(order[k])
			i = k - 1 if order is None else int(order[k - 1])
			raise ValueError("{}, at {}, starts before {} {} ends, at {}; they "
				"must not overlap.".format(describe(j), starts[k], item, i,
				ends[k - 1]))

		# Each group's ordering is checked for every chromosome of the call
		# before anything is encoded, so that a call that raises writes
		# nothing.
		bounds = numpy.concatenate([[0], numpy.flatnonzero(tids[1:] !=
			tids[:-1]) + 1, [n]])
		for g in groups:
			self._check_order_of(g, tids, starts, ends, bounds, describe, order)

		# A declared dtype is checked against the values inside the
		# chromosome; the bases of a window past its end are NaN or 0.
		declared = [(i, channel) for members in groups.values() for i, channel in
			members.items() if self.tracks[i]['dtype'] not in (None, 'float32',
			'float64')]
		if declared:
			self._check_declared(values, declared, ends - starts if values.ndim ==
				3 and len(over) > 0 else None)

		self._written = self._mutating = True
		if self.order == 'tracks':
			for g, members in groups.items():
				(i, channel), = members.items()
				for a, b in zip(bounds[:-1], bounds[1:]):
					positions, entry_values = _items_to_entries(starts[a:b],
						ends[a:b], values[a:b, channel])
					self._write_track_entries(i, int(tids[a]), positions,
						entry_values, int(ends[b - 1]))
			self._drain(0 if self._pool is None else 2 * self.n_jobs)
			return

		# The encoders take float32 and integers as they are, and other types
		# as float64. The conversion to that type is made on the pool, by
		# each task for its own tiles, so that this thread does no pass over
		# the values at the kernels' width; what it does is copy the block
		# in its own type, since encoding goes on after this call returns
		# and the caller may then change `values`. A caller that never
		# touches its arrays again, as the converters are, turns the copy
		# off with `_copies`, and each call then costs no pass at all here.
		if values.dtype == numpy.float32:
			dtype = numpy.float32
		elif values.dtype.kind in 'iu' and values.dtype.itemsize < 8 or \
				values.dtype == numpy.int64:
			dtype = numpy.int64
		else:
			dtype = numpy.float64

		# The groups' blocks of windows are copied in waves, each in one pass
		# on the pool before any of its blocks is encoded, so that the copies
		# do not wait behind the encoding of the groups before them; a wave
		# is copied once the encoding of all but the last wave is done, so
		# that the copies a call holds stay within two waves. Each other
		# block is made as it is encoded.
		blocks, copies = [], []
		for g, members in groups.items():
			slots = numpy.array([members[int(i)] for i in self._groups[g]],
				dtype=numpy.int64)
			identity = len(slots) == values.shape[1] and bool((slots ==
				numpy.arange(len(slots))).all())
			for a, b in zip(bounds[:-1], bounds[1:]):
				chosen = None if identity else slots
				if values.ndim == 3 and self._pool is not None and (self._copies or
						not identity):
					copies.append((len(blocks), a, b, chosen))
					blocks.append([g, a, b, (b - a) * len(slots) * values.shape[2] *
						values.dtype.itemsize])
				else:
					blocks.append([g, a, b, chosen])
		self._write_waves(blocks, copies, values, tids, starts, ends, dtype)

		# Batches are written as they finish compressing, keeping a few in
		# flight per thread, so that a long call does not hold every chunk
		# of its values in memory at once.
		self._drain(0 if self._pool is None else 2 * self.n_jobs)

	@_all_or_nothing
	def write_sparse(self, chroms: str | list[str] | numpy.ndarray,
		positions: list[int] | numpy.ndarray, tracks: str | int | list |
		numpy.ndarray, values):
		"""Write nonzero bases, one entry each, for whole groups of tracks.

		Entry k is base positions[k] of chroms[k] in track tracks[k], with
		the value values[k]. This is the form of per-cell cut sites, of a
		sparse matrix's triplets and of what `FigWigReader.read` gives with
		`sparse=True`. The call writes the groups of the tracks named over
		the tiles its entries fall in, so every other base of those groups'
		tracks is 0 there, and a group's entries come after its earlier
		items on each chromosome; in position order they also seal the tile
		they end in, so that a later call cannot add to it. A group that
		came from another file, through `append=True` or `add_file`, takes
		entries only in tiles it does not hold, and in track order only
		after each track's last base. No two entries may name one base of one
		track. A call refused for its arguments writes nothing,
		and a write that fails partway closes the writer and saves nothing.

		One call takes about 60 bytes of memory per entry besides the arrays
		given, so a genome's entries are best written a chromosome at a
		time.

		Parameters
		----------
		chroms: str, list of str, or numpy.ndarray of str
			The chromosome of each entry, or one name for every entry.

		positions: list of int or numpy.ndarray of int, shape=(n,)
			The base of each entry.

		tracks: str, int, list or numpy.ndarray of str or int
			The track of each entry, by name or index, or one for every
			entry.

		values: array-like of numbers, shape=(n,)
			The value of each entry.
		"""

		if self._file is None:
			raise ValueError("the writer is closed.")

		# No array given is changed, and only the presorted path keeps one,
		# so they are copied only to make them contiguous int64.
		positions = numpy.ascontiguousarray(_positions(positions, 'positions',
			copy=False))
		n = len(positions)
		values = numpy.asarray(values)
		if not self._sorted_entries:
			_check_exact(values, self._pool, self._parts(n))
		if values.dtype.kind not in 'iuf':
			raise TypeError("values must be numbers, not {}.".format(values.dtype))
		if values.shape != (n,):
			raise ValueError("values must have one value per position, shape ({},"
				"), not {}.".format(n, values.shape))
		if n == 0:
			return

		ranges = None
		if isinstance(tracks, (str, int, numpy.integer)) and not isinstance(
				tracks, bool):
			track_ids = numpy.full(n, self._select(tracks)[0][0], dtype=numpy.int64)
		else:
			tracks = numpy.asarray(tracks)
			if tracks.shape != (n,):
				raise ValueError("tracks must name one track per position, or one "
					"for all.")
			if tracks.dtype.kind in 'US':
				unique, inverse = numpy.unique(tracks, return_inverse=True)
				track_ids = self._select(unique.tolist())[0][inverse]
			elif tracks.dtype.kind in 'iu':
				track_ids = numpy.ascontiguousarray(tracks.astype(numpy.int64,
					copy=False))
				ranges = self._entry_ranges(positions, track_ids)
				if ranges[2] < 0 or ranges[3] >= len(self.tracks):
					raise ValueError("a track index is out of range; there are {} "
						"tracks.".format(len(self.tracks)))
			else:
				raise TypeError("tracks must be names or indices, not {}.".format(
					tracks.dtype))
		if ranges is None:
			ranges = self._entry_ranges(positions, track_ids)

		# One chromosome throughout, the usual call, has its name resolved
		# once and its entries checked against one length, with no array of
		# codes or chromosome ids per entry.
		single = isinstance(chroms, str)
		names, codes, tids = self._check_chroms(chroms, 1 if single else n)
		if n == 0:
			return
		if single:
			codes = numpy.broadcast_to(codes, n)
			tids = numpy.broadcast_to(tids, n)
		# The tracks present are marked where the presorted path takes their
		# groups or a declared dtype may check them.
		low, high, _, _, present = ranges
		ids = None if present is None else numpy.flatnonzero(present)
		if single:
			outside = low < 0 or high >= self._lengths[tids[0]]
		else:
			lengths = self._lengths[tids]
			outside = low < 0 or (positions >= lengths).any()
		if outside:
			lengths = self._lengths[tids]
			j = int(numpy.argmax((positions < 0) | (positions >= lengths)))
			raise ValueError("entry {} on {!r} is at {}, outside the chromosome."
				.format(j, names[codes[j]], positions[j]))

		# Declared dtypes are checked over all their tracks' entries at once,
		# with each track's range found in one pass of a kernel.
		declared = [] if ids is None else ids[self._declared_integers()[ids]].tolist()
		if declared and values.dtype.kind in 'iu' and all(numpy.can_cast(
				values.dtype, dtype) for dtype in {self.tracks[i]['dtype'] for i in
				declared}):
			declared = []
		if declared:
			# Each part of the call on the pool finds its own ranges, a row
			# each, and its first bad entry.
			parts = self._parts(n, 16 * len(self.tracks))
			lows = numpy.full((parts, len(self.tracks)), numpy.inf)
			highs = numpy.full((parts, len(self.tracks)), -numpy.inf)
			marked = numpy.zeros(len(self.tracks), dtype=numpy.bool_)
			marked[declared] = True
			# The kernel takes native ints, float32 and float64; other values are
			# checked as float64, as `_check_values_fit` checks them.
			checked = values if values.dtype.isnative and values.dtype.char not in \
				'eg' else values.astype(numpy.float64)
			cuts = numpy.arange(parts + 1, dtype=numpy.int64) * n // parts
			found = [None] * parts
			_each(self._pool, parts, lambda c: found.__setitem__(c, _declared_ranges(
				track_ids, checked, marked, lows[c], highs[c], cuts[c], cuts[c + 1])))
			bad = min([f for f in found if f >= 0], default=-1)
			lows, highs = lows.min(axis=0), highs.max(axis=0)
			if bad >= 0:
				_check_values_fit(self.tracks[int(track_ids[bad])]['name'],
					self.tracks[int(track_ids[bad])]['dtype'], values[bad:bad + 1])
			# The limits as float64 can round outward, so a track at one is
			# checked again against the exact limit.
			floor, ceiling = self._integer_limits()
			for i in numpy.flatnonzero((lows[declared] <= floor[declared]) | (
					highs[declared] >= ceiling[declared])).tolist():
				i = declared[i]
				info = numpy.iinfo(self.tracks[i]['dtype'])
				if lows[i] < info.min or highs[i] > info.max:
					raise ValueError("track {!r} is {}, and a value is outside {} to "
						"{}.".format(self.tracks[i]['name'], self.tracks[i]['dtype'],
						info.min, info.max))

		# One sort by chromosome, group, tile, track and position puts the
		# entries in the order the encoders take and two entries on one base
		# of one track next to each other. The sort is of one composite key
		# per entry where the chromosome and group are the same throughout,
		# as in a call per chromosome, and of two otherwise; a lexsort of the
		# five would take several times longer.
		# A caller whose entries already lie in that order, with no two on
		# one base of one track and every value finite, as `figwig bam2fw
		# --barcode-column` makes them, says so with `_sorted_entries` and is
		# spared the sort, the gathers, the copies, the check for a repeated
		# base and the pass over the values for infinity; on one
		# chromosome and one group, the usual call, it is spared every pass
		# over the entries but the checks of their range.
		groups_present = None if ids is None else numpy.unique(self._group_of[ids])
		segment_shifts = None
		if self._sorted_entries and len(names) == 1 and len(groups_present) == 1:
			order = None
			group_ids = None
			values = numpy.asarray(values, dtype=numpy.float64)
			bounds = numpy.array([0, n], dtype=numpy.int64)
			slots, by_track = track_ids, True
		elif self._sorted_entries:
			order = None
			group_ids = self._group_of[track_ids]
			values = numpy.asarray(values, dtype=numpy.float64)
			slots, by_track = track_ids, True
		else:
			by_track = False
			# A key per entry sorts in a radix sort on the pool, and two entries
			# on one base of one track have equal keys; where the key would not
			# fit in 63 bits, a numpy sort of two keys.
			sorted_ = self._radix_entries(tids, single, track_ids, positions,
				values, high)
			if sorted_ is not None:
				order, tids, positions, slots, group_ids, values, keys, repeat, \
					segment_shifts = sorted_
			else:
				group_ids = self._group_of[track_ids]
				order = self._entry_order(tids, group_ids, track_ids, positions)
				tids, positions, track_ids, group_ids = tids[order], positions[
					order], track_ids[order], group_ids[order]
				values = values[order].astype(numpy.float64)
				slots = self._slot_of[track_ids]
				same = (tids[1:] == tids[:-1]) & (track_ids[1:] == track_ids[:-1]) & (
					positions[1:] == positions[:-1])
				repeat = int(numpy.argmax(same)) + 1 if same.any() else -1

		def given(k):
			# The radix sort gives a function for the order, which is found
			# only for a message.
			nonlocal order
			if callable(order):
				order = order()
			return k if order is None else int(order[k])

		if not self._sorted_entries and repeat >= 0:
			k = repeat
			track = int(self._groups[int(group_ids[k])][int(slots[k])])
			raise ValueError("entries {} and {} both name base {} of {!r} in "
				"track {!r}.".format(given(k - 1), given(k), positions[k],
				names[codes[given(k)]], self.tracks[track]['name']))

		def describe(j):
			return "entry {} on {!r}".format(j, names[codes[j]])

		# The entries of each (chromosome, group), checked against what the
		# group wrote before, all of them before any is encoded. The radix
		# sort's keys hold the chromosome and group above the tile, so their
		# runs, and each run's lowest and highest position, are found by
		# binary search over them.
		if segment_shifts is not None:
			bounds, lows, highs = _key_segments(keys, positions, *segment_shifts)
		else:
			if group_ids is not None:
				changes = group_ids[1:] != group_ids[:-1]
				if len(names) > 1:
					changes |= tids[1:] != tids[:-1]
				bounds = numpy.concatenate([[0], numpy.flatnonzero(changes) + 1, [n]])
			if len(bounds) > 2:
				lows = numpy.minimum.reduceat(positions, bounds[:-1])
				highs = numpy.maximum.reduceat(positions, bounds[:-1])
			else:
				lows, highs = numpy.array([low]), numpy.array([high])

		def group_at(a):
			return int(groups_present[0]) if group_ids is None else int(
				group_ids[a])

		# A group that has written nothing, sealed no tile and left none open
		# has nothing for its piece to come after. Each piece is tested here
		# as `_check_order_of` tests it, which a file of a track per cell
		# would otherwise call for thousands of pieces a call, and called
		# only for a piece that fails, to raise what it raises.
		entries = self.order == 'positions'
		tile = self.tile
		last_of, done_of, sealed_of, open_of = (self._last, self._done,
			self._sealed, self._open)
		for k, (a, tid, low) in enumerate(zip(bounds[:-1].tolist(), tids[
				bounds[:-1]].tolist(), lows.tolist())):
			g = group_at(a)
			last, done, sealed, open_ = last_of[g], done_of[g], sealed_of[g], \
				open_of[g]
			if last is None and not done and sealed is None and open_ is None:
				continue
			if tid in done or (not entries and last is not None and tid < last[
					0]) or (last is not None and tid == last[0] and low < last[1]) or (
					sealed is not None and tid == sealed[0] and low // tile <= sealed[
					1]) or (entries and open_ is not None and tid == open_[0] and low //
					tile == open_[1]):
				self._check_order_of(g, tids[a:a + 1], lows[k:k + 1], highs[k:k + 1] +
					1, numpy.array([0, 1]), lambda j, c=a: describe(given(c)), None,
					entries=entries)

		# A group that came from another file holds its tiles already, and a
		# second chunk of one of them would leave the index out of order.
		if entries and self._adopted:
			for a, b, tid in zip(bounds[:-1].tolist(), bounds[1:].tolist(), tids[
					bounds[:-1]].tolist()):
				g = group_at(a)
				held = self._held[g]
				if held is None or len(held) == 0:
					continue
				hit = numpy.isin(self._tile_offsets[tid] + positions[a:b] // tile, held)
				if hit.any():
					k = a + int(numpy.argmax(hit))
					raise ValueError("{} falls in tile {} of {!r}, which the group of "
						"{!r} holds from the file it came from; its tracks take new "
						"tiles only.".format(describe(given(k)), int(positions[k]) //
						tile, self._chrom_list[tid][0], self.tracks[self._groups[g][0]][
						'name']))

		self._written = self._mutating = True
		pieces = []
		if self.order == 'tracks':
			# Each track is its own group.
			self._write_tracks_entries(numpy.broadcast_to(groups_present[0], n) if
				group_ids is None else group_ids, tids, positions, values, bounds)
		else:
			for a, b in zip(bounds[:-1], bounds[1:]):
				self._write_group_entries(group_at(a), int(tids[a]), slots[a:b],
					positions[a:b], values[a:b], pieces, by_track)
		self._submit_pieces(pieces)

		self._drain(0 if self._pool is None else 2 * self.n_jobs)

	def _parts(self, n, row_bytes=0):
		"""How many parts a pass over a call's n entries is cut into on the
		pool: a part per thread for a large call, as many as hold a row of
		`row_bytes` each within _PRESENT_BYTES, and one without a pool."""

		if self._pool is None or n < _RADIX_PARALLEL:
			return 1
		return max(1, min(self.n_jobs, _PRESENT_BYTES // max(1, row_bytes)))

	def _check_parts(self, nbytes):
		"""How many parts a pass over a write's `nbytes` of values is cut into
		on the pool: one per _CHECK_PART_BYTES, up to one per thread, since a
		part costs a dispatch that a smaller pass does not repay."""

		if self._pool is None:
			return 1
		return max(1, min(self.n_jobs, nbytes // _CHECK_PART_BYTES))

	def _entry_ranges(self, positions, track_ids):
		"""The lowest and highest position and track index of a call's
		entries, and which tracks are present, or None where neither the
		presorted path nor a declared dtype needs them, in parts on the pool
		for a large call, each part marking a row of its own."""

		n = len(positions)
		n_tracks = len(self.tracks)
		mark = self._sorted_entries or bool(self._declared_integers().any())
		parts = self._parts(n, n_tracks if mark else 0)
		cuts = numpy.arange(parts + 1, dtype=numpy.int64) * n // parts
		rows = numpy.zeros((parts, n_tracks if mark else 0), dtype=numpy.bool_)
		found = [None] * parts

		def scan(c):
			found[c] = _entry_ranges(positions, track_ids, rows[c], cuts[c], cuts[c +
				1])

		_each(self._pool, parts, scan)
		found = numpy.array(found, dtype=numpy.int64)
		present = (rows[0] if parts == 1 else rows.any(axis=0)) if mark else None
		return (int(found[:, 0].min()), int(found[:, 1].max()), int(found[:, 2].min()),
			int(found[:, 3].max()), present)

	def _entry_order(self, tids, group_ids, track_ids, positions):
		"""The order that sorts entries by chromosome, group, tile, track
		and position."""

		shift = self.tile.bit_length() - 1
		longest = int(self._lengths.max()).bit_length()
		slots = self._slot_of[track_ids]
		if longest + 25 > 63:
			return numpy.lexsort((positions, slots, positions >> shift, group_ids,
				tids))

		# A group holds fewer than 2**25 tracks (_MAX_GROUP_BASES at the
		# smallest tile), so the slot takes 25 bits between the tile and the
		# offset in it, which together take the chromosome's bits.
		low = ((positions >> shift) << (shift + 25)) | (slots << shift) | (
			positions & (self.tile - 1))
		high = tids * len(self._groups) + group_ids
		if (high[1:] == high[:-1]).all():
			return numpy.argsort(low, kind='stable')
		# One key of the two sorts in a third of a lexsort's time where the
		# chromosome and group fit above the position's bits.
		high_bits = int(high.max()).bit_length()
		if longest + 25 + high_bits <= 63:
			return numpy.argsort((high << (longest + 25)) | low, kind='stable')
		return numpy.lexsort((low, high))

	def _declared_integers(self):
		"""Which tracks were given an integer dtype, which a write checks its
		values against; the records hold no other dtype until close."""

		if self._integer_tracks is None or len(self._integer_tracks) != len(
				self.tracks):
			self._integer_tracks = numpy.array([track['dtype'] not in (None,
				'float32', 'float64') for track in self.tracks], dtype=bool)
		return self._integer_tracks

	def _integer_limits(self):
		"""The lowest and highest value of each track's integer dtype as
		float64, or -inf and inf for a track without one."""

		declared = self._declared_integers()
		if self._integer_limits_of is None or len(self._integer_limits_of[0]) != \
				len(declared):
			floor = numpy.full(len(declared), -numpy.inf)
			ceiling = numpy.full(len(declared), numpy.inf)
			for i in numpy.flatnonzero(declared).tolist():
				info = numpy.iinfo(self.tracks[i]['dtype'])
				floor[i], ceiling[i] = info.min, info.max
			self._integer_limits_of = floor, ceiling
		return self._integer_limits_of

	def _radix_entries(self, tids, single, track_ids, positions, values, top):
		"""The entries in the order `_entry_order` gives, with each array
		gathered into it, by a radix sort of one key per entry on the pool:
		(order, tids, positions, slots in their groups, group ids, values as
		float64, sorted keys), or None when the key would take more than 63
		bits. `top` is the largest position."""

		n = len(positions)
		shift = self.tile.bit_length() - 1
		n_groups = len(self._groups)
		tile_bits = max(1, (top >> shift).bit_length())
		slot_bits = max(1, int(self._slot_of.max()).bit_length())
		top_tid = 0 if single else int(tids.max())
		high_bits = max(1, (top_tid * n_groups + n_groups - 1).bit_length())
		bits = high_bits + tile_bits + slot_bits + shift
		if bits > 63:
			return None

		if not values.dtype.isnative or (values.dtype.kind == 'f' and values.dtype
				not in (numpy.float32, numpy.float64)):
			values = values.astype(numpy.float64)
		n_chunks = self.n_jobs if self._pool is not None and n >= \
			_RADIX_PARALLEL else 1
		cuts = numpy.arange(n_chunks + 1, dtype=numpy.int64) * n // n_chunks
		keyed = numpy.zeros(1, dtype=numpy.int64) if single else tids
		keys = numpy.empty(n, dtype=numpy.int64)
		counted = []
		_each(self._pool, n_chunks, lambda c: counted.append(_entry_keys(
			positions, track_ids, keyed, not single, self._group_of, self._slot_of,
			n_groups, shift, slot_bits, tile_bits, _MERGE_REACH, keys, cuts[c],
			cuts[c + 1])))
		descents, far, back = numpy.sum(counted, axis=0).tolist()
		descents += int((keys[cuts[1:-1]] < keys[cuts[1:-1] - 1]).sum())
		back += int((positions[cuts[1:-1]] < positions[cuts[1:-1] - 1]).sum())
		merge = descents <= _MERGE_RUNS or (n_chunks == 1 and far * _MERGE_FAR <= n
			and (descents * _MERGE_DESCENTS <= n or n < _MERGE_SMALL))
		if descents == 0:
			# Keys already in order, as entries given in the writer's order
			# are: the stable order is the entries' own, so nothing is sorted
			# and the values are taken as they are, in parts on the pool.
			merge = False
			# Track order and the pool keep the values after the call returns,
			# when the caller may change its array.
			if values.dtype != numpy.float64 or (self._copies and (self._pool is
					not None or self.order == 'tracks')):
				widened = numpy.empty(n, dtype=numpy.float64)
				_each(self._pool, n_chunks, lambda c: numpy.copyto(widened[cuts[c]:cuts[
					c + 1]], values[cuts[c]:cuts[c + 1]]))
				values = widened

			def order(n=n):
				return numpy.arange(n)
		elif merge:
			# Keys in a few runs, or on one thread keys out of order only
			# near each other and seldom, as reads given in position order
			# are, sort faster by numpy's merge sort; a contact map's columns
			# each go back to its first rows, and a single-cell contact map's
			# cells interleave within each tile.
			order = numpy.argsort(keys, kind='stable')
			keys = keys[order]
		else:
			# The values move with their keys, in place of their order, which
			# a message alone needs and finds again by numpy's stable sort of
			# the same keys. With positions in order, keys that agree above
			# the offset are already in order of it, so the offset's bits
			# need no pass.
			keys, values = _radix_order(keys, bits, self._pool, n_chunks, shift if
				back == 0 else 0, values)

			def order(positions=positions, track_ids=track_ids, keyed=keyed):
				again = numpy.empty(n, dtype=numpy.int64)
				_entry_keys(positions, track_ids, keyed, not single, self._group_of,
					self._slot_of, n_groups, shift, slot_bits, tile_bits, _MERGE_REACH,
					again, 0, n)
				return numpy.argsort(again, kind='stable')

		out = [numpy.empty(n, dtype=numpy.int64), numpy.empty(n, dtype=numpy.int64),
			numpy.empty(n, dtype=numpy.int64), numpy.empty(0 if single else n,
			dtype=numpy.int64)]
		repeats = []
		if merge:
			gathered = numpy.empty(n, dtype=numpy.float64)
			_each(self._pool, n_chunks, lambda c: repeats.append(_entry_gather(keys,
				order, values, not single, shift, slot_bits, tile_bits, n_groups,
				cuts[c], cuts[c + 1], out[0], out[1], gathered, out[2], out[3])))
			values = gathered
		else:
			_each(self._pool, n_chunks, lambda c: repeats.append(_entry_decode(keys,
				not single, shift, slot_bits, tile_bits, n_groups, cuts[c], cuts[c +
				1], *out)))
		repeats = [r for r in repeats if r >= 0]
		positions, slots, group_ids, tids_out = out
		if not single:
			tids = tids_out
		return order, tids, positions, slots, group_ids, values, keys, min(repeats,
			default=-1), (shift + slot_bits + tile_bits, shift + slot_bits)

	def _write_group(self, g, tid, starts, ends, values, by_base, dtype=None):
		"""Encode one group's items on one chromosome, in order, into chunks,
		and hand them to the compressors. `values` is the block in the
		caller's type, or the kernels' when `dtype` is None; `dtype` is the
		kernels' type for it, which the tasks convert their tiles to."""

		if dtype is None:
			dtype = values.dtype
		self._item_types[g] = dtype

		tile = self.tile
		n_tracks = len(self._groups[g])
		if self._buffers[g] is None:
			self._buffers[g] = numpy.zeros((n_tracks, tile), dtype=numpy.float64)

		first_tile = int(starts[0] // tile)
		open_ = self._open[g]
		continued = False
		if open_ is not None:
			# A tile the earlier calls left open is continued when it is the
			# first of this call's, and sealed otherwise.
			if open_[0] != tid or open_[1] != first_tile:
				self._encode(g, open_[0], numpy.array([open_[1]]), None, None,
					None, False)
			else:
				continued = True
			self._open[g] = None

		# The tiles the items touch; the others stay zero and take nothing. A
		# tile that one window covers whole is encoded from the window's
		# values; the rest are filled into the group's buffer.
		k0, k1 = starts // tile, (ends - 1) // tile
		counts = k1 - k0 + 1
		total = int(counts.sum())
		tiles = numpy.repeat(k0, counts) + numpy.arange(total) - numpy.repeat(
			numpy.cumsum(counts) - counts, counts)
		tiles = numpy.unique(tiles)
		last_tile = int(tiles[-1])

		# The last tile stays open unless its last item ends on its edge, or
		# at the end of the chromosome.
		last_full = int(ends[-1]) == (last_tile + 1) * tile or \
			int(ends[-1]) == int(self._lengths[tid])
		bound = n_tracks * tile * 4 + 16
		per_batch = max(1, _BATCH_BYTES // bound)
		if self._pool is not None:
			# Up to one task per thread from one call, each of at least
			# _WRITE_TASK_BYTES of tiles, so that a call of a few hundred
			# dense tiles keeps the pool busy. Integers of one or two bytes
			# count at their own width: such count tracks encode fast, and a
			# call of them cut as finely as float tracks spent more on its
			# tasks than on its tiles. Their sums are exact, so the cut does
			# not change the file.
			width = min(values.dtype.itemsize, 4) if values.dtype.kind in 'iu' \
				else 4
			tasks = min(self.n_jobs, max(2, len(tiles) * (n_tracks * tile * width +
				16) // _WRITE_TASK_BYTES))
			per_batch = max(1, min(per_batch, -(-len(tiles) // tasks)))

		# Whole tiles belong to the window that covers them, and the segments
		# of whole and of partial tiles are encoded in tile order, so that
		# each run of chunks in the index spans only its own tiles.
		full_tiles = numpy.zeros(0, dtype=numpy.int64)
		full_items = numpy.zeros(0, dtype=numpy.int64)
		if by_base:
			f0 = -(-starts // tile)
			f1 = ends // tile - 1
			whole = numpy.flatnonzero(f1 >= f0)
			if len(whole) > 0:
				spans = f1[whole] - f0[whole] + 1
				full_tiles = numpy.repeat(f0[whole], spans) + numpy.arange(int(
					spans.sum())) - numpy.repeat(numpy.cumsum(spans) - spans, spans)
				full_items = numpy.repeat(whole, spans)

		is_full = numpy.isin(tiles, full_tiles)
		cuts = numpy.concatenate([[0], numpy.flatnonzero(is_full[1:] !=
			is_full[:-1]) + 1, [len(tiles)]])
		edges = None
		for a, b in zip(cuts[:-1], cuts[1:]):
			if is_full[a]:
				items = full_items[numpy.searchsorted(full_tiles, tiles[a:b])]
				columns = tiles[a:b] * tile - starts[items]
				for e in range(a, b, per_batch):
					f = min(b, e + per_batch)
					self._encode_dense(g, tid, values, items[e - a:f - a],
						columns[e - a:f - a], tiles[e:f], dtype)
			else:
				if edges is None:
					edges = self._edges(starts, ends, values, by_base, dtype)
				e_starts, e_ends = edges[0], edges[1]
				segment = tiles[a:b]
				lo = numpy.searchsorted(e_ends, segment * tile, side='right')
				hi = numpy.searchsorted(e_starts, (segment + 1) * tile,
					side='left')
				for e in range(0, len(segment), per_batch):
					f = min(len(segment), e + per_batch)
					keep_last = b == len(tiles) and f == len(segment) and \
						not last_full
					self._encode(g, tid, segment[e:f], lo[e:f], hi[e:f], edges,
						keep_last, continued and a == 0 and e == 0)

		if not last_full:
			self._open[g] = (tid, last_tile)

		self._note_written(g, tid, int(ends[-1]))

	def _write_waves(self, blocks, copies, values, tids, starts, ends, dtype):
		"""Encode a write's blocks in order, those of `copies` copied first
		in waves of at most _COPY_WAVE_BYTES per thread: a block to copy is
		[g, a, b, its bytes], and `copies` holds (its index, a, b, slots);
		any other is [g, a, b, slots], made by `_block_of` as it is encoded.
		Before a wave is copied the writer waits for the encoding of the
		waves before the last one, so that a call holds the copies of two
		waves at most, whatever its size."""

		cap = max(_COPY_ON_POOL, _COPY_WAVE_BYTES * self.n_jobs)
		queued = {k: job for job in copies for k in (job[0],)}
		waves = collections.deque()
		k = 0
		while k < len(blocks):
			wave, size, end = [], 0, k
			while end < len(blocks) and (end == k or size < cap):
				if end in queued:
					wave.append(queued[end])
					size += blocks[end][3]
				end += 1
			while len(waves) > 1:
				wait(waves.popleft())
			for (j, _, _, _), block in zip(wave, self._private(values, wave)):
				blocks[j][3] = block
			before = len(self._inflight)
			for g, a, b, block in blocks[k:end]:
				if k not in queued:
					block = self._block_of(values, a, b, block, dtype)
				blocks[k][3] = None
				self._write_group(g, int(tids[a]), starts[a:b], ends[a:b], block,
					values.ndim == 3, dtype)
				k += 1
			waves.append([item[0] for item in self._inflight[before:] if hasattr(
				item[0], 'done')])

	def _block_of(self, values, a, b, slots, dtype):
		"""Windows or intervals a to b of a write's values, with the channels
		`slots` (every one when None), as the encoders take them. Intervals,
		a value per track, are converted here, since the block is small, and
		copied when the pool encodes them after the call returns, unless
		`_copies` is off; windows are copied by `_private` when the pool
		encodes them, and otherwise every task runs inside the call, so the
		caller's array is not read after it returns."""

		block = values[a:b] if slots is None else values[a:b, slots]
		if values.ndim == 2:
			if self._pool is not None and self._copies:
				return numpy.array(block[:, :, None], dtype=dtype, order='C')
			return numpy.ascontiguousarray(block[:, :, None], dtype=dtype)
		return numpy.ascontiguousarray(block)

	def _private(self, values, jobs):
		"""Copies of blocks of a write's values, each job (k, a, b, slots)
		windows a to b with the channels `slots`, or every channel when
		None, as a C-contiguous array of its own in its own type: in pieces
		on the pool, cut over every job's at once, when they are large
		together, since one thread's copy, and a second one where a group
		takes some of the channels, would otherwise be most of what this
		thread does in a write of many tracks."""

		if not jobs:
			return []
		width, itemsize = values.shape[2], values.dtype.itemsize
		n_slots = [values.shape[1] if slots is None else len(slots) for _, _, _,
			slots in jobs]
		nbytes = sum((b - a) * n * width * itemsize for (_, a, b, _), n in zip(jobs,
			n_slots))
		if nbytes < _COPY_ON_POOL or not _kernel_values(values.dtype):
			return [numpy.array(values[a:b], order='C') if slots is None else
				numpy.ascontiguousarray(values[a:b, slots]) for _, a, b, slots in jobs]

		outs, indexes = [], []
		per_row = -(-width // _GATHER_BASES)
		firsts = [0]
		for (_, a, b, slots), n in zip(jobs, n_slots):
			outs.append(numpy.empty((b - a, n, width), dtype=values.dtype))
			indexes.append(numpy.arange(n, dtype=numpy.int64) if slots is None else
				numpy.ascontiguousarray(slots, dtype=numpy.int64))
			firsts.append(firsts[-1] + (b - a) * n * per_row)
		pieces = firsts[-1]
		parts = max(1, min(self.n_jobs, pieces, nbytes // _COPY_PART_BYTES))
		cuts = (numpy.arange(parts + 1, dtype=numpy.int64) * pieces // parts).tolist()

		def part(c):
			# The pieces of part c, of one job after another.
			lo, hi = cuts[c], cuts[c + 1]
			j = bisect.bisect_right(firsts, lo) - 1
			while lo < hi:
				end = min(hi, firsts[j + 1])
				_gather_block(values, jobs[j][1], indexes[j], outs[j], lo - firsts[j],
					end - firsts[j], _GATHER_BASES)
				lo = end
				j += 1

		_each(self._pool, parts, part)
		return outs

	def _check_declared(self, values, declared, limits):
		"""Raise if the values of a write's channels for tracks with declared
		integer types do not fit them, as `_check_values_fit` raises for the
		first that does not, `declared` being (track, channel) in the order
		they are checked. A window's bases from limits[j] on are passed over,
		when given. One compiled pass over the channels, in parts on the
		pool for a large call, for windows of more than one base."""

		# Intervals and windows of one base stay in numpy, which checks them
		# as fast, at a lower peak.
		if not _kernel_values(values.dtype) or values.ndim == 2 or values.shape[
				2] == 1:
			inside = None if limits is None else numpy.arange(values.shape[2])[None,
				:] < limits[:, None]
			for i, channel in declared:
				block = values[:, channel]
				if inside is not None:
					block = block[inside]
				_check_values_fit(self.tracks[i]['name'], self.tracks[i]['dtype'],
					block)
			return

		n, width = values.shape[0], values.shape[2]
		stops = _NO_PAIRS if limits is None else numpy.minimum(limits,
			width).astype(numpy.int64)
		channels = numpy.array([channel for _, channel in declared],
			dtype=numpy.int64)
		info = [numpy.iinfo(self.tracks[i]['dtype']) for i, _ in declared]
		lows = numpy.array([float(x.min) for x in info], dtype=numpy.float64)
		highs = numpy.array([float(x.max) for x in info], dtype=numpy.float64)
		parts = self._check_parts(n * len(declared) * width * values.dtype.itemsize)
		flags = numpy.zeros((parts, len(declared)), dtype=numpy.uint8)
		# Parts cut the bases of a call of few windows, and the windows of
		# a call of many.
		by_bases = width >= parts * _GATHER_BASES or n < parts
		cuts = numpy.arange(parts + 1, dtype=numpy.int64) * (width if by_bases
			else n) // parts
		_each(self._pool, parts, lambda c: _fit_flags(values, channels, stops,
			lows, highs, 0 if by_bases else cuts[c], n if by_bases else cuts[c +
			1], cuts[c] if by_bases else 0, cuts[c + 1] if by_bases else width,
			flags[c]))
		found = numpy.bitwise_or.reduce(flags, axis=0)
		for k, (i, _) in enumerate(declared):
			name, dtype = self.tracks[i]['name'], self.tracks[i]['dtype']
			if found[k] & 1:
				raise ValueError("track {!r} is {}, and a value is NaN.".format(name,
					dtype))
			if found[k] & 2:
				raise ValueError("track {!r} is {}, and a value is not an integer."
					.format(name, dtype))
			if found[k] & 12:
				raise ValueError("track {!r} is {}, and a value is outside {} to {}."
					.format(name, dtype, info[k].min, info[k].max))

	def _edges(self, starts, ends, values, by_base, dtype):
		"""The items of a block that the buffer encoder sees, in the
		kernels' type: for windows, only the parts outside their whole tiles
		(a window's first and last partial tile, or the whole of a window
		that covers no tile), as items of at most two tiles' width, so that
		the thread converts the edges of the windows rather than the block;
		intervals and blocks already of the kernels' type as they are."""

		small = values.dtype == dtype and values.shape[2] <= 2 * self.tile
		if not by_base or small:
			return (starts, ends, numpy.ascontiguousarray(values, dtype=dtype),
				by_base)
		tile = self.tile
		width = values.shape[2]
		f0 = -(-starts // tile)
		f1 = ends // tile - 1
		whole = f1 >= f0
		if not whole.any():
			return (starts, ends, numpy.ascontiguousarray(values, dtype=dtype),
				by_base)
		e_starts, e_ends, e_values = [], [], []
		edge = min(width, 2 * tile)
		for j in numpy.flatnonzero(whole).tolist():
			s, e = int(starts[j]), int(ends[j])
			left, right = int(f0[j]) * tile, int(f1[j] + 1) * tile
			if s < left:
				e_starts.append(s)
				e_ends.append(left)
				e_values.append(values[j, :, :left - s])
			if right < e:
				e_starts.append(right)
				e_ends.append(e)
				e_values.append(values[j, :, right - s:e - s])
		for j in numpy.flatnonzero(~whole).tolist():
			e_starts.append(int(starts[j]))
			e_ends.append(int(ends[j]))
			e_values.append(values[j, :, :int(ends[j] - starts[j])])
		order = numpy.argsort(e_starts, kind='stable')
		out = numpy.zeros((len(order), values.shape[1], edge), dtype=dtype)
		for k, j in enumerate(order.tolist()):
			piece = e_values[j]
			out[k, :, :piece.shape[1]] = piece
		return (numpy.array(e_starts, dtype=numpy.int64)[order], numpy.array(
			e_ends, dtype=numpy.int64)[order], out, True)

	def _note_written(self, g, tid, end):
		last = self._last[g]
		if last is not None and last[0] != tid:
			self._done[g].add(last[0])
		self._last[g] = (tid, end)

	def _write_group_entries(self, g, tid, slots, positions, values, pieces,
		by_track=False):
		"""Cut one group's nonzero bases on one chromosome, sorted by tile,
		track and position, into batches of whole tiles, added to `pieces`
		for `_submit_pieces` to encode on the pool. This thread only finds
		where to cut; each task finds its own tiles, and with `by_track`,
		where `slots` holds track ids, its tracks' slots."""

		tile = self.tile
		n_tracks = len(self._groups[g])
		open_ = self._open[g]
		if open_ is not None:
			# The open tile's chunk goes to the file before the pieces after it.
			self._submit_pieces(pieces)
			self._encode(g, open_[0], numpy.array([open_[1]]), None, None, None,
				False)
			self._open[g] = None

		# Batches of tiles that hold about _BATCH_BYTES of entries, or fewer
		# so that each thread gets several, but not fewer than
		# _ENTRIES_PER_BATCH, since each batch costs this thread its
		# bookkeeping: with 32 threads and a few hundred thousand entries
		# per batch, that bookkeeping was most of what this thread did.
		per_batch = _BATCH_BYTES // 8
		if self._pool is not None:
			per_batch = max(_ENTRIES_PER_BATCH, min(per_batch, len(positions) // (
				_BATCHES_PER_THREAD * self.n_jobs)))
		max_tiles = max(1, _BATCH_BYTES // (4 * n_tracks + 24))
		if len(positions) <= per_batch and int(positions[-1]) // tile - int(
				positions[0]) // tile < max_tiles:
			cuts = [0, len(positions)]
		else:
			cuts = _tile_cuts(positions, tile, per_batch, max_tiles).tolist()
		for e0, e1 in zip(cuts[:-1], cuts[1:]):
			pieces.append((g, tid, slots[e0:e1], positions[e0:e1], values[e0:e1],
				n_tracks, by_track))

		self._sealed[g] = (tid, int(positions[-1]) // tile)
		self._note_written(g, tid, int(positions[-1]) + 1)

	def _submit_pieces(self, pieces):
		"""Hand batches of entries from `_write_group_entries` to the pool in
		order, packing consecutive ones into a task until it holds a share
		of the call's entries, and at least _PACK_ENTRIES, since a task or
		an encoder call per small piece cost its dispatch and bookkeeping:
		Hi-C's groups hold a few hundred entries on each chromosome. A task
		holds a row of statistics per track of each piece until its chunks
		are written, so it takes at most _PACK_ROWS of them. Without a pool
		each task runs here. Empties `pieces`."""

		if len(pieces) == 0:
			return
		total = sum(len(piece[3]) for piece in pieces)
		share = _PACK_ENTRIES if self._pool is None else max(_PACK_ENTRIES,
			total // (_BATCHES_PER_THREAD * self.n_jobs))
		task, size, rows = [], 0, 0
		for k, piece in enumerate(pieces):
			task.append(piece)
			size += len(piece[3])
			rows += piece[5]
			if size >= share or rows >= _PACK_ROWS or k == len(pieces) - 1:
				g = [piece[0] for piece in task]
				result = self._entries_tasks(task) if self._pool is None else \
					self._pool.submit(self._entries_tasks, task)
				self._inflight.append((result, g, 'pieces'))
				task, size, rows = [], 0, 0
		pieces.clear()

	def _entries_tasks(self, pieces):
		"""Encode and compress pieces of entries, each a group's on one
		chromosome sorted by tile, track and position, its tracks given by
		their slots in the group, or by their ids with `by_track`, through
		one encoder call per buffer, for the writing thread: one buffer of
		every piece's chunks, then per piece its live tile records, its
		bytes in the buffer, its stats and its summary. The encoder stops
		before a tile that might not fit its buffer, which holds at most
		about _ENTRIES_GO_BYTES, and is called again from there."""

		tile = self.tile
		lengths = numpy.array([len(piece[3]) for piece in pieces],
			dtype=numpy.int64)
		at = numpy.concatenate([[0], numpy.cumsum(lengths)])
		if len(pieces) == 1:
			slots, positions, values = pieces[0][2], pieces[0][3], pieces[0][4]
			if pieces[0][6]:
				slots = self._slot_of[slots]
		else:
			slots = numpy.concatenate([self._slot_of[piece[2]] if piece[6] else
				piece[2] for piece in pieces])
			positions = numpy.concatenate([piece[3] for piece in pieces])
			values = numpy.concatenate([piece[4] for piece in pieces])

		# One call without the GIL where libdeflate is the engine, or at level
		# 0, and libdeflate's crc32 loads.
		functions = _deflate_functions() if self.level == 0 or self.engine == \
			'libdeflate' else None
		if functions is not None:
			return self._entries_task(pieces, lengths, slots, positions, values,
				functions)

		# The tiles of every piece, a piece starting a tile of its own.
		all_tiles = positions // tile
		change = numpy.empty(len(positions), dtype=numpy.bool_)
		change[0] = True
		numpy.not_equal(all_tiles[1:], all_tiles[:-1], out=change[1:])
		change[at[1:-1]] = True
		first = numpy.append(numpy.flatnonzero(change), len(positions))
		tiles = all_tiles[first[:-1]]
		del all_tiles, change
		n_tiles = len(tiles)
		piece_tiles = numpy.searchsorted(first, at)
		per_piece = numpy.diff(piece_tiles)
		piece_tracks = numpy.array([piece[5] for piece in pieces],
			dtype=numpy.int64)
		class_at = numpy.concatenate([[0], numpy.cumsum(piece_tracks)])
		classes = numpy.concatenate([self._classes[piece[0]] for piece in pieces])
		sums_at = numpy.concatenate([[0], numpy.cumsum(per_piece * piece_tracks)])
		stats = numpy.zeros((int(class_at[-1]), 6), dtype=numpy.float64)
		stats[:, 2], stats[:, 3] = numpy.inf, -numpy.inf
		# Each tile's sums are kept only for groups that keep summaries: a
		# (tiles, tracks) array per piece of thousands of cells or bins is
		# otherwise only touched pages.
		keeps = self._keeps_any(pieces)
		tile_sums = numpy.zeros(int(sums_at[-1]) if keeps else 0,
			dtype=numpy.float32)
		tids = numpy.array([piece[1] for piece in pieces], dtype=numpy.int64)
		file_tiles = self._tile_offsets[numpy.repeat(tids, per_piece)] + tiles

		# The most a tile's chunk may take, and the bytes every tile at once
		# may, as the encoder bounds them.
		counts = numpy.diff(first)
		tracks_of = numpy.repeat(piece_tracks, per_piece)
		need = numpy.maximum(4 + 4 * tracks_of + 11 * counts + 16, 24 + 18 *
			counts + 16)
		room = numpy.cumsum((4 * tracks_of + 24 + 18 * counts)[::-1])[::-1]

		parts = []
		kinds_all = numpy.zeros(n_tiles, dtype=numpy.uint8)
		t = 0
		while t < n_tiles:
			# A buffer per go: an uncompressed part is a view of its buffer,
			# which the next go must not write over.
			out = numpy.empty(min(int(room[t]) + 16, _ENTRIES_GO_BYTES + int(need[
				t:].max())), dtype=numpy.uint8)
			bounds = numpy.zeros(n_tiles - t + 1, dtype=numpy.int64)
			kinds = numpy.zeros(n_tiles - t, dtype=numpy.uint8)
			done = _encode_pieces(tile, piece_tracks, piece_tiles, class_at,
				classes, stats, sums_at, tile_sums, tiles, first, slots, positions,
				values, self._matrix, self.level > 0, out, bounds, kinds, t) - t
			if done == 0:
				raise RuntimeError("a tile did not fit an empty encode buffer.")
			parts.append(self._compress(0, file_tiles[t:], done, out, bounds,
				kinds))
			kinds_all[t:t + done] = kinds[:done]
			t += done
		compressed, sizes, raw, kinds, where, crcs = _gather_parts(parts)

		# Split by piece: the live tiles, their bytes, stats and summaries.
		live_at = numpy.concatenate([[0], numpy.cumsum(numpy.add.reduceat(
			kinds_all != 0, piece_tiles[:-1]).astype(numpy.int64))])
		records = numpy.zeros(len(where), dtype=_LIVE)
		records['tile'] = where
		records['kind'] = kinds
		records['size'] = sizes
		records['raw'] = raw
		records['crc'] = crcs
		byte_at = numpy.concatenate([[0], numpy.cumsum(sizes)])
		lives, totals, summaries = [], [], []
		for p, piece in enumerate(pieces):
			lo, hi = int(live_at[p]), int(live_at[p + 1])
			lives.append(records[lo:hi])
			totals.append(int(byte_at[hi] - byte_at[lo]))
			a, b = int(piece_tiles[p]), int(piece_tiles[p + 1])
			summaries.append(self._summary_of(piece[0], piece[1], tiles[a:b],
				tile_sums[sums_at[p]:sums_at[p + 1]].reshape(b - a, int(piece_tracks[
				p]))) if keeps else None)
		return compressed[:int(byte_at[-1])], lives, totals, stats, summaries

	def _entries_task(self, pieces, lengths, slots, positions, values,
		functions):
		"""`_entries_tasks` through `_entries_plan` and `_entries_task`, the
		encoder's buffer made between them."""

		at = numpy.zeros(len(pieces) + 1, dtype=numpy.int64)
		numpy.cumsum(lengths, out=at[1:])
		piece_tracks = numpy.array([piece[5] for piece in pieces],
			dtype=numpy.int64)
		piece_tids = numpy.array([piece[1] for piece in pieces], dtype=numpy.int64)
		classes = numpy.concatenate([self._classes[piece[0]] for piece in pieces])
		first, piece_tiles, tiles, file_tiles, need_after, room = _entries_plan(
			self.tile, at, piece_tracks, piece_tids, self._tile_offsets, positions)
		out = numpy.empty(int(min(room[0] + 16, _ENTRIES_GO_BYTES + need_after[0])),
			dtype=numpy.uint8)
		(stream, used, sizes, raw, kinds, where, crcs, live_at, stats, tile_sums,
			status) = _entries_task(functions, self.level, self.tile, piece_tracks,
			first, piece_tiles, tiles, file_tiles, need_after, room, classes, slots,
			positions, values, self._keeps_any(pieces), self._matrix,
			_ENTRIES_GO_BYTES, out)
		if status == -2:
			raise MemoryError("libdeflate could not allocate a compressor.")
		if status == -3:
			raise RuntimeError("a tile did not fit an empty encode buffer.")
		if status >= 0:
			raise RuntimeError("block {} could not be compressed.".format(status))

		# Split by piece: the live tiles, their bytes, stats and summaries.
		records = numpy.zeros(len(where), dtype=_LIVE)
		records['tile'] = where
		records['kind'] = kinds
		records['size'] = sizes
		records['raw'] = raw
		records['crc'] = crcs
		byte_at = numpy.zeros(len(sizes) + 1, dtype=numpy.int64)
		numpy.cumsum(sizes, out=byte_at[1:])
		live_at, byte_at = live_at.tolist(), byte_at.tolist()
		lives = [records[live_at[p]:live_at[p + 1]] for p in range(len(pieces))]
		totals = [byte_at[live_at[p + 1]] - byte_at[live_at[p]] for p in range(
			len(pieces))]
		summaries = [None] * len(pieces)
		if self._keeps_any(pieces):
			sums_at = numpy.concatenate([[0], numpy.cumsum(numpy.diff(piece_tiles) *
				piece_tracks)])
			for p, piece in enumerate(pieces):
				a, b = int(piece_tiles[p]), int(piece_tiles[p + 1])
				summaries[p] = self._summary_of(piece[0], piece[1], tiles[a:b],
					tile_sums[sums_at[p]:sums_at[p + 1]].reshape(b - a, int(
					piece_tracks[p])))
		return stream[:used], lives, totals, stats, summaries

	def _encode_dense(self, g, tid, values, items, columns, tiles, dtype):
		"""Encode whole tiles covered by windows, each tile from window
		items[t] at column columns[t], on the pool when there is one, and
		compress them in the same task."""

		task = (self._dense_task, g, tid, values, items, columns, tiles, dtype)
		if self._pool is None:
			self._inflight.append((task[0](*task[1:]), g, None))
		else:
			self._inflight.append((self._pool.submit(*task), g, None))

	def _dense_task(self, g, tid, values, items, columns, tiles, dtype):
		"""Encode and compress one batch of whole tiles. Returns (compressed
		bytes, sizes, raw sizes, kind bytes, file tiles, stats) of the live
		tiles. A block that is not of the kernels' type has the batch's own
		tiles converted here, on the pool; one that is, as the converters'
		float32 windows are, is read in place."""

		n_tracks = len(self._groups[g])
		tile = self.tile
		n = len(tiles)
		if values.dtype != dtype:
			rows, items = numpy.unique(items, return_inverse=True)
			c0, c1 = int(columns.min()), int(columns.max()) + tile
			if len(rows) == 1:
				# One window's tiles: a view, converted in one pass.
				values = numpy.ascontiguousarray(values[int(rows[0]), :, c0:c1],
					dtype=dtype)[None]
			else:
				converted = numpy.empty((len(rows), n_tracks, c1 - c0),
					dtype=dtype)
				for k, r in enumerate(rows.tolist()):
					converted[k] = values[r, :, c0:c1]
				values = converted
			columns = columns - c0
		items = numpy.ascontiguousarray(items, dtype=numpy.int64)
		stats = numpy.zeros((n_tracks, 6), dtype=numpy.float64)
		stats[:, 2], stats[:, 3] = numpy.inf, -numpy.inf
		tile_sums = numpy.zeros((n, n_tracks), dtype=numpy.float32)
		parts = []
		t = 0
		# The buffer holds every tile at four bytes per value and one more
		# at eight; a batch with float64 chunks is encoded in several goes.
		while t < n:
			out = numpy.empty((n - t) * (n_tracks * tile * 4 + 16) + n_tracks *
				tile * 4, dtype=numpy.uint8)
			bounds = numpy.zeros(n - t + 1, dtype=numpy.int64)
			kinds = numpy.zeros(n - t, dtype=numpy.uint8)
			done = _encode_dense_tiles(tile, values, items[t:], columns[t:],
				self._classes[g], self._matrix, self.level > 0, out, bounds, kinds,
				stats, tile_sums[t:])
			parts.append(self._compress(tid, tiles[t:], done, out, bounds,
				kinds))
			t += done
		return _gather_parts(parts) + (stats, self._summary_of(g, tid, tiles,
			tile_sums))

	def _encode(self, g, tid, tiles, lo, hi, items, keep_last, continued=True):
		"""Encode a batch of tiles of one group and chromosome and hand the
		chunks to the compressors. The group's buffer holds what the earlier
		calls left in the open tile, which is the first of the batch when
		`continued`, and gets the last tile with `keep_last`, so those two
		are encoded on this thread; with a pool, the tiles between them are
		encoded on it, each task with a buffer of its own, when they are
		more than one."""

		n = len(tiles)
		first = 1 if continued else 0
		last = n - 1 if keep_last else n
		# A batch of one tile, as a window's partial edge tile is, is encoded
		# here: a task for it would hold the window's edges until it ran.
		if self._pool is None or items is None or last - first < 2:
			self._encode_here(g, tid, tiles, lo, hi, items, keep_last)
			return
		batch = _Fold(g, tid, tiles, keep_last)
		if first:
			self._encode_here(g, tid, tiles[:first], lo[:first], hi[:first],
				items, False, batch)
		future = self._pool.submit(self._intervals_task, g, tid, tiles[first:last],
			lo[first:last], hi[first:last], items)
		batch.pieces.append(future)
		batch.entries.append([future, g, 'exact', 0])
		self._inflight.append(batch.entries[-1])
		if keep_last:
			self._encode_here(g, tid, tiles[last:], lo[last:], hi[last:], items,
				True, batch)
		self._folds.append(batch)

	def _intervals_task(self, g, tid, tiles, lo, hi, items):
		"""Encode and compress tiles of items on the pool, from a buffer of
		the task's own, with each tile's sums and chunk bytes kept for
		`_settle`."""

		n_tracks = len(self._groups[g])
		tile = self.tile
		starts, ends, values, by_base = items
		buffer = numpy.zeros((n_tracks, tile), dtype=numpy.float64)
		stats = numpy.zeros((n_tracks, 6), dtype=numpy.float64)
		stats[:, 2], stats[:, 3] = numpy.inf, -numpy.inf
		n = len(tiles)
		exact = numpy.zeros((n, n_tracks), dtype=numpy.float64)
		folded = numpy.zeros(n, dtype=numpy.bool_)
		sizes = numpy.zeros(n, dtype=numpy.int64)
		parts = []
		t = 0
		while t < n:
			# A buffer of at most _INTERVAL_BYTES, or two of the largest
			# chunks, refilled as the encoder stops before a tile that might
			# not fit: numpy backs an array of 4 MB or more with huge pages,
			# which a buffer for every tile at once would touch for the few
			# KB that runs chunks take.
			out = numpy.empty(min((n - t) * (n_tracks * tile * 4 + 16) + n_tracks *
				tile * 4, max(_INTERVAL_BYTES, 2 * (n_tracks * tile * 8 + 16))),
				dtype=numpy.uint8)
			bounds = numpy.zeros(n - t + 1, dtype=numpy.int64)
			kinds = numpy.zeros(n - t, dtype=numpy.uint8)
			done = _encode_tiles(tile, tiles[t:], lo[t:], hi[t:], starts, ends,
				values, by_base, buffer, False, self._classes[g], self._matrix,
				self.level > 0, out, bounds, kinds, stats, exact[t:])
			if done == 0:
				raise RuntimeError("a tile did not fit an empty encode buffer.")
			folded[t:t + done] = kinds[:done] != 0
			sizes[t:t + done] = numpy.diff(bounds[:done + 1])
			parts.append(self._compress(tid, tiles[t:], done, out, bounds, kinds))
			t += done
		with numpy.errstate(over='ignore'):
			summary = self._summary_of(g, tid, tiles, exact.astype(numpy.float32))
		return _gather_parts(parts) + (stats, exact, folded, summary, sizes)

	def _encode_here(self, g, tid, tiles, lo, hi, items, keep_last, batch=None):
		"""Run the encoder on a batch of tiles of one group and chromosome,
		on this thread, with the group's buffer, and hand the chunks it made
		to the compressors. With a pool, the batch's statistics are folded
		when the call ends, with those of the pool's batches, in order; as
		a piece of `batch`, its entries in flight count as that batch's."""

		n_tracks = len(self._groups[g])
		tile = self.tile
		if self._buffers[g] is None:
			self._buffers[g] = numpy.zeros((n_tracks, tile), dtype=numpy.float64)
		if items is None:
			starts = numpy.zeros(0, dtype=numpy.int64)
			ends = numpy.zeros(0, dtype=numpy.int64)
			# Of the type the group's items had, so that sealing a tile uses
			# the encoder already loaded for them.
			values = numpy.zeros((0, n_tracks, 1), dtype=self._item_types[g] or
				numpy.float64)
			by_base = False
			lo = hi = numpy.zeros(len(tiles), dtype=numpy.int64)
		else:
			starts, ends, values, by_base = items

		n = len(tiles)
		defer = self._pool is not None
		if defer:
			stats = numpy.zeros((n_tracks, 6), dtype=numpy.float64)
			stats[:, 2], stats[:, 3] = numpy.inf, -numpy.inf
			tile_sums = numpy.zeros((n, n_tracks), dtype=numpy.float64)
			folded = numpy.zeros(n, dtype=numpy.bool_)
			sizes = numpy.zeros(n, dtype=numpy.int64)
		else:
			stats = self._stats[self._groups[g]]
			tile_sums = numpy.zeros((n, n_tracks), dtype=numpy.float32)
		expected = n - 1 if keep_last else n
		t = 0
		while True:
			# The encoder runs at least once, to fill the buffer with a tile
			# it keeps. The buffer holds every tile at four bytes per value
			# and one more at eight; the encoder stops before a tile that
			# might not fit, and is called again from there with the buffer
			# clear.
			out = numpy.empty((n - t) * (n_tracks * tile * 4 + 16) + n_tracks *
				tile * 4, dtype=numpy.uint8)
			bounds = numpy.zeros(n - t + 1, dtype=numpy.int64)
			kinds = numpy.zeros(n - t, dtype=numpy.uint8)
			n_done = _encode_tiles(tile, tiles[t:], lo[t:], hi[t:], starts, ends,
				values, by_base, self._buffers[g], keep_last,
				self._classes[g], self._matrix, self.level > 0, out, bounds, kinds,
				stats, tile_sums[t:])
			live = numpy.flatnonzero(kinds[:n_done])
			args = (tid, tiles[t:], n_done, out, bounds, kinds)
			if defer:
				folded[t:t + n_done] = kinds[:n_done] != 0
				sizes[t:t + n_done] = numpy.diff(bounds[:n_done + 1])
				if len(live) > 0:
					entry = [self._pool.submit(self._compress, *args), g, None, 1 if
						batch is None else 0]
					self._inflight.append(entry)
					if batch is not None:
						batch.entries.append(entry)
			elif len(live) > 0:
				self._inflight.append((self._compress(*args), g, None))
			t += n_done
			if t >= expected:
				break
			if n_done == 0:
				raise RuntimeError("a tile did not fit an empty encode buffer.")
		if defer:
			piece = (tiles[:expected], stats, tile_sums[:expected],
				folded[:expected], sizes[:expected])
			if batch is None:
				batch = _Fold(g, tid, tiles, keep_last)
				self._folds.append(batch)
			batch.pieces.append(piece)
			return
		self._stats[self._groups[g]] = stats
		self._check_overflow(self._groups[g])
		summary = self._summary_of(g, tid, tiles[:expected], tile_sums[:expected])
		if summary is not None:
			self._keep_sum(g, summary)

	def _keep_sum(self, g, summary):
		"""Add a piece of group g's summary, (file tiles, sums of shape (tiles,
		tracks) float32), to those its record will hold."""

		with self._sums_lock:
			self._sums[g].append(summary)
			self._sums_held += summary[0].nbytes + summary[1].nbytes
			self._spill_sums()

	def _spill_sums(self):
		"""Write every piece of summary held in memory to the temporary file,
		in place of which each group's list keeps its offset, once the pieces
		pass _SUMMARY_SPILL_BYTES. The caller holds _sums_lock."""

		if self._sums_held <= _SUMMARY_SPILL_BYTES:
			return
		if self._sums_file is None:
			self._sums_file = tempfile.TemporaryFile(dir=os.path.dirname(
				os.path.abspath(self.path)))
		at = self._sums_file.seek(0, os.SEEK_END)
		for pieces in self._sums:
			for i, piece in enumerate(pieces):
				if isinstance(piece, _SpilledSums):
					continue
				tiles, sums = piece
				raw = tiles.astype('<u4').tobytes() + numpy.ascontiguousarray(sums,
					dtype='<f4').tobytes()
				self._sums_file.write(raw)
				pieces[i] = _SpilledSums(at, len(tiles), sums.shape[1])
				at += len(raw)
		self._sums_file.flush()
		self._sums_held = 0

	def _sums_of(self, g):
		"""Group g's pieces of summary in the order they were kept, those
		spilled read back from the temporary file."""

		pieces = []
		for piece in self._sums[g]:
			if isinstance(piece, _SpilledSums):
				size = 4 * piece.n * (1 + piece.tracks)
				raw = _pread(self._sums_file.fileno(), size, piece.offset)
				if len(raw) != size:
					raise OSError("the temporary file of tile sums was cut short.")
				piece = (numpy.frombuffer(raw[:4 * piece.n], dtype='<u4').astype(
					numpy.int64), numpy.frombuffer(raw[4 * piece.n:], dtype='<f4')
					.reshape(piece.n, piece.tracks))
			pieces.append(piece)
		return pieces

	def _keeps_any(self, pieces):
		"""Whether any piece's group, its first field, keeps a summary."""

		return any(self._keeps[piece[0]] for piece in pieces)

	def _summary_of(self, g, tid, tiles, tile_sums):
		"""The file tiles of these tiles and their tracks' sums, for group
		g's summary, or None when the group keeps none."""

		if not self._keeps[g]:
			return None
		live = numpy.flatnonzero(tile_sums.any(axis=1))
		return self._tile_offsets[tid] + tiles[live], tile_sums[live]

	def _summary_record(self, g, deflater=None):
		"""The summary of group g for the index: the tiles with a nonzero
		sum and each track's sum over them, deflated, with the stream's
		CRC-32, or an empty record. Its streams are deflated by `deflater`,
		a `_SummaryDeflater`, or by zlib when it is None."""

		if not self._keeps[g]:
			return struct.pack('<III', 0, 0, 0) + struct.pack('<I', 0)
		n_tracks = len(self._groups[g])
		pieces = self._sums_of(g)
		tiles = numpy.concatenate([t for t, _ in pieces] + [numpy.zeros(0,
			dtype=numpy.int64)])
		sums = numpy.concatenate([v for _, v in pieces] + [numpy.zeros((0,
			n_tracks), dtype=numpy.float32)]).astype(numpy.float64)
		if len(tiles) == 0:
			stream = self._summary_stream(g, 0, tiles, sums, deflater)
			return struct.pack('<III', 0, len(stream), zlib.crc32(stream)) + \
				stream + self._zoom_section(tiles, sums, g, deflater)
		# Pieces kept in tile order with no tile twice, as most writes keep
		# them, are already the sorted and summed rows.
		if not (tiles[1:] > tiles[:-1]).all():
			order = numpy.argsort(tiles, kind='stable')
			tiles, sums = tiles[order], sums[order]
			first = numpy.concatenate([[True], tiles[1:] != tiles[:-1]])
			starts = numpy.flatnonzero(first)
			# Rounded as the summary stores them, which the zoom levels sum.
			with numpy.errstate(over='ignore'):
				sums = numpy.add.reduceat(sums, starts, axis=0).astype(
					numpy.float32).astype(numpy.float64)
			tiles = tiles[starts]
		stream = self._summary_stream(g, 0, tiles, sums, deflater)
		return struct.pack('<III', len(tiles), len(stream), zlib.crc32(stream)) \
			+ stream + self._zoom_section(tiles, sums, g, deflater)

	def _summary_stream(self, g, level, bins, sums, deflater=None):
		if self._index_builder is not None:
			return self._index_builder.compress(g, level, bins, sums)
		parts = bins.astype('<u4'), sums.astype('<f4' if level == 0 else '<f8')
		if deflater is None:
			return zlib.compress(parts[0].tobytes() + parts[1].tobytes(), 6)
		return deflater(parts)

	def _zoom_section(self, tiles, sums, g, deflater=None):
		"""The zoom levels of a group, from its tile sums (file tiles
		ascending, sums (tiles, tracks) float64): the level count, then per
		level its factor, bin count, stream length and CRC-32, and a zlib
		stream of bin u4 + f8 sums per track over the bins with a sum."""

		parts = [struct.pack('<I', self.zooms)]
		if self.zooms and len(tiles):
			tids = numpy.searchsorted(self._tile_offsets, tiles, side='right') - 1
			local = tiles - self._tile_offsets[tids]
		for k in range(self.zooms):
			factor = 4 ** (k + 1)
			if len(tiles):
				bins = self._zoom_grids[k][0][tids] + local // factor
				first = numpy.flatnonzero(numpy.concatenate([[True], bins[1:] !=
					bins[:-1]]))
				# A tile's sum past float32's range is kept as infinite.
				with numpy.errstate(invalid='ignore'):
					zsums = numpy.add.reduceat(sums, first, axis=0)
				bins = bins[first]
			else:
				bins, zsums = tiles, sums
			stream = self._summary_stream(g, k + 1, bins, zsums, deflater)
			parts.append(struct.pack('<IIII', factor, len(bins), len(stream),
				zlib.crc32(stream)) + stream)
		return b''.join(parts)

	def _check_overflow(self, rows):
		flagged = numpy.flatnonzero(self._stats[rows, 4].astype(numpy.int64) &
			_FLAG_OVERFLOW)
		if len(flagged) > 0:
			i = int(rows[flagged[0]])
			raise ValueError("a value of track {!r} lies beyond float32's range; "
				"declare the track float64 to keep it.".format(self.tracks[i][
				'name']))

	def _compress(self, tid, tiles, n_done, out, bounds, kinds):
		"""Compress the first `n_done` encoded tiles of a batch. Returns
		(compressed bytes, sizes, raw sizes, kind bytes, file tiles, CRCs) of
		the live tiles. A chunk that compression would grow is stored as it
		is, and its kind byte says so. With libdeflate this is one call
		without the GIL, since on many threads each call that lets the GIL
		go waits to take it back; the code below lets it go three times
		among numpy's calls."""

		functions = _deflate_functions() if self.level > 0 and self.engine == \
			'libdeflate' else None
		if functions is not None:
			stream, used, sizes, raw, kinds, gtiles, crcs, status = _deflate_live(
				functions, self.level, out, bounds, kinds, n_done, int(
				self._tile_offsets[tid]), tiles)
			if status == -2:
				raise MemoryError("libdeflate could not allocate a compressor.")
			if status >= 0:
				raise RuntimeError("block {} could not be compressed.".format(status))
			return stream[:used], sizes, raw, kinds, gtiles, crcs

		live = numpy.flatnonzero(kinds[:n_done])
		gtiles = self._tile_offsets[tid] + tiles[:n_done][live]
		if len(live) == 0:
			empty = numpy.zeros(0, dtype=numpy.int64)
			return numpy.zeros(0, dtype=numpy.uint8), empty, empty, kinds[:0], \
				gtiles, empty

		cuts = numpy.append(bounds[live], bounds[n_done])
		raw = numpy.diff(cuts)
		data = out[:bounds[n_done]]
		kinds = kinds[:n_done][live]
		if self.level == 0:
			return data, raw, raw, kinds, gtiles, _crcs(data, cuts)

		compressed, sizes = _compress_blocks(self.engine, self.level, data, cuts)
		# The streams lie at the front of a larger buffer; a batch encoded
		# in several goes is joined from its parts, so each is cut to its
		# streams here.
		compressed = compressed[:int(sizes.sum())]
		grown = numpy.flatnonzero(sizes >= raw)
		if len(grown) == 0:
			return compressed, sizes, raw, kinds, gtiles, _crcs(compressed,
				numpy.concatenate([[0], numpy.cumsum(sizes)]))

		# The streams are laid out back to back; those that grew are
		# replaced by their chunks' own bytes.
		kinds = kinds.copy()
		kinds[grown] |= _STORED
		ends = numpy.cumsum(sizes)
		pieces = []
		for k in range(len(sizes)):
			if sizes[k] >= raw[k]:
				pieces.append(data[cuts[k]:cuts[k + 1]])
				sizes[k] = raw[k]
			else:
				pieces.append(compressed[ends[k] - sizes[k]:ends[k]])
		stream = numpy.concatenate(pieces)
		return stream, sizes, raw, kinds, gtiles, _crcs(stream,
			numpy.concatenate([[0], numpy.cumsum(sizes)]))

	def _write_track_entries(self, t, tid, positions, values, end):
		"""Add one track's nonzero bases on one chromosome, in position
		order, to its pending block, and encode the blocks that are full.
		`end` is where the items the entries came from end, which later
		items on the chromosome must come after."""

		pending = self._pending[t]
		if pending is not None and pending[0] != tid:
			self._flush_track(t)
			pending = None
		if pending is None:
			pending = self._pending[t] = [tid, [], [], 0]

		if values.dtype.kind == 'f' and self._classes[t][0] != _FLOAT64:
			keep = ~(numpy.abs(values) <= _FLOAT32_ZERO)  # NaN is kept
		else:
			keep = values != 0
		if not keep.all():
			positions, values = positions[keep], values[keep]
		if len(positions) > 0:
			pending[1].append(positions)
			pending[2].append(values.astype(numpy.float64, copy=False))
			pending[3] += len(positions)
			if pending[3] >= _BLOCK_ENTRIES:
				self._flush_track(t, final=False)

		self._note_written(t, tid, end)

	def _write_tracks_entries(self, tracks, tids, positions, values, bounds):
		"""`_write_track_entries` of each piece bounds[k] to bounds[k + 1] - 1
		of a call's entries, sorted by chromosome, track and position, the
		piece's track and chromosome being tracks[bounds[k]] and
		tids[bounds[k]], in one loop."""

		firsts, stops = bounds[:-1], bounds[1:]
		ends = (positions[stops - 1] + 1).tolist()
		ts, ids = tracks[firsts].tolist(), tids[firsts].tolist()
		values = values.astype(numpy.float64, copy=False)
		# Zeros are left out, though each piece still counts as written; a
		# piece with zeros keeps a copy of its other entries, as each track
		# frees its own when it flushes, and the rest are views of the call's.
		keep = ~(numpy.abs(values) <= _FLOAT32_ZERO)  # NaN is kept
		if not keep.all():
			keep |= (values != 0) & (numpy.concatenate(self._classes)[tracks] ==
				_FLOAT64)
		zeros = [False] * len(ts)
		if not keep.all():
			at = numpy.concatenate([[0], numpy.cumsum(keep)])
			kept_positions, kept_values = positions[keep], values[keep]
			kept_firsts, kept_stops = at[firsts].tolist(), at[stops].tolist()
			zeros = ((at[stops] - at[firsts]) < (stops - firsts)).tolist()
		pending_of, last_of, done_of = self._pending, self._last, self._done
		for k, (t, tid, a, b, end) in enumerate(zip(ts, ids, firsts.tolist(),
				stops.tolist(), ends)):
			pending = pending_of[t]
			if pending is not None and pending[0] != tid:
				self._flush_track(t)
				pending = None
			if pending is None:
				pending = pending_of[t] = [tid, [], [], 0]
			if zeros[k]:
				a, b = kept_firsts[k], kept_stops[k]
				piece = kept_positions[a:b].copy(), kept_values[a:b].copy()
			else:
				piece = positions[a:b], values[a:b]
			if b > a:
				pending[1].append(piece[0])
				pending[2].append(piece[1])
				pending[3] += b - a
				if pending[3] >= _BLOCK_ENTRIES:
					self._flush_track(t, final=False)
			last = last_of[t]
			if last is not None and last[0] != tid:
				done_of[t].add(last[0])
			last_of[t] = (tid, end)

	def _flush_track(self, t, final=True):
		"""Encode the pending entries of track t as blocks: every full block,
		and the rest too when `final`."""

		pending = self._pending[t]
		if pending is None or pending[3] == 0:
			self._pending[t] = None
			return

		tid = pending[0]
		positions = pending[1][0] if len(pending[1]) == 1 else numpy.concatenate(
			pending[1])
		values = pending[2][0] if len(pending[2]) == 1 else numpy.concatenate(
			pending[2])
		n = len(positions)
		n_blocks = n // _BLOCK_ENTRIES if not final else -(-n // _BLOCK_ENTRIES)
		cut = n_blocks * _BLOCK_ENTRIES if not final else n
		if n_blocks == 0:
			return
		if cut < n:
			self._pending[t] = [tid, [positions[cut:]], [values[cut:]], n - cut]
		else:
			self._pending[t] = None

		self._block_jobs.append((t, tid, positions[:cut], values[:cut]))
		self._block_entries += cut
		if self._pool is None and self._block_entries >= _BLOCK_JOB_ENTRIES:
			self._submit_blocks()

	def _submit_blocks(self):
		"""Encode the tracks' blocks from `_flush_track` in order, on the
		pool when there is one, packing consecutive tracks' into a task until
		it holds a share of their entries, at most _BLOCK_TASK_ENTRIES, since
		a task per track and chromosome cost this thread its dispatch and
		bookkeeping, and a running task holds a copy of its entries."""

		jobs = self._block_jobs
		if len(jobs) == 0:
			return
		self._block_jobs = []
		total, self._block_entries = self._block_entries, 0
		share = max(1, min(_BLOCK_TASK_ENTRIES, total // (_BATCHES_PER_THREAD *
			self.n_jobs)))
		task, size = [], 0
		for k, job in enumerate(jobs):
			task.append(job)
			size += len(job[2])
			if size >= share or k == len(jobs) - 1:
				result = self._blocks_tasks(task) if self._pool is None else \
					self._pool.submit(self._blocks_tasks, task)
				self._inflight.append((result, [job[0] for job in task],
					'packed blocks'))
				task, size = [], 0

	def _blocks_tasks(self, jobs):
		"""Encode and compress the blocks of several tracks' entries from
		`_flush_track`, in order, in one pass. Returns (the blocks' bytes, the
		block records, with offsets from the bytes' start, each track's
		number of blocks, each track's stats, each track's summary)."""

		counts = numpy.array([len(job[2]) for job in jobs], dtype=numpy.int64)
		cuts = numpy.zeros(len(jobs) + 1, dtype=numpy.int64)
		numpy.cumsum(counts, out=cuts[1:])
		if len(jobs) == 1:
			positions, values = jobs[0][2], jobs[0][3]
		else:
			positions = numpy.concatenate([job[2] for job in jobs])
			values = numpy.concatenate([job[3] for job in jobs])
		blocks = -(-counts // _BLOCK_ENTRIES)
		n = int(blocks.sum())
		classes = numpy.array([self._classes[job[0]][0] for job in jobs],
			dtype=numpy.int64)
		out = numpy.empty(16 * n + 12 * len(positions) + 16 * len(jobs),
			dtype=numpy.uint8)
		bounds = numpy.zeros(n + 1, dtype=numpy.int64)
		kinds = numpy.zeros(n, dtype=numpy.uint8)
		stats = numpy.zeros((len(jobs), 6), dtype=numpy.float64)
		stats[:, 2], stats[:, 3] = numpy.inf, -numpy.inf
		_encode_tracks_blocks(positions, values, cuts, _BLOCK_ENTRIES, classes,
			out, bounds, kinds, stats)
		raw = numpy.diff(bounds)
		data = out[:bounds[-1]]
		if self.level == 0:
			compressed, sizes = data, raw
		else:
			compressed, sizes = _compress_blocks(self.engine, self.level, data,
				bounds)
		ends = numpy.cumsum(sizes)

		# Block i is the i - starts[j]-th of its track j.
		owner = numpy.repeat(numpy.arange(len(jobs)), blocks)
		starts = numpy.cumsum(blocks) - blocks
		first = cuts[owner] + (numpy.arange(n) - starts[owner]) * _BLOCK_ENTRIES
		last = numpy.minimum(first + _BLOCK_ENTRIES, cuts[owner + 1])
		records = numpy.zeros(n, dtype=_BLOCK)
		records['chrom'] = numpy.array([job[1] for job in jobs])[owner]
		records['first'] = positions[first]
		records['last'] = positions[last - 1]
		records['n'] = last - first
		records['offset'] = ends - sizes
		records['size'] = sizes
		records['raw'] = raw
		records['kind'] = kinds
		records['crc'] = _crcs(compressed, numpy.concatenate([[0], ends]))

		summaries = [None] * len(jobs)
		if any(self._keeps[job[0]] for job in jobs):
			# NaN bases are no part of the sums, as in position order.
			tiles = numpy.empty(len(positions), dtype=numpy.int64)
			sums = numpy.empty(len(positions), dtype=numpy.float64)
			found = numpy.zeros(len(jobs), dtype=numpy.int64)
			_tracks_tile_sums(positions, values, cuts, self.tile, tiles, sums,
				found)
			for j, job in enumerate(jobs):
				a = cuts[j]
				if self._keeps[job[0]]:
					with numpy.errstate(over='ignore'):
						kept = sums[a:a + found[j]].astype(numpy.float32)[:, None]
					summaries[j] = (self._tile_offsets[job[1]] + tiles[a:a + found[j]],
						kept)
		# A copy, as the compressor's buffer holds about the blocks' raw bytes
		# until the writing thread takes the task.
		total = int(ends[-1]) if n else 0
		return compressed[:total].copy(), records, blocks, stats, summaries

	def _drain(self, keep=0):
		"""Fold in the statistics of the call's batches encoded from items,
		hand the pool the tracks' blocks waiting for it, then write every
		batch in flight but the last `keep`, each counted as the batches it
		stands for."""

		self._settle()
		self._submit_blocks()
		weights = [item[3] if len(item) > 3 else 1 for item in self._inflight]
		bound, total, n = sum(weights) - keep, 0, 0
		for weight in weights:
			if total + weight > bound:
				break
			total += weight
			n += 1
		self._write(n)

	def _settle(self):
		"""Fold in the statistics and summaries of the batches a call encoded
		from items with a pool, piece after piece in order, as the calling
		thread folds them as it encodes them without one, and count the
		entries in flight of a batch the pool encoded part of as the goes the
		calling thread's encoder would have made over it, so that each drain
		writes, and folds in, the same batches as it would."""

		folds, self._folds = self._folds, []
		for batch in folds:
			rows = numpy.asarray(self._groups[batch.g], dtype=numpy.int64)
			sizes, live = [], []
			for piece in batch.pieces:
				if isinstance(piece, tuple):
					tiles, stats, exact, folded, size = piece
					with numpy.errstate(over='ignore'):
						summary = self._summary_of(batch.g, batch.tid, tiles,
							exact.astype(numpy.float32))
				else:
					stats, exact, folded, summary, size = piece.result()[6:]
				flagged = _fold_exact(self._stats, rows, stats, exact, folded)
				if flagged >= 0:
					raise ValueError("a value of track {!r} lies beyond float32's "
						"range; declare the track float64 to keep it.".format(
						self.tracks[int(flagged)]['name']))
				if summary is not None:
					self._keep_sum(batch.g, summary)
				sizes.append(size)
				live.append(folded)
			if batch.entries:
				batch.entries[0][3] = self._goes(batch, numpy.concatenate(sizes),
					numpy.concatenate(live))

	def _goes(self, batch, sizes, live):
		"""How many goes with live tiles `_encode_here` makes over a whole
		batch, from each tile's chunk bytes: a go stops before a tile that
		might not fit the rest of a buffer sized for the tiles left."""

		n = len(batch.tiles)
		n_tracks = len(self._groups[batch.g])
		need = n_tracks * self.tile * 8 + 16
		expected = n - 1 if batch.keep_last else n
		goes, t = 0, 0
		while t < expected:
			room = (n - t) * (n_tracks * self.tile * 4 + 16) + n_tracks * \
				self.tile * 4
			position, done = 0, t
			while done < expected and position + need <= room:
				position += int(sizes[done])
				done += 1
			if done == t:
				raise RuntimeError("a tile did not fit an empty encode buffer.")
			goes += bool(live[t:done].any())
			t = done
		return goes

	def _write(self, n_batches):
		"""Write the first `n_batches` batches in flight to the file, in
		order, record their chunks or blocks in the index, and fold in the
		stats of those encoded on the pool."""

		for item in self._inflight[:n_batches]:
			result, g, kind = item[0], item[1], item[2]
			if not isinstance(result, (tuple, list)):
				result = result.result()
			if kind == 'pieces':
				self._write_pieces(result, g)
			elif kind == 'packed blocks':
				self._write_packed_blocks(result, g)
			elif kind == 'exact':
				# Its statistics and summary were folded in when its call ended.
				self._write_result(result[:6], g, None)
			else:
				self._write_result(result, g, kind)

		del self._inflight[:n_batches]

	def _put(self, data):
		"""Write `data` after what the writer has written, and return where it
		starts: on the writes' thread with a pool, waiting while more than
		_SPOOL_BYTES are queued for it, so that the bytes it holds stay
		bounded; on this thread otherwise."""

		offset = self._end
		self._end += len(data)
		if self._spool is None:
			self._file.write(data)
			return offset
		self._spooled.append((self._spool.submit(self._file.write, data), len(
			data)))
		self._spooled_bytes += len(data)
		while self._spooled_bytes > _SPOOL_BYTES and len(self._spooled) > 1:
			future, size = self._spooled.popleft()
			self._spooled_bytes -= size
			future.result()
		return offset

	def _settle_writes(self):
		"""Wait for every write queued on the writes' thread, raising the
		first that failed."""

		while self._spooled:
			future, size = self._spooled.popleft()
			self._spooled_bytes -= size
			future.result()

	def _record_runs(self, g, live, total, offset):
		"""Record the runs of the chunks that `live` describes, ascending tiles
		of group g on one chromosome written one after another from `offset`,
		`total` bytes in all. A run holds every chunk of the tiles from its
		first to its last, so one ends before each tile held from a file added
		or appended to, and the next chunks join the group's last run only
		where no tile between them can lie elsewhere."""

		held, tiles = self._held[g], live['tile']
		if held is None or len(held) == 0:
			cuts, sizes = [0, len(tiles)], [total]
		else:
			below = numpy.searchsorted(held, tiles)
			cuts = [0] + (numpy.flatnonzero(below[1:] != below[:-1]) + 1).tolist() + [
				len(tiles)]
			sizes = [int(live['size'][a:b].sum()) for a, b in zip(cuts[:-1], cuts[1:])]

		runs = self._runs[g]
		for a, b, size in zip(cuts[:-1], cuts[1:], sizes):
			first, last = int(tiles[a]), int(tiles[b - 1])
			if held is not None and len(held) > 0:
				self._split_run(g, first, last)
			if len(runs) > 0 and runs[-1][2] + runs[-1][3] == offset and \
					runs[-1][3] + size < 2 ** 40 and self._joins(g, runs[-1][1], first):
				runs[-1][1] = last
				runs[-1][3] += size
			else:
				runs.append([first, last, offset, size])
			offset += size

	def _split_run(self, g, first, last):
		"""Split the run of group g taken from a file added or appended to
		that spans the tiles `first` to `last`, none of which it holds a chunk
		of, into the runs of the held tiles on either side, since the reader
		takes no run inside another."""

		runs = self._runs[g]
		for i, (start, end, offset, size) in enumerate(runs):
			if start < first and end > last:
				held, sizes = self._held[g], self._live[g][0]['size']
				k = int(numpy.searchsorted(held, first))
				left = int(sizes[numpy.searchsorted(held, start):k].sum())
				runs[i:i + 1] = [[start, int(held[k - 1]), offset, left],
					[int(held[k]), end, offset + left, size - left]]
				return

	def _joins(self, g, last, first):
		"""Whether a run of group g that ends at tile `last` can go on at tile
		`first`: the two are on one chromosome, which is written in order, or
		on adjacent ones, so that no tile between them is written later, and
		none between them is held."""

		if last >= first:
			return False
		chroms = numpy.searchsorted(self._tile_offsets, [last, first], side='right')
		if chroms[1] - chroms[0] > 1:
			return False
		held = self._held[g]
		return held is None or not ((held > last) & (held < first)).any()

	def _write_pieces(self, result, groups):
		"""Write a packed task's pieces, as `_write_result` writes each: its
		chunks in one write, every piece's stats folded in piece order in one
		call, then each piece's summary, live records and run of the file,
		in order. The stats are a row per track of each piece in turn."""

		compressed, lives, totals, stats, summaries = result
		offset = self._put(compressed)
		# One fold for the task's pieces, since on many threads each call
		# that lets the GIL go waits to take it back.
		flagged = _fold_batch(self._stats, numpy.concatenate([numpy.asarray(
			self._groups[g], dtype=numpy.int64) for g in groups]), stats)
		if flagged >= 0:
			raise ValueError("a value of track {!r} lies beyond float32's "
				"range; declare the track float64 to keep it.".format(
				self.tracks[int(flagged)]['name']))
		for g, live, total, summary in zip(groups, lives, totals, summaries):
			if summary is not None:
				self._keep_sum(g, summary)
			if len(live) == 0:
				continue
			self._live[g].append(live)
			self._record_runs(g, live, total, offset)
			offset += total

	def _write_packed_blocks(self, result, tracks):
		"""Write a packed task's tracks' blocks: fold in their stats, then
		write their bytes in one write and record each track's summary and
		blocks, in order."""

		compressed, records, blocks, stats, summaries = result
		# Each track is its own group, so stats row j is track tracks[j]'s.
		flagged = _fold_batch(self._stats, numpy.array(tracks, dtype=numpy.int64),
			stats)
		if flagged >= 0:
			raise ValueError("a value of track {!r} lies beyond float32's "
				"range; declare the track float64 to keep it.".format(
				self.tracks[int(flagged)]['name']))
		records['offset'] += self._put(compressed)
		at = 0
		for t, n, summary in zip(tracks, blocks.tolist(), summaries):
			if summary is not None:
				self._keep_sum(t, summary)
			if n:
				self._blocks[t].append(records[at:at + n])
				at += n

	def _write_result(self, result, g, kind):
		"""Write one batch's chunks or blocks to the file, record them in the
		index, and fold in its stats when it was encoded on the pool."""

		if len(result) == 8:
			stats, summary = result[6], result[7]
			# One pass over the group's rows, where five fancy-indexed
			# operations over thousands of tracks per batch were most of
			# what this thread did per batch.
			flagged = _fold_batch(self._stats, numpy.asarray(self._groups[g],
				dtype=numpy.int64), numpy.ascontiguousarray(stats,
				dtype=numpy.float64))
			if flagged >= 0:
				raise ValueError("a value of track {!r} lies beyond float32's "
					"range; declare the track float64 to keep it.".format(
					self.tracks[int(flagged)]['name']))
			if summary is not None:
				self._keep_sum(g, summary)

		compressed, sizes, raw, kinds, where, crcs = result[:6]
		if len(where) == 0:
			return

		offset = self._put(compressed[:sizes.sum()])
		total = int(sizes.sum())

		live = numpy.zeros(len(where), dtype=_LIVE)
		live['tile'] = where
		live['kind'] = kinds
		live['size'] = sizes
		live['raw'] = raw
		live['crc'] = crcs
		self._live[g].append(live)

		self._record_runs(g, live, total, offset)

	def close(self):
		"""Write the open tiles and pending blocks, the tables, the index and
		the header, close the file and move it to its path. Calling it again
		does nothing, and after a write that failed, raises ValueError, as
		nothing was saved."""

		if self._failed:
			raise ValueError(_FAILED)
		if self._file is None:
			return

		try:
			if len(self.tracks) == 0:
				raise ValueError("the writer has no tracks; give some, or add a "
					"file's.")
			for g, open_ in enumerate(self._open):
				if open_ is not None:
					self._encode(g, open_[0], numpy.array([open_[1]]), None, None,
						None, False)
					self._open[g] = None
			for t in range(len(self._pending)):
				if self._pending[t] is not None:
					self._flush_track(t)
			self._drain()

			for track, code in zip(self.tracks, _infer_dtypes(self._stats).tolist()):
				if track['dtype'] is None:
					track['dtype'] = _INFERRED[code]

			if self.summary_index and all(self._keeps):
				self._index_builder = _SummaryIndex([len(g) for g in self._groups],
					[self._n_tiles] + [grid[1] for grid in self._zoom_grids])

			def record_of(g, deflater):
				if self.order == 'tracks':
					# Joined as bytes: numpy.concatenate promotes the fields of each
					# structured array it is given.
					body = b''.join([blocks.tobytes() for blocks in self._blocks[g]])
					record = struct.pack('<II', len(body) // _BLOCK.itemsize,
						zlib.crc32(body)) + body
				else:
					runs = numpy.zeros(len(self._runs[g]), dtype=_RUN)
					for r, run in enumerate(self._runs[g]):
						runs[r] = tuple(run)
					live = numpy.concatenate(self._live[g]) if self._live[g] else \
						numpy.zeros(0, dtype=_LIVE)
					live = live[numpy.argsort(live['tile'], kind='stable')]
					stream = zlib.compress(b''.join(live[field].tobytes() for field
						in _LIVE_FIELDS), 6)
					body = runs.tobytes() + struct.pack('<II', len(live), len(stream)) \
						+ stream
					record = struct.pack('<II', len(runs), zlib.crc32(body)) + body
				if self._index_builder is not None:
					self._index_builder.raw_sizes[g] = len(record)
				return record + self._summary_record(g, deflater)

			# Summaries and zoom levels are deflated by libdeflate where it is
			# the engine, a compressor to each part of the groups, and by zlib
			# otherwise.
			def records_of(first, last):
				deflater = _SummaryDeflater() if self.engine == 'libdeflate' and \
					self._index_builder is None else None
				try:
					return [record_of(g, deflater) for g in range(first, last)]
				finally:
					if deflater is not None:
						deflater.close()

			# Each group's record deflates its live tiles and summary, which
			# for thousands of groups is seconds on one thread; the groups go
			# to the pool a few thousand at a time, since a track-order file
			# of 90,000 reads made a task of each tiny record.
			n_groups = len(self._groups)
			if self._pool is None:
				records = records_of(0, n_groups)
			else:
				cuts = numpy.linspace(0, n_groups, min(n_groups, 4 * self.n_jobs) +
					1).astype(numpy.int64).tolist()
				records = [record for part in self._pool.map(lambda k: records_of(
					cuts[k], cuts[k + 1]), range(len(cuts) - 1)) for record in part]
			index_size = self._index_builder.size() if self._index_builder else 0
			self._settle_writes()
			index_at = self._file.tell()
			if index_size:
				self._metadata[_summary_index.METADATA_KEY] = {
					'version': _summary_index.VERSION, 'offset': index_at,
					'length': _summary_index.ROOT_BYTES}
				self._file.seek(index_at + index_size)
			chroms_offset = self._file.tell()
			chrom_table = b''.join(struct.pack('<H', len(name.encode())) +
				name.encode() + struct.pack('<Q', length) for name, length in
				self._chrom_list)

			tracks_offset = chroms_offset + len(chrom_table)
			stats = numpy.zeros(len(self.tracks), dtype=_STATS)
			stats['sum'] = self._stats[:, 0] + self._stats[:, 5]
			stats['nonzero'] = self._stats[:, 1]
			stats['min'] = numpy.where(self._stats[:, 1] > 0, self._stats[:, 2], 0)
			stats['max'] = numpy.where(self._stats[:, 1] > 0, self._stats[:, 3], 0)

			metadata_offset = tracks_offset + stats.nbytes
			from . import __version__
			metadata = _json({**self._metadata, 'figwig': __version__, 'genome':
				self.genome, 'attributes': self.attributes, 'order': self.order,
				'tracks': self.tracks}, "the metadata").encode()

			# Each group's record carries the CRC-32 of its index bytes, and
			# the header that of the tables and the directory, so that a
			# reader refuses a damaged table rather than reading by it.
			index_offset = metadata_offset + len(metadata)

			directory = numpy.zeros(len(self._groups), dtype='<u8')
			position = index_offset + directory.nbytes
			for g, record in enumerate(records):
				directory[g] = position
				position += len(record)

			tables = chrom_table + stats.tobytes() + metadata + directory.tobytes()
			self._file.write(tables)
			for record in records:
				self._file.write(record)
			length = self._file.tell()

			header = numpy.zeros(1, dtype=_HEADER)
			header['magic'] = _FIGWIG_MAGIC
			header['version'] = _VERSION
			header['flags'] = _FLAG_TRACKS if self.order == 'tracks' else 0
			header['optional'] = _OPTIONAL_ZOOMS | (
				_summary_index.OPTIONAL_BIT if index_size else 0)
			header['tile'] = self.tile
			header['codec'] = _CODEC_NONE if self.level == 0 else _CODEC_ZLIB
			header['level'] = self.level
			header['n_chroms'] = len(self._chrom_list)
			header['n_tracks'] = len(self.tracks)
			header['n_groups'] = len(self._groups)
			header['tables_crc'] = zlib.crc32(tables)
			header['chroms'] = chroms_offset
			header['tracks'] = tracks_offset
			header['index'] = index_offset
			header['data'] = _HEADER.itemsize
			header['metadata'] = metadata_offset
			header['metadata_length'] = len(metadata)
			header['length'] = length
			header['header_crc'] = _header_crc(header.tobytes())
			if index_size:
				self._file.seek(index_at)
				self._file.write(self._index_builder.serialize(index_at, directory,
					header.tobytes()))
			if self._length is not None:
				# The header is the one write over the file as it was, so
				# everything it points to is on disk before it.
				self._file.flush()
				os.fsync(self._file.fileno())
				# The new header may be on disk from here on, so a failure
				# leaves the new bytes rather than cutting them off.
				self._length = None
			self._file.seek(0)
			self._file.write(header.tobytes())
			self._file.flush()
			self._file.close()
			self._file = None
			if self._partial is not None:
				os.replace(self._partial, self._target)
				self._partial = None
			self._index_builder = None
		except BaseException:
			self._failed = True
			raise
		finally:
			self._abandon()


def _moved(offsets, sizes, extents):
	"""Where chunks at `offsets` of `sizes` bytes lie after `_copy_chunks`
	moved the stretches `extents`; an empty chunk's offset is the header's
	end."""

	starts, dests = extents
	offsets = numpy.asarray(offsets, dtype=numpy.int64)
	if len(starts) == 0:
		return numpy.full(len(offsets), _HEADER.itemsize, dtype=numpy.int64)
	k = numpy.searchsorted(starts, offsets, side='right') - 1
	moved = dests[numpy.maximum(k, 0)] + offsets - starts[numpy.maximum(k, 0)]
	return numpy.where(numpy.asarray(sizes) > 0, moved, _HEADER.itemsize)


def _each(pool, n, task):
	"""task(c) for c in range(n), on the pool when there is one: the calling
	thread takes the next part until none is left and the pool's threads
	join in as they come free, so that parts never wait behind the pool's
	earlier tasks, as a write's checks would behind its last call's
	encoding. Returns once every part has run, raising the error of the
	first part that raised; an interrupt of the calling thread leaves at
	once."""

	if pool is None or n == 1:
		for c in range(n):
			task(c)
		return

	lock = threading.Lock()
	finished = threading.Condition(lock)
	state = [0, 0]  # the next part, the parts running
	errors = {}

	def work():
		while True:
			with lock:
				c = state[0]
				if c >= n:
					return
				state[0] += 1
				state[1] += 1
			try:
				task(c)
			except Exception as error:
				errors[c] = error
			finally:
				with lock:
					state[1] -= 1
					finished.notify_all()

	for _ in range(n - 1):
		pool.submit(work)
	work()
	with lock:
		while state[1] > 0:
			finished.wait()
	if errors:
		raise errors[min(errors)]


def _radix_order(keys, bits, pool, n_chunks, low=0, values=None):
	"""The stable order of non-negative int64 keys below 2**bits, and the
	keys in it, by a least significant digit radix sort whose passes are
	cut into `n_chunks` pieces that the pool takes at once. A digit every
	key shares is skipped. With `low`, only the bits from `low` up are
	sorted on: the keys must be in order of their `low` lowest bits wherever
	their higher bits agree. With `values`, the values move with their keys,
	as float64, in place of the order, and (keys, values) is returned.
	`keys` is overwritten."""

	n = len(keys)
	cuts = numpy.arange(n_chunks + 1, dtype=numpy.int64) * n // n_chunks
	passes = max(1, -(-(bits - low) // _RADIX_BITS))
	digit = max(1, -(-(bits - low) // passes))
	mask = (1 << digit) - 1
	keys_out = numpy.empty(n, dtype=numpy.int64)
	counts = numpy.empty((n_chunks, mask + 1), dtype=numpy.int64)
	starts = numpy.empty((n_chunks, mask + 1), dtype=numpy.int64)
	# What moves with the keys: their places in the input, or their values,
	# from `moved` into `spare`.
	moved = spare = None
	for shift in range(low, bits, digit):
		_each(pool, n_chunks, lambda c: _radix_counts(keys, cuts[c], cuts[c + 1],
			shift, mask, counts[c]))
		# Each digit's slots start after every smaller digit's, and a chunk's
		# after the earlier chunks' keys of its digit.
		if _radix_starts(counts, n, starts):
			continue
		if spare is None:
			spare = numpy.empty(n, dtype=numpy.int64 if values is None else
				numpy.float64)
		if values is None:
			first = moved is None
			_each(pool, n_chunks, lambda c: _radix_scatter(keys, keys if first else
				moved, first, cuts[c], cuts[c + 1], shift, mask, starts[c], keys_out,
				spare))
		else:
			source = values if moved is None else moved
			_each(pool, n_chunks, lambda c: _radix_scatter_values(keys, source,
				cuts[c], cuts[c + 1], shift, mask, starts[c], keys_out, spare))
		keys, keys_out = keys_out, keys
		moved, spare = spare, moved
	if values is not None:
		return keys, values.astype(numpy.float64) if moved is None else moved
	return numpy.arange(n, dtype=numpy.int64) if moved is None else moved, keys


def _join_records(arrays):
	"""numpy.concatenate of 1-D structured arrays of one dtype, as their
	bytes: numpy.concatenate promotes the fields of every structured array
	it is given, which for a block index per track of 90,000 reads was most
	of a read's planning."""

	dtype = arrays[0].dtype
	return numpy.concatenate([numpy.ascontiguousarray(a).view(numpy.uint8) for a
		in arrays]).view(dtype)


def _crcs(data, cuts):
	"""The CRC-32 of each piece data[cuts[k]:cuts[k + 1]], as int64, in
	one call without the GIL."""

	out = numpy.empty(len(cuts) - 1, dtype=numpy.uint32)
	data = numpy.frombuffer(data, dtype=numpy.uint8)
	cuts = numpy.ascontiguousarray(cuts, dtype=numpy.int64)
	crc32 = _libdeflate_crc32()
	if crc32 is None:
		_crcs_of(data, cuts, _CRC_TABLES, out)
	else:
		_crcs_of_libdeflate(crc32, data, cuts, out)
	return out.astype(numpy.int64)


def _deflate_functions():
	"""libdeflate's (alloc_compressor, zlib_compress, free_compressor,
	crc32) for `_deflate_live`, or None where one does not load. The
	libraries are asked each time, and the one tuple of them is kept, since
	a kernel given the same tuple types it fast."""

	parts = (_libdeflate(), _libdeflate_crc32())
	if any(part is None for part in parts):
		return None
	if not _DEFLATE_FUNCTIONS or _DEFLATE_FUNCTIONS[0] != parts:
		(alloc, compress, free), crc32 = parts
		_DEFLATE_FUNCTIONS[:] = [parts, (alloc, compress, free, crc32)]
	return _DEFLATE_FUNCTIONS[1]


_DEFLATE_FUNCTIONS = []


class _SummaryDeflater:
	"""Deflates summary and zoom streams into zlib streams with one libdeflate
	compressor at level 6; one thread at a time uses it. Each stream is
	deflated alone, so its bytes do not depend on which thread or which
	deflater made it. libdeflate is called through ctypes, which lets the
	GIL go, rather than through a kernel, whose first call starts numba's
	compiler in a process that runs no other kernel, a one-thread merge."""

	def __init__(self):
		alloc, self._compress, self._free = _libdeflate()
		self._compressor = alloc(6)
		if self._compressor == 0:
			raise MemoryError("libdeflate could not allocate a compressor.")
		self._grow(1 << 16)

	def _grow(self, size):
		# numpy leaves the buffer unwritten, where ctypes would zero it while
		# holding the GIL.
		self._out = numpy.empty(size, dtype=numpy.uint8)
		self._at = self._out.ctypes.data

	def __call__(self, parts):
		"""The zlib stream of the arrays' bytes one after another."""

		data = b''.join(part.tobytes() for part in parts)
		bound = len(data) + len(data) // 8 + 64
		if bound > len(self._out):
			self._grow(bound)
		n = self._compress(self._compressor, data, len(data), self._at, len(
			self._out))
		if n == 0:
			raise RuntimeError("a summary could not be compressed.")
		return ctypes.string_at(self._at, n)

	def close(self):
		if self._compressor:
			self._free(self._compressor)
			self._compressor = 0


def _gather_parts(parts):
	"""The results of one batch's encodings, each (bytes, sizes, raws,
	kinds, tiles, crcs), as one."""

	if len(parts) == 1:
		return parts[0]
	return tuple(numpy.concatenate([part[k] for part in parts]) for k in
		range(6))


def _smallest_tile(lengths):
	"""The smallest tile at which a genome of these lengths has at most
	_MAX_TILES tiles."""

	tile = _MIN_TILE
	while tile < _MAX_TILE and _tile_offsets(lengths, tile)[1] > _MAX_TILES:
		tile *= 2
	return tile


def _fold_sums(stats, rows, values):
	"""Add `values` into the sums of `rows` of a (tracks, 6) statistics
	array with Neumaier's compensation, kept in column 5."""

	total = stats[rows, 0]
	t = total + values
	stats[rows, 5] += numpy.where(numpy.abs(total) >= numpy.abs(values),
		(total - t) + values, (values - t) + total)
	stats[rows, 0] = t


def _items_to_entries(starts, ends, values):
	"""The nonzero bases of one track's windows or intervals, as (positions,
	values), in position order."""

	if values.ndim == 2:
		widths = ends - starts
		inside = numpy.arange(values.shape[1])[None, :] < widths[:, None]
		rows, columns = numpy.nonzero((values != 0) & inside)
		return starts[rows] + columns, values[rows, columns]

	keep = numpy.flatnonzero(values != 0)
	lengths = ends[keep] - starts[keep]
	positions = numpy.repeat(starts[keep], lengths) + numpy.arange(int(
		lengths.sum())) - numpy.repeat(numpy.cumsum(lengths) - lengths, lengths)
	return positions, numpy.repeat(values[keep], lengths)


def _check_bins(bins, width):
	if bins < 1 or width % bins != 0:
		raise ValueError("bins must be a divisor of the width, {}, not {}."
			.format(width, bins))


def _open_read(path):
	"""A descriptor on `path` for reading, which must be a regular file:
	a directory, a FIFO or a device would hang or fail inside a read."""

	try:
		if not stat.S_ISREG(os.stat(path).st_mode):
			raise ValueError("{} is not a regular file.".format(path))
		return os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0))
	except OSError as e:
		raise ValueError("{} cannot be read: {}".format(path, e.strerror or
			e)) from None


def _check_sums_fit(sums, dtype):
	"""Raise where an integer `dtype` does not hold one of `sums`."""

	if dtype.kind in 'iu':
		info = numpy.iinfo(dtype)
		if (sums < info.min).any() or (sums > info.max).any():
			raise ValueError("a sum lies outside what {} holds; read the "
				"sums as a wider type.".format(dtype))


class FigWigReader:
	"""A figwig file, read many windows and tracks at a time on several
	threads.

	`FigWigReader` reads the per-base values of many windows of one width,
	from any of the file's tracks, in one call, into an array of shape
	(windows, tracks, width): the (batch, channels, length) layout that
	sequence models take. It is built for loading training data from many
	tracks at once, such as the counts of every assay of a cell type under
	a batch of windows. The same read gives the nonzero bases as a sparse
	list with `sparse=True`, the tracks summed per label with `labels=`,
	which is what a file of thousands of cells is read as, or each window
	summed per bin of `bins` bases, which is what a model of binned
	coverage trains on.

	The file's tables, metadata and the directory of its index are read when
	it is opened, and each group's index on its first read, after which the
	index is kept. In position order a read sorts its windows, finds the
	chunks they overlap by division on the tile grid, and works through
	those chunks in batches; in track order it finds each requested track's
	blocks over the windows' chromosomes and searches them. Each batch is
	read from the file, decompressed and decoded straight into the windows'
	rows of the output, on up to `n_jobs` threads, as many as the batch
	count warrants; zlib's `uncompress()` and the numba decoders run without
	the GIL. Values come back in each track's dtype, or in the one asked for.

	A `FigWigReader` holds no open file between reads, checks on every read
	that the file is the one it opened, can be read from several Python
	threads at once, and can be pickled, so it can be part of a PyTorch
	Dataset read by DataLoader workers; a pickled reader carries no index,
	and reads it again in the process that unpickles it.

	With `tracks`, the reader holds a few of the file's tracks, such as the
	assays of one cell type out of an atlas, and acts as if the file held
	only those, in the order given: `tracks`, `stats` and `select` list
	them alone, a method's `tracks` argument indexes them, and a read with
	no `tracks` reads them all. This is what code that takes a reader and
	reads every track of it, such as a data loader, should be handed.

	Parameters
	----------
	path: str or os.PathLike
		The path to a figwig file.

	verify: bool, optional
		Whether to check every chunk read against the CRC-32 the file keeps
		for it, which a compressed chunk's zlib checksum covers already and
		an uncompressed chunk does not. With it, `sums` reads every chunk
		under its intervals; without it, `sums` of integer tracks takes the
		tiles an interval covers whole from the file's tile sums and does not
		read their chunks. Default is False.

	tracks: str, int, list of str or int, numpy.ndarray, dict, or None, optional
		The tracks the reader holds, by name or index into the file's
		tracks, in the order to read them, or a dict of attributes that
		selects every track with those values, as `select` does. Each track
		is named once. None holds every track. Default is None.

	Attributes
	----------
	path: str
		The absolute path of the file.

	chrom_sizes: dict
		The length of each chromosome, keyed by its name, in the file's order.

	tracks: list of dict
		Each track's record: its 'name', 'dtype' and 'group', and the
		attributes it was written with; with `tracks`, those of the tracks
		held, in their order.

	genome: str or None
		The reference genome the file names, or None.

	attributes: dict
		The file's attributes.

	order: str
		'positions' or 'tracks', the layout the file was written in.

	tile: int
		The bases per tile.

	stats: numpy.ndarray, shape=(tracks,)
		A structured array with each track's 'sum', 'nonzero' bases, 'min'
		and 'max', over the bases that are not NaN, the minimum and maximum
		over the nonzero ones (0 for a track without one): a NaN base is
		stored and read back but is no part of the statistics, so a track
		whose uncovered bases are NaN keeps those of its covered ones.
	"""

	def __init__(self, path: str | os.PathLike, verify: bool = False,
		tracks: str | int | list | numpy.ndarray | dict | None = None):
		self.path = os.path.abspath(os.fspath(path))
		self.verify = bool(verify)
		held = tracks
		error = "{} cannot be read as a figwig file".format(self.path)

		fd = _open_read(self.path)
		try:
			stat = os.fstat(fd)
			file_size = stat.st_size
			raw = _pread(fd, _HEADER.itemsize, 0)
			if len(raw) < _HEADER.itemsize:
				raise ValueError(error + ": it is too short to hold a header.")

			header_bytes = bytes(raw)
			header = numpy.frombuffer(raw, dtype=_HEADER)[0]
			if int(header['magic']) != _FIGWIG_MAGIC:
				raise ValueError("{} is not a figwig file.".format(self.path))
			if _header_crc(header_bytes) != int(header['header_crc']) and int(
					header['version']) == _VERSION:
				raise ValueError(error + ": its header does not match its "
					"checksum; the file is corrupt.")
			if int(header['version']) != _VERSION:
				raise ValueError(error + ": it is version {} of the format, and "
					"this figwig reads version {}; {}".format(int(header[
					'version']), _VERSION, "a newer figwig wrote it." if int(header[
					'version']) > _VERSION else "the file is corrupt."))

			if int(header['required']) & ~_KNOWN_REQUIRED:
				raise ValueError(error + ": it needs a feature this figwig does not "
					"know (bits {:#x}); a newer figwig wrote it.".format(int(header[
					'required']) & ~_KNOWN_REQUIRED))
			if int(header['flags']) & ~_FLAG_TRACKS:
				raise ValueError(error + ": its flags hold a bit this figwig does "
					"not know; a newer figwig wrote it.")
			tile, codec = int(header['tile']), int(header['codec'])
			if not _MIN_TILE <= tile <= _MAX_TILE or tile & (tile - 1) != 0:
				raise ValueError(error + ": its tile size, {}, is not a power of "
					"two from {} to {}.".format(tile, _MIN_TILE, _MAX_TILE))
			if codec not in (_CODEC_NONE, _CODEC_ZLIB):
				raise ValueError(error + ": its chunks are compressed with codec "
					"{}, which this figwig does not know.".format(codec))

			length = int(header['length'])
			if length > file_size or length < _HEADER.itemsize:
				raise ValueError(error + ": the file is {} bytes, and its header "
					"says {}, so it may be truncated.".format(file_size, length))

			offsets = [int(header[key]) for key in ('chroms', 'tracks',
				'metadata', 'index')]
			if any(not _HEADER.itemsize <= o <= length for o in offsets) or any(
					a > b for a, b in zip(offsets[:-1], offsets[1:])):
				raise ValueError(error + ": a table lies outside the file.")

			n_chroms, n_tracks, n_groups = (int(header[key]) for key in (
				'n_chroms', 'n_tracks', 'n_groups'))
			if n_chroms == 0 or n_tracks == 0 or n_groups == 0:
				raise ValueError(error + ": it has no chromosomes, tracks or "
					"groups.")
			if 8 * n_groups > length - offsets[3]:
				raise ValueError(error + ": the file ends inside its index.")
			# The tables and the index's directory are checked against the
			# header's CRC-32 before anything is taken from them, so a flipped
			# chromosome length or track record is refused rather than read.
			tables = _pread(fd, offsets[3] + 8 * n_groups - offsets[0], offsets[0])
			if len(tables) != offsets[3] + 8 * n_groups - offsets[0]:
				raise ValueError(error + ": the file ends inside its tables.")
			if zlib.crc32(tables) != int(header['tables_crc']):
				raise ValueError(error + ": its tables do not match their "
					"checksum; the file is corrupt.")
			order = 'tracks' if int(header['flags']) & _FLAG_TRACKS else 'positions'
			if order == 'tracks' and n_groups != n_tracks:
				raise ValueError(error + ": a file in track order needs a group "
					"per track.")

			# Every count is checked against the file before its bytes are
			# asked for, so that a corrupt count cannot ask for memory the
			# file could not fill.
			chroms = self._read_chroms(fd, offsets[0], n_chroms, offsets[1],
				error)
			if n_tracks * _STATS.itemsize > length - offsets[1]:
				raise ValueError(error + ": the file ends inside its track table.")
			stats = _pread(fd, n_tracks * _STATS.itemsize, offsets[1])
			if len(stats) != n_tracks * _STATS.itemsize:
				raise ValueError(error + ": the file ends inside its track "
					"table.")
			stats = numpy.frombuffer(stats, dtype=_STATS).copy()

			metadata_length = int(header['metadata_length'])
			if metadata_length > length - offsets[2]:
				raise ValueError(error + ": its metadata lies outside the file.")
			raw = _pread(fd, metadata_length, offsets[2])
			try:
				metadata = json.loads(raw.decode())
			except (UnicodeDecodeError, ValueError, RecursionError):
				raise ValueError(error + ": its metadata is not a JSON "
					"document.") from None
			if not isinstance(metadata, dict) or not isinstance(metadata.get(
					'attributes', {}), dict) or metadata.get('attributes') is None:
				raise ValueError(error + ": its metadata is not a JSON object with "
					"attributes.")

			directory = tables[offsets[3] - offsets[0]:]
		finally:
			os.close(fd)

		tracks = metadata.get('tracks') if isinstance(metadata, dict) else None
		if not isinstance(tracks, list) or len(tracks) != n_tracks:
			raise ValueError(error + ": its metadata does not describe its {} "
				"tracks.".format(n_tracks))

		# The records are checked a column at a time; where a check fails,
		# the loop over them finds the first one at fault, as it says.
		try:
			names = [track['name'] for track in tracks]
			groups = [track['group'] for track in tracks]
			dtypes = [track['dtype'] for track in tracks]
			valid = set(map(type, names)) <= {str} and set(map(type, groups)) <= {
				int, bool} and set(dtypes) <= set(_DTYPES)
			group_of = numpy.array(groups, dtype=numpy.int64) if valid else None
		except (TypeError, KeyError, OverflowError):
			valid = False
		if valid:
			track_ids = dict(zip(names, range(n_tracks)))
			valid = (group_of >= 0).all() and (group_of < n_groups).all() and len(
				track_ids) == n_tracks
		if not valid:
			seen = set()
			for track in tracks:
				if not isinstance(track, dict) or not isinstance(track.get('name'),
						str) or track.get('dtype') not in _DTYPES or not isinstance(
						track.get('group'), int) or not 0 <= track['group'] < n_groups:
					raise ValueError(error + ": a track's record is missing its name, "
						"dtype or group.")
				if track['name'] in seen:
					raise ValueError(error + ": two tracks are named {!r}.".format(
						track['name']))
				seen.add(track['name'])
			dtypes = [track['dtype'] for track in tracks]
			group_of = numpy.array([track['group'] for track in tracks],
				dtype=numpy.int64)
			track_ids = {track['name']: i for i, track in enumerate(tracks)}

		self._file_tracks = tracks
		self.genome = metadata.get('genome')
		self.attributes = metadata.get('attributes') or {}
		self.written_by = metadata.get('figwig')
		self._metadata = metadata
		self.order = order
		self._file_stats = stats
		self.tile = tile
		self.chrom_sizes = dict(chroms)
		self._codec = codec
		self._level = int(header['level'])
		self._optional = int(header['optional'])
		self._file_size = length
		self._tables_at = offsets[0]
		self._identity = (stat.st_ino, stat.st_dev, header_bytes)
		self._directory = numpy.frombuffer(directory, dtype='<u8').astype(
			numpy.int64)
		self._file_track_ids = track_ids
		self._group_of = group_of
		by_group = numpy.argsort(self._group_of, kind='stable')
		counts = numpy.bincount(self._group_of, minlength=n_groups)
		if (counts == 0).any():
			raise ValueError(error + ": a group has no tracks.")
		self._groups = numpy.split(by_group, numpy.cumsum(counts)[:-1])
		self._slot_of = numpy.zeros(n_tracks, dtype=numpy.int64)
		for group in self._groups:
			self._slot_of[group] = numpy.arange(len(group))
		codes = {dtype: i for i, dtype in enumerate(_DTYPES)}
		self._dtype_codes = numpy.fromiter(map(codes.__getitem__, dtypes),
			dtype=numpy.int64, count=n_tracks)

		self._tids = {name: i for i, (name, _) in enumerate(chroms)}
		self._lengths = numpy.array([length for _, length in chroms],
			dtype=numpy.int64)
		self._tile_offsets, self._n_tiles = _tile_offsets(self._lengths, tile)
		if self._n_tiles > _MAX_TILES:
			raise ValueError(error + ": its chromosomes make {:,} tiles of {} "
				"bases, more than a figwig file holds.".format(self._n_tiles, tile))
		self._index = [None] * n_groups
		self._summary_at = [None] * n_groups
		self._zoom_levels = [None] * n_groups
		self._zoom_factors = None
		self._first_summary = None
		self._sums_cache = collections.OrderedDict()
		self._sums_cached = 0
		self._sums_lock = _ForkLock()
		self._regional = None
		self._runs = [None] * n_groups
		self._index_lock = _ForkLock()
		self._pool = None
		self._hold(held)

	def _hold(self, tracks):
		"""Set the tracks the reader holds: `_view`, their ids in the file
		in the order held, or None for every track, `_position`, each file
		track's index among them or -1, and the public `tracks`, `stats` and
		`_track_ids` over those alone."""

		self._view = self._position = None
		self.tracks = self._file_tracks
		self.stats = self._file_stats
		self._track_ids = self._file_track_ids
		if tracks is None:
			return

		if isinstance(tracks, dict):
			ids = self.select(**tracks)
			if len(ids) == 0:
				raise ValueError("no track has the attributes {}.".format(tracks))
		else:
			ids, _ = _track_indices(tracks, self._file_track_ids, len(
				self._file_tracks), "the file's")
			if len(ids) == 0:
				raise ValueError("tracks must name at least one track, or be None "
					"for every track.")
		values, counts = numpy.unique(ids, return_counts=True)
		if (counts > 1).any():
			repeated = values[counts > 1][0]
			raise ValueError("track {!r} is named twice in tracks; a reader holds "
				"each track once.".format(self._file_tracks[int(repeated)]['name']))

		self._view = ids.astype(numpy.int64)
		self._position = numpy.full(len(self._file_tracks), -1, dtype=numpy.int64)
		self._position[self._view] = numpy.arange(len(self._view))
		self.tracks = [self._file_tracks[i] for i in self._view.tolist()]
		self.stats = self._file_stats[self._view]
		self._track_ids = {track['name']: i for i, track in enumerate(
			self.tracks)}

	def _in_file(self, tracks):
		"""The tracks a method's `tracks` argument names, among the tracks
		the reader holds, as the file's: None for every track of a reader of
		the whole file, and otherwise one id, when one name or index was
		given, or an array of them."""

		if hasattr(tracks, '__next__'):
			tracks = list(tracks)
		if self._view is None:
			return tracks
		if tracks is None:
			return self._view
		ids, single = _track_indices(tracks, self._track_ids, len(self.tracks),
			"the reader's")
		ids = self._view[ids]
		return int(ids[0]) if single else ids

	def _held(self, ids):
		"""The file's tracks `ids`, all of which the reader holds, as
		indices among the tracks it holds, for a call back into a public
		method, which takes those."""

		return ids if self._view is None else self._position[ids]

	def _read_chroms(self, fd, offset, n, end, error):
		raw = _pread(fd, end - offset, offset)
		chroms, position, names = [], 0, set()
		for _ in range(n):
			if position + 2 > len(raw):
				raise ValueError(error + ": the file ends inside its chromosome "
					"table.")
			size = struct.unpack_from('<H', raw, position)[0]
			if position + 2 + size + 8 > len(raw):
				raise ValueError(error + ": the file ends inside its chromosome "
					"table.")
			try:
				name = raw[position + 2:position + 2 + size].decode()
			except UnicodeDecodeError:
				raise ValueError(error + ": a chromosome name is not UTF-8.") \
					from None
			length = struct.unpack_from('<Q', raw, position + 2 + size)[0]
			if len(name) == 0 or name in names or not 1 <= length <= \
					_MAX_CHROM_LENGTH:
				raise ValueError(error + ": its chromosome table is not a list of "
					"distinct names and lengths of up to 2**32 - 1.")
			names.add(name)
			chroms.append((name, int(length)))
			position += 2 + size + 8

		return chroms

	def __repr__(self):
		held = "{} tracks".format(len(self._file_tracks)) if self._view is None \
			else "{} of {} tracks".format(len(self.tracks), len(self._file_tracks))
		return "FigWigReader('{}', {}, {} chromosomes, {} order)".format(
			self.path, held, len(self.chrom_sizes), self.order[:-1])

	def __getstate__(self):
		state = self.__dict__.copy()
		del state['_index_lock']
		del state['_sums_lock']
		state['_sums_cache'] = collections.OrderedDict()
		state['_sums_cached'] = 0
		state['_index'] = [None] * len(self._index)
		state['_summary_at'] = [None] * len(self._index)
		state['_zoom_levels'] = [None] * len(self._index)
		state['_regional'] = None
		state['_runs'] = [None] * len(self._index)
		state['_pool'] = None
		state.pop('_pinned', None)
		return state

	def __setstate__(self, state):
		self.__dict__.update(state)
		self._index_lock = _ForkLock()
		self._sums_lock = _ForkLock()

	def _check_file(self):
		"""Raise if the file at the path is no longer the one that was
		opened, which its inode and its header tell: a file replaced by a
		new write has another inode, one rewritten or appended to in place
		has another header once the writer closes, and until then the
		chunks this reader's index names are where they were."""

		try:
			stat = os.stat(self.path)
			fd = _open_read(self.path)
			try:
				raw = _pread(fd, _HEADER.itemsize, 0)
			finally:
				os.close(fd)
		except OSError as e:
			raise ValueError("{} cannot be read: {}".format(self.path,
				e.strerror)) from None
		if (stat.st_ino, stat.st_dev, raw) != self._identity:
			raise ValueError("{} has been replaced or rewritten since this reader "
				"opened it; open it again.".format(self.path))
		if stat.st_size < self._file_size:
			raise ValueError("{} has been truncated since this reader opened it."
				.format(self.path))

	def _chunk_bytes(self, groups, tiles):
		"""The bytes before compression of the chunks of `tiles` in `groups`."""

		return sum(int(self._group_index(g)[2][tiles].sum()) for g in groups)

	def _threads(self, n_jobs, n_chunks, n_bytes=0):
		"""The threads a read of n_chunks chunks or blocks uses, up to n_jobs:
		one per _CHUNKS_PER_THREAD of them, or, for chunks large enough that
		fewer are worth a thread, one per _THREAD_CHUNK_BYTES of their
		`n_bytes` before compression. A small read gains nothing from threads
		and pays for waking them."""

		return max(1, min(n_jobs, n_chunks, max(n_chunks // _CHUNKS_PER_THREAD,
			n_bytes // _THREAD_CHUNK_BYTES)))

	def _pool_for(self, n_threads):
		"""A thread pool of at least n_threads threads, kept between reads,
		and made again in a process that forked with one."""

		pid = os.getpid()
		if self._pool is None or self._pool[0] != pid or self._pool[1] < \
				n_threads:
			self._pool = (pid, n_threads, ThreadPoolExecutor(n_threads))
		return self._pool[2]

	def select(self, **attributes) -> numpy.ndarray:
		"""The indices of the tracks whose records have these values.

		Each keyword is a key of the track records, such as a name or an
		attribute the tracks were written with, and a track is selected
		when every one of them equals the value given.

		Parameters
		----------
		``**attributes``: any
			The keys and the values they must have.

		Returns
		-------
		tracks: numpy.ndarray, dtype=int64
			The indices of the matching tracks, in the file's order, or among
			the tracks a reader opened with `tracks` holds, in theirs, to pass
			to `read` as `tracks`.
		"""

		known = set()
		for track in self.tracks:
			known.update(track)
		for key in attributes:
			if key not in known:
				raise ValueError("no track has an attribute {!r}; the tracks' keys "
					"are {}.".format(key, ', '.join(sorted(known))))
		return numpy.array([i for i, track in enumerate(self.tracks) if all(
			key in track and track[key] == value for key, value in
			attributes.items())], dtype=numpy.int64)

	def _group_index(self, g):
		"""Group g's index, read on first use and kept: in position order the
		kind byte, compressed size, uncompressed size and offset of each
		tile's chunk; in track order the track's blocks."""

		if self._index[g] is None:
			index = self._read_track_index(g) if self.order == 'tracks' else \
				self._read_group_index(g)
			with self._index_lock:
				if self._index[g] is None:
					self._index[g] = index

		return self._index[g]

	def _load_indexes(self, groups, n_threads):
		"""Read the indexes of these groups that have not been read yet: on
		this thread while each spans fewer than _INDEX_POOL_TILES tiles, or
		blocks in track order, and the rest on up to n_threads threads once
		one spans more, since a group of a genome's tiles costs a few
		milliseconds to inflate and lay out, but threads that lay out small
		indexes mostly wait for each other."""

		missing = [g for g in groups if self._index[g] is None]
		for k, g in enumerate(missing):
			index = self._group_index(g)
			span = len(index) if self.order == 'tracks' else int((self._runs[g][
				'last'] - self._runs[g]['first'] + 1).sum())
			if span >= _INDEX_POOL_TILES and n_threads > 1 and len(missing) - k > 2:
				break
		else:
			return

		# At most _INDEX_THREADS at once, since each holds the arrays of the
		# index it lays out, and more were no faster. Each takes the next
		# group as it finishes one. A failure, or an interrupt here, stops
		# the others taking more, and the first group in order that failed
		# raises, as one thread would.
		rest = missing[k + 1:]
		shares = min(len(rest), n_threads, _INDEX_THREADS)
		pool = self._pool_for(shares)
		queue = iter(enumerate(rest))
		lock = threading.Lock()
		failed = []

		def share(_):
			while not failed:
				with lock:
					j, g = next(queue, (None, None))
				if j is None:
					return
				try:
					self._group_index(g)
				except BaseException as error:
					failed.append((j, error))
					return

		try:
			list(pool.map(share, range(shares)))
		except BaseException:
			failed.append((-1, None))
			raise
		if failed:
			raise min(failed, key=lambda failure: failure[0])[1]

	def _read_group_index(self, g):
		error = "The index of {} cannot be read".format(self.path)
		n = self._n_tiles
		offset = int(self._directory[g])
		if not _HEADER.itemsize <= offset < self._file_size:
			raise ValueError(error + ": a group's record lies outside the file.")
		room = self._file_size - offset

		fd = _open_read(self.path)
		try:
			raw = _pread(fd, 8, offset)
			if len(raw) != 8:
				raise ValueError(error + ": the file ends inside it.")
			n_runs, crc = struct.unpack('<II', raw)
			if 8 + n_runs * _RUN.itemsize + 8 > room:
				raise ValueError(error + ": the file ends inside it.")
			raw = _pread(fd, n_runs * _RUN.itemsize + 8, offset + 8)
			if len(raw) != n_runs * _RUN.itemsize + 8:
				raise ValueError(error + ": the file ends inside it.")
			runs = numpy.frombuffer(raw[:n_runs * _RUN.itemsize], dtype=_RUN)
			n_live, n_bytes = struct.unpack('<II', raw[n_runs * _RUN.itemsize:])
			at = offset + 8 + n_runs * _RUN.itemsize + 8
			if n_live > n or n_bytes > self._file_size - at:
				raise ValueError(error + ": the file ends inside it.")
			stream = _pread(fd, n_bytes, at)
			if len(stream) != n_bytes:
				raise ValueError(error + ": the file ends inside it.")
		finally:
			os.close(fd)

		if zlib.crc32(stream, zlib.crc32(raw)) != crc:
			raise ValueError(error + ": it does not match its checksum; the file "
				"is corrupt.")
		# The live tiles' fields follow each other in the stream, so that most
		# would start unaligned, which numpy reads several times slower: the
		# stream is inflated where its four-byte fields start aligned.
		raw = _inflate_stream(stream, 17 * n_live, error, -5 * n_live % 4)
		tiles = numpy.frombuffer(raw[:4 * n_live], dtype='<u4').astype(numpy.int64)
		if n_live > 0 and (tiles[-1] >= n or (tiles[1:] <= tiles[:-1]).any()):
			raise ValueError(error + ": its tiles are out of order.")
		live_kinds = numpy.frombuffer(raw[4 * n_live:5 * n_live],
			dtype=numpy.uint8)
		live_sizes, live_raws, live_crcs = (numpy.frombuffer(raw[k * n_live:(k +
			4) * n_live], dtype='<u4') for k in (5, 9, 13))
		kinds = numpy.zeros(n, dtype=numpy.uint8)
		sizes = numpy.zeros(n, dtype=numpy.uint32)
		raws = numpy.zeros(n, dtype=numpy.uint32)
		crcs = numpy.zeros(n, dtype=numpy.uint32)
		kinds[tiles] = live_kinds
		sizes[tiles] = live_sizes
		raws[tiles] = live_raws
		crcs[tiles] = live_crcs
		del tiles
		self._summary_at[g] = self._summary_header(at + n_bytes, error)

		# The checks look at the live tiles alone: every other tile is 0,
		# which passes each of them.
		if (((live_kinds >> _CODE_SHIFT) & _CODE_MASK) > _F64).any() or ((
				live_kinds & _KIND_MASK) > _RUNS).any():
			raise ValueError(error + ": a chunk has a kind this figwig does not "
				"know.")
		if ((live_kinds == 0) != (live_sizes == 0)).any() or ((live_kinds == 0)
				!= (live_raws == 0)).any() or ((live_kinds & _STORED > 0) & (
				live_sizes != live_raws)).any() or (self._codec == _CODEC_NONE and
				(live_sizes != live_raws).any()):
			raise ValueError(error + ": a chunk's kind and size disagree.")
		# No chunk of the group is larger than its dense float64 form plus
		# its headers, so a declared size past that asks for memory the
		# chunk cannot fill.
		n_tracks = len(self._groups[g])
		largest = n_tracks * self.tile * 8 + 16 * n_tracks + 64
		if (live_raws > largest).any() or (live_sizes > largest + 64).any():
			raise ValueError(error + ": a chunk's size is larger than any chunk "
				"of {} tracks can be.".format(n_tracks))

		# The runs are checked and laid out at once, and again one at a time
		# when one fails, which names its fault.
		limit = numpy.uint64(self._file_size)
		laid_out = _runs_offsets(runs, sizes, int(live_sizes.sum(dtype=numpy.uint64)),
			n, limit, 8 * n_live + n)
		if laid_out is not None:
			offsets, covered, stray = laid_out
		else:
			offsets = numpy.zeros(n, dtype=numpy.int64)
			covered = numpy.zeros(n, dtype=numpy.bool_)
			for run in runs:
				first, last = int(run['first']), int(run['last'])
				if first > last or last >= n or covered[first:last + 1].any() or \
						run['offset'] > limit or run['bytes'] > limit - run['offset']:
					raise ValueError(error + ": a run of chunks is out of order or "
						"lies outside the file.")

				chunk_sizes = sizes[first:last + 1].astype(numpy.int64)
				if int(chunk_sizes.sum()) != int(run['bytes']):
					raise ValueError(error + ": a run's chunks do not add up to its "
						"bytes.")

				covered[first:last + 1] = True
				offsets[first:last + 1] = int(run['offset']) + numpy.cumsum(
					chunk_sizes) - chunk_sizes
			stray = (sizes[~covered] != 0).any()

		if stray:
			raise ValueError(error + ": a chunk lies in no run.")
		if len(runs) > 1:
			order = numpy.argsort(runs['offset'], kind='stable')
			ends = runs['offset'][order] + runs['bytes'][order]
			if (runs['offset'][order][1:] < ends[:-1]).any():
				raise ValueError(error + ": two runs of chunks overlap in the "
					"file.")

		self._runs[g] = runs
		return kinds, sizes, raws, offsets, crcs

	def _summary_header(self, at, error):
		"""Where a group's summary stream lies and what it holds: (offset,
		n_sum, n_bytes, crc), read from the record at `at`."""

		if at + 12 > self._file_size:
			raise ValueError(error + ": the file ends inside it.")
		fd = _open_read(self.path)
		try:
			raw = _pread(fd, 12, at)
		finally:
			os.close(fd)
		if len(raw) != 12:
			raise ValueError(error + ": the file ends inside it.")
		n_sum, n_bytes, crc = struct.unpack('<III', raw)
		if n_sum > self._n_tiles or n_bytes > self._file_size - at - 12:
			raise ValueError(error + ": the file ends inside it.")
		return at + 12, n_sum, n_bytes, crc

	def _tile_sums_of(self, g, cache=True):
		"""Group g's summary, as (file tiles uint32, sums of shape (tiles,
		tracks) float32), or None when the file keeps none for it. With
		`cache` the inflated arrays, read-only, are kept for the next call
		and shared with it, up to _SUMMARY_CACHE_BYTES over every group."""

		with self._sums_lock:
			kept = self._sums_cache.get(g)
			if kept is not None:
				self._sums_cache.move_to_end(g)
				return kept
		self._group_index(g)
		at, n_sum, n_bytes, crc = self._summary_at[g]
		if n_bytes == 0:
			return None
		n_tracks = len(self._groups[g])
		fd = _open_read(self.path)
		try:
			stream = _pread(fd, n_bytes, at)
		finally:
			os.close(fd)
		error = "The index of {} cannot be read".format(self.path)
		if len(stream) != n_bytes:
			raise ValueError(error + ": the file ends inside it.")
		if zlib.crc32(stream) != crc:
			raise ValueError(error + ": its summary does not match its checksum; "
				"the file is corrupt.")
		raw = _inflate_stream(stream, n_sum * (4 + 4 * n_tracks), error)
		tiles = numpy.frombuffer(raw[:4 * n_sum], dtype='<u4').astype(numpy.uint32)
		if n_sum > 0 and (tiles.max() >= self._n_tiles or (tiles[1:] <= tiles[
				:-1]).any()):
			raise ValueError(error + ": its summary is out of order.")
		sums = numpy.frombuffer(raw[4 * n_sum:], dtype='<f4').reshape(n_sum,
			n_tracks).astype(numpy.float32)
		size = tiles.nbytes + sums.nbytes
		if cache and size <= _SUMMARY_CACHE_BYTES:
			tiles.flags.writeable = False
			sums.flags.writeable = False
			with self._sums_lock:
				if g not in self._sums_cache:
					self._sums_cache[g] = (tiles, sums)
					self._sums_cached += size
					while self._sums_cached > _SUMMARY_CACHE_BYTES:
						_, (old_tiles, old_sums) = self._sums_cache.popitem(last=False)
						self._sums_cached -= old_tiles.nbytes + old_sums.nbytes
		return tiles, sums

	@property
	def zooms(self) -> tuple:
		"""The zoom levels the file keeps, as the tiles per bin of each:
		(4, 16, 64) for three levels, () for none. They are those of the
		first group that keeps a summary; a group that keeps none has none."""

		if self._zoom_factors is None:
			g = self._first_summary_group()
			levels = [] if g is None else self._zoom_levels_of(g)
			self._zoom_factors = tuple(factor for factor, _, _ in levels)
		return self._zoom_factors

	def _first_summary_group(self):
		"""The first group, in file order, that keeps a summary, or None,
		found from the sizes in the groups' records without reading their
		live tiles."""

		if self._first_summary is None:
			self._first_summary = next((g for g in range(len(self._groups)) if
				self._has_summary(g)), -1)
		return None if self._first_summary < 0 else self._first_summary

	def _has_summary(self, g):
		"""Whether group g's record holds a summary stream, from its summary's
		header alone; the record itself is checked when the group is read."""

		if self._summary_at[g] is not None:
			return self._summary_at[g][2] > 0
		error = "The index of {} cannot be read".format(self.path)
		offset = int(self._directory[g])
		if not _HEADER.itemsize <= offset < self._file_size:
			raise ValueError(error + ": a group's record lies outside the file.")
		fd = _open_read(self.path)
		try:
			raw = _pread(fd, 4, offset)
			if len(raw) != 4:
				raise ValueError(error + ": the file ends inside it.")
			if self.order == 'tracks':
				at = offset + 8 + struct.unpack('<I', raw)[0] * _BLOCK.itemsize
			else:
				at = offset + 8 + struct.unpack('<I', raw)[0] * _RUN.itemsize
				raw = _pread(fd, 4, at + 4)
				if len(raw) != 4:
					raise ValueError(error + ": the file ends inside it.")
				at += 8 + struct.unpack('<I', raw)[0]
			raw = _pread(fd, 12, at)
		finally:
			os.close(fd)
		if len(raw) != 12:
			raise ValueError(error + ": the file ends inside it.")
		return struct.unpack('<III', raw)[1] > 0

	def _zoom_levels_of(self, g):
		"""Group g's zoom levels, as a list of (factor, bins, sums of shape
		(bins, tracks) float64), empty when the file keeps none."""

		if self._zoom_levels[g] is not None:
			return self._zoom_levels[g]
		self._group_index(g)
		at, n_sum, n_bytes, _ = self._summary_at[g]
		levels = []
		if self._optional & _OPTIONAL_ZOOMS:
			error = "The index of {} cannot be read".format(self.path)
			n_tracks = len(self._groups[g])
			fd = _open_read(self.path)
			try:
				at += n_bytes
				raw = _pread(fd, 4, at)
				if len(raw) != 4:
					raise ValueError(error + ": the file ends inside it.")
				n_zooms = struct.unpack('<I', raw)[0]
				if n_zooms > _MAX_ZOOMS:
					raise ValueError(error + ": it names more zoom levels than a "
						"figwig file holds.")
				at += 4
				for k in range(n_zooms):
					raw = _pread(fd, 16, at)
					if len(raw) != 16:
						raise ValueError(error + ": the file ends inside it.")
					factor, n, length, crc = struct.unpack('<IIII', raw)
					offsets, n_bins = _zoom_grid(self._lengths, self.tile, 4 ** (k + 1))
					if factor != 4 ** (k + 1) or n > n_bins or length > \
							self._file_size - at - 16:
						raise ValueError(error + ": a zoom level is not one this figwig "
							"knows, or the file ends inside it.")
					stream = _pread(fd, length, at + 16)
					if len(stream) != length or zlib.crc32(stream) != crc:
						raise ValueError(error + ": a zoom level does not match its "
							"checksum; the file is corrupt.")
					decoded = _inflate_stream(stream, n * (4 + 8 * n_tracks), error)
					bins = numpy.frombuffer(decoded[:4 * n], dtype='<u4').astype(
						numpy.int64)
					if n > 0 and (bins[-1] >= n_bins or (bins[1:] <= bins[:-1]).any()):
						raise ValueError(error + ": a zoom level is out of order.")
					sums = numpy.frombuffer(decoded[4 * n:], dtype='<f8').reshape(n,
						n_tracks).astype(numpy.float64)
					levels.append((factor, bins, sums))
					at += 16 + length
			finally:
				os.close(fd)
		self._zoom_levels[g] = levels
		return levels

	def _summary_read(self, fd):
		"""A `read(offset, size)` over an open file for the summary index,
		which refuses a read outside the file."""

		def read(offset, size):
			if not 128 <= offset <= self._file_size - size or size < 0:
				raise _SummaryIndexError('a read lies outside the file.')
			data = _pread(fd, size, offset)
			if len(data) != size:
				raise _SummaryIndexError('the file is truncated.')
			return data

		return read

	def _regional_index(self, fd):
		"""The file's regional summary index, opened on first use, or None when
		it has none to use: another extension version, or a root whose copy of
		the header is not the file's."""

		if self._regional is None:
			layout = _Layout(self._identity[2], self._tables_at, self._file_size,
				self._directory, [len(group) for group in self._groups],
				(self._lengths + self.tile - 1) // self.tile, self.order,
				(_BLOCK if self.order == 'tracks' else _RUN).itemsize,
				bool(self._optional & _OPTIONAL_ZOOMS))
			index = _SummaryIndexReader.open(self._summary_read(fd),
				self._metadata.get(_summary_index.METADATA_KEY), layout)
			with self._index_lock:
				if self._regional is None:
					self._regional = index if index is not None else False
		return self._regional or None

	def _summary_index_bytes(self):
		"""The bytes of the file's current regional summary index, from its
		root to the chromosome table, or 0 when the file has none, the one it
		has is stale or unknown, or its root cannot be read."""

		if not self._optional & _summary_index.OPTIONAL_BIT:
			return 0
		fd = _open_read(self.path)
		try:
			if self._regional_index(fd) is None:
				return 0
			return int(self._tables_at) - int(self._metadata[
				_summary_index.METADATA_KEY]['offset'])
		except _SummaryIndexError:
			return 0
		finally:
			os.close(fd)

	def _summary_parts(self, g, level, ranges, fd=None):
		"""Yield a group's stored sums for bin ranges, or its ordinary full level.

		With `fd`, an open descriptor of the file, which the caller opens when
		a read might use the index, a valid index locates the pieces without
		inflating the raw index or unrequested zoom levels. Whole-genome reads
		keep the whole-stream checks of version 1. The caller has checked the file
		identity.
		"""

		try:
			index = self._regional_index(fd) if fd is not None else None
			if index is not None:
				read = self._summary_read(fd)
				levels = index.levels(read, g)
				if level < len(levels) and levels[level].source_bytes:
					yield from index.rows(read, g, level, ranges)
					return
		except _SummaryIndexError as error:
			raise _SummaryIndexError("{}: the regional summary index cannot be read: "
				"{}".format(self.path, error)) from None
		if level == 0:
			summary = self._tile_sums_of(g)
		else:
			levels = self._zoom_levels_of(g)
			summary = None if len(levels) < level else levels[level - 1][1:]
		if summary is None:
			raise ValueError("{} keeps no {} of the group of {!r}; it was "
				"written with more tracks in the group than the summaries "
				"hold{}.".format(
				self.path, "summary" if level == 0 else "zoom level {}".format(
				level), self._file_tracks[int(self._groups[g][0])]['name'], "" if level
				== 0 else ", or with fewer zoom levels"))
		yield summary

	def _summary_bins(self, ids, level, ranges, total):
		"""Dense requested bins in caller order, from the stored sums or the
		pieces of the index that hold them; no genome-sized intermediate.

		`ranges` is an (n, 2) array or a list of bin ranges, each equal to or
		disjoint from the others, as the ranges of whole chromosomes and of
		merged intervals are: their bins are the columns of the output in turn,
		and a repeated range repeats its columns.
		"""

		bounds = numpy.asarray(ranges, dtype=numpy.int64).reshape(-1, 2)
		lengths = bounds[:, 1] - bounds[:, 0]
		width = int(lengths.sum())
		if len(ids) * width * (8 if level else 4) > _MAX_DENSE_BYTES:
			raise ValueError('The requested tile sums exceed the dense allocation limit.')
		out = numpy.zeros((len(ids), width), dtype=numpy.float64 if level else numpy.float32)
		wanted = _merge_ranges(bounds)
		columns = numpy.cumsum(lengths) - lengths
		# A repeated range is filled once, where it first appears, and copied.
		live = numpy.flatnonzero(lengths > 0)
		live = live[numpy.argsort(bounds[live, 0], kind='stable')]
		again = numpy.concatenate([[False], bounds[live[1:], 0] == bounds[live[:-1], 0]])
		kept = live[~again]
		starts, ends, firsts = bounds[kept, 0], bounds[kept, 1], columns[kept]
		# The index serves a read of less than the whole genome, from one descriptor.
		fd = None
		if self._optional & _summary_index.OPTIONAL_BIT and wanted != [(0, total)] \
				and self._regional is not False:
			fd = _open_read(self.path)
		try:
			for g in numpy.unique(self._group_of[ids]).tolist():
				channels = numpy.flatnonzero(self._group_of[ids] == g)
				slots = self._slot_of[ids[channels]]
				for bins, sums in self._summary_parts(g, level, wanted, fd):
					# The stored bins ascend, so the rows inside each range are a slice.
					lows = numpy.searchsorted(bins, starts.astype(bins.dtype))
					counts = numpy.searchsorted(bins, ends.astype(bins.dtype)) - lows
					inside = int(counts.sum())
					if inside == 0:
						continue
					shift = numpy.repeat(firsts - starts, counts)
					if inside == len(bins):
						cols, values = bins.astype(numpy.int64) + shift, sums[:, slots]
					else:
						rows = numpy.arange(inside) + numpy.repeat(lows - (numpy.cumsum(
							counts) - counts), counts)
						cols, values = bins[rows].astype(numpy.int64) + shift, sums[
							numpy.ix_(rows, slots)]
					out[numpy.ix_(channels, cols)] = values.T
		finally:
			if fd is not None:
				os.close(fd)
		for i, source in zip(live[again], kept[numpy.cumsum(~again) - 1][again]):
			out[:, columns[i]:columns[i] + lengths[i]] = \
				out[:, columns[source]:columns[source] + lengths[source]]
		return out

	def tile_sums(self, tracks: str | int | list | None = None, chroms: str |
		list[str] | None = None, level: int = 0) -> numpy.ndarray:
		"""Each track's sum over every tile of the genome, or over every bin
		of a zoom level, from the file's summaries, without decoding a chunk.

		This is the file's coarse profile, at the resolution of its tiles
		(16,384 bases unless the file was written with another tile), for a
		genome-wide plot, a per-chromosome total or a coarser binning by a
		reshape; it stands in for a bigWig's zoom levels. A group keeps the
		sums when its tracks' take at most 256 MiB together, and the reader
		keeps those it inflates, up to 1 GiB, for later calls. A track whose
		group keeps no sums, or no zoom level `level`, raises a ValueError.

		When the file keeps a regional summary index, selected chromosomes
		use its bounded pages and restart fragments automatically. Broad
		reads use complete streams. The output contains only the requested
		chromosomes, in their given order, with no genome-sized temporary.

		Parameters
		----------
		tracks: str, int, list of str or int, or None, optional
			The tracks, by name or index. None is every track. For a reader
			opened with `tracks`, these index the tracks it holds, and None is
			all of them. Default is None.

		chroms: str, list of str, or None, optional
			The chromosomes, by name, whose tiles to give, one after another
			in the order given. None is every chromosome, in the file's
			order. Default is None.

		level: int, optional
			0 for the tile sums; k for the file's zoom level k, whose bins
			are 4**k tiles, kept in float64 when the file was written with
			`zooms` of k or more (`FigWigReader.zooms` lists the levels).
			Default is 0.

		Returns
		-------
		sums: numpy.ndarray, dtype=float32 (level 0) or float64
			The sums, of shape (tracks, bins), or (bins,) when `tracks` is
			one name or index, where bin k of a chromosome of length L holds
			bases [k * b, (k + 1) * b) for b the tile or the level's bin, and
			the chromosome has ceil(L / b) bins.
		"""

		if isinstance(level, bool) or not isinstance(level, (int, numpy.integer)):
			raise TypeError("level must be an integer, not {}.".format(type(
				level).__name__))
		if level < 0:
			raise ValueError("level must be 0 or a zoom level, not {}.".format(
				level))
		if level > _MAX_ZOOMS:
			raise ValueError("level must be 0 or a zoom level, of which a file has "
				"at most {}, not {}.".format(_MAX_ZOOMS, level))
		ids, single = self._select(self._in_file(tracks))
		if chroms is None:
			names = list(self.chrom_sizes)
		else:
			names = [chroms] if isinstance(chroms, str) else list(chroms)
			if len(names) == 0:
				raise ValueError("chroms must name at least one chromosome, or be "
					"None for all of them.")
			for name in names:
				if name not in self._tids:
					raise ValueError(_unknown_chromosome(name, self.chrom_sizes))
		self._check_file()

		if level == 0:
			offsets, n_bins = self._tile_offsets, self._n_tiles
		else:
			offsets, n_bins = _zoom_grid(self._lengths, self.tile, 4 ** level)
		span = self.tile * 4 ** level
		tids = numpy.array([self._tids[name] for name in names], dtype=numpy.int64)
		firsts = numpy.asarray(offsets)[tids].astype(numpy.int64)
		ranges = numpy.column_stack([firsts, firsts + -(-self._lengths[tids].astype(
			numpy.int64) // span)])
		out = self._summary_bins(ids, level, ranges, n_bins)
		return out[0] if single else out

	def _read_track_index(self, t):
		error = "The index of {} cannot be read".format(self.path)
		offset = int(self._directory[t])
		if not _HEADER.itemsize <= offset < self._file_size:
			raise ValueError(error + ": a track's record lies outside the file.")

		fd = _open_read(self.path)
		try:
			raw = _pread(fd, 8, offset)
			if len(raw) != 8:
				raise ValueError(error + ": the file ends inside it.")
			n_blocks, crc = struct.unpack('<II', raw)
			if n_blocks * _BLOCK.itemsize > self._file_size - offset - 8:
				raise ValueError(error + ": the file ends inside it.")
			raw = _pread(fd, n_blocks * _BLOCK.itemsize, offset + 8)
			if len(raw) != n_blocks * _BLOCK.itemsize:
				raise ValueError(error + ": the file ends inside it.")
		finally:
			os.close(fd)

		if zlib.crc32(raw) != crc:
			raise ValueError(error + ": it does not match its checksum; the file "
				"is corrupt.")
		blocks = numpy.frombuffer(raw, dtype=_BLOCK).copy()
		self._summary_at[t] = self._summary_header(offset + 8 + n_blocks *
			_BLOCK.itemsize, error)
		if (blocks['chrom'] >= len(self._lengths)).any() or (blocks['n'] == 0
				).any() or (blocks['first'] > blocks['last']).any() or (blocks[
				'last'] >= self._lengths[numpy.minimum(blocks['chrom'], len(
				self._lengths) - 1)]).any() or (((blocks['kind'] >> _CODE_SHIFT) &
				_CODE_MASK) > _F64).any() or ((blocks['kind'] & _KIND_MASK) != 1
				).any() or (blocks['kind'] > 255).any():
			raise ValueError(error + ": a block is out of range.")
		limit = numpy.uint64(self._file_size)
		if (blocks['offset'] > limit).any() or (blocks['size'].astype(
				numpy.uint64) > limit - blocks['offset']).any():
			raise ValueError(error + ": a block lies outside the file.")
		if (blocks['raw'].astype(numpy.int64) > 12 * blocks['n'].astype(
				numpy.int64) + 64).any():
			raise ValueError(error + ": a block's size is larger than its entries "
				"can be.")
		keys = (blocks['chrom'].astype(numpy.int64) << 32) | blocks['first']
		if (keys[1:] <= keys[:-1]).any() or ((blocks['chrom'][1:] == blocks[
				'chrom'][:-1]) & (blocks['first'][1:] <= blocks['last'][:-1])).any():
			raise ValueError(error + ": a track's blocks are out of order.")
		return blocks

	def read(self, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
		numpy.ndarray, width: int, *, tracks: str | int | list | None = None,
		out: numpy.ndarray | None = None, dtype=None, n_jobs: int = 8,
		sparse: bool | str = False, labels: list | numpy.ndarray | None = None,
		bins: int | None = None, nan: str = 'propagate', device: str | int |
		None = None, channels: str | None = None, items: str | None = None,
		absent: str = 'raise', cast: str = 'raise', return_counts: bool = False
		) -> numpy.ndarray | SparseWindows | scipy.sparse.csr_array | tuple:
		"""Read the per-base values of many windows of one width.

		Window j is [starts[j], starts[j] + width) on chroms[j], and its
		values go to row j of the output whatever order the windows are
		given in. The output has one channel for each track in `tracks`, in
		that order, and shape (n, tracks, width), or (n, width) when `tracks`
		is one name or index.

		With `sparse=True` the read returns the windows' nonzero bases as a
		`SparseWindows` of entries instead, which is what a read of many
		tracks that are mostly zero, such as single cells, should ask for.
		With `labels`, one integer per track read, it returns the tracks
		summed per label, as (n, labels, width), which turns cells into
		pseudobulks in one read; a label of -1 leaves a track out. With
		`bins`, it returns each window summed per bin of `bins` bases, as
		(n, tracks, width // bins), which is the target of a model of binned
		coverage and, with `bins=width`, each window's total per track.

		A base that was not written is 0. A base past the end of its
		chromosome is NaN in a float output and 0 in an integer one. A window
		on a chromosome the file does not have raises, or is 0 throughout
		with `absent='zero'`. A dense output of more than 8 GiB raises unless
		`out` is given, since a read of thousands of tracks wants
		`sparse=True` or `labels`.

		Each value is stored in the output's type as it is decoded, so a
		read into a narrower type, such as uint16 or float16, takes no more
		memory than its output; `cast` says what happens to a value the type
		does not hold. Reads of bigWigs take the same arguments.

		Parameters
		----------
		chroms: str, list of str, or numpy.ndarray of str
			The chromosome of each window, or one name for every window.
			Each must be one of the file's chromosomes, unless `absent` is
			'zero'.

		starts: list of int or numpy.ndarray of int, shape=(n,)
			The start of each window, inclusive and base-0.

		width: int
			The length of every window, in bases.

		tracks: str, int, list of str or int, or None, optional
			The tracks to read, by name or index, such as what `select`
			returns. None is every track, in the file's order. For a reader
			opened with `tracks`, these index the tracks it holds, and None is
			all of them, in their order. Default is None.

		out: numpy.ndarray or None, optional
			A writeable, C-contiguous array to write the values into, of the
			output's shape and dtype, such as a view of a pinned torch
			tensor. Default is None.

		dtype: numpy dtype or None, optional
			The type of the output. None is the tracks' own dtype when they
			share one, and otherwise the narrowest type that holds every one
			of them exactly, which is float64 for a float32 track read with
			an int32 or uint32 one; sums per label or bin are float64 when
			any track read is an integer track, and otherwise float32, or
			float64 for a float64 track. A read of values may ask for any
			integer type, float16, float32 or float64; a sum, for an integer
			type or float32 or float64. An integer type that cannot hold a
			track's values raises unless cast='round', and one that cannot
			hold a sum raises. Default is None.

		n_jobs: int, optional
			The most threads to use, or -1 for one per CPU; a read uses one
			thread per 64 chunks it touches, or per 128 KB of them where that
			gives more, up to this many. Default is 8.

		sparse: bool or str, optional
			Whether to return the nonzero bases instead of a dense array: True
			gives them as entries, and 'csr' as a scipy CSR matrix with a row per
			window, base b of channel c in column c * width + b, the matrix
			`SparseWindows.to_scipy` gives. 'csr' builds the matrix straight from
			the file, in less time and in little more memory than the matrix
			takes, unless a track is named twice. It needs the `scipy` extra, and
			takes neither float16 nor `device`. Default is False.

		labels: list or numpy.ndarray of int, or None, optional
			One label per track read, from 0, or -1 to leave the track out,
			to sum the tracks of each label into one channel. Default is None.

		bins: int or None, optional
			The bases per bin, a divisor of `width`, to sum each window over;
			None reads every base. Default is None.

		nan: str, optional
			With `bins`, what a NaN base does to its bin's sum: 'propagate'
			makes the sum NaN, 'skip' leaves the base out, and 'count' makes
			each bin the number of its bases that are not NaN. Default is
			'propagate'.

		device: str, int or None, optional
			'cuda', 'cuda:N' or a device index to land the output in that
			GPU's memory as a `cupy.ndarray`, which PyTorch, JAX, TensorFlow
			and CuPy take without a copy through DLPack
			(`torch.from_dlpack(y)`); needs the `cuda` extra. Sparse tracks
			are scattered on the device from their entries, dense ones are
			decoded into a pinned buffer and copied, and the device's stream
			is synchronized before the array is returned. `out` must then
			be a cupy array. Default is None, a numpy array in host memory.

		channels: str or None, optional
			With `items`, the name of a track attribute whose values are the
			channels of a dimension, such as "channel" for the m6A and 5mC
			calls of Fiber-seq reads: the tracks read are arranged by the
			item they belong to and their channel, and the output is
			(n, items, channels, width), items and channels in the order of
			their first appearance among the tracks read. Every item must
			have every channel once. Not with `sparse`, `labels` or `out`.
			Default is None.

		items: str or None, optional
			With `channels`, the name of the track attribute that names the
			item each track belongs to, such as "read". Default is None.

		absent: str, optional
			What a window on a chromosome the file does not have gives:
			'raise' raises a ValueError naming it, and 'zero' makes it 0
			throughout, with no entries when `sparse`, as a chromosome the
			file holds no values on would read. A file holds the
			chromosomes it was written with, so loci from another build, or
			on contigs it was not written with, can name one it does not
			have. Default is 'raise'.

		cast: str, optional
			What a value the output's type does not hold does, in a read of
			values rather than sums: 'raise', which raises for an integer
			type that does not hold every track read before reading, and after
			reading for a value beyond the range of float16, or 'round', which
			caps it to the type's range and rounds it to the nearest value the
			type holds, ties to even. NaN and infinities are kept in a float
			type; an integer type caps an infinity, and a NaN read into one
			raises. A float32 output rounds a float64 track's values and holds
			those beyond its range as infinities unless cast='round' caps them.
			Default is 'raise'.

		return_counts: bool, optional
			Whether to return the number of bases whose value was capped and
			the number whose value was rounded, with the output. Sums count
			neither. Default is False.

		Returns
		-------
		out: numpy.ndarray, cupy.ndarray, SparseWindows or scipy.sparse.csr_array
			The value of every base of every window in every track, dense;
			or the nonzero bases as entries or a matrix with `sparse`; or the sums per
			label with `labels`, or per bin with `bins`; or, with `channels`,
			(n, items, channels, width).

		n_capped: int
			The bases whose value lay beyond the range of the output's type,
			given with `return_counts=True`.

		n_rounded: int
			The bases whose value the output's type did not hold and was
			rounded, given with `return_counts=True`.
		"""

		cast = _check_cast(cast)
		counts = [0, 0] if return_counts else None
		tracks = self._in_file(tracks)
		if absent not in ('raise', 'zero'):
			raise ValueError("absent must be 'raise' or 'zero', not {!r}.".format(
				absent))
		held = None
		if absent == 'zero':
			names, codes = _chrom_codes(chroms, len(numpy.atleast_1d(starts)))
			held = numpy.array([name in self._tids for name in names], dtype=bool)
		if held is not None and not held.all():
			# The rows of the windows the file lacks are made on the device
			# named, not the current one.
			on_device = contextlib.nullcontext()
			if device is not None:
				from ._cuda import _on
				on_device = _on(device)
			with on_device:
				y = self._read_held(numpy.array(names, dtype=str)[codes],
					numpy.asarray(starts), held[codes], width, tracks, out, dtype,
					n_jobs, sparse, labels, bins, nan, device, channels, items,
					cast, counts)
		else:
			y = self._read_any(chroms, starts, width, tracks, out, dtype, n_jobs,
				sparse, labels, bins, nan, device, channels, items, cast, counts)
		return (y, counts[0], counts[1]) if return_counts else y

	def _read_held(self, chroms, starts, kept, width, tracks, out, dtype, n_jobs,
		sparse, labels, bins, nan, device, channels, items, cast='raise',
		counts=None):
		"""`read` with `absent='zero'` where some windows are on chromosomes
		the file does not have: the other windows are read alone and put in
		their rows, and those windows' rows are 0, or hold no entries."""

		if starts.shape != chroms.shape:
			raise ValueError("starts must be one-dimensional: give one per window, "
				"as a list or array.")
		_Windows(chroms, starts, width).check_range()
		if out is not None and sparse:
			raise ValueError("out cannot be given with sparse=True.")
		if out is not None and device is None:
			if not isinstance(out, numpy.ndarray):
				raise TypeError("out must be a numpy array, not {}.".format(
					type(out).__name__))
			if not out.flags['C_CONTIGUOUS'] or not out.flags['WRITEABLE']:
				raise ValueError("out must be a writeable, C-contiguous array.")
		rows = numpy.flatnonzero(kept)
		y = self._read_any(chroms[rows], starts[rows], width, tracks, None, dtype,
			n_jobs, sparse, labels, bins, nan, device, channels, items, cast,
			counts)
		n = len(kept)
		if device is not None:
			from ._cuda import _cupy
			xp = _cupy()
		else:
			xp = numpy
		if isinstance(sparse, str):
			entries = numpy.zeros(n, dtype=y.indptr.dtype)
			entries[rows] = numpy.diff(y.indptr)
			bounds = numpy.concatenate([[0], numpy.cumsum(entries)]).astype(
				y.indptr.dtype)
			return type(y)((y.data, y.indices, bounds), shape=(n, y.shape[1]))
		if sparse:
			return SparseWindows(xp.asarray(rows)[y.rows], y.channels, y.offsets,
				y.values, (n,) + tuple(y.shape[1:]))

		shape = (n,) + y.shape[1:]
		if out is None:
			out = xp.zeros(shape, dtype=y.dtype)
		else:
			if tuple(out.shape) != shape or out.dtype != y.dtype:
				raise ValueError("out must be {} of shape {}, not {} of shape {}."
					.format(y.dtype, shape, out.dtype, tuple(out.shape)))
			out[xp.asarray(numpy.flatnonzero(~kept))] = 0
		out[xp.asarray(rows)] = y
		return out

	def _read_any(self, chroms, starts, width, tracks, out, dtype, n_jobs,
		sparse, labels, bins, nan, device, channels, items, cast='raise',
		counts=None):
		"""`read` of the file's tracks `tracks`, on the host or `device`."""

		if channels is not None or items is not None:
			ids, shape = self._arrange(tracks, channels, items)
			if sparse or labels is not None or out is not None:
				raise ValueError("channels cannot be given with sparse, labels or "
					"out.")
			y = self.read(chroms, starts, width, tracks=self._held(ids),
				dtype=dtype, n_jobs=n_jobs, bins=bins, nan=nan, device=device,
				cast=cast, return_counts=counts is not None)
			if counts is not None:
				y, n_capped, n_rounded = y
				counts[0] += n_capped
				counts[1] += n_rounded
			return y.reshape(y.shape[:1] + shape + y.shape[2:])
		if device is not None:
			from ._cuda import _read_on_device
			return _read_on_device(self, device, chroms, starts, width, tracks, out,
				dtype, n_jobs, sparse, labels, bins, None, nan, cast, counts)
		return self._read(chroms, starts, width, tracks, out, dtype, n_jobs,
			sparse, labels, bins, None, nan, None, cast, counts)

	def _arrange(self, tracks, channels, items):
		"""The tracks `tracks` names arranged by item and channel: their ids
		in item-major order, and the (items, channels) shape."""

		if channels is None or items is None:
			raise ValueError("channels and items are given together: the "
				"attribute that names each track's channel and the one that names "
				"the item it belongs to.")
		for key in (channels, items):
			if not isinstance(key, str):
				raise TypeError("channels and items are attribute names, not {}."
					.format(type(key).__name__))
		ids, _ = self._select(tracks)
		item_of, channel_of = [], []
		for i in ids.tolist():
			record = self._file_tracks[i]
			for key, into in ((items, item_of), (channels, channel_of)):
				if key not in record:
					raise ValueError("track {!r} has no attribute {!r}.".format(record[
						'name'], key))
				into.append(record[key])
		item_names = list(dict.fromkeys(item_of))
		channel_names = list(dict.fromkeys(channel_of))
		grid = {}
		for i, item, channel in zip(ids.tolist(), item_of, channel_of):
			if (item, channel) in grid:
				raise ValueError("tracks {!r} and {!r} are both {}={!r} of {}={!r}."
					.format(self._file_tracks[grid[(item, channel)]]['name'], self._file_tracks[i][
					'name'], channels, channel, items, item))
			grid[(item, channel)] = i
		arranged = []
		for item in item_names:
			for channel in channel_names:
				if (item, channel) not in grid:
					raise ValueError("{}={!r} has no track with {}={!r}; every item "
						"needs every channel.".format(items, item, channels, channel))
				arranged.append(grid[(item, channel)])
		return numpy.array(arranged, dtype=numpy.int64), (len(item_names), len(
			channel_names))

	def sums(self, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
		numpy.ndarray, ends: list[int] | numpy.ndarray, tracks: str | int | list
		| None = None, dtype=None, n_jobs: int = 8, nan: str = 'propagate',
		paired: bool = False, device: str | int | None = None, channels: str |
		None = None, items: str | None = None) -> numpy.ndarray:
		"""The sum of each track over intervals of any lengths.

		Each interval is `chroms[i]`, from `starts[i]` to `ends[i]`, and
		its sum is taken as `read` takes it with `bins`, from the tiles it
		overlaps and without laying its bases out; the intervals may differ
		in length, which `read`, with one `width` for every window, cannot
		take. Bases past the end of a chromosome count as 0.

		Parameters
		----------
		chroms: str or list of str
			The chromosome of each interval, or one for all of them.

		starts: list of int or numpy.ndarray
			Each interval's first base, 0-based.

		ends: list of int or numpy.ndarray
			Each interval's end, exclusive, at or after its start.

		tracks: str, int, list, or None, optional
			The tracks, as `read` takes them. Default is None, every track.

		dtype: optional
			The type of the sums, as `read` takes it with `bins`: float64 when
			any track is an integer track, and otherwise float32, or float64
			for a float64 track. Default is None.

		n_jobs: int, optional
			The threads, as `read` takes it. Default is 8.

		nan: str, optional
			What a NaN base does to its interval's sum: 'propagate' makes
			the sum NaN, 'skip' leaves the base out, and 'count' makes the
			result the number of bases that are not NaN, so that a mean over
			the bases a track covers is the sums with 'skip' over those with
			'count', for a file written with its uncovered bases NaN. Default
			is 'propagate'.

		paired: bool, optional
			Whether `tracks` names one track per interval, interval i being
			summed over track tracks[i] alone, as a read's span over the read
			that is its track, in reads of a few tracks of one group at a
			time; the result is then (n,). Default is False.

		device: str, int or None, optional
			'cuda', 'cuda:N' or a device index to land the sums in that
			GPU's memory as a `cupy.ndarray`, as `read` does. Default is
			None.

		channels, items: str or None, optional
			The attributes that arrange the tracks by item and channel, as
			in `read`; the sums are then (n, items, channels). Not with
			`paired`. Default is None.

		Returns
		-------
		sums: numpy.ndarray, shape=(n, tracks) or (n,)
			Each interval's sum in each track, or in the one track named, or
			in its own track with `paired`.
		"""

		return self._sums(chroms, starts, ends, self._in_file(tracks), dtype,
			n_jobs, nan, paired, device, channels, items)

	def _sums(self, chroms, starts, ends, tracks, dtype, n_jobs, nan, paired,
		device, channels, items):
		"""`sums` of the file's tracks `tracks`."""

		starts = _positions(starts, 'starts')
		ends = _positions(ends, 'ends')
		if ends.shape != starts.shape:
			raise ValueError("ends must hold one end per start, {}, not {}."
				.format(starts.shape, ends.shape))
		if (ends < starts).any():
			raise ValueError("an interval's end is before its start.")
		if channels is not None or items is not None:
			ids, shape = self._arrange(tracks, channels, items)
			if paired:
				raise ValueError("channels cannot be given with paired=True.")
			y = self.sums(chroms, starts, ends, tracks=self._held(ids), dtype=dtype,
				n_jobs=n_jobs, nan=nan, device=device)
			return y.reshape(y.shape[:1] + shape)
		if paired:
			sums = self._paired_sums(chroms, starts, ends, tracks, dtype, n_jobs,
				nan)
			if device is not None:
				from ._cuda import _cupy
				from ._cuda import _on
				with _on(device):
					return _cupy().asarray(sums)
			return sums
		if device is None:
			split = self._tile_split_sums(chroms, starts, ends, tracks, dtype,
				n_jobs, nan)
			if split is not None:
				return split
		width = int((ends - starts).max()) if len(starts) else 1
		if device is not None:
			from ._cuda import _read_on_device
			return _read_on_device(self, device, chroms, starts, max(width, 1),
				tracks, None, dtype, n_jobs, False, None, max(width, 1), ends,
				nan)[..., 0]
		out = self._read(chroms, starts, max(width, 1), tracks, None, dtype,
			n_jobs, False, None, max(width, 1), ends, nan)
		return out[..., 0]

	def _tile_split_sums(self, chroms, starts, ends, tracks, dtype, n_jobs,
		nan):
		"""`sums` of integer tracks with each whole tile inside an interval
		taken from the file's tile sums, so that only the parts of tiles at
		the interval's two ends are decoded. A tile sum is kept as float32
		of the sum the writer took in float64, so it is used only below
		2**24, where it is exact; the tracks' largest value times the longest
		interval stays below 2**53, so every sum is exact and equal to the
		one `_read` adds up base by base. Returns None where any of this
		does not hold, nothing spans a whole tile, or the reader verifies
		every chunk it reads, which the tile sums would leave unread, for
		`_read` to sum every interval whole."""

		if self.verify or nan not in ('propagate', 'skip') or len(starts) == 0:
			return None
		tile = self.tile
		first = -(-starts // tile)
		last = ends // tile
		if not (last > first).any():
			return None
		ids, single = self._select(tracks)
		if len(ids) == 0 or (self._dtype_codes[ids] >= _DTYPES.index('float32')
				).any():
			return None
		names, codes = _chrom_codes(chroms, len(starts))
		if any(name not in self._tids for name in names):
			return None
		lengths = numpy.array([self.chrom_sizes[name] for name in names],
			dtype=numpy.int64)[codes]
		peak = float(numpy.maximum(numpy.abs(self._file_stats['min'][ids]), numpy.abs(
			self._file_stats['max'][ids])).max())
		if peak * float((ends - starts).max()) >= 2.0 ** 53:
			return None

		whole = (last > first) & (starts >= 0) & (ends <= lengths)
		interior = numpy.zeros((len(starts), len(ids)), dtype=numpy.int64)
		if not whole.any():
			return None
		n_jobs = _check_n_jobs(n_jobs)
		self._check_file()
		offsets = self._tile_offsets[numpy.array([self._tids[name] for name in names])][codes]
		lo, hi = offsets + first, offsets + last
		ranges = _merge_ranges(numpy.column_stack([lo[whole], hi[whole]]))
		# Read the union, including each whole tile once, without the gaps
		# between distant intervals. Ordinary files retain the full-level path.
		try:
			every = self._summary_bins(ids, 0, ranges, self._n_tiles)
		except _SummaryIndexError:
			raise
		except ValueError:
			return None
		begins = numpy.array([a for a, _ in ranges])
		packed = numpy.concatenate([[0], numpy.cumsum([b - a for a, b in ranges])])
		rows = numpy.flatnonzero(whole)
		parts = numpy.searchsorted(begins, lo[rows], side='right') - 1
		left = packed[parts] + lo[rows] - begins[parts]
		right = left + hi[rows] - lo[rows]
		# Tiles a sum of 2**24 or more could have rounded in. Keep the
		# existing exact-integer guard, falling back for just those intervals.
		rounded = numpy.concatenate([[0], numpy.cumsum((numpy.abs(every) >=
			2.0 ** 24).any(axis=0))])
		kept = rounded[right] == rounded[left]
		whole[rows[~kept]] = False
		rows, left, right = rows[kept], left[kept], right[kept]
		totals = numpy.zeros((len(ids), every.shape[1] + 1), dtype=numpy.int64)
		numpy.cumsum(every.astype(numpy.int64), axis=1, out=totals[:, 1:])
		interior[rows] = (totals[:, right] - totals[:, left]).T
		if not whole.any():
			return None

		# Each interval whole, or the parts before its first whole tile and
		# after its last.
		heads = whole & (first * tile > starts)
		tails = whole & (ends > last * tile)
		rest = ~whole
		owner = numpy.concatenate([numpy.flatnonzero(heads), numpy.flatnonzero(
			tails), numpy.flatnonzero(rest)])
		piece_starts = numpy.concatenate([starts[heads], last[tails] * tile,
			starts[rest]])
		piece_ends = numpy.concatenate([first[heads] * tile, ends[tails],
			ends[rest]])
		total = interior.astype(numpy.float64)
		if len(owner):
			width = max(int((piece_ends - piece_starts).max()), 1)
			piece_chroms = numpy.array(names)[codes[owner]]
			pieces = self._read(piece_chroms, piece_starts, width, tracks, None,
				numpy.float64, n_jobs, False, None, width, piece_ends, nan)[..., 0]
			numpy.add.at(total, owner, pieces.reshape(len(owner), len(ids)))

		dtype = self._dtype(ids, dtype, True)
		if dtype.kind in 'iu':
			info = numpy.iinfo(dtype)
			if (total < info.min).any() or (total > info.max).any():
				raise ValueError("a sum lies outside what {} holds; read the "
					"sums as a wider type.".format(dtype))
		total = total.astype(dtype)
		return total[:, 0] if single else total

	def _read_at_once(self, ids, starts, ends, width, dtype):
		"""Whether paired sums of integer tracks give what the batches
		give when read at once: intervals of a few tiles each, since the
		batches take long intervals' whole tiles from the file's tile sums,
		and, into an integer type, no sum of any of these tracks over any
		interval outside it, since a batch sums each interval over each of
		its tracks and raises for any of those sums."""

		spans = numpy.maximum((ends - 1) // self.tile - starts // self.tile + 1, 1)
		if int(spans.sum()) > _PAIRED_TILES * len(starts):
			return False
		try:
			kind = self._dtype(ids, dtype, True)
		except (TypeError, ValueError):
			return False
		if kind.kind not in 'iu':
			return True
		unique = numpy.unique(ids)
		info = numpy.iinfo(kind)
		low = min(0.0, float(self._file_stats['min'][unique].min())) * width
		high = max(0.0, float(self._file_stats['max'][unique].max())) * width
		return info.min <= low and high <= info.max

	def _paired_sums(self, chroms, starts, ends, tracks, dtype, n_jobs, nan):
		"""`sums` with a track per interval: the intervals are sorted by
		track, cut into batches of at most `_PAIRED_TRACKS` distinct tracks
		of one group, each batch is summed over its own tracks in one read,
		and each interval keeps its own track's sum. A read over k tracks
		costs about k times per interval what a read over one does, so the
		batches are small; they still save most of the per-read overhead of
		a read per track."""

		if tracks is None:
			raise ValueError("paired=True needs one track per interval in tracks.")
		ids, _ = _track_indices(tracks, self._file_track_ids, len(self._file_tracks),
			"the file's")
		if ids.shape != starts.shape:
			raise ValueError("paired=True needs one track per interval, {}, not "
				"{}.".format(starts.shape, ids.shape))
		names, codes = _chrom_codes(chroms, len(starts))
		chroms = numpy.array(names)[codes]
		if len(ids) > 0:
			# Every batch sums in the one type that holds all the tracks.
			dtype = self._dtype(ids, dtype, True)

		# Integer tracks whose sums stay below 2**53 sum exactly in any order,
		# so all their intervals are read at once, each paired with its own
		# track's chunks or blocks alone, for the same sums. Anything a read
		# would raise on goes the batched way below, which raises as before.
		width = int((ends - starts).max()) if len(starts) else 0
		if len(starts) and nan in _NAN_MODES and nan != 'count' and (
				self._dtype_codes[ids] < _DTYPES.index('float32')).all() and all(
				name in self._tids for name in names) and starts.min() >= 0 and int(
				starts.max()) <= 2 ** 32 - 1 - max(width, 1) and self._read_at_once(
				ids, starts, ends, width, dtype):
			peak = float(numpy.maximum(numpy.abs(self._file_stats['min'][ids]),
				numpy.abs(self._file_stats['max'][ids])).max())
			if peak * width < 2.0 ** 53:
				unique = numpy.unique(ids)
				out = self._read(chroms, starts, max(width, 1), unique.tolist(), None,
					dtype, n_jobs, False, None, max(width, 1), ends, nan, pairs=ids)
				return out[:, 0, 0]

		order = numpy.lexsort((ids, self._group_of[ids]))
		sorted_ids = ids[order]
		# A batch starts at every _PAIRED_TRACKS-th distinct track, and at
		# a change of group.
		first = numpy.flatnonzero(numpy.diff(sorted_ids)) + 1
		cuts = set(first[_PAIRED_TRACKS - 1::_PAIRED_TRACKS].tolist())
		cuts.update((numpy.flatnonzero(numpy.diff(self._group_of[sorted_ids]))
			+ 1).tolist())
		batches = [batch for batch in numpy.split(order, sorted(cuts)) if len(
			batch) > 0]
		if len(batches) == 0:
			return numpy.zeros(0, dtype=self._dtype(ids, dtype, True))

		# In position order the batches are summed side by side on the
		# threads, each on one: a batch is too small a read to spread over
		# several. In track order they run one after another, since side by
		# side they took longer the more threads there were, and so do
		# batches whose sums are not exact in any order, since a batch's
		# float sums depend on the threads it is read on.
		n_jobs = _check_n_jobs(n_jobs)
		width = int((ends - starts).max()) if len(starts) else 1
		inner = 1 if n_jobs > 1 and len(batches) > 1 and self.order == \
			'positions' and self._exact_sums(numpy.unique(ids), max(width, 1)) \
			else n_jobs

		def one(batch):
			mine = numpy.unique(ids[batch])
			found = self.sums(chroms[batch], starts[batch], ends[batch],
				tracks=self._held(mine).tolist(), dtype=dtype, n_jobs=inner, nan=nan)
			return found[numpy.arange(len(batch)), numpy.searchsorted(mine,
				ids[batch])]

		if inner == 1 and n_jobs > 1:
			# In at most _MIN_READ_THREADS shares, since more took longer:
			# 90,543 Fiber-seq reads took 1.5 s on 4 threads and 2.9 s on 32.
			# A share stops at its first failing batch, and the first failing
			# batch of all raises, as one after another the first would.
			found = [None] * len(batches)
			shares = min(n_jobs, _MIN_READ_THREADS)
			errors = []

			def share(k):
				for j in range(k, len(batches), shares):
					try:
						found[j] = one(batches[j])
					except Exception as error:
						errors.append((j, error))
						return

			list(self._pool_for(shares).map(share, range(min(shares, len(
				batches)))))
			if errors:
				raise min(errors, key=lambda error: error[0])[1]
		else:
			found = [one(batch) for batch in batches]
		out = numpy.zeros(len(starts), dtype=found[0].dtype)
		for batch, sums in zip(batches, found):
			out[batch] = sums
		return out

	def _exact_sums(self, ids, terms, limit=2.0 ** 53):
		"""Whether sums of `terms` values of these tracks are exact in any
		order: integer tracks, whose largest value times `terms` stays below
		`limit`, 2**53 in float64."""

		if len(ids) == 0 or (self._dtype_codes[ids] >= _DTYPES.index('float32')
				).any():
			return False
		peak = float(numpy.maximum(numpy.abs(self._file_stats['min'][ids]), numpy.abs(
			self._file_stats['max'][ids])).max())
		return peak * terms < limit

	def _read(self, chroms, starts, width, tracks, out, dtype, n_jobs, sparse,
		labels, bins, stops, nan='propagate', pairs=None, cast='raise',
		counts=None):
		"""`read`, with `stops` the windows' ends when they differ in
		length (`sums`), and then `width` the longest and `bins` equal to
		it, so that each window's sum is its one bin; `nan` is what a NaN
		base does to a binned sum. With `pairs`, a track id per window of
		the tracks given, window j reads track pairs[j] alone into one
		channel, as `_paired_sums` asks. `cast` is what a value of a read
		that is not a sum does where the output's type does not hold it,
		and `counts`, a list of two, is raised by the bases capped and the
		bases rounded."""

		n_jobs = _check_n_jobs(n_jobs)
		if nan not in _NAN_MODES:
			raise ValueError("nan must be 'propagate', 'skip' or 'count', not {!r}."
				.format(nan))
		nan_mode = _NAN_MODES[nan]
		if nan_mode and bins is None:
			raise ValueError("nan= applies to sums: give bins too.")
		if nan_mode and labels is not None:
			raise ValueError("nan= cannot be given with labels, whose sums run "
				"over tracks.")
		ids, single = self._select(tracks)
		single = single and pairs is None
		windows = _Windows(chroms, starts, width)
		n, width = windows.n, windows.width

		unknown = [name for name in windows.names if name not in self._tids]
		if len(unknown) > 0:
			raise ValueError(_unknown_chromosome(unknown[0], self.chrom_sizes))
		windows.check_range()
		if not isinstance(sparse, (bool, numpy.bool_)) and sparse != 'csr':
			raise ValueError("sparse must be True, False or 'csr', not {!r}.".format(
				sparse))
		csr = sparse == 'csr'
		if sparse and (labels is not None or bins is not None):
			raise ValueError("sparse cannot be given with labels or bins.")
		if sparse and out is not None:
			raise ValueError("out cannot be given with sparse=True.")
		if csr:
			csr_array = _csr_array("sparse='csr'")

		if bins is not None:
			if isinstance(bins, bool) or not isinstance(bins, (int,
					numpy.integer)):
				raise TypeError("bins must be an integer or None.")
			_check_bins(bins, width)
			bins = int(bins)
		summing = labels is not None or bins is not None
		out_width = width // bins if bins is not None else width

		if labels is not None:
			labels = numpy.asarray(labels)
			if labels.shape != (len(ids),) or labels.dtype.kind not in 'iu':
				raise ValueError("labels must hold one integer per track read, "
					"shape ({},), not {} of {}.".format(len(ids), labels.shape,
					labels.dtype))
			labels = labels.astype(numpy.int64)
			if len(ids) != len(set(ids.tolist())):
				raise ValueError("a track is named twice in tracks; with labels "
					"each track is read once.")
			if labels.size and labels.min() < -1:
				raise ValueError("labels must be -1 or from 0 upward.")
			n_channels = int(labels.max()) + 1 if labels.size else 0
			single = False
		else:
			n_channels = len(ids) if pairs is None else 1

		# A few long windows summed per bin, as a genome browser's view is,
		# were a task each per group, since a binned read's batches are not
		# cut inside a window. Where those tasks are fewer than the threads
		# and hold at least _SPLIT_BYTES of chunks a part, each window is read
		# instead as parts of whole bins, about a part per thread, each part a
		# read of its own on the pool. A part sums the same values as one
		# thread, in its order unless windows overlap, where the whole read
		# bins a chunk several share from a scratch tile: float sums can differ
		# from one thread's, and from several threads' on main, in rounding.
		if bins is not None and bins > 1 and stops is None and out is None and \
				not sparse and self.order == 'positions' and 0 < n < n_jobs and \
				n_channels > 0 and width >= _SPLIT_TILES * self.tile and len(
				windows._bad) == 0 and all(name in self._tids for name in
				windows.names):
			groups = numpy.unique(self._group_of[ids]).tolist()
			if len(groups) * n >= n_jobs:
				groups = []
			self._load_indexes(groups, n_jobs)
			tids = numpy.array([self._tids[name] for name in windows.names],
				dtype=numpy.int64)[windows.codes]
			first = self._tile_offsets[tids] + windows.starts // self.tile
			last = self._tile_offsets[tids] + (numpy.minimum(windows.starts +
				width, self._lengths[tids]) - 1) // self.tile
			held = sum(int(self._group_index(g)[2][a:b + 1].sum()) for g in groups
				for a, b in zip(first.tolist(), last.tolist()) if b >= a)
			parts = min(n_jobs // n, width // (_SPLIT_TILES * self.tile), out_width,
				held // (n * _SPLIT_BYTES))
			part = -(-out_width // max(parts, 1)) * bins
			if parts > 1 and int(windows.starts.max()) + parts * part <= 2 ** 32 - 1:
				part_chroms = numpy.repeat(numpy.array(windows.names)[windows.codes],
					parts)
				part_starts = (windows.starts[:, None] + numpy.arange(parts) *
					part).ravel()
				# A part may end past the window, whose sums alone are checked
				# against an integer type.
				dtype = self._dtype(ids, dtype, True)
				part_dtype = numpy.dtype(numpy.int64) if dtype.kind in 'iu' else \
					dtype
				pool = self._pool_for(n * parts)
				futures = []
				try:
					for k in range(n * parts):
						futures.append(pool.submit(self._read, part_chroms[k:k + 1],
							part_starts[k:k + 1], part, tracks, None, part_dtype, 1, False,
							labels, bins, None, nan))
					wait(futures)
				except BaseException:
					for future in futures:
						future.cancel()
					wait(futures)
					raise
				got = numpy.concatenate([future.result().reshape(1, -1, part //
					bins) for future in futures])
				got = got.reshape(n, parts, -1, part // bins)
				got = got.transpose(0, 2, 1, 3).reshape(n, got.shape[2], -1)[...,
					:out_width]
				_check_sums_fit(got, dtype)
				return numpy.ascontiguousarray(got.reshape((n, out_width) if single
					else (n, got.shape[1], out_width)), dtype=dtype)

		dtype = self._dtype(ids, dtype, summing, cast)
		conversion = None if summing else self._conversion(ids, dtype, cast,
			counts is not None)
		shape = (n, out_width) if single else (n, n_channels, out_width)
		self._check_file()

		# Threads, from the chunks or blocks the read touches, before the
		# output is allocated, since a summed read in track order holds a
		# copy of the output per thread.
		tids = numpy.array([self._tids[name] for name in windows.names],
			dtype=numpy.int64)[windows.codes]
		starts = windows.starts
		lengths = self._lengths[tids]
		# A plain read of distinct tracks, each its own channel, needs no dict of
		# them, which for a read of 100,000 is most of what it takes.
		first_channel, copies = {}, []
		seen = numpy.zeros(len(self._file_tracks), dtype=bool)
		seen[ids] = True
		distinct = labels is None and pairs is None and self.order == \
			'positions' and int(numpy.count_nonzero(seen)) == len(ids)
		for channel, i in enumerate([] if distinct else ids.tolist()):
			if i in first_channel:
				copies.append((channel, first_channel[i]))
			else:
				first_channel[i] = channel
		if labels is not None:
			first_channel = {i: int(labels[c]) for i, c in first_channel.items()
				if labels[c] >= 0}
		elif pairs is not None:
			first_channel = dict.fromkeys(first_channel, 0)

		# The tasks come first, since the threads and the copies follow
		# them; they get their output once it is allocated.
		if csr:
			_check_csr_dtype(dtype)
			if copies:
				# A track named twice is an entry in two places, which the entries
				# are sorted for.
				return self._read(chroms, starts, width, tracks, None, dtype, n_jobs,
					True, None, None, None, cast=cast, counts=counts).to_scipy()
			store = _Store(dtype, conversion, _index_dtype(n_channels * width))
		mode = 'csr' if csr else 'list' if sparse else 'sum' if summing else \
			'dense'
		accumulate = labels is not None
		cut_inside = False
		if self.order == 'positions' and pairs is not None:
			tasks, n_threads, cut_inside = self._plan_paired(pairs, tids, starts,
				lengths, width, mode, bins or 1, stops, nan_mode, n_jobs)
		elif self.order == 'positions':
			read_ids = ids if distinct else numpy.array(list(first_channel),
				dtype=numpy.int64)
			groups_read = numpy.unique(self._group_of[read_ids]).tolist()
			tiles = _window_tiles(self.tile, self._tile_offsets, tids, starts,
				lengths, width, stops)
			n_chunks = len(tiles[2]) * len(groups_read)
			# Each group's index is read on first use, on threads whatever the
			# read takes when the indexes are large: a few milliseconds each,
			# which were most of a reader's first small read.
			self._load_indexes(groups_read, n_jobs)
			# The chunks' bytes are summed, a pass over the groups, only where
			# the number of chunks alone does not call for every thread.
			chunk_bytes = None
			if n_chunks < n_jobs * _CHUNKS_PER_THREAD:
				chunk_bytes = self._chunk_bytes(groups_read, tiles[2])
			n_threads = asked = self._threads(n_jobs, n_chunks, chunk_bytes or 0)
			read_bytes = None
			if n_threads > _MIN_READ_THREADS and (bins is None or stops is not
					None or n >= n_threads):
				# A read of few bytes and little output takes no more threads
				# than its work keeps busy; more only add tasks to dispatch. A
				# few windows summed per bin are a task per group each, which
				# only a split over every thread cuts finer, so they keep them.
				read_bytes = (self._chunk_bytes(groups_read, tiles[2]) if
					chunk_bytes is None else chunk_bytes) + 8 * n_chunks
				out_bytes = n * n_channels * out_width * dtype.itemsize if mode == \
					'dense' else 0
				n_threads = min(n_threads, max(_MIN_READ_THREADS, read_bytes //
					_THREAD_READ_BYTES + out_bytes // _THREAD_OUT_BYTES))
			channels = numpy.arange(len(ids)) if distinct else numpy.array(list(
				first_channel.values()), dtype=numpy.int64)
			# The tracks read, grouped once: a scan per group would cost
			# tracks times groups on a read of thousands of each.
			by_group = numpy.argsort(self._group_of[read_ids], kind='stable')
			edges = numpy.searchsorted(self._group_of[read_ids][by_group],
				numpy.array(groups_read + [len(self._groups)]))

			def plan(n_threads, read_bytes):
				tasks, cut_inside = [], False
				most = _batch_chunks(len(tiles[2]) * len(groups_read), n_threads)
				# A plain read's batches are cut by the bytes of the whole read,
				# not of each group, which for a read of many groups would be
				# thousands of tasks of about a chunk each. A read with labels
				# runs a group at a time, so its groups keep their own.
				if n_threads > 1 and (bins or 1) == 1 and not accumulate and len(
						groups_read) > 1:
					if read_bytes is None:
						read_bytes = sum(int(self._group_index(g)[2][tiles[2]].sum())
							for g in groups_read) + 8 * len(tiles[2]) * len(groups_read)
				else:
					read_bytes = None
				# A read with labels over several groups of integer tracks, whose
				# sums are exact in any order, is cut into bands of windows that
				# run side by side, where a group's tasks run at a time.
				banded = accumulate and n_threads > 1 and len(groups_read) > 1 and \
					self._exact_sums(read_ids, len(read_ids) * (bins or 1))
				group_slots = []
				for k, g in enumerate(groups_read):
					mine = by_group[edges[k]:edges[k + 1]]
					slots = numpy.full(len(self._groups[g]), -1, dtype=numpy.int64)
					slots[self._slot_of[read_ids[mine]]] = channels[mine]
					if banded:
						group_slots.append(slots)
						continue
					planned, cut = self._plan(g, slots, tiles, starts, width, None,
						mode, accumulate, bins or 1, most, stops, nan_mode, n_threads,
						read_bytes)
					tasks.extend(planned)
					cut_inside |= cut
				if banded:
					tasks = self._plan_bands(groups_read, group_slots, tiles, tids,
						starts, bins or 1, n_threads)
				elif len(tasks) < n_threads:
					tasks, cut = _split_tasks(tasks, n_threads, bins is not None and
						bins > 1)
					cut_inside |= cut
				return tasks, cut_inside

			# Sums with a window cut across tasks take a copy of the output per
			# thread, and their floats depend on how many threads there are, so
			# a read that would be cut on every thread it asked for takes them
			# all, as main does, unless its sums are exact in any order.
			if summing and n_threads < asked and not self._exact_sums(read_ids,
					len(read_ids) * (bins or 1)):
				tasks, cut_inside = plan(asked, read_bytes)
				if cut_inside:
					n_threads = asked
				else:
					tasks, cut_inside = plan(n_threads, read_bytes)
			else:
				tasks, cut_inside = plan(n_threads, read_bytes)
		elif pairs is not None:
			tasks = self._plan_paired_tracks(pairs, tids, starts, lengths, width,
				mode, bins or 1, n_jobs, stops, nan_mode)
			n_threads = max(1, min(n_jobs, len(tasks)))
		else:
			self._load_indexes(list(first_channel), n_jobs)
			tasks = self._plan_tracks(first_channel, tids, starts, lengths, width,
				None, mode, accumulate, bins or 1, n_jobs, stops, nan_mode)
			n_threads = max(1, min(n_jobs, len(tasks)))
		# In position order a group's tasks sum straight into the output when
		# they write disjoint cells: a label's cells are one per window base,
		# a window's two tiles fill different bases, and a binned read's
		# batches are not cut inside a window unless a window is longer than
		# a batch may grow; then, and in track order, where a track's blocks
		# are spread over the tasks, each thread sums into its own copy. A
		# paired read in track order keeps each window's blocks in one task.
		buffers = n_threads if summing and n_threads > 1 and ((self.order ==
			'tracks' and pairs is None) or cut_inside) else 0

		inner = None
		if not sparse:
			n_bytes = int(numpy.prod(shape)) * dtype.itemsize
			accumulator = int(numpy.prod(shape)) * 8 if summing and dtype.itemsize \
				< 8 else 0
			if out is None:
				if n_bytes * (1 + buffers) + accumulator > _MAX_DENSE_BYTES:
					raise ValueError("the dense output would take {:.1f} GiB{}; read "
						"fewer windows or tracks at a time, pass out=, or, for tracks "
						"that are mostly zero, ask for sparse=True or labels=.".format(
						n_bytes / 2 ** 30, " with its {} copies for the threads"
						.format(buffers) if buffers else ""))
				# Blocks and sums only add nonzero bases, so their output starts
				# from zero; chunks set every base of a window.
				zeroed = summing or self.order == 'tracks'
				out = numpy.zeros(shape, dtype=dtype) if zeroed else numpy.empty(
					shape, dtype=dtype)
			elif not isinstance(out, numpy.ndarray):
				raise TypeError("out must be a numpy array, not {}.".format(
					type(out).__name__))
			elif out.shape != shape or out.dtype != dtype or not out.flags[
					'C_CONTIGUOUS'] or not out.flags['WRITEABLE']:
				raise ValueError("out must be a writeable, C-contiguous {} array "
					"of shape {}; pass dtype= to read as another type.".format(
					dtype, shape))
			elif summing or self.order == 'tracks':
				out[...] = 0

			# Sums into an integer output are taken in int64 and checked
			# against the output's type, since a sum can overflow a type
			# that each track's values fit; sums into a float32 output are
			# taken in float64, since a bin is added to base by base.
			# Sums of integer tracks that stay below 2**24 are exact in float32
			# as they are added, so they go straight into a float32 output.
			inner = out
			terms = (len(ids) if labels is not None else 1) * (bins or 1)
			if summing and dtype.kind in 'iu':
				inner = numpy.zeros(shape, dtype=numpy.int64)
			elif summing and dtype != numpy.float64 and not (dtype ==
					numpy.float32 and not copies and self._exact_sums(ids, terms,
					2.0 ** 24)):
				inner = numpy.zeros(shape, dtype=numpy.float64)

		if csr:
			for task in tasks:
				task.store = store
			self._run(tasks, n_threads)
			if conversion is not None:
				found = sum((task.entries.tallies[0] for task in tasks), numpy.zeros(
					3, dtype=numpy.int64))
				self._settle_counts(conversion, cast, found.tolist(), counts)

			def each(m, task, entries):
				threads = min(n_threads, m, 1 + entries // _ASSEMBLE_PER_THREAD)
				_each(self._pool_for(threads) if threads > 1 else None, m, task)

			return csr_array(_assemble(tasks, store, n, dtype, each), shape=(n,
				n_channels * width))

		if n == 0:
			if sparse:
				empty = numpy.zeros(0, dtype=numpy.int64)
				return SparseWindows(empty, empty, empty, numpy.zeros(0,
					dtype=dtype), (0, len(ids), width))
			return out

		out3 = None if sparse else inner.reshape(n, 1, out_width) if single \
			else inner
		# The kernels write float16 as its bits, into the output viewed as
		# uint16, since numba has no float16.
		written = out3 if out3 is None or conversion is None else out3.view(
			conversion.view)
		for task in tasks:
			task.out = written
			task.conversion = conversion if mode == 'dense' else None

		self._run(tasks, n_threads, out3 if mode == 'sum' else None, buffers > 0)

		if sparse:
			found = [0, 0, 0]
			entries = self._gather(tasks, copies, n, len(ids), width, dtype,
				n_threads, conversion, found)
			self._settle_counts(conversion, cast, found, counts)
			return entries

		if conversion is not None:
			per_channel = numpy.zeros((n_channels, 3), dtype=numpy.int64)
			for task in tasks:
				if task.counts is not None:
					per_channel += task.counts[:n_channels]
			for channel, source in copies:
				per_channel[channel] = per_channel[source]
			self._settle_counts(conversion, cast, per_channel.sum(axis=0).tolist(),
				counts)

		if nan_mode and bins == 1:
			# The kernels read bins of one base as bases.
			if inner.dtype.kind != 'f':
				absent = numpy.zeros(1, dtype=bool)
			else:
				absent = numpy.isnan(inner)
			if nan_mode == 2:
				inner[...] = absent
			else:
				inner[numpy.broadcast_to(absent, inner.shape)] = 0
		if nan_mode == 2:
			# The kernels count a bin's NaN bases, since the bases that are
			# not stored are the zeros; the bases that are not NaN are the
			# rest of the bin, clipped to the chromosome.
			span = numpy.clip(numpy.minimum(starts + width if stops is None else
				stops, lengths) - starts, 0, None)
			per_bin = numpy.clip(span[:, None] - numpy.arange(out_width)[None, :]
				* bins, 0, bins)
			counted = inner.reshape(n, -1, out_width)
			counted[...] = per_bin[:, None, :] - counted

		# `out3` is a view of `inner` where the two differ.
		for channel, source in copies:
			out3[:, channel] = out3[:, source]

		if inner is not out:
			_check_sums_fit(inner, dtype)
			out[...] = inner.reshape(out.shape)

		# Bases past the end of a chromosome lie in no tile or block.
		over = numpy.flatnonzero(starts + width > lengths)
		if len(over) > 0 and bins is None:
			fill = numpy.nan if dtype.kind == 'f' else 0
			for j in over.tolist():
				out[j, ..., max(0, int(lengths[j] - starts[j])):] = fill

		return out

	@staticmethod
	def _settle_counts(conversion, cast, found, counts):
		"""Raise for what a read stored that its type does not hold, as the
		conversion's mode and `cast` say, then add the bases capped and
		rounded, found[0] and found[1], to `counts`."""

		if conversion is None:
			return
		n_capped, n_rounded, n_nan = (int(x) for x in found)
		if conversion.mode == _CAST_INTEGER and n_nan > 0:
			raise ValueError("{} values read are NaN, which {} does not hold."
				.format(n_nan, conversion.dtype))
		if conversion.mode == _CAST_HALF and cast == 'raise' and n_capped > 0:
			raise ValueError("{} values read lie beyond +-65504, which float16 "
				"does not hold; pass cast='round' to cap them.".format(n_capped))
		if counts is not None:
			counts[0] += n_capped
			counts[1] += n_rounded

	@staticmethod
	def _entries(rows, channels, offsets, values, dtype, conversion, found,
		shape):
		"""A `SparseWindows` of these entries, with the values, float64,
		stored in `dtype` as `conversion` says and counted into `found`. An
		entry whose value an integer or float16 conversion stores as 0, by
		rounding, capping or underflow, is left out, since a sparse read
		holds the nonzero bases."""

		if conversion is None:
			return SparseWindows(rows, channels, offsets, values.astype(dtype,
				copy=False), shape)
		stored = numpy.empty(len(values), dtype=conversion.view)
		counted = numpy.zeros((1, 3), dtype=numpy.int64)
		_cast_values(values, stored, conversion.conv, conversion.ends, counted)
		for k in range(3):
			found[k] += int(counted[0, k])
		values = stored.view(dtype)
		if conversion.mode in (_CAST_INTEGER, _CAST_HALF):
			keep = values != 0
			if not keep.all():
				rows, channels, offsets, values = rows[keep], channels[keep], offsets[
					keep], values[keep]
		return SparseWindows(rows, channels, offsets, values, shape)

	def _gather(self, tasks, copies, n, n_channels, width, dtype, n_threads,
		conversion=None, found=None):
		"""The entries of a sparse read's tasks, as one `SparseWindows`
		sorted by row, channel and offset, with each array built and freed
		as late as it can be; the values are stored in `dtype` as
		`conversion` says, counted into `found`."""

		if found is None:
			found = [0, 0, 0]

		parts = [task.entries for task in tasks if task.entries is not None]
		total = sum(len(p[0]) for p in parts)
		for task in tasks:
			task.entries = None
		if parts and not copies and n * n_channels <= 4 * total + 1024:
			# The tasks list each window's offsets in order, so a stable
			# counting sort on (row, channel) straight from the tasks' parts,
			# cut among the threads, is enough in most reads; a key per entry
			# sorts the rest.
			rows, channels, offsets, values, ok = self._bucket_gather(parts, n *
				n_channels, n_channels, n_threads)
			del parts
			if ok:
				return self._entries(rows, channels, offsets, values, dtype,
					conversion, found, (n, n_channels, width))
		else:
			if parts:
				rows = numpy.concatenate([p[0] for p in parts]).astype(numpy.int64,
					copy=False)
				channels = numpy.concatenate([p[1] for p in parts]).astype(numpy.int64,
					copy=False)
				offsets = numpy.concatenate([p[2] for p in parts]).astype(numpy.int64,
					copy=False)
				values = numpy.concatenate([p[3] for p in parts])
			else:
				rows = channels = offsets = numpy.zeros(0, dtype=numpy.int64)
				values = numpy.zeros(0, dtype=numpy.float64)
			del parts

			if copies:
				extra = [(numpy.full(int((channels == source).sum()), channel,
					dtype=numpy.int64), source) for channel, source in copies]
				rows = numpy.concatenate([rows] + [rows[channels == s] for _, s in
					extra])
				offsets = numpy.concatenate([offsets] + [offsets[channels == s] for
					_, s in extra])
				values = numpy.concatenate([values] + [values[channels == s] for
					_, s in extra])
				channels = numpy.concatenate([channels] + [c for c, _ in extra])

			if n * n_channels <= 4 * len(rows) + 1024:
				rows_, channels_, offsets_, values_, ok = _bucket_sort(rows,
					channels, offsets, values, n_channels, n * n_channels)
				if ok:
					return self._entries(rows_, channels_, offsets_, values_, dtype,
						conversion, found, (n, n_channels, width))
		key = (rows * n_channels + channels) * width + offsets
		order = numpy.argsort(key)
		del key
		rows = rows[order]
		channels = channels[order]
		offsets = offsets[order]
		return self._entries(rows, channels, offsets, values[order], dtype,
			conversion, found, (n, n_channels, width))

	def _bucket_gather(self, parts, n_buckets, n_channels, n_threads):
		"""The parts' entries sorted by (row, channel) by a counting sort,
		stable over the parts in order, as (rows, channels, offsets, values,
		whether each bucket's offsets ascend). The parts are cut into runs
		of about equal entries, a run per thread."""

		sizes = numpy.array([len(p[0]) for p in parts], dtype=numpy.int64)
		total = int(sizes.sum())
		# Each run counts into its own row of buckets, so that a read of many
		# windows and tracks with few entries sorts in about one row.
		n_runs = max(1, min(n_threads, len(parts), total // _GATHER_PER_THREAD,
			1 + _GATHER_ROW_BYTES * total // (8 * n_buckets)))
		ends = numpy.cumsum(sizes)
		cuts = numpy.unique(numpy.concatenate([[0], numpy.searchsorted(ends,
			numpy.arange(1, n_runs) * total // n_runs, side='right'), [len(
			parts)]]))
		runs = [parts[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
		pool = self._pool_for(len(runs)) if len(runs) > 1 else None

		counts = numpy.zeros((len(runs), n_buckets), dtype=numpy.int64)

		def count(r):
			for p in runs[r]:
				_bucket_counts(p[0], p[1], n_channels, counts[r])

		_each(pool, len(runs), count)
		starts = _bucket_starts(counts)

		out = [numpy.empty(total, dtype=numpy.int64) for _ in range(3)] + [
			numpy.empty(total, dtype=numpy.result_type(*[p[3].dtype for p in
			parts]))]

		def scatter(r):
			for p in runs[r]:
				_bucket_scatter(p[0], p[1], p[2], p[3], n_channels, starts[r], *out)

		_each(pool, len(runs), scatter)
		bounds = numpy.arange(len(cuts), dtype=numpy.int64) * total // max(1,
			len(cuts) - 1)
		ok = []
		_each(pool, len(cuts) - 1, lambda r: ok.append(_bucket_ascending(out[0],
			out[1], out[2], bounds[r], bounds[r + 1])))
		return out[0], out[1], out[2], out[3], all(ok)

	def read_entries(self, tracks: str | int | list | None = None, chroms: str |
		list[str] | None = None, n_jobs: int = 8) -> SparseEntries:
		"""Every nonzero base of tracks over whole chromosomes, as entries.

		This is the read a file in track order is laid out for: one track's
		cuts over the genome, or a few tracks', as `SparseEntries` sorted by
		chromosome, track and position. In position order it decodes every
		chunk of the tracks' groups on those chromosomes. The values come in
		the narrowest type that holds every track's exactly.

		Parameters
		----------
		tracks: str, int, list of str or int, or None, optional
			The tracks, by name or index. None is every track. For a reader
			opened with `tracks`, these index the tracks it holds, and None is
			all of them. Default is None.

		chroms: str, list of str, or None, optional
			The chromosomes, by name. None is every chromosome, in the file's
			order. Default is None.

		n_jobs: int, optional
			The most threads to use, or -1 for one per CPU. Default is 8.

		Returns
		-------
		entries: SparseEntries
			The chromosome index, position, track index and value of every
			nonzero base; the track index is into `tracks`, which for a reader
			opened with `tracks` lists the tracks it holds.
		"""

		ids, _ = self._select(self._in_file(tracks))
		held = self._held(ids)
		if chroms is None:
			names = list(self.chrom_sizes)
		else:
			names = [chroms] if isinstance(chroms, str) else list(chroms)
			for name in names:
				if name not in self._tids:
					raise ValueError(_unknown_chromosome(name, self.chrom_sizes))

		if not names:
			empty = numpy.zeros(0, dtype=numpy.int64)
			return SparseEntries(empty, empty, empty, numpy.zeros(0,
				dtype=self._dtype(ids, None)))

		# A sparse read of a window per chromosome, each as wide as the
		# longest, reads nothing past a chromosome's end and gives its
		# entries sorted by chromosome, track and position. Chromosomes go
		# in one read while its plan, a pair per tile and group, stays within
		# _ENTRIES_PAIRS or one chromosome's, and its sort key of window,
		# track and offset below _SPARSE_KEYS.
		widest = max(self.chrom_sizes[name] for name in names)
		most = max(1, _SPARSE_KEYS // (max(1, len(ids)) * max(1, widest)))
		n_groups = max(1, len(numpy.unique(self._group_of[ids])))
		pairs = [n_groups * -(-self.chrom_sizes[name] // self.tile) for name in
			names]
		budget = max(_ENTRIES_PAIRS, max(pairs))
		batches, total = [[]], 0
		for name, p in zip(names, pairs):
			if batches[-1] and (total + p > budget or len(batches[-1]) == most):
				batches.append([])
				total = 0
			batches[-1].append(name)
			total += p

		parts = []
		for batch in batches:
			found = self.read(batch, numpy.zeros(len(batch), dtype=numpy.int64),
				widest, tracks=held.tolist(), n_jobs=n_jobs, sparse=True)
			tids = numpy.array([self._tids[name] for name in batch],
				dtype=numpy.int64)
			parts.append((tids[found.rows], found.offsets, held[found.channels],
				found.values))
		if len(parts) == 1:
			return SparseEntries(*parts[0])
		return SparseEntries(*[numpy.concatenate([p[k] for p in parts]) for k
			in range(4)])

	def _select(self, tracks):
		"""The tracks a call names, as (track ids in channel order, whether a
		single track was named); None is every track."""

		if tracks is None:
			return numpy.arange(len(self._file_tracks)), False
		ids, single = _track_indices(tracks, self._file_track_ids, len(self._file_tracks),
			"the file's")
		if len(ids) == 0:
			raise ValueError("tracks must name at least one track.")
		return ids, single

	def _dtype(self, ids, dtype, summing=False, cast='raise'):
		"""The output dtype for these tracks, checked against their values:
		the narrowest type that holds every track exactly, or, for sums,
		float32 unless that would round a track. A read of values, not
		sums, may ask for float16, and with cast='round' for an integer type
		that does not hold every track, whose values `_conversion` stores."""

		# The tracks' dtypes as codes into _DTYPES, so that a read of
		# thousands of tracks does not build a dtype for each.
		codes = numpy.unique(self._dtype_codes[ids])
		own = [numpy.dtype(_DTYPES[c]) for c in codes.tolist()]
		if dtype is None:
			if summing:
				# Integer counts sum past float32's 2**24 in a few windows.
				dtype = numpy.dtype(numpy.float64) if any(d.kind in 'iu' for d in
					own) else numpy.result_type(numpy.float32, *own)
			elif len(own) == 1:
				dtype = own[0]
			else:
				dtype = numpy.result_type(*own)
		elif not summing:
			dtype = _check_dtype(dtype)
		else:
			if type(dtype).__module__ == 'torch':
				dtype = str(dtype).split('.')[-1]
			if dtype in ('bfloat16', 'float16'):
				raise ValueError("dtype must be an integer or float type of 32 or "
					"64 bits, not {}; read float32 and cast.".format(dtype))
			try:
				dtype = numpy.dtype(dtype)
			except TypeError:
				raise TypeError("dtype is not a dtype: {!r}.".format(dtype)) \
					from None
			if dtype.kind not in 'iuf' or (dtype.kind == 'f' and dtype.itemsize
					< 4):
				raise ValueError("dtype must be an integer or float type of 32 "
					"or 64 bits, not {}.".format(dtype))
			dtype = _check_dtype(dtype)

		if dtype.kind in 'iu' and (summing or cast == 'raise'):
			info = numpy.iinfo(dtype)
			floats = numpy.flatnonzero(self._dtype_codes[ids] >= _DTYPES.index(
				'float32'))
			if len(floats) > 0:
				raise ValueError("track {!r} is {} and cannot be read as {}{}."
					.format(self._file_tracks[int(ids[floats[0]])]['name'], self._file_tracks[
					int(ids[floats[0]])]['dtype'], dtype, "" if summing else "; pass "
					"cast='round' to cap its values to the type's range and round them "
					"to the nearest integer"))
			outside = numpy.flatnonzero((self._file_stats['min'][ids] < info.min) | (
				self._file_stats['max'][ids] > info.max))
			if len(outside) > 0 and not summing:
				i = int(ids[outside[0]])
				raise ValueError("track {!r} has values from {} to {}, which {} "
					"does not hold{}.".format(self._file_tracks[i]['name'], self._file_stats[
					i]['min'], self._file_stats[i]['max'], dtype, "" if summing else
					"; pass cast='round' to cap them to its range"))

		return dtype

	def _conversion(self, ids, dtype, cast, counting):
		"""How a read of these tracks' values into `dtype` stores them: a
		`_Conversion`, or None where each is stored as it is, which holds
		them all, or rounds them into float32 when neither cast='round' nor
		the counts ask otherwise."""

		codes = self._dtype_codes[ids]
		if len(ids) == 0:
			return None
		if dtype.kind in 'iu':
			info = numpy.iinfo(dtype)
			if (codes < _DTYPES.index('float32')).all() and (self._file_stats[
					'min'][ids] >= info.min).all() and (self._file_stats['max'][ids] <=
					info.max).all():
				return None
			return _Conversion(dtype)
		if dtype == numpy.float16:
			return _Conversion(dtype)
		if dtype == numpy.float32 and (cast == 'round' or counting):
			wide = codes == _DTYPES.index('float64')
			for name in ('int32', 'uint32'):
				mine = codes == _DTYPES.index(name)
				wide |= mine & ((numpy.abs(self._file_stats['min'][ids]) > 2 ** 24) |
					(numpy.abs(self._file_stats['max'][ids]) > 2 ** 24))
			if wide.any():
				return _Conversion(dtype, narrow=True, cap=cast == 'round')
		return None

	def _plan(self, g, slots, tiles, starts, width, out, mode, accumulate, bins,
		most, stops=None, nan_mode=0, n_threads=1, read_bytes=None):
		"""The tasks that read group g's part of the windows: each a batch
		of up to `most` chunks and the (window, tile) pairs that fall in
		them, from the windows' tiles as `_window_tiles` gives them, as
		(tasks, whether a batch was cut inside a window of a binned read,
		which happens when a window is longer than a batch may grow). With
		`n_threads`, a batch holds fewer bytes when the group's chunks are
		few batches of _BATCH_BYTES, so that each thread gets several: a
		chromosome of dense float tracks was 13 batches, and 32 threads
		split them by their windows, each part inflating its chunks again.
		`read_bytes`, the bytes of every group's chunks of the read, sizes
		larger batches for a read of many small groups."""

		tile = self.tile
		kinds, sizes, raws, offsets, crcs = self._group_index(g)
		rows, local, unique, first, inverse, total = tiles
		if total == 0:
			return [], False

		chunk_kinds = kinds[unique]
		live = chunk_kinds != 0
		bounds = raws[unique].astype(numpy.int64) + 8
		# A binned read keeps its batches, which are not cut inside a window
		# while the window fits twice a batch: smaller batches would cut
		# long windows and cost a copy of the output per thread.
		cap = _BATCH_BYTES
		if n_threads > 1 and bins == 1:
			share = int(bounds.sum()) // (n_threads * _READ_BATCHES_PER_THREAD)
			if read_bytes is not None:
				# A batch costs the calling thread its dispatch whatever its
				# size, so a read of many small groups takes batches of the
				# whole read's share, up to _GROUP_BATCH_BYTES a thread, where
				# its groups' own would be smaller.
				share = max(share, min(read_bytes // (n_threads *
					_READ_BATCHES_PER_THREAD), n_threads * _GROUP_BATCH_BYTES))
			cap = max(int(bounds.max()), min(_BATCH_BYTES, share))
		if mode == 'csr':
			cap = max(int(bounds.max()), min(cap, _CSR_BATCH_BYTES))

		# Batches of chunks, cut where a batch would hold too many bytes
		# before compression or too many chunks; a binned read's batches
		# are not cut inside a window, whose bins would otherwise be summed
		# by two tasks at once, unless the window runs past twice a batch.
		tasks = []
		continues = _continuing_windows(rows, inverse, len(unique)) if bins > 1 \
			else numpy.zeros(0, dtype=bool)
		if len(unique) <= _PLAN_LOOP_CHUNKS:
			batches, cut_inside = _batch_cuts_loop(bounds, live, cap, most,
				continues, bins > 1)
		else:
			firsts, totals, cut_inside = _batch_cuts(bounds, live.astype(
				numpy.int64), int(cap), int(most), continues, bins > 1)
			batches = zip(firsts[:-1].tolist(), firsts[1:].tolist(), totals.tolist())
		batches = list(batches)

		# Every batch's arrays as slices of the group's, found at once: a
		# batch's live chunks, and its pairs' chunks among them, -1 for a
		# zero tile. Twenty numpy calls a batch took the calling thread a
		# third of a second for a single cell's 8,551 batches.
		live_before = numpy.concatenate([[0], numpy.cumsum(live)])
		chosen = unique[live]
		live_kinds = chunk_kinds[live]
		live_offsets = offsets[chosen]
		live_sizes = sizes[chosen].astype(numpy.int64)
		live_crcs = crcs[chosen]
		cuts = numpy.array([a for a, _, _ in batches] + [len(unique)],
			dtype=numpy.int64)
		edges = numpy.append(first[cuts[:-1]], total)
		base = numpy.zeros(total, dtype=numpy.int64)
		base[edges[0]:] = numpy.repeat(live_before[cuts[:-1]], numpy.diff(edges))
		pair_chunks = numpy.where(live[inverse], live_before[inverse] - base, -1)
		del base
		pair_bases = local * tile
		window_starts = starts[rows]
		window_stops = _empty_pairs if stops is None else stops[rows]
		few = int((slots >= 0).sum()) * _FEW_TRACKS < len(slots)
		for a, b, total_bytes in batches:
			p0, p1 = int(first[a]), int(first[b]) if b < len(unique) else total
			x, y = int(live_before[a]), int(live_before[b])
			tasks.append(_Task(self, g, slots, chosen[x:y], live_kinds[x:y],
				live_offsets[x:y], live_sizes[x:y], int(total_bytes), pair_chunks[
				p0:p1], pair_bases[p0:p1], window_starts[p0:p1], rows[p0:p1], out,
				width, mode, accumulate, bins, live_crcs[x:y], _empty_pairs if stops is
				None else window_stops[p0:p1], nan_mode, few=few))

		return tasks, bool(cut_inside)

	def _plan_tracks(self, channels, tids, starts, lengths, width, out, mode,
		accumulate, bins, n_jobs, stops=None, nan_mode=0):
		"""The tasks that read windows from a file in track order: each a
		batch of blocks and the (window, block, channel) pairs. Every track's
		windows are paired with its blocks at once, from one sorted key over
		every track's blocks, where a loop over the tracks and chromosomes
		took seconds for thousands of cells."""

		ids = numpy.array(list(channels), dtype=numpy.int64)
		indexes = [self._group_index(i) for i in ids.tolist()]
		counts = numpy.array([len(blocks) for blocks in indexes],
			dtype=numpy.int64)
		if counts.sum() == 0:
			return []
		blocks = _join_records(indexes)
		at = numpy.concatenate([[0], numpy.cumsum(counts)])
		owner = numpy.repeat(numpy.arange(len(ids)), counts)

		# A track's blocks lie in order of chromosome and position, so each
		# (track, chromosome) is a run of them, numbered in order, and a key
		# of that number and a position orders every block at once.
		n_chroms = len(self._lengths)
		runs = owner * n_chroms + blocks['chrom'].astype(numpy.int64)
		change = numpy.concatenate([[False], runs[1:] != runs[:-1]])
		heads = numpy.flatnonzero(change | (numpy.arange(len(runs)) == 0))
		number = numpy.cumsum(change)
		lasts = (number << 32) | blocks['last'].astype(numpy.int64)
		firsts = (number << 32) | blocks['first'].astype(numpy.int64)

		# Each run with the windows on its chromosome whose starts can reach
		# its blocks, in the windows' order, a slice of runs at a time, so that
		# reads or cells each in a short stretch hold only their own windows.
		if len(starts) == 0:
			return []
		every_end = numpy.minimum(starts + width if stops is None else stops,
			lengths)
		reach = int((every_end - starts).max())
		by_start = numpy.lexsort((starts, tids))
		by_chrom = numpy.argsort(tids, kind='stable')
		placed = tids[by_start] * (1 << 34) + starts[by_start]
		run_chroms = runs[heads] % n_chroms
		tails = numpy.append(heads[1:], len(runs)) - 1
		low = numpy.searchsorted(placed, run_chroms * (1 << 34) + numpy.maximum(
			blocks['first'][heads].astype(numpy.int64) - reach + 1, 0))
		high = numpy.searchsorted(placed, run_chroms * (1 << 34) + blocks['last'][
			tails].astype(numpy.int64), side='right')
		per_run = numpy.maximum(high - low, 0)
		whole = (low == numpy.searchsorted(placed, run_chroms * (1 << 34))) & (
			high == numpy.searchsorted(placed, (run_chroms + 1) * (1 << 34)))
		limits = numpy.cumsum(per_run)
		parts_rows, parts_blocks = [], []
		r0 = 0
		while r0 < len(heads):
			r1 = max(r0 + 1, int(numpy.searchsorted(limits, (limits[r0] - per_run[
				r0]) + _PLAN_PAIRS, side='right')))
			counts = per_run[r0:r1]
			total = int(counts.sum())
			r_at, r0 = r0, r1
			if total == 0:
				continue
			run_of = numpy.repeat(numpy.arange(r_at, r1), counts)
			place = numpy.repeat(low[r_at:r1], counts) + numpy.arange(total) - \
				numpy.repeat(numpy.cumsum(counts) - counts, counts)
			# A run that every window on its chromosome can reach takes them
			# in the windows' order, by_chrom's; the others are sorted to it.
			from_whole = numpy.repeat(whole[r_at:r1], counts)
			windows = numpy.where(from_whole, by_chrom[place], by_start[place])
			if not from_whole.all():
				part = numpy.flatnonzero(~from_whole)
				windows[part] = windows[part][numpy.lexsort((windows[part],
					run_of[part]))]
			lo = numpy.searchsorted(lasts, (run_of << 32) | starts[windows],
				side='left')
			hi = numpy.searchsorted(firsts, (run_of << 32) | every_end[windows],
				side='left')
			found = numpy.maximum(hi - lo, 0)
			total = int(found.sum())
			if total == 0:
				continue
			parts_rows.append(numpy.repeat(windows, found))
			parts_blocks.append(numpy.repeat(lo, found) + numpy.arange(total) -
				numpy.repeat(numpy.cumsum(found) - found, found))
		if not parts_rows:
			return []
		rows = numpy.concatenate(parts_rows)
		block_of = numpy.concatenate(parts_blocks)
		total = len(rows)
		track_of = ids[owner[block_of]]
		slots = numpy.array(list(channels.values()), dtype=numpy.int64)[owner[
			block_of]]

		# Each block once, batched by its uncompressed bytes, in order of
		# track id and block.
		keys = track_of * (1 << 40) + (block_of - at[owner[block_of]])
		unique, first, inverse = numpy.unique(keys, return_index=True,
			return_inverse=True)
		order = numpy.argsort(inverse, kind='stable')
		rows, slots, inverse = rows[order], slots[order], inverse[order]
		records = blocks[block_of[first]]
		bounds = records['raw'].astype(numpy.int64) + 8
		edges = numpy.concatenate([numpy.flatnonzero(numpy.diff(inverse,
			prepend=-1)), [len(inverse)]])

		cuts, totals, _ = _batch_cuts(bounds, numpy.ones(len(bounds),
			dtype=numpy.int64), int(_CSR_BLOCK_BYTES if mode == 'csr' else
			_BATCH_BYTES), int(_batch_chunks(len(unique), n_jobs)), numpy.zeros(0,
			dtype=numpy.bool_), False)
		tasks = []
		for a, b, total_bytes in zip(cuts[:-1].tolist(), cuts[1:].tolist(),
				totals.tolist()):
			p0, p1 = int(edges[a]), int(edges[b])
			tasks.append(_BlockTask(self, records[a:b], int(total_bytes),
				inverse[p0:p1] - a, slots[p0:p1], starts[rows[p0:p1]], rows[p0:p1],
				out, width, mode, accumulate, bins, _empty_pairs if stops is None
				else stops[rows[p0:p1]], nan_mode))

		return tasks

	def _plan_bands(self, groups, group_slots, tiles, tids, starts, bins,
		n_threads):
		"""The tasks of a position-order read with labels over several
		groups: its windows cut into bands of about equal counts in genome
		order, a task per band with every group's chunks that the band's
		windows touch. A band's windows are its own, so the bands' tasks run
		side by side where a group's tasks ran a group at a time."""

		rows, local, unique, first, inverse, total = tiles
		n = len(starts)
		place = self._tile_offsets[tids] * self.tile + starts
		rank = numpy.empty(n, dtype=numpy.int64)
		rank[numpy.argsort(place, kind='stable')] = numpy.arange(n)
		n_bands = max(1, min(n, n_threads * _READ_BATCHES_PER_THREAD))
		band = (rank * n_bands // max(n, 1))[rows]
		order = numpy.argsort(band, kind='stable')
		edges = numpy.searchsorted(band[order], numpy.arange(n_bands + 1))

		# Every group's index over the read's tiles, a row per group.
		index = [self._group_index(g) for g in groups]
		kinds, sizes, raws, offsets, crcs = (numpy.stack([parts[k][unique] for
			parts in index]) for k in range(5))
		n_tracks_of = numpy.array([len(self._groups[g]) for g in groups],
			dtype=numpy.int64)
		slots = numpy.concatenate(group_slots)
		slots_at = numpy.concatenate([[0], numpy.cumsum(n_tracks_of)])
		groups = numpy.asarray(groups, dtype=numpy.int64)

		tasks = []
		for b in range(n_bands):
			mine = order[edges[b]:edges[b + 1]]
			if len(mine) == 0:
				continue
			distinct, at = numpy.unique(inverse[mine], return_inverse=True)
			live = kinds[:, distinct] != 0
			# Each pair's chunk among its own group's in the band.
			number = numpy.cumsum(live, axis=1) - 1
			pair_chunks = numpy.ascontiguousarray(numpy.where(live[:, at], number[:,
				at], -1))
			chunk_at = numpy.concatenate([[0], numpy.cumsum(live.sum(axis=1))])
			bound = int((raws[:, distinct][live].astype(numpy.int64) + 8).sum())
			tasks.append(_BandTask(self, groups, numpy.broadcast_to(unique[
				distinct], live.shape)[live], kinds[:, distinct][live],
				offsets[:, distinct][live], sizes[:, distinct][live].astype(
				numpy.int64), crcs[:, distinct][live], bound, chunk_at, n_tracks_of,
				slots, slots_at, pair_chunks, numpy.ascontiguousarray(local[mine] *
				self.tile), numpy.ascontiguousarray(starts[rows[mine]]),
				numpy.ascontiguousarray(rows[mine]), bins))
		return tasks

	def _plan_paired(self, pairs, tids, starts, lengths, width, mode, bins,
		stops, nan_mode, n_jobs):
		"""The tasks of a position-order read in which window j reads track
		pairs[j] alone: each group's windows are those of its own tracks,
		planned as `_plan` plans a read, and each pair carries the slot of
		its window's track. Returns (tasks, threads, whether a batch was cut
		inside a window)."""

		groups = self._group_of[pairs]
		groups_read = numpy.unique(groups).tolist()
		by_group = numpy.argsort(groups, kind='stable')
		edges = numpy.searchsorted(groups[by_group], numpy.array(groups_read +
			[len(self._groups)]))
		planned = []
		for k, g in enumerate(groups_read):
			mine = by_group[edges[k]:edges[k + 1]]
			tiles = _window_tiles(self.tile, self._tile_offsets, tids[mine],
				starts[mine], lengths[mine], width, None if stops is None else
				stops[mine])
			planned.append((g, mine, (mine[tiles[0]],) + tiles[1:]))
		n_chunks = sum(len(tiles[2]) for _, _, tiles in planned)
		n_threads = self._threads(n_jobs, n_chunks)
		self._load_indexes(groups_read, n_jobs)
		if n_threads > _MIN_READ_THREADS:
			read_bytes = sum(int(self._group_index(g)[2][tiles[2]].sum()) for g, _,
				tiles in planned) + 8 * n_chunks
			n_threads = min(n_threads, max(_MIN_READ_THREADS, read_bytes //
				_THREAD_READ_BYTES))
		most = _batch_chunks(n_chunks, n_threads)
		tasks, cut_inside = [], False
		for g, mine, tiles in planned:
			slots = numpy.full(len(self._groups[g]), -1, dtype=numpy.int64)
			slots[self._slot_of[pairs[mine]]] = 0
			batch, cut = self._plan(g, slots, tiles, starts, width, None, mode,
				False, bins, most, stops, nan_mode, n_threads)
			for task in batch:
				task.pair_tracks = self._slot_of[pairs[task.pair_rows]]
			tasks.extend(batch)
			cut_inside |= cut
		if len(tasks) < n_threads:
			tasks, cut = _split_tasks(tasks, n_threads, bins > 1)
			cut_inside |= cut
		return tasks, n_threads, cut_inside

	def _plan_paired_tracks(self, pairs, tids, starts, lengths, width, mode,
		bins, n_jobs, stops, nan_mode):
		"""The tasks of a track-order read in which window j reads track
		pairs[j] alone into channel 0: every window is paired at once with
		the blocks of its own track that it overlaps, and the windows are
		batched whole, so that a window's blocks are summed in one task, in
		their order, and the tasks write disjoint rows."""

		ids = numpy.unique(pairs)
		self._load_indexes(ids.tolist(), n_jobs)
		indexes = [self._group_index(i) for i in ids.tolist()]
		counts = numpy.array([len(blocks) for blocks in indexes],
			dtype=numpy.int64)
		if counts.sum() == 0:
			return []
		blocks = _join_records(indexes)

		# A track's blocks lie in order of chromosome and position, so each
		# (track, chromosome) is a run of them, numbered in order, and a key
		# of that number and a position orders every block at once.
		runs = numpy.repeat(numpy.arange(len(ids)), counts) * len(self._lengths) + \
			blocks['chrom'].astype(numpy.int64)
		change = numpy.concatenate([[False], runs[1:] != runs[:-1]])
		heads = numpy.flatnonzero(change | (numpy.arange(len(runs)) == 0))
		number = numpy.cumsum(change)
		lasts = (number << 32) | blocks['last'].astype(numpy.int64)
		firsts = (number << 32) | blocks['first'].astype(numpy.int64)

		want = numpy.searchsorted(ids, pairs) * len(self._lengths) + tids
		run = numpy.minimum(numpy.searchsorted(runs[heads], want), len(heads) - 1)
		found = runs[heads][run] == want
		ends = numpy.minimum(starts + width if stops is None else stops, lengths)
		lo = numpy.searchsorted(lasts, (run << 32) | starts, side='left')
		hi = numpy.searchsorted(firsts, (run << 32) | ends, side='left')
		n_pairs = numpy.where(found & (ends > starts), numpy.maximum(hi - lo, 0),
			0)

		# The windows in order of track and start, each with its blocks.
		windows = numpy.flatnonzero(n_pairs)
		if len(windows) == 0:
			return []
		windows = windows[numpy.lexsort((starts[windows], want[windows]))]
		per_window = n_pairs[windows]
		total = int(per_window.sum())
		at = numpy.concatenate([[0], numpy.cumsum(per_window)])
		rows = numpy.repeat(windows, per_window)
		which = numpy.repeat(lo[windows], per_window) + numpy.arange(total) - \
			numpy.repeat(at[:-1], per_window)
		bounds = blocks['raw'].astype(numpy.int64) + 8
		firsts, _, _ = _batch_cuts(numpy.add.reduceat(bounds[which], at[:-1]),
			per_window, _BATCH_BYTES, _batch_chunks(total, n_jobs), numpy.zeros(0,
			dtype=numpy.bool_), False)

		tasks = []
		for a, b in zip(firsts[:-1].tolist(), firsts[1:].tolist()):
			p0, p1 = int(at[a]), int(at[b])
			unique, inverse = numpy.unique(which[p0:p1], return_inverse=True)
			tasks.append(_BlockTask(self, blocks[unique], int(bounds[unique].sum()),
				inverse, numpy.zeros(p1 - p0, dtype=numpy.int64), starts[rows[p0:p1]],
				rows[p0:p1], None, width, mode, False, bins, _empty_pairs if stops is
				None else stops[rows[p0:p1]], nan_mode))
		return tasks

	def _run(self, tasks, n_threads, summed=None, copies=False):
		"""Run the tasks on up to `n_threads` threads, the first on this
		thread when a kernel has not been compiled yet, so that each is
		compiled once before any thread starts.

		Tasks that sum into `summed`, the output of a read with labels or
		bins, run a group at a time when the tasks of one group write
		disjoint cells and those of two groups may not (labels, which sum
		tracks of several groups into one channel); binned tasks without
		labels write each track's own channel, so every group's tasks run
		at once, unless each group has one task and together they hold less
		than _POOL_BYTES, which run here, since waking the pool costs more
		than such a read. With `copies`, where a track's blocks are spread
		over the tasks in track order, or a bin straddles two tiles, each
		thread sums into its own copy, and the copies are added to `summed`
		at the end.
		"""

		if len(tasks) == 0:
			return

		# The first task runs alone only while a kernel this read calls is
		# not compiled yet; a kernel another kind of read uses does not
		# matter, or every read would start with a serial task.
		if isinstance(tasks[0], _BlockTask):
			kernels = (_csr_blocks if tasks[0].mode == 'csr' else _read_blocks,
				_check_blocks)
		elif isinstance(tasks[0], _BandTask):
			kernels = (_read_groups,)
		else:
			kernels = (_csr_tiles if tasks[0].mode == 'csr' else _list_tiles if
				tasks[0].mode == 'list' else _read_tiles,
				_check_chunks_few if tasks[0].few() else _check_chunks)
		if _fast_loader() is not None:
			kernels += (_load_chunks,)
		first = []
		if any(not _compiled(kernel) for kernel in kernels):
			first.append(tasks[0])

		rest = tasks[len(first):]
		fd = _open_read(self.path)
		pool = self._pool_for(n_threads) if n_threads > 1 and len(rest) > 1 \
			else None

		def run_all(tasks_):
			# The tasks in n_threads shares, so that a read on fewer threads
			# than the pool has takes no more than it asked for. A group's
			# tasks are cut to about equal bytes, and each share takes every
			# n-th; the tasks of several groups are not, and each share takes
			# the next task as it finishes one, so that they even out. Every
			# share ends before the file is closed, and a failure stops the
			# others taking more.
			if pool is None or len(tasks_) <= 1:
				for task in tasks_:
					task.run(fd)
				return

			shares = min(n_threads, len(tasks_))
			dealt = len({getattr(task, 'g', None) for task in tasks_}) == 1
			queue = iter(tasks_)
			lock = threading.Lock()
			failed = []

			def run_share(k):
				mine = iter(tasks_[k::shares])
				while not failed:
					if dealt:
						task = next(mine, None)
					else:
						with lock:
							task = next(queue, None)
					if task is None:
						return
					try:
						task.run(fd)
					except BaseException:
						failed.append(True)
						raise

			futures = [pool.submit(run_share, k) for k in range(shares)]
			try:
				wait(futures)
			except BaseException:
				failed.append(True)
				wait(futures)
				raise
			for future in futures:
				future.result()

		try:
			for task in first:
				task.run(fd)

			if summed is None or not copies:
				if summed is None or not rest or isinstance(rest[0], (_BlockTask,
						_BandTask)) or (not rest[0].accumulate and (len(rest) > len({
						task.g for task in rest}) or sum(task.bound for task in rest) >=
						_POOL_BYTES)):
					run_all(rest)
				else:
					a = 0
					while a < len(rest):
						b = a + 1
						while b < len(rest) and rest[b].g == rest[a].g:
							b += 1
						run_all(rest[a:b])
						a = b
			elif pool is None:
				for task in rest:
					task.run(fd)
			else:
				# Each thread adds its copy as it finishes, under a lock, so
				# the adds overlap the threads still reading.
				lock = threading.Lock()

				def run_share(k):
					buffer = numpy.zeros_like(summed)
					for task in rest[k::n_threads]:
						task.out = buffer
						task.run(fd)
					with lock:
						numpy.add(summed, buffer, out=summed)

				list(pool.map(run_share, range(n_threads)))
		finally:
			os.close(fd)


_empty_pairs = numpy.zeros(0, dtype=numpy.int64)
_NAN_MODES = {'propagate': 0, 'skip': 1, 'count': 2}


def _continuing_windows(rows, inverse, n_unique):
	"""For each distinct tile i of a read, whether a window has pairs on
	both tile i and tile i + 1, from the pairs' window rows and distinct
	tiles: a window's tiles are consecutive, so it spans every boundary
	from its first to its last."""

	if len(rows) == 0:
		return numpy.zeros(n_unique, dtype=numpy.bool_)
	n = int(rows.max()) + 1
	lo = numpy.full(n, n_unique, dtype=numpy.int64)
	hi = numpy.full(n, -1, dtype=numpy.int64)
	numpy.minimum.at(lo, rows, inverse)
	numpy.maximum.at(hi, rows, inverse)
	spans = lo < hi
	edges = numpy.zeros(n_unique + 1, dtype=numpy.int64)
	numpy.add.at(edges, lo[spans], 1)
	numpy.add.at(edges, hi[spans], -1)
	return numpy.cumsum(edges)[:n_unique] > 0


def _runs_offsets(runs, sizes, total, n, limit, room):
	"""Each of n tiles' offset in the file, whether a run covers it, and
	whether a chunk of nonzero size lies outside every run, from a group's
	runs of chunks, the chunks' sizes and their `total`, the same as laying
	the runs out one at a time; None when a run is out of order, lies past
	the file's `limit` or the last tile, overlaps another, or is not the sum
	of its chunks, or when the runs' own arrays would take more than `room`
	bytes. Short runs are laid out a batch at a time, in arrays of 24 bytes
	a tile and 48 a run that, with the runs', take at most `room` bytes."""

	if 24 * len(runs) > room:
		return None
	first, last = runs['first'], runs['last']
	offset, n_bytes = runs['offset'], runs['bytes']
	if not ((first <= last).all() and (last < n).all() and (offset <= limit).all()
			and (n_bytes <= limit - offset).all()):
		return None
	if len(runs) > 1:
		if (first[1:] >= first[:-1]).all():
			if (first[1:] <= last[:-1]).any():
				return None
		else:
			order = numpy.argsort(first, kind='stable')
			if (first[order[1:]] <= last[order[:-1]]).any():
				return None
			del order

	offsets = numpy.zeros(n, dtype=numpy.int64)
	covered = numpy.zeros(n, dtype=numpy.bool_)
	lengths = (last - first + 1).astype(numpy.int64)
	# Long runs are laid out a slice at a time, faster than gathering their
	# tiles, and with one array of their length.
	sliced = len(runs) == 0 or int(lengths.sum()) >= _SLICED_RUN_TILES * len(runs)
	cost = lengths * 24
	cost += 48
	numpy.cumsum(cost, out=cost)
	room -= 16 * len(runs)
	k = 0
	while k < len(runs):
		done = int(cost[k - 1]) if k else 0
		if sliced or int(cost[k]) - done > room:
			a, b, at = int(first[k]), int(last[k]) + 1, int(offset[k])
			chunk_sizes = sizes[a:b].astype(numpy.int64)
			run = offsets[a:b]
			numpy.cumsum(chunk_sizes, out=run)
			if int(run[-1]) != int(n_bytes[k]):
				return None
			run -= chunk_sizes
			run += at
			covered[a:b] = True
			k += 1
			continue
		stop = int(numpy.searchsorted(cost, done + room, 'right'))
		if not _lay_out_runs(first[k:stop].astype(numpy.int64), lengths[k:stop],
				offset[k:stop], n_bytes[k:stop], sizes, offsets, covered):
			return None
		k = stop
	# The runs do not overlap and each is the sum of its chunks, so the
	# chunks outside them are 0 exactly when the runs' bytes are the total,
	# which is below 2**64.
	return offsets, covered, (total - int(n_bytes.sum())) % (1 << 64) != 0


def _lay_out_runs(first, lengths, offset, n_bytes, sizes, offsets, covered):
	"""Lay these runs out at once by their tiles into offsets and covered;
	False when a run is not the sum of its chunks."""

	ends = numpy.cumsum(lengths)
	starts = ends - lengths
	tiles = numpy.repeat(first - starts, lengths)
	tiles += numpy.arange(len(tiles))
	chunk_sizes = sizes[tiles].astype(numpy.int64)
	before = numpy.cumsum(chunk_sizes)
	if (before[ends - 1] - before[starts] + chunk_sizes[starts] != n_bytes.astype(
			numpy.int64)).any():
		return False
	before -= chunk_sizes
	del chunk_sizes
	at = numpy.repeat(offset.astype(numpy.int64) - before[starts], lengths)
	at += before
	offsets[tiles] = at
	covered[tiles] = True
	return True


def _window_tiles(tile, tile_offsets, tids, starts, lengths, width, stops=None):
	"""The tiles the windows overlap, clipped to their chromosomes, as
	(window rows, tiles on the chromosome, distinct file tiles, where each
	distinct tile's pairs start, each pair's distinct tile, pairs), the
	pairs sorted by file tile. The windows are `width` wide, or end at
	`stops`."""

	stops = numpy.minimum(starts + width if stops is None else stops, lengths)
	k0 = starts // tile
	k1 = (stops - 1) // tile
	counts = numpy.maximum(k1 - k0 + 1, 0)
	counts[stops <= starts] = 0
	total = int(counts.sum())

	rows = numpy.repeat(numpy.arange(len(starts)), counts)
	local = numpy.repeat(k0, counts) + numpy.arange(total) - numpy.repeat(
		numpy.cumsum(counts) - counts, counts)
	gtiles = tile_offsets[tids[rows]] + local
	order = numpy.argsort(gtiles, kind='stable')
	rows, local, gtiles = rows[order], local[order], gtiles[order]
	unique, first = numpy.unique(gtiles, return_index=True)
	inverse = numpy.repeat(numpy.arange(len(unique)), numpy.diff(
		numpy.append(first, total)))
	return rows, local, unique, first, inverse, total


def _batch_chunks(n, n_jobs):
	"""The most chunks or blocks in one batch of a read of n of them on
	n_jobs threads: _BATCH_CHUNKS, or fewer so that a small read still has
	a batch for every thread, but at least _MIN_BATCH_CHUNKS. Smaller
	batches than that balanced the threads no better and cost each about
	25 microseconds of Python."""

	return min(_BATCH_CHUNKS, max(_MIN_BATCH_CHUNKS, -(-n // n_jobs)))


def _split_tasks(tasks, n_threads, by_window=False):
	"""Tasks of a read with fewer batches than threads, each with many
	pairs, cut into tasks of fewer pairs on the same chunks, so that the
	windows packed into a few tiles are copied on every thread; a binned
	read's are cut between windows. Returns (tasks, whether a cut fell
	inside a window)."""

	total = sum(len(task.pair_rows) for task in tasks)
	if total < _SPLIT_PAIRS:
		return tasks, False
	parts = -(-n_threads // len(tasks))
	out = []
	cut_inside = False
	for task in tasks:
		pieces, cut = task.split(parts, by_window)
		out.extend(pieces)
		cut_inside |= cut
	return out, cut_inside


def _batch_cuts_loop(bounds, live, cap, most, continues, binned):
	"""`_batch_cuts` in Python, for a group of a few chunks: a list of each
	batch's (first chunk, end, bytes), and whether a window was cut inside a
	batch."""

	batches, cut_inside, a = [], False, 0
	while a < len(bounds):
		total_bytes, n_live, b = 0, 0, a
		while b < len(bounds) and (b == a or (total_bytes + bounds[b] <= cap and
				n_live < most)):
			total_bytes += int(bounds[b])
			n_live += int(live[b])
			b += 1
		if binned:
			while b < len(bounds) and continues[b - 1]:
				if total_bytes + bounds[b] > 2 * cap or n_live >= 2 * most:
					cut_inside = True
					break
				total_bytes += int(bounds[b])
				n_live += int(live[b])
				b += 1
		batches.append((a, b, total_bytes))
		a = b
	return batches, cut_inside


def _inflate_exact(stream, n, error):
	"""The n bytes a zlib stream holds, or a ValueError."""

	try:
		inflater = zlib.decompressobj()
		raw = inflater.decompress(stream, n + 1)
	except zlib.error:
		raise ValueError(error + ": it is corrupt.") from None
	if len(raw) != n or not inflater.eof:
		raise ValueError(error + ": it is corrupt.")
	return raw


def _inflate_stream(stream, n, error, pad=0):
	"""`_inflate_exact` of a group's index, summary or zoom level, by
	libdeflate where it loads, which inflates about twice as fast, `pad`
	bytes into an array of its own; by zlib where it does not, or refuses
	the stream. libdeflate is called through ctypes rather than a kernel, so
	that a command that decodes no chunk, as `figwig merge` and `figwig
	info`, does not start numba for it."""

	inflate = _libdeflate_inflate()
	if inflate is not None and n > 0:
		alloc, decompress, free = inflate
		decompressor = alloc()
		if decompressor != 0:
			source = numpy.frombuffer(stream, dtype=numpy.uint8)
			buffer = numpy.empty(n + pad, dtype=numpy.uint8)[pad:]
			length = numpy.zeros(1, dtype=numpy.uintp)
			try:
				status = decompress(decompressor, source.ctypes.data, len(stream),
					buffer.ctypes.data, n, length.ctypes.data)
			finally:
				free(decompressor)
			if status == 0 and int(length[0]) == n:
				return buffer
	return _inflate_exact(stream, n, error)


def _fast_loader():
	"""(pread, alloc_decompressor, zlib_decompress, free_decompressor,
	crc32) for `_load_chunks`, from libc and libdeflate, or None where one
	does not load. The libraries are asked each time, and the one tuple
	of them is kept, since a kernel given the same tuple types it fast."""

	parts = (_libc_pread(), _libdeflate_inflate(), _libdeflate_crc32())
	if any(part is None for part in parts):
		return None
	if not _FAST_LOADER or _FAST_LOADER[0] != parts:
		pread, inflate, crc32 = parts
		_FAST_LOADER[:] = [parts, (pread, inflate[0], inflate[1], inflate[2], crc32)]
	return _FAST_LOADER[1]


_FAST_LOADER = []


def _load_batch(reader, fd, offsets, sizes, kinds, bound, crcs=None):
	"""A batch's chunks or blocks, read with one pread per run of adjacent
	ones and inflated into one buffer, as (data, positions, lengths); a
	chunk whose kind byte says it is stored as it is is copied. With the
	reader's `verify`, every chunk's bytes are checked against `crcs`."""

	# One kernel call without the GIL reads, checks and inflates the batch
	# where libc's pread and libdeflate load; the code below takes the
	# rest, and any batch the kernel gives up on, raising what it finds.
	fast = _fast_loader()
	if fast is not None:
		check = 2 if reader.verify and crcs is not None else 1 if crcs is not None \
			and reader._codec != _CODEC_NONE else 0
		sizes_in = numpy.ascontiguousarray(sizes, dtype=numpy.int64)
		n = len(sizes_in)
		raw = numpy.empty(int(sizes_in.sum()) + 8, dtype=numpy.uint8)
		buffer = numpy.empty(bound + 8 * n if reader._codec != _CODEC_NONE else 0,
			dtype=numpy.uint8)
		starts, positions, lengths = (numpy.empty(n, dtype=numpy.int64) for _ in
			range(3))
		used = _load_chunks(fast, fd, numpy.ascontiguousarray(offsets,
			dtype=numpy.int64), sizes_in, numpy.ascontiguousarray(kinds,
			dtype=numpy.uint8), _NO_PAIRS if crcs is None else
			numpy.ascontiguousarray(crcs, dtype=numpy.int64), check, raw, buffer,
			starts, positions, lengths)
		if used >= 0:
			if reader._codec == _CODEC_NONE:
				return raw, starts, sizes_in.copy()
			return buffer[:used], positions, lengths

	order = numpy.argsort(offsets, kind='stable')
	o, s = offsets[order], sizes[order]
	breaks = numpy.flatnonzero(o[1:] != o[:-1] + s[:-1]) + 1
	breaks = [0] + breaks.tolist() + [len(o)]

	ends = numpy.cumsum(s)
	starts = ends - s
	raw = numpy.empty(int(s.sum()) + 8, dtype=numpy.uint8)
	run_starts = starts[breaks[:-1]]
	run_ends = ends[numpy.asarray(breaks[1:], dtype=numpy.int64) - 1]
	run_offsets = o[breaks[:-1]].astype(numpy.int64)
	got = numpy.zeros(len(run_starts), dtype=numpy.int64)
	pread = _libc_pread()
	if pread is not None:
		# Without the GIL: the threads of a read would otherwise take turns
		# holding it through every pread.
		_pread_runs(pread, fd, raw, run_offsets, run_starts, run_ends, got)
	for k in range(len(run_starts)):
		position, end = int(run_starts[k]), int(run_ends[k])
		if got[k] != end - position:
			if _pread_into(fd, raw[position:end], int(run_offsets[k])) < end - \
					position:
				raise ValueError("{} ends inside a chunk; the file is truncated."
					.format(reader.path))

	# Back to the batch's own order.
	starts_in = numpy.empty_like(starts)
	starts_in[order] = starts
	sizes_in = sizes.astype(numpy.int64)

	stored = (kinds & _STORED) > 0
	if reader.verify and crcs is not None:
		found = _crcs(raw, numpy.concatenate([[0], ends]))
		found_in = numpy.empty_like(found)
		found_in[order] = found
		if (found_in != crcs.astype(numpy.int64)).any():
			raise ValueError("a chunk of {} does not match its checksum; the "
				"file is corrupt.".format(reader.path))
	elif crcs is not None and reader._codec != _CODEC_NONE and stored.any():
		# A chunk stored as it is inside a compressed file has no checksum
		# of its own, so its CRC is checked as a compressed chunk's
		# Adler-32 is on every read.
		view = memoryview(raw)
		for j in numpy.flatnonzero(stored[order]).tolist():
			if zlib.crc32(view[int(starts[j]):int(ends[j])]) != int(crcs[order[j]]):
				raise ValueError("a chunk of {} does not match its checksum; the "
					"file is corrupt.".format(reader.path))

	if reader._codec == _CODEC_NONE:
		return raw, starts_in, sizes_in

	# libdeflate inflates about twice as fast as zlib, when the deflate
	# package is installed; zlib's uncompress() is next, and the zlib module
	# takes any chunk neither handles, or every chunk when neither loads.
	positions = numpy.zeros(len(sizes), dtype=numpy.int64)
	lengths = numpy.zeros(len(sizes), dtype=numpy.int64)
	inflate = _libdeflate_inflate()
	uncompress = _zlib_uncompress()
	used = 0
	buffer = numpy.zeros(0, dtype=numpy.uint8)
	if inflate is not None:
		alloc, decompress, free = inflate
		decompressor = alloc()
		if decompressor == 0:
			raise MemoryError("libdeflate could not allocate a decompressor.")

		buffer = numpy.empty(bound + 8 * len(sizes), dtype=numpy.uint8)
		try:
			used = _inflate_chunks_libdeflate(decompress, decompressor, raw,
				starts_in, sizes_in, stored, buffer, positions, lengths,
				numpy.zeros(1, dtype=numpy.uintp))
		finally:
			free(decompressor)
	elif uncompress is not None:
		function, ulong = uncompress
		buffer = numpy.empty(bound + 8 * len(sizes), dtype=numpy.uint8)
		used = _inflate_chunks(function, raw, starts_in, sizes_in, stored, buffer,
			positions, lengths, numpy.zeros(1, dtype=ulong))
	else:
		positions[:] = -1

	parts = [buffer[:used]]
	position = used
	for k in numpy.flatnonzero(positions < 0).tolist():
		stream = raw[starts_in[k]:starts_in[k] + sizes_in[k]].tobytes()
		if stored[k]:
			block = stream
		else:
			# The stream's Adler-32 is only checked once the inflater reaches
			# its end, so a stream that stops short is as corrupt as one
			# that fails.
			try:
				inflater = zlib.decompressobj()
				block = inflater.decompress(stream, bound + 1)
				if not inflater.eof:
					block = b''
			except zlib.error:
				block = b''

		padded = block + bytes(-len(block) % 8)
		parts.append(numpy.frombuffer(padded, dtype=numpy.uint8))
		positions[k], lengths[k] = position, len(block)
		position += len(padded)

	data = parts[0] if len(parts) == 1 else numpy.concatenate(parts)
	return data, positions, lengths


class _Fold:
	"""A batch of tiles that a writer with a pool encoded from items: its
	pieces in tile order, each the statistics of tiles encoded on the
	calling thread or the future of a task of the pool, folded in when the
	call ends, and the entries in flight of a batch the pool encoded part
	of, to count as the calling thread's goes over it."""

	__slots__ = ('g', 'tid', 'tiles', 'keep_last', 'pieces', 'entries')

	def __init__(self, g, tid, tiles, keep_last):
		self.g, self.tid, self.tiles, self.keep_last = g, tid, tiles, keep_last
		self.pieces, self.entries = [], []


def _part_index(width):
	"""The type of a sparse read's rows, channels and offsets in a task's
	entries, before they are gathered into int64: int32 while an offset in
	a window fits it, which no read's rows or channels pass."""

	return numpy.int32 if width < 2 ** 31 else numpy.int64


_PLAIN = numpy.zeros(4, dtype=numpy.float64)


def _conversion_arrays(conversion, out, n_channels):
	"""The `conv`, `ends` and `counts` arrays the read kernels take: those
	of `conversion` and a row of counts per channel, or, without one, the
	mode that stores values as they are."""

	counts = numpy.zeros((max(1, n_channels), 3), dtype=numpy.int64)
	if conversion is None:
		return _PLAIN, numpy.zeros(2, dtype=out.dtype), counts
	return conversion.conv, conversion.ends, counts


class _Task:
	"""One batch of a position-order read: a group's live chunks and the
	(window, tile) pairs that fall in them, including pairs on zero tiles.
	`conversion` is how a plain read stores its values, and `counts` the
	bases it capped, rounded and found NaN per channel, once run."""

	conversion = None
	counts = None

	def __init__(self, reader, g, slots, gtiles, kinds, offsets, sizes, bound,
		pair_chunks, pair_bases, pair_starts, pair_rows, out, width, mode,
		accumulate, bins, crcs, pair_stops, nan_mode=0, pair_tracks=None, few=None):
		self.reader, self.g, self.slots = reader, g, slots
		self.gtiles, self.kinds, self.crcs = gtiles, kinds, crcs
		self.offsets, self.sizes, self.bound = offsets, sizes, bound
		self.pair_chunks = numpy.ascontiguousarray(pair_chunks, dtype=numpy.int64)
		self.pair_bases = numpy.ascontiguousarray(pair_bases, dtype=numpy.int64)
		self.pair_starts = numpy.ascontiguousarray(pair_starts, dtype=numpy.int64)
		self.pair_rows = numpy.ascontiguousarray(pair_rows, dtype=numpy.int64)
		self.pair_stops = numpy.ascontiguousarray(pair_stops, dtype=numpy.int64)
		self.out, self.width, self.mode = out, width, mode
		self.accumulate, self.bins, self.nan_mode = accumulate, bins, nan_mode
		self.pair_tracks = pair_tracks
		self.entries = None
		self._few = few

	def split(self, parts, by_window=False):
		"""This task as `parts` tasks over the same chunks, each with a
		share of the pairs; with `by_window` the shares are cut between
		windows where there are enough windows, since a binned read sums a
		window's pairs into one row. Returns (tasks, whether a cut fell
		inside a window)."""

		n = len(self.pair_rows)
		cuts = numpy.linspace(0, n, parts + 1).astype(numpy.int64)
		cut_inside = False
		if by_window:
			# The pairs lie in tile order, so a window that spans two tiles
			# has pairs apart; a cut is safe only at a tile boundary that no
			# window spans.
			# Consecutive pairs lie on one tile while their chunk and base
			# agree (two chromosomes' first tiles share a base).
			change = (numpy.diff(self.pair_chunks) != 0) | (numpy.diff(
				self.pair_bases) != 0)
			inverse = numpy.concatenate([[0], numpy.cumsum(change)])
			spans = _continuing_windows(self.pair_rows, inverse, int(inverse[-1])
				+ 1 if n else 0)
			firsts = numpy.flatnonzero(change) + 1
			safe = firsts[~spans[inverse[firsts] - 1]]
			if len(safe) + 1 >= parts:
				cuts[1:-1] = safe[numpy.minimum(numpy.searchsorted(safe,
					cuts[1:-1]), len(safe) - 1)]
				cuts = numpy.unique(cuts)
			else:
				cut_inside = parts > 1
		out = []
		for a, b in zip(cuts[:-1], cuts[1:]):
			if b > a:
				out.append(_Task(self.reader, self.g, self.slots, self.gtiles,
					self.kinds, self.offsets, self.sizes, self.bound,
					self.pair_chunks[a:b], self.pair_bases[a:b], self.pair_starts[a:b],
					self.pair_rows[a:b], self.out, self.width, self.mode,
					self.accumulate, self.bins, self.crcs, self.pair_stops[a:b] if
					len(self.pair_stops) else self.pair_stops, self.nan_mode, None if
					self.pair_tracks is None else self.pair_tracks[a:b], few=self._few))
		return out, cut_inside

	def few(self):
		"""Whether this task reads fewer than one in _FEW_TRACKS of the
		group's tracks."""

		if self._few is None:
			self._few = int((self.slots >= 0).sum()) * _FEW_TRACKS < len(self.slots)
		return self._few

	def run(self, fd):
		reader = self.reader
		n = len(self.gtiles)
		pair_chunks = self.pair_chunks
		if n > 0:
			data, positions, lengths = _load_batch(reader, fd, self.offsets,
				self.sizes, self.kinds, self.bound, self.crcs)
			failed = numpy.zeros(n, dtype=numpy.int64)
			# A read of few of the group's tracks checks only theirs, and
			# passes over the chunks that hold none of their bases as tiles
			# of zeros, which they read as.
			if self.few():
				if self.pair_tracks is None:
					pair_chunks = numpy.empty_like(self.pair_chunks)
				bad = _check_chunks_few(reader.tile, data, positions, lengths,
					self.kinds, len(self.slots), self.slots, failed, self.pair_chunks,
					pair_chunks if self.pair_tracks is None else _NO_PAIRS)
			else:
				bad = _check_chunks(reader.tile, data, positions, lengths, self.kinds,
					len(self.slots), self.slots, failed)
			if bad > 0:
				k = int(numpy.argmax(failed))
				raise ValueError("a chunk of {} cannot be read: tile {} of the "
					"group of {!r} is corrupt, or the file is truncated.".format(
					reader.path, int(self.gtiles[k]), reader._file_tracks[reader._groups[
					self.g][0]]['name']))
		else:
			data = numpy.zeros(8, dtype=numpy.uint8)
			positions = numpy.zeros(0, dtype=numpy.int64)

		if self.mode == 'csr':
			self.entries = self.store.fill(_csr_tiles, (reader.tile, data,
				positions, self.kinds, len(self.slots), self.slots, pair_chunks,
				self.pair_bases, self.pair_starts, self.width), len(pair_chunks))
			return

		if self.mode == 'list':
			# The count takes empty arrays of the entries' type, so that both
			# calls are one compile.
			index = _part_index(self.width)
			empty = numpy.zeros(0, dtype=index)
			count = _list_tiles(reader.tile, data, positions, self.kinds, len(
				self.slots), self.slots, pair_chunks, self.pair_bases,
				self.pair_starts, self.pair_rows, self.width, False, empty, empty,
				empty, numpy.zeros(0, dtype=numpy.float64))
			rows = numpy.empty(count, dtype=index)
			channels = numpy.empty(count, dtype=index)
			offsets = numpy.empty(count, dtype=index)
			values = numpy.empty(count, dtype=numpy.float64)
			_list_tiles(reader.tile, data, positions, self.kinds, len(self.slots),
				self.slots, pair_chunks, self.pair_bases, self.pair_starts,
				self.pair_rows, self.width, True, rows, channels, offsets, values)
			self.entries = (rows, channels, offsets, values)
			return

		# A scratch tile for chunks that many windows fall on, when it fits
		# _SCRATCH_BYTES; a read of more channels than that decodes each
		# pair on its own. It is float64 for sums, and of the output's type
		# for a plain read, whose values the output holds exactly, so that
		# the kernels decode into one type of array.
		# A read that stores its values as a conversion says decodes them
		# into a float64 scratch tile as they are, and stores each window's
		# bases from there.
		n_channels = self.out.shape[1]
		conversion = self.conversion
		kind = numpy.float64 if self.accumulate or self.bins > 1 or \
			conversion is not None else self.out.dtype
		scratch = numpy.zeros((0, 0), dtype=kind)
		if n_channels * reader.tile * 8 <= _SCRATCH_BYTES:
			scratch = numpy.empty((n_channels, reader.tile), dtype=kind)

		conv, ends, counts = _conversion_arrays(conversion, self.out, n_channels)
		self.counts = counts if conversion is not None else None
		args = (reader.tile, data, positions, self.kinds, len(self.slots),
			self.slots, pair_chunks, self.pair_bases, self.pair_starts,
			self.pair_rows, self.out, self.accumulate, scratch, self.bins,
			self.pair_stops, self.nan_mode, conv, ends, counts)
		if self.pair_tracks is None:
			_read_tiles(*args)
		else:
			_read_tiles(*args, self.pair_tracks)


class _BandTask:
	"""One band of a position-order read with labels over several groups:
	the windows of a stretch of the genome and every group's chunks they
	touch, added into the output a group after another by one kernel call.
	A window lies in one band, so the bands write their own rows and run
	side by side."""

	def __init__(self, reader, groups, gtiles, kinds, offsets, sizes, crcs,
		bound, chunk_at, n_tracks_of, slots, slots_at, pair_chunks, pair_bases,
		pair_starts, pair_rows, bins):
		self.reader, self.groups, self.gtiles = reader, groups, gtiles
		self.kinds, self.offsets, self.sizes, self.crcs = kinds, offsets, sizes, crcs
		self.bound, self.chunk_at, self.n_tracks_of = bound, chunk_at, n_tracks_of
		self.slots, self.slots_at, self.pair_chunks = slots, slots_at, pair_chunks
		self.pair_bases, self.pair_starts = pair_bases, pair_starts
		self.pair_rows, self.bins = pair_rows, bins
		self.out, self.mode, self.accumulate = None, 'sum', True
		self.entries = None

	def run(self, fd):
		reader = self.reader
		if len(self.kinds) > 0:
			data, positions, lengths = _load_batch(reader, fd, self.offsets,
				self.sizes, self.kinds, self.bound, self.crcs)
		else:
			data = numpy.zeros(8, dtype=numpy.uint8)
			positions = lengths = numpy.zeros(0, dtype=numpy.int64)
		n_channels = self.out.shape[1]
		scratch = numpy.zeros((0, 0), dtype=numpy.float64)
		if n_channels * reader.tile * 8 <= _SCRATCH_BYTES:
			scratch = numpy.empty((n_channels, reader.tile), dtype=numpy.float64)
		failed = numpy.zeros(len(self.kinds), dtype=numpy.int64)
		j = _read_groups(reader.tile, data, positions, lengths, self.kinds,
			self.chunk_at, self.n_tracks_of, self.slots, self.slots_at,
			self.pair_chunks, self.pair_bases, self.pair_starts, self.pair_rows,
			self.out, scratch, self.bins, failed)
		if j >= 0:
			k = int(numpy.argmax(failed))
			raise ValueError("a chunk of {} cannot be read: tile {} of the "
				"group of {!r} is corrupt, or the file is truncated.".format(
				reader.path, int(self.gtiles[k]), reader._file_tracks[reader._groups[
				self.groups[j]][0]]['name']))


class _BlockTask:
	"""One batch of a track-order read: blocks of some tracks and the
	(window, block, channel) pairs that may fall in them. `conversion` and
	`counts` are as for `_Task`."""

	conversion = None
	counts = None

	def __init__(self, reader, records, bound, pair_blocks, pair_slots,
		pair_starts, pair_rows, out, width, mode, accumulate, bins, pair_stops,
		nan_mode=0):
		self.reader, self.records, self.bound = reader, records, bound
		self.pair_blocks = numpy.ascontiguousarray(pair_blocks, dtype=numpy.int64)
		self.pair_slots = numpy.ascontiguousarray(pair_slots, dtype=numpy.int64)
		self.pair_starts = numpy.ascontiguousarray(pair_starts, dtype=numpy.int64)
		self.pair_rows = numpy.ascontiguousarray(pair_rows, dtype=numpy.int64)
		self.pair_stops = numpy.ascontiguousarray(pair_stops, dtype=numpy.int64)
		self.out, self.width, self.mode = out, width, mode
		self.accumulate, self.bins, self.nan_mode = accumulate, bins, nan_mode
		self.entries = None

	def run(self, fd):
		reader = self.reader
		records = self.records
		kinds = records['kind'].astype(numpy.uint8)
		data, positions, lengths = _load_batch(reader, fd, records['offset']
			.astype(numpy.int64), records['size'].astype(numpy.int64), kinds,
			self.bound, records['crc'])
		n_entries = records['n'].astype(numpy.int64)
		failed = numpy.zeros(len(records), dtype=numpy.int64)
		if _check_blocks(data, positions, lengths, kinds, n_entries, records[
				'first'].astype(numpy.int64), records['last'].astype(numpy.int64),
				failed) > 0:
			raise ValueError("a block of {} cannot be read: it is corrupt, or the "
				"file is truncated.".format(reader.path))

		if self.mode == 'csr':
			self.entries = self.store.fill(_csr_blocks, (data, positions, kinds,
				n_entries, self.pair_blocks, self.pair_slots, self.pair_starts,
				self.width), len(self.pair_blocks))
			return

		empty = numpy.zeros(0, dtype=numpy.int64)
		out = self.out if self.out is not None else numpy.zeros((1, 1, 1),
			dtype=numpy.float32)
		conv, ends, counts = _conversion_arrays(self.conversion, out, out.shape[1])
		self.counts = counts if self.conversion is not None else None
		# A binned read sums through a float64 row; the others take an empty
		# one of the output's type, so that the kernels decode into one type
		# of array.
		scratch = numpy.zeros(self.width, dtype=numpy.float64) if self.bins > 1 \
			else numpy.zeros(0, dtype=out.dtype)
		if self.mode == 'list':
			# The count takes empty arrays of the entries' type, so that both
			# calls are one compile.
			index = _part_index(self.width)
			listed = numpy.zeros(0, dtype=index)
			count = _read_blocks(data, positions, kinds, n_entries, self.pair_blocks,
				self.pair_slots, self.pair_starts, self.pair_rows, self.width, out,
				False, True, False, listed, listed, listed, numpy.zeros(0,
				dtype=numpy.float64), scratch, 1, empty, 0, conv, ends, counts)
			rows = numpy.empty(count, dtype=index)
			channels = numpy.empty(count, dtype=index)
			offsets = numpy.empty(count, dtype=index)
			values = numpy.empty(count, dtype=numpy.float64)
			_read_blocks(data, positions, kinds, n_entries, self.pair_blocks,
				self.pair_slots, self.pair_starts, self.pair_rows, self.width, out,
				False, True, True, rows, channels, offsets, values, scratch, 1, empty,
				0, conv, ends, counts)
			self.entries = (rows, channels, offsets, values)
			return

		_read_blocks(data, positions, kinds, n_entries, self.pair_blocks,
			self.pair_slots, self.pair_starts, self.pair_rows, self.width, out,
			self.accumulate, False, False, empty, empty, empty, numpy.zeros(0,
			dtype=numpy.float64), scratch, self.bins, self.pair_stops, self.nan_mode,
			conv, ends, counts)


def is_figwig(path: str | os.PathLike) -> bool:
	"""Whether a path is a figwig file, by the magic number that starts its
	header.

	This reads only the first four bytes, so it is cheap enough to tell a
	figwig file from a bigWig or another file before choosing a reader. It
	does not check the rest of the file: `FigWigReader` still raises on a
	file that starts like a figwig file but is damaged, truncated or of a
	later version.


	Parameters
	----------
	path: str or os.PathLike
		The path to check.


	Returns
	-------
	is_figwig: bool
		True when `path` is a regular file that starts with the figwig magic
		number, and False otherwise, including when nothing is at `path` or it
		is a directory.
	"""

	path = os.fspath(path)
	if not os.path.isfile(path):
		return False

	with open(path, 'rb') as handle:
		magic = handle.read(4)
	return len(magic) == 4 and int.from_bytes(magic, 'little') == _FIGWIG_MAGIC


def read_figwig(figwig: str | os.PathLike | FigWigReader, chroms: str |
	list[str] | numpy.ndarray, starts: list[int] | numpy.ndarray, width: int,
	*, tracks: str | int | list | None = None, out: numpy.ndarray | None = None,
	dtype=None, n_jobs: int = 8, sparse: bool | str = False, labels: list |
	numpy.ndarray | None = None, bins: int | None = None, nan: str =
	'propagate', device: str | int | None = None, channels: str | None = None,
	items: str | None = None, absent: str = 'raise', cast: str = 'raise',
	return_counts: bool = False) -> (numpy.ndarray | SparseWindows |
	scipy.sparse.csr_array | tuple):
	"""Read the per-base values of many windows of one width from a figwig
	file.

	This reads the windows as `FigWigReader.read` does, from a path or an
	open reader, into an array of shape (n, tracks, width), or (n, width)
	when `tracks` is one name or index, or as entries with `sparse=True`, or
	summed per label with `labels`, or per bin with `bins`. A path is opened
	on every call; to read the same file more than once, as a data loader
	does, open it with `FigWigReader` and pass that, which keeps its index.


	Parameters
	----------
	figwig: str, os.PathLike, or FigWigReader
		The figwig file, as a path or an open reader.

	chroms: str, list of str, or numpy.ndarray of str
		The chromosome of each window, or one name for every window.

	starts: list of int or numpy.ndarray of int, shape=(n,)
		The start of each window, inclusive and base-0.

	width: int
		The length of every window, in bases.

	tracks: str, int, list of str or int, or None, optional
		The tracks to read; see `FigWigReader.read`. Default is None.

	out: numpy.ndarray or None, optional
		An array to write the values into; see `FigWigReader.read`. Default
		is None.

	dtype: numpy dtype or None, optional
		The type of the output; see `FigWigReader.read`. Default is None.

	n_jobs: int, optional
		The most threads to use, or -1 for one per CPU. Default is 8.

	sparse: bool or str, optional
		Whether to return the nonzero bases as entries, or with 'csr' as a
		scipy CSR matrix; see
		`FigWigReader.read`. Default is False.

	labels: list or numpy.ndarray of int, or None, optional
		One label per track read, to sum tracks per label; see
		`FigWigReader.read`. Default is None.

	bins: int or None, optional
		The bases per bin to sum each window over; see `FigWigReader.read`.
		Default is None.

	nan: str, optional
		What a NaN base does to a binned sum; see `FigWigReader.read`.
		Default is 'propagate'.

	device: str, int or None, optional
		A GPU to land the output on, as a cupy array; see
		`FigWigReader.read`. Default is None.

	channels, items: str or None, optional
		The attributes that arrange the tracks by item and channel into
		(n, items, channels, width); see `FigWigReader.read`. Default is
		None.

	absent: str, optional
		'raise' or 'zero', what a window on a chromosome the file does not
		have gives; see `FigWigReader.read`. Default is 'raise'.

	cast: str, optional
		What a value `dtype` does not hold does, 'raise' or 'round'; see
		`FigWigReader.read`. Default is 'raise'.

	return_counts: bool, optional
		Whether to return the bases capped and the bases rounded; see
		`FigWigReader.read`. Default is False.

	Returns
	-------
	out: numpy.ndarray, cupy.ndarray, SparseWindows or scipy.sparse.csr_array
		The value of every base of every window in every track, or the
		entries, as `SparseWindows` or with `sparse='csr'` a matrix, or the
		sums per label or bin.

	n_capped: int
		The bases capped, given with `return_counts=True`.

	n_rounded: int
		The bases rounded, given with `return_counts=True`.
	"""

	if not isinstance(figwig, (str, os.PathLike, FigWigReader)):
		raise TypeError("figwig must be a path or a FigWigReader, not {}.".format(
			type(figwig).__name__))

	reader = figwig if isinstance(figwig, FigWigReader) else FigWigReader(figwig)
	return reader.read(chroms, starts, width, tracks=tracks, out=out,
		dtype=dtype, n_jobs=n_jobs, sparse=sparse, labels=labels, bins=bins,
		nan=nan, device=device, channels=channels, items=items, absent=absent,
		cast=cast, return_counts=return_counts)


def write_figwig(path: str | os.PathLike, chrom_sizes: dict | list,
	tracks: list, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
	numpy.ndarray, values, ends: list[int] | numpy.ndarray | None = None,
	genome: str | None = None, attributes: dict | None = None,
	tile: int = _DEFAULT_TILE, groups: int | list = _DEFAULT_GROUPS,
	level: int | None = None, engine: str = 'auto', n_jobs: int = 8,
	order: str = 'positions', zooms: int = 0, summary_index: bool = False):
	"""Write the values of windows, or of intervals, for every track to one
	figwig file.

	This writes the windows or intervals as `FigWigWriter.write` does, in
	one call, from values of shape (n, len(tracks), width), or (n,
	len(tracks)) with `ends`. That is the (batch, channels, length) layout
	that `read_figwig` gives and that sequence models predict, so that

		write_figwig(path, chrom_sizes, tracks, chroms, starts, y)

	writes back what `read_figwig(path, chroms, starts, width)` read, or a
	model's predictions for the same windows. If writing fails part way, the
	path holds what it held before.


	Parameters
	----------
	path: str or os.PathLike
		The file to write.

	chrom_sizes: dict or list of (str, int)
		The chromosomes and their lengths; see `FigWigWriter`.

	tracks: list of str or of dict
		The tracks, one per channel of `values`; see `FigWigWriter`.

	chroms: str, list of str, or numpy.ndarray of str
		The chromosome of each window or interval, or one name for all.

	starts: list of int or numpy.ndarray of int, shape=(n,)
		The start of each window or interval.

	values: array-like of numbers
		The value of every base of each window in each track, of shape (n,
		len(tracks), width); or with `ends`, the value of each interval in
		each track, of shape (n, len(tracks)).

	ends: list of int or numpy.ndarray of int, shape=(n,), or None, optional
		The end of each interval. If None, the items are windows. Default is
		None.

	genome: str or None, optional
		The reference genome, as a name or URL; see `FigWigWriter`. Default
		is None.

	attributes: dict or None, optional
		Attributes of the file; see `FigWigWriter`. Default is None.

	tile: int, optional
		The bases per tile; see `FigWigWriter`. Default is 16384.

	groups: int or list of lists of str, optional
		The tracks stored together; see `FigWigWriter`. Default is 8.

	level: int or None, optional
		The compression level; see `FigWigWriter`. Default is None.

	engine: str, optional
		What compresses the chunks; see `FigWigWriter`. Default is 'auto'.

	n_jobs: int, optional
		The most threads that compress chunks at once, besides the calling
		thread, or -1 for one per CPU. Default is 8.

	order: str, optional
		'positions' or 'tracks'; see `FigWigWriter`. Default is 'positions'.

	zooms: int, optional
		The number of zoom levels to keep beside the tile sums; see
		`FigWigWriter`. Default is 0.

	summary_index: bool, optional
		Write the regional summary index; see `FigWigWriter`.
		Default is False.
	"""

	with FigWigWriter(path, chrom_sizes, tracks, genome=genome,
			attributes=attributes, tile=tile, groups=groups, level=level,
			engine=engine, n_jobs=n_jobs, order=order, zooms=zooms,
			summary_index=summary_index) as writer:
		writer.write(chroms, starts, values, ends=ends)
