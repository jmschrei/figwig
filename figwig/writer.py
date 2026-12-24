# writer.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

from __future__ import annotations

import contextlib
import errno
import functools
import os
import sys
import tempfile
import warnings
import zlib

from typing import NamedTuple
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait

import numpy

from ._kernels import _check_sorted_intervals
from ._kernels import _check_sorted_windows
from ._kernels import _copy_kept
from ._kernels import _decode_items
from ._kernels import _deflate_blocks_libdeflate
from ._kernels import _deflate_blocks_zlib
from ._kernels import _FLOAT32_MAX
from ._kernels import _encode_blocks
from ._kernels import _inflate_blocks
from ._kernels import _libdeflate
from ._kernels import _pread
from ._kernels import _update_summary_blocks
from ._kernels import _window_items
from ._kernels import _zlib_compress
from ._kernels import _zlib_uncompress
from ._kernels import _zoom_records
from .bigwig import _BIGWIG_MAGIC
from .bigwig import _CHROM_TREE_MAGIC
from .bigwig import _ForkLock
from .bigwig import _INDEX_MAGIC
from .bigwig import _check_missing
from .bigwig import _check_n_jobs
from .bigwig import _chrom_codes


# The layout of a file is libBigWig's (pyBigWig's writer): a data block is at
# most 32768 bytes before compression, a 24-byte section header and as many
# items as fit, which is 2728 bedGraph, 4092 varStep or 8185 fixedStep items.
_BUF_SIZE = 32768
_BEDGRAPH, _VARSTEP, _FIXEDSTEP = 1, 2, 3
_BLOCK_ITEMS = {_BEDGRAPH: 2728, _VARSTEP: 4092, _FIXEDSTEP: 8185}
_ITEM_WORDS = {_BEDGRAPH: 3, _VARSTEP: 2, _FIXEDSTEP: 1}
_KIND_WORDS = numpy.array([0, 3, 2, 1], dtype=numpy.int64)

# An index node has at most 64 children, and a zoom block 1023 records.
_RTREE_BLOCK_SIZE = 64
_ZOOM_BLOCK_RECORDS = 1023

# Items are laid out and compressed in batches of about this many, so that
# many small chromosomes cost a few numpy calls, and a long one does not
# have to be held twice in memory.
_BATCH_ITEMS = 1 << 20

# Threaded writers keep a second batch in flight, so they take smaller batches,
# bounding the input they hold while leaving the next tasks enough work.
_THREADED_BATCH_ITEMS = 3 << 18

# The most batches being compressed at once, so that the pool has the next
# batch to work on while this thread writes the last and takes another.
_IN_FLIGHT = 2

# Each window, or each segment of this many bases of a wider one, is written
# as whichever section type is smallest, and a wider window is converted a
# piece of whole segments at a time. Segments do not depend on the batch
# size, so neither does the file.
_SEGMENT_BASES = 1 << 16

# The bytes a data block takes besides its items, for choosing a segment's
# section type: its 24-byte section header, its 32-byte index entry, and
# about 8 of zlib's own.
_BLOCK_BYTES = 64

# What starting a run of fixedStep bases is charged, more than the block's
# bytes: windows with a few percent of their bases missing would otherwise be
# cut into a block every few dozen bases, each one planned, compressed and
# inflated on its own, for no smaller a file.
_RUN_BYTES = 3 * _BLOCK_BYTES

# The data blocks read back in one task to build the zoom levels, as full
# blocks' bytes, so that a task of short blocks holds more of them; the most
# of these chunks read past the one the slowest level is on, and the zoom
# blocks compressed in one task.
_ZOOM_CHUNK_BLOCKS = 64
_ZOOM_READ_AHEAD = 8
_ZOOM_COMPRESS_BLOCKS = 64

# The records the record kernel writes before it stops, into one buffer that
# each zoom level reuses; the records made are copied out of it.
_ZOOM_SCRATCH_RECORDS = 1 << 16

_DBL_MAX = sys.float_info.max
_DBL_MIN = sys.float_info.min

# The bytes a segment of windows takes as each section type: a fixedStep
# base, and the block each run of them starts; a varStep base; and a
# bedGraph stretch. An item's share of its block's bytes is included.
_COSTS = numpy.array([
	4 * _ITEM_WORDS[_FIXEDSTEP] + _BLOCK_BYTES / _BLOCK_ITEMS[_FIXEDSTEP],
	_RUN_BYTES,
	4 * _ITEM_WORDS[_VARSTEP] + _BLOCK_BYTES / _BLOCK_ITEMS[_VARSTEP],
	4 * _ITEM_WORDS[_BEDGRAPH] + _BLOCK_BYTES / _BLOCK_ITEMS[_BEDGRAPH]])

_ENGINES = ('auto', 'zlib', 'libdeflate', 'isal')
_LEVELS = {'zlib': (0, 9), 'libdeflate': (0, 12), 'isal': (0, 3)}

_LEAF_ITEM = numpy.dtype([('start_tid', '<u4'), ('start', '<u4'),
	('end_tid', '<u4'), ('end', '<u4'), ('offset', '<u8'), ('size', '<u8')])

_HEADER = numpy.dtype([('magic', '<u4'), ('version', '<u2'),
	('zoom_levels', '<u2'), ('chrom_tree', '<u8'), ('data', '<u8'),
	('index', '<u8'), ('field_count', '<u2'), ('defined_field_count', '<u2'),
	('autosql', '<u8'), ('summary', '<u8'), ('buf_size', '<u4'),
	('extension', '<u8')])


def _check_chrom_sizes(chrom_sizes):
	"""The `chrom_sizes` argument as a list of (name, length) pairs, in
	order."""

	if isinstance(chrom_sizes, dict):
		pairs = list(chrom_sizes.items())
	else:
		try:
			pairs = [tuple(pair) for pair in chrom_sizes]
		except TypeError:
			raise TypeError("chrom_sizes must be a dict of chromosome lengths, or "
				"a list of (name, length) pairs.")

	if len(pairs) == 0:
		raise ValueError("chrom_sizes must name at least one chromosome.")
	if len(pairs) > 1073676289:
		raise ValueError("a bigWig can hold at most 1,073,676,289 chromosomes.")

	names = set()
	for pair in pairs:
		if len(pair) != 2:
			raise ValueError("each chromosome must be a (name, length) pair, not "
				"{!r}.".format(pair))

		name, length = pair
		if not isinstance(name, str):
			raise TypeError("chromosome names must be strings, not {}.".format(
				type(name).__name__))
		if len(name) == 0 or '\x00' in name:
			raise ValueError("chromosome names must be non-empty and contain no "
				"null characters: {!r}.".format(name))
		if name in names:
			raise ValueError("chromosome {!r} is named twice.".format(name))
		if isinstance(length, bool) or not isinstance(length, (int,
				numpy.integer)):
			raise TypeError("the length of chromosome {!r} must be an integer, "
				"not {}.".format(name, type(length).__name__))
		if not 1 <= length <= 0xFFFFFFFF:
			raise ValueError("the length of chromosome {!r} must be from 1 to "
				"2**32 - 1, not {}.".format(name, length))

		names.add(name)

	return [(name, int(length)) for name, length in pairs]


def _check_engine(engine, level):
	"""The compression engine `engine` resolves to, with `level` checked."""

	if engine not in _ENGINES:
		raise ValueError("engine must be one of {}, not {!r}.".format(
			', '.join(map(repr, _ENGINES)), engine))

	if engine == 'auto':
		engine = 'libdeflate' if _libdeflate() is not None else 'zlib'
	elif engine == 'libdeflate' and _libdeflate() is None:
		try:
			import deflate  # noqa: F401
		except ImportError:
			raise ValueError("engine='libdeflate' needs the deflate package: "
				"pip install deflate.")

		raise ValueError("engine='libdeflate' needs libdeflate's functions, "
			"which could not be loaded from the deflate package here, as on "
			"Windows; use engine='zlib'.")
	elif engine == 'isal':
		try:
			import isal.isal_zlib  # noqa: F401
		except ImportError:
			raise ValueError("engine='isal' needs the isal package: pip install "
				"isal.")

	low, high = _LEVELS[engine]
	if isinstance(level, bool) or not isinstance(level, (int, numpy.integer)):
		raise TypeError("level must be an integer.")
	if not low <= level <= high:
		raise ValueError("level must be from {} to {} with engine {!r}, not "
			"{}.".format(low, high, engine, level))

	return engine, int(level)


def _compress_blocks(engine, level, data, bounds):
	"""Compress the blocks data[bounds[k]:bounds[k + 1]] one after another.

	Returns (out, sizes): the blocks' zlib streams are back to back in
	out[:sizes.sum()], and sizes[k] is the length of block k's. zlib and
	libdeflate are called from numba without the GIL, so that several threads
	can compress at once; ISA-L through its Python module, which also lets
	other threads run while it compresses.
	"""

	n = len(bounds) - 1
	sizes = numpy.zeros(n, dtype=numpy.int64)
	view = memoryview(data)

	zlib_compress = _zlib_compress() if engine == 'zlib' else None
	if engine == 'isal' or (engine == 'zlib' and zlib_compress is None):
		if engine == 'isal':
			from isal.isal_zlib import compress
		else:
			compress = zlib.compress

		streams = [compress(view[bounds[k]:bounds[k + 1]], level) for k in
			range(n)]
		sizes[:] = [len(stream) for stream in streams]
		return numpy.frombuffer(b''.join(streams), dtype=numpy.uint8), sizes

	# A bound on the zlib stream of every block, with room to spare: zlib's
	# compressBound() is n + n/4096 + n/16384 + 13 for n bytes, and
	# libdeflate's is smaller still.
	out = numpy.empty(int(bounds[-1]) + int(bounds[-1]) // 8 + 64 * n,
		dtype=numpy.uint8)

	if engine == 'libdeflate':
		alloc, compress, free = _libdeflate()
		compressor = alloc(level)
		if compressor == 0:
			raise MemoryError("libdeflate could not allocate a compressor.")

		try:
			status = _deflate_blocks_libdeflate(compress, compressor, data, bounds,
				out, sizes)
		finally:
			free(compressor)
	else:
		compress2, ulong = zlib_compress
		status = _deflate_blocks_zlib(compress2, level, data, bounds, out, sizes,
			numpy.zeros(1, dtype=ulong))

	if status != -1:
		raise RuntimeError("block {} could not be compressed.".format(status))

	return out, sizes


def _chrom_tree(chroms, offset):
	"""The chromosome B+ tree, to be written at `offset`, as libBigWig lays
	it out: at most 0x7FFF keys per node, a non-leaf root only when more than
	one leaf is needed, and every node padded to the full block size."""

	n = len(chroms)
	keys = [name.encode('utf-8') for name, _ in chroms]
	key_size = max(len(key) for key in keys)
	per_block = min(n, 0x7FFF)
	n_blocks = -(-n // per_block)

	parts = [numpy.array([_CHROM_TREE_MAGIC, per_block, key_size, 8],
		dtype='<u4').tobytes(), numpy.array([n, 0], dtype='<u8').tobytes()]

	if n_blocks > 1:
		non_leaf_end = offset + 32 + 4 + per_block * (key_size + 8)
		leaf_size = per_block * (key_size + 8) + 4
		root = numpy.zeros(per_block, dtype=[('key', 'S{}'.format(key_size)),
			('offset', '<u8')])
		root['key'][:n_blocks] = keys[::per_block]
		root['offset'][:n_blocks] = non_leaf_end + leaf_size * numpy.arange(
			n_blocks, dtype=numpy.uint64)
		parts.append(bytes([0, 0]) + numpy.uint16(n_blocks).tobytes())
		parts.append(root.tobytes())

	leaves = numpy.zeros(n_blocks * per_block, dtype=[('key',
		'S{}'.format(key_size)), ('id', '<u4'), ('length', '<u4')])
	leaves['key'][:n] = keys
	leaves['id'][:n] = numpy.arange(n, dtype=numpy.uint32)
	leaves['length'][:n] = [length for _, length in chroms]

	for i in range(n_blocks):
		count = min(per_block, n - i * per_block)
		parts.append(bytes([1, 0]) + numpy.uint16(count).tobytes())
		parts.append(leaves[i * per_block:(i + 1) * per_block].tobytes())

	return b''.join(parts)


class _Node:
	"""An R-tree node: a leaf over a run of consecutive blocks, or a node over
	child nodes."""

	def __init__(self, first=0, count=0, children=None):
		self.first = first
		self.count = count
		self.children = children
		self.offset = 0

	def is_leaf(self):
		return self.children is None

	def first_block(self):
		return self.first if self.is_leaf() else self.children[0].first_block()

	def last_block(self):
		return self.first + self.count - 1 if self.is_leaf() else \
			self.children[-1].last_block()

	def n_items(self):
		return self.count if self.is_leaf() else len(self.children)

	def size(self):
		return 4 + (32 if self.is_leaf() else 24) * self.n_items()


def _add_leaves(leaves, position, to_process, size):
	"""libBigWig's addLeaves: a subtree over the next `to_process` leaves,
	spread as evenly as its order of ceil() calls allows. `size` adds up the
	bytes of the nodes it makes, as libBigWig's does."""

	node = _Node(children=[])
	if to_process <= _RTREE_BLOCK_SIZE:
		for _ in range(to_process):
			leaf = leaves[position[0]]
			position[0] += 1
			node.children.append(leaf)
			size[0] += 4 + 32 * leaf.count
	else:
		for i in range(_RTREE_BLOCK_SIZE):
			n = -(-to_process // (_RTREE_BLOCK_SIZE - i))
			node.children.append(_add_leaves(leaves, position, n, size))
			to_process -= n

	size[0] += 4 + 24 * len(node.children)
	return node


def _index(blocks, offset, items_per_slot):
	"""The R-tree index over `blocks`, to be written at `offset`, as
	libBigWig's writeIndex lays it out: the root first, then each level below
	it in order. `items_per_slot` is the header field libBigWig sets to 1 for
	the data and to 1024 for a zoom level."""

	n_blocks = blocks.size
	leaves = [_Node(first, min(_RTREE_BLOCK_SIZE, n_blocks - first)) for first in
		range(0, n_blocks, _RTREE_BLOCK_SIZE)]

	if len(leaves) == 1:
		root = leaves[0]
		index_size = 4 + 24 * root.count
	else:
		size = [0]
		root = _add_leaves(leaves, [0], len(leaves), size)
		index_size = size[0]

	order = [root]
	level = [root]
	while level:
		level = [child for node in level if not node.is_leaf() for child in
			node.children]
		order.extend(level)

	position = offset + 48
	for node in order:
		node.offset = position
		position += node.size()

	first = blocks[root.first_block()]
	last = blocks[root.last_block()]
	parts = [numpy.array([_INDEX_MAGIC, _RTREE_BLOCK_SIZE], dtype='<u4').tobytes(),
		numpy.uint64(n_blocks).tobytes(),
		numpy.array([first['start_tid'], first['start'], last['end_tid'],
			last['end']], dtype='<u4').tobytes(),
		numpy.uint64(index_size).tobytes(),
		numpy.array([items_per_slot, 0], dtype='<u4').tobytes()]

	for node in order:
		parts.append(bytes([1 if node.is_leaf() else 0, 0]) +
			numpy.uint16(node.n_items()).tobytes())

		if node.is_leaf():
			parts.append(blocks[node.first:node.first + node.count].tobytes())
		else:
			items = numpy.zeros(len(node.children), dtype=[('bounds', '<u4', 4),
				('offset', '<u8')])
			for i, child in enumerate(node.children):
				a, b = blocks[child.first_block()], blocks[child.last_block()]
				items[i] = ((a['start_tid'], a['start'], b['end_tid'], b['end']),
					child.offset)
			parts.append(items.tobytes())

	return b''.join(parts)


def _zoom_reductions(width_sum, n_items, max_length, zooms):
	"""The bases each zoom level's records summarize, as libBigWig's
	makeZoomLevels chooses them: 4 times 4 times the mean item width, or 10
	if that is less, then 4 times the last, while no more than the longest
	chromosome, for at most `zooms` levels. Where 4 times the mean width is
	more than 2**30 - 1, there are none; libBigWig's 32-bit arithmetic wraps
	around there instead."""

	mean = int(width_sum / n_items) * 4
	if 0xFFFFFFFF >> 2 < mean:
		return []

	zoom = max(10, 4 * mean)
	zoom = min(zoom, max_length)

	reductions = []
	for _ in range(zooms):
		if zoom > max_length:
			break

		reductions.append(zoom)
		if 0xFFFFFFFF // 4 < zoom:
			break
		zoom *= 4

	return reductions


class _Run:
	"""Items of one section type on one chromosome, added one after another,
	that go into consecutive data blocks. libBigWig, and pyBigWig through it,
	keeps adding to the open block while the next call is of the same type
	on the same chromosome and, for fixedStep, starts where the last one
	ended; anything else starts a new block."""

	def __init__(self, kind, tid, start):
		self.kind = kind
		self.tid = tid
		self.start = start
		self.starts = []
		self.ends = []
		self.values = []
		self.n = 0
		self.end = start

	def take(self, n):
		"""Remove the first n items, as arrays (starts, ends, values). ends is
		None for fixedStep and varStep, whose items are each one base."""

		starts = _joined(self.starts) if self.kind != _FIXEDSTEP else \
			self.start + numpy.arange(self.n, dtype=numpy.int64)
		ends = _joined(self.ends) if self.kind == _BEDGRAPH else None
		values = _joined(self.values)

		if self.kind != _FIXEDSTEP:
			self.starts = [starts[n:]]
		if self.kind == _BEDGRAPH:
			self.ends = [ends[n:]]

		self.values = [values[n:]]
		self.start += n if self.kind == _FIXEDSTEP else 0
		self.n -= n
		return starts[:n], None if ends is None else ends[:n], values[:n]


class _Runs(NamedTuple):
	"""Consecutive whole runs, each of which starts a data block: the section
	type, chromosome id and number of items of each, and all their items, of
	which the starts and ends of fixedStep and varStep items are given too."""

	kinds: numpy.ndarray
	tids: numpy.ndarray
	counts: numpy.ndarray
	starts: numpy.ndarray
	ends: numpy.ndarray
	values: numpy.ndarray


def _joined(arrays):
	"""The arrays one after another, without a copy where there is one."""

	return arrays[0] if len(arrays) == 1 else numpy.concatenate(arrays)


def _all_or_nothing(method):
	"""Give up the file when a method of BigWigWriter or FigWigWriter raises
	after it began to change it: what it has written may be part of the call,
	or lie where the index does not say, so the writer is closed without
	finishing the file, and close raises. A call refused by its checks leaves
	the writer usable."""

	@functools.wraps(method)
	def wrapped(self, *args, **kwargs):
		if self._failed:
			raise ValueError(_FAILED)
		self._mutating = False
		try:
			return method(self, *args, **kwargs)
		except BaseException:
			if self._mutating:
				self._failed = True
				self._abandon()
			raise

	return wrapped


_FAILED = ("an earlier write failed, so the writer is closed and nothing was "
	"saved.")


# Reading the umask means setting it, so one thread does it at a time.
_UMASK_LOCK = _ForkLock()


def _temporary_path(path):
	"""A new file to write into, renamed over `path` when the writer closes,
	so that a reader of `path` never sees a part of a file and a failed
	write leaves what was there. It is beside the file that `path` leads to,
	through any symbolic links, which `os.path.realpath(path)` names."""

	directory, base = os.path.split(os.path.realpath(path))
	if not os.path.isdir(directory):
		raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), directory)
	# A name is at most 255 bytes, and this one may be given another suffix.
	prefix = base
	while len(os.fsencode(prefix)) > 200:
		prefix = prefix[:-1]
	fd, name = tempfile.mkstemp(prefix=prefix + '.', suffix='.partial',
		dir=directory)
	os.close(fd)
	# mkstemp makes the file readable by its owner alone; the file is for
	# whoever could read the one it replaces, or whoever the umask lets read
	# a new file, as open() would make it.
	with _UMASK_LOCK:
		mask = os.umask(0)
		os.umask(mask)
	mode = 0o666 & ~mask
	with contextlib.suppress(OSError):
		mode = os.stat(os.path.join(directory, base)).st_mode & 0o777 | 0o600
	try:
		os.chmod(name, mode)
	except OSError:
		pass
	return name


class BigWigWriter:
	"""Write a bigWig file, a batch of windows or intervals at a time, on
	several threads.

	`BigWigWriter` takes values with `write`, as the windows `BigWigReader.read`
	reads or as intervals, and writes them as they come, so that a track
	larger than memory, such as a model's predictions over a genome, can be
	written a batch at a time. Each call's items come after the last call's,
	in the order of the chromosomes in `chrom_sizes`. Use it as a context
	manager, or call `close` when every value has been written; the header,
	the index and the zoom levels are written there, and the file is then
	moved into place: until `close` returns, the path holds what it held
	before, and a writer that fails or is abandoned leaves it so.

	Each window, or each segment of 65,536 bases of a wider one, is written
	as whichever section type takes it in the fewest bytes: fixedStep for
	runs of bases, such as a model's predictions; varStep for scattered
	bases, such as per-base counts of reads' 5' ends; or bedGraph for
	stretches of one value. Intervals are written as bedGraph sections, as
	they are given.

	The file is laid out the way libBigWig, pyBigWig's writer, lays it out:
	its header, chromosome tree, data blocks of at most 32768 bytes before
	compression, the R-tree index over them, and the zoom levels and their
	indexes. A file of intervals, or of single bases written as windows of
	width 1, written with missing=numpy.nan, without zoom levels, and with
	engine='zlib' at level 6, is byte for byte the file pyBigWig writes from
	the same values, given the same zlib, unless libBigWig gets one of the
	values below wrong. Where it does, the correct ones are written: the
	maximum in the header, which libBigWig misses when the first value is the
	largest, and leaves at the smallest positive double when no value is
	positive; the end of the last block of each fixedStep call, which
	libBigWig puts 6 bases past it in pyBigWig before 0.3.29; and the sum and
	sum of squares of the last zoom record of each zoom block, which libBigWig
	leaves at 0.
	libBigWig also writes an empty block, a section header without items,
	where it changes section type; those are not written here.

	Each data block is compressed on its own, so blocks are compressed on up
	to `n_jobs` threads at once while another thread lays out the next
	batch, and the file does not depend on the number of threads. zlib and
	libdeflate are called without holding the GIL.

	Parameters
	----------
	path: str or os.PathLike
		The file to write. It is written beside this path and takes its place
		when the writer closes. Where the path is a symbolic link, the file it
		leads to is replaced; a device or a pipe is written directly.

	chrom_sizes: dict or list of (str, int)
		The chromosomes and their lengths, in the order their values will be
		written: a dict such as `BigWigReader.chrom_sizes`, or a list of (name,
		length) pairs. Chromosomes that get no values are still in the file's
		header.

	zooms: int, optional
		The most zoom levels to write. Genome browsers draw zoomed-out views
		from them. Their sizes are chosen the way libBigWig chooses them, from
		16 times the mean width of an item, 4 times larger at each level, up
		to the longest chromosome; a level that would hold no fewer records
		than the last level kept is skipped. They are made when the writer is
		closed, from the data written, and add a pass over it. 0 writes none.
		Default is 10.

	level: int, optional
		The compression level: 0 to 9 with zlib, 0 to 12 with libdeflate, 0
		to 3 with ISA-L. Default is 6, zlib's own default and what pyBigWig
		uses.

	engine: str, optional
		What compresses the blocks: zlib's own library, 'zlib', or
		'libdeflate', which needs the `deflate` package, in figwig's `fast`
		extra, and is several times faster than zlib at the same level, for
		files as small or smaller. Both write the zlib streams every bigWig
		reader reads. Where zlib's library cannot be loaded, as on Windows,
		'zlib' compresses with Python's zlib module, with the same bytes, and
		libdeflate's functions cannot be loaded there either. 'auto' is
		libdeflate when its functions can be loaded, and zlib otherwise. 'isal' needs the `isal` package, and is faster still
		at levels 1 to 3, but at levels 1 and 2 its output has been seen to
		differ from one run to the next on the same input, so files written
		with it are not reproducible byte for byte; their values are.
		Default is 'auto'.

	n_jobs: int, optional
		The most threads that compress blocks at once, besides the calling
		thread, or -1 for one per CPU. Default is 8.
	"""

	def __init__(self, path: str | os.PathLike, chrom_sizes: dict | list,
		zooms: int = 10, level: int = 6, engine: str = 'auto', n_jobs: int = 8):
		self._file = None
		self._partial = None
		self._process = os.getpid()
		self._failed = False
		self._mutating = False
		self._pool = None
		self._planner = None
		self._summarizer = None

		self.chrom_sizes = dict(_check_chrom_sizes(chrom_sizes))
		self._chrom_list = list(self.chrom_sizes.items())
		self._tids = {name: i for i, name in enumerate(self.chrom_sizes)}
		self._lengths = numpy.array(list(self.chrom_sizes.values()),
			dtype=numpy.int64)

		if isinstance(zooms, bool) or not isinstance(zooms, (int, numpy.integer)):
			raise TypeError("zooms must be an integer.")
		if not 0 <= zooms <= 0xFFFF:
			raise ValueError("zooms must be from 0 to 65535, not {}.".format(zooms))

		self.zooms = int(zooms)
		self.engine, self.level = _check_engine(engine, level)
		self.n_jobs = _check_n_jobs(n_jobs)
		self._batch_items = min(_BATCH_ITEMS, _THREADED_BATCH_ITEMS) if \
			self.n_jobs > 1 else _BATCH_ITEMS
		self.path = path

		self._summary_offset = 64 + 24 * self.zooms
		self._chrom_tree_offset = self._summary_offset + 40

		self._target = os.path.realpath(os.fsdecode(path))
		exists = os.path.exists(self._target)
		if exists and os.path.isfile(self._target) and not os.access(self._target,
				os.W_OK):
			raise PermissionError(errno.EACCES, os.strerror(errno.EACCES),
				os.fspath(path))
		if not exists or os.path.isfile(self._target):
			self._partial = _temporary_path(self._target)
		try:
			self._file = open(self._partial or path, 'w+b')
			self._file.write(bytes(self._chrom_tree_offset))
			self._file.write(_chrom_tree(self._chrom_list,
				self._chrom_tree_offset))
			self._data_offset = self._file.tell()
			self._file.write(bytes(8))
		except BaseException:
			self._abandon()
			raise

		self._run = None
		self._pending = []
		self._pending_n = 0
		self._last_tid = -1
		self._last_end = 0

		self._blocks = []
		self._sizes = []
		self._n_blocks = 0
		self._inflight = []

		self._counts = numpy.zeros(2, dtype=numpy.uint64)
		self._stats = numpy.array([numpy.inf, -numpy.inf, 0.0, 0.0])

		# Batches are planned on a thread of their own, so that planning the
		# next one does not wait behind the pool's queue of compression tasks,
		# and the summary, which adds every item in file order, folds them in
		# one after another on another.
		if self.n_jobs > 1:
			self._pool = ThreadPoolExecutor(self.n_jobs)
			self._planner = ThreadPoolExecutor(1)
			self._summarizer = ThreadPoolExecutor(1)

	def __repr__(self):
		return "BigWigWriter({!r})".format(os.fspath(self.path))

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
			warnings.warn("{!r} was never closed, and its values were not "
				"written.".format(self), ResourceWarning, stacklevel=2)
			# It may be finalized on one of its own threads, which cannot wait
			# for itself.
			self._abandon(wait=False)

	def _abandon(self, wait=True):
		"""Stop without finishing the file, and remove what was written of
		it."""

		# The planner and summarizer submit to the pool, so they stop first.
		for executor in (self._planner, self._summarizer):
			if executor is not None:
				executor.shutdown(wait=wait, cancel_futures=True)
		self._planner = self._summarizer = None
		if self._pool is not None:
			self._pool.shutdown(wait=wait, cancel_futures=True)
			self._pool = None
		self._inflight = []
		self._pending = []
		self._run = None
		if self._file is not None:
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

	@_all_or_nothing
	def write(self, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
		numpy.ndarray, values, ends: list[int] | numpy.ndarray | None = None,
		missing: float = 0.0):
		"""Write the values of windows, or of intervals.

		Without `ends`, item j is the window [starts[j], starts[j] + width) on
		chroms[j], and row j of `values`, of shape (n, width), holds the value
		of each of its bases, as `BigWigReader.read` returns them for the same
		windows. With `ends`, item j is the interval [starts[j], ends[j]), and
		values[j] is the value of every base in it. Positions are 0-based and
		ends are exclusive, as in BED files.

		Items may be given in any order, and are sorted by chromosome, in the
		order of `chrom_sizes`, and by start, but must not overlap. The items
		of a call come after those of the last call: on a chromosome later in
		`chrom_sizes`, or on the same one at or after the end of the last
		call's last item. A chromosome may be written over many calls, such
		as one per batch of a model's predictions.

		A base or interval whose value is `missing`, or NaN, is not written,
		so that `BigWigReader.read` with the same `missing` reads the values
		back. A base whose value is -0.0 is left out where `missing` is 0.0,
		and so reads back as 0.0. A window may run past the end of its
		chromosome where its bases are NaN, as `BigWigReader.read` gives them
		there. Values are written as float32, and must not be infinite.

		Each window, or each segment of 65,536 bases of a wider one, is
		written as whichever section type takes the fewest bytes before
		compression, counting each data block's header and index entry:
		fixedStep for runs of bases, which start a new block at each gap;
		varStep for scattered bases; or bedGraph for stretches of one value.
		Intervals are written as bedGraph sections, as they are given.

		A call refused for its arguments writes nothing. A write that fails
		partway closes the writer and leaves the path as it was.

		Parameters
		----------
		chroms: str, list of str, or numpy.ndarray of str
			The chromosome of each item, or one name for every item. Each must
			be one of `chrom_sizes`.

		starts: list of int or numpy.ndarray of int, shape=(n,)
			The start of each window or interval, at 0 or later.

		values: array-like of numbers, shape=(n, width) or (n,)
			The value of every base of each window, or with `ends`, the value
			of each interval.

		ends: list of int or numpy.ndarray of int, shape=(n,), or None, optional
			The end of each interval, after its start and at most the length
			of its chromosome. If None, the items are windows. Default is None.

		missing: float, optional
			The value of the bases and intervals that are not written. Default
			is 0.0.
		"""

		if self._file is None:
			raise ValueError("this BigWigWriter has been closed.")

		missing = _check_missing(missing)
		starts = self._positions(starts, 'starts')
		values = numpy.asarray(values)
		if values.dtype.kind not in 'biuf':
			raise TypeError("values must be numbers, not {}.".format(values.dtype))

		n = len(starts)
		if ends is None:
			if values.ndim != 2 or len(values) != n:
				raise ValueError("values must have one row per start, of shape "
					"({}, width), not {}; pass ends to write intervals.".format(n,
					values.shape))
			if values.shape[1] < 1:
				raise ValueError("values must have at least one column.")
		else:
			ends = self._positions(ends, 'ends')
			if ends.shape != starts.shape:
				raise ValueError("starts and ends must be the same length, not {} "
					"and {}.".format(n, len(ends)))
			if values.shape != starts.shape:
				raise ValueError("values must hold one value per interval, of "
					"shape ({},), not {}.".format(n, values.shape))

		names, codes = _chrom_codes(chroms, n)
		self._write_items(names, codes, starts, values, ends, missing)

	def _write_items(self, names, codes, starts, values, ends, missing):
		"""`write` once its arguments are arrays of the right shapes, with the
		chromosome of item j given as names[codes[j]]. `bam2bw` calls this
		with the ids of the chromosomes in `chrom_sizes` as `codes`, rather
		than with a name per item, which `write` would have to sort."""

		n = len(starts)
		item = 'window' if ends is None else 'interval'
		unknown = [name for name in names if name not in self._tids]
		if len(unknown) > 0:
			raise ValueError("chromosome {!r} is not one of the writer's "
				"chromosomes.".format(unknown[0]))
		if n == 0:
			return

		# One chromosome for every item is common, and its id and length are
		# broadcast rather than repeated for each item.
		ids = numpy.array([self._tids[name] for name in names],
			dtype=numpy.int64)
		if len(names) == 1:
			tids = numpy.broadcast_to(ids[0], (n,))
			lengths = numpy.broadcast_to(self._lengths[ids[0]], (n,))
		else:
			tids, lengths = ids[codes], self._lengths[ids][codes]

		def describe(j):
			return "{} {} on {!r}".format(item, j, names[codes[j]])

		width = values.shape[1] if ends is None else 0
		order = None
		# Most calls are already in file order, with valid values. One compiled
		# pass confirms that without the masks and differences of the general
		# checks below, which then run only when it finds something: they raise
		# the same errors in the same order, sort, and take the dtypes it does
		# not.
		apart = False
		if values.dtype.isnative and (values.dtype.kind in 'biu' or
				values.dtype in (numpy.dtype('float32'), numpy.dtype('float64'))):
			if ends is None:
				# For wider float32 windows numpy's vectorized check for infinities
				# is faster; float64 also needs a range check, which pays to fuse.
				if width == 1 or values.dtype == numpy.float64:
					apart = _check_sorted_windows(tids, starts, lengths, values) == -1
			else:
				apart = _check_sorted_intervals(tids, starts, ends, lengths,
					values) == -1

		if not apart:
			if starts.min() < 0:
				j = int(numpy.argmax(starts < 0))
				raise ValueError("{} starts before 0, at {}.".format(describe(j),
					starts[j]))

			if ends is None:
				# Compared with 2**32 - 1 - width, so that a start near 2**63 does
				# not overflow into one that passes.
				if starts.max() > 2**32 - 1 - width:
					j = int(numpy.argmax(starts > 2**32 - 1 - width))
					raise ValueError("{} ends at {}, past 2**32 - 1.".format(
						describe(j), int(starts[j]) + width))

				_check_window_values(values, starts, lengths, describe)
			else:
				if (ends <= starts).any():
					j = int(numpy.argmax(ends <= starts))
					raise ValueError("{} ends at {}, at or before its start, {}."
						.format(describe(j), ends[j], starts[j]))
				if (ends > lengths).any():
					j = int(numpy.argmax(ends > lengths))
					raise ValueError("{} ends at {}, past its length, {}.".format(
						describe(j), ends[j], lengths[j]))

				_check_interval_values(values, describe)

			# Windows whose keys are each at least `width` past the last are
			# sorted and do not overlap: on one chromosome the keys are starts,
			# and on the next the key is more than any start plus `width`.
			keys = starts if len(names) == 1 else (tids << 32) | starts
			gaps = numpy.diff(keys)
			apart = ends is None and bool((gaps >= width).all())

			if not apart and (gaps < 0).any():
				order = numpy.argsort(keys, kind='stable')
				tids, starts = tids[order], starts[order]
				ends = None if ends is None else ends[order]

		if tids[0] < self._last_tid:
			raise ValueError("chromosome {!r} is written after {!r}, but comes "
				"before it in chrom_sizes.".format(self._chrom_list[tids[0]][0],
				self._chrom_list[self._last_tid][0]))
		if tids[0] == self._last_tid and starts[0] < self._last_end:
			j = 0 if order is None else int(order[0])
			raise ValueError("{} starts at {}, before the end of what was "
				"written on it before, {}.".format(describe(j), starts[0],
				self._last_end))

		if not apart:
			stops = starts + width if ends is None else ends
			overlap = (tids[1:] == tids[:-1]) & (starts[1:] < stops[:-1])
			if overlap.any():
				k = int(numpy.argmax(overlap)) + 1
				j = k if order is None else int(order[k])
				i = k - 1 if order is None else int(order[k - 1])
				raise ValueError("{}, at {}, starts before {} {} ends, at {}; they "
					"must not overlap.".format(describe(j), starts[k], item, i,
					stops[k - 1]))

		self._mutating = True
		if ends is None:
			self._write_windows(tids, starts, values, order, missing)
		else:
			self._write_intervals(tids, starts, ends, values, order, missing)

		self._last_tid = int(tids[-1])
		self._last_end = int(starts[-1]) + width if ends is None else int(
			ends[-1])

	def _write_windows(self, tids, starts, values, order, missing):
		"""Write windows' values a piece at a time, in sorted order, leaving
		out the bases that are `missing` or NaN, and laying each window, or
		segment of a wider one, out as the section type that takes it in the
		fewest bytes."""

		width = values.shape[1]
		for a, b, c0, c1 in _pieces(*values.shape, self._batch_items):
			rows = slice(a, b) if order is None else order[a:b]
			block = numpy.ascontiguousarray(values[rows, c0:c1],
				dtype=numpy.float32)

			# A window of one base is smallest as varStep, whatever its value,
			# so single bases are written as they are, without the kernel.
			if width == 1:
				self._append_items(_VARSTEP, tids[a:b], starts[a:b], None,
					block[:, 0], missing)
				self._flush_if_full()
				continue

			n = block.size
			item_starts = numpy.empty(n, dtype=numpy.int64)
			item_ends = numpy.empty(n, dtype=numpy.int64)
			item_values = numpy.empty(n, dtype=numpy.float32)
			parts = numpy.empty((n, 3), dtype=numpy.int64)
			n_items, n_parts = _window_items(block, block.view(numpy.uint32),
				starts[a:b] + c0, numpy.ascontiguousarray(tids[a:b]), missing,
				width <= _SEGMENT_BASES, _SEGMENT_BASES, _COSTS,
				item_starts, item_ends, item_values, parts)

			# The runs keep views of these until they are laid out, so a piece
			# with few items keeps only those.
			if n_items < n // 2:
				item_starts = item_starts[:n_items].copy()
				item_ends = item_ends[:n_items].copy()
				item_values = item_values[:n_items].copy()

			def append(p):
				i0 = int(parts[p, 0])
				i1 = int(parts[p + 1, 0]) if p + 1 < n_parts else n_items
				kind, tid = int(parts[p, 1]), int(parts[p, 2])
				if kind == _FIXEDSTEP:
					self._append(kind, tid, int(item_starts[i0]), None, None,
						item_values[i0:i1])
				else:
					self._append(kind, tid, int(item_starts[i0]), item_starts[i0:i1],
						item_ends[i0:i1], item_values[i0:i1])

			# The first part may continue the open run and the last may be
			# continued. Those between are whole runs, added at once, since
			# windows with a few bases missing have thousands.
			if n_parts < 4:
				for p in range(n_parts):
					append(p)
			else:
				append(0)
				self._close_run()
				i0, i1 = int(parts[1, 0]), int(parts[n_parts - 1, 0])
				self._pending.append(_Runs(parts[1:n_parts - 1, 1].copy(),
					parts[1:n_parts - 1, 2].copy(), numpy.diff(parts[1:n_parts, 0]),
					item_starts[i0:i1], item_ends[i0:i1], item_values[i0:i1]))
				self._pending_n += i1 - i0
				append(n_parts - 1)

			self._flush_if_full()

	def _write_intervals(self, tids, starts, ends, values, order, missing):
		"""Write intervals a batch at a time, in sorted order, leaving out
		those whose value is `missing` or NaN."""

		n = len(starts)
		for a in range(0, n, self._batch_items):
			b = min(n, a + self._batch_items)
			rows = slice(a, b) if order is None else order[a:b]
			self._append_items(_BEDGRAPH, tids[a:b], starts[a:b], ends[a:b],
				numpy.ascontiguousarray(values[rows], dtype=numpy.float32), missing)
			self._flush_if_full()

	def _append_items(self, kind, tids, starts, ends, values, missing):
		"""Append items of one section type, in file order, as one run for
		each chromosome, leaving out those whose value is `missing` or NaN.
		Without `ends`, each item is one base."""

		# The runs hold these until they are laid out, so they are copies
		# rather than views of what the caller may change, made with the items
		# left out in one pass. Where every item is on one chromosome, `tids`
		# is that id broadcast, with a stride of 0, and is one run.
		n = len(values)
		one = tids.strides[0] == 0
		t = numpy.empty(0 if one else n, dtype=numpy.int64)
		s = numpy.empty(n, dtype=numpy.int64)
		e = numpy.empty(0 if ends is None else n, dtype=numpy.int64)
		v = numpy.empty(n, dtype=numpy.float32)
		n = _copy_kept(t if one else tids, starts, starts if ends is None else
			ends, values, numpy.float32(missing), t, s, e, v)
		if n == 0:
			return

		s, v = s[:n], v[:n]
		e = None if ends is None else e[:n]
		if one:
			bounds, run_tids = [0, n], [int(tids[0])]
		else:
			t = t[:n]
			bounds = [0] + (numpy.flatnonzero(t[1:] != t[:-1]) + 1).tolist() + [n]
			run_tids = t[bounds[:-1]].tolist()

		for tid, r0, r1 in zip(run_tids, bounds[:-1], bounds[1:]):
			self._append(kind, tid, int(s[r0]), s[r0:r1], None if e is None else
				e[r0:r1], v[r0:r1])

	def _flush_if_full(self):
		"""Lay out and compress what has been added once it is a batch."""

		if self._pending_n + (self._run.n if self._run is not None else 0) >= \
				self._batch_items:
			self._flush(final=False)

	def _positions(self, positions, name):
		"""`positions` as a 1-D int64 array, without a copy where it is
		one."""

		positions = numpy.asarray(positions)
		if positions.ndim != 1:
			raise ValueError("{} must be one-dimensional, not of shape {}.".format(
				name, positions.shape))
		if positions.size and positions.dtype.kind not in 'iu':
			raise TypeError("{} must be integers, not {}.".format(name,
				positions.dtype))

		return positions.astype(numpy.int64, copy=False)

	def _close_run(self):
		"""Move the open run, if there is one, to those waiting to be laid
		out."""

		if self._run is not None:
			self._pending.append(self._run)
			self._pending_n += self._run.n
			self._run = None

	def _append(self, kind, tid, first, starts, ends, values):
		"""Add one run of items, continuing the open run where libBigWig
		would continue its open block."""

		run = self._run
		if run is None or run.kind != kind or run.tid != tid or (
				kind == _FIXEDSTEP and first != run.end):
			self._close_run()
			run = self._run = _Run(kind, tid, first)

		if kind != _FIXEDSTEP:
			run.starts.append(starts)
		if kind == _BEDGRAPH:
			run.ends.append(ends)

		run.values.append(values)
		run.n += len(values)
		if kind == _FIXEDSTEP:
			run.end = first + len(values)
		elif kind == _BEDGRAPH:
			run.end = int(ends[-1])
		else:
			run.end = int(starts[-1]) + 1

	def _flush(self, final):
		"""Lay out and compress the pending runs and, unless this is the final
		flush, the whole blocks of the open run, and write every batch that
		has finished compressing."""

		runs = []
		for run in self._pending:
			runs.append(run if isinstance(run, _Runs) else (run.kind, run.tid) +
				run.take(run.n))

		self._pending = []
		self._pending_n = 0

		run = self._run
		if run is not None:
			n = run.n if final else run.n - run.n % _BLOCK_ITEMS[run.kind]
			if n > 0:
				runs.append((run.kind, run.tid) + run.take(n))
			if final:
				self._run = None

		if len(runs) > 0:
			self._submit(runs)

		self._write(len(self._inflight) - (0 if final or self._pool is None else
			_IN_FLIGHT - 1))

	def _submit(self, runs):
		"""Plan one batch of runs as data blocks, encode and compress them, and
		fold them into the summary. With a pool, none of it runs here, so that
		this thread is free to take the next batch: the planning thread plans
		the batch and starts the pool's tasks that encode and compress it, and
		the summary thread folds in each batch's plan in turn."""

		if self._pool is None:
			plan = _plan(runs)
			self._fold_in(plan)
			parts = [_encode_and_compress(self.engine, self.level, plan, 0,
				plan.blocks.size)]
			self._inflight.append((_Done((plan, parts)), None))
			return

		planned = self._planner.submit(self._plan_and_start, runs)
		summarized = self._summarizer.submit(self._summarize, planned)
		self._inflight.append((planned, summarized))

	def _plan_and_start(self, runs):
		"""Plan a batch, and start encoding and compressing it in contiguous
		shares of about equal bytes, one per thread. Returns the plan and the
		shares' futures, without waiting for them."""

		plan = _plan(runs)
		offsets = plan.offsets
		cuts = numpy.searchsorted(offsets[1:], offsets[-1] * numpy.arange(1,
			self.n_jobs) / self.n_jobs).tolist()

		parts = []
		for a, b in zip([0] + cuts, cuts + [plan.blocks.size]):
			if b > a:
				parts.append(self._pool.submit(_encode_and_compress, self.engine,
					self.level, plan, a, b))

		return plan, parts

	def _summarize(self, planned):
		"""Fold a batch in once it has been planned."""

		self._fold_in(planned.result()[0])

	def _fold_in(self, plan):
		"""Fold a batch into the summary. Batches come here in file order."""

		_update_summary_blocks(plan.kinds, plan.firsts, plan.n_items, plan.starts,
			plan.ends, plan.values, self._counts, self._stats)

	def _write(self, n_batches):
		"""Write the first `n_batches` batches in flight, in order, waiting for
		them to be compressed."""

		for planned, summarized in self._inflight[:n_batches]:
			plan, parts = planned.result()
			if summarized is not None:
				summarized.result()
			blocks = plan.blocks
			self._sizes.append(4 * numpy.diff(plan.offsets))

			offset = self._file.tell()
			sizes = []
			for part in parts:
				out, part_sizes = part if isinstance(part, tuple) else part.result()
				self._file.write(out[:part_sizes.sum()])
				sizes.append(part_sizes)

			sizes = numpy.concatenate(sizes)
			blocks['offset'] = offset + numpy.cumsum(sizes) - sizes
			blocks['size'] = sizes
			self._blocks.append(blocks)
			self._n_blocks += blocks.size

		del self._inflight[:n_batches]

	def close(self):
		"""Write what is left, the index, the zoom levels and the header, and
		close the file. Calling it again does nothing."""

		if self._failed:
			raise ValueError(_FAILED)
		if self._file is None:
			return

		try:
			self._flush(final=True)

			end = self._file.tell()
			blocks = numpy.concatenate(self._blocks) if self._n_blocks else None
			if blocks is not None:
				self._file.write(_index(blocks, end, 1))
				index_offset = end
			else:
				index_offset = 0

			levels = []
			if self.zooms > 0 and blocks is not None:
				levels = self._write_zoom_levels(blocks)

			self._file.write(numpy.uint32(_BIGWIG_MAGIC).tobytes())

			header = numpy.zeros(1, dtype=_HEADER)
			header['magic'] = _BIGWIG_MAGIC
			header['version'] = 4
			header['zoom_levels'] = len(levels)
			header['chrom_tree'] = self._chrom_tree_offset
			header['data'] = self._data_offset
			header['index'] = index_offset
			header['summary'] = self._summary_offset
			header['buf_size'] = _BUF_SIZE

			zoom_headers = numpy.zeros(len(levels), dtype=[('reduction', '<u4'),
				('reserved', '<u4'), ('data', '<u8'), ('index', '<u8')])
			for i, level in enumerate(levels):
				zoom_headers[i] = level

			# A file without values has libBigWig's starting minimum and maximum.
			stats = self._stats.copy()
			if self._counts[1] == 0:
				stats[:2] = _DBL_MAX, _DBL_MIN

			summary = numpy.uint64(self._counts[0]).tobytes() + numpy.array(
				stats, dtype='<f8').tobytes()

			self._file.seek(0)
			self._file.write(header.tobytes())
			self._file.write(zoom_headers.tobytes())
			self._file.seek(self._summary_offset)
			self._file.write(summary)
			self._file.seek(self._data_offset)
			self._file.write(numpy.uint64(self._n_blocks).tobytes())
			# _abandon passes over an error, so the last bytes go out here.
			self._file.flush()
			self._file.close()
			if self._partial is not None:
				os.replace(self._partial, self._target)
				self._partial = None
		except BaseException:
			self._failed = True
			raise
		finally:
			self._abandon()

	def _write_zoom_levels(self, blocks):
		"""Build the zoom levels from the data blocks, which are read back from
		the file, and write those worth keeping. Returns (reduction, 0, data
		offset, index offset) for each level written."""

		reductions = _zoom_reductions(int(self._counts[0]), int(self._counts[1]),
			max(length for _, length in self._chrom_list), self.zooms)
		if len(reductions) == 0:
			return []

		zooms = [_ZoomLevel(size) for size in reductions]

		self._file.flush()
		fd = self._file.fileno()
		lengths = numpy.concatenate(self._sizes)

		# The chunks' first blocks: a chunk ends with the block that reaches the
		# next multiple of `_ZOOM_CHUNK_BLOCKS` full blocks' bytes.
		chunk = (numpy.cumsum(lengths) - 1) // (_ZOOM_CHUNK_BLOCKS * _BUF_SIZE)
		bounds = numpy.append(numpy.flatnonzero(numpy.diff(chunk, prepend=-1)),
			blocks.size).tolist()

		def read(k):
			"""Start reading chunk `k` of the blocks."""

			a, b = bounds[k], bounds[k + 1]
			return self._task(_read_items, fd, blocks[a:b], lengths[a:b])

		# The finest level is always kept, so it is written as its blocks are
		# compressed rather than held to the end, where reading back leaves the
		# file's position alone.
		streamed = None
		if hasattr(os, 'preadv') or hasattr(os, 'pread'):
			streamed = zooms[0]
			self._start_zoom_level(streamed)

		# A level summarizes the chunks one after another, since its open record
		# carries over, but each starts its next chunk as soon as it is done
		# with one and the chunk has been read, without waiting for the other
		# levels. Chunks are read up to `ahead` past the one the slowest level
		# is on, and the zoom blocks the summaries complete are compressed on
		# the pool meanwhile.
		ahead = min(self.n_jobs, _ZOOM_READ_AHEAD)
		n_chunks = len(bounds) - 1
		chunks = {}
		n_read = 0
		positions = [0] * len(zooms)
		running = [None] * len(zooms)
		while min(positions) < n_chunks:
			while n_read < min(n_chunks, min(positions) + ahead + 1):
				chunks[n_read] = read(n_read)
				n_read += 1

			progressed = False
			for i, zoom in enumerate(zooms):
				if running[i] is not None and running[i].done():
					self._compress_zoom(zoom, *running[i].result())
					running[i] = None
					positions[i] += 1
					progressed = True

				k = positions[i]
				if running[i] is None and k < n_read and chunks[k].done():
					running[i] = self._task(zoom.add, *chunks[k].result())
					progressed = True

			for k in [k for k in chunks if k < min(positions)]:
				del chunks[k]

			if streamed is not None:
				self._write_zoom_blocks(streamed, False)

			if not progressed:
				wait([summary for summary in running if summary is not None] + [chunk
					for chunk in chunks.values() if not chunk.done()],
					return_when=FIRST_COMPLETED)

		for zoom in zooms:
			self._compress_zoom(zoom, *zoom.finish())

		# Where there is no pread, as on Windows, reading moved the file's
		# position, so the zoom levels are written from its end explicitly.
		self._file.seek(0, os.SEEK_END)
		written = []
		fewest = None
		for zoom in zooms:
			if fewest is not None and zoom.n_records >= fewest:
				continue

			fewest = zoom.n_records
			if zoom is not streamed:
				self._start_zoom_level(zoom)

			self._write_zoom_blocks(zoom, True)
			index_offset = self._file.tell()
			self._file.seek(zoom.data_offset)
			self._file.write(numpy.uint32(len(zoom.entries)).tobytes())
			self._file.seek(index_offset)

			index = numpy.array(zoom.entries, dtype=_LEAF_ITEM)
			self._file.write(_index(index, index_offset, _BUF_SIZE // 32))
			written.append((zoom.size, 0, zoom.data_offset, index_offset))

		return written

	def _start_zoom_level(self, zoom):
		"""Write a zoom level's block count, to be filled in once its blocks
		are written, at the end of the file."""

		zoom.data_offset = self._file.tell()
		self._file.write(numpy.uint32(0).tobytes())

	def _write_zoom_blocks(self, zoom, wait):
		"""Write a zoom level's compressed blocks in order, and their index
		entries, waiting for those not yet compressed or, unless `wait`,
		stopping at the first of them."""

		while zoom.n_written < len(zoom.blocks):
			part = zoom.blocks[zoom.n_written]
			if not wait and not part.done():
				break

			for stream, entry in part.result():
				zoom.entries.append(entry + (self._file.tell(), len(stream)))
				self._file.write(stream)

			zoom.blocks[zoom.n_written] = None
			zoom.n_written += 1

	def _task(self, function, *args):
		"""Run function(*args) on the pool, or here when there is none."""

		if self._pool is not None:
			return self._pool.submit(function, *args)

		return _Done(function(*args))

	def _compress_zoom(self, zoom, ints, floats):
		"""Start compressing whole zoom blocks of records, in parts of
		_ZOOM_COMPRESS_BLOCKS blocks, and add the parts to the level's."""

		step = _ZOOM_BLOCK_RECORDS * _ZOOM_COMPRESS_BLOCKS
		for a in range(0, len(ints), step):
			zoom.blocks.append(self._task(_compress_zoom_blocks, self.engine,
				self.level, ints[a:a + step], floats[a:a + step]))


class _Done:
	"""The result of a function that has already run, read as a future's."""

	def __init__(self, value):
		self.value = value

	def result(self):
		return self.value

	def done(self):
		return True


def _pieces(n, width, batch_items=None):
	"""Windows' values in pieces of about `batch_items` values, as (first
	window, end window, first column, end column): several whole windows at
	a time, or one window wider than _SEGMENT_BASES in whole segments."""

	if batch_items is None:
		batch_items = _BATCH_ITEMS
	if width <= _SEGMENT_BASES:
		step = max(1, batch_items // width)
		for a in range(0, n, step):
			yield a, min(n, a + step), 0, width
	else:
		step = max(1, batch_items // _SEGMENT_BASES) * _SEGMENT_BASES
		for j in range(n):
			for c in range(0, width, step):
				yield j, j + 1, c, min(width, c + step)


def _check_float32(block, describe, first):
	"""Raise if a piece of values, whose first item is `first`, holds an
	infinite value or one outside float32's range."""

	if block.dtype.kind != 'f':
		return

	infinite = numpy.isinf(block)
	if infinite.any():
		j = first + int(numpy.argmax(infinite.reshape(len(block), -1).any(
			axis=1)))
		raise ValueError("values must be finite or NaN, but {} holds an "
			"infinite value.".format(describe(j)))

	if block.dtype.itemsize > 4:
		outside = numpy.abs(block) > _FLOAT32_MAX
		if outside.any():
			j = first + int(numpy.argmax(outside.reshape(len(block), -1).any(
				axis=1)))
			raise ValueError("{} holds values outside float32's range.".format(
				describe(j)))


def _check_window_values(values, starts, lengths, describe):
	"""Raise if a window holds an infinite value or one outside float32's
	range, or a value that is not NaN past the end of its chromosome."""

	for a, b, c0, c1 in _pieces(*values.shape):
		_check_float32(values[a:b, c0:c1], describe, a)

	width = values.shape[1]
	if starts.max() + width <= lengths.min():
		return

	for j in numpy.flatnonzero(starts + width > lengths).tolist():
		past = values[j, max(0, int(lengths[j] - starts[j])):]
		if past.dtype.kind != 'f' or not numpy.isnan(past).all():
			raise ValueError("{} runs past the end of its chromosome, at {}, "
				"where its values must be NaN.".format(describe(j),
				int(lengths[j])))


def _check_interval_values(values, describe):
	"""Raise if an interval's value is infinite or outside float32's
	range."""

	for a in range(0, len(values), _BATCH_ITEMS):
		_check_float32(values[a:a + _BATCH_ITEMS], describe, a)


class _Plan(NamedTuple):
	"""A batch of runs laid out as data blocks, each one section. For each
	block: its section type, chromosome id, first item and number of items;
	the offset of each block in 32-bit words, and of their end; every item's
	start, end and float32 value in file order, where only bedGraph items
	read `ends`; and an index entry for each block, without its offset and
	size. The words themselves are written by `_encode_and_compress`."""

	kinds: numpy.ndarray
	tids: numpy.ndarray
	firsts: numpy.ndarray
	n_items: numpy.ndarray
	offsets: numpy.ndarray
	starts: numpy.ndarray
	ends: numpy.ndarray
	values: numpy.ndarray
	blocks: numpy.ndarray


def _plan(runs):
	"""Plan runs of items, (kind, chromosome id, starts, ends, values) in file
	order, or `_Runs` of several, as a `_Plan`. A run is cut into blocks of as
	many items as fit, the last of which may be short."""

	runs = [run if isinstance(run, _Runs) else _Runs([run[0]], [run[1]], [len(
		run[4])], run[2], run[2] if run[3] is None else run[3], run[4]) for run
		in runs]
	kinds = numpy.concatenate([run.kinds for run in runs]).astype(numpy.int64)
	tids = numpy.concatenate([run.tids for run in runs]).astype(numpy.int64)
	counts = numpy.concatenate([run.counts for run in runs]).astype(numpy.int64)
	capacity = numpy.array([_BLOCK_ITEMS[kind] for kind in kinds.tolist()],
		dtype=numpy.int64)

	# A batch is often a single run, whose arrays are used as they are. Only
	# bedGraph items have ends; the starts stand in for the others' ends,
	# which are never read.
	starts = _joined([run.starts for run in runs])
	ends = _joined([run.ends for run in runs])
	values = _joined([run.values for run in runs])

	run_blocks = -(-counts // capacity)
	n_blocks = int(run_blocks.sum())
	block_run = numpy.repeat(numpy.arange(len(kinds)), run_blocks)
	block_rank = numpy.arange(n_blocks) - numpy.repeat(numpy.cumsum(run_blocks)
		- run_blocks, run_blocks)
	run_first = numpy.cumsum(counts) - counts
	first = run_first[block_run] + block_rank * capacity[block_run]
	n_items = numpy.minimum(first + capacity[block_run], (run_first +
		counts)[block_run]) - first
	block_kinds = kinds[block_run]
	block_tids = tids[block_run]

	block_words = 6 + _KIND_WORDS[block_kinds] * n_items
	offsets = numpy.concatenate([[0], numpy.cumsum(block_words)])

	blocks = numpy.zeros(n_blocks, dtype=_LEAF_ITEM)
	blocks['start_tid'] = block_tids
	blocks['start'] = starts[first]
	blocks['end_tid'] = block_tids
	last = first + n_items - 1
	blocks['end'] = numpy.where(block_kinds == _BEDGRAPH, ends[last],
		starts[last] + 1)

	return _Plan(block_kinds, block_tids, first, n_items, offsets, starts, ends,
		values, blocks)


def _encode_and_compress(engine, level, plan, a, b):
	"""Write blocks a to b of a `_Plan` as words and compress each, as
	`_compress_blocks` does. Several threads can do this at once on the
	blocks of one batch."""

	offsets = plan.offsets
	words = numpy.empty(int(offsets[b] - offsets[a]), dtype='<u4')
	_encode_blocks(plan.kinds[a:b], plan.tids[a:b], plan.firsts[a:b],
		plan.n_items[a:b], offsets[a:b] - offsets[a], plan.starts, plan.ends,
		plan.values.view('<u4'), words)

	return _compress_blocks(engine, level, words.view(numpy.uint8), 4 * (
		offsets[a:b + 1] - offsets[a]))


def _read_items(fd, blocks, lengths):
	"""The items of the data blocks `blocks`, read back from the file, as
	(chromosome ids, starts, ends, values) in file order. lengths[k] is block
	k's length before compression. The blocks are consecutive in the file."""

	first = int(blocks['offset'][0])
	total = int(blocks['offset'][-1] + blocks['size'][-1]) - first
	data = numpy.frombuffer(_pread(fd, total, first), dtype=numpy.uint8)
	starts = (blocks['offset'] - first).astype(numpy.int64)
	sizes = blocks['size'].astype(numpy.int64)

	buffer = numpy.empty(int(lengths.sum()), dtype=numpy.uint8)
	inflated = 0
	uncompress = _zlib_uncompress()
	if uncompress is not None:
		flags = numpy.zeros((blocks.size, 6), dtype=numpy.int64)
		flags[:, 5] = 1
		inflated = _inflate_blocks(uncompress[0], data, starts, sizes, buffer,
			flags, numpy.zeros(1, dtype=uncompress[1]))

	if inflated != buffer.size:
		buffer = numpy.frombuffer(b''.join(zlib.decompress(data[a:a + n]) for a, n
			in zip(starts, sizes)), dtype=numpy.uint8)

	words = buffer.view('<u4')
	bounds = numpy.concatenate([[0], numpy.cumsum(lengths // 4)])
	n = int((words[bounds[:-1] + 5] >> 16).astype(numpy.int64).sum())

	tids = numpy.empty(n, dtype=numpy.int64)
	item_starts = numpy.empty(n, dtype=numpy.int64)
	item_ends = numpy.empty(n, dtype=numpy.int64)
	values = numpy.empty(n, dtype=numpy.float32)
	_decode_items(words, bounds, tids, item_starts, item_ends, values)
	return tids, item_starts, item_ends, values


class _ZoomLevel:
	"""The records of one zoom level, built from items as they are read back.

	`add` and `finish` give back the records of the zoom blocks they complete,
	to be compressed elsewhere; `blocks` collects the futures of their
	compressed streams, in order, and the first `n_written` have been written
	to the file at `data_offset`, with `entries` their index entries.
	"""

	def __init__(self, size):
		self.size = size
		self.open_ints = numpy.zeros(6, dtype=numpy.int64)
		self.open_floats = numpy.zeros(4, dtype=numpy.float64)
		self.pending_ints = numpy.zeros((0, 4), dtype=numpy.uint32)
		self.pending_floats = numpy.zeros((0, 4), dtype=numpy.float32)
		self.scratch_ints = numpy.empty((_ZOOM_SCRATCH_RECORDS, 4),
			dtype=numpy.uint32)
		self.scratch_floats = numpy.empty((_ZOOM_SCRATCH_RECORDS, 4),
			dtype=numpy.float32)
		self.blocks = []
		self.n_records = 0
		self.n_written = 0
		self.entries = []
		self.data_offset = None

	def add(self, tids, starts, ends, values):
		"""Summarize items, given by chromosome id, start, end and value in file
		order, and return the records of every zoom block they complete, as
		(ints, floats)."""

		records = []
		progress = numpy.array([0, -1], dtype=numpy.int64)
		while progress[0] < len(values):
			n = _zoom_records(self.size, tids, starts, ends, values, progress,
				self.open_ints, self.open_floats, self.scratch_ints,
				self.scratch_floats)
			records.append((self.scratch_ints[:n].copy(),
				self.scratch_floats[:n].copy()))

		return self._take(records, False)

	def finish(self):
		"""Close the last record, and return the records of the last blocks."""

		ints = numpy.zeros((0, 4), dtype=numpy.uint32)
		floats = numpy.zeros((0, 4), dtype=numpy.float32)
		if self.open_ints[0] == 1:
			ints = self.open_ints[None, 2:6].astype(numpy.uint32)
			floats = self.open_floats[None].astype(numpy.float32)
			self.open_ints[0] = 0

		return self._take([(ints, floats)], True)

	def _take(self, records, final):
		self.n_records += sum(len(ints) for ints, _ in records)
		ints = numpy.concatenate([self.pending_ints] + [i for i, _ in records])
		floats = numpy.concatenate([self.pending_floats] + [f for _, f in records])

		n = len(ints) if final else len(ints) - len(ints) % _ZOOM_BLOCK_RECORDS
		self.pending_ints = ints[n:].copy()
		self.pending_floats = floats[n:].copy()
		return ints[:n], floats[:n]


def _compress_zoom_blocks(engine, level, ints, floats):
	"""Lay zoom records out as zoom blocks of 1023 records, the last of which
	may be short, and compress each. Returns (stream, index entry) for each
	block, its entry being the first record's chromosome and start and the
	last record's chromosome and end."""

	records = numpy.empty((len(ints), 8), dtype='<u4')
	records[:, :4] = ints
	records[:, 4:] = floats.view('<u4')

	firsts = numpy.arange(0, len(ints), _ZOOM_BLOCK_RECORDS)
	lasts = numpy.minimum(firsts + _ZOOM_BLOCK_RECORDS, len(ints)) - 1
	bounds = 32 * numpy.append(firsts, len(ints)).astype(numpy.int64)
	out, sizes = _compress_blocks(engine, level, records.view(numpy.uint8).ravel(),
		bounds)

	offsets = numpy.cumsum(sizes) - sizes
	return [(out[offset:offset + size].tobytes(), (int(ints[first, 0]),
		int(ints[first, 1]), int(ints[last, 0]), int(ints[last, 2]))) for first,
		last, offset, size in zip(firsts, lasts, offsets, sizes)]


def write_bigwig(paths: str | os.PathLike | list | tuple,
	chrom_sizes: dict | list, chroms: str | list[str] | numpy.ndarray,
	starts: list[int] | numpy.ndarray, values, ends: list[int] | numpy.ndarray |
	None = None, missing: float = 0.0, zooms: int = 10, level: int = 6,
	engine: str = 'auto', n_jobs: int = 8):
	"""Write the values of windows, or of intervals, to one bigWig or several.

	Given one path, this writes the windows or intervals as
	`BigWigWriter.write` does, from values of shape (n, width), or (n,) with
	`ends`. Given a list of paths, `values` has a channel for each path, of
	shape (n, len(paths), width), or (n, len(paths)) with `ends`, and
	channel i is written to paths[i]. That is the (batch, channels, length)
	layout that `read_bigwig` gives for a list of files, and that sequence
	models predict, so that

		write_bigwig(paths, chrom_sizes, chroms, starts, y)

	writes back what `read_bigwig(paths, chroms, starts, width)` read, or a
	model's predictions for the same windows.

	The files are written one after another, each on up to `n_jobs` threads.
	If writing one fails part way, it is left without a header, which no
	reader takes for a bigWig, and the files after it are not written.


	Parameters
	----------
	paths: str, os.PathLike, or list or tuple of these
		The file to write, or one file for each channel of `values`. Each is
		created, or replaced once its values are written.

	chrom_sizes: dict or list of (str, int)
		The chromosomes and their lengths, in the order they are written: a
		dict such as `BigWigReader.chrom_sizes`, or a list of (name, length)
		pairs. A chromosome without values is still in each file's header.

	chroms: str, list of str, or numpy.ndarray of str
		The chromosome of each window or interval, or one name for all.

	starts: list of int or numpy.ndarray of int, shape=(n,)
		The start of each window or interval.

	values: array-like of numbers
		The value of every base of each window, of shape (n, width) for one
		path and (n, len(paths), width) for a list; or with `ends`, the
		value of each interval, of shape (n,) or (n, len(paths)).

	ends: list of int or numpy.ndarray of int, shape=(n,), or None, optional
		The end of each interval. If None, the items are windows. Default is
		None.

	missing: float, optional
		The value of the bases and intervals that are not written. Default
		is 0.0.

	zooms: int, optional
		The most zoom levels to write; see `BigWigWriter`. Default is 10.

	level: int, optional
		The compression level; see `BigWigWriter`. Default is 6.

	engine: str, optional
		What compresses the blocks: 'auto', 'zlib', 'libdeflate' or 'isal';
		see `BigWigWriter`. Default is 'auto'.

	n_jobs: int, optional
		The most threads that compress blocks at once, besides the calling
		thread, or -1 for one per CPU. Default is 8.
	"""

	single = not isinstance(paths, (list, tuple))
	files = [paths] if single else list(paths)
	if len(files) == 0:
		raise ValueError("paths must hold at least one path.")

	for path in files:
		if not isinstance(path, (str, os.PathLike)):
			raise TypeError("paths must be a path, or a list or tuple of them, "
				"not {}.".format(type(path).__name__))

	values = numpy.asarray(values)
	if not single:
		ndim = 2 if ends is not None else 3
		if values.ndim != ndim or values.shape[1] != len(files):
			raise ValueError("values must have one channel per path, of shape "
				"(n, {}{}), not {}.".format(len(files), '' if ends is not None else
				', width', values.shape))

	if len({os.path.realpath(path) for path in files}) < len(files):
		raise ValueError("paths must be different files; a channel written to "
			"another's path would replace it.")

	for i, path in enumerate(files):
		with BigWigWriter(path, chrom_sizes, zooms=zooms, level=level,
				engine=engine, n_jobs=n_jobs) as writer:
			writer.write(chroms, starts, values if single else values[:, i],
				ends=ends, missing=missing)
