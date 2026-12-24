# bigwig.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

from __future__ import annotations

import os
import sys
import errno
import math
import zlib
import struct
import threading
import weakref

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from itertools import pairwise

import numpy

from ._cast import _INTEGER
from ._cast import _HALF
from ._cast import _Conversion
from ._cast import _check_cast
from ._cast import _check_dtype
from ._kernels import _compiled
from ._kernels import _inflate_blocks
from ._kernels import _pread
from ._kernels import _pread_into
from ._kernels import _read_windows
from ._kernels import _zlib_uncompress


# The most and the fewest data blocks one task decompresses at once. A read
# too small to give each thread a task of the most takes smaller ones. A block holds at most uncompressBufSize bytes, 32 KB in
# ENCODE's bigWigs, so n_jobs tasks hold at most n_jobs * 256 * 32 KB of
# decompressed data.
_BATCH_BLOCKS = 256
_MIN_BATCH_BLOCKS = 32

# A task inflates its blocks into a buffer of uncompressBufSize bytes per
# block, or of this many when uncompressBufSize is larger. A block that does
# not fit in what is left of the buffer is inflated by zlib.decompress.
_MAX_BLOCK_BYTES = 2 ** 20

_BIGWIG_MAGIC = 0x888FFC26
_BIGBED_MAGIC = 0x8789F2EB
_CHROM_TREE_MAGIC = 0x78CA8C91
_INDEX_MAGIC = 0x2468ACE0

_LEAF_TYPE = numpy.dtype([('start_chrom', '<u4'), ('start', '<u4'),
	('end_chrom', '<u4'), ('end', '<u4'), ('offset', '<u8'), ('size', '<u8')])


def _file_identity(fd):
	"""What tells the file open as `fd` from another at its path, or from
	itself rewritten: its inode and header, and its size and modification
	time."""

	stat = os.fstat(fd)
	return (stat.st_ino, _pread(fd, 64, 0)), stat.st_size, stat.st_mtime_ns


class _ForkLock:
	"""A lock that is free again in a forked child, where the thread that held
	it in the parent does not exist."""

	_all = weakref.WeakSet()

	def __init__(self):
		self.reset()
		self._all.add(self)

	def reset(self):
		self._lock = threading.Lock()

	def locked(self):
		return self._lock.locked()

	def __enter__(self):
		self._lock.acquire()

	def __exit__(self, *exception):
		self._lock.release()


if hasattr(os, 'register_at_fork'):
	os.register_at_fork(after_in_child=lambda: [lock.reset() for lock in
		list(_ForkLock._all)])


class BigWigReader:
	"""A bigWig file, read many windows at a time on several threads.

	`BigWigReader` reads the per-base values of many windows of the same
	width in one call, straight into a numpy array, float32 unless `dtype`
	says otherwise. It is built for
	loading training data: tens or hundreds of thousands of windows, such as
	1,000 bp around every peak and background region of an experiment.

	The file's header and chromosome tree are read when it is opened, and its
	data index on the first read, after which the index is kept for every
	later read. A read sorts its windows by position, so the order they are
	given in does not matter. It finds the data blocks overlapping each window
	in the index, and works through those blocks in batches of 32 to 256. Each
	batch is read from the file, decompressed and decoded straight into the
	windows' rows of the output. A block that several windows of one batch
	share, because they overlap or repeat, is decompressed once. Batches run
	on up to `n_jobs` threads. The inflater (ISA-L where it is installed, and
	otherwise zlib) and the numba decoder run without the GIL, so the threads
	run in parallel.

	Each base gets the value of the interval that covers it. A base that no
	interval covers gets `missing`, 0 unless given, and a base past the end of
	its chromosome gets `oob`, NaN unless given. An interval whose value is
	NaN is treated as covering nothing, so its bases get `missing` too. These
	are the values pybigtools' `values(chrom, start, end, missing=missing,
	oob=oob)` gives, cast to float32. pyBigWig's `values()` gives NaN where
	no interval covers a base, which `missing=numpy.nan` matches.

	A writer leaves out a chromosome that has no data, so a sample without
	reads on chrY, say, has no chrY in its file. A window on a chromosome the
	file does not have raises, naming the chromosomes, so that a naming
	mismatch (1 against chr1) does not go unnoticed; with `absent='zero'` it
	is `missing` throughout.

	bigWigs with bedGraph, varStep and fixedStep sections are read, whether
	compressed or not. Anything else raises a ValueError rather than being
	guessed at:

		- a file that is not a little-endian bigWig, such as a bigBed or a
		  big-endian bigWig;
		- a chromosome tree or data index that is corrupt, or cut short by a
		  truncated file;
		- a data index whose entries are unsorted or span two chromosomes;
		- a window that starts before 0 or ends past 2**32 - 1;
		- a window overlapping a data block that cannot be decompressed, that
		  holds a section of another type, or whose intervals are unsorted,
		  overlap each other or those of a neighbouring block, or lie outside
		  the block's index entry. Overlapping intervals give a base two
		  values, and readers disagree on which to report: pybigtools sums
		  them.

	A `BigWigReader` holds no open file between reads, and one object can be
	read from several Python threads at once. It can be pickled, so it can be
	part of a PyTorch Dataset read by DataLoader workers.


	Parameters
	----------
	path: str or os.PathLike
		The path to a bigWig file.


	Attributes
	----------
	path: str
		The path the file was opened from.

	chrom_sizes: dict
		The length of each chromosome, keyed by its name, in the order of the
		file's chromosome tree.
	"""

	def __init__(self, path: str | os.PathLike):
		self.path = os.fspath(path)

		with open(self.path, 'rb') as handle:
			header = handle.read(64)
			# After the handle's read, since where there is no pread, finding
			# the identity moves the file's position.
			self._identity = _file_identity(handle.fileno())
			handle.seek(64)
			if len(header) < 64:
				raise ValueError("{} is not a bigWig file.".format(self.path))

			magic = struct.unpack('<I', header[:4])[0]
			if magic == _BIGBED_MAGIC:
				raise ValueError("{} is a bigBed file; figwig reads bigWig "
					"files.".format(self.path))
			if struct.unpack('>I', header[:4])[0] in (_BIGWIG_MAGIC, _BIGBED_MAGIC):
				raise ValueError("{} is a big-endian file, which figwig does not "
					"read.".format(self.path))
			if magic != _BIGWIG_MAGIC:
				raise ValueError("{} is not a bigWig file.".format(self.path))
			if sys.byteorder != 'little':
				raise ValueError("figwig reads bigWig files only on little-endian "
					"machines.")

			(_, _, _, chrom_tree, _, data_index, _, _, _, _, self._buffer_size,
				_) = struct.unpack('<IHHQQQHHQQIQ', header)

			self._data_index = data_index
			self._chroms = self._read_chrom_tree(handle, chrom_tree)

		self.chrom_sizes = {name: length for name, (_, length) in
			self._chroms.items()}
		self._index = None
		self._index_lock = _ForkLock()
		# A later chdir must not change which file a read opens.
		if not os.path.isabs(self.path):
			self.path = os.path.join(os.getcwd(), self.path)

	def __repr__(self):
		return "BigWigReader('{}', {} chromosomes)".format(self.path,
			len(self.chrom_sizes))

	def _check_same(self, fd):
		"""Raise if the file open as `fd` is not the one whose chromosome tree
		and index the reader holds, which would place its windows wrongly."""

		# A file only cut short is left to the read, which fails on the blocks
		# it no longer holds.
		same, size, mtime = _file_identity(fd)
		if same != self._identity[0] or (size >= self._identity[1] and (size,
				mtime) != self._identity[1:]):
			raise ValueError("{} has been replaced or rewritten since this reader "
				"opened it; open it again.".format(self.path))

	def __getstate__(self):
		# The lock cannot be pickled, and a copy needs its own. The index, if
		# it has been read, goes with the copy, so that a DataLoader worker
		# that receives one does not read it again.
		state = self.__dict__.copy()
		del state['_index_lock']
		state.pop('_pinned', None)
		return state

	def __setstate__(self, state):
		self.__dict__.update(state)
		self._index_lock = _ForkLock()

	def _read_chrom_tree(self, handle, offset):
		"""The chromosome B+ tree, as {name: (chromosome id, length)}.

		Every node is checked against the length of the file before it is
		read, so that a corrupt count or key size cannot ask for more bytes
		than the file holds.
		"""

		error = "The chromosome tree of {} cannot be read".format(self.path)
		file_size = os.fstat(handle.fileno()).st_size
		if offset + 32 > file_size:
			raise ValueError(error + ".")

		handle.seek(offset)
		data = handle.read(32)

		magic, _, key_size, value_size, _, _ = struct.unpack('<IIIIQQ', data)
		if magic != _CHROM_TREE_MAGIC or value_size != 8:
			raise ValueError(error + ".")

		chroms, nodes, seen = {}, [offset + 32], set()
		while nodes:
			node = nodes.pop()
			if node in seen:
				raise ValueError(error + ": it has a cycle.")

			seen.add(node)
			if node + 4 > file_size:
				raise ValueError(error + ": the file ends inside it.")

			handle.seek(node)
			is_leaf, _, count = struct.unpack('<BBH', handle.read(4))
			if node + 4 + count * (key_size + 8) > file_size:
				raise ValueError(error + ": the file ends inside it.")

			data = handle.read(count * (key_size + 8))
			children = []
			for k in range(count):
				item = data[k * (key_size + 8): (k + 1) * (key_size + 8)]
				if is_leaf:
					try:
						name = item[:key_size].rstrip(b'\0').decode()
					except UnicodeDecodeError:
						raise ValueError(error + ": a chromosome name is not "
							"UTF-8.") from None

					chroms[name] = struct.unpack('<II', item[key_size:])
				else:
					children.append(struct.unpack('<Q', item[key_size:])[0])

			# Children go on the stack last first, so that the leaves, and the
			# chromosomes in them, are read in the tree's order.
			nodes.extend(children[::-1])

		return chroms

	def _read_index(self):
		"""The data blocks in file order, from the R-tree.

		Each entry of the R-tree's leaves gives a block's range, from
		(chromosome, start) to (chromosome, end), and its offset and size in
		the file. Each entry must be on one chromosome, and both the starts
		and the ends of the entries must be sorted, so that the blocks
		overlapping a window can be found by binary search.

		Neighbouring entries may overlap. pyBigWig writes some fixedStep
		blocks whose entry ends a few bases past the block's last interval,
		into the next block's range, though no two intervals overlap.
		`_read_windows` checks the intervals themselves.

		A file whose header points to no data index, at offset 0, holds no
		data: `BigWigWriter` writes one for a track with no values, as
		`fw2bw` does for an empty track, and every window of it reads as
		`missing`.
		"""

		error = "The data index of {} cannot be read".format(self.path)
		if self._data_index == 0:
			empty = numpy.zeros(0, dtype=numpy.int64)
			return {'starts': empty, 'ends': empty, 'chroms': empty, 'bases':
				numpy.zeros((0, 2), dtype=numpy.int64), 'offsets': empty,
				'sizes': empty}
		try:
			with open(self.path, 'rb') as handle:
				fd = handle.fileno()
				self._check_same(fd)
				file_size = os.fstat(fd).st_size
				magic = struct.unpack('<I', _pread(fd, 4, self._data_index))[0]
				if magic != _INDEX_MAGIC:
					raise ValueError(error + ".")

				leaves, nodes, seen = [], [self._data_index + 48], set()
				while nodes:
					offset = nodes.pop()
					if offset in seen:
						raise ValueError(error + ": it has a cycle.")

					seen.add(offset)
					is_leaf, _, count = struct.unpack('<BBH', _pread(fd, 4,
						offset))
					size = 32 if is_leaf else 24
					data = _pread(fd, count * size, offset + 4)
					if len(data) != count * size:
						raise ValueError(error + ": the file ends inside it.")

					if is_leaf:
						leaves.append(numpy.frombuffer(data, dtype=_LEAF_TYPE))
					else:
						children = numpy.frombuffer(data, dtype='<u8').reshape(
							count, 3)[:, 2]
						nodes.extend(children[::-1].tolist())
		except (OSError, struct.error, OverflowError) as e:
			raise ValueError(error + ": {}".format(e)) from e

		leaves = numpy.concatenate(leaves) if leaves else numpy.empty(0,
			dtype=_LEAF_TYPE)

		# Checked before the uint64 offsets and sizes become int64, where 2**63
		# and more would turn negative.
		size = numpy.uint64(file_size)
		if ((leaves['size'] > size) | (leaves['offset'] > size -
				numpy.minimum(leaves['size'], size))).any():
			raise ValueError(error + ": a data block lies past the end of the "
				"file, which may be truncated.")

		chroms = leaves['start_chrom'].astype(numpy.int64)
		starts = (chroms << 32) | leaves['start'].astype(numpy.int64)
		ends = (leaves['end_chrom'].astype(numpy.int64) << 32) | \
			leaves['end'].astype(numpy.int64)

		if (leaves['end_chrom'] != leaves['start_chrom']).any():
			raise ValueError(error + ": a data block spans two chromosomes.")
		if (ends < starts).any():
			raise ValueError(error + ": a data block ends before it starts.")

		# Some writers lay the blocks of chr1, chr2, ... chr10 out in that order
		# while the chromosome ids run chr1, chr10, chr2, so the leaves are put
		# in id order here; the blocks of one chromosome must still be sorted.
		if (starts[1:] < starts[:-1]).any():
			order = numpy.argsort(starts, kind='stable')
			leaves, chroms, starts, ends = leaves[order], chroms[order], \
				starts[order], ends[order]
		if (ends[1:] < ends[:-1]).any():
			raise ValueError(error + ": its data blocks are unsorted.")

		return {'starts': starts, 'ends': ends, 'chroms': chroms,
			'bases': numpy.stack([leaves['start'], leaves['end']], axis=1).astype(
				numpy.int64),
			'offsets': leaves['offset'].astype(numpy.int64),
			'sizes': leaves['size'].astype(numpy.int64)}

	def _get_index(self):
		with self._index_lock:
			if self._index is None:
				self._index = self._read_index()

		return self._index

	def read(self, chroms: str | list[str] | numpy.ndarray, starts: list[int] |
		numpy.ndarray, width: int, *, out: numpy.ndarray | None = None,
		n_jobs: int = 8, missing: float = 0.0, keep_nan: bool = False,
		oob: float = numpy.nan, engine: str = 'auto', dtype=None,
		cast: str = 'raise', return_counts: bool = False,
		device: str | int | None = None, absent: str = 'raise'
		) -> numpy.ndarray | tuple:
		"""Read the per-base values of many windows of one width.

		Window j covers [starts[j], starts[j] + width) on chroms[j], and its
		values are written into row j of the output, whatever order the
		windows are given in. The windows may overlap or repeat.

		The result does not depend on `n_jobs`. Passing `out` reuses an array
		from one read to the next, which a data loader can do to avoid
		allocating a new one for every batch.

		A bigWig holds float32 values, which are returned as float32 unless
		`dtype` asks for another type. Each value is stored in that type as
		it is decoded, so a read into uint16 takes half the memory of a read
		into float32, and no float32 copy of the values is made; `cast` says
		what happens to a value the type does not hold. Reads of figwig files
		take the same arguments.


		Parameters
		----------
		chroms: str, list of str, or numpy.ndarray of str
			The chromosome of each window, or one name for every window. A
			window on a chromosome that is not one of `self.chrom_sizes` raises
			unless `absent='zero'`.

		starts: list of int or numpy.ndarray of int, shape=(n,)
			The start of each window, inclusive and base-0. Every window must
			start at 0 or later, and its end, start + width, must be at most
			2**32 - 1. A window may run past the end of its chromosome, and
			the bases past it are `oob`.

		width: int
			The length of every window, in bases. Must be at least 1.

		out: numpy.ndarray, shape=(n, width), or None, optional
			A writeable, C-contiguous array of `dtype` to write the values into,
			which is returned. If None, a new array is returned. Default is
			None.

		n_jobs: int, optional
			The largest number of threads to decompress and decode data blocks
			on, or -1 for as many as there are CPUs that this process may run
			on. Default is 8.

		missing: float, optional
			The value of a base that no interval covers, or that an interval
			whose value is NaN covers, and of every base of a window on a
			chromosome the file does not have. It is cast to float32. Pass
			numpy.nan to tell these bases apart from a measured 0, as
			pyBigWig's `values()` does. Default is 0.0.

		keep_nan: bool, optional
			Whether a base that an interval whose value is NaN covers is NaN,
			as pyBigWig gives it, rather than `missing`. Default is False.

		oob: float, optional
			The value of a base past the end of its chromosome, as pybigtools'
			`values(oob=)` takes it. It is cast to float32. Pass 0.0 to read
			windows that run off a chromosome's end as no signal there.
			Default is numpy.nan.


		engine: str, optional
			What inflates the data blocks: 'isal', ISA-L, which needs the
			isal package, in figwig's `isal` extra; 'zlib'; or 'auto', ISA-L
			where it can be called without the GIL and zlib otherwise. Each
			gives the same values. Default is 'auto'.

		dtype: numpy dtype or None, optional
			The type of the output: an integer type, float16, float32 or
			float64. None is float32, the type the file holds. Default is None.

		cast: str, optional
			What a value the output's type does not hold does: 'raise', which
			raises for an integer type before reading, and after reading for a
			value beyond the range of float16, or 'round', which caps it to the
			type's range and rounds it to the nearest value the type holds,
			ties to even. NaN and infinities are kept in a float type; an
			integer type caps an infinity and holds no NaN, so `missing`, and
			`oob` where a window runs past its chromosome's end, must be
			numbers and `keep_nan` False. Default is 'raise'.

		return_counts: bool, optional
			Whether to return the number of bases whose value was capped and
			the number whose value was rounded, with the output. Default is
			False.

		device: str, int or None, optional
			'cuda', 'cuda:N' or a device index to land the output in that GPU's
			memory as a `cupy.ndarray`, which PyTorch takes through
			`torch.from_dlpack`; needs CuPy, the `cuda` extra. The file is read
			on the CPU into a pinned host buffer, kept on the reader for the
			next read of the same shape, and copied, and the device's stream is
			synchronized before the array is returned. `out` must then be a
			cupy array. Default is None, a numpy array in host memory.

		absent: str, optional
			What a window on a chromosome the file does not have gives: 'raise'
			raises a ValueError naming the chromosomes, and 'zero' reads it as
			`missing` throughout. Default is 'raise'.


		Returns
		-------
		out: numpy.ndarray, shape=(n, width)
			The value of every base of every window: the value of the interval
			covering it, `missing` where no interval does, and `oob` past the
			end of the chromosome, in `dtype`.

		n_capped: int
			The bases whose value lay beyond the range of `dtype`, given with
			`return_counts=True`.

		n_rounded: int
			The bases whose value `dtype` did not hold and was rounded, given
			with `return_counts=True`.
		"""

		return _read([self], True, chroms, starts, width, out, n_jobs, missing,
			keep_nan, engine, oob, dtype, cast, return_counts, device,
			absent=absent)

	def _check_absent(self, windows):
		"""Raise if windows are on chromosomes the file does not have.

		A writer leaves out a chromosome that has no data, so a sample without
		reads on chrY, say, has no chrY. A misspelt or differently named
		chromosome (1 against chr1) is absent too, so the message lists some
		of the file's own names.
		"""

		absent = [k for k, name in enumerate(windows.names) if name not in
			self._chroms]
		if len(absent) == 0:
			return

		n = int(numpy.isin(windows.codes, absent).sum())
		if n == 0:
			return
		# Names are quoted, so that an empty name or one with stray spaces can
		# be told from the name it resembles.
		shown = ", ".join(repr(windows.names[k]) for k in absent[:10])
		if len(absent) > 10:
			shown += ", and {} more".format(len(absent) - 10)

		raise ValueError("{} windows are on chromosomes not in {}: {}. Its "
			"chromosomes include {}. Pass absent='zero' to read them as `missing`."
			.format(n, self.path, shown, ", ".join(repr(name) for name in
			list(self.chrom_sizes)[:3])))

	def _read_blocks(self, fd, leaves, index, decoder):
		"""Read and decompress data blocks into one array of 32-bit words.

		Returns the words and a (len(leaves), 6) array of each block's first
		and last word, its index entry's chromosome, start and end, and 1 if
		it was read or 0 if it could not be.

		The compressed blocks are read with one positional read per run of
		adjacent blocks, into one array, and `decoder` inflates them without
		the GIL. The blocks it leaves are inflated by its `decompress`, with
		the same result. `decoder` is None for a file that is not compressed.
		"""

		offsets, sizes = index['offsets'][leaves], index['sizes'][leaves]

		# Blocks in a run are adjacent in the file, so each run is read to
		# the positions its blocks have when they are packed end to end. A
		# block that the file ends inside is not read.
		ends = numpy.cumsum(sizes)
		starts = ends - sizes
		data = numpy.empty(int(sizes.sum()), dtype=numpy.uint8)
		breaks = numpy.flatnonzero(offsets[1:] != offsets[:-1] + sizes[:-1]) + 1
		breaks = [0] + breaks.tolist() + [len(leaves)] if len(leaves) > 0 else []
		read = numpy.ones(len(leaves), dtype=numpy.int64)
		for r0, r1 in pairwise(breaks):
			position, end = int(starts[r0]), int(ends[r1 - 1])
			got = _pread_into(fd, data[position:end], int(offsets[r0]))
			read[r0:r1][ends[r0:r1] > position + got] = 0

		zeros = numpy.zeros(len(leaves), dtype=numpy.int64)
		blocks = numpy.stack([zeros, zeros, index['chroms'][leaves],
			index['bases'][leaves, 0], index['bases'][leaves, 1], read], axis=1)

		used = None
		if decoder is not None:
			buffer = numpy.empty(len(leaves) * min(self._buffer_size,
				_MAX_BLOCK_BYTES), dtype=numpy.uint8)
			used = decoder.inflate(data, starts, sizes, buffer, blocks)
		if used is None:
			used, buffer = 0, numpy.empty(0, dtype=numpy.uint8)
			blocks[:, 5] *= 2

		parts, position = [], used
		for k in numpy.flatnonzero(blocks[:, 5] == 2).tolist():
			raw = data[starts[k]:ends[k]]
			try:
				block = raw.tobytes() if decoder is None else decoder.decompress(raw)
			except zlib.error:
				block = b''

			if len(block) % 4 != 0 or len(block) == 0:
				blocks[k, 5] = 0
				continue

			blocks[k, 0], blocks[k, 1], blocks[k, 5] = position // 4, (position +
				len(block)) // 4, 1
			position += len(block)
			parts.append(block)

		words = buffer[:used]
		if len(parts) > 0:
			words = numpy.concatenate([words, numpy.frombuffer(b''.join(parts),
				dtype=numpy.uint8)])

		return words.view(numpy.uint32), blocks


def _cpu_count():
	"""The number of CPUs this process may run on."""

	if hasattr(os, 'sched_getaffinity'):
		return len(os.sched_getaffinity(0))

	return os.cpu_count() or 1


def _check_n_jobs(n_jobs):
	"""The `n_jobs` argument as a number of threads."""

	if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, numpy.integer)):
		raise TypeError("n_jobs must be an integer.")
	if n_jobs == -1:
		return _cpu_count()
	if n_jobs < 1:
		raise ValueError("n_jobs must be at least 1, or -1 for every CPU.")

	return int(n_jobs)


def _check_missing(missing, name='missing'):
	"""The `missing` argument, or another named `name`, as a float32."""

	if isinstance(missing, bool) or not isinstance(missing, (int, float,
			numpy.integer, numpy.floating)):
		raise TypeError("{} must be a number, not {}.".format(name,
			type(missing).__name__))

	return numpy.float32(missing)


def _chrom_codes(chroms, n):
	"""The `chroms` argument, one name per start or one for all n, as the
	names it holds and the position of each start's name among them."""

	# str(), so that a numpy string, such as one element of an array of
	# names, is quoted as a name in messages rather than as np.str_('chr1').
	if isinstance(chroms, str):
		return [str(chroms)], numpy.zeros(n, dtype=numpy.int64)

	chroms = numpy.asarray(chroms, dtype=str)
	if chroms.shape != (n,):
		raise ValueError("chroms must have one name per start, or be a single "
			"name.")

	names, codes = numpy.unique(chroms, return_inverse=True)
	return names.tolist(), codes


class _Windows:
	"""The windows of a read, with their arguments checked.

	`names` are the chromosome names the windows are on, `codes` each
	window's position in `names`, and `starts` each window's start as an
	int64. Windows that start before 0 or end past 2**32 - 1 are found here
	and raised on by `check_range`, which comes after the check that every
	chromosome is in the file.
	"""

	def __init__(self, chroms, starts, width):
		if isinstance(width, bool) or not isinstance(width, (int, numpy.integer)):
			raise TypeError("width must be an integer.")
		if width < 1:
			raise ValueError("width must be at least 1.")

		starts = numpy.asarray(starts)
		if starts.ndim != 1:
			raise ValueError("starts must be one-dimensional: give one per window, "
				"as a list or array.")
		if starts.dtype.kind not in 'iu' and len(starts) > 0:
			raise TypeError("starts must be integers, not {}.".format(starts.dtype))

		# Windows must end at or before 2**32 - 1. This is checked on the
		# starts as given, comparing each with 2**32 - 1 - width rather than
		# adding width to it, so that neither a uint64 of 2**63 or more nor
		# an int64 close to it overflows into a value that passes.
		n, width, limit = len(starts), int(width), 2**32 - 1 - int(width)
		self._bad = numpy.flatnonzero((starts < 0) | (starts > limit)) if \
			limit >= 0 else numpy.arange(n)
		self._given = starts

		names, codes = _chrom_codes(chroms, n)
		self.n, self.width = n, width
		self.names, self.codes = names, codes
		self.starts = starts.astype(numpy.int64)
		self._order = None

	def order(self, ids, present):
		"""The windows `present`, sorted by chromosome id and start. The last
		order is kept, since the files of a read mostly number their
		chromosomes alike."""

		last = self._order
		if last is None or not numpy.array_equal(last[0], ids):
			last = self._order = ids, present[numpy.lexsort((self.starts[present],
				ids[present]))]
		return last[1]

	def describe(self, j):
		"""Window j as chrom:start-end."""

		start = int(self._given[j])
		return "{}:{}-{}".format(self.names[self.codes[j]], start, start +
			self.width)

	def check_range(self):
		if len(self._bad) > 0:
			raise ValueError("{} windows start before 0 or end past 2**32 - 1, "
				"such as {}.".format(len(self._bad), self.describe(self._bad[0])))


class _Read:
	"""One file's share of a read: its windows, sorted into batches.

	The windows are sorted by position and matched to the data blocks of the
	file that they overlap, and split into batches by their first block.
	`jobs` is this file's share of the read's threads, which may be a
	fraction.

	`run(k)` reads batch k into channel `signal` of the windows' rows of
	`out`, of shape (n, channels, width), from the file opened by `open`.
	`finish` raises if any window could not be read.

	Windows on a chromosome the file does not have are filled with `missing`
	here and left out of the batches. Without the chromosome's length there
	is no end past which their bases would be `oob`.
	"""

	def __init__(self, bigwig, windows, out, signal, missing, decoder,
		keep_nan=False, oob=numpy.float32(numpy.nan), conversion=None, jobs=1):
		self.bigwig, self.windows = bigwig, windows
		self.signal, self.keep_nan = signal, keep_nan
		if conversion is None:
			conversion = _Conversion(numpy.dtype(numpy.float32))
		self.conversion = conversion
		self.out = conversion.kernel_out(out)
		self.missing, missing_capped, missing_rounded = conversion.store(missing)
		self.oob = conversion.store(oob)[0]
		self.fill_flags = conversion.flags(missing, oob)

		index = bigwig._get_index()
		names, codes, starts = windows.names, windows.codes, windows.starts
		chroms = [bigwig._chroms.get(name, (-1, 0)) for name in names]
		ids = numpy.array([chrom[0] for chrom in chroms], dtype=numpy.int64)[codes]
		sizes = numpy.array([chrom[1] for chrom in chroms],
			dtype=numpy.int64)[codes]

		present = numpy.flatnonzero(ids >= 0)
		absent = ids < 0
		self.out[absent, signal] = self.missing
		n_absent = int(absent.sum()) * windows.width
		self.absent_counts = (n_absent * int(missing_capped), n_absent * int(
			missing_rounded))
		order = windows.order(ids, present)
		n = len(order)

		# The blocks [lo, hi) overlap a window: those that end after it starts
		# and start before it ends. The starts and the ends of the index
		# entries are each sorted, so both bounds are binary searches.
		keys = (ids[order] << 32) | starts[order]
		lo = numpy.searchsorted(index['ends'], keys, side='right')
		hi = numpy.searchsorted(index['starts'], keys + windows.width,
			side='left')
		hi = numpy.maximum(lo, hi)

		# The blocks any window needs, and each window's blocks as positions
		# in that list. Windows are split into batches by their first block.
		n_blocks = len(index['starts'])
		cover = numpy.cumsum(numpy.bincount(lo, minlength=n_blocks + 1) -
			numpy.bincount(hi, minlength=n_blocks + 1))
		needed = numpy.flatnonzero(cover[:n_blocks] > 0)
		lo, hi = numpy.searchsorted(needed, lo), numpy.searchsorted(needed, hi)

		batch = lo // min(_BATCH_BLOCKS, max(_MIN_BATCH_BLOCKS, math.ceil(len(needed) /
			jobs)))
		self.index, self.needed, self.order = index, needed, order
		self.rows = numpy.stack([lo, hi, starts[order], sizes[order], order],
			axis=1)
		self.bounds = numpy.append(numpy.flatnonzero(numpy.diff(batch,
			prepend=-1)), n).tolist()
		self.n_batches = len(self.bounds) - 1
		self.counts = numpy.zeros((self.n_batches, 2), dtype=numpy.int64)
		self.failed = numpy.zeros(n, dtype=numpy.bool_)
		self.decoder = decoder if bigwig._buffer_size > 0 else None
		self.fd = None

	def open(self):
		# The file is opened when its first batch runs and closed when its last
		# one ends, so that a read of thousands of files holds about `n_jobs`
		# descriptors, as batches are handed out in file order. Every batch of
		# a file shares its fd, read without moving its position where there
		# is pread.
		self.fd = None
		self.pending = self.n_batches
		self.lock = threading.Lock()

	def _acquire(self):
		with self.lock:
			if self.fd is None:
				# Windows opens a file in text mode unless asked for binary, and
				# has O_BINARY to ask; elsewhere it does not exist.
				try:
					self.fd = os.open(self.bigwig.path, os.O_RDONLY | getattr(os,
						'O_BINARY', 0))
				except OSError as error:
					if error.errno not in (errno.EMFILE, errno.ENFILE):
						raise
					raise OSError(error.errno, "too many open files to read {}: the "
						"process or the system is at its limit of open files (raise "
						"it with `ulimit -n`, or use fewer threads or files at a "
						"time)".format(self.bigwig.path)) from error
				try:
					self.bigwig._check_same(self.fd)
				except ValueError:
					os.close(self.fd)
					self.fd = None
					raise
			return self.fd

	def _done(self):
		with self.lock:
			self.pending -= 1
			if self.pending == 0 and self.fd is not None:
				os.close(self.fd)
				self.fd = None

	def close(self):
		with self.lock:
			if self.fd is not None:
				os.close(self.fd)
				self.fd = None

	def run(self, k):
		w0, w1 = self.bounds[k], self.bounds[k + 1]
		b0, b1 = int(self.rows[w0, 0]), int(self.rows[w0:w1, 1].max())
		try:
			words, blocks = self.bigwig._read_blocks(self._acquire(),
				self.needed[b0:b1], self.index, self.decoder)
		finally:
			self._done()
		local = self.rows[w0:w1].copy()
		local[:, :2] -= b0
		c = self.conversion
		_read_windows(words, blocks, local, self.out, self.signal,
			self.failed[w0:w1], self.missing, self.keep_nan, self.oob,
			numpy.int64(c.mode), c.lo, c.hi, c.lo_out, c.hi_out, self.fill_flags,
			self.counts[k])

	def n_changed(self):
		"""The bases capped and the bases rounded, as the read stored them."""

		return (int(self.counts[:, 0].sum()) + self.absent_counts[0],
			int(self.counts[:, 1].sum()) + self.absent_counts[1])

	def finish(self):
		if self.failed.any():
			j = self.order[numpy.flatnonzero(self.failed)[0]]
			raise ValueError("{} windows overlap data blocks that figwig cannot "
				"read in {}: a block that cannot be decompressed, holds a section "
				"that is not bedGraph, varStep or fixedStep, or holds intervals "
				"that are unsorted, overlap, or lie outside its index entry. The "
				"first is {}.".format(int(self.failed.sum()), self.bigwig.path,
				self.windows.describe(j)))


def _past_end(bigwig, windows):
	"""Whether a window on a chromosome of `bigwig` runs past its end."""

	sizes = numpy.array([bigwig._chroms.get(name, (-1, 0))[1] for name in
		windows.names], dtype=numpy.int64)[windows.codes]
	present = numpy.array([name in bigwig._chroms for name in windows.names],
		dtype=bool)[windows.codes]
	return bool((windows.starts[present] + windows.width > sizes[present]).any())


def _read(bigwigs, single, chroms, starts, width, out, n_jobs, missing,
	keep_nan=False, engine='auto', oob=numpy.nan, dtype=None, cast='raise',
	return_counts=False, device=None, absent='raise'):
	"""Read windows from one or more open bigWigs into one array.

	With `single`, `bigwigs` holds one BigWigReader and the output has shape
	(n, width); otherwise it has shape (n, len(bigwigs), width), and channel
	i holds the values from bigwigs[i]. Every file's batches run on one
	pool of threads, which store each value in the output's dtype as they
	decode it. This is called by `BigWigReader.read` and `read_bigwig`.
	"""

	decoder = _decoder(engine)
	n_jobs = _check_n_jobs(n_jobs)
	missing = _check_missing(missing)
	oob = _check_missing(oob, 'oob')
	cast = _check_cast(cast)
	if absent not in ('raise', 'zero'):
		raise ValueError("absent must be 'raise' or 'zero', not {!r}.".format(
			absent))
	dtype = numpy.dtype(numpy.float32) if dtype is None else _check_dtype(dtype)
	windows = _Windows(chroms, starts, width)
	n, width = windows.n, windows.width

	shape = (n, width) if single else (n, len(bigwigs), width)
	if device is not None:
		from ._cuda import _read_bigwig_on_device
		# The same read into a pinned host array.
		return _read_bigwig_on_device(bigwigs[0], device, shape, dtype, out,
			lambda host: _read(bigwigs, single, chroms, starts, width, host,
				n_jobs, missing, keep_nan, engine, oob, dtype, cast, return_counts,
				absent=absent))
	if out is None:
		out = numpy.empty(shape, dtype=dtype)
	elif not isinstance(out, numpy.ndarray):
		raise TypeError("out must be a numpy array, not {}.".format(
			type(out).__name__))
	elif out.shape != shape or out.dtype != dtype or \
			not out.flags['C_CONTIGUOUS'] or not out.flags['WRITEABLE']:
		raise ValueError("out must be a writeable, C-contiguous {} array "
			"of shape {}; pass dtype= to read as another type.".format(dtype,
			shape))

	conversion = _Conversion(dtype)
	if conversion.mode == _INTEGER:
		if cast == 'raise':
			raise ValueError("a bigWig holds float32 values, which {} does not "
				"hold exactly; pass cast='round' to cap them to its range and "
				"round them to the nearest integer.".format(dtype))
		if keep_nan:
			raise ValueError("keep_nan=True keeps NaN, which {} does not hold."
				.format(dtype))
		if numpy.isnan(missing):
			raise ValueError("missing is nan, which {} does not hold; pass a "
				"number.".format(dtype))

	if n == 0:
		return (out, 0, 0) if return_counts else out

	windows.check_range()
	if absent == 'raise':
		for bigwig in bigwigs:
			bigwig._check_absent(windows)

	out3 = out.reshape(n, 1, width) if single else out
	if conversion.mode == _INTEGER and numpy.isnan(oob):
		# oob is stored only where a window runs past its chromosome's end,
		# which is checked before anything is written into `out`.
		if any(_past_end(bigwig, windows) for bigwig in bigwigs):
			raise ValueError("oob is nan, which {} does not hold, and some "
				"windows run past the end of their chromosome; pass oob=0.0 or "
				"another number.".format(dtype))
		reads = [_Read(bigwig, windows, out3, i, missing, decoder, keep_nan,
			numpy.float32(0), conversion, n_jobs / len(bigwigs)) for i, bigwig in enumerate(bigwigs)]
	else:
		reads = [_Read(bigwig, windows, out3, i, missing, decoder, keep_nan,
			oob, conversion, n_jobs / len(bigwigs)) for i, bigwig in enumerate(bigwigs)]

	_run(reads, n_jobs)

	n_capped = sum(read.n_changed()[0] for read in reads)
	n_rounded = sum(read.n_changed()[1] for read in reads)
	if conversion.mode == _HALF and cast == 'raise' and n_capped > 0:
		raise ValueError("{} values read lie beyond +-65504, which float16 does "
			"not hold; pass cast='round' to cap them.".format(n_capped))

	return (out, n_capped, n_rounded) if return_counts else out


class _ZlibDecoder:
	"""Inflates data blocks with zlib's uncompress(), without the GIL, where
	its library loads. Blocks it cannot inflate, and every block where it
	does not load, go to zlib.decompress."""

	kernel = staticmethod(_inflate_blocks)
	decompress = staticmethod(zlib.decompress)

	def __init__(self):
		self.functions = _zlib_uncompress()

	def inflate(self, data, starts, sizes, buffer, blocks):
		"""Inflate blocks into `buffer`, returning the bytes used, or None to
		leave every block to `decompress`."""

		if self.functions is None:
			return None

		function, ulong = self.functions
		return self.kernel(function, data, starts, sizes, buffer, blocks,
			numpy.zeros(1, dtype=ulong))


def _decoder(engine):
	"""The decoder for `engine`: 'zlib', 'isal', or 'auto', which is ISA-L
	where it can be called without the GIL, and zlib otherwise."""

	if engine == 'zlib':
		return _ZlibDecoder()
	if engine not in ('auto', 'isal'):
		raise ValueError("engine must be 'auto', 'zlib' or 'isal', not {!r}."
			.format(engine))

	from ._isal import _isal_decoder
	return _isal_decoder(required=engine == 'isal') or _ZlibDecoder()


_POOL = None
_POOL_LOCK = _ForkLock()


def _shared_pool(n_threads):
	"""A thread pool of at least `n_threads` threads, kept between reads,
	since a converter's thousands of reads each started and joined their
	own; made again in a process that forked with one."""

	global _POOL
	with _POOL_LOCK:
		if _POOL is None or _POOL[0] != os.getpid() or _POOL[1] < n_threads:
			_POOL = (os.getpid(), n_threads, ThreadPoolExecutor(n_threads))
		return _POOL[2]


def _run(reads, n_jobs):
	"""Run every batch of every read, on up to `n_jobs` threads.

	A batch is read on this thread first when the decoder, or the inflater
	that a compressed file needs, has not been compiled yet, so that each is
	compiled once and before any thread starts. With NUMBA_DISABLE_JIT=1 the
	kernels are plain functions, which have no signatures and need no
	compiling.
	"""

	tasks = [(read, k) for read in reads for k in range(read.n_batches)]
	first = []
	if tasks and not _compiled(_read_windows):
		first.append(tasks[0])

	# A decoder whose library did not load, as zlib's or ISA-L's may not on
	# Windows, leaves every block to its decompress and is never compiled.
	compressed = [task for task in tasks if task[0].decoder is not None and
		task[0].decoder.functions is not None]
	if compressed and not _compiled(compressed[0][0].decoder.kernel) and \
			compressed[0] not in first:
		first.append(compressed[0])

	rest = [task for task in tasks if task not in first]
	try:
		for read in reads:
			read.open()

		for read, k in first:
			read.run(k)

		if n_jobs == 1 or len(rest) <= 1:
			for read, k in rest:
				read.run(k)
		else:
			# Each share takes the next batch as it finishes one, so that the
			# pool, which may be larger, runs at most n_jobs at once; every
			# share ends before the files are closed, and a failure stops
			# the others taking more.
			n_threads = min(n_jobs, len(rest))
			batches = iter(rest)
			lock = threading.Lock()
			failed = []

			def share():
				while not failed:
					with lock:
						task = next(batches, None)
					if task is None:
						return
					try:
						task[0].run(task[1])
					except BaseException:
						failed.append(True)
						raise

			pool = _shared_pool(n_threads)
			futures = [pool.submit(share) for _ in range(n_threads)]
			try:
				wait(futures)
			except BaseException:
				# An interrupt here stops the shares, which end before the
				# files are closed.
				failed.append(True)
				wait(futures)
				raise
			for future in futures:
				future.result()
	finally:
		for read in reads:
			read.close()

	for read in reads:
		read.finish()


def read_bigwig(bigwigs: str | os.PathLike | BigWigReader | list | tuple,
	chroms: str | list[str] | numpy.ndarray, starts: list[int] | numpy.ndarray,
	width: int, *, out: numpy.ndarray | None = None, n_jobs: int = 8,
	missing: float = 0.0, keep_nan: bool = False, oob: float = numpy.nan,
	engine: str = 'auto', dtype=None, cast: str = 'raise',
	return_counts: bool = False, device: str | int | None = None,
	absent: str = 'raise') -> numpy.ndarray | tuple:
	"""Read the per-base values of many windows of one width from bigWigs.

	Given one bigWig, this reads the windows as `BigWigReader.read` does, into
	an array of shape (n, width). Given a list of them, such as the plus and
	minus strands of a stranded assay or one track per task of a model, it
	reads every file into one array of shape (n, len(bigwigs), width), in
	which channel i holds the values from bigwigs[i]. That is the
	(batch, channels, length) layout that sequence models take, and reading
	into it directly costs neither a stack of one array per file nor the
	memory for both. The batches of every file run on one pool of up to
	`n_jobs` threads.

	A path is opened, and its data index read, on every call. To read the
	same files more than once, as a data loader does, open them with
	`BigWigReader` and pass those, which keep their indexes.

	Each file is read as `BigWigReader.read` describes: a window on a
	chromosome that one file does not have raises, unless `absent='zero'`,
	which gives `missing` throughout in that file's channel.


	Parameters
	----------
	bigwigs: str, os.PathLike, BigWigReader, or list or tuple of these
		One bigWig, or several, as paths or as open `BigWigReader` objects.

	chroms: str, list of str, or numpy.ndarray of str
		The chromosome of each window, or one name for every window.

	starts: list of int or numpy.ndarray of int, shape=(n,)
		The start of each window, inclusive and base-0.

	width: int
		The length of every window, in bases.

	out: numpy.ndarray or None, optional
		A writeable, C-contiguous array of `dtype` to write the values into,
		of shape (n, width) for one bigWig and (n, len(bigwigs), width) for a
		list. Default is None.

	n_jobs: int, optional
		The largest number of threads to use, or -1 for one per CPU. Default
		is 8.

	missing: float, optional
		The value of a base that no interval covers, and of every base of a
		window on a chromosome a file does not have. Default is 0.0.

	keep_nan: bool, optional
		Whether a base that an interval whose value is NaN covers is NaN
		rather than `missing`; see `BigWigReader.read`. Default is False.

	oob: float, optional
		The value of a base past the end of its chromosome; see
		`BigWigReader.read`. Default is numpy.nan.


	engine: str, optional
		What inflates the data blocks: 'isal', 'zlib' or 'auto', as for
		`BigWigReader.read`. Default is 'auto'.

	dtype: numpy dtype or None, optional
		The type of the output, None for float32; see `BigWigReader.read`.
		Default is None.

	cast: str, optional
		What a value `dtype` does not hold does, 'raise' or 'round'; see
		`BigWigReader.read`. Default is 'raise'.

	return_counts: bool, optional
		Whether to return the bases capped and the bases rounded, summed over
		every file; see `BigWigReader.read`. Default is False.
	device: str, int or None, optional
		A GPU to land the output on, as a `cupy.ndarray`; see
		`BigWigReader.read`. The pinned buffer is kept on the first file's
		reader, so pass readers rather than paths to read in a loop. Default
		is None.

	absent: str, optional
		What a window on a chromosome a file does not have gives, as
		`BigWigReader.read` describes. Default is 'raise'.


	Returns
	-------
	out: numpy.ndarray, shape=(n, width) or (n, len(bigwigs), width)
		The value of every base of every window, as `BigWigReader.read` gives
		it, in `dtype`.

	n_capped: int
		The bases capped, given with `return_counts=True`.

	n_rounded: int
		The bases rounded, given with `return_counts=True`.
	"""

	single = not isinstance(bigwigs, (list, tuple))
	files = [bigwigs] if single else list(bigwigs)
	if len(files) == 0:
		raise ValueError("bigwigs must hold at least one bigWig.")

	for bigwig in files:
		if not isinstance(bigwig, (str, os.PathLike, BigWigReader)):
			raise TypeError("bigwigs must be a path, a BigWigReader, or a list "
				"or tuple of them, not {}.".format(type(bigwig).__name__))

	files = [bigwig if isinstance(bigwig, BigWigReader) else BigWigReader(
		bigwig) for bigwig in files]
	return _read(files, single, chroms, starts, width, out, n_jobs, missing,
		keep_nan, engine, oob, dtype, cast, return_counts, device,
		absent=absent)
