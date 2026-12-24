# kaitai_view_index.py
# Compiled from docs/figwig_view_index.ksy by kaitai-struct-compiler 0.10, then
# re-indented with tabs and its imports split; see tests/test_kaitai.py.
# ruff: noqa

import kaitaistruct
from kaitaistruct import KaitaiStruct
from kaitaistruct import KaitaiStream
from kaitaistruct import BytesIO
import zlib


if getattr(kaitaistruct, 'API_VERSION', (0, 9)) < (0, 9):
	raise Exception("Incompatible Kaitai Struct Python API: 0.9 or later is required, but you have %s" % (kaitaistruct.__version__))

class FigwigViewIndex(KaitaiStruct):
	"""The view index of a figwig file, a file of its own beside it, for viewers
	that read one region at a time: where the region's chunks lie in the figwig
	file, and what each track holds in bins. docs/view_index.rst is the
	normative specification. The figwig file itself is docs/figwig.ksy, which
	does not know of the index. tests/test_view_index.py parses indexes with
	the parser compiled from this file and compares them with the reference
	reader.
	"""
	def __init__(self, _io, _parent=None, _root=None):
		self._io = _io
		self._parent = _parent
		self._root = _root if _root else self
		self._read()

	def _read(self):
		self.magic = self._io.read_bytes(8)
		if not self.magic == b"\x46\x57\x49\x4E\x44\x45\x58\x00":
			raise kaitaistruct.ValidationNotEqualError(b"\x46\x57\x49\x4E\x44\x45\x58\x00", self.magic, self._io, u"/seq/0")
		self.version = self._io.read_u2le()
		self.len_fixed = self._io.read_u2le()
		self.crc = self._io.read_u4le()
		self.len_head = self._io.read_u4le()
		self.n_levels = self._io.read_u4le()
		self.len_index = self._io.read_u8le()
		self.bin = self._io.read_u4le()
		self.page_bins = self._io.read_u4le()
		self.factor = self._io.read_u4le()
		self.tile = self._io.read_u4le()
		self.codec = self._io.read_u4le()
		self.n_groups = self._io.read_u4le()
		self.n_chroms = self._io.read_u4le()
		self.len_chroms = self._io.read_u4le()
		self.header = self._io.read_bytes(128)
		self.groups = []
		for i in range(self.n_groups):
			self.groups.append(FigwigViewIndex.Group(self._io, self, self._root))

		self._raw__raw_chroms = self._io.read_bytes(self.len_chroms)
		self._raw_chroms = zlib.decompress(self._raw__raw_chroms)
		_io__raw_chroms = KaitaiStream(BytesIO(self._raw_chroms))
		self.chroms = FigwigViewIndex.Chroms(self.n_chroms, _io__raw_chroms, self, self._root)

	class PageBody(KaitaiStruct):
		"""A page's fields. An array of bins holds n_bins values for each track, a
		track's bins together. Its u2 are the upper 16 bits of an f4 whose lower
		16 are 0. Bytes past the last field known here belong to fields that a
		later writer added under other bits of "fields", and are ignored.
		"""
		def __init__(self, n_tracks, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.n_tracks = n_tracks
			self._read()

		def _read(self):
			self.n_tiles = self._io.read_u4le()
			self.n_bins = self._io.read_u4le()
			self.n_runs = self._io.read_u4le()
			self.n_chunks = self._io.read_u4le()
			self.fields = self._io.read_u4le()
			self.reserved = self._io.read_u4le()
			self.run_offsets = []
			for i in range(self.n_runs):
				self.run_offsets.append(self._io.read_u8le())

			self.run_firsts = []
			for i in range(self.n_runs):
				self.run_firsts.append(self._io.read_u4le())

			self.sums = []
			for i in range((self.n_tracks * self.n_bins)):
				self.sums.append(self._io.read_u2le())

			self.maxima = []
			for i in range((self.n_tracks * self.n_bins)):
				self.maxima.append(self._io.read_u2le())

			if self.has_minima:
				self.minima = []
				for i in range((self.n_tracks * self.n_bins)):
					self.minima.append(self._io.read_u2le())


			self.kinds = []
			for i in range(self.n_tiles):
				self.kinds.append(self._io.read_u1())

			self._raw_sizes = self._io.read_bytes((4 * self.n_chunks))
			_io__raw_sizes = KaitaiStream(BytesIO(self._raw_sizes))
			self.sizes = FigwigViewIndex.Planes(self.n_chunks, _io__raw_sizes, self, self._root)
			if self.has_counts:
				self._raw_counts = self._io.read_bytes(((4 * self.n_tracks) * self.n_bins))
				_io__raw_counts = KaitaiStream(BytesIO(self._raw_counts))
				self.counts = FigwigViewIndex.Planes((self.n_tracks * self.n_bins), _io__raw_counts, self, self._root)


		@property
		def has_minima(self):
			if hasattr(self, '_m_has_minima'):
				return self._m_has_minima

			self._m_has_minima = (self.fields & 1) != 0
			return getattr(self, '_m_has_minima', None)

		@property
		def has_counts(self):
			if hasattr(self, '_m_has_counts'):
				return self._m_has_counts

			self._m_has_counts = (self.fields & 2) != 0
			return getattr(self, '_m_has_counts', None)


	class Page(KaitaiStruct):
		"""A page, len_page bytes long by the directory, of a group of n_tracks tracks; empty where len_page is 0."""
		def __init__(self, len_page, n_tracks, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.len_page = len_page
			self.n_tracks = n_tracks
			self._read()

		def _read(self):
			if self.len_page > 0:
				self._raw__raw_body = self._io.read_bytes((self.len_page - 4))
				self._raw_body = zlib.decompress(self._raw__raw_body)
				_io__raw_body = KaitaiStream(BytesIO(self._raw_body))
				self.body = FigwigViewIndex.PageBody(self.n_tracks, _io__raw_body, self, self._root)

			if self.len_page > 0:
				self.crc = self._io.read_u4le()



	class Planes(KaitaiStruct):
		"""n u4 with their bytes set apart: the lowest byte of every one, then the
		next byte of each, and so on. "values" puts them together.
		"""
		def __init__(self, n, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.n = n
			self._read()

		def _read(self):
			self.planes = []
			for i in range((4 * self.n)):
				self.planes.append(self._io.read_u1())


		@property
		def values(self):
			if hasattr(self, '_m_values'):
				return self._m_values

			_pos = self._io.pos()
			self._io.seek(0)
			self._m_values = []
			for i in range(self.n):
				self._m_values.append(FigwigViewIndex.PlaneValue(i, self._io, self, self._root))

			self._io.seek(_pos)
			return getattr(self, '_m_values', None)


	class Chrom(KaitaiStruct):
		def __init__(self, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self._read()

		def _read(self):
			self.len_name = self._io.read_u2le()
			self.name = (self._io.read_bytes(self.len_name)).decode(u"UTF-8")
			self.length = self._io.read_u8le()


	class PlaneValue(KaitaiStruct):
		def __init__(self, k, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.k = k
			self._read()

		def _read(self):
			pass

		@property
		def value(self):
			if hasattr(self, '_m_value'):
				return self._m_value

			self._m_value = (((self._parent.planes[self.k] | (self._parent.planes[(self.k + self._parent.n)] << 8)) | (self._parent.planes[(self.k + (2 * self._parent.n))] << 16)) | (self._parent.planes[(self.k + (3 * self._parent.n))] << 24))
			return getattr(self, '_m_value', None)


	class Chroms(KaitaiStruct):
		def __init__(self, n_chroms, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.n_chroms = n_chroms
			self._read()

		def _read(self):
			self.entries = []
			for i in range(self.n_chroms):
				self.entries.append(FigwigViewIndex.Chrom(self._io, self, self._root))



	class Group(KaitaiStruct):
		"""A group's 40-byte entry in the head."""
		def __init__(self, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self._read()

		def _read(self):
			self.directory_offset = self._io.read_u8le()
			self.pages_offset = self._io.read_u8le()
			self.len_pages = self._io.read_u8le()
			self.len_directory = self._io.read_u4le()
			self.directory_crc = self._io.read_u4le()
			self.n_pages = self._io.read_u4le()
			self.n_tracks = self._io.read_u4le()

		@property
		def directory(self):
			if hasattr(self, '_m_directory'):
				return self._m_directory

			_pos = self._io.pos()
			self._io.seek(self.directory_offset)
			self._raw__raw__m_directory = self._io.read_bytes(self.len_directory)
			self._raw__m_directory = zlib.decompress(self._raw__raw__m_directory)
			_io__raw__m_directory = KaitaiStream(BytesIO(self._raw__m_directory))
			self._m_directory = FigwigViewIndex.Directory(self.n_pages, _io__raw__m_directory, self, self._root)
			self._io.seek(_pos)
			return getattr(self, '_m_directory', None)

		@property
		def pages(self):
			"""Every page, from the coarsest level to level 0, by chromosome within a level, then along the chromosome."""
			if hasattr(self, '_m_pages'):
				return self._m_pages

			_pos = self._io.pos()
			self._io.seek(self.pages_offset)
			self._m_pages = []
			for i in range(self.n_pages):
				self._m_pages.append(FigwigViewIndex.Page(self.directory.lengths.values[i].value, self.n_tracks, self._io, self, self._root))

			self._io.seek(_pos)
			return getattr(self, '_m_pages', None)


	class Directory(KaitaiStruct):
		def __init__(self, n_pages, _io, _parent=None, _root=None):
			self._io = _io
			self._parent = _parent
			self._root = _root if _root else self
			self.n_pages = n_pages
			self._read()

		def _read(self):
			self.lengths = FigwigViewIndex.Planes(self.n_pages, self._io, self, self._root)



