# _order.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The chromosomes of a fragments file, read in the order of the sizes.

`_stream` writes each chromosome as the file leaves it, which the figwig
writer takes only in the order of the sizes, and a file is often in another:
chr1, chr10, chr11, ... In a file grouped by chromosome, BGZF or
uncompressed, where each one starts is found by bisecting the file, and its
text is then handed to the readers a chromosome at a time in the order of
the sizes. Every line is read once, whatever the file holds, so a file that
is not grouped is still found out by the reader, which sees a chromosome
come back.
"""

import bisect
import os
import zlib

from .bam2bw import _IV_BGZF_EXTRA
from .bam2bw import _IV_BGZF_HEADER
from .bam2bw import _IV_UNIT_BYTES
from .bam2bw import _bgzf_units

# The compressed bytes read to find the block at or after an offset: a block
# is at most 64 KiB.
_LOOK = 3 << 16


class _Blocks:
	"""A BGZF file as positions (block offset, offset in the block's text)."""

	def __init__(self, handle, size):
		self.handle = handle
		self.size = size

	def _header(self, data, at):
		return (data[at:at + 4] == _IV_BGZF_HEADER and
			data[at + 10:at + 16] == _IV_BGZF_EXTRA)

	def block(self, offset):
		"""The text of the block at `offset` and the offset after it."""

		self.handle.seek(offset)
		data = self.handle.read(1 << 16)
		if not self._header(data, 0):
			raise ValueError("no BGZF block at {}".format(offset))
		length = (data[16] | (data[17] << 8)) + 1
		if length > len(data):
			raise ValueError("the file ends inside a block")
		return zlib.decompress(data[:length], 31), offset + length

	def at_or_after(self, offset):
		"""The offset of the first block at or after `offset`, or the size."""

		self.handle.seek(offset)
		data = self.handle.read(_LOOK)
		at = data.find(_IV_BGZF_HEADER)
		while at >= 0:
			if at + 18 <= len(data) and self._header(data, at):
				# Four bytes of a block's body can look like a header; the
				# block after a real one starts where it says it does.
				after = at + (data[at + 16] | (data[at + 17] << 8)) + 1
				if offset + after == self.size or self._header(data, after):
					return offset + at
			at = data.find(_IV_BGZF_HEADER, at + 1)
		return self.size

	def lines(self, position):
		"""(position, name) of every line that starts at or after `position`,
		itself the start of a line. The name is None for a comment or a blank
		line."""

		offset, inner = position
		pending, start = b'', None
		while offset < self.size:
			text, after = self.block(offset)
			while inner < len(text):
				if start is None:
					start = (offset, inner)
				end = text.find(b'\n', inner)
				if end < 0:
					pending += text[inner:]
					break
				yield start, _name(pending + text[inner:end])
				pending, start = b'', None
				inner = end + 1
			offset, inner = after, 0
		if start is not None:
			yield start, _name(pending)

	def span(self, low, high):
		"""The text of the blocks from the line at `low` through the line at
		`high`, or to the end when `high` is None, as (text, at, where):
		at(position) is the index of a position in the text, and where(index)
		the position of an index."""

		offset, texts, offsets, starts, total = low[0], [], [], [], 0
		while offset < self.size:
			text, after = self.block(offset)
			texts.append(text)
			offsets.append(offset)
			starts.append(total)
			total += len(text)
			if high is not None and offset >= high[0] and text.find(b'\n',
					high[1] if offset == high[0] else 0) >= 0:
				break
			offset = after

		def at(position):
			return starts[offsets.index(position[0])] + position[1]

		def where(index):
			k = bisect.bisect_right(starts, index) - 1
			return offsets[k], index - starts[k]

		return b''.join(texts), at, where

	def first_line_after(self, offset):
		"""The position of a line that starts in the block at `offset` or
		after, past its first newline."""

		while offset < self.size:
			text, after = self.block(offset)
			at = text.find(b'\n')
			if at >= 0:
				return (offset, at + 1) if at + 1 < len(text) else (after, 0)
			offset = after
		return (self.size, 0)


class _Text:
	"""An uncompressed file, with the same positions, the offset in a block
	being 0."""

	def __init__(self, handle, size):
		self.handle = handle
		self.size = size

	def at_or_after(self, offset):
		return offset

	def lines(self, position):
		offset = position[0]
		self.handle.seek(offset)
		while True:
			line = self.handle.readline()
			if not line:
				return
			yield (offset, 0), _name(line)
			offset += len(line)
			self.handle.seek(offset)

	def span(self, low, high):
		start = low[0]
		self.handle.seek(start)
		if high is None:
			text = self.handle.read()
		else:
			text = self.handle.read(high[0] - start) + self.handle.readline()
		return (text, lambda position: position[0] - start,
			lambda index: (start + index, 0))

	def first_line_after(self, offset):
		self.handle.seek(offset)
		return (offset + len(self.handle.readline()), 0)


def _name(line):
	"""The chromosome of a line, or None for a comment or a blank line."""

	if line[:1] == b'#':
		return None
	fields = line.split(None, 1)
	return fields[0] if fields else None


def _starts(source):
	"""[(position, name)] where each chromosome of a grouped file starts, in
	file order."""

	def first(position):
		for where, name in source.lines(position):
			if name is not None:
				return where, name
		return None

	found = []

	def note(where, name):
		if not found or found[-1][1] != name:
			found.append((where, name))

	def walk(low, high):
		# Note the changes of name from the line `low` to the line `high`,
		# or to the end, halving the stretches whose ends differ.
		text, at, where = source.span(low[0], None if high is None else high[0])

		def line(i):
			# The first line from the line at `i` on that has a name.
			while i < len(text):
				end = text.find(b'\n', i)
				end = len(text) if end < 0 else end
				name = _name(text[i:end])
				if name is not None:
					return i, name
				i = end + 1
			return None

		def halve(a, b):
			if a[1] == b[1]:
				return
			middle = text.find(b'\n', (a[0] + b[0]) // 2, b[0]) + 1
			middle = line(middle) if middle > a[0] else None
			if middle is not None and middle[0] < b[0]:
				halve(a, middle)
				halve(middle, b)
				return
			i = a[0]
			while i <= b[0]:
				i, name = line(i)
				note(where(i), name)
				i = text.find(b'\n', i) + 1
				if i == 0:
					return

		first_line = line(at(low[0]))
		if high is None:
			i = text.rfind(b'\n', 0, len(text) - 1) + 1
			last_line = line(i)
			while last_line is None and i > 0:
				i = text.rfind(b'\n', 0, i - 1) + 1
				last_line = line(i)
		else:
			last_line = (at(high[0]), high[1])
		note(where(first_line[0]), first_line[1])
		halve(first_line, last_line)
		note(where(last_line[0]), last_line[1])

	def split(low, high):
		if low[1] == high[1]:
			note(*low)
			return
		a, b = low[0][0], high[0][0]
		if b - a > 2 * _LOOK:
			block = source.at_or_after((a + b) // 2)
			middle = first(source.first_line_after(block))
			if middle is not None and low[0] < middle[0] < high[0]:
				split(low, middle)
				split(middle, high)
				return
		walk(low, high)

	start = first((0, 0))
	if start is None:
		return []
	# The end of the file is read line by line, from a line near it.
	back = 2 * _LOOK
	near = None
	while source.size > back:
		near = first(source.first_line_after(source.at_or_after(source.size - back)))
		if near is not None:
			break
		back *= 2
	if near is None or near[0] <= start[0]:
		near = start
	split(start, near)
	walk(near, None)
	return found


def plan(filename, compressed, chroms):
	"""The segments [(start, end)] of the file in the order to read them, the
	sizes' chromosomes in the order of `chroms` and then the others in the
	file's, or None when the file is in that order already or is not one
	whose chromosomes can be found: not BGZF or uncompressed, not grouped,
	or not readable, which the reader reports."""

	index = {chrom.encode('utf-8'): k for k, chrom in enumerate(chroms)}
	try:
		size = os.path.getsize(filename)
		with open(filename, "rb") as handle:
			if compressed:
				head = handle.read(16)
				if head[:4] != _IV_BGZF_HEADER or head[10:16] != _IV_BGZF_EXTRA:
					return None
				source = _Blocks(handle, size)
			else:
				source = _Text(handle, size)
			found = _starts(source)
	except (OSError, ValueError, zlib.error):
		return None

	names = [name for _, name in found]
	known = [index[name] for name in names if name in index]
	if len(set(names)) != len(names) or known == sorted(known):
		return None

	ends = [where for where, _ in found[1:]] + [(size, 0)]
	segments = [((0, 0) if k == 0 else where, end) for k, ((where, _), end) in
		enumerate(zip(found, ends))]
	order = sorted(range(len(found)), key=lambda k: (names[k] not in index,
		index.get(names[k], k)))
	return [segments[k] for k in order]


class _Upto:
	"""`handle` from where it is to the offset `end`, for `_bgzf_units`."""

	def __init__(self, handle, end):
		self.handle = handle
		self.end = end

	def readinto(self, buffer):
		left = max(self.end - self.handle.tell(), 0)
		return self.handle.readinto(memoryview(buffer)[:left])


def units(handle, compressed, segments):
	"""The units `_iter_units` scans, of the `segments` of the file one after
	another: (data, spans) of whole blocks, and the text itself, as a
	bytearray, of a part of a block or of an uncompressed file."""

	size = os.fstat(handle.fileno()).st_size
	source = _Blocks(handle, size)
	ended = True

	def text_of(text):
		nonlocal ended
		if text:
			ended = text.endswith(b'\n')
		return bytearray(text)

	for (start, inner), (end, last) in segments:
		# The segment before may be the file's last line, without a newline.
		if not ended:
			ended = True
			yield bytearray(b'\n')

		if not compressed:
			handle.seek(start)
			while start < end:
				text = handle.read(min(_IV_UNIT_BYTES, end - start))
				if not text:
					break
				start += len(text)
				yield text_of(text)
			continue

		if start == end:
			yield text_of(source.block(start)[0][inner:last])
			continue

		if inner > 0:
			text, start = source.block(start)
			yield text_of(text[inner:])

		# The whole blocks between, whose text is not seen here: a segment
		# that ends with them ends with a newline, as the one after starts a
		# line, except at the end of the file.
		if start < end:
			handle.seek(start)
			yield from _bgzf_units(_Upto(handle, end))
			final = b''
			if end == size:
				# The last block with text is within a block or two of the end.
				offset = source.at_or_after(max(start, size - _LOOK))
				while offset < size:
					text, offset = source.block(offset)
					final = text or final
			ended = final.endswith(b'\n') if end == size else True

		if last > 0:
			yield text_of(source.block(end)[0][:last])
