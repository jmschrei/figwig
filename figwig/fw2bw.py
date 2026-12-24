# fw2bw.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The `figwig fw2bw` command: a figwig file's tracks into bigWigs.

Each track, or each track selected by its attributes, becomes one bigWig
named after the track, and a metadata table beside them records each
track's name, dtype and attributes, so that `figwig bw2fw` can make the
figwig file again. Tracks are read a group at a time, each chromosome in
pieces, and their bases that are 0 are left out of the bigWigs, as
`BigWigWriter.write` leaves them out with `missing=0.0`, or their bases
that are NaN with `--missing nan`; a NaN is left out either way.
"""

import argparse
import collections
import errno
import os
import sys

from concurrent.futures import ThreadPoolExecutor

import numpy

from .bam2bw import _cores
from ._tables import _exit
from ._tables import _refuse_existing
from ._tables import _write_table
from .writer import _temporary_path
from .figwig import FigWigReader
from .writer import BigWigWriter

_PIECE = 1 << 22
_PIECE_BYTES = 1 << 29  # a piece of a group of many tracks, about
_TRACKS_AT_ONCE = 512  # bigWigs of a group open at once, at most
_AHEAD = 2  # pieces of a group whose bigWigs are being written at once, at most
_WINDOW = 1 << 16


def _parser(prog):
	parser = argparse.ArgumentParser(prog=prog, description="Convert the "
		"tracks of a figwig file into bigWig files, one per track.")
	parser.add_argument('figwig', help="The figwig file.")
	parser.add_argument('-o', '--output', default='.', help="The directory to "
		"write the bigWigs into, as <track name>.bw, with a metadata table "
		"named after the figwig file. Default is the current directory.")
	parser.add_argument('-t', '--tracks', nargs='+', default=None, help="The "
		"tracks to write, by name. Default is every track.")
	parser.add_argument('--select', nargs='+', default=None, metavar='KEY=VALUE',
		help="Write the tracks whose attributes have these values, such as "
		"assay=ATAC-seq strand=+.")
	parser.add_argument('-z', '--zooms', default=0, type=int, help="The zoom "
		"levels to write in each bigWig. Default is 0.")
	parser.add_argument('-l', '--level', default=6, type=int, help="The "
		"compression level of the bigWigs. Default is 6.")
	parser.add_argument('--missing', default=None, type=float, help="The value "
		"left out of the bigWigs: 0, or nan for a figwig file written with "
		"bw2fw --missing nan, whose zeros are then written. Default is the "
		"file's missing attribute, which bw2fw records, and otherwise 0.")
	parser.add_argument('--force', action='store_true', help="Write "
		"over bigWigs that exist in the output directory; without it an "
		"existing one is refused.")
	parser.add_argument('-p', '--parallel', default=1, type=int, help="The "
		"number of threads to read and compress on, or a negative number to "
		"count back from the number of CPUs: -1 is all of them. Default is 1.")
	parser.add_argument('-v', '--verbose', action='store_true')
	return parser


def _selected_tracks(reader, names=None, select=None):
	"""The indices of the tracks to write: those named, those whose
	attributes match, or all."""

	if names is not None and select is not None:
		raise ValueError("give --tracks or --select, not both.")

	if names is not None:
		ids, _ = reader._select(list(names))
		return ids

	if select is not None:
		attributes = {}
		for item in select:
			if '=' not in item:
				raise ValueError("--select takes KEY=VALUE pairs, not {!r}.".format(
					item))
			key, value = item.split('=', 1)
			attributes[key] = value

		ids = reader.select(**attributes)
		if len(ids) == 0:
			raise ValueError("no track has {}.".format(' '.join(select)))
		return ids

	return numpy.arange(len(reader.tracks))


def _bigwig_name(track, taken=None):
	"""The file name of a track's bigWig: its name with path separators
	replaced, plus .bw; with `taken`, the names given out so far, a name
	another track already has gets the track's index appended."""

	name = track['name'].replace(os.sep, '_')
	if os.altsep is not None:
		name = name.replace(os.altsep, '_')
	if taken is not None:
		base, number = name, track.get('index', len(taken))
		while name in taken:
			name = '{}.{}'.format(base, number)
			number += 1
		taken.add(name)
	return name + '.bw'


def _convert(path, directory, ids, zooms=0, level=6, n_jobs=1, verbose=False,
	missing=None, force=True):
	"""Write the tracks `ids` of the figwig file `path` as bigWigs in
	`directory`, and the metadata table. Returns the table's path."""

	reader = FigWigReader(path)
	if missing is None:
		# The file says how bw2fw wrote its uncovered bases; a file from
		# another writer has no such note, and 0 is the default.
		noted = reader.attributes.get('missing')
		missing = float('nan') if noted == 'nan' else float(noted) if isinstance(
			noted, str) and noted not in ('', 'None') else 0.0
	os.makedirs(directory, exist_ok=True)
	chrom_sizes = list(reader.chrom_sizes.items())
	names, taken = {}, set()
	for i in ids.tolist():
		names[i] = _bigwig_name(dict(reader.tracks[i], index=i), taken)
	table = os.path.join(directory, os.path.splitext(os.path.basename(path))[0]
		+ '.tsv')
	if not force:
		for i in ids.tolist():
			_refuse_existing(os.path.join(directory, names[i]), '--force')
		_refuse_existing(table, '--force')

	by_group = {}
	for i in ids.tolist():
		by_group.setdefault(int(reader._group_of[i]), []).append(i)

	# A group's tracks are read together and their bigWigs written at once,
	# each writer compressing on its share of the threads. A group of at
	# most n_jobs tracks writes each track's on a thread of its own, its
	# pieces in order, up to _AHEAD pieces at once, so that a bigWig that
	# takes longer does not hold up the others at every piece; a larger
	# group writes n_jobs at a time, each piece whole before the next is
	# read, so that a second piece is held only where the group has no more
	# tracks than threads.
	# Each bigWig is written beside its name, and all are moved there once
	# the last is complete, so that a conversion that fails or is killed
	# leaves the bigWigs that were there.
	paths, partials = {i: os.path.join(directory, names[i]) for i in
		ids.tolist()}, {}
	for path_ in (*paths.values(), table):
		if os.path.isdir(path_):
			raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path_)
	reading = ThreadPoolExecutor(1)
	for g, members in [(g, every[k:k + _TRACKS_AT_ONCE]) for g, every
			in by_group.items() for k in range(0, len(every), _TRACKS_AT_ONCE)]:
		writers, lanes, ahead = {}, {}, collections.deque()
		pool, threads = None, []
		try:
			if n_jobs > 1 and len(members) > n_jobs:
				pool = ThreadPoolExecutor(n_jobs)
				threads.append(pool)
			for i in members:
				partials[i] = _temporary_path(paths[i])
				writers[i] = BigWigWriter(partials[i], chrom_sizes, zooms=zooms,
					level=level, n_jobs=max(1, n_jobs // len(members)))
				if n_jobs > 1 and pool is None:
					lanes[i] = ThreadPoolExecutor(1)
					threads.append(lanes[i])

			def write(chrom, starts, values):
				if pool is not None:
					list(pool.map(lambda k: writers[members[k]].write(chrom, starts,
						values[:, k], missing=missing), range(len(members))))
				elif not lanes:
					for k, i in enumerate(members):
						writers[i].write(chrom, starts, values[:, k], missing=missing)
				else:
					while len(ahead) >= _AHEAD:
						for written in ahead.popleft():
							written.result()
					ahead.append([lanes[i].submit(writers[i].write, chrom, starts,
						values[:, k], missing=missing) for k, i in enumerate(members)])

			def read(piece):
				return reader.read(piece[0], piece[1], piece[2], tracks=members,
					dtype='float32', n_jobs=n_jobs)

			# Each piece is read while the one before it is written.
			size = min(_PIECE, max(1, _PIECE_BYTES // (4 * len(members) *
				_WINDOW)) * _WINDOW)
			pieces = [(chrom, numpy.arange(a, min(length, a + size), int(min(
				_WINDOW, length))), int(min(_WINDOW, length))) for chrom, length in
				chrom_sizes for a in range(0, length, size)]
			future = reading.submit(read, pieces[0]) if pieces else None
			told = False
			for k, piece in enumerate(pieces):
				values = future.result()
				if k + 1 < len(pieces):
					future = reading.submit(read, pieces[k + 1])
				if verbose and not told and piece[0] != chrom_sizes[0][0]:
					print("{}: group {}: {}".format(path, g, ', '.join(paths[i] for i
						in members)), file=sys.stderr)
					told = True
				write(piece[0], piece[1], values)
			while ahead:
				for written in ahead.popleft():
					written.result()
			if verbose and not told:
				print("{}: group {}: {}".format(path, g, ', '.join(paths[i] for i in
					members)), file=sys.stderr)

			for writer in writers.values():
				writer.close()
		except BaseException as error:
			reading.shutdown()
			for lane in threads:
				lane.shutdown(cancel_futures=True)
			for writer in writers.values():
				writer.__exit__(type(error), error, error.__traceback__)
			_remove(partials.values())
			raise
		finally:
			for lane in threads:
				lane.shutdown()
	reading.shutdown()
	try:
		for i, partial in partials.items():
			os.replace(partial, os.path.realpath(paths[i]))
	except BaseException:
		_remove(partials.values())
		raise

	keys = ['file', 'name', 'dtype']
	for i in ids.tolist():
		for key in reader.tracks[i]:
			if key not in keys and key != 'group':
				keys.append(key)

	records = []
	for i in ids.tolist():
		record = {key: _text(value) for key, value in reader.tracks[i].items()
			if key != 'group'}
		record['file'] = os.path.basename(paths[i])
		records.append(record)

	_write_table(table, keys, records)
	return table


def _remove(paths):
	"""Remove the files of `paths` that are there."""

	for path in paths:
		try:
			os.remove(path)
		except OSError:
			pass


def _text(value):
	"""An attribute as the table holds it: strings as they are, everything
	else as JSON would print it."""

	if isinstance(value, str):
		return value
	if isinstance(value, bool):
		return 'true' if value else 'false'
	if value is None:
		return ''
	return str(value)


def main(argv=None, prog='figwig fw2bw'):
	args = _parser(prog).parse_args(argv)
	if not os.path.isfile(args.figwig):
		raise SystemExit("{}: {} is not a file.".format(prog, args.figwig))

	try:
		reader = FigWigReader(args.figwig)
		ids = _selected_tracks(reader, args.tracks, args.select)
		_convert(args.figwig, args.output, ids, zooms=args.zooms, level=args.level,
			n_jobs=_cores(args.parallel), verbose=args.verbose, missing=args.missing,
			force=args.force)
	except (ValueError, TypeError, OSError) as e:
		raise _exit(prog, e)
