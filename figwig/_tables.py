# _tables.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""The metadata tables that `figwig bw2fw`, `figwig fw2bw` and `figwig
bam2fw` read and write: one row per input file, with a header, as tab- or
comma-separated text by the file's extension.

The first column names the file a row describes, as the path given on the
command line or its base name, and every other column is an attribute of
that file's tracks. A `name` column gives the track its name instead of the
file's base name, and a `dtype` column its dtype. Values are kept as the
strings they were.
"""

import csv
import errno
import os


def _refuse_existing(path, flag, besides=()):
	"""Raise unless `path` does not exist or is one of `besides`, the paths
	a command may write over; `flag` names the option that allows it."""

	if os.path.exists(path) and not any(os.path.exists(other) and
			os.path.samefile(path, other) for other in besides):
		raise ValueError("{} exists; {} writes over it.".format(path, flag))


def _refuse_input(path, inputs):
	"""Raise where the output `path` is one of the files `inputs`, which
	writing it would destroy."""

	for name in inputs:
		if name is not None and os.path.exists(path) and os.path.exists(name) \
				and os.path.samefile(path, name):
			raise ValueError("the output {} is also an input; write it somewhere "
				"else.".format(path))


def _check_folder(path):
	"""Raise unless the folder `path` is to be written in exists, before the
	input is read rather than after."""

	folder = os.path.dirname(os.path.abspath(path))
	if not os.path.isdir(folder):
		raise ValueError("the output folder {} does not exist.".format(folder))


def _is_full(error):
	"""Whether `error` says that a disk, a quota or a file can take no more."""

	return isinstance(error, OSError) and error.errno in (errno.ENOSPC,
		errno.EFBIG, getattr(errno, 'EDQUOT', None))


def _exit(prog, error, **renames):
	"""The SystemExit a command raises for `error`, with the names of
	options the user did not type replaced by those they did."""

	message = str(error).replace('n_jobs', '-p')
	for old, new in renames.items():
		message = message.replace(old, new)
	return SystemExit("{}: {}".format(prog, message))


def _delimiter(path):
	return ',' if str(path).endswith('.csv') else '\t'


def _read_table(path):
	"""The rows of a metadata table, as (header, list of dicts), with the
	first column's header first."""

	with open(path, newline='') as handle:
		rows = list(csv.reader(handle, delimiter=_delimiter(path)))

	rows = [row for row in rows if len(row) > 0]
	if len(rows) == 0:
		raise ValueError("{} is empty; a metadata table needs a header row."
			.format(path))

	header = [column.strip() for column in rows[0]]
	if len(header) == 0 or len(set(header)) != len(header) or any(len(column)
			== 0 for column in header):
		raise ValueError("{}: the header must name each column once.".format(
			path))

	records = []
	for i, row in enumerate(rows[1:]):
		if len(row) != len(header):
			raise ValueError("{}, line {}: expected {} columns, found {}.".format(
				path, i + 2, len(header), len(row)))
		# An empty cell is no attribute, except in the first column, which
		# names the file or the track.
		records.append({column: value.strip() for k, (column, value) in
			enumerate(zip(header, row)) if k == 0 or value.strip() != ''})

	return header, records


def _match_rows(path, records, header, filenames):
	"""The row of each input file, matched on the first column by the path
	given, however it is spelled, or else by its base name. Two rows that
	match a file equally well are refused."""

	by_path, by_key, by_base = {}, {}, {}
	for record in records:
		key = record[header[0]]
		for table, name in ((by_path, os.path.abspath(key)), (by_key, key),
				(by_base, os.path.basename(key))):
			table.setdefault(name, []).append(record)

	rows = []
	for filename in filenames:
		base = os.path.basename(filename)
		found = by_path.get(os.path.abspath(filename)) or by_key.get(base) or \
			by_base.get(base)
		if found is None:
			hint = ""
			if len(header) == 1 and ' ' in header[0]:
				hint = (" The table has one column; a table is tab-separated, or "
					"comma-separated with a .csv extension.")
			raise ValueError("{} has no row for {} in its first column, {!r}.{}"
				.format(path, filename, header[0], hint))
		if len(found) > 1:
			raise ValueError("{} has {} rows for {} in its first column, {!r}: {}. "
				"Give each file one row, by its path where base names repeat."
				.format(path, len(found), filename, header[0], ", ".join(row[header[
				0]] for row in found[:3])))
		rows.append(found[0])

	return rows


def _write_table(path, header, records):
	"""Write rows as a metadata table, with the columns in `header`."""

	with open(path, 'w', newline='') as handle:
		writer = csv.writer(handle, delimiter=_delimiter(path),
			lineterminator='\n')
		writer.writerow(header)
		for record in records:
			writer.writerow([record.get(column, '') for column in header])


def _track_name(filename):
	"""A track's name from its bigWig's path: the base name without a
	.bw, .bigWig or .bigwig extension."""

	name = os.path.basename(filename)
	for extension in ('.bw', '.bigWig', '.bigwig'):
		if name.endswith(extension):
			return name[:-len(extension)]

	return name
