# __main__.py
# Contact: Jacob Schreiber <jmschreiber91@gmail.com>

"""
The `figwig` command, also run as `python -m figwig`. `figwig bam2bw`
converts SAM/BAM/CRAM files or BED/tsv files of fragments into per-base bigWig
tracks (see `figwig.bam2bw`), `figwig bam2fw` converts them into one figwig
file (see `figwig.bam2fw`), `figwig fiberbam2fw` converts a Fiber-seq BAM into a
figwig file with a track per read and channel (see `figwig.fiberbam2fw`),
`figwig bw2fw` and `figwig fw2bw` convert
between bigWigs and figwig files (see `figwig.bw2fw` and `figwig.fw2bw`),
`figwig reorder` writes a figwig file in the other order (see
`figwig.reorder`), `figwig merge` writes the tracks of several figwig files
into one (see `figwig.merge`), `figwig info` prints what a figwig file holds
(see `figwig.info`), `figwig view-index` writes an index beside a file with which
viewers read one region (see `figwig.view_index`), and `figwig install-skill` installs figwig's Claude
Code skill (see `figwig.install_skill`).
"""

import os
import sys
import argparse
import gzip
import importlib.util
import zlib


def _parser():
	from . import __version__

	parser = argparse.ArgumentParser(prog='figwig',
		description='The commands of figwig, readers and writers of bigWig and '
		'figwig files.')
	parser.add_argument('--version', action='version',
		version='figwig {}'.format(__version__))

	commands = parser.add_subparsers(dest='command', metavar='command',
		required=True)
	commands.add_parser('bam2bw', help="Convert SAM/BAM/CRAM or BED/tsv files "
		"into per-base bigWig tracks of reads' 5' ends; see figwig bam2bw -h.")
	commands.add_parser('bam2fw', help="Convert SAM/BAM/CRAM or BED/tsv files "
		"into one figwig file of per-base counts, a track per strand of each file; "
		"see figwig bam2fw -h.")
	commands.add_parser('fiberbam2fw', help="Convert a Fiber-seq BAM into one "
		"figwig file with a track per read and channel (m6A, 5mC, nucleosomes, "
		"MSPs, FIRE quality); see figwig fiberbam2fw -h.")
	commands.add_parser('bw2fw', help="Convert bigWig files into one figwig "
		"file, one track per bigWig; see figwig bw2fw -h.")
	commands.add_parser('fw2bw', help="Convert a figwig file's tracks into "
		"bigWig files; see figwig fw2bw -h.")
	commands.add_parser('reorder', help="Write a figwig file again in "
		"position order or in track order; see figwig reorder -h.")
	commands.add_parser('merge', help="Write the tracks of several figwig "
		"files into one, copying their chunks; see figwig merge -h.")
	commands.add_parser('info', help="Print what a figwig file holds: its "
		"genome, order, tile, level, chromosomes, size and a table of its "
		"tracks; see figwig info -h.")
	commands.add_parser('view-index', help="Write an index beside a figwig "
		"file, for viewers that read a region at a time; see figwig view-index -h.")

	install = commands.add_parser('install-skill', help="Install figwig's "
		"Claude Code skill into a skills directory.", description="Copy "
		"figwig's Claude Code skill, which teaches a coding agent how to read "
		"and write bigWig and figwig files, into DIRECTORY/figwig.")
	install.add_argument('-d', '--directory', default=None, help="The skills "
		"directory to install into. Default is ~/.claude/skills.")
	install.add_argument('--symlink', action='store_true', help="Link to the "
		"skill inside the installed package instead of copying it, so that "
		"edits to the package show up at once; the link breaks if the package "
		"moves or is uninstalled.")
	install.add_argument('-f', '--force', action='store_true', help="Remove "
		"whatever is at the destination first, such as the skill of an older "
		"figwig.")
	return parser


def main(argv=None, fast_exit=True):
	"""The `figwig` command. `fast_exit` lets `figwig bam2bw` leave through
	`os._exit` once its output is flushed, as the command does; the tests
	run it in their own process and pass False."""

	try:
		_main(argv, fast_exit)
	except KeyboardInterrupt:
		raise SystemExit(130)


def _main(argv=None, fast_exit=True):
	argv = sys.argv[1:] if argv is None else list(argv)

	# A command's own arguments are parsed by the command, so that its usage
	# and errors are its own.
	if len(argv) > 0 and argv[0] == 'bam2bw':
		from . import bam2bw
		# bam2bw's reader raises for an input that is not a BAM, is cut
		# short or cannot be opened, through pysam: a message, not a
		# traceback, as the other commands print. The BAM headers are
		# checked against the sizes first, as bam2fw checks them, before
		# the reader, which is bam2bw's and left as it is.
		try:
			args = bam2bw._parser('figwig bam2bw').parse_args(argv[1:])
			if importlib.util.find_spec('pysam') is not None and os.path.isfile(
					args.sizes):
				from .bam2fw import _check_bam_headers
				# bam2bw 0.5.1 takes a sizes file of other chromosomes or
				# shorter lengths and reports the reads it leaves out, so a
				# header that disagrees is said, not refused, here.
				for problem in _check_bam_headers([f for f in args.filename if
						os.path.isfile(f)], bam2bw.read_chrom_sizes(args.sizes)):
					print("figwig bam2bw: warning: {}".format(problem),
						file=sys.stderr)
			bam2bw.main(argv[1:], prog='figwig bam2bw', fast_exit=fast_exit)
		except (gzip.BadGzipFile, zlib.error) as e:
			raise SystemExit("figwig bam2bw: {}".format(bam2bw._corrupt_gzip(
				args.filename, e)))
		# gzip raises EOFError for a file that is cut short.
		except (ValueError, TypeError, OSError, EOFError) as e:
			raise SystemExit("figwig bam2bw: {}".format(e))
		return
	if len(argv) > 0 and argv[0] == 'bam2fw':
		from . import bam2fw
		bam2fw.main(argv[1:], prog='figwig bam2fw')
		return
	if len(argv) > 0 and argv[0] == 'fiberbam2fw':
		from . import fiberbam2fw
		fiberbam2fw.main(argv[1:], prog='figwig fiberbam2fw')
		return
	if len(argv) > 0 and argv[0] == 'bw2fw':
		from . import bw2fw
		bw2fw.main(argv[1:], prog='figwig bw2fw')
		return
	if len(argv) > 0 and argv[0] == 'fw2bw':
		from . import fw2bw
		fw2bw.main(argv[1:], prog='figwig fw2bw')
		return
	if len(argv) > 0 and argv[0] == 'reorder':
		from . import reorder
		reorder.main(argv[1:], prog='figwig reorder')
		return
	if len(argv) > 0 and argv[0] == 'merge':
		from . import merge
		merge.main(argv[1:], prog='figwig merge')
		return
	if len(argv) > 0 and argv[0] == 'info':
		from . import info
		info.main(argv[1:], prog='figwig info')
		return
	if len(argv) > 0 and argv[0] == 'view-index':
		from . import view_index
		view_index.main(argv[1:], prog='figwig view-index')
		return

	args = _parser().parse_args(argv)
	if args.command == 'install-skill':
		from . import install_skill
		try:
			install_skill.run(args)
		except (ValueError, OSError) as e:
			raise SystemExit("figwig install-skill: {}".format(e))


if __name__ == '__main__':
	main()
