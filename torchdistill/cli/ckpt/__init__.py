from pathlib import Path


def add_output_args(parser):
    parser.add_argument('--src', required=True, type=Path)
    parser.add_argument('--dst', required=True, type=Path)
    parser.add_argument('--overwrite', action='store_true', help='Replace existing output files')


def add_inspection_args(parser, count):
    parser.add_argument('--src', required=True, type=Path, nargs=count)
    parser.add_argument('--key', help='Select one top-level component')
