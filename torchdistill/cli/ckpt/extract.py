from torchdistill.cli.ckpt import add_output_args
from torchdistill.common.checkpoint_util import extract_checkpoint


def register_parser(commands):
    parser = commands.add_parser('extract', help='Save raw components to individual files')
    add_output_args(parser)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--key', help='Save one component to the file specified by --dst')
    selection.add_argument('--keys', nargs='+', help='Save selected components to the --dst directory (default: all)')
    return parser


def main(args):
    outputs = extract_checkpoint(args.src, args.dst, key=args.key, keys=args.keys,
                                 overwrite=args.overwrite, trusted=args.trusted)
    for path in outputs:
        print(path)
    return 0
