from torchdistill.cli.ckpt import add_output_args
from torchdistill.common.checkpoint_util import strip_checkpoint


def register_parser(commands):
    parser = commands.add_parser('strip', help='Save a filtered checkpoint dictionary')
    add_output_args(parser)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument('--keys', nargs='+', help='Remove these components')
    selection.add_argument('--keep', nargs='+', help='Keep only these components')
    return parser


def main(args):
    outputs = strip_checkpoint(args.src, args.dst, keys=args.keys, keep=args.keep,
                               overwrite=args.overwrite, trusted=args.trusted)
    for path in outputs:
        print(path)
    return 0
