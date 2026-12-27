from torchdistill.cli.ckpt import add_inspection_args
from torchdistill.common.checkpoint_util import diff_checkpoint, load_component


def register_parser(commands):
    parser = commands.add_parser('diff', help='Compare two checkpoints')
    add_inspection_args(parser, 2)
    parser.add_argument('--values', action='store_true', help='Also compare exact tensor and scalar values')
    return parser


def main(args):
    left, right = (load_component(src, args.key, args.trusted) for src in args.src)
    count = 0
    for count, difference in enumerate(diff_checkpoint(left, right, args.values), start=1):
        print(difference)
    print(f'Differences: {count}')
    return int(count > 0)
