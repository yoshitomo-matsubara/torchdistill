import argparse
import sys

from torchdistill.cli.ckpt import diff, extract, inspect, strip
from torchdistill.common.constant import def_logger as default_logger

logger = default_logger.getChild(__name__)


def get_args():
    parser = argparse.ArgumentParser(prog='torchdistill')
    groups = parser.add_subparsers(required=True)
    ckpt = groups.add_parser('ckpt', help='Inspect and manipulate PyTorch checkpoints')
    commands = ckpt.add_subparsers(required=True)
    for command in (inspect, extract, strip, diff):
        subparser = command.register_parser(commands)
        subparser.add_argument('--trusted', action='store_true',
                               help='Allow unrestricted pickle loading, which can execute arbitrary code')
        subparser.set_defaults(func=command.main)
    return parser.parse_args()


def main(args):
    try:
        return args.func(args)
    except Exception as error:
        logger.debug('Checkpoint command failed', exc_info=True)
        print(f'torchdistill ckpt: {type(error).__name__}: {error}', file=sys.stderr)
        return 2


def run():
    return main(get_args())


if __name__ == '__main__':
    raise SystemExit(run())
