from argparse import Namespace
from collections.abc import Mapping

import torch

from torchdistill.cli.ckpt import add_inspection_args
from torchdistill.common.checkpoint_util import load_component, tensor_bytes


def register_parser(commands):
    parser = commands.add_parser('inspect', help='Show component types, shapes and logical tensor sizes')
    add_inspection_args(parser, 1)
    return parser


def main(args):
    src = args.src[0]
    component = load_component(src, args.key, args.trusted)
    print(f'{src} ({src.stat().st_size:,} bytes)')
    if isinstance(component, Namespace):
        component = vars(component)
    if isinstance(component, Mapping):
        items = component.items()
    elif isinstance(component, (list, tuple)):
        items = enumerate(component)
    else:
        items = [(args.key or 'root', component)]

    print('Key\tType\tTensor bytes\tDetails')
    for key, value in items:
        details = ''
        if isinstance(value, torch.Tensor):
            details = f'{list(value.shape)} {value.dtype}'
        elif isinstance(value, (Mapping, tuple, list)):
            details = f'{len(value)} entries'
        elif isinstance(value, (float, int, str)) or value is None:
            details = repr(value)
        print(f'{key}\t{type(value).__name__}\t{tensor_bytes(value):,}\t{details}')
    return 0
