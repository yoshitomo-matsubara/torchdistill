import argparse
import os
import pickle
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from .constant import def_logger as default_logger

logger = default_logger.getChild(__name__)


def load_checkpoint(src, trusted=False):
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            return torch.load(src, map_location='cpu', weights_only=not trusted)
    except pickle.UnpicklingError as error:
        if trusted:
            raise
        raise ValueError(
            f'Cannot load {src} with restricted loading. Check the file. '
            'For custom objects, use --trusted only if you trust the source.'
        ) from error


def select_keys(ckpt, keys):
    if not isinstance(ckpt, Mapping):
        raise ValueError('Expected a checkpoint mapping')
    if keys is None:
        return list(ckpt)
    missing = [key for key in keys if key not in ckpt]
    if missing:
        raise ValueError(f'Unknown checkpoint keys: {missing}')
    return list(dict.fromkeys(keys))


def load_component(src, key=None, trusted=False):
    ckpt = load_checkpoint(src, trusted)
    if key is None:
        return ckpt
    select_keys(ckpt, [key])
    return ckpt[key]


def _save_outputs(src, outputs, overwrite):
    src = Path(src)
    for path in outputs:
        if path.is_symlink() or (path.exists() and path.samefile(src)):
            raise ValueError(f'Refusing to replace the source or a symbolic link: {path}')
        if path.exists():
            if not path.is_file():
                raise ValueError(f'Expected a file destination: {path}')
            if not overwrite:
                raise FileExistsError(f'{path} exists. Use --overwrite to replace it.')

    for path, value in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                torch.save(value, stream)
                stream.close()
                if overwrite:
                    temp.replace(path)
                else:
                    os.link(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    return list(outputs)


def extract_checkpoint(src, dst, *, key=None, keys=None, overwrite=False, trusted=False):
    ckpt = load_checkpoint(src, trusted)
    dst = Path(dst)
    if key is not None:
        select_keys(ckpt, [key])
        return _save_outputs(src, {dst: ckpt[key]}, overwrite)

    outputs = dict()
    for name in select_keys(ckpt, keys):
        if not isinstance(name, str) or not name or Path(name).name != name or '\\' in name or '\x00' in name:
            raise ValueError(f'Invalid component filename for key {name!r}')
        outputs[dst / f'{name}.pt'] = ckpt[name]
    return _save_outputs(src, outputs, overwrite)


def strip_checkpoint(src, dst, *, keys=None, keep=None, overwrite=False, trusted=False):
    if (keys is None) == (keep is None):
        raise ValueError('Specify exactly one of keys or keep')
    ckpt = load_checkpoint(src, trusted)
    selected = set(select_keys(ckpt, keep if keep is not None else keys))
    result = {k: v for k, v in ckpt.items() if (k in selected) == (keep is not None)}
    return _save_outputs(src, {Path(dst): result}, overwrite)


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def diff_checkpoint(left, right, values=False, path='root'):
    if isinstance(left, argparse.Namespace) and isinstance(right, argparse.Namespace):
        left, right = vars(left), vars(right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key, item in left.items():
            if key in right:
                yield from diff_checkpoint(item, right[key], values, f'{path}.{key}')
            else:
                yield f'{path}.{key}: missing from second'
        for key in right:
            if key not in left:
                yield f'{path}.{key}: missing from first'
    elif type(left) is not type(right):
        yield f'{path}: type {type(left).__name__} != {type(right).__name__}'
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            yield f'{path}: length {len(left)} != {len(right)}'
        for index, (a, b) in enumerate(zip(left, right)):
            yield from diff_checkpoint(a, b, values, f'{path}[{index}]')
    elif isinstance(left, torch.Tensor):
        if left.shape != right.shape:
            yield f'{path}: shape {list(left.shape)} != {list(right.shape)}'
        if left.dtype != right.dtype:
            yield f'{path}: dtype {left.dtype} != {right.dtype}'
        if values and left.shape == right.shape and left.dtype == right.dtype and not torch.equal(left, right):
            yield f'{path}: tensor values differ'
    elif values and left != right:
        yield f'{path}: values differ'
