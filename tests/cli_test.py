import argparse
import sys

import pytest
import torch
from torch import nn

from torchdistill.cli.main import run
from torchdistill.common.checkpoint_util import load_checkpoint
from torchdistill.common.main_util import load_ckpt, save_ckpt


@pytest.fixture
def checkpoint(tmp_path):
    src = tmp_path / 'checkpoint.pt'
    model = nn.Linear(3, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    save_ckpt(model, optimizer, None, 0.75, argparse.Namespace(epochs=3), str(src))
    return src


@pytest.fixture
def cli(monkeypatch, capsys):
    def invoke(command, *args, status=0):
        monkeypatch.setattr(sys, 'argv', ['torchdistill', 'ckpt', command, *map(str, args)])
        code = run()
        captured = capsys.readouterr()
        assert code == status, captured.err
        return captured.err if status == 2 else captured.out

    return invoke


def test_inspect(cli, checkpoint):
    summary = cli('inspect', '--src', checkpoint)
    assert '0.75' in summary and 'Namespace' in summary
    assert 'weight\tTensor\t24\t[2, 3] torch.float32' in cli('inspect', '--src', checkpoint, '--key', 'model')
    assert 'epochs' in cli('inspect', '--src', checkpoint, '--key', 'args')


def test_extract_all(cli, checkpoint, tmp_path):
    dst = tmp_path / 'all'
    cli('extract', '--src', checkpoint, '--dst', dst)
    original = load_checkpoint(checkpoint)
    assert {p.stem for p in dst.iterdir()} == set(original)
    for key in ('optimizer', 'args', 'best_value', 'lr_scheduler'):
        assert load_checkpoint(dst / f'{key}.pt') == original[key]
    model = nn.Linear(3, 2)
    load_ckpt(str(dst / 'model.pt'), model)
    torch.testing.assert_close(model.state_dict(), original['model'])


def test_extract_selection(cli, checkpoint, tmp_path):
    dst = tmp_path / 'selected'
    cli('extract', '--src', checkpoint, '--dst', dst, '--keys', 'optimizer', 'model')
    assert {p.name for p in dst.iterdir()} == {'optimizer.pt', 'model.pt'}
    target = dst / 'weights.pth'
    cli('extract', '--src', checkpoint, '--dst', target, '--key', 'model')
    torch.testing.assert_close(load_checkpoint(target), load_checkpoint(checkpoint)['model'])


def test_strip(cli, checkpoint, tmp_path):
    target = tmp_path / 'small.pt'
    args = ('strip', '--src', checkpoint, '--dst', target)
    cli(*args, '--keys', 'args', 'optimizer', 'lr_scheduler')
    assert set(load_checkpoint(target)) == {'model', 'best_value'}
    cli(*args, '--keep', 'model', '--overwrite')
    assert list(load_checkpoint(target)) == ['model']
    model = nn.Linear(3, 2)
    load_ckpt(str(target), model)
    torch.testing.assert_close(model.state_dict(), load_checkpoint(checkpoint)['model'])


def test_preflight(cli, checkpoint, tmp_path):
    before = checkpoint.read_bytes()
    args = ('extract', '--src', checkpoint, '--dst', tmp_path)
    cli(*args, '--keys', 'model', 'missing', status=2)
    (tmp_path / 'optimizer.pt').write_bytes(b'existing')
    cli(*args, status=2)
    assert not (tmp_path / 'model.pt').exists()
    assert (tmp_path / 'optimizer.pt').read_bytes() == b'existing'
    alias = tmp_path / 'alias.pt'
    alias.symlink_to(checkpoint)
    for target in (alias, checkpoint):
        cli('extract', '--src', checkpoint, '--dst', target, '--key', 'model', '--overwrite', status=2)
    assert checkpoint.read_bytes() == before


def test_unsafe_key(cli, tmp_path):
    src = tmp_path / 'input.pt'
    torch.save({'../outside': 1}, src)
    cli('extract', '--src', src, '--dst', tmp_path / 'out', status=2)
    assert not (tmp_path / 'outside.pt').exists()


def test_trusted(cli, tmp_path):
    src = tmp_path / 'input.pt'
    torch.save({'path': tmp_path}, src)
    assert '--trusted' in cli('inspect', '--src', src, status=2)
    assert 'path' in cli('inspect', '--src', src, '--trusted')


def test_diff(cli, checkpoint, tmp_path):
    other = tmp_path / 'other.pt'
    ckpt = load_checkpoint(checkpoint)
    args = ('diff', '--src', checkpoint, other)
    torch.save(ckpt, other)
    cli(*args, '--values')
    ckpt['model']['weight'].add_(1)
    torch.save(ckpt, other)
    cli(*args)
    assert 'weight' in cli(*args, '--key', 'model', '--values', status=1)
    ckpt['model']['weight'] = torch.zeros(1, dtype=torch.float64)
    del ckpt['model']['bias']
    ckpt['model']['extra'] = 1
    torch.save(ckpt, other)
    report = cli(*args, status=1)
    for label in ('shape', 'dtype', 'bias', 'extra'):
        assert label in report
