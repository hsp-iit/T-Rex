"""Wrist camera off (USER 2 Dec 2026, touch paper: --taptic_no_wrist / TAPTIC_NO_WRIST=1)."""
import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).parent))
ROOT, PROCESSOR = os.environ.get('TAPTIC_ROOT'), os.environ.get('TAPTIC_PROCESSOR')
real = pytest.mark.skipif(not ROOT or not PROCESSOR, reason='set TAPTIC_ROOT and TAPTIC_PROCESSOR')
if ROOT and PROCESSOR:
    from test_ours_data import env  # noqa: F401,E402  (module-scoped fixture)


def test_launcher_no_wrist(tmp_path):
    """TAPTIC_NO_WRIST=1 adds --taptic_no_wrist 1 and nothing else; 0 / unset = unchanged; other values exit 2."""
    from test_ours_model import _parse_launcher
    env_ = dict(TAPTIC_ROOT=str(tmp_path / 'data'), MODEL_PATH='m', VQVAE_CKPT='vq.pt', OUTPUT_DIR=str(tmp_path / 'o'),
                RUN_NAME='r', EXPERIMENT_NAME='e', VARIANT='vanilla')
    L_ = 'scripts/midtrain_taptic_ours.sh'
    base = _parse_launcher(L_, env_, tmp_path)
    assert base['taptic_no_wrist'] == 0
    assert _parse_launcher(L_, {**env_, 'TAPTIC_NO_WRIST': '0'}, tmp_path) == base
    got = _parse_launcher(L_, {**env_, 'TAPTIC_NO_WRIST': '1'}, tmp_path)
    assert got['taptic_no_wrist'] == 1
    assert {k: v for k, v in got.items() if k != 'taptic_no_wrist'} == {k: v for k, v in base.items() if k != 'taptic_no_wrist'}
    bad = subprocess.run(['bash', '-c', 'accelerate() { :; }; export -f accelerate; bash ' + str(REPO / L_)],
                         env={**os.environ, **env_, 'TAPTIC_NO_WRIST': '2'}, capture_output=True, text=True)
    assert bad.returncode == 2 and 'TAPTIC_NO_WRIST' in bad.stderr


def _ds(env, **kw):
    from qwen_vla.taptic_dataset import TRexTapticDataset
    cfg = copy.copy(env.cfg)
    cfg.tactile_delay_ms, cfg.use_risk_tokens, cfg.risk_stats = [0], 0, ''
    cfg.cascaded_split_mode = 'fixed'
    for k, v in kw.items():
        setattr(cfg, k, v)
    return TRexTapticDataset(cfg, env.proc, SimpleNamespace(print=print), episode_ids=env.ids, _stats=env.stats)


@real
def test_dataset_blacks_out_wrist_only(env):
    """Option on: the batch equals the option-off batch built from the same samples with black wrist frames (so the
    scene image, text, actions, touch and FLARE frames are unchanged), on the training AND the validation split."""
    off, on = _ds(env), _ds(env, taptic_no_wrist=1)
    assert not off.no_wrist and on.no_wrist
    for a_ds, b_ds in ((off, on), (off.create_val_split(), on.create_val_split())):
        idx = list(range(min(4, len(a_ds))))
        items = [a_ds[i] for i in idx]
        manual = [{**x, 'fast': [np.zeros_like(np.asarray(f)) for f in x['fast']]} for x in items]
        A, B, M = a_ds.collate_fn(items), b_ds.collate_fn([b_ds[i] for i in idx]), a_ds.collate_fn(manual)
        assert A['pixel_values'].shape == B['pixel_values'].shape
        assert not torch.equal(A['pixel_values'], B['pixel_values'])          # the wrist frames did change
        assert torch.equal(B['pixel_values'], M['pixel_values'])              # ... and only to black
        for k in ('input_ids', 'norm_actions', 'tactile_f6s'):
            if A.get(k) is not None:
                assert torch.equal(A[k], B[k]), k
        if A.get('flare_pixel_values') is not None:
            assert torch.equal(A['flare_pixel_values'], B['flare_pixel_values'])
