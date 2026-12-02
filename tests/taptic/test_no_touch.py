"""Touch input off in training (USER 2 Dec 2026, touch paper: --taptic_no_touch / TAPTIC_NO_TOUCH=1)."""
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


def test_launcher_no_touch(tmp_path):
    """TAPTIC_NO_TOUCH=1 adds --taptic_no_touch 1 and nothing else; 0 / unset = unchanged; other values exit 2."""
    from test_ours_model import _parse_launcher
    env_ = dict(TAPTIC_ROOT=str(tmp_path / 'data'), MODEL_PATH='m', VQVAE_CKPT='vq.pt', OUTPUT_DIR=str(tmp_path / 'o'),
                RUN_NAME='r', EXPERIMENT_NAME='e', VARIANT='vanilla')
    L_ = 'scripts/midtrain_taptic_ours.sh'
    base = _parse_launcher(L_, env_, tmp_path)
    assert base['taptic_no_touch'] == 0
    assert _parse_launcher(L_, {**env_, 'TAPTIC_NO_TOUCH': '0'}, tmp_path) == base
    got = _parse_launcher(L_, {**env_, 'TAPTIC_NO_TOUCH': '1'}, tmp_path)
    assert got['taptic_no_touch'] == 1
    assert {k: v for k, v in got.items() if k != 'taptic_no_touch'} == {k: v for k, v in base.items() if k != 'taptic_no_touch'}
    both = _parse_launcher(L_, {**env_, 'TAPTIC_NO_TOUCH': '1', 'TAPTIC_NO_WRIST': '1'}, tmp_path)
    assert both['taptic_no_touch'] == 1 and both['taptic_no_wrist'] == 1
    bad = subprocess.run(['bash', '-c', 'accelerate() { :; }; export -f accelerate; bash ' + str(REPO / L_)],
                         env={**os.environ, **env_, 'TAPTIC_NO_TOUCH': '2'}, capture_output=True, text=True)
    assert bad.returncode == 2 and 'TAPTIC_NO_TOUCH' in bad.stderr


def _ds(env, **kw):
    from qwen_vla.taptic_dataset import TRexTapticDataset
    cfg = copy.copy(env.cfg)
    cfg.tactile_delay_ms, cfg.use_risk_tokens, cfg.risk_stats = [0], 0, ''
    cfg.cascaded_split_mode = 'fixed'
    for k, v in kw.items():
        setattr(cfg, k, v)
    return TRexTapticDataset(cfg, env.proc, SimpleNamespace(print=print), episode_ids=env.ids, _stats=env.stats)


@real
def test_dataset_zeroes_touch_inputs_only(env):
    """Option on: the policy touch inputs (tactile_f6s, tactile_f6s_delayed, tactile_f6_history) are zero; images,
    text, actions, loss mask and the recorded touch used for weights are unchanged; train AND validation split."""
    off, on = _ds(env), _ds(env, taptic_no_touch=1)
    assert not off.no_touch and on.no_touch
    for a_ds, b_ds in ((off, on), (off.create_val_split(), on.create_val_split())):
        idx = list(range(min(6, len(a_ds))))
        A, B = a_ds.collate_fn([a_ds[i] for i in idx]), b_ds.collate_fn([b_ds[i] for i in idx])
        assert float(A['tactile_f6s'].abs().sum()) > 0 or bool(A['tactile_loss_mask'].any()) is False
        for k in ('tactile_f6s', 'tactile_f6s_delayed', 'tactile_f6_history'):
            if B.get(k) is not None:
                assert float(B[k].abs().sum()) == 0., k
                assert B[k].shape == A[k].shape and B[k].dtype == A[k].dtype, k
        for k in ('input_ids', 'pixel_values', 'norm_actions', 'tactile_loss_mask', 'sdk_force'):
            if A.get(k) is not None:
                assert torch.equal(A[k], B[k]), k


@real
def test_dataset_no_touch_equals_missing_touch(env):
    """The zeros are exactly what a sample without valid touch gets (the wrapper's touch_off / stale-touch input)."""
    off = _ds(env)
    for i in range(min(40, len(off))):
        x = off[i]
        if not x['force_valid']:
            assert float(np.abs(x['tactile_f6']).sum()) == 0.
