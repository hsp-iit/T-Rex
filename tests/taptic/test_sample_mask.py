"""Training-sample mask (USER 16 Dec 2026, deliberate card; qwen_vla/taptic_sample_mask.py)."""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).parent))
ROOT, PROCESSOR = os.environ.get('TAPTIC_ROOT'), os.environ.get('TAPTIC_PROCESSOR')
real = pytest.mark.skipif(not ROOT or not PROCESSOR, reason='set TAPTIC_ROOT and TAPTIC_PROCESSOR')
if ROOT and PROCESSOR:
    from test_ours_data import env  # noqa: F401,E402  (module-scoped fixture)

from qwen_vla.taptic_sample_mask import filter_rows, load_sample_mask  # noqa: E402


def _mask(tmp_path, spans, ident='abc123'):
    p = tmp_path / 'mask.json'
    p.write_text(json.dumps({'kind': 'taptic_sample_mask', 'version': 1, 'source_identity': ident, 'rule': 't',
                             'labels': 'x', 'spans': spans}))
    return p


def test_filter_rows_drops_only_frames_inside_spans():
    rows = [(3, t) for t in range(10)] + [(5, t) for t in range(4)] + [(7, t) for t in range(3)]
    kept, counts, dropped = filter_rows(rows, {3: [(2, 5), (8, 9)], 7: [(0, 3)]})
    assert kept == [(3, t) for t in (0, 1, 5, 6, 7, 9)] + [(5, t) for t in range(4)]
    assert counts == [6, 4] and dropped == 4 + 3        # episode 7 fully masked -> no count entry
    assert filter_rows(rows, {}) == (rows, [10, 4, 3], 0)   # empty mask = unchanged


def test_load_sample_mask_checks(tmp_path):
    d, sp = load_sample_mask(_mask(tmp_path, {'4': [[10, 20], [1, 3]]}))
    assert sp == {4: [(1, 3), (10, 20)]} and d['source_identity'] == 'abc123'
    for bad in ({'4': [[5, 5]]}, {'4': [[-1, 2]]}):
        with pytest.raises(ValueError):
            load_sample_mask(_mask(tmp_path, bad))
    with pytest.raises(ValueError):
        load_sample_mask(_mask(tmp_path, {}, ident=''))
    p = tmp_path / 'other.json'; p.write_text(json.dumps({'kind': 'x', 'version': 1}))
    with pytest.raises(ValueError):
        load_sample_mask(p)


def test_launcher_sample_mask(tmp_path):
    """TAPTIC_SAMPLE_MASK=<file> adds --taptic_sample_mask <file> and nothing else; unset = unchanged; missing file exits 2."""
    from test_ours_model import _parse_launcher
    env_ = dict(TAPTIC_ROOT=str(tmp_path / 'data'), MODEL_PATH='m', VQVAE_CKPT='vq.pt', OUTPUT_DIR=str(tmp_path / 'o'),
                RUN_NAME='r', EXPERIMENT_NAME='e', VARIANT='vanilla')
    L_ = 'scripts/midtrain_taptic_ours.sh'
    base = _parse_launcher(L_, env_, tmp_path)
    assert base['taptic_sample_mask'] == ''
    m = _mask(tmp_path, {})
    got = _parse_launcher(L_, {**env_, 'TAPTIC_SAMPLE_MASK': str(m)}, tmp_path)
    assert got['taptic_sample_mask'] == str(m)
    assert {k: v for k, v in got.items() if k != 'taptic_sample_mask'} == \
           {k: v for k, v in base.items() if k != 'taptic_sample_mask'}
    bad = subprocess.run(['bash', '-c', 'accelerate() { :; }; export -f accelerate; bash ' + str(REPO / L_)],
                         env={**os.environ, **env_, 'TAPTIC_SAMPLE_MASK': str(tmp_path / 'none.json')},
                         capture_output=True, text=True)
    assert bad.returncode == 2 and 'TAPTIC_SAMPLE_MASK' in bad.stderr


@real
def test_masked_dataset_on_real_data(env, tmp_path):
    """Same samples as the base class minus the masked frames (train); validation unchanged; items identical."""
    from qwen_vla.taptic_dataset import TRexTapticDataset
    from qwen_vla.taptic_sample_mask import SampleMaskTapticDataset
    cfg = copy.copy(env.cfg)
    cfg.tactile_delay_ms, cfg.use_risk_tokens, cfg.risk_stats = [0], 0, ''
    cfg.cascaded_split_mode = 'fixed'
    acc = SimpleNamespace(print=print)
    base = TRexTapticDataset(cfg, env.proc, acc, episode_ids=env.ids, _stats=env.stats)
    ep = base._rows[0][0]
    ts = [t for e, t in base._rows if e == ep]
    span = (ts[len(ts) // 3], ts[2 * len(ts) // 3])
    cfg.taptic_sample_mask = str(_mask(tmp_path, {str(ep): [list(span)]}, ident=base.source.identity))
    m = SampleMaskTapticDataset(cfg, env.proc, acc, episode_ids=env.ids, _stats=env.stats)
    want = [r for r in base._rows if not (r[0] == ep and span[0] <= r[1] < span[1])]
    assert m._rows == want and len(m) < len(base)
    assert m._cum_frames[-1] == len(m) and m.sample_mask_report['dropped'] == len(base) - len(m)
    assert base.create_val_split()._rows == m.create_val_split()._rows
    i = 0 if base._rows[0] == m._rows[0] else None
    if i is not None:
        a, b = base[0], m[0]
        for k in a:
            if hasattr(a[k], 'shape'):
                assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k
    cfg.taptic_sample_mask = str(_mask(tmp_path, {str(ep): [list(span)]}, ident='0' * 16))
    with pytest.raises(ValueError):
        SampleMaskTapticDataset(cfg, env.proc, acc, episode_ids=env.ids, _stats=env.stats)
