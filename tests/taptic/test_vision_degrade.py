"""Vision degradation at contact (USER 2 Dec 2026, taptic/vision_degrade.py, --vision_degrade contact)."""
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
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(REPO))
ROOT, PROCESSOR = os.environ.get('TAPTIC_ROOT'), os.environ.get('TAPTIC_PROCESSOR')
real = pytest.mark.skipif(not ROOT or not PROCESSOR, reason='set TAPTIC_ROOT and TAPTIC_PROCESSOR')
if ROOT and PROCESSOR:
    from test_ours_data import env  # noqa: F401,E402  (module-scoped fixture)

from taptic import vision_degrade as vdeg  # noqa: E402


def _cfg(**kw):
    c = SimpleNamespace(vision_degrade='contact', vision_degrade_start=.8, vision_degrade_floor=.3,
                        vision_degrade_ramp_end=.75, vision_degrade_other=.25, vision_degrade_cam_prob=.7)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _img(seed=0, h=48, w=64):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_schedule_start_ramp_floor():
    c = _cfg()
    assert vdeg.schedule(c, 0.) == pytest.approx(.8)
    assert vdeg.schedule(c, .375) == pytest.approx(.55)
    assert vdeg.schedule(c, .75) == pytest.approx(.3) and vdeg.schedule(c, 1.) == pytest.approx(.3)
    assert vdeg.schedule(c, None) == pytest.approx(.8)


def test_enabled_and_validate():
    assert not vdeg.enabled(SimpleNamespace()) and not vdeg.enabled(_cfg(vision_degrade='none'))
    assert vdeg.enabled(_cfg())
    with pytest.raises(ValueError):
        vdeg.enabled(_cfg(vision_degrade='all'))
    vdeg.validate(_cfg())
    for bad in (dict(vision_degrade_floor=.9), dict(vision_degrade_start=1.2), dict(vision_degrade_ramp_end=0.),
                dict(vision_degrade_other=1.5), dict(vision_degrade_cam_prob=0.)):
        with pytest.raises(ValueError):
            vdeg.validate(_cfg(**bad))


@pytest.mark.parametrize('kind', [0, 1, 2])
def test_degrade_kinds_keep_shape_and_change_the_image(kind):
    a = _img()
    out, k = vdeg.degrade(a, np.random.default_rng(1), kind)
    assert k == kind and out.shape == a.shape and out.dtype == np.uint8
    assert not np.array_equal(out, a)
    assert np.array_equal(a, _img())                       # input untouched
    if kind == 0:
        assert (out == out[0, 0]).all()
        assert np.abs(out[0, 0].astype(int) - a.reshape(-1, 3).mean(0)).max() <= 1
    with pytest.raises(ValueError):
        vdeg.degrade(a.astype(np.float32), np.random.default_rng(1))


def test_degrade_sample_at_least_one_camera():
    rng = np.random.default_rng(3)
    head, fast = _img(1), [_img(2)]
    for _ in range(50):
        h, f, pick, kinds = vdeg.degrade_sample(head, fast, rng, cam_prob=.05)
        assert pick.sum() >= 1 and len(f) == 1 and len(kinds) == 2
        changed = [not np.array_equal(h, head), not np.array_equal(f[0], fast[0])]
        assert changed == list(pick)
        assert ((kinds >= 0) == pick).all()
    h, f, pick, _ = vdeg.degrade_sample(head, fast, rng, cam_prob=1.)
    assert pick.all() and not np.array_equal(h, head) and not np.array_equal(f[0], fast[0])


def test_near_contact_window():
    s = np.zeros((60, 40), np.float32)
    s[20, 19 + 3 * 2 + 2] = 5.                              # middle finger Fz = 5 counts at frame 20
    assert vdeg.near_contact(s, 15) and vdeg.near_contact(s, 10)       # 1.0 s ahead (10 frames)
    assert not vdeg.near_contact(s, 9)
    assert vdeg.near_contact(s, 25) and not vdeg.near_contact(s, 26)   # 0.5 s behind (5 frames)
    s[20] = 0.; s[20, 19:22] = 1.                            # |F| = 1.73 < 2 counts
    assert not vdeg.near_contact(s, 20)


def test_launcher_vision_degrade(tmp_path):
    """VISION_DEGRADE=contact adds the five flags (defaults or overrides) and nothing else; none = unchanged."""
    from test_ours_model import _parse_launcher
    env_ = dict(TAPTIC_ROOT=str(tmp_path / 'data'), MODEL_PATH='m', VQVAE_CKPT='vq.pt', OUTPUT_DIR=str(tmp_path / 'o'),
                RUN_NAME='r', EXPERIMENT_NAME='e', VARIANT='vanilla')
    L_ = 'scripts/midtrain_taptic_ours.sh'
    base = _parse_launcher(L_, env_, tmp_path)
    assert base['vision_degrade'] == 'none'
    assert _parse_launcher(L_, {**env_, 'VISION_DEGRADE': 'none'}, tmp_path) == base
    got = _parse_launcher(L_, {**env_, 'VISION_DEGRADE': 'contact', 'VISION_DEGRADE_FLOOR': '0.2'}, tmp_path)
    keys = {'vision_degrade', 'vision_degrade_start', 'vision_degrade_floor', 'vision_degrade_ramp_end',
            'vision_degrade_other', 'vision_degrade_cam_prob'}
    assert got['vision_degrade'] == 'contact' and got['vision_degrade_floor'] == pytest.approx(.2)
    assert got['vision_degrade_start'] == pytest.approx(.8) and got['vision_degrade_other'] == pytest.approx(.25)
    assert {k: v for k, v in got.items() if k not in keys} == {k: v for k, v in base.items() if k not in keys}
    bad = subprocess.run(['bash', '-c', 'accelerate() { :; }; export -f accelerate; bash ' + str(REPO / L_)],
                         env={**os.environ, **env_, 'VISION_DEGRADE': 'x'}, capture_output=True, text=True)
    assert bad.returncode == 2 and 'VISION_DEGRADE' in bad.stderr


# ── real data ───────────────────────────────────────────────────────────────

def _ds(env, **kw):
    from qwen_vla.taptic_dataset import TRexTapticDataset
    cfg = copy.copy(env.cfg)
    cfg.tactile_delay_ms, cfg.use_risk_tokens, cfg.risk_stats = [0], 0, ''
    cfg.cascaded_split_mode = 'fixed'
    for k, v in kw.items():
        setattr(cfg, k, v)
    return TRexTapticDataset(cfg, env.proc, SimpleNamespace(print=print), episode_ids=env.ids, _stats=env.stats)


ALWAYS = dict(vision_degrade='contact', vision_degrade_start=1., vision_degrade_floor=1., vision_degrade_ramp_end=.75,
              vision_degrade_other=1., vision_degrade_cam_prob=1.)


@real
def test_dataset_degrades_training_images_only(env):
    """Option on (probability 1 everywhere): every training sample's camera images change, FLARE targets, actions and
    touch do not; the validation split is untouched; option off = no extra keys and identical images."""
    off, on = _ds(env), _ds(env, **ALWAYS)
    assert not off.vision_degrade_on and on.vision_degrade_on
    idx = list(range(4))
    a_items, b_items = [off[i] for i in idx], [on[i] for i in idx]
    for a, b in zip(a_items, b_items):
        assert a['near_contact'] is False and isinstance(b['near_contact'], bool)
        assert np.array_equal(a['action_chunk'], b['action_chunk']) and np.array_equal(a['head'], b['head'])
    torch.manual_seed(0)
    A = off.collate_fn(a_items)
    torch.manual_seed(0)
    on.set_vision_progress(0.)
    B = on.collate_fn(b_items)
    assert 'vision_degraded' not in A and B['vision_degraded'].all()
    assert A['pixel_values'].shape == B['pixel_values'].shape
    assert not torch.equal(A['pixel_values'], B['pixel_values'])
    if A['flare_pixel_values'] is not None:
        assert torch.equal(A['flare_pixel_values'], B['flare_pixel_values'])
    assert torch.equal(A['norm_actions'], B['norm_actions']) and torch.equal(A['tactile_f6s'], B['tactile_f6s'])
    val_on, val_off = on.create_val_split(), off.create_val_split()
    j = list(range(min(4, len(val_on))))
    V1, V0 = val_on.collate_fn([val_on[i] for i in j]), val_off.collate_fn([val_off[i] for i in j])
    assert 'vision_degraded' not in V1 and torch.equal(V1['pixel_values'], V0['pixel_values'])


@real
def test_dataset_schedule_reaches_workers_and_contact_weighting(env):
    """Floor 0 after the ramp: nothing degraded at progress 1; 'other' 0: only near-contact samples are degraded."""
    on = _ds(env, **{**ALWAYS, 'vision_degrade_floor': 0., 'vision_degrade_other': 0.})
    items = [on[i] for i in range(0, min(len(on), 400), 25)]
    on.set_vision_progress(1.)
    B = on.collate_fn(items)
    assert not B['vision_degraded'].any()
    on.set_vision_progress(0.)
    B = on.collate_fn(items)
    assert torch.equal(B['vision_degraded'], B['vision_near_contact'])
    # shared memory: a running (persistent) worker sees a progress change made in the main process
    every = _ds(env, **{**ALWAYS, 'vision_degrade_floor': 0.})          # start 1 everywhere, floor 0
    every.set_vision_progress(1.)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(every, list(range(40))), batch_size=4,
                                         collate_fn=every.collate_fn, num_workers=1, persistent_workers=True,
                                         prefetch_factor=2)
    batches = iter(loader)
    assert not next(batches)['vision_degraded'].any()
    every.set_vision_progress(0.)
    last = list(batches)[-1]                                # built well after the change (2 batches prefetched)
    assert last['vision_degraded'].all()
