"""Force targets (docs/TAPTIC_FORCE_TARGETS.md, --taptic_force_targets 1): fingertip |F| per finger appended to the
action chunk (21 -> 26 dims), its train-only bounds, the 21 -> 26 checkpoint growth, the contract, the launcher
switch, the evaluation metrics and the reference force loop.

Unit tests run anywhere (tiny random models on CPU, a synthetic TAPTIC root). Real-data parts need TAPTIC_ROOT and
TAPTIC_PROCESSOR, as in test_ours_data.py / test_touch.py.
"""
import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT, PROCESSOR = os.environ.get('TAPTIC_ROOT'), os.environ.get('TAPTIC_PROCESSOR')
real = pytest.mark.skipif(not ROOT or not PROCESSOR, reason='set TAPTIC_ROOT and TAPTIC_PROCESSOR')
if ROOT and PROCESSOR:
    from test_ours_data import env  # noqa: F401,E402  (module-scoped fixture)


# ── force targets in the data ───────────────────────────────────────────────

def _state(n=30, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.normal(0, 1, (n, 40)).astype(np.float32)
    s[:, 19:34] = rng.integers(-40, 40, (n, 15))
    s[:, 37:40] = rng.normal(0, .01, (n, 3))
    a = np.concatenate([s[:, 34:37], s[:, 37:40], rng.uniform(0, 1, (n, 12))], 1).astype(np.float32)
    return s, a


def test_force_target_chunk_values_and_index_rules():
    from taptic.actions import chunk_21d, chunk_26d, force_target_chunk
    s, a = _state()
    idx = np.arange(5, 21)
    f = force_target_chunk(s, idx)
    assert f.shape == (16, 5) and f.dtype == np.float32
    ref = np.linalg.norm(s[idx, 19:34].reshape(16, 5, 3).astype(np.float64), axis=-1)
    assert np.allclose(f, ref, atol=1e-5)
    # explicit index arrays: a caller may clamp/pad (e.g. repeat the last frame) with its own rule
    clamped = np.minimum(np.arange(20, 36), len(s) - 1)
    g = force_target_chunk(s, clamped)
    assert np.array_equal(g[-6:], np.repeat(g[-6:-5], 6, axis=0))
    with pytest.raises(IndexError):
        force_target_chunk(s, np.arange(20, 36))            # no hidden clamping
    with pytest.raises(IndexError):
        force_target_chunk(s, np.arange(-1, 15))
    c = chunk_26d(s, a, 5)
    assert c.shape == (16, 26) and np.array_equal(c[:, :21], chunk_21d(s, a, 5)) and np.array_equal(c[:, 21:], f)


def _synthetic(tmp_path, source_repo=True):
    from synthetic_root import build
    root = build(tmp_path / 'root')
    if source_repo:   # make_stats selects by source_repo (absent in the bare synthetic export)
        p = root / 'meta/episodes/chunk-000/file-000.parquet'
        e = pd.read_parquet(p)
        e['source_repo'] = 'SYN/' + e.source_task.astype(str)
        e.to_parquet(p)
    return root


@pytest.mark.parametrize('normalization', ['trex_q01_q99_per_step_clipped', 'affine_train_minmax_unclipped'])
def test_fit_stats_force_block_and_unchanged_default(tmp_path, normalization):
    from taptic.data import Source, fit_stats
    from taptic.actions import force_target_chunk
    from taptic.force_targets import validate_force_stats
    src = Source(_synthetic(tmp_path))
    base = fit_stats(src, normalization=normalization)
    st = fit_stats(src, normalization=normalization, force_targets=True)
    assert 'force' not in base['taptic']
    assert {k: v for k, v in st['taptic'].items() if k != 'force'} == base['taptic']   # nothing else changes
    f = validate_force_stats(st['taptic'], st['taptic']['action'])
    # bounds from the training chunks only
    chunks = []
    for ep in base['taptic']['train_episodes']:
        s = np.stack(src.frames(ep)['observation.state']).astype(np.float32)
        chunks += [force_target_chunk(s, np.arange(t, t + 16)) for t in src.anchors(ep)]
    C = np.stack(chunks)
    if normalization.startswith('trex'):
        assert np.allclose(f['q01'], np.quantile(C, .01, axis=0), atol=1e-5)
        assert np.allclose(f['q99'], np.quantile(C, .99, axis=0), atol=1e-5)
    else:
        assert np.allclose(f['min'], C.reshape(-1, 5).min(0)) and np.allclose(f['max'], C.reshape(-1, 5).max(0))


def test_make_stats_force_flag_and_parent_bounds(tmp_path):
    root = _synthetic(tmp_path)
    run = lambda *a: subprocess.run([sys.executable, '-I', str(REPO / 'scripts/taptic/make_stats.py'), '--root', str(root), *a],
                                    capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(REPO)})
    plain, forced, child, child2 = (tmp_path / f'{n}.json' for n in ('plain', 'force', 'child', 'child2'))
    assert run('--out', str(plain)).returncode == 0
    r = run('--force-targets', '--out', str(forced))
    assert r.returncode == 0, r.stderr
    P, F = json.loads(plain.read_text())['taptic'], json.loads(forced.read_text())['taptic']
    assert 'force' not in P and 'force' in F and P['action'] == F['action']
    # parent without force bounds -> fresh force bounds, recorded
    r = run('--force-targets', '--action-bounds-from', str(plain), '--out', str(child))
    assert r.returncode == 0, r.stderr
    C = json.loads(child.read_text())['taptic']
    assert C['force'] == F['force'] and C['force_bounds_from'].startswith('fresh') and C['action'] == P['action']
    # parent with force bounds -> kept
    par = json.loads(forced.read_text())
    par['taptic']['force']['q99'] = (np.asarray(par['taptic']['force']['q99']) + 5).tolist()
    (tmp_path / 'par.json').write_text(json.dumps(par))
    r = run('--force-targets', '--action-bounds-from', str(tmp_path / 'par.json'), '--out', str(child2))
    assert r.returncode == 0, r.stderr
    C2 = json.loads(child2.read_text())['taptic']
    assert C2['force'] == par['taptic']['force'] and C2['force_bounds_from'] == 'parent'


def test_chunk_normalization_and_force_stats_checks():
    from taptic.data import normalize, denormalize
    from taptic.force_targets import denormalize_chunk, normalize_chunk, validate_force_stats, fit_force_bounds
    rng = np.random.default_rng(1)
    A = rng.normal(0, 1, (50, 16, 21)).astype(np.float32)
    Fc = np.abs(rng.normal(10, 5, (50, 16, 5))).astype(np.float32)
    act = {'q01': np.quantile(A, .01, 0).tolist(), 'q99': np.quantile(A, .99, 0).tolist()}
    fs = fit_force_bounds(Fc, per_step=True)
    x = np.concatenate([A, Fc], -1)
    # position-only path = the original normalize
    assert np.array_equal(normalize_chunk(A, act), normalize(A, act))
    assert np.array_equal(denormalize_chunk(A, act), denormalize(A, act))
    y = normalize_chunk(x, act, fs)
    assert y.shape == x.shape and np.array_equal(y[..., :21], normalize(A, act)) and np.array_equal(y[..., 21:], normalize(Fc, fs))
    inside = (np.abs(y) < 1).all(-1)
    back = denormalize_chunk(y, act, fs)
    assert np.allclose(back[inside], x[inside], atol=1e-4)
    with pytest.raises(ValueError, match='26'):
        normalize_chunk(A, act, fs)
    with pytest.raises(ValueError, match='force'):
        validate_force_stats({'action': act}, act)
    with pytest.raises(ValueError, match='normalization'):
        validate_force_stats({'force': fit_force_bounds(Fc, per_step=False)}, act)
    bad = dict(fs, q01=np.zeros((16, 4)).tolist())
    with pytest.raises(ValueError, match='invalid'):
        validate_force_stats({'force': bad}, act)


def test_validate_config_action_dim_follows_the_switch():
    from qwen_vla.taptic_dataset import validate_config
    base = dict(action_chunk=16, use_tactile_vec=1, taptic_tactile_input='sdk_force', use_tactile_vqvae=1,
                use_tactile_code=1, cascaded_split_mode='fixed', cascaded_split_step=6, cascaded_total_steps=10)
    validate_config(SimpleNamespace(action_dim=21, **base))
    validate_config(SimpleNamespace(action_dim=26, taptic_force_targets=1, **base))
    with pytest.raises(ValueError, match='action_dim=21'):
        validate_config(SimpleNamespace(action_dim=26, **base))
    with pytest.raises(ValueError, match='action_dim=26'):
        validate_config(SimpleNamespace(action_dim=21, taptic_force_targets=1, **base))
    with pytest.raises(ValueError, match='0 or 1'):
        validate_config(SimpleNamespace(action_dim=26, taptic_force_targets=2, **base))


# ── model: 21 -> 26 growth and contract ─────────────────────────────────────

def _tiny(action_dim=21, force_targets=0, seed=0):
    from test_ours_model import text_config, VQ
    from qwen_vla import Qwen3VLVLAModel
    from midtrain import reinit_tactile_expert
    torch.manual_seed(seed)
    kw = {'force_targets': force_targets} if force_targets else {}
    m = Qwen3VLVLAModel(text_config(), action_dim=action_dim, action_chunk=16, tacf6_dim=3, tactile_intermediate_size=64,
                        use_tactile_code=True, vqvae_codebook_size=16, use_tactile_vqvae=True, vqvae_config=VQ.to_dict(),
                        **kw).float()
    m.initialize_vla_weights()
    m.load_tactile_vqvae({'model_state': m.tactile_vqvae.state_dict(),
                          'stats': {'tacf6_min': -60 * np.ones(15), 'tacf6_max': 60 * np.ones(15),
                                    'tacf6_mask': np.ones(15, bool)}})
    reinit_tactile_expert(m)
    torch.nn.init.normal_(m.final_layer.mlp.fc2.weight, std=.05)
    torch.nn.init.normal_(m.final_layer.mlp.fc2.bias, std=.05)
    return m.eval()


GROWN = {'x_embedder.mlp.fc1.weight': 1, 'final_layer.mlp.fc2.weight': 0, 'final_layer.mlp.fc2.bias': 0,
         'final_layer_tactile.mlp.fc2.weight': 0, 'final_layer_tactile.mlp.fc2.bias': 0}


def test_model_switch_and_contract_key():
    m21, m26 = _tiny(), _tiny(26, 5)
    assert 'force_targets' not in m21.architecture_contract()          # every other model's contract unchanged
    assert m26.architecture_contract()['force_targets'] == 5 and m26.architecture_contract()['action_dim'] == 26
    with pytest.raises(ValueError, match='force_targets'):
        _tiny(24, 3)


def test_growth_copies_old_rows_zeroes_new_ones_and_keeps_the_21_dims():
    from qwen_vla.contract import load_with_contract
    from test_ours_model import ctx, partial, B, AC
    m21 = _tiny(seed=0)
    m26 = _tiny(26, 5, seed=123)                                         # different init: everything must come from m21
    sd = m21.state_dict()
    rep = load_with_contract(m26, sd, m21.architecture_contract(), log=lambda *a: None)
    assert set(rep['force_grown']) == set(GROWN) and not rep['shape_mismatch_skipped']
    assert not rep['missing'] and not rep['unexpected']
    new = m26.state_dict()
    for k, ax in GROWN.items():
        old = sd[k]
        n_old = old.shape[ax]
        assert rep['force_grown'][k] == [list(old.shape), list(new[k].shape)] and new[k].shape[ax] == n_old + 5
        assert torch.equal(new[k].narrow(ax, 0, n_old), old)
        assert not new[k].narrow(ax, n_old, 5).any()
    for k, v in sd.items():                                              # everything else identical
        if k not in GROWN:
            assert torch.equal(new[k], v), k
    # layers (fp32, exact): the force inputs do not change the action embedding; the 21 old outputs are unchanged and
    # the 5 new ones are 0
    g = torch.Generator().manual_seed(7)
    x21, xf, h = torch.randn(2, 16, 21, generator=g), torch.randn(2, 16, 5, generator=g), torch.randn(2, 16, 64, generator=g)
    with torch.no_grad():
        assert torch.allclose(m26.x_embedder(torch.cat([x21, xf], -1)), m21.x_embedder(x21), atol=1e-6)
        for name in ('final_layer', 'final_layer_tactile'):
            o21, o26 = getattr(m21, name)(h), getattr(m26, name)(h)
            assert torch.allclose(o26[..., :21], o21, atol=1e-6) and not o26[..., 21:].any()
    # full sampler (bf16 autocast, as the other model tests): the 21 shared dims follow the base model's flow up to
    # bf16 GEMM rounding; the force dims keep their start noise (velocity exactly 0)
    c = ctx()
    torch.manual_seed(0)
    nf = torch.randn(B, 16, 5)
    c26 = dict(c, noise=torch.cat([c['noise'], nf], -1))
    with torch.no_grad(), AC:
        x21, cache21, n21, tau21 = partial(m21, c, 6, risk=False)
        x26, cache26, n26, tau26 = partial(m26, c26, 6, risk=False)
        kw = dict(tactile_f6=c['tac'], tactile_f6_history=c['hist'])
        y21 = m21.tactile_flow_continue(cache21, c['pos'], n21, x21, tau21, **kw)
        y26 = m26.tactile_flow_continue(cache26, c['pos'], n26, x26, tau26, **kw)
    for a26, a21 in ((x26, x21), (y26, y21)):
        assert torch.allclose(a26[..., :21].float(), a21.float(), atol=2e-2, rtol=2e-2), \
            float((a26[..., :21].float() - a21.float()).abs().max())
        assert torch.allclose(a26[..., 21:].float(), nf, atol=1e-2, rtol=1e-2)


def test_contract_refuses_every_other_force_mismatch():
    from qwen_vla.contract import load_with_contract, check_architecture
    m21, m26 = _tiny(), _tiny(26, 5)
    with pytest.raises(ValueError, match='force targets'):
        load_with_contract(m21, m26.state_dict(), m26.architecture_contract(), log=lambda *a: None)
    m26_plain = _tiny(26, 0)                                             # 26 dims but no force switch
    with pytest.raises(ValueError, match='action_dim'):
        load_with_contract(m26_plain, m21.state_dict(), m21.architecture_contract(), log=lambda *a: None)
    with pytest.raises(ValueError, match='force_targets=3'):
        check_architecture(m26.architecture_contract(), dict(m26.architecture_contract(), force_targets=3, action_dim=24))
    with pytest.raises(ValueError, match='growth'):
        check_architecture(m26.architecture_contract(), dict(m21.architecture_contract(), action_dim=20))
    # same layout on both sides: plain load, no growth
    rep = load_with_contract(_tiny(26, 5, seed=4), m26.state_dict(), m26.architecture_contract(), log=lambda *a: None)
    assert 'force_grown' not in rep and not rep['shape_mismatch_skipped']
    # pre-contract checkpoint (no architecture block): growth by shape, still exact
    rep = load_with_contract(_tiny(26, 5, seed=5), m21.state_dict(), {'risk_tokens': False, 'source': 'pre-contract'},
                             log=lambda *a: None)
    assert set(rep['force_grown']) == set(GROWN)


def test_trainer_force_options():
    from midtrain import force_target_options
    ok = dict(data_format='taptic', action_dim=26, taptic_force_targets=1)
    assert force_target_options(SimpleNamespace(data_format='taptic', action_dim=21)) == 0
    assert force_target_options(SimpleNamespace(**ok)) == 5
    with pytest.raises(ValueError, match='action_dim 26'):
        force_target_options(SimpleNamespace(**dict(ok, action_dim=21)))
    with pytest.raises(ValueError, match='freeze'):
        force_target_options(SimpleNamespace(**ok, freeze_tactile_expert=1))
    with pytest.raises(ValueError, match='taptic'):
        force_target_options(SimpleNamespace(**dict(ok, data_format='json')))


def test_launcher_force_targets_switch(tmp_path):
    """TACTILE_FORCE_TARGETS=1 sets --action_dim 26 and --taptic_force_targets 1 and nothing else; unset / 0 =
    unchanged (action_dim 21); other values are refused."""
    from test_ours_model import _parse_launcher
    env = dict(TAPTIC_ROOT=str(tmp_path / 'data'), MODEL_PATH='m', VQVAE_CKPT='vq.pt', OUTPUT_DIR=str(tmp_path / 'o'),
               RUN_NAME='r', EXPERIMENT_NAME='e', VARIANT='vanilla', RESUME_CHECKPOINT='ck', RESUME_SOURCE='midtrain')
    L_ = 'scripts/midtrain_taptic_ours.sh'
    base = _parse_launcher(L_, env, tmp_path)
    assert base['taptic_force_targets'] == 0 and base['action_dim'] == 21
    assert _parse_launcher(L_, {**env, 'TACTILE_FORCE_TARGETS': '0'}, tmp_path) == base
    got = _parse_launcher(L_, {**env, 'TACTILE_FORCE_TARGETS': '1'}, tmp_path)
    assert got['taptic_force_targets'] == 1 and got['action_dim'] == 26
    diff = {k for k in got if got[k] != base.get(k)}
    assert diff == {'taptic_force_targets', 'action_dim'}
    bad = subprocess.run(['bash', '-c', 'accelerate() { :; }; export -f accelerate; bash ' + str(REPO / L_)],
                         env={**os.environ, **env, 'TACTILE_FORCE_TARGETS': '2'}, capture_output=True, text=True)
    assert bad.returncode == 2 and 'TACTILE_FORCE_TARGETS' in bad.stderr


# ── evaluation metrics, noise, reference loop ───────────────────────────────

def test_force_metrics_on_a_synthetic_case():
    from taptic.force_targets import force_metrics
    rng = np.random.default_rng(3)
    gt = np.abs(rng.normal(5, 4, (40, 16, 5)))
    gt[:10] = 0.                                                          # 10 samples without contact
    perfect = force_metrics(gt.copy(), gt)
    assert np.allclose(perfect['mae_all'], 0) and np.allclose(perfect['r2_all'], 1)
    assert perfect['n_all'] == 40 and perfect['n_contact'] == 30
    # persistence: the current force (step 0) held over steps 1..15
    pers = force_metrics(np.repeat(gt[:, :1], 16, 1), gt)
    assert np.allclose(pers['mae_all'], pers['mae_persist_all']) and np.allclose(pers['r2_all'], pers['r2_persist_all'])
    exp = np.abs(np.repeat(gt[:, :1], 15, 1) - gt[:, 1:]).reshape(-1, 5).mean(0)
    assert np.allclose(pers['mae_persist_all'], exp)
    noisy = force_metrics(gt + rng.normal(0, 1, gt.shape), gt)
    assert all(0 < r < 1 for r in noisy['r2_all']) and np.allclose(noisy['mae_all'], .8, atol=.1)
    sub = force_metrics(gt.copy(), gt, mask=np.arange(40) < 20)
    assert sub['n_all'] == 20 and sub['n_contact'] == 10
    with pytest.raises(ValueError):
        force_metrics(gt[..., :4], gt[..., :4])


def test_seeded_noise_keeps_the_position_only_draw():
    from taptic.force_targets import seeded_noise
    a = seeded_noise(1234)
    b = seeded_noise(1234, 5)
    assert a.shape == (16, 21) and b.shape == (16, 26)
    assert torch.equal(a, torch.randn(16, 21, generator=torch.Generator().manual_seed(1234)))
    assert torch.equal(b[:, :21], a) and not torch.equal(b[:, 21:], torch.zeros(16, 5))


def test_reference_force_loop():
    from taptic.force_targets import ForceLoopConfig, force_loop_step, apply_force_offsets, target_at
    cfg = ForceLoopConfig(gain=(1e-2,) * 5, max_offset=.05, max_rate=.5, contact=2., target_cap=(20,) * 5)
    off = np.zeros(5)
    meas = np.array([10., 10., 0., 10., 30.])                             # finger 2 not in contact
    tgt = np.array([15., 5., 15., 40., 10.])                              # finger 3 above its cap (20)
    new, info = force_loop_step(off, tgt, meas, .01, cfg)
    assert np.allclose(new, [5e-4, -5e-4, 0., 1e-3, -2e-3])               # k (F* - F) dt, F* capped
    assert list(info['active']) == [True, True, False, True, True] and info['target_used'][3] == 20
    # integral: keeps accumulating, then clipped at max_offset
    o = np.zeros(5)
    for _ in range(2000):
        o, _ = force_loop_step(o, np.full(5, 20.), np.full(5, 5.), .01, cfg)
    assert np.allclose(o, .05)
    # rate limit: a large error cannot move the offset faster than max_rate
    big = ForceLoopConfig(gain=(10.,) * 5, max_offset=1., max_rate=.5)
    o2, info2 = force_loop_step(np.zeros(5), np.full(5, 100.), np.full(5, 3.), .01, big)
    assert np.allclose(o2, .005) and info2['rate_limited'].all()
    # contact lost: back to 0, rate-limited (no jump)
    o3, _ = force_loop_step(np.full(5, .05), np.zeros(5), np.zeros(5), .01, cfg)
    assert np.allclose(o3, .045)
    with pytest.raises(ValueError):
        force_loop_step(off, tgt, meas, 0., cfg)
    q = apply_force_offsets(np.zeros(12), np.array([.1, .2, .3, .4, .5]), cfg)
    assert np.allclose(q, [0, .1, .1, 0, .2, .2, .3, .3, .4, .4, .5, .5])
    slots = 1_000 + 100_000_000 * np.arange(16)
    F = np.arange(16)[:, None] * np.ones((1, 5))
    assert np.allclose(target_at(F, slots, slots[3] + 50_000_000), 3.5)
    assert np.allclose(target_at(F, slots, 0), 0) and np.allclose(target_at(F, slots, 10 ** 12), 15)


def _old_loop(off, tgt, meas, dt, cfg):
    """The 1 Dec loop formula, kept here to check that the 2 Dec defaults do not change it."""
    tgt = np.maximum(np.minimum(tgt, cfg.target_cap) if cfg.target_cap is not None else tgt, 0.)
    active = meas > cfg.contact
    want = np.clip(np.where(active, off + np.asarray(cfg.gain) * (tgt - meas) * dt, 0.), -cfg.max_offset, cfg.max_offset)
    return off + np.clip(want - off, -cfg.max_rate * dt, cfg.max_rate * dt)


def test_force_loop_new_options_defaults_unchanged_and_behaviour():
    from taptic.force_targets import ForceLoopConfig, force_loop_step
    rng = np.random.default_rng(0)
    cfg = ForceLoopConfig(gain=(1e-2, 2e-2, 3e-3, 0., 5e-3), max_offset=.05, max_rate=.5, target_cap=(20,) * 5)
    off = np.zeros(5)
    for _ in range(300):                                                    # defaults: identical to the 1 Dec loop
        tgt, meas = rng.uniform(0, 40, 5), rng.uniform(0, 30, 5)
        new, info = force_loop_step(off, tgt, meas, .013, cfg)
        assert np.allclose(new, _old_loop(off, tgt, meas, .013, cfg)) and not info['safety']
        off = new
    base = dict(gain=(1e-2,) * 5, max_offset=.05, max_rate=.5)
    meas, tgt = np.full(5, 10.), np.array([10.5, 13., 7., 10., 30.])
    o, _ = force_loop_step(np.zeros(5), tgt, meas, .01, ForceLoopConfig(**base, deadband=1.))
    assert np.allclose(o, [0., 2e-4, -2e-4, 0., 1.9e-3])                    # |err| - 1 count, sign kept
    o, i = force_loop_step(np.zeros(5), tgt, meas, .01, ForceLoopConfig(**base, enabled=(True, False, True, True, True)))
    assert o[1] == 0 and not i['active'][1] and i['active'][0]
    o, _ = force_loop_step(np.full(5, .02), meas, meas, .01, ForceLoopConfig(**base, leak=2.))
    assert np.allclose(o, .02 * (1 - .02))                                  # zero error: decays at the leak rate
    o, i = force_loop_step(np.full(5, .02), tgt, np.array([10, 10, 10, 10, 60.]), .01,
                           ForceLoopConfig(**base, safety_force=50.))
    assert i['safety'] and not i['active'].any() and np.allclose(o, .02 - .005)   # back towards 0, rate-limited
    o, i = force_loop_step(np.full(5, .05), np.full(5, 30.), meas, .01, ForceLoopConfig(**base))
    assert i['at_limit'].all()


def test_force_loop_class_log_and_tuning_helpers(tmp_path):
    from taptic.force_targets import (ForceLoop, ForceLoopConfig, simulate_loop, stiffness_from_step, suggest_gain,
                                      summarize_log)
    loop = ForceLoop(ForceLoopConfig(gain=(1e-2,) * 5, max_offset=.05, max_rate=.5))
    q = np.linspace(0, 1, 12)
    out, info = loop.step(0, np.full((5, 3), 10.), q)                      # no plan yet: the policy's commands
    assert info is None and np.array_equal(out, q)
    with pytest.raises(ValueError):
        loop.set_plan({'force_targets': None, 'slot_ns': np.arange(16)})
    slots = 10 ** 9 + 100_000_000 * np.arange(16)
    loop.set_plan({'force_targets': np.full((16, 5), 20.), 'slot_ns': slots})
    f = np.zeros((5, 3)); f[:, 2] = 10.                                    # |F| = 10 per finger
    t = 10 ** 9
    for _ in range(10):
        t += 13_000_000
        out, info = loop.step(t, f, q)
    assert (loop.offset > 0).all() and np.allclose(out[[1, 2]], q[[1, 2]] + loop.offset[0])
    before = loop.offset.copy()
    out, info = loop.step(t + 5 * 10 ** 9, f, q)                            # 5 s gap: dt clipped to max_dt (0.05 s)
    assert np.allclose(loop.offset - before, np.minimum(1e-2 * 10 * .05, .5 * .05))
    loop.save_log(tmp_path / 'trial.npz')
    z = np.load(tmp_path / 'trial.npz')
    assert z['f_star'].shape == (11, 5) and np.allclose(z['f'], 10.) and z['gain'].shape == (5,)
    s = summarize_log(loop.log)
    assert np.allclose(s['mean_abs_error'], 10.) and s['contact_ticks'] == [11] * 5
    loop.reset()
    assert loop.plan is None and not loop.log['t_ns'] and not loop.offset.any()
    S = stiffness_from_step(np.radians(2.), [4, 4, 4, 4, 4], [8, 6, 5, 4.5, 4.2])
    assert np.allclose(S, np.array([4, 2, 1, .5, .2]) / np.radians(2.))
    with pytest.raises(ValueError):
        stiffness_from_step(0., [0] * 5, [1] * 5)
    assert np.allclose(suggest_gain([100., 50.], tau=.5), [.02, .04])
    # a gain for tau = 0.5 s with 40 ms latency: first-order step, 90% at ~2.3 tau, no oscillation
    _, F, _, r = simulate_loop(100., float(suggest_gain(100., .5)), latency_s=.04, f_target=8., f_start=4.,
                               cfg=ForceLoopConfig(max_offset=1., max_rate=10.))
    assert .9 < r['t90_s'] < 1.6 and not r['oscillating'] and r['overshoot'] < .5
    # 30x that gain with the same latency rings
    _, _, _, r2 = simulate_loop(100., 30 * float(suggest_gain(100., .5)), latency_s=.04, f_target=8., f_start=4.,
                                cfg=ForceLoopConfig(max_offset=1., max_rate=10.))
    assert r2['oscillating'] or r2['overshoot'] > 1.
    # offset limit too small for a soft finger: the target is never reached
    _, _, _, r3 = simulate_loop(30., float(suggest_gain(30., .5)), f_target=10., f_start=4.)
    assert np.isnan(r3['t90_s']) and abs(r3['offset_at_end_deg'] - 5.) < 1e-6


# ── real data: dataset and one trainer step with force targets ─────────────

def _ds(env, force=True, stats=None, **kw):
    from qwen_vla.taptic_dataset import TRexTapticDataset
    cfg = copy.copy(env.cfg)
    cfg.tactile_delay_ms, cfg.use_risk_tokens, cfg.risk_stats = [0], 0, ''
    cfg.cascaded_split_mode = 'fixed'
    if force:
        cfg.taptic_force_targets, cfg.action_dim = 1, 26
    for k, v in kw.items():
        setattr(cfg, k, v)
    return TRexTapticDataset(cfg, env.proc, SimpleNamespace(print=print), episode_ids=env.ids,
                             _stats=stats if stats is not None else env.stats)


@pytest.fixture(scope='module')
def force_stats(env):
    from taptic.data import fit_stats
    return fit_stats(env.src, env.stats['taptic']['train_episodes'], force_targets=True)


@real
def test_dataset_force_chunk_and_normalization(env, force_stats):
    from taptic.actions import chunk_21d, force_target_chunk
    with pytest.raises(ValueError, match='force'):
        _ds(env)                                                         # stats without the force block
    ds = _ds(env, stats=force_stats)
    base = _ds(env, force=False)
    ds._img = base._img = lambda *a: np.zeros((56, 56, 3), np.uint8)
    for i in range(0, len(ds), max(1, len(ds) // 12)):
        x, y = ds[i], base[i]
        ep, t = x['meta']['episode'], x['meta']['frame']
        _, s, a, _, _, _ = ds._episode(ep)
        assert x['action_chunk'].shape == (16, 26) and np.array_equal(x['action_chunk'][:, :21], y['action_chunk'])
        assert np.array_equal(x['action_chunk'][:, :21], chunk_21d(s, a, t))
        assert np.allclose(x['action_chunk'][:, 21:], force_target_chunk(s, np.arange(t, t + 16)))
    b = ds.collate_fn([ds[0], ds[1]])
    assert b['norm_actions'].shape == (2, 16, 26) and b['noisy_actions'].shape == (2, 16, 26)
    raw = np.stack([ds[0]['action_chunk'], ds[1]['action_chunk']])
    assert np.allclose(ds.denormalize_actions(ds.normalize_actions(raw)), raw, atol=1e-3)   # affine, unclipped


@real
def test_trainer_step_with_force_targets_grows_and_trains_the_new_rows(env, force_stats):
    import midtrain as trainer
    from qwen_vla.contract import load_with_contract
    from test_touch import _model, _args, _losses, FORCE_TASKS
    ds = _ds(env, stats=force_stats, tactile_force_tasks=FORCE_TASKS)
    rows = [i for i, (e, t) in enumerate(ds._rows) if e in env.natives]
    items = [x for x in (ds[i] for i in rows[::max(1, len(rows) // 40)]) if x['force_valid']]
    assert len(items) >= 2
    b = ds.collate_fn(items[:2])
    m21 = _model(env)
    # same tiny architecture with 26 dims, grown from the 21-D weights
    from qwen_vla import Qwen3VLVLAModel
    blob = torch.load(env.tmp / 'vq.pt', weights_only=False)
    m26 = Qwen3VLVLAModel(m21.config, action_dim=26, action_chunk=16, tacf6_dim=3, tactile_intermediate_size=64,
                          n_flare_tokens_per_frame=2, n_flare_steps=2, use_tactile_code=True, vqvae_codebook_size=16,
                          use_tactile_vqvae=True, vqvae_config=blob['config'], force_targets=5).float()
    rep = load_with_contract(m26, m21.state_dict(), m21.architecture_contract(), log=lambda *a: None)
    assert set(rep['force_grown']) == set(GROWN)
    m26.visual = m21.visual
    object.__setattr__(m26, '_rope_index_fn', m21._rope_index_fn)
    m26.train()
    res = _losses(trainer, m26, b, _args(tactile_self_handover=.5, tactile_force_contact_weight=3.))
    assert torch.isfinite(res['loss_act']) and torch.isfinite(res['loss_tac'])
    (res['loss_act'] + res['loss_tac']).backward()
    g_in = m26.x_embedder.mlp.fc1.weight.grad[:, 21:]
    g_out = m26.final_layer.mlp.fc2.weight.grad[21:]
    g_tac = m26.final_layer_tactile.mlp.fc2.weight.grad[21:]
    assert g_in.abs().sum() > 0 and g_out.abs().sum() > 0 and g_tac.abs().sum() > 0
