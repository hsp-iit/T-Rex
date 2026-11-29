"""Inference deployment: inputs identical to training, checkpoint loading, async engine, ZMQ.

Needs TAPTIC_ROOT and TAPTIC_PROCESSOR (the local tiny Qwen3-VL also serves as the base
model of a complete trex-ours checkpoint built here: model.pt + training_args.json +
stats_data.json + processor, loaded with the server's own load_policy()).
"""
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'scripts'))
ROOT, PROCESSOR = os.environ.get('TAPTIC_ROOT'), os.environ.get('TAPTIC_PROCESSOR')
pytestmark = pytest.mark.skipif(not ROOT or not PROCESSOR, reason='set TAPTIC_ROOT and TAPTIC_PROCESSOR')
MS = 1_000_000


@pytest.fixture(scope='module')
def env(tmp_path_factory):
    from transformers import AutoProcessor
    from taptic.data import Source, fit_stats
    from taptic.risk import RiskConfig, fit_risk_stats
    from tactile_vqvae.data.taptic import fit_force_stats, load_tracks
    from tactile_vqvae.models.tactile_vqvae import TactileVQVAE, TactileVQVAEConfig
    torch.set_num_threads(4)
    tmp = tmp_path_factory.mktemp('deploy')
    src = Source(ROOT)
    e = src.episodes
    nat = ~e.tactile_interpolated.astype(bool)
    natives = [int(g.index[0]) for _, g in e[(e.suggested_split == 'train') & nat].groupby('source_task')][:3]
    val = int(e[(e.suggested_split == 'val') & nat].index[0])
    stats = fit_stats(src, natives)
    vq_cfg = TactileVQVAEConfig(window=16, per_finger_dim=3, n_hands=1, in_channels=15, codebook_size=16,
                                hidden_channels=16, bottleneck_channels=32, embed_dim=16, granularity='finger',
                                input_signal='taptic_sdk_force')
    torch.manual_seed(0)
    torch.save({'config': vq_cfg.to_dict(), 'stats': fit_force_stats(load_tracks(src, natives, log=None)).to_dict(),
                'model_state': TactileVQVAE(vq_cfg).state_dict(),
                'data': {'source_identity': src.identity, 'train_episodes': natives, 'window': 16}}, tmp / 'vq.pt')
    rstats = fit_risk_stats(src, natives, RiskConfig(), log=None)
    (tmp / 'risk.json').write_text(json.dumps(rstats.to_dict()))
    proc = AutoProcessor.from_pretrained(PROCESSOR, local_files_only=True)
    return SimpleNamespace(src=src, natives=natives, val=val, ids=natives + [val], stats=stats, tmp=tmp,
                           rstats=rstats, vq_cfg=vq_cfg, proc=proc)


def _ta(env, span_ms=0., points=8, risk_tokens=1, split_mode='multi'):
    """training_args.json as scripts/midtrain.py writes it (fields the server reads)."""
    from taptic.risk import RiskConfig
    blob = torch.load(env.tmp / 'vq.pt', weights_only=False)
    return {'data_format': 'taptic', 'taptic_tactile_input': 'sdk_force',
            'tacf6_dim': 3 * points if span_ms > 0 else 3, 'tactile_history_span_ms': span_ms,
            'tactile_history_points': points, 'tactile_stale_ms': 50., 'tactile_gap_ms': 50.,
            'tactile_delay_ms': [0, 50, 100, 150], 'risk_definition': RiskConfig().to_dict(),
            'risk_stats_sha256': None, 'variant': 'ours' if risk_tokens else 'multisplit',
            'use_risk_tokens': risk_tokens, 'risk_n_frequencies': 8, 'risk_future_head_weight': 0.,
            'risk_future_probe': 0, 'model_path': PROCESSOR, 'image_size': [56, 56], 'action_dim': 21,
            'action_chunk': 16, 'use_robot_state': 0, 'use_tactile_deform': 0, 'use_tactile_vec': 1,
            'tactile_intermediate_size': 64, 'use_flare': 1, 'n_flare_tokens_per_frame': 2, 'n_flare_steps': 2,
            'flare_layer_index': -1, 'use_tactile_code': 1, 'vqvae_codebook_size': 16, 'use_tactile_vqvae': 1,
            'vqvae_config': blob['config'], 'cascaded_split_mode': split_mode, 'cascaded_splits': [.2, .4, .6],
            'cascaded_split_step': 6}


def _dataset(env, span_ms):
    from qwen_vla.taptic_dataset import TRexTapticDataset
    cfg = SimpleNamespace(lerobot_root=ROOT, action_dim=21, action_chunk=16, use_tactile_vec=1, use_tactile_deform=0,
                          use_tactile_vqvae=1, use_tactile_code=1, vqvae_window=16, vqvae_ckpt=str(env.tmp / 'vq.pt'),
                          taptic_tactile_input='sdk_force', use_robot_state=0, use_flare=0, image_size=(56, 56),
                          tactile_delay_offsets=[0], tactile_delay_ms=[0, 50, 100, 150], risk_stats='',
                          use_risk_tokens=0, cascaded_total_steps=10, cascaded_split_step=6,
                          cascaded_split_mode='multi', cascaded_splits=[.2, .4, .6], flow_time_precision='fp32',
                          tactile_stale_ms=50., tactile_gap_ms=50., tactile_history_span_ms=span_ms,
                          tactile_history_points=8)
    ds = TRexTapticDataset(cfg, env.proc, SimpleNamespace(print=print), episode_ids=env.ids, _stats=env.stats)
    ds._img = lambda *a: np.zeros((8, 8, 3), np.uint8)
    return ds


@pytest.mark.parametrize('span_ms', [0., 1000.])
def test_tactile_inputs_equal_training_loader_offline_and_online(env, span_ms):
    """The server's tactile tensors at F are the loader's, bit for bit, both from the
    offline track and from the online buffer fed with the same native samples."""
    from taptic.deploy import PolicyContract, tactile_inputs
    from taptic.force_history import build_force_track, read_force_samples
    from taptic.risk import OnlineRiskExtractor, RiskConfig, samples_from_sidecar
    ds = _dataset(env, span_ms)
    contract = PolicyContract(_ta(env, span_ms), env.stats)
    checked = 0
    for ep in env.natives:
        rows = [i for i, (e, _) in enumerate(ds._rows) if e == ep]
        sm, av = read_force_samples(ROOT, ep)
        tr = build_force_track(sm, av, env.src.clocks(ep))
        ok = np.flatnonzero(tr['segment'] >= 0)
        pause = np.flatnonzero(np.diff(env.src.clocks(ep)) > 150 * MS)
        stop = int(env.src.clocks(ep)[pause[0]]) if len(pause) else None
        online = OnlineRiskExtractor(env.rstats, RiskConfig(), keep_ms=span_ms + 800)
        online.ingest(samples_from_sidecar(sm.iloc[ok[0]:], av[ok[0]:]))
        for idx in rows[5::max(1, len(rows) // 10)][:10]:
            for d in (0, 50, 150):
                ds.delays_ns = (d * MS,)
                x = ds[idx]
                F = x['meta']['fast_ns']
                ref = tactile_inputs(ds._cache_force, F, contract, ds.force_stats)
                assert np.array_equal(ref['tactile_f6'], x['tactile_f6'])
                assert np.array_equal(ref['tactile_f6_history'], x['force_history'])
                assert ref['valid'] == x['force_valid']
                if stop is None or F < stop:
                    on = tactile_inputs(online.advance(F), F, contract, ds.force_stats)
                    assert np.array_equal(on['tactile_f6'], ref['tactile_f6'])
                    assert np.array_equal(on['tactile_f6_history'], ref['tactile_f6_history'])
                checked += 1
    assert checked >= 60 and contract.tacf6_dim == (24 if span_ms else 3)


def test_absolute_commands_reproduce_recorded_actions(env):
    from taptic.actions import chunk_21d, rotation_angle_error
    from taptic.deploy import PolicyContract, absolute_commands, denormalize_chunk
    from taptic.data import normalize
    contract = PolicyContract(_ta(env), env.stats)
    ep = env.natives[0]
    d = env.src.frames(ep)
    s, a = np.stack(d['observation.state']), np.stack(d.action)
    for t in (3, 40, 90):
        c = chunk_21d(s, a, t)
        back = denormalize_chunk(normalize(c, env.stats['taptic']['action']), contract)
        cmd = absolute_commands(back, s[t, 34:37], s[t, 37:40])
        np.testing.assert_allclose(cmd[:, :3], a[t:t + 16, :3], atol=2e-5)
        assert rotation_angle_error(cmd[:, 3:6], a[t:t + 16, 3:6]).max() < 1e-4
        np.testing.assert_allclose(cmd[:, 6:], a[t:t + 16, 6:], atol=2e-5)


def _checkpoint(env, risk_tokens=1, split_mode='multi'):
    """A complete trex-ours checkpoint directory, as save_checkpoint() writes it."""
    from qwen_vla import Qwen3VLVLAModel
    from midtrain import reinit_tactile_expert
    ta = _ta(env, risk_tokens=risk_tokens, split_mode=split_mode)
    out = env.tmp / f'ckpt_{risk_tokens}_{split_mode}'
    if (out / 'model.pt').exists():
        return out
    out.mkdir()
    torch.manual_seed(1)
    m = Qwen3VLVLAModel.from_pretrained_qwen3vl(
        PROCESSOR, action_dim=21, action_chunk=16, tacf6_dim=3, torch_dtype=torch.float32,
        tactile_intermediate_size=64, n_flare_tokens_per_frame=2, n_flare_steps=2, use_tactile_code=True,
        vqvae_codebook_size=16, use_tactile_vqvae=True, vqvae_config=ta['vqvae_config'],
        use_risk_tokens=bool(risk_tokens))
    m.initialize_vla_weights()
    m.load_tactile_vqvae(torch.load(env.tmp / 'vq.pt', weights_only=False))
    reinit_tactile_expert(m)
    torch.nn.init.normal_(m.final_layer.mlp.fc2.weight, std=.05)
    torch.save(m.state_dict(), out / 'model.pt')
    (out / 'training_args.json').write_text(json.dumps(ta))
    (out / 'stats_data.json').write_text(json.dumps(env.stats))
    env.proc.save_pretrained(str(out / 'processor'))
    return out


def _stream(env, ep):
    from taptic.force_history import build_force_track, read_force_samples
    from taptic.risk import samples_from_sidecar
    sm, av = read_force_samples(ROOT, ep)
    frames = env.src.clocks(ep)
    tr = build_force_track(sm, av, frames)
    ok = np.flatnonzero(tr['segment'] >= 0)
    return samples_from_sidecar(sm.iloc[ok[0]:], av[ok[0]:]), frames


def _images(env, ep, t):
    from taptic.data import CAMERAS
    from taptic.video import VideoReader
    row = env.src.episodes.loc[ep]
    r = VideoReader()
    out = []
    for cam in CAMERAS:
        p = env.src.info['video_path'].format(video_key=cam, chunk_index=int(row[f'videos/{cam}/chunk_index']),
                                              file_index=int(row[f'videos/{cam}/file_index']))
        out.append(r.frame(str(env.src.root / p), float(row[f'videos/{cam}/from_timestamp']) + t / 10, 10))
    return out


def _wait_ladder(engine, n, timeout=120):
    t0 = time.time()
    while engine.status()['ladders_built'] < n:
        assert time.time() - t0 < timeout, engine.status()
        time.sleep(.01)


@pytest.mark.parametrize('risk_tokens', [1, 0])
def test_async_engine_on_real_episode_with_loaded_checkpoint(env, risk_tokens):
    from taptic.deploy import load_policy
    from taptic.ours_server import AsyncOursEngine, gate_for
    ckpt = _checkpoint(env, risk_tokens)
    model, proc, contract = load_policy(ckpt, device='cpu', dtype=torch.float32, log=lambda *a: None)
    assert model.use_risk_tokens == bool(risk_tokens) and contract.image_size == (56, 56)
    engine = AsyncOursEngine(model, proc, contract, env.rstats, gate_for(contract, env.rstats, hysteresis=0.,
                                                                         min_dwell_ms=50), device='cpu')
    try:
        ep = env.val
        samples, frames = _stream(env, ep)
        d = env.src.frames(ep)
        state = np.stack(d['observation.state'])
        caption = str(env.src.episodes.loc[ep, 'caption'])
        reads = np.array([s['available_ns'] for s in samples])
        sent = 0
        results, slow_ids = [], []
        for t in range(20, 26):
            S = int(frames[t])
            n = int(np.searchsorted(reads, S, side='right'))
            head, wrist = _images(env, ep, t)
            r = engine.observe(S, head, wrist, caption, state[t, 34:37], state[t, 37:40], samples[sent:n])
            sent = n
            slow_ids.append(r['slow_id'])
            if t == 20:
                assert engine.act(S)['status'] == 'no_ladder'          # async: nothing built yet
                _wait_ladder(engine, 1)
            for F in reads[(reads >= S) & (reads < int(frames[t + 1]))]:
                n = int(np.searchsorted(reads, F, side='right'))
                out = engine.act(int(F), samples[sent:n])
                sent = n
                results.append(out)
        ok = [o for o in results if o['status'] in ('ok', 'tactile_missing_zero_inputs')]
        assert len(ok) > 30 and all(np.isfinite(o['commands']).all() for o in ok)
        assert all(o['commands'].shape == (16, 18) and o['chunk21'].shape == (16, 21) for o in ok)
        assert all(o['ladder_age_ms'] >= 0 and 0 <= o['first_unelapsed_slot'] <= 16 for o in ok)
        assert {o['slow_id'] for o in ok} <= set(slow_ids)
        # The ladder in use is never newer than the fast tick, and ages are reported honestly.
        assert all(o['slow_ns'] <= o['fast_ns'] for o in ok)
        assert any(o['ladder_older_than_training'] for o in ok) or max(o['ladder_age_ms'] for o in ok) <= 150
        st = engine.status()
        assert st['ladders_built'] >= 1 and not st['build_errors']
        # Commands are anchored at the pose of the slow tick that built the ladder.
        o = ok[-1]
        t_s = int(np.flatnonzero(frames == o['slow_ns'])[0])
        from taptic.deploy import absolute_commands
        np.testing.assert_array_equal(o['commands'], absolute_commands(o['chunk21'], state[t_s, 34:37], state[t_s, 37:40]))
        if risk_tokens:
            assert any(o['risk_S_valid'] for o in ok)
        print('ENGINE_RESULT', json.dumps({'risk_tokens': risk_tokens, 'fast_ticks': len(results), 'ok': len(ok),
                                           'ladders_built': st['ladders_built'], 'jobs_replaced': st['jobs_replaced'],
                                           'splits': sorted({o['gate']['selected_split'] for o in ok}),
                                           'max_ladder_age_ms': round(max(o['ladder_age_ms'] for o in ok), 1)}))
    finally:
        engine.close()


def test_fixed_split_checkpoint_is_always_served_at_its_split(env):
    from taptic.deploy import PolicyContract
    from taptic.ours_server import gate_for
    c = PolicyContract(_ta(env, risk_tokens=0, split_mode='fixed'), env.stats)
    g = gate_for(c, env.rstats, 'adaptive')
    assert g.mode == 'fixed' and g.fixed_split == .4 and g.fallback_split == .4


def test_checkpoint_contract_refusals(env, tmp_path):
    from taptic.deploy import PolicyContract, load_policy
    ta = _ta(env)
    with pytest.raises(ValueError, match='tacf6_dim'):
        PolicyContract({**ta, 'tactile_history_span_ms': 1000.}, env.stats)      # 24-D tokens expected
    with pytest.raises(ValueError, match='image_size'):
        PolicyContract(ta, env.stats, image_size=(384, 288))                      # not the training size
    with pytest.raises(ValueError, match='sdk_force'):
        PolicyContract({**ta, 'taptic_tactile_input': 'taxels'}, env.stats)
    # A checkpoint whose weights do not match its recorded layout is refused, not half-loaded.
    ckpt = _checkpoint(env, 1)
    bad = tmp_path / 'bad'
    bad.mkdir()
    for f in ('model.pt', 'stats_data.json'):
        (bad / f).write_bytes((ckpt / f).read_bytes())
    (bad / 'processor').symlink_to(ckpt / 'processor')
    (bad / 'training_args.json').write_text(json.dumps({**_ta(env), 'use_risk_tokens': 0,
                                                        'architecture': {'risk_tokens': True}}))
    with pytest.raises(ValueError, match='risk'):
        load_policy(bad, device='cpu', dtype=torch.float32, log=lambda *a: None)


def test_zmq_protocol_round_trip(env):
    import zmq
    import serve_taptic_ours as srv
    ckpt = _checkpoint(env, 1)
    args = SimpleNamespace(checkpoint=str(ckpt), base_model_path='', device='cpu', image_size=None,
                           risk_stats=str(env.tmp / 'risk.json'), allow_other_risk_stats=False, gate='adaptive',
                           hysteresis=0., min_dwell_ms=50., fixed_split=.4, seed=0)
    from taptic import deploy
    orig = deploy.load_policy
    srv.load_policy = lambda *a, **k: orig(*a, **{**k, 'dtype': torch.float32})
    engine = srv.make_engine(args, log=lambda *a: None)
    ctx = zmq.Context()
    rep, req = ctx.socket(zmq.REP), ctx.socket(zmq.REQ)
    port = rep.bind_to_random_port('tcp://127.0.0.1')
    req.connect(f'tcp://127.0.0.1:{port}')
    stop = threading.Event()

    def serve():
        while not stop.is_set():
            if rep.poll(50):
                msg = pickle.loads(rep.recv())
                try:
                    reply = srv.handle(engine, msg)
                except Exception as e:
                    reply = {'status': 'error', 'message': str(e)}
                rep.send(pickle.dumps(reply))
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    call = lambda m: (req.send(pickle.dumps(m)), pickle.loads(req.recv()))[1]
    try:
        hello = call({'type': 'hello'})
        assert hello['contract']['use_risk_tokens'] and hello['max_trained_delay_ms'] == 150
        ep = env.val
        samples, frames = _stream(env, ep)
        reads = np.array([s['available_ns'] for s in samples])
        state = np.stack(env.src.frames(ep)['observation.state'])
        S = int(frames[30])
        n = int(np.searchsorted(reads, S, side='right'))
        head, wrist = _images(env, ep, 30)
        assert call({'type': 'observe', 'slow_ns': S, 'head': head, 'wrist': wrist, 'caption': 'x',
                     'ee_position': state[30, 34:37], 'ee_rotvec_gd': state[30, 37:40],
                     'samples': samples[:n]})['status'] == 'queued'
        _wait_ladder(engine, 1)
        out = call({'type': 'act', 'fast_ns': S + 40 * MS, 'samples': samples[n:n + 3]})
        assert out['status'] in ('ok', 'tactile_missing_zero_inputs') and out['commands'].shape == (16, 18)
        assert call({'type': 'nope'})['status'] == 'error'
        assert call({'type': 'reset'})['status'] == 'ok' and call({'type': 'act', 'fast_ns': S + 50 * MS})['status'] == 'no_ladder'
    finally:
        stop.set()
        th.join(timeout=2)
        engine.close()
        srv.load_policy = orig


VANILLA_KEYS = ('data_format', 'taptic_tactile_input', 'tacf6_dim', 'tactile_layout', 'tactile_delay_offsets',
                'taptic_stats', 'model_path', 'action_dim', 'action_chunk', 'use_robot_state', 'use_tactile_deform',
                'use_tactile_vec', 'tactile_intermediate_size', 'training_stage', 'use_flare',
                'n_flare_tokens_per_frame', 'n_flare_steps', 'flare_layer_index', 'use_tactile_code',
                'vqvae_codebook_size', 'tactile_code_per_finger', 'use_tactile_vqvae', 'vqvae_config', 'paradigm',
                'cascaded_total_steps', 'cascaded_split_step', 'cascaded_split_mode', 'cascaded_splits',
                'flow_time_precision', 'tactile_stale_ms', 'tactile_legacy_stale_ms', 'tactile_gap_ms',
                'flare_frame_stride')


def test_vanilla_checkpoint_served_synchronously(env, tmp_path):
    """A checkpoint written by trex-vanilla (its training_args.json has none of the later
    fields) loads in the trex-ours server, is served at its fixed split 0.4 without risk
    tokens, and in synchronous mode each image gets one fast tick at F = S on its own
    ladder: ladder age 0, inside what the model saw in training (delay 0)."""
    from taptic.deploy import load_policy
    from taptic.ours_server import AsyncOursEngine, gate_for
    src_ckpt = _checkpoint(env, 0, 'fixed')
    van = tmp_path / 'vanilla'
    van.mkdir()
    ta = {**_ta(env, risk_tokens=0, split_mode='fixed'), 'tactile_layout': 'x', 'tactile_delay_offsets': [0],
          'taptic_stats': 'stats.json', 'training_stage': 2, 'tactile_code_per_finger': 0, 'paradigm': 'cascaded',
          'cascaded_total_steps': 10, 'flow_time_precision': 'fp32', 'tactile_legacy_stale_ms': 150.,
          'flare_frame_stride': 4}
    (van / 'training_args.json').write_text(json.dumps({k: ta[k] for k in VANILLA_KEYS}))
    for f in ('model.pt', 'stats_data.json'):
        (van / f).write_bytes((src_ckpt / f).read_bytes())
    (van / 'processor').symlink_to(src_ckpt / 'processor')
    model, proc, contract = load_policy(van, device='cpu', dtype=torch.float32, image_size=(56, 56),
                                        log=lambda *a: None)
    assert not model.use_risk_tokens and contract.delays_ms == (0,) and not contract.image_size_recorded
    gate = gate_for(contract, env.rstats, 'adaptive')
    assert gate.mode == 'fixed' and gate.fixed_split == .4
    engine = AsyncOursEngine(model, proc, contract, env.rstats, gate, device='cpu')
    try:
        ep = env.val
        samples, frames = _stream(env, ep)
        reads = np.array([s['available_ns'] for s in samples])
        state = np.stack(env.src.frames(ep)['observation.state'])
        sent, outs = 0, []
        for t in (20, 22, 24):
            S = int(frames[t])
            n = int(np.searchsorted(reads, S, side='right'))
            head, wrist = _images(env, ep, t)
            r = engine.observe(S, head, wrist, 'x', state[t, 34:37], state[t, 37:40], samples[sent:n])
            sent = n
            outs.append(engine.act(S, wait_slow_id=r['slow_id']))
        assert all(o['status'] in ('ok', 'tactile_missing_zero_inputs') for o in outs)
        assert [o['slow_id'] for o in outs] == [1, 2, 3]
        assert all(o['ladder_age_ms'] == 0 and not o['ladder_older_than_training'] for o in outs)
        assert all(o['gate']['selected_split'] == .4 and o['first_unelapsed_slot'] == 0 for o in outs)
    finally:
        engine.close()
