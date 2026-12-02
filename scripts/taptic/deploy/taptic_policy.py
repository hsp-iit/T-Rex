#!/usr/bin/env python
"""Reference deployment wrapper for a TAPTIC T-Rex checkpoint (vanilla architecture, fixed split 0.4).

No robot I/O: the caller feeds the two camera frames, the XHand fingertip force stream and the end-effector pose;
the wrapper returns 16 absolute commands. It runs the computation behind the 'tau0.4' rows of the TAPTIC offline
evaluation (the deployed output): the action expert runs 6 of the 10 flow steps from vision, the tactile expert
finishes them with the current touch. Guide for the first robot test: deploy/taptic_piggybank_20261129/README.md.

    import sys; sys.path.insert(0, '<repo>/scripts/taptic/deploy')
    from taptic_policy import TapticPolicy
    pol = TapticPolicy(ckpt_dir, vqvae='vq2_k64x2_delta.pt', model_path='Qwen3-VL-2B-Instruct',
                       caption='Insert the coin into the piggy bank.')
    pol.reset()                                   # every episode
    pol.add_touch([...])                          # every XHand read (~76 Hz)
    out = pol.act(left_rgb, wrist_rgb, ee_pos, ee_rotvec_gd, slow_ns=S)
    out['commands']                               # [16, 18] absolute targets for S, S + 100 ms, ..., S + 1.5 s

Inputs (same conventions as the TAPTIC recordings; docs/taptic.md, taptic/constants.py):
  left_rgb, wrist_rgb   uint8 [H, W, 3] RGB frames of observation.images.left (scene) / .wrist (recorded at
                        640 x 480; resized here to 384 x 288 with PIL LANCZOS, as in training)
  touch samples         every XHand read: dict(read_ns, available_ns, force [5, 3] SDK calc_force raw counts
                        (thumb, index, middle, ring, little; x, y, z), joints [12], sequence, reset_sequence,
                        read_errors, dropped); times in ns on CLOCK_MONOTONIC (time.monotonic_ns), the recorder's
                        clock. available_ns = when the sample reached the policy process (>= read_ns).
  ee_pos, ee_rotvec_gd  measured flange pose at the camera time S (observation.state[34:37], [37:40]: m, URDF base
                        frame; rotation vector in the 'gripper_down' convention). Not a model input: it is the
                        reference frame of the predicted chunk (deltas relative to the pose at S).
  slow_ns               camera time S of the frame pair; fast_ns (default S): time of the touch reading used.
Output:
  commands  [16, 18]    absolute targets for the slots S + k * 100 ms (k = 0..15): ee x, y, z (m), ee rotvec
                        (gripper_down), 12 XHand joint targets (rad, taptic/constants.py XHAND_JOINTS order) = the
                        recorder's action convention (ee.x .. ee.wz, xhand.action.*)
  delta     [16, 21]    the model's denormalized chunk (dp, rot6d, 12 joints) relative to the pose at S
  touch_valid           False when the newest force sample is older than 50 ms or the stream broke (gap > 50 ms,
                        counter reset/drop): the model then gets zero touch inputs, as in training
  force_targets [16, 5] force-target checkpoints only (training_args architecture force_targets = 5,
                        docs/TAPTIC_FORCE_TARGETS.md): fingertip force magnitude |F| (SDK counts, thumb..little) the
                        policy wants at each slot; None for the other checkpoints. A robot-side loop tracks it with the
                        measured force: taptic.force_targets.force_loop_step (integral loop, clip and rate limit) +
                        apply_force_offsets, at the touch rate (~76 Hz), F* of the current time from target_at():
                            from taptic.force_targets import ForceLoopConfig, force_loop_step, apply_force_offsets, target_at
                            cfg = ForceLoopConfig(gain=..., target_cap=<task q99 force>)        # gains set on the robot
                            off = np.zeros(5)                                                   # per episode
                            # every touch read (now_ns, measured |F| [5]) while executing out['commands'] slot q:
                            f_star = target_at(out['force_targets'], out['slot_ns'], now_ns)
                            off, info = force_loop_step(off, f_star, measured, dt, cfg)
                            q_cmd = apply_force_offsets(q_policy, off, cfg)                     # 12 XHand joints
                        With the loop off the policy runs exactly as a position-only policy (clean A/B).
                        Ready-made loop with state, timing guards and logging: taptic.force_targets.ForceLoop;
                        setup and tuning guide: docs/TAPTIC_FORCE_LOOP.md.

Command line:
  selftest         run the recorded inputs of a self-test file through this installation and compare with the
                   outputs saved on the training cluster (check before using a new machine)
  export-selftest  write such a file from held-out recordings (needs the TAPTIC dataset; maintainers)
  replay           compare with an offline evaluation of the same checkpoint (needs the dataset + evaluation)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SPLIT = .4
TOUCH_KEYS = ('read_ns', 'available_ns', 'sequence', 'reset_sequence', 'read_errors', 'dropped')
# self-test pass limits: same GPU type -> ~0; another GPU type or batch shape -> bf16 rounding of ~0.5-1.5 mm
SELFTEST_LIMITS = {'pos_mm_mean': 2.0, 'pos_mm_max': 8.0, 'rot_deg_mean': 0.5, 'fingers_deg_mean': 1.0}


class TapticPolicy:
    def __init__(self, ckpt, vqvae, model_path, caption=None, code_dir=None, risk_stats=None, device='cuda',
                 touch_off=False):
        """ckpt: checkpoint directory (model.pt, training_args.json, stats_data.json); vqvae: the touch encoder
        file the checkpoint was trained with; model_path: the Qwen3-VL-2B-Instruct folder (config, tokenizer,
        processor; its weights are replaced by model.pt); caption: the task instruction used in training (read from
        the training data when omitted and that data is reachable); code_dir: this repository (default)."""
        ck = Path(ckpt)
        code_dir = Path(code_dir or REPO)
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        import torch
        from types import SimpleNamespace
        from transformers import AutoProcessor
        from qwen_vla import Qwen3VLVLAModel, extend_position_ids_for_flare, split_slow_fast_embeds
        from qwen_vla.taptic_dataset import load_force_stats, tactile_feature_dim
        from taptic.actions import reconstruct_chunk
        from taptic.data import denormalize
        from taptic.risk import OnlineRiskExtractor, RiskConfig, RiskStats
        from taptic.force_targets import denormalize_chunk, validate_force_stats
        for f in (ck / 'model.pt', ck / 'training_args.json', ck / 'stats_data.json', Path(vqvae),
                  Path(model_path) / 'config.json'):
            if not f.exists():
                raise FileNotFoundError(f)
        self.torch, self._flare_pos, self._split = torch, extend_position_ids_for_flare, split_slow_fast_embeds
        self._denorm, self._reconstruct = denormalize, reconstruct_chunk
        ta = json.loads((ck / 'training_args.json').read_text())
        # 2 Dec (touch paper): wrist-camera-off checkpoints get a black wrist image whatever the robot sends;
        # touch_off=True feeds the zero touch inputs of training (= missing touch) at every decision: on-robot touch
        # ablation, also switchable per trial (pol.touch_off = True / False)
        self.no_wrist = bool(int(ta.get('taptic_no_wrist', 0) or 0))
        # checkpoint trained without touch input (--taptic_no_touch): always the zero touch inputs, whatever touch_off
        self.no_touch = bool(int(ta.get('taptic_no_touch', 0) or 0))
        self.touch_off = bool(touch_off)
        stats_block = json.loads((ck / 'stats_data.json').read_text())['taptic']
        self.action_stats = stats_block['action']
        arch = ta.get('architecture') or {}
        # force targets (docs/TAPTIC_FORCE_TARGETS.md): 5 extra chunk dims with their own normalization
        self.n_force = int(arch.get('force_targets', 0) or 0)
        if self.n_force not in (0, 5) or int(ta['action_dim']) != 21 + self.n_force:
            raise SystemExit(f'unsupported action layout: action_dim {ta["action_dim"]}, force_targets {self.n_force}')
        self.force_target_stats = validate_force_stats(stats_block, self.action_stats) if self.n_force else None
        self._denorm_chunk = denormalize_chunk
        if arch.get('risk_tokens', ta.get('use_risk_tokens', 0)) or ta.get('cascaded_split_mode', 'fixed') != 'fixed':
            raise SystemExit('this wrapper covers the vanilla fixed-split architecture only')
        if float(ta.get('tactile_history_span_ms', 0) or 0) > 0:
            raise SystemExit('long force history tokens (hist1s) are not covered by this wrapper')
        cfg = SimpleNamespace(taptic_tactile_input=ta.get('taptic_tactile_input', 'sdk_force'),
                              tactile_history_span_ms=0., tactile_history_points=8,
                              vqvae_ckpt=str(vqvae), tactile_f6_stats_ckpt=str(vqvae))
        self.force_stats, _ = load_force_stats(cfg)
        blob = torch.load(vqvae, map_location='cpu', weights_only=False)
        vq = ta.get('vqvae_config') or {}
        self.window = int(vq.get('window', 16))
        # model exactly as the offline evaluation builds it (dtype of every saved tensor kept)
        m = Qwen3VLVLAModel.from_pretrained_qwen3vl(
            pretrained_path=str(model_path), action_dim=ta['action_dim'], action_chunk=ta['action_chunk'],
            tacf6_dim=tactile_feature_dim(cfg), use_tactile_deform=False, use_robot_state=bool(ta['use_robot_state']),
            torch_dtype=torch.bfloat16, tactile_intermediate_size=ta.get('tactile_intermediate_size') or None,
            n_flare_tokens_per_frame=ta['n_flare_tokens_per_frame'] if ta['use_flare'] else 0,
            n_flare_steps=ta['n_flare_steps'] if ta['use_flare'] else 0, flare_layer_index=ta['flare_layer_index'],
            use_tactile_code=True, vqvae_codebook_size=int(vq.get('codebook_size', 64)), use_tactile_vqvae=True,
            vqvae_config=ta['vqvae_config'], use_risk_tokens=False,
            risk_n_frequencies=int(ta.get('risk_n_frequencies', 8)),
            risk_future_head=bool(arch.get('risk_future_head', False)),
            risk_future_probe=bool(arch.get('risk_future_probe', False)),
            **({'force_targets': self.n_force} if self.n_force else {}))
        m.initialize_vla_weights()
        m.load_tactile_vqvae(blob)
        sd = torch.load(ck / 'model.pt', map_location='cpu')
        sd = sd.get('state_dict', sd)
        tensors = dict(m.named_parameters())
        tensors.update(dict(m.named_buffers()))
        for k, v in sd.items():
            if k in tensors and tensors[k].dtype != v.dtype:
                tensors[k].data = tensors[k].data.to(v.dtype)
        m.load_state_dict(sd, strict=True)
        self.model, self.dev = m.to(device).eval(), torch.device(device)
        self.processor = AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
        if caption is None:   # the training selection's single instruction
            root = Path(ta['lerobot_root'])
            if not (root / 'meta').is_dir():
                raise SystemExit(f'training data {root} not reachable: pass caption= (the task instruction)')
            from taptic.data import Source
            e = Source(root).episodes
            e = e[~e.source_repo.astype(str).isin(ta.get('taptic_exclude_sources', []))]
            caps = sorted(set(e.caption.astype(str)))
            if len(caps) != 1:
                raise SystemExit(f'{len(caps)} instructions in the training selection: pass caption=')
            caption = caps[0]
        self.caption = caption
        # same causal force history / validity code as the training loader (taptic.force_history.history_at);
        # the risk value it also computes is not used by this architecture
        rs = RiskStats.load(risk_stats or code_dir / 'docs/taptic_ours/risk_stats.json')
        self.extractor = OnlineRiskExtractor(rs, RiskConfig(), gap_ms=float(ta.get('tactile_gap_ms', 50.)),
                                             vq_window=self.window)
        self.split = SPLIT

    def reset(self):
        """Call at the start of every episode (clears the touch stream)."""
        self.extractor.start_episode()

    def add_touch(self, samples):
        """samples: iterable of dicts (read_ns, available_ns, force [5, 3], joints [12], sequence, reset_sequence,
        read_errors, dropped). Samples are used only once their available_ns has passed (causal)."""
        self.extractor.ingest(samples)

    def act(self, left_rgb, wrist_rgb, ee_pos, ee_rotvec_gd, slow_ns, fast_ns=None, noise=None, seed=None, _batch=1,
            _zero_touch=False, _eval_order=False):
        """One decision. slow_ns / fast_ns must not decrease within an episode. noise: optional [16, 21] start noise
        of the flow sampler ([16, 26] for a force-target checkpoint; default: fresh N(0, 1), or seeded with seed: the
        first 21 dims are the same draw as for a position-only checkpoint, the 5 force dims follow). Underscored arguments are diagnostics:
        _batch > 1 runs the same input as a batch (element 0 returned), to compare with batched evaluations."""
        import PIL.Image
        torch, m, dev = self.torch, self.model, self.dev
        t0 = time.perf_counter()
        fast_ns = int(slow_ns if fast_ns is None else fast_ns)
        if self.no_wrist:
            wrist_rgb = np.zeros_like(np.asarray(wrist_rgb, np.uint8))
        imgs = [PIL.Image.fromarray(np.asarray(x, np.uint8)).resize((384, 288), PIL.Image.Resampling.LANCZOS)
                for x in (left_rgb, wrist_rgb)]
        content = [{"type": "image"}, {"type": "text", "text": self.caption}, {"type": "image"}]
        text = self.processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True)
        B = int(_batch)
        inp = self.processor(text=[text] * B, images=imgs * B, return_tensors="pt", padding=False)
        ids, thw = inp.input_ids.to(dev), inp.image_grid_thw.to(dev)
        am = torch.ones_like(ids)
        with torch.no_grad():
            emb = m.prepare_inputs_embeds(input_ids=ids, pixel_values=inp.pixel_values.to(dev, torch.bfloat16),
                                          image_grid_thw=thw)
            merge = getattr(m.visual, 'spatial_merge_size', 2)
            g = thw[0]
            slow, fast = self._split(emb, ids, m.image_token_id, int(g[0] * (g[1] // merge) * (g[2] // merge)))
            pos, _ = m.get_rope_index(input_ids=ids, image_grid_thw=thw, attention_mask=am)
            pos = pos[:, :, :slow.shape[1]]
            K = m.n_flare_tokens
            if K > 0:
                slow = torch.cat([slow, m.flare_queries.to(device=dev, dtype=slow.dtype).expand(B, -1, -1)], 1)
                pos = self._flare_pos(pos, K)
            D = 21 + self.n_force
            if noise is None:
                noise = torch_noise(seed, self.n_force) if seed is not None else torch.randn(16, D)
            noise = torch.as_tensor(noise, dtype=torch.float32).reshape(1, 16, D).repeat(B, 1, 1).to(dev)
            if _eval_order:   # diagnostic: the offline evaluation runs the vision-only sampler first
                m.forward_flow_action_full(slow, pos, noise, attention_mask=am, fast_embeds=fast, num_steps=10,
                                           flow_time_precision='fp32')
            ladder = m.forward_flow_action_ladder(slow, pos, noise, attention_mask=am, fast_embeds=fast)
            rec = self.extractor.at(fast_ns)
            if rec['force_valid'] and not (_zero_touch or self.touch_off or self.no_touch):
                hist = np.asarray(rec['force_history'], np.float32)
                cur = self.force_stats.normalize(hist[-1]).astype(np.float32)
            else:   # the zero inputs of training for missing/stale touch
                hist, cur = np.zeros((self.window, 5, 3), np.float32), np.zeros((5, 3), np.float32)
            chunk = m.tactile_flow_continue_from_ladder(
                ladder, self.split, tactile_f6=torch.from_numpy(cur)[None].repeat(B, 1, 1).to(dev),
                tactile_f6_history=torch.from_numpy(hist)[None].repeat(B, 1, 1, 1).to(dev))[:1]
        full = self._denorm_chunk(chunk.float().cpu().numpy()[0], self.action_stats, self.force_target_stats)
        delta = full[:, :21]
        force_targets = np.maximum(full[:, 21:], 0.).astype(np.float32) if self.n_force else None
        cmds = self._reconstruct(delta, np.asarray(ee_pos, np.float64), np.asarray(ee_rotvec_gd, np.float64))
        return {'commands': cmds, 'delta': delta, 'force_targets': force_targets,
                'slot_ns': int(slow_ns) + 100_000_000 * np.arange(16),
                'touch_valid': bool(rec['force_valid']), 'touch_samples_in_window': int(rec['force_history_n_real']),
                'touch_off': bool(self.touch_off or self.no_touch), 'wrist_off': self.no_wrist,
                'trained_without_touch': self.no_touch,
                'latency_ms': (time.perf_counter() - t0) * 1e3}


# ── recorded episodes (maintainer tools: need the TAPTIC dataset) ─────────────────────────────────────────────────

class _Episode:
    """Inputs of one recorded episode, as the robot would deliver them."""

    def __init__(self, src, ep):
        from taptic.risk import samples_from_sidecar
        from taptic.video import VideoReader
        d = src.frames(ep)
        self.state = np.stack(d['observation.state']).astype(np.float32)
        self.action = np.stack(d.action).astype(np.float32)
        self.times = src.clocks(ep)
        sm, avail = src.tactile(ep)
        self.touch = samples_from_sidecar(sm, avail)
        self.src, self.row, self.vr = src, src.episodes.loc[ep], VideoReader()

    def image(self, cam, t):
        r, src = self.row, self.src
        path = src.info['video_path'].format(video_key=cam, chunk_index=int(r[f'videos/{cam}/chunk_index']),
                                             file_index=int(r[f'videos/{cam}/file_index']))
        return self.vr.frame(str(src.root / path), float(r[f'videos/{cam}/from_timestamp']) + t / 10, 10)

    def inputs(self, t):
        return (self.image('observation.images.left', t), self.image('observation.images.wrist', t),
                self.state[t, 34:37], self.state[t, 37:40], int(self.times[t]))


def torch_noise(seed, n_force=0):
    """Seeded start noise [16, 21 (+5 force dims)]; the first 21 dims do not depend on n_force
    (taptic.force_targets.seeded_noise, the same rule as jobs/force/offline_eval_force.py)."""
    from taptic.force_targets import seeded_noise
    return seeded_noise(seed, n_force)


def _pos_rot_fingers(a, b):
    """Per-decision mean differences between two [N, 16, 18] command arrays: position mm, rotation deg, fingers
    deg."""
    from scipy.spatial.transform import Rotation as Rot
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    pos = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1).mean(-1) * 1000
    ra, rb = Rot.from_rotvec(a[..., 3:6].reshape(-1, 3)), Rot.from_rotvec(b[..., 3:6].reshape(-1, 3))
    rot = np.degrees((ra.inv() * rb).magnitude()).reshape(a.shape[:-1]).mean(-1)
    fingers = np.degrees(np.abs(a[..., 6:] - b[..., 6:])).mean((-1, -2))
    return pos, rot, fingers


def export_selftest(a):
    """Recorded held-out inputs + this machine's outputs -> one .npz for `selftest` on another machine."""
    import torch
    from taptic.data import Source
    pol = TapticPolicy(a.ckpt, a.vqvae, a.model_path, caption=a.caption or None)
    src = Source(a.root)
    e = _Episode(src, a.episode)
    n_frames = len(e.times)
    frames = np.linspace(20, n_frames - 17, a.n).round().astype(int)   # >= 2 s of touch stream, full chunks
    pol.reset()
    pol.add_touch(e.touch)
    keys = ('left', 'wrist', 'ee_pos', 'ee_rotvec_gd', 'slow_ns', 'noise', 'commands', 'delta', 'touch_valid',
            'touch_samples_in_window', 'recorded_commands', 'latency_ms')
    out = {k: [] for k in keys}
    for t in frames:
        left, wrist, p, r, s = e.inputs(int(t))
        noise = torch_noise(a.seed * 1_000_003 + int(a.episode) * 10_007 + int(t), pol.n_force)
        o = pol.act(left, wrist, p, r, s, noise=noise)
        for k, v in (('left', left), ('wrist', wrist), ('ee_pos', p), ('ee_rotvec_gd', r), ('slow_ns', s),
                     ('noise', noise.numpy()), ('recorded_commands', e.action[t:t + 16])):
            out[k].append(np.asarray(v))
        for k in ('commands', 'delta', 'touch_valid', 'touch_samples_in_window', 'latency_ms'):
            out[k].append(np.asarray(o[k]))
    touch = {f'touch_{k}': np.array([int(s.get(k, 0)) for s in e.touch], np.int64) for k in TOUCH_KEYS}
    touch['touch_force'] = np.stack([np.asarray(s['force'], np.float32).reshape(5, 3) for s in e.touch])
    touch['touch_joints'] = np.stack([np.asarray(s['joints'], np.float32).reshape(12) for s in e.touch])
    meta = dict(caption=pol.caption, checkpoint=str(Path(a.ckpt).resolve()), episode=int(a.episode),
                frames=frames.tolist(), dataset=str(Path(a.root).resolve()), seed=int(a.seed),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                torch=torch.__version__, model_pt_bytes=(Path(a.ckpt) / 'model.pt').stat().st_size)
    np.savez_compressed(a.out, meta=json.dumps(meta), **{k: np.stack(v) for k, v in out.items()}, **touch)
    print(json.dumps(meta, indent=1))
    print(f'[export-selftest] {len(frames)} decisions of episode {a.episode} -> {a.out}')


def selftest(a):
    """Recorded inputs from a self-test file -> this installation -> compare with the saved outputs."""
    import torch
    z = np.load(a.data)
    meta = json.loads(str(z['meta']))
    caption = a.caption or meta['caption']
    if caption != meta['caption']:
        print(f'WARNING: caption {caption!r} differs from the one of the saved outputs {meta["caption"]!r}')
    pol = TapticPolicy(a.ckpt, a.vqvae, a.model_path, caption=caption, device=a.device)
    if (Path(a.ckpt) / 'model.pt').stat().st_size != meta['model_pt_bytes']:
        print('WARNING: model.pt size differs from the checkpoint the saved outputs come from')
    samples = [{**{k: int(z[f'touch_{k}'][i]) for k in TOUCH_KEYS}, 'force': z['touch_force'][i],
                'joints': z['touch_joints'][i]} for i in range(len(z['touch_read_ns']))]
    pol.reset()
    pol.add_touch(samples)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cmds, tv, nwin, lat = [], [], [], []
    for i in range(len(z['slow_ns'])):
        o = pol.act(z['left'][i], z['wrist'][i], z['ee_pos'][i], z['ee_rotvec_gd'][i], int(z['slow_ns'][i]),
                    noise=z['noise'][i])
        cmds.append(o['commands']); tv.append(o['touch_valid']); nwin.append(o['touch_samples_in_window'])
        lat.append(o['latency_ms'])
    pos, rot, fin = _pos_rot_fingers(np.stack(cmds), z['commands'])
    op_pos, _, op_fin = _pos_rot_fingers(np.stack(cmds), z['recorded_commands'])
    touch_ok = bool(np.array_equal(np.array(tv), z['touch_valid'])
                    and np.array_equal(np.array(nwin), z['touch_samples_in_window']))
    res = {'decisions': len(cmds), 'pos_mm_mean': float(pos.mean()), 'pos_mm_max': float(pos.max()),
           'rot_deg_mean': float(rot.mean()), 'fingers_deg_mean': float(fin.mean()), 'touch_inputs_match': touch_ok,
           'touch_valid_share': float(np.mean(tv)),
           'model_vs_operator_pos_mm_mean': float(op_pos.mean()), 'model_vs_operator_fingers_deg_mean': float(op_fin.mean()),
           'latency_ms_median': float(np.median(lat[1:] or lat)),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
           'gpu_peak_mem_gib': float(torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else 0.,
           'reference_gpu': meta['gpu'], 'reference_torch': meta['torch'], 'torch': torch.__version__}
    ok = touch_ok and all(res[k] <= v for k, v in SELFTEST_LIMITS.items())
    res['limits'] = SELFTEST_LIMITS
    res['result'] = 'PASS' if ok else 'FAIL'
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))
    print(f'SELFTEST {res["result"]}: this machine vs saved outputs, position {res["pos_mm_mean"]:.2f} mm mean '
          f'(max {res["pos_mm_max"]:.2f}), rotation {res["rot_deg_mean"]:.2f} deg, fingers {res["fingers_deg_mean"]:.2f} '
          f'deg, touch inputs {"identical" if touch_ok else "DIFFERENT"}; {res["latency_ms_median"]:.0f} ms per decision, '
          f'GPU memory {res["gpu_peak_mem_gib"]:.1f} GiB')
    sys.exit(0 if ok else 1)


def replay(a):
    """Run the wrapper on recorded held-out episodes at the anchors of an offline evaluation and compare its 'tau0.4'
    output (same noise) with the evaluation's, plus the delta -> absolute conversion against the recorded actions."""
    from taptic.actions import chunk_21d, reconstruct_chunk
    from taptic.data import Source
    pol = TapticPolicy(a.ckpt, a.vqvae, a.model_path, caption=a.caption or None)
    z = np.load(Path(a.eval_dir) / 'per_sample.npz')
    meta = json.loads((Path(a.eval_dir) / 'meta.json').read_text())
    src = Source(meta['root'])
    seed = int(meta.get('seed', 0))
    ep_all, fr_all = z['episode'], z['frame'].astype(int)
    eps = list(dict.fromkeys(ep_all.tolist()))[:a.episodes]
    dpos, dhand, conv, lat, tv, b16, rep1, zt, eo = [], [], [], [], [], [], [], [], []
    for ep in eps:
        rows = np.flatnonzero(ep_all == ep)
        rows = rows[np.argsort(fr_all[rows])][::a.every]
        e = _Episode(src, ep)
        pol.reset()
        pol.add_touch(e.touch)
        for r in rows:
            t = int(fr_all[r])
            x = e.inputs(t)
            noise = torch_noise(seed * 1_000_003 + int(ep) * 10_007 + t, pol.n_force)
            out = pol.act(*x, noise=noise)
            ref = z['P_tau0.4'][r]
            dpos.append(np.linalg.norm((out['delta'][:, :3] - ref[:, :3]) * 1000, axis=1).mean())
            if a.batch_check:
                o16 = pol.act(*x, noise=noise, _batch=16)
                o1b = pol.act(*x, noise=noise)
                b16.append(np.linalg.norm((o16['delta'][:, :3] - ref[:, :3]) * 1000, axis=1).mean())
                oz = pol.act(*x, noise=noise, _zero_touch=True)
                zt.append(np.linalg.norm((oz['delta'][:, :3] - z['P_tau0.4|zero'][r][:, :3]) * 1000, axis=1).mean())
                oe = pol.act(*x, noise=noise.clone(), _eval_order=True)
                eo.append(np.linalg.norm((oe['delta'][:, :3] - ref[:, :3]) * 1000, axis=1).mean())
                rep1.append(np.linalg.norm((o1b['delta'][:, :3] - out['delta'][:, :3]) * 1000, axis=1).mean())
            dhand.append(np.degrees(np.abs(out['delta'][:, 9:21] - ref[:, 9:21])).mean())   # 21:26 = force targets
            gt = chunk_21d(e.state, e.action, t)
            back = reconstruct_chunk(gt, e.state[t, 34:37].astype(np.float64), e.state[t, 37:40].astype(np.float64))
            conv.append(float(np.abs(back[:, :3] - e.action[t:t + 16, :3]).max() * 1000))
            lat.append(out['latency_ms'])
            tv.append(out['touch_valid'] == bool(z['tactile_valid'][r]) if 'tactile_valid' in z.files else True)
        print(f'[replay] episode {ep}: {len(rows)} anchors, wrapper vs evaluation tau0.4 position '
              f'{np.mean(dpos[-len(rows):]):.3f} mm, hand {np.mean(dhand[-len(rows):]):.3f} deg', flush=True)
    res = {'anchors': len(dpos), 'episodes': len(eps), 'wrapper_vs_eval_pos_mm_mean': float(np.mean(dpos)),
           'wrapper_vs_eval_pos_mm_max': float(np.max(dpos)), 'wrapper_vs_eval_hand_deg_mean': float(np.mean(dhand)),
           'delta_to_absolute_max_err_mm': float(np.max(conv)), 'touch_valid_agrees': float(np.mean(tv)),
           'latency_ms_median': float(np.median(lat[1:] or lat)), 'caption': pol.caption}
    if b16:
        res.update(batch16_vs_eval_pos_mm_mean=float(np.mean(b16)), same_input_twice_pos_mm_mean=float(np.mean(rep1)),
                   zero_touch_vs_eval_zero_touch_pos_mm_mean=float(np.mean(zt)),
                   eval_call_order_vs_eval_pos_mm_mean=float(np.mean(eo)))
    print(json.dumps(res, indent=1))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print('REPLAY_DONE')


def main():
    if str(REPO) not in sys.path:   # command-line use: this repository's packages (taptic, qwen_vla)
        sys.path.insert(0, str(REPO))
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('selftest', 'export-selftest', 'replay'):
        q = sub.add_parser(name)
        q.add_argument('--ckpt', required=True, help='checkpoint directory')
        q.add_argument('--vqvae', required=True, help='touch encoder file (vq2_k64x2_delta.pt)')
        q.add_argument('--model_path', required=True, help='Qwen3-VL-2B-Instruct folder')
        q.add_argument('--caption', default='', help='task instruction (default: from the data / self-test file)')
    s = sub.choices['selftest']
    s.add_argument('--data', required=True, help='self-test file (.npz)')
    s.add_argument('--device', default='cuda')
    s.add_argument('--out', default='', help='also write the result as JSON')
    x = sub.choices['export-selftest']
    x.add_argument('--root', required=True, help='TAPTIC dataset root')
    x.add_argument('--episode', type=int, required=True, help='a held-out episode of the checkpoint')
    x.add_argument('--n', type=int, default=8, help='decisions')
    x.add_argument('--seed', type=int, default=0)
    x.add_argument('--out', required=True)
    r = sub.choices['replay']
    r.add_argument('--eval_dir', required=True, help='offline evaluation of the same checkpoint (per_sample.npz)')
    r.add_argument('--episodes', type=int, default=3)
    r.add_argument('--every', type=int, default=4)
    r.add_argument('--batch_check', action='store_true', help='also run each input as a batch of 16 and twice')
    r.add_argument('--out', required=True)
    a = p.parse_args()
    {'selftest': selftest, 'export-selftest': export_selftest, 'replay': replay}[a.cmd](a)


if __name__ == '__main__':
    main()
