"""Force targets (docs/TAPTIC_FORCE_TARGETS.md; --taptic_force_targets 1).

The policy's chunk gets 5 more dimensions: the fingertip force magnitude |F| per finger (thumb..little, L2 norm of
the SDK x/y/z counts in observation.state 19:34) at the chunk's 16 frames, so the chunk is
[dp(3), rot6d(6), 12 XHand joints, 5 |F|] = 26 dims. This module holds what the trainer, the evaluation and the
deploy wrapper share:

* the force normalization block of the stats file (``stats['taptic']['force']``) and the 26-D (de)normalization
  (the 21 old dims keep the action bounds, the 5 force dims use their own train-only bounds);
* force-prediction metrics (per finger mean |error| and R2, vs holding the current force);
* the reference force loop of the deploy wrapper (pure function, no robot I/O).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from .constants import ACTION_DIM, ACTION_DIM_FORCE, ACTION_CHUNK, FINGERS, FORCE_TARGET_DIM
from .data import denormalize, normalize

FORCE_DEFINITION = ('fingertip |F| = L2 norm of SDK calc_force x/y/z counts (observation.state 19:34), '
                    'thumb..little, at the chunk frames t..t+15')


def force_targets_enabled(cfg) -> bool:
    v = int(getattr(cfg, 'taptic_force_targets', 0) or 0)
    if v not in (0, 1):
        raise ValueError('taptic_force_targets must be 0 or 1')
    return bool(v)


def expected_action_dim(cfg) -> int:
    return ACTION_DIM_FORCE if force_targets_enabled(cfg) else ACTION_DIM


def validate_force_stats(block: dict, action_stats: dict) -> dict:
    """The stats file's force block for a force-target run; same normalization scheme as the action bounds."""
    f = block.get('force')
    if f is None:
        raise ValueError('force-target run needs a stats file with a "force" block '
                         '(scripts/taptic/make_stats.py --force-targets)')
    per_step = 'q01' in action_stats
    if per_step != ('q01' in f):
        raise ValueError('force statistics use another normalization than the action statistics')
    lo, hi = (np.asarray(f['q01']), np.asarray(f['q99'])) if per_step else (np.asarray(f['min']), np.asarray(f['max']))
    shape = (ACTION_CHUNK, FORCE_TARGET_DIM) if per_step else (FORCE_TARGET_DIM,)
    if lo.shape != shape or hi.shape != shape or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError(f'invalid force normalization statistics (expected {shape}, finite, hi > lo)')
    return f


def normalize_chunk(x, action_stats: dict, force_stats: Optional[dict] = None):
    """[..., 21] with the action bounds; [..., 26] = action bounds on 0:21 + force bounds on 21:26."""
    x = np.asarray(x, np.float32)
    if force_stats is None:
        return normalize(x, action_stats)
    if x.shape[-1] != ACTION_DIM_FORCE:
        raise ValueError(f'force-target chunk must have {ACTION_DIM_FORCE} dims, got {x.shape[-1]}')
    return np.concatenate([normalize(x[..., :ACTION_DIM], action_stats),
                           normalize(x[..., ACTION_DIM:], force_stats)], -1).astype(np.float32)


def denormalize_chunk(x, action_stats: dict, force_stats: Optional[dict] = None):
    x = np.asarray(x, np.float32)
    if force_stats is None:
        return denormalize(x, action_stats)
    if x.shape[-1] != ACTION_DIM_FORCE:
        raise ValueError(f'force-target chunk must have {ACTION_DIM_FORCE} dims, got {x.shape[-1]}')
    return np.concatenate([denormalize(x[..., :ACTION_DIM], action_stats),
                           denormalize(x[..., ACTION_DIM:], force_stats)], -1).astype(np.float32)


def fit_force_bounds(force_chunks: np.ndarray, per_step: bool) -> dict:
    """Train-only force bounds from [n, 16, 5] force-target chunks (same rule as the action bounds)."""
    C = np.asarray(force_chunks, np.float64)
    if C.ndim != 3 or C.shape[1:] != (ACTION_CHUNK, FORCE_TARGET_DIM) or len(C) == 0:
        raise ValueError('force chunks must be [n, 16, 5] with n > 0')
    if per_step:
        lo, hi = np.quantile(C, .01, axis=0), np.quantile(C, .99, axis=0)
        constant = hi - lo < 1e-6
        hi = np.where(constant, lo + 1., hi)
        return {'q01': lo.tolist(), 'q99': hi.tolist(), 'constant': constant.tolist(), 'definition': FORCE_DEFINITION}
    lo, hi = C.reshape(-1, FORCE_TARGET_DIM).min(0), C.reshape(-1, FORCE_TARGET_DIM).max(0)
    constant = hi - lo < 1e-6
    hi = np.where(constant, lo + 1., hi)
    return {'min': lo.tolist(), 'max': hi.tolist(), 'constant': constant.tolist(), 'definition': FORCE_DEFINITION}


# ── metrics ─────────────────────────────────────────────────────────────────

def _r2(pred, gt):
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    sst = ((gt - gt.mean(0)) ** 2).sum(0)
    sse = ((pred - gt) ** 2).sum(0)
    return np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1), np.nan)


def force_metrics(pred, gt, steps: Sequence[int] = tuple(range(1, ACTION_CHUNK)), mask=None,
                  contact_threshold: float = 2.) -> Dict[str, list]:
    """Force-target prediction quality in SDK counts.

    pred, gt : [N, 16, 5] predicted / recorded |F| per finger at the chunk frames (gt[:, 0] = the force at the
               anchor frame, i.e. the current measurement).
    steps    : chunk steps scored (default 1..15 = the future; step 0 is the current force).
    mask     : optional [N] bool sample selection.
    Returns per finger: mean |error| and R2 of the prediction, and of the persistence baseline (current force
    gt[:, 0] held over the chunk), plus the same restricted to contact samples (any finger > threshold at t).
    """
    pred, gt = np.asarray(pred, np.float64), np.asarray(gt, np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != FORCE_TARGET_DIM:
        raise ValueError('pred and gt must both be [N, 16, 5]')
    m = np.ones(len(gt), bool) if mask is None else np.asarray(mask, bool)
    steps = list(steps)
    out = {'fingers': list(FINGERS), 'steps': steps}
    contact = gt[:, 0].max(-1) > contact_threshold
    for name, sel in (('all', m), ('contact', m & contact)):
        out[f'n_{name}'] = int(sel.sum())
        if sel.sum() == 0:
            continue
        p, g = pred[sel][:, steps], gt[sel][:, steps]
        cur = np.repeat(gt[sel][:, :1], len(steps), axis=1)
        p, g, cur = (a.reshape(-1, FORCE_TARGET_DIM) for a in (p, g, cur))
        out[f'mae_{name}'] = np.abs(p - g).mean(0).tolist()
        out[f'r2_{name}'] = _r2(p, g).tolist()
        out[f'mae_persist_{name}'] = np.abs(cur - g).mean(0).tolist()
        out[f'r2_persist_{name}'] = _r2(cur, g).tolist()
    return out


# ── reference force loop (deploy) ───────────────────────────────────────────

# Joints (indices into the 12 XHand commands, taptic/constants.py XHAND_JOINTS order) that the loop offsets for each
# finger. Default = the finger's closing joints; the thumb/index "bend" joints are left out as abduction-like (the
# index bend had the smallest fitted stiffness in the offline check, Q1). The robot team must confirm the mapping and
# the sign (+1 = the offset closes the finger) before use.
DEFAULT_FLEXION_JOINTS = ((1, 2), (4, 5), (6, 7), (8, 9), (10, 11))


@dataclass
class ForceLoopConfig:
    """Integral force loop on the measured fingertip force (spec: docs/TAPTIC_FORCE_TARGETS.md, "Robot loop").

    gain           rad per (SDK count x second), per finger (k_f); set on the robot (gain 0 = shadow mode: the loop
                   only logs F* vs F, the commands are the policy's)
    max_offset     |offset| limit per finger, rad (spec: "a few degrees")
    max_rate       |d offset / dt| limit, rad/s (also bounds the return to 0 after contact ends)
    contact        |F| threshold (SDK counts) of the trainer (2)
    target_cap     per-finger cap on F* (the task's training q99 force); None = no cap
    flexion_joints joint indices offset per finger; sign: +1 closes the finger
    enabled        per-finger switch (2 Dec): False = that finger always follows the policy (offset back to 0)
    deadband       |F* - F| below this (counts) is treated as 0 (2 Dec): no integration on sensor noise
    leak           1/s (2 Dec): in contact the offset also decays towards 0 at this rate (offset_f -> leak * offset_f
                   per second), so a biased sensor cannot wind the offset up; 0 = pure integral (spec)
    safety_force   counts (2 Dec): if any finger measures more, every offset returns to 0 (rate-limited) and
                   info['safety'] is True; None = off. Not a replacement for the robot's own limits.
    Defaults of the 2 Dec fields keep the original loop exactly.
    """
    gain: Sequence[float] = (2e-3,) * FORCE_TARGET_DIM
    max_offset: float = float(np.radians(5.))
    max_rate: float = float(np.radians(20.))
    contact: float = 2.
    target_cap: Optional[Sequence[float]] = None
    flexion_joints: Sequence[Sequence[int]] = DEFAULT_FLEXION_JOINTS
    sign: Sequence[float] = field(default_factory=lambda: (1.,) * FORCE_TARGET_DIM)
    enabled: Sequence[bool] = field(default_factory=lambda: (True,) * FORCE_TARGET_DIM)
    deadband: float = 0.
    leak: float = 0.
    safety_force: Optional[float] = None


def force_loop_step(offset, target, measured, dt: float, cfg: ForceLoopConfig):
    """One loop tick (call at the touch rate, ~76 Hz), per finger f:

        in contact (measured |F_f| > contact) and enabled:
            offset_f <- offset_f (1 - leak dt) + k_f db(F*_f - F_f) dt     db = deadband (0 by default)
        otherwise:  offset_f <- 0   (the policy's joint commands are followed as is)

    then |offset_f| <= max_offset and |offset_f - previous| <= max_rate * dt (also on the way back to 0).
    F* is capped at target_cap when given. Safety: any |F| > safety_force -> every offset back to 0.
    Returns (new_offset [5], info dict). Pure function, no state.
    """
    off = np.asarray(offset, np.float64).reshape(FORCE_TARGET_DIM)
    tgt = np.asarray(target, np.float64).reshape(FORCE_TARGET_DIM)
    meas = np.asarray(measured, np.float64).reshape(FORCE_TARGET_DIM)
    if not dt > 0:
        raise ValueError('dt must be positive')
    if cfg.target_cap is not None:
        tgt = np.minimum(tgt, np.asarray(cfg.target_cap, np.float64))
    tgt = np.maximum(tgt, 0.)
    err = tgt - meas
    err_used = np.sign(err) * np.maximum(np.abs(err) - float(cfg.deadband), 0.) if cfg.deadband > 0 else err
    safety = bool(cfg.safety_force is not None and np.any(meas > float(cfg.safety_force)))
    active = (meas > cfg.contact) & np.asarray(cfg.enabled, bool).reshape(FORCE_TARGET_DIM) & (not safety)
    keep = off * (1. - float(cfg.leak) * dt) if cfg.leak > 0 else off
    want = np.where(active, keep + np.asarray(cfg.gain, np.float64) * err_used * dt, 0.)
    want = np.clip(want, -cfg.max_offset, cfg.max_offset)
    step = np.clip(want - off, -cfg.max_rate * dt, cfg.max_rate * dt)
    new = off + step
    return new, {'active': active, 'target_used': tgt, 'error': err, 'rate_limited': np.abs(want - new) > 1e-12,
                 'at_limit': np.abs(new) >= cfg.max_offset - 1e-12, 'safety': safety}


class ForceLoop:
    """Robot-side force loop with its state (2 Dec; no robot I/O). One per episode run:

        loop = ForceLoop(ForceLoopConfig(gain=..., target_cap=..., enabled=...))
        loop.reset()                                         # every episode
        loop.set_plan(out)                                   # every new policy output (pol.act)
        q_cmd, info = loop.step(now_ns, force_xyz, q_policy) # every touch read (~76 Hz)
        loop.save_log('trial_07.npz')                        # after the trial

    now_ns: CLOCK_MONOTONIC ns (the wrapper's clock); force_xyz: [5, 3] SDK x/y/z counts (or [5] |F|); q_policy: the
    12 XHand joint commands the robot would send at now_ns without the loop (the plan's slot command, interpolated
    as the robot normally does). Before the first plan, or with a position-only checkpoint, q_policy is returned
    unchanged. dt comes from consecutive reads, clipped to [1 ms, max_dt]: after a gap the loop does not jump.
    Every tick is logged (time, F*, F, offset, active, at_limit, rate_limited, safety) unless log=False.
    """

    def __init__(self, cfg: ForceLoopConfig, max_dt: float = 0.05, log: bool = True):
        self.cfg, self.max_dt, self.log_on = cfg, float(max_dt), bool(log)
        self.reset()

    def reset(self):
        self.offset = np.zeros(FORCE_TARGET_DIM)
        self.plan = None
        self.last_ns = None
        self.log = {k: [] for k in ('t_ns', 'f_star', 'f', 'offset', 'active', 'at_limit', 'rate_limited', 'safety')}

    def set_plan(self, out):
        if out.get('force_targets') is None:
            raise ValueError('this checkpoint has no force targets (position-only): run without the force loop')
        F, t = np.asarray(out['force_targets'], np.float64), np.asarray(out['slot_ns'], np.int64)
        if F.shape != (len(t), FORCE_TARGET_DIM):
            raise ValueError('force_targets must be [n_slots, 5]')
        self.plan = (F, t)

    def step(self, now_ns: int, force, q_policy):
        f = np.asarray(force, np.float64)
        meas = np.linalg.norm(f.reshape(FORCE_TARGET_DIM, 3), axis=-1) if f.size == 15 else f.reshape(FORCE_TARGET_DIM)
        if self.plan is None:
            self.last_ns = int(now_ns)
            return np.asarray(q_policy, np.float64).copy(), None
        dt = 1. / 76. if self.last_ns is None else min(max((int(now_ns) - self.last_ns) * 1e-9, 1e-3), self.max_dt)
        self.last_ns = int(now_ns)
        f_star = target_at(self.plan[0], self.plan[1], int(now_ns))
        self.offset, info = force_loop_step(self.offset, f_star, meas, dt, self.cfg)
        if self.log_on:
            for k, v in (('t_ns', int(now_ns)), ('f_star', info['target_used']), ('f', meas), ('offset', self.offset),
                         ('active', info['active']), ('at_limit', info['at_limit']),
                         ('rate_limited', info['rate_limited']), ('safety', info['safety'])):
                self.log[k].append(np.copy(v))
        return apply_force_offsets(q_policy, self.offset, self.cfg), info

    def save_log(self, path):
        np.savez(path, **{k: np.asarray(v) for k, v in self.log.items()},
                 gain=np.asarray(self.cfg.gain, np.float64), max_offset=self.cfg.max_offset, leak=self.cfg.leak,
                 deadband=self.cfg.deadband, enabled=np.asarray(self.cfg.enabled, bool))


def summarize_log(log) -> Dict[str, list]:
    """Per finger, over the ticks in contact: mean |F* - F|, mean F* and F, share of ticks at the offset limit or
    rate-limited. Read after shadow-mode trials (gain 0) to see how far the policy alone is from its own targets,
    and after loop-on trials to see whether the loop closes the gap without saturating."""
    d = {k: np.asarray(log[k]) for k in ('f_star', 'f', 'active', 'at_limit', 'rate_limited')}
    out = {'fingers': list(FINGERS)}
    a = d['active'].astype(bool) if len(d['active']) else np.zeros((0, FORCE_TARGET_DIM), bool)
    for k, fn in (('mean_abs_error', lambda m, f: np.abs(d['f_star'][m, f] - d['f'][m, f]).mean()),
                  ('mean_target', lambda m, f: d['f_star'][m, f].mean()), ('mean_measured', lambda m, f: d['f'][m, f].mean()),
                  ('share_at_limit', lambda m, f: d['at_limit'][m, f].mean()),
                  ('share_rate_limited', lambda m, f: d['rate_limited'][m, f].mean())):
        out[k] = [float(fn(a[:, f], f)) if a[:, f].any() else float('nan') for f in range(FORCE_TARGET_DIM)]
    out['contact_ticks'] = a.sum(0).tolist() if len(a) else [0] * FORCE_TARGET_DIM
    return out


def stiffness_from_step(offset_rad, force_before, force_after):
    """Bench step test: effective stiffness S_f (counts per rad) of each finger pressing on the object, from a small
    commanded offset step (e.g. +2 deg on the flexion joints) and the settled |F| before / after."""
    d = np.asarray(offset_rad, np.float64)
    if np.any(np.abs(d) < 1e-6):
        raise ValueError('offset step must be non-zero')
    return (np.asarray(force_after, np.float64) - np.asarray(force_before, np.float64)) / d


def suggest_gain(stiffness, tau: float = 0.5):
    """Integral gain k_f (rad per count-second) for a closed-loop time constant tau (s): the loop's force error
    decays like exp(-t / tau) with tau = 1 / (k_f S_f) when the hand responds much faster than tau. Keep tau at
    least 5x the touch-to-command latency."""
    S = np.asarray(stiffness, np.float64)
    if np.any(S <= 0) or not tau > 0:
        raise ValueError('stiffness and tau must be positive')
    return 1. / (S * float(tau))


def simulate_loop(stiffness: float, gain: float, latency_s: float = 0.04, f_target: float = 10.,
                  f_start: float = 4., dt: float = 1. / 76., seconds: float = 3., noise: float = 0., seed: int = 0,
                  cfg: Optional[ForceLoopConfig] = None):
    """Offline sanity check of a gain: one finger in contact as a spring (|F| = f_start + S * offset, floored at
    0) seen through a pure delay latency_s, the loop at the touch rate with ForceLoopConfig limits. Returns
    (time [n], force [n], offset [n]) and a dict with the time to reach 90% of the step, the overshoot (counts) and
    whether the force still oscillates in the last second (sign changes of the error > 4)."""
    c = cfg or ForceLoopConfig()
    c = ForceLoopConfig(**{**c.__dict__, 'gain': (float(gain),) * FORCE_TARGET_DIM})
    rng = np.random.default_rng(seed)
    n, lag = int(seconds / dt), max(0, int(round(latency_s / dt)))
    off, offs, F = np.zeros(FORCE_TARGET_DIM), [], []
    hist = [f_start] * (lag + 1)
    for i in range(n):
        seen = hist[-(lag + 1)] + noise * rng.standard_normal()
        meas = np.full(FORCE_TARGET_DIM, max(seen, 0.))
        off, _ = force_loop_step(off, np.full(FORCE_TARGET_DIM, f_target), meas, dt, c)
        true_f = max(f_start + stiffness * off[0], 0.)
        hist.append(true_f); F.append(true_f); offs.append(off[0])
    t, F, offs = np.arange(n) * dt, np.asarray(F), np.asarray(offs)
    step = f_target - f_start
    reach = np.flatnonzero((F - f_start) * np.sign(step) >= .9 * abs(step))
    last = F[t >= seconds - 1.] - f_target
    flips = int(np.sum(np.diff(np.sign(last[np.abs(last) > 1e-9])) != 0)) if len(last) else 0
    return t, F, offs, {'t90_s': float(t[reach[0]]) if len(reach) else float('nan'),
                        'overshoot': float(max(0., (F - f_target).max() if step > 0 else (f_target - F).max())),
                        'oscillating': flips > 4, 'offset_at_end_deg': float(np.degrees(offs[-1]))}


def apply_force_offsets(joint_commands, offset, cfg: ForceLoopConfig):
    """12 XHand joint commands (rad) + per-finger offsets on the configured closing joints."""
    q = np.asarray(joint_commands, np.float64).copy()
    if q.shape != (12,):
        raise ValueError('expected the 12 XHand joint commands')
    for f, joints in enumerate(cfg.flexion_joints):
        for j in joints:
            q[j] += float(cfg.sign[f]) * float(offset[f])
    return q


def target_at(force_targets, slot_ns, now_ns: int):
    """F* [5] at time now_ns from a plan's force targets [16, 5] at its slot times [16] (ns): linear interpolation
    between slots, held at the first / last slot outside the plan."""
    F = np.asarray(force_targets, np.float64)
    t = np.asarray(slot_ns, np.float64)
    if F.shape != (len(t), FORCE_TARGET_DIM) or np.any(np.diff(t) <= 0):
        raise ValueError('force_targets must be [n_slots, 5] with increasing slot times')
    return np.array([np.interp(float(now_ns), t, F[:, f]) for f in range(FORCE_TARGET_DIM)])


FORCE_NOISE_SEED_OFFSET = 7_777_777


def seeded_noise(seed: int, n_force: int = 0):
    """Start noise [16, 21 + n_force] of the flow sampler for a seed. The first 21 dims are exactly the draw a
    position-only model gets for the same seed (torch.randn(16, 21) with Generator(seed)), so evaluations of force
    and position-only checkpoints stay paired on the shared dims; the force dims come from Generator(seed + offset)."""
    import torch
    n21 = torch.randn(16, ACTION_DIM, generator=torch.Generator().manual_seed(int(seed)))
    if not n_force:
        return n21
    nf = torch.randn(16, int(n_force), generator=torch.Generator().manual_seed(int(seed) + FORCE_NOISE_SEED_OFFSET))
    return torch.cat([n21, nf], 1)

