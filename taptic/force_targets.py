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

    gain           rad per (SDK count x second), per finger (k_f); set on the robot
    max_offset     |offset| limit per finger, rad (spec: "a few degrees")
    max_rate       |d offset / dt| limit, rad/s (also bounds the return to 0 after contact ends)
    contact        |F| threshold (SDK counts) of the trainer (2)
    target_cap     per-finger cap on F* (the task's training q99 force); None = no cap
    flexion_joints joint indices offset per finger; sign: +1 closes the finger
    """
    gain: Sequence[float] = (2e-3,) * FORCE_TARGET_DIM
    max_offset: float = float(np.radians(5.))
    max_rate: float = float(np.radians(20.))
    contact: float = 2.
    target_cap: Optional[Sequence[float]] = None
    flexion_joints: Sequence[Sequence[int]] = DEFAULT_FLEXION_JOINTS
    sign: Sequence[float] = field(default_factory=lambda: (1.,) * FORCE_TARGET_DIM)


def force_loop_step(offset, target, measured, dt: float, cfg: ForceLoopConfig):
    """One loop tick (call at the touch rate, ~76 Hz), per finger f:

        in contact (measured |F_f| > contact):  offset_f <- offset_f + k_f (F*_f - F_f) dt
        not in contact:                         offset_f <- 0   (the policy's joint commands are followed as is)

    then |offset_f| <= max_offset and |offset_f - previous| <= max_rate * dt (also on the way back to 0).
    F* is capped at target_cap when given. Returns (new_offset [5], info dict). Pure function, no state.
    """
    off = np.asarray(offset, np.float64).reshape(FORCE_TARGET_DIM)
    tgt = np.asarray(target, np.float64).reshape(FORCE_TARGET_DIM)
    meas = np.asarray(measured, np.float64).reshape(FORCE_TARGET_DIM)
    if not dt > 0:
        raise ValueError('dt must be positive')
    if cfg.target_cap is not None:
        tgt = np.minimum(tgt, np.asarray(cfg.target_cap, np.float64))
    tgt = np.maximum(tgt, 0.)
    active = meas > cfg.contact
    want = np.where(active, off + np.asarray(cfg.gain, np.float64) * (tgt - meas) * dt, 0.)
    want = np.clip(want, -cfg.max_offset, cfg.max_offset)
    step = np.clip(want - off, -cfg.max_rate * dt, cfg.max_rate * dt)
    new = off + step
    return new, {'active': active, 'target_used': tgt, 'error': tgt - meas, 'rate_limited': np.abs(want - new) > 1e-12}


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

