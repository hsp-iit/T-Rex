"""Vision degradation at contact (USER 2 Dec 2026, step 2 of the architecture plan).

Why: on the TAPTIC demonstrations the cameras (with the arm / hand state) already predict the operator's next action
almost completely, so imitation gives the model no reason to read touch (touch explains <= 1% of the error). The
FACTR-style curriculum we ran (T2) hid the cameras from the Tactile expert only and faded to clean vision: the expert
learned to work without cameras, then went back to vision. This option corrupts the camera images the WHOLE model
sees, mostly around contact (where the hand covers the object anyway), with a probability that starts high and
decays to a floor that stays until the end of training, so that touch keeps carrying part of the load.

Training only. Evaluation splits and deployment never see degraded images.

Per training sample (frame t):
  near contact  = any fingertip |F| above the contact threshold (2 SDK counts) in frames [t - before, t + after]
                  (default 0.5 s before, 1.0 s after, at 10 fps; the window only chooses WHICH samples are
                  augmented, it is never a model input)
  p(progress)   = start -> floor linearly until ramp_end of training, then floor
  P(degrade)    = p(progress) near contact, p(progress) * other elsewhere
A degraded sample gets each camera corrupted independently with probability cam_prob (at least one camera), with
one of: blackout to the image's mean colour, heavy blur (8x down / up sampling) + Gaussian noise, or 1-3 random
occluding rectangles of 25-50% of the image each. FLARE target frames (future images the model predicts) are never
corrupted.
"""
from __future__ import annotations

import numpy as np

MODES = ('none', 'contact')
STATE_FORCE = slice(19, 34)           # observation.state: 5 fingertips x (Fx, Fy, Fz), SDK counts
KINDS = ('blackout', 'blur_noise', 'occluders')


def enabled(cfg) -> bool:
    mode = str(getattr(cfg, 'vision_degrade', 'none') or 'none')
    if mode not in MODES:
        raise ValueError(f'vision_degrade must be one of {MODES}, got {mode!r}')
    return mode != 'none'


def validate(cfg):
    """Option checks (called by the trainer when the option is on)."""
    if not enabled(cfg):
        return
    p0, pf = float(cfg.vision_degrade_start), float(cfg.vision_degrade_floor)
    end, w = float(cfg.vision_degrade_ramp_end), float(cfg.vision_degrade_other)
    cam = float(getattr(cfg, 'vision_degrade_cam_prob', 0.7))
    if not (0. <= pf <= p0 <= 1.):
        raise ValueError('vision degradation needs 0 <= floor <= start <= 1')
    if not (0. < end <= 1.):
        raise ValueError('vision_degrade_ramp_end must be in (0, 1]')
    if not (0. <= w <= 1.) or not (0. < cam <= 1.):
        raise ValueError('vision_degrade_other must be in [0, 1] and vision_degrade_cam_prob in (0, 1]')


def schedule(cfg, progress) -> float:
    """Probability that a near-contact training sample is degraded at this training progress (0..1)."""
    p0, pf, end = float(cfg.vision_degrade_start), float(cfg.vision_degrade_floor), float(cfg.vision_degrade_ramp_end)
    x = 0. if progress is None else max(0., float(progress))
    return pf if x >= end else p0 + (pf - p0) * x / end


def near_contact(state, t: int, threshold: float = 2., before: int = 5, after: int = 10) -> bool:
    """Any fingertip force magnitude above `threshold` in frames [t - before, t + after] of the episode's state."""
    s = np.asarray(state)
    lo, hi = max(0, int(t) - before), min(len(s), int(t) + after + 1)
    f = np.asarray(s[lo:hi, STATE_FORCE], dtype=np.float64).reshape(-1, 5, 3)
    return bool((np.linalg.norm(f, axis=-1) > threshold).any())


def degrade(img: np.ndarray, rng: np.random.Generator, kind: int | None = None):
    """One corrupted copy of an HxWx3 uint8 image; returns (image, kind index into KINDS)."""
    a = np.asarray(img)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError(f'expected an HxWx3 uint8 image, got {a.shape} {a.dtype}')
    k = int(rng.integers(len(KINDS))) if kind is None else int(kind)
    H, W = a.shape[:2]
    if k == 0:
        out = np.empty_like(a)
        out[:] = a.reshape(-1, 3).mean(0).round().astype(np.uint8)
    elif k == 1:
        up = np.repeat(np.repeat(a[::8, ::8], 8, 0), 8, 1)[:H, :W].astype(np.float32)
        out = np.clip(up + rng.normal(0., 25., up.shape), 0, 255).astype(np.uint8)
    elif k == 2:
        out = a.copy()
        for _ in range(int(rng.integers(1, 4))):
            area, ratio = rng.uniform(.25, .5) * H * W, rng.uniform(.5, 2.)
            h = int(np.clip(round(np.sqrt(area / ratio)), 1, H))
            w = int(np.clip(round(area / h), 1, W))
            y, x = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
            out[y:y + h, x:x + w] = rng.integers(0, 256, 3, dtype=np.uint8)
    else:
        raise ValueError(f'unknown degradation kind {kind}')
    return out, k


def degrade_sample(head, fast, rng: np.random.Generator, cam_prob: float = 0.7):
    """Corrupt the sample's cameras (head + wrist list) independently with cam_prob, at least one.
    Returns (head, fast list, picked [n_cameras] bool, kinds [n_cameras] int, -1 = clean)."""
    cams = [head] + list(fast)
    pick = rng.random(len(cams)) < cam_prob
    if not pick.any():
        pick[int(rng.integers(len(cams)))] = True
    out, kinds = [], []
    for c, p in zip(cams, pick):
        if p:
            d, k = degrade(c, rng)
            out.append(d); kinds.append(k)
        else:
            out.append(c); kinds.append(-1)
    return out[0], out[1:], pick, np.asarray(kinds)
