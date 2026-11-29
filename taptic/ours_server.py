"""Asynchronous slow/fast inference engine for TAPTIC trex-ours checkpoints.

Threads
  main (request handler)  ingest native samples, answer fast ticks, queue slow ticks;
                          owns the OnlineRiskExtractor and the RiskGate (single-threaded).
  worker                  builds one risk-conditioned cache ladder per slow tick (vision +
                          9 Action forwards) and swaps it in atomically when ready.

Slow tick S (client: images + measured EE pose captured at S):
  r_S   = risk at S from samples available by S (evaluated on the buffer; causal even
          if fast ticks at later F were already served)
  job   = latest-only: a newer slow request replaces a queued one that has not started
Fast tick F (any rate):
  1-2   latest native samples by F -> VQ window, force tokens (or long history), r_F
  3     gate: adaptive on r_F, or fixed (forced for fixed-split checkpoints)
  4     snapshot of the CURRENT ladder (immutable; may be older than the newest S while
        the next ladder is being built)
  5     Tactile Expert continuation with fresh tactile + r_F
  6     chunk: normalized, delta-base [16, 21], absolute [16, 18] from the pose at S,
        nominal 10 Hz slot times from S, first not-yet-elapsed slot, and the ladder age
        F - S (flagged when it exceeds the largest delay seen in training).
No robot I/O here; robot clocks (CLOCK_MONOTONIC ns of the robot PC) are taken as given.
"""
from __future__ import annotations

import contextlib
import threading
import time
from typing import Optional

import numpy as np
import torch

from .deploy import (PolicyContract, absolute_commands, build_context, denormalize_chunk,
                     force_stats_from_model, slot_times, tactile_inputs)
from .risk import OnlineRiskExtractor, RiskConfig, RiskStats, features_at, risk_features
from .risk_gate import GateConfig, RiskGate


def gate_for(contract: PolicyContract, risk_stats: RiskStats, mode='adaptive', **overrides):
    """Adaptive gate only for checkpoints trained at every split; a fixed-split checkpoint
    is always served at its own split (it never saw the others)."""
    if contract.split_mode != 'multi':
        tau = round((10 - contract.split_step) / 10, 1)
        return GateConfig(mode='fixed', fixed_split=tau, fallback_split=tau)
    if mode == 'fixed':
        return GateConfig(mode='fixed', fixed_split=overrides.get('fixed_split', .4))
    return GateConfig.from_risk_stats(risk_stats, **{k: v for k, v in overrides.items() if k != 'fixed_split'})


class AsyncOursEngine:
    def __init__(self, model, processor, contract: PolicyContract, risk_stats: RiskStats,
                 gate_config: GateConfig, device='cuda', seed=0, log=print):
        self.model, self.processor, self.contract = model, processor, contract
        self.device, self.seed, self.log = device, int(seed), log
        self.force_stats = force_stats_from_model(model)
        vq = getattr(model, 'tactile_vqvae', None)
        self.vq_window = int(vq.cfg.window) if vq is not None else 16
        self.risk_cfg = RiskConfig.from_dict(contract.risk_definition) if contract.risk_definition else RiskConfig()
        risk_stats.check_config(self.risk_cfg)
        self.risk_stats = risk_stats
        self.need_ms = max(self.risk_cfg.rate_window_ms, self.risk_cfg.velocity_window_ms,
                           contract.hist_span_ms) + self.risk_cfg.stale_ms
        self.gate_config = gate_config
        self._dtype_ctx = (lambda: torch.autocast(torch.device(device).type, dtype=torch.bfloat16)) \
            if next(model.parameters()).dtype == torch.float32 else contextlib.nullcontext
        self._cv = threading.Condition()
        self._stop = False
        self._worker = threading.Thread(target=self._work, daemon=True, name='ladder-builder')
        self.reset_episode()
        self._worker.start()

    # ── episode / lifecycle ───────────────────────────────────────────────
    def reset_episode(self):
        with self._cv:
            self.epoch = getattr(self, 'epoch', 0) + 1    # stale jobs of a previous episode are dropped
            self._job = None
            self.current = None
            self.slow_seq = 0
            self.built = 0
            self.dropped_jobs = 0
            self.build_errors = []
        self.extractor = OnlineRiskExtractor(self.risk_stats, self.risk_cfg, self.contract.gap_ms, self.vq_window,
                                             keep_ms=self.need_ms + 500)
        self.gate = RiskGate(self.gate_config, keep_log=False)
        self.last_tick = None

    def close(self):
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        self._worker.join(timeout=5)

    # ── main thread ───────────────────────────────────────────────────────
    def ingest(self, samples):
        if samples:
            self.extractor.ingest(samples)

    def _track_at(self, tick):
        tick = int(tick)
        if self.last_tick is None or tick > self.last_tick:
            self.last_tick = tick
        return self.extractor.advance(self.last_tick)

    def observe(self, slow_ns, head_rgb, wrist_rgb, caption, ee_position, ee_rotvec_gd, samples=()):
        """Queue a slow tick. Returns immediately (the ladder is built in the worker)."""
        self.ingest(samples)
        track = self._track_at(slow_ns)
        if not self.extractor.covers(slow_ns, self.need_ms) and self.extractor.pruned:
            raise ValueError('slow tick too old: its sensor history was already discarded')
        rec = features_at(risk_features(track if len(track['read_ns']) else None, np.array([int(slow_ns)]),
                                        self.risk_stats, self.risk_cfg), 0)
        with self._cv:
            self.slow_seq += 1
            if self._job is not None:
                self.dropped_jobs += 1
            self._job = dict(slow_id=self.slow_seq, slow_ns=int(slow_ns), head=head_rgb, wrist=wrist_rgb,
                             caption=caption, pose=(np.asarray(ee_position, float).tolist(),
                                                    np.asarray(ee_rotvec_gd, float).tolist()),
                             risk_S=rec, queued_at=time.perf_counter(), epoch=self.epoch)
            self._cv.notify_all()
            return {'slow_id': self.slow_seq, 'risk_S': rec['risk'], 'risk_S_valid': rec['risk_valid']}

    def act(self, fast_ns, samples=(), wait_slow_id=None, wait_timeout_s=60.):
        """One fast tick at F. Asynchronous use never blocks on a ladder being built.
        wait_slow_id (synchronous use, e.g. a vanilla checkpoint trained with touch at the
        image time): wait until the ladder of that slow tick (or a newer one) is in place."""
        t0 = time.perf_counter()
        if wait_slow_id is not None:
            with self._cv:
                ok = self._cv.wait_for(lambda: (self.current is not None and self.current['slow_id'] >= wait_slow_id)
                                       or bool(self.build_errors), timeout=wait_timeout_s)
            if not ok:
                raise TimeoutError(f'ladder of slow tick {wait_slow_id} not ready after {wait_timeout_s} s')
        self.ingest(samples)
        fast_ns = int(fast_ns)
        track = self._track_at(fast_ns)
        has = len(track['read_ns']) > 0
        rec = features_at(risk_features(track if has else None, np.array([fast_ns]), self.risk_stats,
                                        self.risk_cfg), 0)
        decision = self.gate.select(fast_ns, rec['risk'], rec['risk_valid'], rec)
        tac = tactile_inputs(track if has else None, fast_ns, self.contract, self.force_stats, self.vq_window)
        with self._cv:
            cur = self.current
        out = {'fast_ns': fast_ns, 'gate': decision, 'risk_F': rec['risk'], 'risk_F_valid': rec['risk_valid'],
               'features_F': {k: rec[k] for k in ('M', 'R', 'V', 'M_valid', 'R_valid', 'V_valid', 'force_age_ns')},
               'tactile_valid': tac['valid'], 'tactile_age_ms': tac['age_ns'] / 1e6 if tac['age_ns'] >= 0 else None}
        if cur is None:
            out['status'] = 'no_ladder'
            return out
        age_ms = (fast_ns - cur['slow_ns']) / 1e6
        if age_ms < 0:
            out['status'] = 'fast_tick_before_ladder_slow_tick'
            return out
        dev = cur['ladder'].snapshots[0]._x_tau.device
        kw = {'tactile_f6': torch.tensor(tac['tactile_f6'], device=dev).unsqueeze(0)}
        if getattr(self.model, 'use_tactile_vqvae', False):
            kw['tactile_f6_history'] = torch.tensor(tac['tactile_f6_history'], device=dev).unsqueeze(0)
        if self.model.use_risk_tokens:
            kw['risk'] = torch.tensor([rec['risk']], device=dev)
            kw['risk_valid'] = torch.tensor([bool(rec['risk_valid'])], device=dev)
        with torch.inference_mode(), self._dtype_ctx():
            norm = self.model.tactile_flow_continue_from_ladder(cur['ladder'], decision['selected_split'], **kw)
        norm = norm[0].float().cpu().numpy()
        chunk = denormalize_chunk(norm, self.contract)
        slots = slot_times(cur['slow_ns'], chunk.shape[0])
        out.update(status='ok' if tac['valid'] else 'tactile_missing_zero_inputs',
                   slow_id=cur['slow_id'], slow_ns=cur['slow_ns'], ladder_age_ms=age_ms,
                   ladder_older_than_training=age_ms > self.contract.max_trained_delay_ms,
                   risk_S=cur['risk_S']['risk'], risk_S_valid=cur['risk_S']['risk_valid'],
                   norm_chunk=norm, chunk21=chunk, commands=absolute_commands(chunk, *cur['pose']),
                   slot_ns=slots, first_unelapsed_slot=int(np.searchsorted(slots, fast_ns, side='left')),
                   fast_ms=(time.perf_counter() - t0) * 1e3, ladder_build_ms=cur['build_ms'])
        return out

    def status(self):
        with self._cv:
            cur = self.current
            return {'slow_requested': self.slow_seq, 'ladders_built': self.built, 'jobs_replaced': self.dropped_jobs,
                    'current_slow_id': cur['slow_id'] if cur else None,
                    'current_slow_ns': cur['slow_ns'] if cur else None, 'job_pending': self._job is not None,
                    'build_errors': self.build_errors[-3:]}

    # ── worker thread ─────────────────────────────────────────────────────
    def _work(self):
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job, self._job = self._job, None
            t0 = time.perf_counter()
            try:
                ladder = self._build(job)
            except Exception as e:                       # keep serving the previous ladder
                with self._cv:
                    self.build_errors.append(f'slow {job["slow_id"]}: {type(e).__name__}: {e}')
                self.log(f'[ours-server] ladder build failed for slow tick {job["slow_id"]}: {e}')
                continue
            with self._cv:
                if job['epoch'] != self.epoch:
                    continue                             # episode was reset meanwhile
                if self.current is None or job['slow_ns'] >= self.current['slow_ns']:
                    self._cv.notify_all()
                    self.current = dict(ladder=ladder, slow_id=job['slow_id'], slow_ns=job['slow_ns'],
                                        pose=job['pose'], risk_S=job['risk_S'],
                                        build_ms=(time.perf_counter() - t0) * 1e3,
                                        queue_ms=(t0 - job['queued_at']) * 1e3)
                    self.built += 1

    def _build(self, job):
        g = torch.Generator(device='cpu').manual_seed(self.seed * 1_000_003 + job['slow_id'])
        with torch.inference_mode(), self._dtype_ctx():
            ctx = build_context(self.model, self.processor, job['head'], job['wrist'], job['caption'],
                                self.contract.image_size, self.device)
            noise = torch.randn(1, self.model.action_chunk, self.model.action_dim, generator=g).to(self.device)
            risk = {}
            if self.model.use_risk_tokens:
                risk = dict(risk=torch.tensor([job['risk_S']['risk']], device=self.device),
                            risk_valid=torch.tensor([bool(job['risk_S']['risk_valid'])], device=self.device))
            return self.model.forward_flow_action_ladder(
                ctx['inputs_embeds'], ctx['position_ids'], noise, attention_mask=ctx['attention_mask'],
                fast_embeds=ctx['fast_embeds'], slow_tick_ns=job['slow_ns'], **risk)
