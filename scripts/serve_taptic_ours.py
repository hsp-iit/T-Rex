"""ZeroMQ inference server for TAPTIC trex-ours checkpoints (asynchronous slow/fast).

    python scripts/serve_taptic_ours.py --checkpoint DIR [--base_model_path QWEN3VL]
        [--risk_stats docs/taptic_ours/risk_stats.json] [--gate adaptive|fixed]
        [--hysteresis 0.005 --min_dwell_ms 50] [--port 5560] [--device cuda:0]

Protocol (REQ/REP, pickled dicts; trusted LAN only — pickle is not safe on untrusted networks):
  {'type': 'hello'}                                  -> contract summary, gate, timing
  {'type': 'reset'}                                  -> new episode (clears sensor buffer, gate, ladder)
  {'type': 'samples', 'samples': [...]}              -> native XHand reads (see below)
  {'type': 'observe', 'slow_ns', 'head', 'wrist', 'caption', 'ee_position', 'ee_rotvec_gd',
   'samples'}                                        -> queues a slow tick, returns at once
  {'type': 'act', 'fast_ns', 'samples'[, 'wait_slow_id']} -> fast tick: chunk from the current ladder
                                                     (wait_slow_id: synchronous mode, wait for that ladder)
  {'type': 'status'}                                 -> ladder builder state
A native sample is the XHand worker's read: read_ns (read_end_ns), available_ns, force [5,3]
(SDK counts), joints [12] (rad), sequence, reset_sequence, read_errors, dropped — all times
CLOCK_MONOTONIC ns of the robot PC. Images: uint8 RGB arrays (fixed camera rectified as in
recording, wrist camera). The returned 'commands' are absolute Panda EE targets (gripper_down
rotvec) + 12 XHand joint targets at the nominal 10 Hz slot times 'slot_ns'.
"""
import argparse
import os
import pickle
import sys
import time
import traceback

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT not in sys.path:
    sys.path.insert(0, _PROJECT)

import numpy as np  # noqa: E402
import zmq  # noqa: E402

from taptic.deploy import load_policy, sha256_file  # noqa: E402
from taptic.ours_server import AsyncOursEngine, gate_for  # noqa: E402
from taptic.risk import RiskStats  # noqa: E402


def make_engine(a, log=print):
    model, processor, contract = load_policy(a.checkpoint, a.base_model_path, a.device,
                                             tuple(a.image_size) if a.image_size else None, log=log)
    risk_path = a.risk_stats or os.path.join(_PROJECT, 'docs/taptic_ours/risk_stats.json')
    if contract.risk_stats_sha256 and sha256_file(risk_path) != contract.risk_stats_sha256:
        msg = f'{risk_path} is not the risk statistics file this checkpoint was trained with (sha256 differs)'
        if not a.allow_other_risk_stats:
            raise ValueError(msg + '; pass --allow_other_risk_stats to override')
        log('WARNING: ' + msg)
    stats = RiskStats.load(risk_path)
    gate = gate_for(contract, stats, a.gate, hysteresis=a.hysteresis, min_dwell_ms=a.min_dwell_ms,
                    fixed_split=a.fixed_split)
    if not contract.image_size_recorded:
        log(f'NOTE: the checkpoint does not record its image size; using {contract.image_size} '
            '(the TAPTIC launchers train at 384 288).')
    return AsyncOursEngine(model, processor, contract, stats, gate, device=a.device, seed=a.seed, log=log)


def handle(engine, msg):
    t = msg.get('type')
    if t == 'hello':
        return {'status': 'ok', 'contract': engine.contract.summary(), 'gate': engine.gate_config.to_dict(),
                'max_trained_delay_ms': engine.contract.max_trained_delay_ms, 'slot_period_ms': 100,
                'vq_window': engine.vq_window, 'server_time_ns': time.monotonic_ns()}
    if t == 'reset':
        engine.reset_episode()
        return {'status': 'ok'}
    if t == 'samples':
        engine.ingest(msg.get('samples', ()))
        return {'status': 'ok'}
    if t == 'observe':
        r = engine.observe(msg['slow_ns'], np.asarray(msg['head']), np.asarray(msg['wrist']), msg['caption'],
                           msg['ee_position'], msg['ee_rotvec_gd'], msg.get('samples', ()))
        return {'status': 'queued', **r}
    if t == 'act':
        return engine.act(msg['fast_ns'], msg.get('samples', ()), wait_slow_id=msg.get('wait_slow_id'))
    if t == 'status':
        return {'status': 'ok', **engine.status()}
    raise ValueError(f'unknown request type {t!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--base_model_path', default='', help='Qwen3-VL weights (default: model_path in training_args)')
    p.add_argument('--risk_stats', default='')
    p.add_argument('--allow_other_risk_stats', action='store_true')
    p.add_argument('--gate', default='adaptive', choices=['adaptive', 'fixed'])
    p.add_argument('--fixed_split', type=float, default=.4)
    p.add_argument('--hysteresis', type=float, default=.005)
    p.add_argument('--min_dwell_ms', type=float, default=50.)
    p.add_argument('--image_size', type=int, nargs=2, default=None, metavar=('W', 'H'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--bind', default='tcp://0.0.0.0:5560')
    a = p.parse_args()
    engine = make_engine(a)
    sock = zmq.Context().socket(zmq.REP)
    sock.bind(a.bind)
    print(f'[ours-server] ready on {a.bind}: {engine.contract.summary()["variant"] or "?"} | gate {engine.gate_config.mode}',
          flush=True)
    try:
        while True:
            raw = sock.recv()
            try:
                reply = handle(engine, pickle.loads(raw))
            except Exception as e:
                traceback.print_exc()
                reply = {'status': 'error', 'message': f'{type(e).__name__}: {e}'}
            sock.send(pickle.dumps(reply, protocol=pickle.HIGHEST_PROTOCOL))
    finally:
        engine.close()


if __name__ == '__main__':
    main()
