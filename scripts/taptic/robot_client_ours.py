"""TAPTIC trex-ours robot client — DRY RUN ONLY (never commands the robot).

Talks to scripts/serve_taptic_ours.py. One loop, one REQ socket:
  * every native XHand read (EtherCAT worker, ~76-80 Hz) is forwarded with the next request;
  * slow tick every --slow_period_ms: fixed + wrist camera frames and the measured EE pose,
    S = CLOCK_MONOTONIC right after get_observation() (as the recorder stamps observation_ns);
  * fast tick every --fast_period_ms at F = now: the server returns the chunk of its CURRENT
    ladder (async), with gate decision, r_S / r_F, ladder age and absolute commands;
    --mode sync instead: one fast tick per image at F = S on that image's ladder (vanilla).
Nothing is sent to the arm or the hand. Every fast tick is logged to --log (JSON lines):
the target the policy would command at F (slot interpolation at 10 Hz from S), the measured
pose of the last slow observation, gate, risk, ages, latencies.

Sources
  --source robot   Panda + XHand with the recording configuration (cameras, ArUco
                   rectification of the fixed camera, gripper_down rotations, XHand direct
                   at 80 Hz samples). Connecting moves the arm to the ArUco pose, exactly as
                   the recorder does: keep the workspace clear. Run inside the
                   lerobot_robot_panda environment with PYTHONPATH=<T-Rex checkout>.
  --source replay  A dataset episode replayed in real time (images, pose, native samples on
                   the episode clock). Also reports the open-loop error of the targets against
                   the recorded actions. No robot, any environment with the T-Rex deps.
"""
import argparse
import collections
import json
import os
import pickle
import sys
import threading
import time
from pathlib import Path

import numpy as np

_PROJECT = Path(__file__).resolve().parents[2]
if str(_PROJECT) not in sys.path:
    sys.path.insert(0, str(_PROJECT))

MS = 1_000_000


# ── sources ───────────────────────────────────────────────────────────────

class RobotSource:
    """Panda + XHand configured like examples/record_panda_metaquest.py (TAPTIC recording)."""

    def __init__(self, a):
        import rclpy  # noqa: F401  (must precede torch; see the plugin's robot_client example)
        from lerobot.cameras.realsense import RealSenseCameraConfig
        from lerobot_robot_panda import PandaEE, PandaEEConfig
        from lerobot_robot_panda.aruco_rectifier import CORNER_IDS
        aruco_pose = (0.0, -0.632, 0.0, -2.600, 0.0, 1.968, 0.0)     # record_panda_metaquest.ARUCO_POSE_RAD
        cams = {'wrist': RealSenseCameraConfig(serial_number_or_name=a.wrist_serial, width=640, height=480, fps=30),
                'left': RealSenseCameraConfig(serial_number_or_name=a.left_serial, width=640, height=480, fps=30)}
        cfg = PandaEEConfig(cameras=cams, camera_aruco_corners={'left': CORNER_IDS}, connect_pose_rad=aruco_pose,
                            use_gripper=False, use_xhand=True, xhand_state_source='direct',
                            xhand_follow_wilor=False, xhand_read_tactile_sensors=True,
                            xhand_read_raw_tactile_sensors=False, xhand_sample_rate_hz=a.tactile_rate_hz,
                            ee_rotation_frame='gripper_down')
        self.robot = PandaEE(cfg)
        self._lock = threading.Lock()
        self._pending = []

    def start(self):
        print('[client] connecting: the arm moves to the ArUco pose as in recording', flush=True)
        self.robot.connect()
        self.robot.send_action = _forbidden                       # dry run: no command can leave
        self.robot._panda.xhand_direct.add_sample_listener(self._on_samples)

    def _on_samples(self, samples):                              # XHand control thread: keep it short
        out = []
        for s in samples:
            m = np.asarray(s['measured'], np.float64)
            out.append({'read_ns': int(s['read_end_ns']), 'available_ns': int(s['read_end_ns']),
                        'force': m[12:27].reshape(5, 3).copy(), 'joints': m[:12].copy(),
                        'sequence': int(s['sequence']), 'reset_sequence': int(s['reset_sequence']),
                        'read_errors': int(s['read_errors']), 'dropped': int(s['dropped'])})
        with self._lock:
            self._pending.extend(out)

    def take_samples(self):
        with self._lock:
            out, self._pending = self._pending, []
        return out

    def now(self):
        return time.monotonic_ns()

    def observe(self):
        obs = self.robot.get_observation()
        S = time.monotonic_ns()                                   # recorder's observation_ns
        pos = np.array([obs['ee.x'], obs['ee.y'], obs['ee.z']], float)
        rot = np.array([obs['ee.wx'], obs['ee.wy'], obs['ee.wz']], float)
        joints = np.array([v for k, v in obs.items() if k.startswith('xhand.joint.')], float)
        return {'slow_ns': S, 'head': np.asarray(obs['left']), 'wrist': np.asarray(obs['wrist']),
                'ee_position': pos, 'ee_rotvec_gd': rot, 'xhand_joints': joints}

    def recorded_chunk(self, slow_ns):
        return None

    def stop(self):
        try:
            self.robot._panda.xhand_direct.remove_sample_listener(self._on_samples)
        except Exception:
            pass
        self.robot.disconnect()


def _forbidden(*_a, **_k):
    raise RuntimeError('dry run: robot commands are disabled in robot_client_ours.py')


class ReplaySource:
    """A recorded episode on its own clock, advanced in real time (x --speed)."""

    def __init__(self, a):
        from taptic.data import CAMERAS, Source
        from taptic.force_history import build_force_track, read_force_samples
        from taptic.risk import samples_from_sidecar
        from taptic.video import VideoReader
        self.src = Source(a.replay_root)
        ep = self.ep = a.episode
        self.frames = self.src.clocks(ep)
        d = self.src.frames(ep)
        self.state = np.stack(d['observation.state']).astype(np.float64)
        self.action = np.stack(d.action).astype(np.float64)
        sm, av = read_force_samples(self.src.root, ep)
        tr = build_force_track(sm, av, self.frames)
        ok = np.flatnonzero(tr['segment'] >= 0)
        self.samples = samples_from_sidecar(sm.iloc[ok[0]:], av[ok[0]:])
        self.avail = np.array([s['available_ns'] for s in self.samples], np.int64)
        self.sent = 0
        self.speed = a.speed
        self.cams, self.reader, self.row = CAMERAS, VideoReader(), self.src.episodes.loc[ep]
        self.caption = str(self.row['caption'])
        self.end_ns = int(self.frames[-16])

    def start(self):
        self.wall0, self.ep0 = time.monotonic_ns(), int(self.frames[0])

    def now(self):
        return self.ep0 + int((time.monotonic_ns() - self.wall0) * self.speed)

    def take_samples(self):
        n = int(np.searchsorted(self.avail, self.now(), side='right'))
        out, self.sent = self.samples[self.sent:n], max(self.sent, n)
        return out

    def _img(self, cam, t):
        vp = self.src.info['video_path'].format(video_key=cam, chunk_index=int(self.row[f'videos/{cam}/chunk_index']),
                                                file_index=int(self.row[f'videos/{cam}/file_index']))
        return self.reader.frame(str(self.src.root / vp), float(self.row[f'videos/{cam}/from_timestamp']) + t / 10, 10)

    def observe(self):
        t = int(np.searchsorted(self.frames, self.now(), side='right') - 1)
        return {'slow_ns': int(self.frames[t]), 'head': self._img(self.cams[0], t), 'wrist': self._img(self.cams[1], t),
                'ee_position': self.state[t, 34:37], 'ee_rotvec_gd': self.state[t, 37:40],
                'xhand_joints': self.state[t, 7:19], 'frame': t}

    def recorded_chunk(self, slow_ns):
        """Recorded commands action[t:t+16] of the anchor frame t observed at S (the
        training target of slot k is action[t+k])."""
        t = int(np.searchsorted(self.frames, slow_ns))
        if t >= len(self.frames) or self.frames[t] != slow_ns or t + 16 > len(self.action):
            return None
        return self.action[t:t + 16]

    def done(self):
        return self.now() >= self.end_ns

    def stop(self):
        self.reader.close()


# ── loop ──────────────────────────────────────────────────────────────────

def target_at(commands, slot_ns, F):
    """Command the executor would hold at F: linear between the two 10 Hz slots around F
    (position + joints; the rotation of the earlier slot, slots are 100 ms apart)."""
    k = int(np.searchsorted(slot_ns, F, side='right') - 1)
    if k < 0:
        return commands[0], 0
    if k >= len(slot_ns) - 1:
        return commands[-1], len(slot_ns) - 1
    w = (F - slot_ns[k]) / (slot_ns[k + 1] - slot_ns[k])
    c = commands[k].copy()
    c[:3] = (1 - w) * commands[k][:3] + w * commands[k + 1][:3]
    c[6:] = (1 - w) * commands[k][6:] + w * commands[k + 1][6:]
    return c, k


def run(a):
    import zmq
    from taptic.actions import rotation_angle_error
    src = ReplaySource(a) if a.source == 'replay' else RobotSource(a)
    caption = a.caption or getattr(src, 'caption', '')
    if not caption:
        raise SystemExit('--caption is required with --source robot (use a training caption verbatim)')
    sock = zmq.Context().socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, int(a.timeout_ms))
    sock.connect(a.server)

    def call(msg):
        sock.send(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
        reply = pickle.loads(sock.recv())
        if reply.get('status') == 'error':
            raise RuntimeError(f"server error: {reply.get('message')}")
        return reply

    hello = call({'type': 'hello'})
    print('[client] server contract:', json.dumps(hello['contract']), flush=True)
    print('[client] gate:', json.dumps(hello['gate']), flush=True)
    call({'type': 'reset'})
    log = open(a.log, 'w') if a.log else None
    stats = collections.defaultdict(list)
    counts = collections.Counter()
    src.start()
    last_obs, next_slow, t_end, done_slow = None, 0, time.monotonic() + a.duration_s, None
    try:
        while time.monotonic() < t_end and not (hasattr(src, 'done') and src.done()):
            loop0 = time.monotonic()
            if src.now() >= next_slow:
                obs = src.observe()
                t0 = time.perf_counter()
                slow = call({'type': 'observe', 'slow_ns': obs['slow_ns'], 'head': obs['head'], 'wrist': obs['wrist'],
                          'caption': caption, 'ee_position': obs['ee_position'],
                          'ee_rotvec_gd': obs['ee_rotvec_gd'], 'samples': src.take_samples()})
                stats['observe_rtt_ms'].append((time.perf_counter() - t0) * 1e3)
                last_obs, next_slow = obs, obs['slow_ns'] + int(a.slow_period_ms * MS)
            if a.mode == 'sync':
                if last_obs is None or last_obs['slow_ns'] == done_slow:
                    time.sleep(.002)
                    continue
                # One fast tick per image, at F = S, on the ladder of that image (how a
                # vanilla checkpoint was trained: touch at the image time, delay 0).
                F, done_slow = last_obs['slow_ns'], last_obs['slow_ns']
                t0 = time.perf_counter()
                out = call({'type': 'act', 'fast_ns': F, 'samples': src.take_samples(),
                            'wait_slow_id': slow['slow_id']})
            else:
                F = src.now()
                t0 = time.perf_counter()
                out = call({'type': 'act', 'fast_ns': F, 'samples': src.take_samples()})
            rtt = (time.perf_counter() - t0) * 1e3
            counts[out['status']] += 1
            rec = {'F': F, 'status': out['status'], 'act_rtt_ms': round(rtt, 2), 'split': out['gate']['selected_split'],
                   'gate_reason': out['gate']['reason'], 'risk_F': out['risk_F'], 'risk_F_valid': out['risk_F_valid'],
                   'features_F': out['features_F'], 'tactile_valid': out['tactile_valid']}
            if 'commands' in out:
                tgt, k = target_at(out['commands'], out['slot_ns'], F)
                rec.update(slow_id=out['slow_id'], ladder_age_ms=round(out['ladder_age_ms'], 1),
                           ladder_older_than_training=out['ladder_older_than_training'], risk_S=out['risk_S'],
                           slot=k, target=np.round(tgt, 5).tolist(), fast_ms=round(out['fast_ms'], 2),
                           build_ms=round(out['ladder_build_ms'], 1))
                stats['ladder_age_ms'].append(out['ladder_age_ms'])
                stats['act_rtt_ms'].append(rtt)
                stats['build_ms'].append(out['ladder_build_ms'])
                counts[f"split_{out['gate']['selected_split']}"] += 1
                counts['older_than_training'] += int(out['ladder_older_than_training'])
                if last_obs is not None:      # how far the target is from where the robot was at S
                    stats['target_offset_mm'].append(1e3 * float(np.linalg.norm(tgt[:3] - last_obs['ee_position'])))
                    stats['hand_target_minus_measured_rad'].append(
                        float(np.abs(tgt[6:] - last_obs['xhand_joints']).max()))
                ref = src.recorded_chunk(out['slow_ns'])
                if ref is not None:          # open loop: predicted vs recorded chunk, slots not yet elapsed at F
                    j = out['first_unelapsed_slot']
                    c, r_ = out['commands'][j:], ref[j:]
                    if len(c):
                        stats['pos_err_mm'].append(1e3 * float(np.linalg.norm(c[:, :3] - r_[:, :3], axis=1).mean()))
                        stats['rot_err_deg'].append(float(np.degrees(rotation_angle_error(c[:, 3:6], r_[:, 3:6]).mean())))
                        stats['hand_err_rad'].append(float(np.abs(c[:, 6:] - r_[:, 6:]).mean()))
            if log:
                log.write(json.dumps(rec) + '\n')
            if a.mode == 'async':
                time.sleep(max(0., a.fast_period_ms / 1e3 - (time.monotonic() - loop0)))
    except KeyboardInterrupt:
        print('[client] stopped by user', flush=True)
    finally:
        status = call({'type': 'status'})
        src.stop()
        if log:
            log.close()
    q = lambda x: {k: round(float(np.quantile(x, p)), 2) for k, p in (('p50', .5), ('p90', .9), ('max', 1.))} if x else None
    summary = {'source': a.source, 'counts': dict(counts), 'server': status,
               **{k: q(v) for k, v in stats.items()}}
    print(json.dumps(summary, indent=1), flush=True)
    if a.summary:
        Path(a.summary).write_text(json.dumps(summary, indent=1))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--server', default='tcp://127.0.0.1:5560')
    p.add_argument('--source', choices=['robot', 'replay'], required=True)
    p.add_argument('--caption', default='', help='task instruction, verbatim from the training captions')
    p.add_argument('--mode', choices=['async', 'sync'], default='async',
                   help='async: fast ticks at --fast_period_ms on the current ladder (trex-ours); sync: one fast '
                        'tick per image at F = S on its own ladder (vanilla checkpoints, trained with delay 0)')
    p.add_argument('--slow_period_ms', type=float, default=200.)
    p.add_argument('--fast_period_ms', type=float, default=25.)
    p.add_argument('--duration_s', type=float, default=60.)
    p.add_argument('--timeout_ms', type=float, default=10000.)
    p.add_argument('--log', default='')
    p.add_argument('--summary', default='')
    p.add_argument('--wrist_serial', default='943222071614')
    p.add_argument('--left_serial', default='911222061281')
    p.add_argument('--tactile_rate_hz', type=float, default=80.)
    p.add_argument('--replay_root', default=os.environ.get('TAPTIC_ROOT', ''))
    p.add_argument('--episode', type=int, default=-1)
    p.add_argument('--speed', type=float, default=1.)
    a = p.parse_args()
    if a.source == 'replay' and (not a.replay_root or a.episode < 0):
        p.error('--source replay needs --replay_root and --episode')
    run(a)


if __name__ == '__main__':
    main()
