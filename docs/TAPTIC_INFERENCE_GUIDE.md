# TAPTIC inference: server + Panda dry run (guide for the agent on each machine)

You are setting up the **first inference test** of a TAPTIC T-Rex checkpoint (vanilla or
"trex-ours") on two machines:

| Machine | Runs | Script |
|---|---|---|
| **GPU server** | the model, as a ZeroMQ server | `scripts/serve_taptic_ours.py` |
| **Panda PC** (robot) | the robot client in **dry run** | `scripts/taptic/robot_client_ours.py` |

Branch: `mfincato/trex-ours` of `https://github.com/hsp-iit/T-Rex` (commit `9a11daf` or later).
Read this whole file before running anything. Do the part for the machine you are on.

## 0. Rules (both machines)

1. **Dry run only.** The client never commands the robot: it replaces `send_action` with a
   function that raises. Do **not** change that, do not add any execution path, do not call
   `send_action`, `send_xhand_action` or `reset()` yourself. Executing actions is a later,
   separate step that the user will decide.
2. **The arm moves once, at connection.** `PandaEE.connect()` drives the arm to the ArUco
   calibration pose, exactly as the recording script does. Before every robot run, ask the
   user to confirm that the workspace is clear, the ArUco markers are in view of the fixed
   camera and someone holds the emergency stop. Never start the client without that
   confirmation.
3. **Do not change code, checkpoints or hyperparameters.** If something seems to need a
   change, stop and ask the user.
4. **Do not install or upgrade packages in the robot environment** (pixi env of
   `lerobot_robot_panda`) without asking. On the server, use the existing training
   environment; ask before installing anything.
5. **Do not override safety checks** of the server (`--allow_other_risk_stats`, a different
   `--image_size`) without the user's explicit agreement.
6. **GPU etiquette.** Check `nvidia-smi`; do not use a GPU that another job is using
   unless the user says so.
7. The protocol uses pickle over ZeroMQ: run it only on the lab network, never expose the
   port to the internet.
8. Report what happened faithfully, including failures and full error messages.

## 1. Ask the user first

Before starting, get these answers (do not guess them):

| Question | Used for |
|---|---|
| Which machine is the server, and its IP reachable from the Panda PC? Port (default 5560)? | `--bind`, `--server` |
| Path of the **checkpoint directory** (must contain `model.pt`, `training_args.json`, `stats_data.json`, `processor/`) | `--checkpoint` |
| Path of **Qwen3-VL-2B-Instruct** on the server | `--base_model_path` |
| **Vanilla or trex-ours** checkpoint? | client `--mode sync` (vanilla) or `--mode async` (ours) |
| **Task caption**, verbatim from the training data | client `--caption` |
| Image size used in training, if not the launcher default 384 288 | server `--image_size` |

Why the mode matters: a **vanilla** checkpoint was trained with touch read at the same instant
as the images (delay 0), so it is served **synchronously**: one fast tick per image, at the
image time. A **trex-ours** checkpoint was trained with touch up to 150 ms newer than the
images and is served **asynchronously**: fast ticks every 25 ms on the latest ready plan.
The server reads everything else (inputs, splits, risk tokens, normalization) from the
checkpoint's `training_args.json`; a fixed-split (vanilla) checkpoint is always served at
its own split.

## 2. GPU server

### 2.1 Code and environment
```bash
git clone -b mfincato/trex-ours https://github.com/hsp-iit/T-Rex.git T-Rex-ours   # or: git fetch && git switch mfincato/trex-ours && git pull
cd T-Rex-ours
git log -1 --oneline                  # 9a11daf or newer
git status --short                    # must be empty
python -c "import torch, transformers, zmq, av, scipy; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
nvidia-smi
```
Expected: CUDA available, transformers 4.57.x, a GPU with at least ~8 GB free.

### 2.2 Check the checkpoint before loading it
```bash
ls <CKPT>                              # model.pt training_args.json stats_data.json processor/
python -c "import json; t=json.load(open('<CKPT>/training_args.json')); print({k: t.get(k) for k in ('variant','cascaded_split_mode','cascaded_split_step','use_risk_tokens','tactile_delay_ms','tactile_history_span_ms','image_size','risk_stats_sha256')})"
```
Report this output to the user: it says which kind of checkpoint it is.

### 2.3 Start the server
```bash
python scripts/serve_taptic_ours.py --checkpoint <CKPT> --base_model_path <QWEN3VL_2B> \
    --device cuda:0 --bind tcp://0.0.0.0:5560
```
Add `--image_size W H` only if the user gave a non-default size. For trex-ours the default gate
is adaptive (hysteresis 0.005, minimum dwell 50 ms); keep the defaults unless the user asks.
Wait for `[ours-server] ready on tcp://0.0.0.0:5560`. Keep this terminal open (or run it in
`tmux`). Note the startup lines (loaded keys, notes about image size or risk statistics).

Possible refusals and what to do:
- `... is not the risk statistics file this checkpoint was trained with (sha256 differs)`:
  ask the user for the exact `risk_stats` file used in training; do not override.
- `checkpoint does not match the rebuilt model` / `tacf6_dim does not match`: stop and report;
  the checkpoint and the code disagree.
- CUDA out of memory: report; try another free GPU only with the user's agreement.

### 2.4 Optional: replay test on the server machine
If the TAPTIC dataset is on this machine, run the client against a recorded validation episode
in real time (no robot). This checks the whole chain and gives the open-loop error against the
recorded actions:
```bash
python scripts/taptic/robot_client_ours.py --server tcp://127.0.0.1:5560 --source replay \
    --replay_root <TAPTIC_DATASET> --episode 24 --mode sync \
    --duration_s 30 --log replay.jsonl --summary replay_summary.json      # --mode async for trex-ours
```
Report `replay_summary.json`.

## 3. Panda PC (robot)

### 3.1 Code and environment
```bash
cd ~ && git clone -b mfincato/trex-ours https://github.com/hsp-iit/T-Rex.git T-Rex-ours   # or git pull it
cd ~/lerobot_plugins/lerobot_robot_panda
pixi run python -c "import zmq, scipy, numpy; print('client deps ok')"
```
If `zmq` (pyzmq) or `scipy` is missing, **stop and ask the user** before adding it to the
robot environment.

### 3.2 Network check (moves nothing)
With the server running:
```bash
pixi run python -c "import zmq,pickle; s=zmq.Context().socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO,5000); s.connect('tcp://<SERVER_IP>:5560'); s.send(pickle.dumps({'type':'hello'})); r=pickle.loads(s.recv()); print(r['contract']); print(r['gate'])"
```
Expected: the checkpoint summary and the gate. A timeout means the server is not reachable
(IP, port, firewall): report it.

### 3.3 Robot bringup (terminal 1)
```bash
cd ~/lerobot_plugins/lerobot_robot_panda && pixi run bringup-panda-xhand
```

### 3.4 Dry-run client (terminal 2), after the user's safety confirmation (rule 2)
```bash
cd ~/lerobot_plugins/lerobot_robot_panda
pixi run bash -lc 'source /home/panda-admin/setup_xhandweart.sh && \
  env RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=10 ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET \
  PYTHONPATH=$HOME/T-Rex-ours python $HOME/T-Rex-ours/scripts/taptic/robot_client_ours.py \
  --source robot --mode sync --server tcp://<SERVER_IP>:5560 \
  --caption "<CAPTION>" --duration_s 60 --log dryrun.jsonl --summary dryrun_summary.json'
```
`--mode async` for trex-ours. The client uses the recording configuration (cameras `left`
and `wrist` with their serials, ArUco rectification of the fixed camera, `gripper_down`
rotations, XHand direct with native samples at 80 Hz). If the cameras were replaced, the
serials are `--wrist_serial` / `--left_serial`; ask the user before changing them.
`Ctrl+C` stops it; it then prints the summary. After the ArUco move, the arm and the hand
receive no command at all.

## 4. What to report back to the user

From `dryrun_summary.json` (and `replay_summary.json` if run):

| Field | Meaning | What to look at |
|---|---|---|
| `counts` | fast ticks per status, per split | mostly `ok`; `no_ladder` only at the start; `tactile_missing_zero_inputs` means stale/missing touch |
| `build_ms` | time to build one plan (vision + Action expert) on the GPU | the key latency number |
| `act_rtt_ms` | fast tick round trip from the robot | |
| `ladder_age_ms`, `counts.older_than_training` | how old the plan was at each fast tick (async) | trained range: 0 ms (vanilla) / up to 150 ms (ours) |
| `target_offset_mm` | distance of the target from the arm pose at the image | should be centimetres, not tens of centimetres |
| `hand_target_minus_measured_rad` | largest XHand target vs measured joint gap | |
| `pos_err_mm`, `rot_err_deg`, `hand_err_rad` | replay only: predicted vs recorded chunk | |
| `server.build_errors` | failures building a plan | must be empty |

Also report the server's startup lines and any warning. Keep `dryrun.jsonl` (one line per fast
tick: target, split, risk, ages) for the user.

## 5. Known limits of this first version

- Execution of the actions is **not implemented** on purpose (dry run only).
- Checkpoints written before `9a11daf` do not record the training image size; the server
  assumes 384 x 288 (the launchers' value) and says so at startup.
- In async mode the plan used by a fast tick can be older than the 150 ms seen in training
  when building a plan is slow; the server flags those ticks (`ladder_older_than_training`).
  This first test is meant to measure it.
- The pickle/ZeroMQ protocol is for the trusted lab network only.

## 6. Reference

Protocol (REQ/REP, pickled dicts), all times are the robot PC's `time.monotonic_ns()`:
`hello`, `reset`, `samples` (native XHand reads), `observe` (slow tick: images, measured EE
pose, caption), `act` (fast tick at `fast_ns`; `wait_slow_id` for sync mode), `status`.
Code: `taptic/deploy.py` (inputs and outputs identical to training), `taptic/ours_server.py`
(async engine), `scripts/serve_taptic_ours.py`, `scripts/taptic/robot_client_ours.py`.
Tests: `tests/taptic/test_deploy.py`.
