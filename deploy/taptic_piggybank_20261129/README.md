# Piggybank policy: robot test guide

A T-Rex policy fine-tuned to **"Insert the coin into the piggy bank."** on the TAPTIC setup (Franka Panda + XHand
right hand, scene camera + wrist camera, XHand fingertip force). This guide covers setting it up, checking the
installation, running it on the robot, and what to report back.

This is the first robot test of this model family. The offline numbers below only rank models. Whether it gets the
coin in, and how it fails, is what this test should tell us.

## 1. What you receive

Everything except the policy weights is in this folder of the repository, `deploy/taptic_piggybank_20261129/`
(branch `gcaddeo/taptic-piggybank`):

| path | content |
|---|---|
| `checkpoint/` | the policy: `training_args.json`, `stats_data.json` (action normalization, used automatically), `config.json`, `processor/`, and `model.pt` once you add it (below) |
| `touch_encoder/vq2_k64x2_delta.pt` | the touch encoder and force statistics the policy was trained with (required) |
| `selftest/piggybank_selftest.npz` | 8 recorded decisions with the outputs computed on the training cluster, to check your installation (section 3) |
| `VERSION.txt` | code commits, checkpoint origin, dataset revision |
| `SHA256SUMS` | checksums of every file, `model.pt` included |

**The weights `model.pt` (8.4 GB) come separately.** Copy the file into `checkpoint/` of this folder (git ignores it
there, so it is never committed by mistake), then check everything:

```bash
cd deploy/taptic_piggybank_20261129 && sha256sum -c SHA256SUMS
```

## 2. Setup (once per machine)

**Code.** Branch `gcaddeo/taptic-piggybank` of `https://github.com/hsp-iit/T-Rex` (commits in `VERSION.txt`). The
commands below run from the repository root. The wrapper is `scripts/taptic/deploy/taptic_policy.py`; it only needs the repository's own packages
(`qwen_vla`, `taptic`, `tactile_vqvae`, ...), not an install step.

```bash
git clone -b gcaddeo/taptic-piggybank https://github.com/hsp-iit/T-Rex.git && cd T-Rex
```

**Python 3.10 environment** (inference only):

```bash
python3.10 -m venv ~/venv-taptic && source ~/venv-taptic/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r scripts/taptic/deploy/requirements-deploy.txt
```

Checked on 29 Nov: an environment built exactly this way from a bare Python 3.10 passes the self-test of section 3
with outputs identical to the reference. DeepSpeed, accelerate and the training packages are not needed.

**Base model files.** The wrapper needs the Qwen3-VL-2B-Instruct folder for its configuration, tokenizer and image
processor (its weights are replaced by `model.pt`). Public on Hugging Face (Apache-2.0, 4 GB):

```bash
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --local-dir ~/models/Qwen3-VL-2B-Instruct
```

**GPU.** An NVIDIA GPU with bfloat16 support (Ampere or newer: RTX 30xx/40xx, A100, L40S, H100/H200) and at
least 10 GB of free memory: the policy uses 8.0 GB at its peak. Tested on an L40S and an H200.

## 3. Check the installation (before the robot)

The self-test feeds 8 recorded moments of a held-out demonstration (both camera frames, the raw XHand force stream,
the arm pose) through your installation and compares the commands with the ones computed on the training cluster
with the same inputs and the same sampling noise.

```bash
D=deploy/taptic_piggybank_20261129
python scripts/taptic/deploy/taptic_policy.py selftest \
    --ckpt $D/checkpoint --vqvae $D/touch_encoder/vq2_k64x2_delta.pt \
    --model_path ~/models/Qwen3-VL-2B-Instruct --data $D/selftest/piggybank_selftest.npz
```

It ends with one line, `SELFTEST PASS` or `SELFTEST FAIL`, and also prints the time per decision and the GPU memory on
your machine. Pass = position within 2 mm on average (8 mm at most), rotation within 0.5°, fingers within 1°, and
identical touch inputs. The same GPU type reproduces the outputs exactly; another GPU type differs by about a
millimetre because the model runs in bfloat16 (measured below). A larger difference means something is off in the
installation (package versions, base model files, or a changed file: run `sha256sum -c SHA256SUMS`).

Measured on the training cluster (the whole self-test takes under a minute, mostly loading the model):

| machine | position | rotation | fingers | result |
|---|---|---|---|---|
| NVIDIA L40S (where the saved outputs come from) | 0.00 mm | 0.00° | 0.00° | PASS |
| NVIDIA H200 | 1.02 mm (max 1.90) | 0.15° | 0.15° | PASS |
| NVIDIA L40S, fresh environment built as in section 2 | 0.00 mm | 0.00° | 0.00° | PASS |


## 4. Running it on the robot

### Calling the policy

```python
import os, sys, time
REPO = '/path/to/T-Rex'                           # your clone
sys.path.insert(0, f'{REPO}/scripts/taptic/deploy')
from taptic_policy import TapticPolicy

D = f'{REPO}/deploy/taptic_piggybank_20261129'
pol = TapticPolicy(f'{D}/checkpoint',
                   vqvae=f'{D}/touch_encoder/vq2_k64x2_delta.pt',
                   model_path=os.path.expanduser('~/models/Qwen3-VL-2B-Instruct'),
                   caption='Insert the coin into the piggy bank.')  # exactly the training instruction

pol.reset()                                       # at the start of every episode
# continuously, from the XHand reader thread: every read (~76 Hz), as a list of dicts
pol.add_touch([{'read_ns': t_read, 'available_ns': time.monotonic_ns(), 'force': force_5x3,
                'joints': joints_12, 'sequence': seq, 'reset_sequence': rs, 'read_errors': err, 'dropped': drop}])
# at each decision, with the newest pair of camera frames (both taken at time S)
out = pol.act(left_rgb, wrist_rgb, ee_pos, ee_rotvec_gd, slow_ns=S)
out['commands']        # [16, 18] absolute targets for S, S + 100 ms, ..., S + 1.5 s
```

`TapticPolicy` is not thread-safe: call `add_touch` and `act` from one thread, or guard them with a lock.

### Inputs (same conventions as the TAPTIC recordings)

| input | content |
|---|---|
| `left_rgb` | uint8 RGB frame of the scene camera (`observation.images.left`, recorded 640 × 480). **RGB, not BGR.** |
| `wrist_rgb` | uint8 RGB frame of the wrist camera (`observation.images.wrist`, 640 × 480). |
| touch samples | every XHand read: `force` = SDK `calc_force`, raw counts, 5 fingertips (thumb, index, middle, ring, little) × (x, y, z); `joints` = the 12 measured joints; the SDK counters. Times in ns on `CLOCK_MONOTONIC` (`time.monotonic_ns()`), the recorder's clock; `read_ns` = when the read finished, `available_ns` = when the sample reached the policy process (≥ `read_ns`). |
| `ee_pos` | measured flange position at time S (`observation.state[34:37]`): m, `panda_link8` in the URDF base frame. |
| `ee_rotvec_gd` | measured flange rotation at time S (`observation.state[37:40]`): rotation vector in the recorder's "gripper_down" convention, `rotvec(Rx(pi)^T R_base)`. |
| `slow_ns` | time S of the camera pair, same clock as the touch samples. Must not decrease within an episode. |
| `caption` | `Insert the coin into the piggy bank.` |

The frames are resized to 384 × 288 inside the wrapper, as in training. If your cameras deliver another resolution
or aspect ratio than the recordings, crop or resize to 640 × 480 first, as the recorder did. The arm pose is not a
model input: it only places the predicted motion (which is relative to the pose at S) in the base frame. The robot
joint state, the taxels and the haptic-glove signals are not used.

### Output

| field | content |
|---|---|
| `commands` [16, 18] | absolute targets for the slots S + k · 100 ms (k = 0…15), in the recorder's action convention: flange x, y, z (m, URDF base frame), flange rotation vector ("gripper_down"), then the 12 XHand joint targets (rad) in the order of `taptic/constants.py` `XHAND_JOINTS` (thumb bend, thumb rota1, thumb rota2, index bend, index rota1, index rota2, middle 1, middle 2, ring 1, ring 2, pinky 1, pinky 2). |
| `slot_ns` [16] | the time of each slot (S + k · 100 ms). |
| `touch_valid` | False when the newest force sample is older than 50 ms, or the stream broke (gap > 50 ms, counter reset or dropped reads). The model then gets zero touch input, as in training, and still acts from vision. It needs ~0.2 s of stream (16 samples) for a full touch history: start the reader before the first decision. |
| `latency_ms` | time of this call. |
| `delta` [16, 21] | the raw model output (position delta, 6D rotation, joints) relative to the pose at S; for debugging. |

### Timing

The policy plans 1.6 s ahead at 10 Hz. A decision takes about 0.26 s on an NVIDIA L40S (0.28 s on an H200; the self-test prints the time on your GPU), so the first slots of a plan are already in the
past when it returns. Suggested loop:

1. Take the newest camera pair (time S) and the arm pose at S; call `act`.
2. Execute the plan from the first slot after "now" (`slot_ns`), at 10 Hz (interpolate if your controller runs
   faster).
3. Re-plan with a new camera pair every 3–4 slots (2.5–3 decisions per second), switching to the new plan at its
   first future slot. Do not let a plan run out.

### First run: safety checks

- **Dry run first**: run the loop with the robot not executing commands (or in a safe mode) and log the outputs. On
  the recordings the first slot lies 2–14 mm from the current flange position, one plan moves the flange by 1–9 cm
  in total, and consecutive slots are at most ~13 mm apart (8 decisions of the self-test file). Much larger values
  mean a convention problem (frame, units, rotation convention, image channels).
- Reduced speed, workspace limits and the emergency stop at hand for the first trials.
- Place the coin and the piggy bank as in the demonstrations: the policy saw 91 demonstrations of one setup.

## 5. What to record and send back

Per trial: success (coin in the slot), and if not, the failure (missed coin, dropped it, wrong place at the slot,
pushed the piggy bank, stopped or hesitated, collision), the coin and piggy-bank positions, the time to finish.
Per decision, if you can: `slow_ns`, `latency_ms`, `touch_valid`, `commands`. For a few trials, saving the inputs
(both frames, the touch samples, the arm pose) lets us replay them offline and see what the model saw.

## 6. What to expect

**Offline accuracy** on the 10 held-out demonstrations (mean distance between the planned and the operator's
motion over the 1.6 s plan; one sample per decision, as on the robot; lower = better):

| model | position | wrist rotation | fingers |
|---|---|---|---|
| starting model, no fine-tuning | 30.8 mm | 5.4° | 9.2° |
| **this checkpoint** (60 epochs) | **17.9 mm** | **3.7°** | **3.6°** |

- **Touch is barely used.** Switching the touch input off changes the offline error by 0.02 mm. Expect behaviour
  driven by vision; touch still enters every decision.
- **It fits the demonstrations closely.** Its plans vary little between samples (~3 mm, vs ~9 mm before
  fine-tuning). A version trained for 12 epochs instead of 60 scored worse offline (19.3 mm) and is available on
  request if the robot shows over-fitting (the same motion wherever the piggy bank is).
- **One setup, 91 demonstrations**: expect sensitivity to object positions, lighting and camera placement outside
  the recorded range.
- Run one sample at a time (as on the robot), outputs differ by ~0.8 mm on average from a batched run on the same
  GPU (bfloat16 rounding in the vision encoder). This is equally valid, not an error.

## 7. How the checkpoint was made (reference)

- Data: Hugging Face `TAPTIC/insert_coin_piggybank` (revision in `VERSION.txt`), 101 haptic-glove demonstrations;
  91 for training, 10 held out (episodes 8, 9, 20, 41, 61, 69, 71, 83, 95, 97 of that dataset; the self-test uses
  episode 41).
- Starting model: T-Rex mid-trained on the TAPTIC haptic recordings (all tasks, new touch encoder), the
  "insert-game baseline".
- Fine-tuning: T-Rex post-training recipe on this task only. The tactile expert is kept; learning rate 1e-4 decaying
  to 0, no weight decay, batch 128, 60 epochs (11 340 steps, 7.4 h on 2 × H200). Same touch training options as the
  starting model. Action normalization from this task's own data (the starting model's ranges would clip the coin
  pinch's thumb and index rotations), stored in `checkpoint/stats_data.json`.
- Code: the training code is the first commit listed in `VERSION.txt` (identical to the code snapshot of the run);
  later commits add the data tool and this deployment wrapper, without changing the model code.
- The wrapper runs the computation behind the "deployed" rows of our offline evaluation: the action expert runs 6 of
  the 10 flow steps from the images, the tactile expert finishes them with the current touch. On held-out
  recordings it reproduces that evaluation (0.04 mm when run batched like it) and converts to absolute commands
  exactly.

Questions: ask the person who sent you this guide.
