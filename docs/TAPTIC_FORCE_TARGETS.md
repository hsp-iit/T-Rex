# Force targets: putting fingertip force into the control loop (design, 1 Dec 2026)

Status: design + offline check only (USER 1 Dec: "write the design and an offline check first, no training").
Offline check: `trex_taptic/jobs/force/force_target_check.py`, job 7666, results in
`trex_taptic/eval/force/check-7666/force_target_check.md`.

## Problem

Today the policy outputs only positions: the arm pose and the 12 XHand joint commands. Touch enters only as an input,
and in our demonstrations the cameras already predict almost everything touch would add. Removing touch changes T1's
error by 0.09 mm out of 26 mm, and fine-tuning on a new task removes even that. Nothing in the output depends on
touch, so imitation has no reason to use it.

With force targets, the policy also outputs the fingertip force each finger should apply over the next 1.6 s. A small
loop on the robot then moves the fingers until the measured fingertip force matches that target. Touch is then in
the loop by construction, whatever the policy learned.

## What the offline check says (feedback-on data, held-out episodes)

1. **Force cannot be set through the joint commands alone.** During contact, how far a finger is commanded past
   its measured angle explains only 4–24% of its fingertip force (R², thumb 0.20, index 0.24, others ≤ 0.08). So
   no fixed stiffness converts a force target into a joint offset. The loop has to use the measured force: an
   integral or PI correction on the measured force, not a precomputed offset.
2. **Future force carries information the joint commands do not.** Over the next 1.5 s, the current force explains
   32–53% of the future force. Adding the recorded future joint commands raises this only to 43–60%; adding the
   real future finger angles, to 49–65%. About 40% of how the force evolves is not in the position outputs. A
   force output has room to add something.
3. **Operators with glove feedback apply different forces.** These are the same operators with feedback on vs off,
   strongest finger in contact, median:

   | task | feedback on | feedback off |
   |---|---|---|
   | insert credit card | 13 | 55 |
   | plastic glass | 12 (peak 17) | 15 (peak 39) |
   | split cups | 12 | 20 |
   | screw light bulb | 35 (peak 206) | 48 (peak 259) |
   | dosing pipette | 39 | 49 |
   | clearing table / fruit | 54 / 64 | 34 / 43 |

   Forces are in SDK units. With feedback, operators press gently where force matters (card: 4× less; glass: peak
   2.3× lower, a fraction of the time in contact) and grip harder for pick-and-place. This is the touch behaviour
   the feedback-on data contains. A position-only policy cannot reproduce it reliably (point 1); a force target
   with a force loop can.

## Design

**Outputs.** The flow model's action gets 5 more dimensions: the fingertip force magnitude per finger, at each of
the 16 chunk steps (21 → 26 action dimensions inside the model, which uses the 6D rotation). The training target is
the recorded fingertip force at those future frames (observation.state 19:34, already in every episode; the ~76 Hz
sidecar could be used instead of the 10 fps state). Normalization follows the existing per-step q01/q99 rule, train
episodes only. Both experts denoise the force dimensions with the joints, so no separate head and no change to the
cascade.

**Robot loop** (deploy wrapper, at the touch rate ~76 Hz, per finger f):
- Follow the policy's joint commands q_f as today while the target force F*_f is below the contact threshold
  (2 units) and the finger is not in contact.
- In contact, add an offset Δq_f to the finger's flexion joints:
  Δq_f ← clip(Δq_f + k_f · (F*_f − F_f) · dt, ±Δmax). Reset when contact ends.
- Gains k_f are set on the robot. Limits: Δmax a few degrees; F* capped at each task's training q99 force; rate
  limit on Δq.
- With the loop off, the policy runs as today. This allows a clean A/B on the robot.

**Code changes.**
- Data: the action representation (`taptic/actions.py` chunk_21d), statistics (`make_stats.py`) and the dataset add
  the 5 force dimensions.
- Model: action_dim 21 → 26. When starting from the pretrained model, the x_embedder input and the final layers
  grow: the 21 old rows are copied and the new rows freshly initialized (contract: new architecture key).
- Evaluation: force prediction error per finger and task, against the check's baselines (persistence R² ≈ 0.3–0.4,
  current force ≈ 0.5, + commands ≈ 0.6). Per-task force level: does the feedback-on model predict
  feedback-on forces (card ≈ 13, not 55)?
- Deploy wrapper: the loop above, plus logging of F*, F and Δq.

**Training.** One midtrain with the T1 recipe plus force outputs (~17 h on 2 H200), then the usual post-train per
robot task. The joints-only metrics must not get worse; the force metrics must beat the baselines above.

**Robot evaluation.** Success, plus applied force vs the operators', on force tasks (card, glass, pipette,
light bulb). Three conditions: loop on, loop off, and today's model. Measure crushing/slips (glass), insertion
success (card) and dose accuracy (pipette).

## Open questions for the robot team
- Does the XHand accept joint commands at ~76 Hz from the deploy loop, with the fingertip force read at the same
  rate? Is there a native force or current mode to use instead of the outer loop?
- Is the touch latency short enough for this loop?
- Which force tasks will the final robot evaluation include?

## Cost and order
About 1–2 days of code (data, stats, model shape, evaluation, deploy loop) with tests. Then one 17 h midtrain and
the post-trains. A robot session is needed to tune gains before any comparison. Best started once a robot test
(touch on vs off, or the colleague's feedback) shows that touch matters on the robot.

## Implementation (1 Dec 2026, branch gcaddeo/taptic-force in worktrees/trex-force; uncommitted)

USER 1 Dec evening: "write the force code". Post-train-level change: a 21-D midtrain checkpoint is grown to 26 dims at
load time, so no new midtrain is needed for the first test. Every part is behind one switch,
`--taptic_force_targets 1` (launcher `TACTILE_FORCE_TARGETS=1`); with 0 (default) the code paths are the original
ones (same chunk, same stats, same contract dict, same launcher command line).

**Data.** `taptic/actions.py`: `force_target_chunk(state, frames)` = |F| (L2 of the SDK x/y/z counts, state 19:34)
per finger at an explicit frame-index array (normally t..t+15, the action chunk's frames; a caller can clamp/pad the
array with its own end rule, e.g. the main thread's end-pad switch), `chunk_26d`. `qwen_vla/taptic_dataset.py`:
`action_chunk` = [16, 26] when on; `validate_config` requires action_dim 26 with the switch and 21 without.

**Stats.** `taptic/data.py fit_stats(..., force_targets=True)` adds `taptic.force` = bounds of the force chunks of
the training anchors, same scheme as the action bounds (per-step q01/q99 [16, 5] clipped, or min/max [5]). `make_stats.py
--force-targets`; with `--action-bounds-from`, the parent's force block is kept when it has one, otherwise the fresh
one is used (`force_bounds_from`). Old stats files load unchanged; a force run refuses a file without the block.
`taptic/force_targets.py normalize_chunk / denormalize_chunk`: dims 0:21 with the action bounds, 21:26 with the force
bounds.

**Model.** `Qwen3VLVLAModel(..., force_targets=5)` with action_dim 26: both experts denoise all 26 dims with the
existing x_embedder / final_layer / final_layer_tactile (no new head). The contract dict gets `force_targets: 5` only
when on. `qwen_vla/contract.py`: loading a force-free checkpoint into a force model GROWS the action-dimension tensors
`x_embedder.mlp.fc1.weight` (columns), `final_layer(.|_tactile).mlp.fc2.weight/bias` (rows) and, when present,
`state_embedder.mlp.fc1.weight`: old entries copied exactly, the 5 new rows/columns ZERO, all listed in the load report
(`force_grown`, kept in training_args `resume_load_report`). Why zero: (a) new input columns zero -> at the start the
force dims do not change the action embedding, so the 21 position dims follow exactly the base model's flow (tested:
identical sampler output on the 21 dims, force dims keep their start noise); (b) new output rows zero -> the force
velocity starts at 0; their gradient is hidden x error, nonzero, so they learn (tested). The usual objection to a zero
head (no gradient to the layers below) does not apply: fc1 below is already trained and keeps getting gradient through
the 21 old rows. Everything else refuses: a force checkpoint into a force-free model, another force width, an
action_dim that does not differ by exactly 5. `modeling_qwen3vl_mot.py` unchanged.

**Training.** `scripts/midtrain.py --taptic_force_targets` (recorded in training_args), `force_target_options()`:
TAPTIC data only, action_dim 26, not with `--freeze_tactile_expert` (the frozen Tactile head would keep its zero force
rows). Loss weighting: the flow losses are means over all 26 dims, so the force dims carry 5/26 of each loss (the old
21 dims 21/26 of their previous weight); the contact weight (`--tactile_force_contact_weight`, slice 9:) now covers
the hand AND the force dims of force-task contact samples, i.e. the force targets count 3x where the force matters;
the event weight covers all dims as before. No separate force weight (open risk below).
Post-train launcher `jobs/force/posttrain_force.sbatch` = jobs/posttrain_touch.sbatch with WT=trex-force,
TACTILE_FORCE_TARGETS=1, required INIT/ROOT/TASK/STATS (STATS must have the force block), vq2_v3 default, quota-safe
defaults (RESUME_STATE_EVERY=0 SAVE_FREQ=60 MAX_CKPTS=1 MAX_RESTARTS=0), ARM frozentac refused.

**Evaluation.** `jobs/force/offline_eval_force.py` (+ `offline_eval_force.sbatch`, TREX_CODE=trex-force): a copy of
jobs/eval/offline_eval.py; identical numbers for position-only checkpoints (hand error restricted to dims 9:21, start
noise of the 21 dims = the original draw, `taptic.force_targets.seeded_noise`). For force checkpoints: per finger mean
|error| and R2 of the force over chunk steps 1..15 vs persistence (current force held), on native and contact samples;
touch use of the force output (zeroed / shuffled touch: change of the error and of the prediction); per recording the
predicted vs recorded contact force level (strongest finger) per task; `force_metrics.json`.

**Deploy.** `scripts/taptic/deploy/taptic_policy.py` (trex-force copy): reads `force_targets` from the checkpoint,
returns `force_targets` [16, 5] (SDK counts, >= 0; None for position-only checkpoints), `delta` stays [16, 21].
Reference loop in `taptic/force_targets.py`: `force_loop_step(offset, F*, F, dt, cfg)` (pure: in contact
offset += k (F* - F) dt, no contact -> back to 0; |offset| <= max_offset; |d offset| <= max_rate dt, also on the way
back; F* capped at target_cap), `apply_force_offsets` (12 joint commands + per-finger offsets on configurable closing
joints, default thumb/index rota 1-2, middle/ring/pinky 1-2: TO CONFIRM by the robot team with the sign), `target_at`
(F* at the current time from the plan's slots).

**Tests.** `tests/taptic/test_force_targets.py`: force extraction and index rules, stats (fresh/parent, unchanged
default), (de)normalization and stats checks, config checks, contract key, 21->26 growth (exact copies, zero rows,
identical 21-dim sampler output), contract refusals, trainer options, launcher switch, force metrics, seeded noise,
the reference loop; real data: the 26-D dataset chunk and one trainer step of a grown model with gradient on the new
rows. GPU smoke prepared, not run: `jobs/force/force_smoke.sbatch` (T3 -> ON glass, 1 H200, 8 micro-steps, checks
the growth line, finite losses, exit 0; output deleted).

**Open risks.** (1) Loss balance: 5 force dims of 26 with the contact weight on them; if the force dims dominate or
starve, add a force weight. (2) The force targets are 10 Hz state forces (the spec's 76 Hz sidecar option is not
used). (3) Slot 0 target = the current force, which the model also gets as input: trivially easy, the eval scores
steps 1..15. (4) The loop's joint mapping/sign and gains are unverified on the robot. (5) The end-pad switch coming in
trex-vq2 must be merged here (force_target_chunk takes the same clamped frame array).

Test record (1 Dec): first full run 7749 = 137 passed, 1 failed (the growth test ran the sampler without bf16 autocast;
fixed in the test: exact fp32 checks per layer + full sampler under autocast with a bf16 tolerance); force tests 7753 =
16 passed (incl. the 2 real-data tests); full suite 7755 = 138 passed, 1 skipped (URDF), 1 deselected (GPU VQ smoke).
The evaluation copy and the deploy wrapper were not run on a GPU yet (no force checkpoint exists).
