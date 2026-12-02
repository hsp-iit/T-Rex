# Force loop on the robot: code, setup and tuning (3 Dec 2026)

For the robot team. Branch `gcaddeo/taptic-force`. Code: `taptic/force_targets.py` (`ForceLoop`, `ForceLoopConfig`
and the tuning helpers); policy wrapper: `scripts/taptic/deploy/taptic_policy.py`. Design and offline checks:
`docs/TAPTIC_FORCE_TARGETS.md`.

## 1. What the loop does

A force-target policy outputs, besides the usual 16 commands, `force_targets` [16, 5]: the fingertip force |F| it
wants on each finger (thumb, index, middle, ring, little; SDK counts, the length of the x/y/z force vector) at the
same 16 slots (every 100 ms over 1.6 s).

The loop runs on the robot at every XHand read (~76 Hz). For each finger in contact (measured |F| > 2 counts) it
adds a small offset to that finger's closing joints. The offset grows while the finger presses less than the target
and shrinks while it presses more. Out of contact the offset goes back to 0, so the arm and the approach are exactly
the policy's. In control terms it is a damper-only admittance (an integral force loop through the position loop)
around the policy's moving joint reference, with limits on size and speed.

Only models trained with force targets can drive it. Today: `<date>_piggybank_haptic_forcetargets` in
`deliver/robot_models/` (piggybank, haptic demonstrations with the coin always visible; folder written on the night of
2 Dec). The card force model was cancelled while the card task is re-recorded. With the loop off, the same model is a
normal position policy (the force output is ignored).

## 2. Code

```python
import sys, time, numpy as np
sys.path.insert(0, '<repo>'); sys.path.insert(0, '<repo>/scripts/taptic/deploy')
from taptic_policy import TapticPolicy
from taptic.force_targets import ForceLoop, ForceLoopConfig, summarize_log

D = '/path/to/<date>_piggybank_haptic_forcetargets'
pol = TapticPolicy(f'{D}/checkpoint', vqvae=f'{D}/touch_encoder/vq2_v3_k64x2_delta.pt',
                   model_path='Qwen3-VL-2B-Instruct', caption=CAPTION)
cfg = ForceLoopConfig(                       # starting values for the piggybank, section 3
    gain=(0.008, 0.018, 0., 0., 0.),         # rad per (count x s); 0 everywhere = shadow mode
    enabled=(True, True, False, False, False),
    target_cap=(83., 114., 1., 1., 1.),      # the model's training q99 force per finger (its stats file)
    max_offset=np.radians(5.), max_rate=np.radians(20.),
    deadband=1., leak=0., safety_force=250.)
loop = ForceLoop(cfg)

pol.reset(); loop.reset()                    # every trial
# policy thread, at every new decision (as today):
out = pol.act(left_rgb, wrist_rgb, ee_pos, ee_rotvec_gd, slow_ns=S)
loop.set_plan(out)                           # the plan's force targets and slot times
# control thread, at every XHand read (~76 Hz):
pol.add_touch([sample])                      # as today
q_policy = interpolate_slot_commands(out['commands'], now_ns)[6:18]   # what you send today (12 XHand joints)
q_cmd, info = loop.step(now_ns, sample['force'], q_policy)           # force [5, 3] SDK counts
send_xhand(q_cmd)
# after the trial:
loop.save_log(f'trial_{n:02d}.npz'); print(summarize_log(loop.log))
```

- `now_ns`: `time.monotonic_ns()`, the same clock as the wrapper's touch samples and `slot_ns`.
- `q_policy` is whatever the robot sends today for the hand at that instant (the slot command or your interpolation
  of it). The loop only adds offsets to it.
- `set_plan` takes the newest plan; the loop reads F* at the current time from it (linear between slots, held
  past the last one), so re-planning works as for the positions.
- Before the first plan, or with a position-only model, `step` returns `q_policy` unchanged.
- dt comes from consecutive reads and is clipped to 1-50 ms, so a stalled stream does not make the offset jump.
- Every tick is logged (time, F*, |F|, offset, active, at limit, rate-limited, safety). `save_log` writes it to an
  `.npz` with the settings; `summarize_log` gives per finger: mean |F* - F| in contact, mean F* and F, share of
  ticks at the offset limit / rate-limited.

## 3. Settings

| setting | meaning | piggybank start (the force model) | card / glass (reference, no model yet) |
|---|---|---|---|
| `gain` | how fast the offset moves per count of force error (rad per count-second), per finger | thumb 0.008, index 0.018 | same |
| `enabled` | which fingers the loop acts on | thumb, index | thumb, index |
| `target_cap` | upper limit on F* (the model's training q99 per finger, `checkpoint/stats_data.json` force block) | 83, 114, -, -, - | card 47, 99; glass 23, 99, 13, 25, 14 |
| `max_offset` | largest offset per finger | 5° (8-10° if the index lacks authority, section 5) | 5° |
| `max_rate` | fastest offset change (also the return to 0) | 20°/s | 20°/s |
| `deadband` | force error ignored (counts) | 1 | 1 |
| `leak` | offset decay in contact (1/s), against slow drift | 0 | 0 |
| `safety_force` | any finger above: all offsets back to 0 | 250 | card 200, glass 150 |
| `flexion_joints`, `sign` | joints moved per finger, +1 = closes | thumb rota 1-2, index rota 1-2, others link 1-2; **check, section 4 step 0** | same |

Where the starting values come from (training recordings, feedback-on, SDK counts; `eval/force/loop_numbers_pigg-7978`,
`eval/force/loop_numbers-7923`):

| task | finger | share of frames in contact | in contact median / q90 / q99 | contact time per recording |
|---|---|---|---|---|
| **piggybank** | thumb | 30% | 31 / 58 / 163 | 9 s |
| **piggybank** | index | 37% | 38 / 89 / 132 | 11 s |
| **piggybank** | middle, ring, little | 0% | - | 0 s |
| card | thumb | 19% | 6 / 34 / 81 | 5 s |
| card | index | 50% | 13 / 36 / 123 | 16 s |
| card | middle, ring, little | < 1% | - | 0 s |
| glass | thumb | 12% | 9 / 20 / 38 | 1 s |
| glass | index | 22% | 15 / 71 / 119 | 3 s |
| glass | middle, ring, little | 4-5% | 10-17 (median) | 0 s |

- Only thumb and index carry force in all three tasks: enable those two. The other fingers stay on the policy.
- The coin is pinched much harder than the card (median 31-38 vs 6-13 counts), so expect larger force errors in
  absolute counts; the gain is per count, so start with the same gains and let the bench (step 2-3) decide.
- The sensor reads exactly 0 with the hand in the air (all recordings), so a 1-count deadband is enough.
- Without glove feedback the operators pressed harder: card 3-4 times (thumb median 34, index 50), piggybank index 1.8
  times (66 vs 38; thumb 37 vs 31; older no-haptic recordings). The haptic model's targets are gentle by design.
- The force changes fast during contact (p90 65-85 counts/s at 10 Hz): the loop does not chase those transients
  (the policy's own motion does); it corrects the steady pressing level.

Gains. The loop's force error decays like exp(-t / tau) with tau = 1 / (gain x S), S = how many counts the finger
gains per radian of extra closing while pressing on the object. Offline estimates (rough, the fits explained at most a
quarter of the force): thumb ~128, index ~56 counts/rad. The starting gains give tau about 1 s (slow and safe); the
target after tuning is 0.3-0.5 s. Keep tau at least 5 times the time from a touch read to the finger moving.

Offset size. With S as above, 5° changes the force by about ±11 counts (thumb) and ±5 counts (index). If the logs show
the offset at its limit often, raise `max_offset` to 8-10° (section 6).

## 4. Tuning procedure

**Step 0: joints and sign (hand in the air, policy off).** For each enabled finger, add +2° to its `flexion_joints`
by hand (`apply_force_offsets` with one finger's offset = radians(2)). The finger must close. If it opens, set that
finger's `sign` to -1. If other joints move the fingertip into the object better (e.g. the index bend), change
`flexion_joints`.

**Step 1: shadow mode (task trials, gains 0).** Run 3-5 normal trials with `gain=(0,)*5`: commands are exactly the
policy's, and the log records F* against the measured force. `summarize_log` then says how far the policy alone is
from its own targets. If the mean |F* - F| is under ~3 counts on thumb and index, the loop has little to correct on
this task. Send these logs back; they are useful on their own.

**Step 2: stiffness (bench).** Hold the coin in a fixed pinch (or the card / glass), finger in contact, steady force. Step one
finger's offset by +2°, wait ~1 s, read the force before and after:
`S = stiffness_from_step(radians(2), F_before, F_after)`, then `gain = suggest_gain(S, tau=0.5)`. Repeat 2-3 times
per finger and take the median. Very different values from the offline ones (above) are expected: use the measured one.

**Step 3: closed loop on the bench.** Same grasp, a constant target instead of the policy's:
```python
t0 = time.monotonic_ns()
loop.set_plan({'force_targets': np.full((16, 5), 10.), 'slot_ns': t0 + 100_000_000 * np.arange(16)})
```
(F* = 10 counts, held). Starting from a lighter grasp the force should rise to 10 in about 2 tau without ringing.
Then try F* = 5 (the finger should open slightly). If it rings, halve the gain. If it is slow and never at the
offset limit, raise the gain by 1.5x. Check the release: with F* = 0 the offset must go back to 0 at `max_rate`.

**Step 4: task trials, loop on vs off.** Same placements, alternating loop on / loop off (and the base model if time
allows), equal numbers of trials. Record success / failure kind as usual, plus the log of every trial.

## 5. Gain table (simulation)

`simulate_loop` (in `taptic/force_targets.py`): one finger as a spring, the measured force seen through a pure delay
(touch-to-command time plus the hand's response), step from 4 to 10 counts. Read it to pick a safe starting point for
your latency; the bench (step 3) decides.

Step 4 -> 10 counts, offset limit 10°, max rate 40°/s (`jobs/force/force_loop_sim_table.py`, cluster job 7925):

| target tau | thumb gain (S 128) | index gain (S 56) | time to 90%, latency 40 ms / 100 ms | overshoot (counts), 40 / 100 ms |
|---|---|---|---|---|
| 1.0 s (start) | 0.0078 | 0.018 | 2.2 / 2.0 s | 0 / 0 |
| 0.5 s (target) | 0.016 | 0.036 | 1.0 / 0.9 s | 0 / 0 |
| 0.25 s | 0.031 | 0.071 | 0.46 / 0.28 s | 0 / 0.1 |
| 0.1 s (too fast) | 0.078 | 0.18 | 0.11 / 0.08 s | 0.1 / 3.7 (60% of the step) |

- Same times for thumb and index when the gain matches the finger's S: what matters is gain x S.
- At 100 ms latency, tau = 0.1 s overshoots by 60%: keep tau above ~5x the latency.
- **Offset limit:** at 5° the index cannot add 6 counts (56 x 0.087 rad = 4.9 counts); the simulation never reaches
  the target. If shadow mode (step 1) shows the index more than ~5 counts away from F*, use `max_offset` 8-10°.
  The thumb (S ~128) has ±11 counts at 5°.

## 6. Reading the logs

| what `summarize_log` shows | meaning | change |
|---|---|---|
| mean \|F* - F\| large, offset rarely at limit | loop too slow | gain x1.5 |
| force rings / oscillates (visible in `f` over time) | gain too high for the latency | gain /2 |
| `share_at_limit` > 20% | not enough authority | `max_offset` 8-10° (if safe) |
| `share_rate_limited` > 20% outside contact onset | offset speed limit binding | `max_rate` 30-40°/s |
| offset creeps one way with steady small error | sensor bias / integral wind-up | `leak` 0.5-1 /s |
| `safety` true | some finger above `safety_force` | check the grasp; lower the gain |
| loop on worse than off | the targets do not help this task | keep the loop off; send the logs |

## 7. Safety

- The loop never moves the arm; it moves only the enabled fingers' closing joints, by at most `max_offset`, at most
  `max_rate`, and only while that finger is in contact.
- Keep the robot's own hand limits (joint limits, current limits, emergency stop): `safety_force` only takes the
  loop's offsets away; it does not stop the policy.
- Start every new setting at half gain on the bench before task trials.

## 8. What to send back

Per trial: success / failure kind, placement, loop on/off, the settings (saved in the `.npz`), the `.npz` log. Per
finger from step 2: the measured S. This decides whether force targets are worth keeping.
