# trex-touch: touch modules, dataset variants, jobs and evaluation

Worktree `trex_taptic/worktrees/trex-touch`, branch `trex-touch` (uncommitted changes on `1a16caf`; every training
run archives the changed files in `runs/touch/CODE-<name>-<tag>.tgz`). This page lists every option we added to
make the Tactile expert use touch, what it does, why, how to turn it on, and how it is tested. The running record
of results is the midtrain report (`trex_taptic/REPORT-midtrain-20261120_010751.txt`) and the shareable page
(`trex_taptic/eval/TAPTIC_FINDINGS.html`).

## Principles

- **Modular.** Each module has its own flag (trainer) and environment variable (launcher). They combine freely.
- **Off by default.** With every module at its default, training is bitwise identical to `1a16caf`
  (`test_defaults_are_bitwise_identical_to_tip`).
- **Recorded.** Every value goes into the checkpoint's `training_args.json`; the offline evaluation reads the
  dataset selection and the event definition from there.
- **Policy inputs unchanged.** No module feeds `observation.haptics.*` (the operator's glove) to the policy.
- **Evaluation only on the inputs the robot has.** Event flags and contact flags are training targets/weights,
  never model inputs.

## Training modules

| module | trainer flags (launcher variable) | default | what it does |
|---|---|---|---|
| self-handover | `--tactile_self_handover p` (`TACTILE_SELF_HANDOVER`) | 0 | For a fraction p of samples the Tactile expert's training pair starts at the Action expert's own output x_split and follows the straight path to the demo, as at inference. |
| contact weighting | `--tactile_force_contact_weight w`, `--tactile_force_tasks`, `--force_contact_threshold` (`TACTILE_FORCE_CONTACT_WEIGHT`) | 1 | Hand dims (9:21) of force-task samples with fingertip \|F\| > 2 units at the fast tick count w times in the tactile loss. |
| long force history | `--tactile_history_span_ms`, `--tactile_history_points` (`TACTILE_HISTORY_SPAN_MS`, `TACTILE_HISTORY_POINTS`) | 0, 8 | Each finger's tactile vector token carries N force samples spread over the span (last = current). Changes the input size (tacf6_dim = 3 N). |
| touch-event weighting | `--tactile_event_weight w`, `--tactile_event_types`, `--tactile_event_window_ms PRE POST`, `--tactile_event_tasks`, `--tactile_event_labels`, `--tactile_event_jump_quantile`, `--tactile_event_normalize` (`TACTILE_EVENT_WEIGHT`, `TACTILE_EVENT_TYPES`, `TACTILE_EVENT_WINDOW_MS`, `TACTILE_EVENT_JUMP_QUANTILE`, `TACTILE_EVENT_NORMALIZE`) | 1, grasp_onset resistance, 200 1000, 5 force tasks, insert squeeze unscrew push, 0.97, 1 | Samples with a touch event in the window count w times in the tactile loss on every action dim (arm and fingers). Weights rescaled to mean 1 per batch (normalize = 1). Combines multiplicatively with contact weighting. |
| asynchronous touch | `--tactile_delay_ms D ...` for the fixed-split variant (`TACTILE_ASYNC_DELAYS_MS`; job components `fast20`, `fast40`) | 0 | Each training sample's touch is newer than its image by one of the delays D (uniform), as when the tactile expert re-runs on the cached vision pass between images (T-Rex fast ticks). Targets stay the recorded 10 Hz chunk; chunk steps already elapsed at the touch time are not supervised for the tactile expert (slot mask). `fast20` = 0 50 100 150 ms (vision 5 Hz, touch 20 Hz, T-Rex README rates; the multisplit/ours runs already used these delays); `fast40` = 0 25 50 75 ms (vision 10 Hz, touch 40 Hz). |
| dataset selection | `--taptic_exclude_sources REPO ...` (`TAPTIC_EXCLUDE_SOURCES`) | none | Drops every episode recorded in the listed source repos (see dataset variants). |
| touch encoder from another dataset | `--taptic_vqvae_source_identity HEX` (`TAPTIC_VQVAE_SOURCE_IDENTITY`; passed only when set) | none | Accepts a VQ-VAE (and its force statistics) trained on another dataset, named by >= 12 leading hex chars of that dataset's identity; refused for a wrong name or the dataset's own identity. The overlap check of the encoder's training episodes is skipped, so the two datasets must share no recordings. Used by `DATA=off` with the owner's encoder (trained on v1). The contact-risk statistics (`--risk_stats`, loaded by every offline evaluation for the risk levels and the gated condition) follow the same rule: accepted when fitted on this dataset, on unchanged parent episodes of a derived dataset, on the named dataset, or in a cross-dataset evaluation. |
| context curriculum (trex-vq2 only, 26 Nov) | `--tactile_context_curriculum linear`, `--tactile_context_keep_start g0`, `--tactile_context_ramp_end f`, `--tactile_context_risk_weighted`, `--tactile_context_risk_scale` (`TACTILE_CONTEXT_CURRICULUM`, `..._KEEP_START`, `..._RAMP_END`, `..._RISK_WEIGHTED`; job components `ctx`, `ctxrisk`) | none | Training only (FACTR follow-up): each sample's Tactile expert keeps its whole cached context (VLM prefix, FLARE, wrist, Action-expert handover tokens) with probability g, linear from g0 = 0 to 1 at f = 75% of training; otherwise the context is hidden from its queries through the backbone's padding mask (its own tokens stay visible). Risk-weighted: hide probability (1 − g) clip(r_F / 0.201, 0, 1), samples without valid r_F keep their context; vanilla then gets `--risk_stats` for r_F only. Validation and inference always use the full context. |
| cross-dataset evaluation | `taptic_eval_other_dataset` (dataset config; set by `offline_eval.py --root` on another dataset) | 0 | Evaluation splits only: the model's own normalization and encoder on a dataset it was not trained on; the checks tying stats and encoder to this dataset's training episodes are skipped. Not a trainer flag. |

Why each one (evidence in the report and the page):

- **Self-handover.** The Tactile expert was trained on noisy points of the recorded answer but used on the Action
  expert's guess, so it never learned to correct; it was slightly worse than vision alone in all four models.
- **Contact weighting.** First attempt at focusing the loss on touch. Not selective: about half of the card
  frames are in contact.
- **Long history.** The card cue needs about 1 s of force (probe: 0.25 s explains 1.1 to 1.4%, 1 s 2.3 to 4%).
- **Touch-event weighting** (user 24 Nov). Touch matters in a few moments of each episode and those moments
  vanish in the average loss. Existing models: the tactile expert ties vision at touch events and loses elsewhere.

### Asynchronous touch and the T-Rex paper (user question 25 Nov)

T-Rex (arXiv 2606.17055, Niu, Liu, Wang et al., v2 18 Jun 2026), read 25 Nov:
- Data at 30 Hz, chunk T_a = 16. The slow stream (vision, latent and action experts; action expert tau 1 -> 0.4 in
  6 Euler steps) runs once per action chunk; the fast stream (tactile expert, tau 0.4 -> 0 in 4 steps) re-runs at
  intra-chunk offsets {0, 4, 8, 12} frames on a clone of the cached KV (no vision pass), and each fast tick
  executes the updated chunk: 4 tactile updates per vision update. The README quotes ~5 Hz action / ~20 Hz tactile.
- Training: delay augmentation, delta ~ U{0, 4, 8, 12} frames between the tactile and the visual-language tokens;
  both experts regress the same target; the tactile expert's pair is built from the demonstration (tau_tac =
  tau_split * Beta(1.5, 1)) on the KV of a detached slow pass (no self-handover, our addition).
- Their ablation (Table 2, robot success, 6 tasks after post-training): full 65, w/o async (synchronous tactile
  refinement) 60, w/o tactile 42, MLP force + deformation 58, deformation only 54, MLP force + VQ-VAE force 59.
  Most of the touch benefit is there without asynchrony; asynchrony adds ~5 points.
- Differences from our setting: robot success after per-task post-training vs our offline error against the
  demonstrations; their fingertips give deformation images + 6-axis wrench, ours 3-axis force; 22-DoF hands.

Our runs so far train and evaluate synchronous touch (delay 0), so the measured touch effect (~0.1 mm) is for
that case only.

Probe, 25 Nov (no training): the multisplit run, trained with touch 0/50/100/150 ms newer than the image (T-Rex
style: tactile pairs from the demonstration, no self-handover), evaluated with touch 50 and 100 ms newer (jobs
5805/5806; `eval/event_windows/event_windows_multisplit_delays_from2.md`, errors over steps 2..15). The touch input
changes in 25% of samples (the rest: free hand at zero force or 10 Hz recordings), but the deployed output moves by
~0.1 mm on average and every error measure is unchanged to 0.01 mm (deployed delay 50 / 100 minus delay 0: +0.00
[-0.00, +0.00] mm on native samples; touch effect at touch moments -0.01 mm at every delay). This model does not use
fresher touch; its tactile expert also ignores touch at delay 0, so the probe cannot say whether a tactile expert
that refines the plan (self-handover) would.

The fixed-split variant's contract (`qwen_vla/contract.py`) refuses touch delays unless `--tactile_async_touch 1`
(set by the launcher only when `TACTILE_ASYNC_DELAYS_MS` is not 0), so the baseline cannot drift by accident. `offline_eval.py --delay_ms D` evaluates with touch D ms newer than the image;
`event_window.py --from-step K` averages errors over chunk steps K..15 (steps elapsed at the touch time excluded:
K = 2 covers delays up to 150 ms).

### Touch events (`taptic/touch_events.py`)

One definition for training, evaluation and analysis. From the 10 fps fingertip force (strongest finger):

- `grasp_onset`: crossing 2 units after at least 0.5 s with every finger below it, reaching 5 within 0.3 s.
- `resistance`: while holding (at least 0.5 s of contact), a rise of at least the task threshold within 0.2 s.
  The threshold is the 0.97 quantile of such rises during contact on the task's native TRAINING episodes. Re-triggers
  within 1 s are suppressed.
- `release`: dropping below 2 units after at least 0.5 s of contact.
- `label`: start of a labelled step (insert, squeeze, unscrew, push). The re-collected unscrew has no labels.

A sample at frame t is an event sample when an event lies in [t − 1 s, t + 0.2 s]. Touch can only inform the
actions after the event (operator reaction 0.2 to 0.6 s). The flag is also required to have valid native touch
at the tick and to belong to `--tactile_event_tasks`.

Measured share with the defaults (v1 held-out episodes, `eval/event_windows/event_windows_tight.md`): 11% of the
force-task samples (pipette 9%, card 13%, glass 8%, unscrew 15%, cylinder 4%). Resistance thresholds in units per
0.2 s: pipette 16.3, card 41.9, glass 17.8 (cylinder, unscrew and fruit have no native training episodes in v1, so
only grasp onsets there; the derived dataset gives unscrew a threshold). A first, broader definition (any contact
change, any jump above the 95th percentile, any label change, 2.6 s window) flagged 43 to 69% and is not used.

With w = 5 and 11% event samples, normalized weights are about 3.5 for event samples and 0.7 for the others, so
event samples carry about 38% of the tactile loss of force tasks instead of 11%.

## Restartable training (user request 25 Nov, after C1 crashed at 8.7 of 15 h)

Checkpoints hold weights only, so a crash used to mean a restart from scratch. Now:

- **Trainer** (`scripts/midtrain.py`, off by default): `--resume_state_every N` saves the full training state every N
  micro-steps (rounded up to whole optimizer steps) and at each epoch end to `<output_dir>/resume_state`: model and
  optimizer (the DeepSpeed engine with its ZeRO partitions, via `accelerator.save_state`), RNG states, the LR
  scheduler, the step counters and the position in the epoch (`progress.json`). Written to `resume_state.tmp` and
  swapped in, so a crash during a save keeps the previous state (~30 GB per run, one copy). Deleted when the run
  completes. `--resume_from_state auto` continues from it (fresh start if there is none); the saved run must have
  the same world size, batch, accumulation, epochs, steps and seed. The data order per epoch is fixed (seed +
  epoch), and the sampler skips the samples of the interrupted epoch already trained on
  (`EpisodeGroupedSampler.skip_samples`). Launcher: `RESUME_STATE_EVERY`, `RESUME_FROM_STATE` (passed only when set).
- **Job** (`jobs/midtrain_touch.sbatch`): `RESUME_STATE_EVERY=1250` by default (~45 min); runs from a frozen code
  snapshot `<run>/code` taken at the first start (committed tree + uncommitted changes, so a restart uses identical
  code even if the worktree changes); records the run in `jobs/state/run-<job id>.env`; on a training failure it
  requeues itself with `scontrol requeue` (same job id, so the evaluations waiting on it with afterok stay queued;
  `--requeue`, `--open-mode=append`) up to `MAX_RESTARTS=2` times and continues with `RESUME_FROM_STATE=auto`.
  Self-requeue checked on this cluster (cpu test: same id, restart count 1, the afterok dependent ran after).
- Not exact to the bit: data-loader worker RNG (random touch delays) and dropout restart from new states.
- C2 (5492) and the feedback-OFF run (5756) started with the old code: no saved state, no automatic restart.

### Data-loading hang (C1, job 5491)

C1 died at step 14107 of 25150: a data-loader worker on rank 0 froze inside a threaded pyarrow dataset scan
(`taptic/data.py` `frames()`, per-episode filter; py-spy dumps `jobs/diag/pyspy-5491-*.txt`), and rank 1 timed out
in the gradient all-reduce after 10 min. Fix (approved): each process reads the frame rows once, without Arrow's
thread pool, and slices episodes from that table (`Source._frame_rows`); identical rows (test). Applies to jobs
started after 25 Nov 13:00.

## Dataset variants

| preset | root | selection | stats file | content |
|---|---|---|---|---|
| `v1` | `data/taptic_trex_style_midtrain_v1` | none | `docs/taptic_train_stats_trex_q.json` | HF `mfincato/taptic_trex_style_midtrain_v1` @ `31d33a6`; 868 episodes; unscrew = 47 old recordings with 10 Hz synthetic touch. |
| `v1u30` | `data/taptic_trex_style_midtrain_v1_plus_unscrew30` | `--taptic_exclude_sources TAPTIC/unscrew_the_bottle` | `docs/taptic_train_stats_trex_q_v1u30_fresh.json` | v1 with the old unscrew replaced by the 50 re-collected recordings (glove full scale 30, native ~80 Hz touch). 785 training episodes. |
| `v1both` | same derived root | none | `docs/taptic_train_stats_trex_q_v1both_fresh.json` | Both unscrews. 827 training episodes. |
| `off` | `data/nohaptic_trex_style_midtrain_v1` | none | `docs/taptic_train_stats_trex_q_off.json` | Feedback-OFF recordings (HF `NOHAPTIC/nohaptic_trex_style_midtrain_v1` @ `635711a7`), 887 episodes, 798 training; native touch on all 9 tasks; owner's touch encoder via `TAPTIC_VQVAE_SOURCE_IDENTITY=1cb54e3dfd51811f` (v1). Never mixed with ON data (user rule 24 Nov). |

#### Feedback-OFF preset: choices and checks (`jobs/nohaptic/off_prep.py`, `eval/nohaptic/off_prep.md`, jobs 5743/5744)

- **Own action bounds.** Without feedback the operators close the fingers further: the haptic v1 / v1u30 bounds
  would clip 3.8% / 2.8% of all OFF training-chunk values and up to 45-46% of one finger joint (pipette, card,
  split cups); the OFF train bounds clip 1.0%. So `off` uses its own train-only stats (like every dataset).
- **Owner's touch encoder, unchanged** (the run guide forbids retraining it; the robot sensor is the same, so both
  runs differ only in the demonstrations). Caveat: OFF operators squeeze harder, so 27% of OFF contact frames have
  a finger channel above the top of the encoder's force range (ON 16%; card 18% vs 4%, split cups 19% vs 3%,
  pipette 27% vs 12%, unscrew 41%): above it the model sees "at least this hard".
- **Touch moments are more frequent without feedback** (glass 19% vs 9%, split cups 20% vs 11%, clearing 19% vs
  12%; resistance thresholds higher): event weighting spreads over a larger share of OFF samples (normalized to
  mean 1 per batch, so the loss scale is unchanged).
- **Remaining asymmetries:** 19 OFF pipette recordings vs 50; cylinder and fruit have native touch only in OFF (in
  ON they are legacy and excluded from the tactile loss), so OFF supervises the tactile expert on more samples;
  separate sessions/days; subtask labels from a VLM pass (not used by the event types in use).

### The derived dataset (`taptic_trex_style_midtrain_v1_plus_unscrew30`)

Built by `scripts/taptic/append_recordings.py` (job `jobs/data/build_unscrew30.sbatch`, 5484) from v1 plus
HF `TAPTIC/unscrew_the_bottle_fs65` @ `4aa2d9aa` (local copy `data/taptic_unscrew_fs65`). The name says fs65 but
the glove full scale is 30 units (user; matches the fit of the logged glove signal).

- Episodes 0..867: v1, unchanged. Verified: identical frame rows (action, state, glove, subtask labels, timestamps)
  and episode metadata.
- Episodes 868..917: the 50 re-collected unscrew recordings, one episode per recording, caption / primitive /
  object copied from the old unscrew. No primitive labels (`subtask_index` = −1, `subtasks` = []). Val = 5
  recordings (10%, numpy seed 42). Videos copied as new files (not re-encoded), sidecars copied unchanged.
- `meta/derived_from.json`: parent path and identity, unchanged episodes, source repo and revision, validation
  episodes, verification results. `README.md` has an appended section.
- The frozen VQ-VAE was trained on v1 (identity `1cb54e3d`). The loader accepts it on the derived dataset only
  through `derived_from.json`, and only if every episode it was trained on is unchanged (true: it never saw unscrew).
- Stats: the loader requires a stats file fitted on the same content and the same training episodes, so every
  (root, selection) pair has its own file, made by `scripts/taptic/make_stats.py`. Two bound choices exist:
  `_fresh` (bounds refitted) and the plain files (`--action-bounds-from` the v1 file, data change only).
  **Use `_fresh`** (job default `STATS_BOUNDS=fresh`): the new unscrew turns the wrist much more than the old one,
  and the v1 bounds would clip 17 to 41% of its wrist-rotation values (old unscrew 4 to 9%; fresh bounds 6 to 12%).

### Second derived dataset: re-collected insert game (`taptic_trex_style_midtrain_v1_plus_unscrew30_insertgame`, 26 Nov)

USER 26 Nov: the insert-game task was re-recorded with the glove and native touch (HF
`TAPTIC/insert_game_object_cylinder` @af5744cc, 100 recordings, 17,092 frames, touch 76.5 Hz, same sidecar format as
the unscrew re-collection); "substitute the data". Built by `jobs/data/build_insertgame.sbatch` (job 6193) on top of
v1u30: 1,018 episodes (918 + 100, val 10), identity 2da0028a, APPEND_OK (parent rows identical, 13,297 new anchors).
The repo reuses the OLD task's name, so the new episodes carry the source label
`TAPTIC/insert_game_object_cylinder_recollected` (`append_recordings.py --source-label`; a label already in BASE is
now refused, it would also overwrite the old tactile_raw source entry). Appending to a derived BASE keeps v1 as
`parent_identity` / `unchanged_episodes` (`chain_provenance()`; earlier appends in `appended_before`), so the owner's
touch encoder and the v1 risk statistics are accepted with no loader change. Job preset `DATA=v1u30ig` excludes BOTH
old 10 Hz tasks (`TAPTIC/unscrew_the_bottle TAPTIC/insert_game_object_cylinder`): fruit is the only task left without
native touch. Stats `docs/taptic_train_stats_trex_q_v1u30ig_fresh.json` (own bounds, as C2) and `..._v1u30ig.json`
(v1 bounds). Tests `test_chain_provenance_keeps_the_original_export`, `test_chained_derived_dataset_replaces_both_tasks`
(env `TAPTIC_DERIVED2_ROOT`). Run: C2 recipe on v1u30ig (6195, lane h), released by 6196 when build + CPU tests 6194
pass, in the 15:20 slot; evals C2 on the v1u30ig val (6197, cross-dataset) and the new run on both val sets (6198).

### Other data (not used for training)

- `data/nohaptic_trex_style_midtrain_v1`: HF `NOHAPTIC/nohaptic_trex_style_midtrain_v1` @ `635711a7`, the same 9
  tasks recorded by the same operators without glove feedback (after the haptic data). Analysis only; the user
  decided not to mix it with the haptic data (it averages two grip styles). Results: `eval/nohaptic/`.
- `data/taptic_unscrew_fs65`: the raw re-collected unscrew (source of the derived dataset). Glove analysis:
  `eval/unscrew_fs65/`.

## Jobs

`jobs/midtrain_touch.sbatch` (2 x H200, the vanilla final's settings):

```
sbatch -J taptic_lane_a --dependency=singleton --export=ALL,ARM=<components>,DATA=<preset> jobs/midtrain_touch.sbatch
```

- `ARM`: components joined by `+`: `selfhand` (0.5), `contact3`, `hist1s`, `event5`; nothing or `vanilla` = vanilla.
  Aliases: `selfw` = selfhand+contact3 (lane A, job 5298), `hist` = selfhand+contact3+hist1s (lane B, job 5299).
- `DATA`: `v1` (default), `v1u30`, `v1both`, `off`. `STATS_BOUNDS`: `fresh` (default) or `parent` (derived presets).
- `EXTRA_TOUCH="KEY=VAL ..."`: any launcher variable, e.g. `TACTILE_EVENT_WINDOW_MS="200 1500"` or
  `TACTILE_EVENT_TYPES="grasp_onset resistance label"`.
- Output: `runs/touch/<ARM>-<DATA>/run-<tag>`, log `runs/touch/pipeline-<ARM>-<DATA>-<tag>.log`, run info
  (data, selection, stats sha, code state) `RUN_INFO-...txt`, code archive `CODE-...tgz`.

Data tools: `jobs/data/build_unscrew30.sbatch` (derived dataset + stats), `jobs/data/fresh_stats.sbatch`
(fresh-bound stats + the clipping comparison `jobs/data/compare_bounds.py`), `jobs/nohaptic/off_prep.sbatch`
(OFF stats + bound / encoder-range / touch-moment checks).

## Evaluation

- `jobs/eval/offline_eval.py` with `TREX_CODE=<this worktree>`: reads the dataset root, the selection and the event
  definition from the checkpoint's `training_args.json` (old checkpoints: v1, none). Saves a per-sample
  `touch_event` flag in `per_sample.npz`. Defaults otherwise unchanged (`--root` overrides the root).
- Cross-dataset evaluation: `offline_eval.py --root <other dataset> [--exclude_sources ...]` scores a model on a
  dataset it was not trained on (model's own normalization and encoder); `meta.json` records root, selection and
  `other_dataset`. `jobs/offline_eval.sbatch` also takes `CKPT` as a quoted pattern (last match), so an evaluation
  can be queued before the training run's start time (its directory name) is known.
- Touch encoder and touch codes in the evaluation (26 Nov): `offline_eval.py` builds the model with codes on/off as
  trained (`training_args` `use_tactile_vqvae` / `use_tactile_code`, absent = on); with codes off (force-only arm) the
  encoder is not built or loaded and the state dict still loads strictly. `--vqvae` (default `vqvae/latest.pt`, the
  old encoder) supplies the encoder AND the force statistics, and the checkpoint does not record which file it was
  trained with: new-encoder and force-only checkpoints need `--vqvae vqvae/vq2_k64x2_delta.pt` (a wrong encoder
  raises, wrong force statistics would not). Header and `meta.json` record `touch_codes` and the file. GPU check
  `jobs/smoke/eval_codes_check.sbatch` (MODE=regress: old vs new identical on codes-on checkpoints; MODE=forceonly).
- `jobs/eval/event_window.py --code <this worktree>` (`jobs/eval/event_window_ab.sbatch TAG DIRS [ROOT]`): tactile
  expert minus vision alone at event samples vs the rest, per task, plus a run-time gate (tactile expert only if a
  finger touched in the last second); real minus zeroed touch at events vs the rest; with several eval dirs on the
  same samples, each model's deployed output minus the first dir's (paired).
- `jobs/eval/pred_behaviour.py` (`jobs/eval/pred_behaviour.sbatch TAG ROOT DIRS`): contact behaviour in the
  predictions at the first contact of a grasp (thumb/index/middle extra closing over 0.3 s and 1 s, squeeze past
  the measured finger position at 1 s), recorded vs deployed vs vision alone vs zeroed touch, and paired model
  differences on the same inputs. First run (vanilla/A/B on v1 val, `eval/behaviour/pred_behaviour_on_models.md`):
  only 63 contact samples (35 force); in force tasks all models squeeze ~0.17 rad less past contact than the
  operators, touch changes it by ~0.01 rad.
- Probes (`touch_analysis.py`, `window_probe.py`, `task_force_analysis.py`, `glass_check.py`, `insertion_probe.py`).
- Data-only comparisons (no models): `jobs/nohaptic/compare.py`, `onoff_behaviour.py`, `demo_metrics.py`,
  `unscrew_fs65.py`, `glove_curve.py`, `glove_fingers.py`, `force_stability.py` (below).
- Vision stress test (26 Nov, FACTR follow-up step 1): `jobs/eval/vision_stress_eval.py` (`jobs/eval/vision_stress.sbatch`
  `CKPT TAG TREX_CODE [VQVAE] [EXTRA]`; separate script so the queued `offline_eval.py` jobs are untouched; dataset and
  model set up as in `offline_eval.py`, same per-sample noise, so `clean` is paired with it). Inputs `clean`,
  `blur<S>` (Gaussian, sigma S px at the 384 px model width, both cameras), `block_head`, `block_wrist`, `block_all`
  (black frames); both experts see the degraded cameras; per input Action expert alone, Tactile expert with real touch
  and with zeroed touch (r_F missing). Tactile-expert probes on clean input from the same 0.4 snapshot: `noimg` (the
  image-patch keys removed from its cache: 108 head patches in the VLM prefix, 108 wrist patches in the Action-expert
  segment) and `nocache` (no cached context). Removing cache entries equals an infinite attention penalty (RoPE is
  applied before caching); batch 0 checks that a probe removing nothing reproduces the Tactile expert exactly.
  `noimg` removes direct access only: visual information still reaches the Tactile expert through the text, FLARE and
  Action-expert tokens, which attended to the images. Readout `eval/stress/<TAG>-<job>/summary.md`: touch gain
  (zeroed − real) per input, Tactile vs Action alone, cost of the degradation, prediction shift; native / touch events
  / force tasks / other tasks / per task. Default stride 8 (~30 min per checkpoint on one L40S).
- `jobs/nohaptic/force_stability.py` (26 Nov): contact-force stability of the demonstrations ON vs OFF, our explicit
  version of RDP's "stable contact force": per hold (strongest finger > 2 units for >= 1 s, `demo_metrics.py`
  definition), after the first 0.5 s, share of frames within 25% of the hold median; plus force CV, onset overshoot,
  hold force, slips per contact minute; recording-cluster bootstrap and OFF − ON differences. ON = v1 native-touch
  tasks + the FS65 unscrew + the re-collected insert game (the legacy 10 Hz tasks are dropped). Readout
  `eval/nohaptic/force_stability.md`.

## Tests

`tests/taptic/test_touch.py` (13 tests) plus the rest of `tests/taptic`:

```
TAPTIC_ROOT=<v1> TAPTIC_PROCESSOR=<Qwen3-VL-2B-Instruct> TAPTIC_DERIVED_ROOT=<derived> TAPTIC_VQVAE=<vqvae/latest.pt> \
PYTHONPATH=. python -m pytest tests/taptic -q
```

Job: `jobs/smoke/test_touch_cpu.sbatch` (cpu node; `test_vqvae_train_smoke` needs a GPU and is deselected).
Covers: history points and padding; event definitions and window direction; event weight math; defaults bitwise
identical to `1a16caf`; self-handover pair math and gradient routing; contact weighting; history model end to end;
dataset event flag; trainer event weighting (training only, logged unweighted value); derived dataset provenance,
VQ acceptance and stats/selection consistency; derived dataset loading with selection (wrong selection refused).
GPU path check through the real launcher: `jobs/smoke/gpu_check_touch.sbatch` (1 L40S, 12 steps per variant).

## Run ledger

| run | job | ARM | DATA | status |
|---|---|---|---|---|
| vanilla final | 4892 | vanilla | v1 | done (reference) |
| lane A | 5298 | selfhand+contact3 | v1 | done 25 Nov 03:10; eval 5707 (5493 lost to a node failure) |
| lane B | 5299 | selfhand+contact3+hist1s | v1 | done 25 Nov 03:15; eval 5494 (results below) |
| lane C1 | 5491 | selfhand+contact3+event5 | v1 | FAILED 25 Nov 11:54 at step 14107 (data-loader hang); rerun 5866 |
| lane C1 rerun | 5866 | selfhand+contact3+event5 | v1 | done; eval 6187 (5868 lost to a node failure); C1 vs A 6188, C2 vs C1 6189 (results 26 Nov below) |
| lane C2 | 5492 | selfhand+contact3+event5 | v1u30 (fresh stats) | done (exit 127 in the launcher tail after checkpoint-9, see 26 Nov recovery); eval 6115, delays/OFF val 6116 |
| feedback OFF | 5756 | selfhand+contact3+event5 | off | done (same exit 127 after checkpoint-9); eval batch 6117; OFF vs C2 6122-6125 |
| fast20 | 5840 | selfhand+contact3+event5+fast20 | v1u30 | done; eval batch 5854; F20 vs C2 6128, delays 5862 |
| fast40 | 5867 | selfhand+contact3+event5+fast40 | v1u30 | running (ends ~15:20 26 Nov); eval 5869, vision stress 6261 |

C1/C2 use lane A's recipe (no history) so that each comparison changes one thing; the 1 s history (lane B) can be
added once its result is known. Queued evaluations: lane A final 5493, lane B final 5494 (L40S, `--stride 4
--mean_seeds 6`, same as the vanilla final 4964), then the event-window comparison 5495
(`eval/event_windows/event_windows_laneAB.md`). 5493 hit NODE_FAIL (cluster) and 5495 was cancelled with it; rerun as
5707 (lane A eval) and 5709 (vanilla / A / B event windows, after 5707). Lane B vs vanilla alone: 5712
(`eval/event_windows/event_windows_laneB.md`).

Evaluation chain, updated 25 Nov afternoon: batch jobs `jobs/offline_eval_batch.sbatch` (several evaluations of one
checkpoint per job; the gpu-l40s QOS allows 10 submitted jobs per user, shared with PiHand): C2 own 5750, C2 batch
5852 (on the OFF held-out set + delays 25/50/75/100/150), OFF batch 5853, fast20 batch 5854, C1 batch 5868, fast40
batch 5869; comparisons 5856-5863 and 5870-5873 (see jobs/SUBMITTED_20261125.txt). Earlier chain, superseded:
C1 own 5749 -> C2 own 5750 -> C1 on the v1u30 held-out set 5751 -> C2 on the OFF held-out set 5758 -> OFF own 5759
-> OFF on the v1u30 held-out set 5760. Comparisons (cpu): C1 vs A 5752, C2 vs C1 on v1u30 5753; OFF vs C2 touch
moments 5761 (OFF held-out) / 5762 (v1u30 held-out), contact behaviour 5763 / 5764
(`eval/event_windows/event_windows_OFFvsC2_*.md`, `eval/behaviour/pred_behaviour_OFFvsC2_*.md`).
Feedback ON vs OFF is read on numbers inside each model (touch use: real vs zeroed touch at touch moments; tactile
expert vs its own vision expert) and on the same inputs (both models on both held-out sets; contact behaviour).

### Results: lane B (selfhand+contact3+hist1s) vs vanilla, held-out native-touch samples

| measure | vanilla | lane B |
|---|---|---|
| tactile expert − vision alone, pos mm (all native) | +0.21 ± 0.09 (worse) | −0.29 ± 0.20 |
| same, rotation deg | +0.034 ± 0.011 | −0.085 ± 0.022 |
| same at touch moments, pos mm [95% CI] | −0.03 [−0.65, +0.59] | −1.59 [−2.79, −0.47] |
| how far the tactile expert moves the plan (mm) | 4.7 | 12.0 |
| how far zeroing touch moves it (mm) | 0.42 | 1.27 |
| error change from zeroing touch, pos mm | +0.013 | +0.022 ± 0.021 |
| real − zeroed touch at touch moments, pos mm / fingers deg | +0.01 / +0.01 | −0.08 [−0.23, +0.05] / −0.05 [−0.10, −0.00] |
| deployed output (split 0.4) − vanilla's, pos mm | | −0.66 [−1.18, −0.14] |
| same, force tasks only | | −0.38 [−0.99, +0.26] (fingers −0.17 [−0.30, −0.06]) |

### Results: lane A (selfhand+contact3) and lane B against each other (eval 5707, windows 5709 / 5737)

| measure (native held-out) | vanilla | lane A | lane B |
|---|---|---|---|
| vision alone (action expert), pos mm | 26.66 | 26.93 | 26.50 |
| tactile expert − vision alone, pos mm | +0.21 ± 0.09 | −0.39 ± 0.18 | −0.29 ± 0.20 |
| same at touch moments [95% CI] | −0.03 [−0.63, +0.66] | −0.59 [−1.65, +0.53] | −1.59 [−2.66, −0.50] |
| prediction moved by zeroing touch, mm | 0.42 | 0.80 | 1.27 |
| error change from zeroing touch, mm | +0.013 | −0.002 ± 0.022 | +0.022 ± 0.021 |
| real − zeroed touch at touch moments, mm | +0.01 | −0.12 [−0.25, +0.01] | −0.08 [−0.24, +0.05] |
| deployed − vanilla deployed, mm | | −0.33 [−1.08, +0.37] | −0.66 [−1.18, −0.15] |
| same, force tasks | | +0.28 [−0.64, +1.22] | −0.38 [−1.04, +0.21] |

Lane B − lane A deployed: force tasks −0.66 [−1.30, −0.13], at force-task touch moments −1.35 [−2.99, −0.12]
(pipette, glass). That gap is already in the vision-only action expert (26.50 vs 26.93 mm; pipette 13.91 vs 15.52,
glass 23.74 vs 24.82), and the tactile stage adds the same in both lanes. The action expert never sees touch at
inference (the tactile tokens follow its pass in the sequence), so the gap is not use of the history: it is either
run-to-run variation or an indirect training effect through shared weights; one seed per run cannot tell which.
Run-to-run variation of the vision part (~0.4 mm here) is as large as the effects measured, so C1/C2 are judged on
the within-model numbers (tactile expert vs its own action expert; real vs zeroed touch), which cancel it.

Conclusions: self-handover fixes the tactile expert (from +0.2 mm worse to 0.3-0.4 mm better than vision) with or
without history; neither lane makes touch itself matter (real vs zeroed ~0.1 mm). History concentrates the tactile
stage's gain on touch moments (CIs overlap) but adds no touch effect -> C1/C2 keep lane A's recipe.

Reading: the tactile expert now improves on the action expert (self-handover), mostly at touch moments, and the
deployed output beats vanilla on native samples; but real touch versus zeroed touch is still worth only ~0.1 mm
(about 0.5% of the error), so the gain is refinement of the vision plan, not touch. Per task (deployed vs vanilla):
wiping −2.2, card −0.75, split cups −0.6, pipette and glass ~0; legacy-only tasks (old unscrew, fruit, cylinder: no
native touch in val) +0.3..+1.4. Fixed split 0.4 is the deployment setting: the risk gate (0.2/0.6) is +2.6 mm worse
for lane B because training only uses split 0.4. `event_window.py` (25 Nov) adds the cross-model table and the
real-vs-zeroed touch columns (backup `event_window.py.bak-20261125`).

GPU check (`jobs/smoke/gpu_check_touch.sbatch`, jobs 5489/5490): on both v1 and v1u30 the launcher, argument
parsing, dataset construction (event flags, selection, derived dataset) and the forward pass with the weighted
loss ran on the GPU with real data; the 48 GB L40S then ran out of memory at the first backward (full fine-tune
needs the H200), as expected.

### Results 26 Nov: fast20, C1 rerun, feedback OFF (event windows, deployed = model − reference at split 0.4, [95% CI])

- fast20 vs C2 (5854 vs 6115, v1u30 val): force tasks at touch events −1.11 mm [−1.88, −0.10] (better), off-event
  +0.63 [−0.18, +1.41], all native +0.57 [−0.05, +1.31] (tie; dosing pipette off-event +1.96, clearing table +2.19).
  Touch effect at force events +0.02 mm (C2 −0.04). Delays 50/100/150 ms change fast20 by <= 0.01 mm, and C2 by
  <= 0.07 mm: neither model depends on touch freshness, because neither uses touch much.
- C1 rerun vs lane A (6187 vs 5707, v1 val): force events −1.68 mm [−3.63, −0.41], all native −0.04 [−0.54, +0.43]:
  event weighting helps at force events at no cost elsewhere. C2 vs C1 on the v1u30 val −4.71 mm in force tasks (C1
  never saw the re-collected unscrew: a data effect).
- Feedback OFF vs C2 (6117 vs 6116/6115): each model is much better on its own held-out data (OFF val: OFF − C2
  −5.73 mm; v1u30 val: +7.48), so ON and OFF demonstrations differ strongly (grip style). In OFF the Tactile expert is
  not better than its own Action expert (force events +0.39 [−0.33, +1.25], off-event +0.46 [+0.16, +0.84]; C2 −0.79 /
  −0.14); its touch effect at force events is −0.14 mm [−0.22, −0.06], the largest among the vanilla runs but still
  sub-millimetre.

### Result 26 Nov: force stability of the demonstrations ON vs OFF (6263, `eval/nohaptic/force_stability.md`)

Stable share (within 25% of the hold median): grasp + borderline tasks ON 0.67 vs OFF 0.56 (−0.10 [−0.13, −0.07]),
force tasks pooled 0.54 vs 0.54 (tie: card, where OFF grips at 51 vs 14 units, and pipette go the other way; ON
steadier in the re-collected insert game 0.73 vs 0.62 and plastic glass 0.75 vs 0.63). Slips per contact minute
grasp + borderline 6.0 vs 8.6 (+2.6 [+0.8, +4.4]; split cups 5.1 vs 14.0). Same direction as RDP's human-judged
stable contact force (0.58 → 0.87), smaller. Sessions differ (OFF after ON, re-collections later).

### Result 26 Nov: vision stress test, C2 (6258) and VQ2 (6259) (`eval/stress/*/summary.md`)

1619 native samples (58 episodes, stride 8). Touch gain = zeroed − real touch error (positive = touch helps).
Degraded cameras cost +10 to +24 mm and touch recovers <= 1% of it in C2 (both cameras blocked: +0.21 ± 0.09 mm,
fingers +0.18 deg) and ~3% in VQ2 (+0.57 ± 0.09 mm; force tasks +0.76; fingers +0.39 deg): the policy cannot fall back
on touch when vision fails. Probes: without its direct image keys the Tactile expert loses 3.8 mm (VQ2 5.2) and still
ignores touch (+0.07); without any cached context it loses 44.6 mm (far off-distribution) and touch then helps by
10.0 mm / 2.0 deg (VQ2 15.6 mm / 8.0 deg). So touch is informative and decodable but overridden by context, and vision
reaches the Tactile expert mostly through the non-image cached tokens: a step-2 penalty must cover the whole cached
context (or image + FLARE + Action-expert tokens), not the image keys only.

### New encoder only (USER 26 Nov) and step 2

The old encoder (`vqvae/latest.pt`) is no longer a variable: every run and evaluation from 26 Nov uses VQ2
(`vqvae/vq2_k64x2_delta.pt`, worktree trex-vq2, `VQ=vq2`). Cancelled (user-confirmed): ours ON/OFF 6178/6179 (old
encoder, ~4 h in), the old-encoder insert-game run 6195 and every old-encoder evaluation/comparison still queued or
running. Finished old-encoder results stay below, marked as old encoder. Force only (6007) is kept: encoder comparison
VQ2 vs force only (eval 6281, windows 6282, behaviour 6283).

Handover-token probe (6293, VQ2, clean input): Tactile expert with everything but the Action expert's 17 handover tokens
+1.5 mm; with only those tokens +18.3 mm; with nothing +67.9 mm -> it reads mainly the shared context (VLM prefix,
FLARE, wrist tokens), so the curriculum hides the whole cached context. Design note: a soft log(w) attention bias was
written first but edited `qwen_vla/modeling_qwen3vl_mot.py`, which `test_original_loader_contract_unchanged` keeps
byte-identical to the original; replaced by stochastic hiding through the existing padding mask (file restored). GPU
check on the VQ2 checkpoint: nothing hidden = baseline exactly; all hidden = context removed (mean |Δv| 0.007 vs 1.90
for the effect of hiding, bf16 rounding). CPU suite 111 passed (+1 launcher test that needs the patch below).

Chain (`jobs/submit_vq2_chain_20261126.sh`): `jobs/smoke/apply_ctx_launcher.sbatch` 6296 (after 6007 ends: patches
trex-vq2's launcher with `jobs/smoke/patch_launcher_ctx.py`, reruns the suite) -> releases the H200 smoke 6295
(`jobs/smoke/ctx_check.sbatch`: ctxrisk-ig, ours-ig, ours-off, 8 -> 12 save/restore; priority below the wac jobs) ->
`jobs/smoke/release_if.sbatch` 6303 releases the runs (lowest priority, after every wac job):

| run | job | ARM | DATA | variant | eval + stress (`jobs/eval/eval_and_stress.sbatch`) |
|---|---|---|---|---|---|
| insert-game baseline | 6297 | selfhand+contact3+event5 | v1u30ig | vanilla | 6304 |
| curriculum uniform | 6298 | + ctx | v1u30ig | vanilla | 6305 |
| curriculum risk-weighted | 6299 | + ctxrisk | v1u30ig | vanilla | 6306 |
| 2x2: OFF vanilla | 6300 | selfhand+contact3+event5 | off | vanilla | 6307 |
| 2x2: ON risk-gated | 6301 | selfhand+contact3+event5 | v1u30ig | ours | 6308 |
| 2x2: OFF risk-gated | 6302 | selfhand+contact3+event5 | off | ours | 6309 |

Comparisons (event windows / behaviour): curriculum vs baseline 6310/6311, 2x2 ON 6312/6313, 2x2 OFF 6314/6315.
PAUSED 26 Nov evening (USER: leave the cluster to the other sessions once the running jobs end; restart on the
user's word): smoke 6295 and runs 6297-6302 stay held; the patch job, releaser, evaluations and comparisons
(6296, 6303-6315) and the force-only eval chain (6281-6283) were cancelled and are resubmitted by
`jobs/resume_vq2_chain_20261126.sh`. The architecture is chosen on the final tasks (post-train + task success, to be
sent by the user); these midtrain evaluations only gate candidates.
Success criteria fixed before training: touch effect at events grows, accuracy not worse, stress-test touch gain
with degraded cameras grows.

### State of the art follow-up (26 Nov, `Presentation 5.pptx`: FACTR, Cuan et al., RDP, AT-VLA, TacVLA)

FACTR's curriculum (corrupt vision early, linear decay) targets our main finding (the policy barely uses touch).
Chosen adaptation (user accepted): penalise only the Tactile expert's attention to vision (deck option C), including
the wrist-camera patches in the Action-expert segment, scheduled on the attention share kept by vision; A/B (degrade
vision for every expert) rejected, D (tau_split schedule) lowest priority; risk-weighted variant after the uniform one.
FACTR's gains are on unseen objects, so step 1 measures first (vision stress test + force stability, above); step 2
(curriculum option + 2 runs on v1u30ig vs the IG run 6195, H200 after the wac jobs) and step 3 (matched-count ON/OFF
subsets) need a go. Jobs: stress C2 6258, VQ2 6259, OFF 6260, fast40 6261, ours ON 6262, ours OFF (waiter); force
stability 6263.

## Taxel encoder (plan approved 25 Nov, steps 1-3; step 4 = training, needs a go)

Idea (user, 25 Nov): build a fingertip "deformation map" from the XHand taxels (120 per fingertip, 3-axis each) and
encode it with an autoencoder, as T-Rex does with its deformation images (their DeformAE: ResNet-18 stem..layer3,
self-supervised AE, frozen). Steps: 1 layout, 2 autoencoder on training episodes, 3 probe beyond force, 4 training run.
Step 1 DONE (job 5980): candidate layout from the public MuJoCo model github.com/tsingqingyun/xhand1 (vendor-style
T16/T30 coordinate files, copied to trex_taptic/docs_ext/xhand_taxel_layout/ with provenance) matches our data:
Spearman(distance, correlation) -0.17..-0.35 vs null 0.00 +- 0.03; 10 columns around the tip x 12 along the finger.
Official XHand manual: packet = combined force FX/FY/FZ (our SDK force) + 3x120 taxel forces + 20 temperatures; no
layout. Paper: Sharpa Wave fingertips (camera-based); "we record and use the estimated deformation depth and the
6-axis net wrench" (no reconstruction step described, so the map most likely comes from the hand's software).


Step 2 + 3 SUBMITTED 28 Nov (USER: "go ahead with the taxel autoencoder on a free H200"): `jobs/taxel/taxel_ae.py`
(conv autoencoder on the 10 x 12 x 3 fingertip map, column = taxel // 12 around the tip, row = taxel % 12 along the
finger; shared by the five tips + finger embedding; latent 8/16/32; v1u30ig train episodes only, scored on its val
episodes and on the feedback-off val; baselines PCA-d and the map predicted from force alone; ring-finger audit) and
`jobs/taxel/taxel_probe.py` (fine-touch probe with the AE code instead of PCA-8, on the residuals of 6479 / 6480, gain
beyond force tokens + full-rate force history vs a within-task permutation null). Jobs 6789 (H200) -> 6790 (cpu).
Tools only: no change to policy code, datasets or running jobs.

Step 2 RESULT (6789, `taxel_ae/ae-taptic_trex_style_midtrain_v1_plus_unscrew30_insertgame-6789/report.md`): R2 of
the fingertip map on val contact readings, pooled: AE 0.906 / 0.937 / 0.958 at d = 8 / 16 / 32 vs PCA-d 0.733 / 0.837 /
0.911; map predicted from the SDK force (linear + quadratic) 0.211. Feedback-off val (never trained on): AE 0.844 /
0.902 / 0.909, force only 0.104. Contact centroid error (d=16) 0.4-0.7 mm, thumb 2.0 mm. Audit: ring finger 18 taxels
in 86 far lock-step pairs (artefact), middle 3, little 7; scores without them unchanged. The SDK force is not a linear
function of the taxels (map -> force R2 0.43-0.75).

Step 3 RESULT (probe 6790, `eval/taxel/probe-ae-...-6789-6790/taxel_probe.md`; confound check 6806,
`eval/taxel/probe-confound-*-6806`): AE code (d=32) vs PCA-32 vs force on the residuals of 6479 / 6480. Wrist rotation in
force-task contact: AE beyond coarse + fine force +0.024 R2 in both models (null max 0.002 / 0.005), AE alone +0.086 /
+0.090, PCA-32 ~0; position and fingers nothing. Without the ring finger +0.021 (not the artefact); per task only
unscrew (+0.049 beyond force, null 0.003), from the index and middle tips. Step 4 needs a go.

## Touch encoder v2 (Marta, 25 Nov) and the VQ switch

Marta's finding: the touch encoder used so far (vqvae/latest.pt, 2026-11-19: one code per finger, whole-window
target) adds nothing: rebuilding the last ~0.2 s of force it does worse than holding the current reading constant
(skill -0.19 light / -0.18 firm contact on 53 validation episodes). New encoder (her commit cdbbad4 on top of
81f9936, checkpoint vqvae/vq2_k64x2_delta.pt, sha256 7b5b4a9e92e88b0b): the decoder rebuilds the change within the
window (x - x_last; the level is already a force token) and each finger gets 2 residual codes (64 + 64), summed
into one token, so the policy still gets 5 code tokens; skill 0.76 light / 0.82 firm. Same dataset identity
(1cb54e3d), same 512/53 episodes and same force normalization as the old one, so the force tokens are unchanged.
Her code: worktree trex_taptic/worktrees/trex-vq2 (branch trex-vq2); 105 CPU tests pass with both checkpoints
(5990-5992). Old checkpoints load unchanged by design (missing fields = old model); unexpected VQ keys now raise.
Job switch: VQ=v1 (default; latest.pt + worktree trex-touch) | VQ=vq2 (vq2 checkpoint + worktree trex-vq2; run
name gets -vq2). Never overwrite vqvae/latest.pt (queued runs load it at start).
Run (USER 25 Nov: before fast20 on lane B): C2 recipe, encoder swapped. Chain: resume check 5897 -> vq2 smoke 5994
(resume check on trex-vq2 + vq2) -> releaser 5996 (both pass: release vq2 run 5995; vq2 smoke fails: release fast20
5840 instead) -> 5997 releases fast20 once 5995 starts. Eval 5998 (C2 settings: --stride 4 --mean_seeds 6),
comparison with C2: windows 5999, behaviour 6000.
USER 25 Nov ~17:00: PiHand stopped, use all GPUs (4 H200 jobs + 2 L40S). Smokes 5897/5994 started at once; vq2 run
5995 -> taptic_lane_c, C1 rerun 5866 -> taptic_lane_d (both released by 6002 when the resume check passes); fast20
lane B after C2, fast40 lane A after OFF; L40S second lane taptic_lane_l40b (5852, 5998, 5869).
Third arm, force only (Marta's page; USER 25 Nov: next free slot): launcher TACTILE_CODES=0 (trex-vq2 worktree,
uncommitted; --use_tactile_vqvae 0, the checkpoint still gives the force statistics; unset = identical arguments,
tests test_launcher_force_only_switches_codes_off / test_force_only_config_is_valid_for_taptic), job option VQ=none
(run name -forceonly). Chain: CPU tests 6005 -> GPU test 6006 -> releaser 6012 (pass and encoder not loaded) ->
run 6007 (taptic_lane_e; starts when vq2 5995 or C1 rerun 5866 ends) -> eval 6009 -> 3-arm comparison
(C2 old codes / VQ2 new codes / force only): windows 6010, behaviour 6011.
GPU resume checks 5897 (trex-touch) / 5994 (trex-vq2) FAILED at the resume step: torch >= 2.6 loads with
weights_only by default and refused DeepSpeed's optimizer partitions (a DeepSpeed loss-scaler object; the CPU
roundtrip test has no DeepSpeed). Fix in load_resume_state (both worktrees): TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 only
for the duration of its loads (accelerate's own RNG load stays weights_only with its allow-list); test
test_resume_load_allows_deepspeed_objects_only_during_the_load. 5994 phase 1 also exited 127 because its launcher
was edited while it ran (bash reads scripts incrementally): never edit a worktree a job executes live. The
"Device or resource busy .nfs..." tracebacks at exit are Python's multiprocessing temp-dir cleanup on NFS (harmless).
Reruns PASSED: CPU 6013 (101) / 6014 (108); GPU 6015 (trex-touch), 6016 (trex-vq2 + new encoder), 6006 (force
only, encoder not loaded): saved at steps 4 and 8, restored at 8, continued to 12. A saved state is ~51 GB.
Started 17:08: vq2 run 5995 (lane C) and C1 rerun 5866 (lane D); fast20 5840 released (lane B, after C2); fast40
5867 released (lane A, after OFF); force-only 6007 released (lane E, after 5995 or 5866).

26 Nov: C2 5492 and OFF 5756 trained to the end (checkpoint-9 saved) but exited 127 in the launcher tail (they read
this worktree's launcher live; it was edited at 12:24), so their afterok evaluations were cancelled; resubmitted
(jobs/SUBMITTED_20261125.txt, RECOVERY). A pending lower-id job with the same name blocks `singleton` (Slurm 24.11):
the L40S lanes are now explicit `afterany` chains. VQ2 eval 5998 failed (old encoder file, see Evaluation) -> 6131.
Force-only eval 6134 held until the evaluation codes fix passes its GPU check (6139 regress, 6140 force only).

### Result: new encoder (VQ2) vs C2, 26 Nov (eval 6131 vs 6115; event windows 6132, behaviour 6133)

The new encoder makes the model use touch more, accuracy ties. Touch effect (real minus zeroed touch, negative =
helps) at touch events, position: all native -0.27 mm [-0.49, -0.04] vs C2 -0.01; unscrew -0.68 [-0.88, -0.45] vs
-0.23. Deployed VQ2 minus C2 (paired): force tasks +0.02 mm [-0.61, +0.59]; all native +0.40 [-0.10, +0.91]
(slightly worse away from events); better at dosing-pipette events (-1.13 mm) and plastic-glass finger closing
(-0.67 deg). Contact behaviour: +0.08 rad more squeeze 1 s after contact in force tasks [+0.01, +0.17] (half of the
under-squeeze vs operators), but vision alone moved too and the touch effect on it is ~0, so it is a training
difference, not the touch input (no seed repeat to separate it from run noise). Reports:
`eval/event_windows/event_windows_VQ2vsC2.md`, `eval/behaviour/pred_behaviour_VQ2vsC2.md`.

## Step 2 result: context curriculum, three arms (29 Nov)

Insert-game baseline IGV 6479, risk-weighted CCR 6480, uniform CCU 6481 (native val, tau0.4): 26.26 / 25.78 / 25.62 mm;
paired vs IGV CCR -0.49 [-1.02, +0.10], CCU -0.64 [-1.20, -0.12]. Touch zeroed cost 0.19 / 0.03 / 0.05 mm. Stress:
no vision pass (nocache) +43.4 / +6.4 / +5.3 mm, no images +3.9 / +6.9 / +1.3, all cameras blocked touch gain
0.17 / 0.20 / 0.46 mm. Grip after contact unchanged. Conclusion: robust tactile expert, no added touch use.

## Post-train for a robot test (28 Nov, USER)

Task TAPTIC/insert_coin_piggybank (new task). Base: insert-game baseline (vanilla, VQ2, checkpoint-9-24000 of 6297).
T-Rex post-train recipe on our loader: `jobs/posttrain_touch.sbatch` runs scripts/midtrain_taptic_ours.sh with
RESUME_SOURCE=midtrain (tactile expert kept), the task only (TAPTIC_EXCLUDE_SOURCES = every other source, from
`meta/derived_from.json` select.only_this_task), LR 1e-4 cosine to 0, WEIGHT_DECAY=0, the base's touch components, the
task added to TACTILE_FORCE_TASKS / TACTILE_EVENT_TASKS. Data: `jobs/data/build_piggybank.sbatch` = v1u30ig + the
recordings appended with `append_recordings.py --new-task` (caption = the recording's instruction; provenance still
names v1, so the touch encoder is accepted); stats `taptic_train_stats_trex_q_piggybank.json` (base model's action
bounds) and `_fresh` (task's own); rule: base bounds unless they clip > ~1% of the task's action values. Deployment:
the user's own code; reference engine `taptic/ours_policy.py` (GateConfig mode fixed, split 0.4) + `reconstruct_chunk`.
Run 28 Nov: data 6799/6800 (101 recordings, 91 train / 10 val, 16437 samples, glove 99%); base bounds clip thumb/index
rotation ~37% -> task's own bounds (`_fresh`). First try 6801 failed on the touch-encoder episode check (task-only
selection excludes the encoder's training episodes) -> `jobs/posttrain_touch.sbatch` names the encoder source
(TAPTIC_VQVAE_SOURCE_IDENTITY) after asserting no overlap; rerun 6807 (60 epochs, ~7 min each), eval 6808; zero-shot
base on the held-out recordings 6802: 30.8 mm / 5.4 deg / 9.2 deg. Deployment wrapper `jobs/deploy/taptic_policy.py`
(TapticPolicy; = offline_eval tau0.4 incl. FLARE queries; README `jobs/deploy/README_PIGGYBANK.md`); replay
(`jobs/deploy/replay_check.sbatch`): absolute conversion exact, touch validity identical, batch-16 vs eval 0.05 mm,
batch 1 1.4 mm (bf16 vision-encoder batch numerics).
Result 29 Nov (6807 60 epochs, eval 6808): held-out tau0.4 17.9 mm / 3.7 deg / 3.6 deg (zero-shot 30.8 / 5.4 / 9.2);
action_only 17.5 mm; touch zeroed -0.02 mm (no touch use). Val flow loss min 0.128 at epoch ~10, 0.31 at epoch 58
(train 0.007): memorization. Checks: evals of ckpt epochs 50/55 (6942/6943), replay on the post-trained ckpt (6944);
second candidate: 12-epoch post-train 6945 (save every 2 epochs) + eval 6946. Checks done: epochs 50/55 = 17.9 mm
(= epoch 60); replay 6944 on the post-trained ckpt: batch-16 vs eval 0.04 mm, batch-1 0.8 mm, conversion exact,
touch validity 100%, caption auto-read, 0.26 s/decision. README filled.
12-epoch candidate (6945/6946): 19.3 mm vs 17.9 (paired +1.4 +- 0.3, 9/10 episodes worse), rot +0.2 deg, fingers =;
sampling spread 5.9 vs 3.0 mm; touch off +0.12 mm. Decision: 60-epoch primary, 12-epoch fallback.
Delivery 29 Nov: branch gcaddeo/taptic-piggybank (worktrees/trex-vq2; 7d82423 training code, 68bcad8 data tool,
6204762 deploy wrapper `scripts/taptic/deploy/taptic_policy.py` + self-test + guide `docs/TAPTIC_PIGGYBANK_ROBOT_TEST.md`);
bundle deliver/taptic_piggybank_20261129 (self-test PASS on L40S, H200 1.0 mm, fresh environment).
6a6c5ba: deploy/taptic_piggybank_20261129/ in the repository = the bundle without model.pt (sent separately, git-ignored).

1 Dec disk space (USER go): two guarded deletions (`jobs/storage/delete_trex.sbatch`, lists in `jobs/storage/lists/`) freed 644.9 G: old experiments, in-between checkpoints and caches (job 7508, 613.7 G) and the piggybank-from-T1/T2 epoch-50/55 checkpoints (job 7642, 31.2 G). T-Rex now 161 G; kept: T1 (epochs 6/8/10), T2, T3, T4, IGV, the five post-trains (incl. the 12-epoch piggybank fallback), the delivery bundle + archive, data, pretrain init.

30 Nov RESULT piggybank post-trains from the final bases: from T1 17.03 mm, from T2 16.92 mm vs Saturday's delivered model (from IGV) 17.88 mm on the same 10 held-out recordings (paired: -0.85 [-1.54,-0.26] / -0.96 [-1.44,-0.49]; T1 = T2). The final bases start worse zero-shot (36.2 vs 30.8 mm) but end ~5% better. Touch use ~0 in all three. Eval trap: a model whose touch encoder is named v3 needs `--risk_stats risk_stats_v3.json` (the default v1 file is refused).

30 Nov (USER): post-train on `TAPTIC/grasp_plastic_glasses` (haptic-glove recordings) from **T1** (the ON base; the no-haptic T4 is never mixed with haptic data). Data = ON v3 unchanged + the recordings as the new task `grasp_plastic_glasses` (caption = the recording's own instruction), built by `jobs/data/build_glasses.sbatch` with gates: no recording identical to an ON v3 episode (`jobs/data/recording_overlap_check.py`), touch present (glove valid >= 90%, ~76 Hz). Same recipe as the piggybank post-trains (60 epochs, T1 bounds vs fresh stats by the >1% clipping rule, encoder vq2_v3); the build submits the post-train and both evaluations only if every gate passes (download 7417 / build 7418 cancelled while waiting for a CPU slot; rerun on L40S: download 7423, build 7424). Result: 100 recordings (12 s median), caption "Gently grasp the plastic glass and move it to the target spot.", no overlap with ON v3, glove valid 99.5%; T1 bounds clip 1.26% vs fresh 1.40% -> T1 bounds kept. Post-train 7425 (60 epochs, checkpoint-59-4320 = 38% of the piggybank's 11340 steps), zero-shot eval 7426, post-trained eval 7427. RESULT (held-out 10 recordings): 42.6 -> 22.6 mm (-47%; piggybank from IGV -42%). Touch use 0.68 mm before -> 0.09 mm after: as with the piggybank, post-training on ~90 demos removes the touch use the base had.

30 Nov (USER): piggybank post-trains from the final bases T1 (7396) and T2 (7399), same recipe, `VQVAE_CKPT=vq2_v3`
(the launcher's encoder is now overridable), T2 without its curriculum; evals zero-shot 7397 / 7400, post-trained
7398 / 7401 (`eval/offline/{T1,T2}_zeroshot_piggybank-*`, `PT_piggybank_from{T1,T2}_final-*`).

## Final datasets and final trainings (29 Nov, USER)

Final midtrain data: HF `mfincato/taptic_trex_style_midtrain_v1` v3 (25bb075, feedback on, 993 episodes, real touch on
all 10 tasks: fruit / cylinder / unscrew re-recorded, new `screw_light_bulb`) and `NOHAPTIC/nohaptic_trex_style_midtrain_v1`
v2 (37416e2, feedback off, 931). Local copies `data/taptic_trex_style_midtrain_v1-hfv3`, `data/nohaptic_trex_style_midtrain_v1-hfv2`
(all earlier runs used the older versions). Launcher presets (`jobs/midtrain_touch.sbatch`): `DATA=v3` (all on),
`v3m` / `off2m` (equal-count training subsets, step C; `jobs/final/make_matched_subsets.py`: whole recordings of the
larger side dropped per task, seed 42, held-out untouched, derived datasets keep parent episode indices), `VQ=vq2v3`
(Marta's VQ2 settings retrained on v3, `jobs/final/train_vq2_v3.sbatch`, gated by `jobs/final/vq_skill.py`). Force /
event task lists = 5 force tasks + `screw_light_bulb`, names checked by `jobs/final/final_dataset_check.py` (on: unscrew
is `unscrew_the_bottle_fs65`). Runs: T1 base (C2 recipe) 7025, T2 + context curriculum 7026, T3 on-matched 7027, T4
off-matched 7028; smoke 7024, gated releaser 7029.

RESULTS (30 Nov; evals 7044-7049, paired comparison `jobs/final/paired_final.py` job 7358 ->
`eval/final/paired_final-7358.json`; split 0.4, final ON held-out set unless noted, 95% episode bootstrap):
T1 26.09 mm, touch use (zeroed - real) +0.09 [+0.04, +0.15]. T2 - T1 = -0.17 [-0.71, +0.43] (tie); without the
vision context 30.4 vs 71.0 mm; all cameras blocked 48.1 vs 49.5; touch use 0.13 vs 0.09. Step C: own held-out set
wins both ways, ON val T4 - T3 = +7.05 [+4.55, +9.90], OFF val T3 - T4 = +6.12 [+4.45, +7.85]; fingers +4.9 / +5.1 deg;
gap as large on plain grasps as on force tasks -> feedback effect not separable offline (robot test). Touch use T3
0.16 vs T4 0.12 (at touch moments 0.23 vs 0.12, overlapping). T3 - T1 = +0.55 [-0.24, +1.59], pipette +6.2 (fewer
pipette demos). NOTE: `jobs/eval/event_window.py` and the stress test keep the old 5 force-task names (their force
rows = 4 of the 6 final force tasks); `paired_final.py` has all 6.

## Changelog

- 28 Nov (USER: post-train on the piggybank task): `append_recordings.py --new-task` (+ test), launcher
  RESUME_SOURCE / WEIGHT_DECAY / SAVE_FREQ / TACTILE_FORCE_TASKS / TACTILE_EVENT_TASKS (+ test), `jobs/posttrain_touch.sbatch`,
  `jobs/data/build_piggybank.sbatch`, `jobs/data/piggybank_check.py`; taxel tools `jobs/taxel/taxel_ae.py`, `taxel_probe.py`.
- 26 Nov evening (user: probe + step 2, new encoder only): context curriculum in trex-vq2 (`qwen_vla/modeling_vla.py`
  `hide_context`, `scripts/midtrain.py` options/schedule/logs/record, tests, launcher patch after 6007), job components
  `ctx`/`ctxrisk`, `jobs/eval/eval_and_stress.sbatch`, `jobs/smoke/{ctx_check,apply_ctx_launcher,release_if}.sbatch`,
  `vision_stress_eval.py` probes `plan`/`noplan` + `--check_context_weight`. Lesson: `sbatch --export` splits values on
  commas (a probe list lost three probes); pass such values through the environment with `--export=ALL`.
- 26 Nov afternoon (user: state of the art in Presentation 5.pptx, then "start step 1"): `jobs/eval/vision_stress_eval.py`
  + `vision_stress.sbatch` (smoke 6257 passed, probe identity exact), `jobs/nohaptic/force_stability.py` + `.sbatch`.
  No change to training code, `offline_eval.py` or the datasets.
- 24 Nov: self-handover, contact weighting, long history (lanes A/B).
- 24 Nov evening: touch-event weighting, `taptic/touch_events.py`, dataset selection by source repo, derived
  datasets (`append_recordings.py`, `make_stats.py`, `derived_from.json`), modular job presets, offline eval reads
  the selection from the checkpoint and saves event flags, event-window tool on the shared definition.
- 25 Nov afternoon (user: save what is needed to restart trainings): restartable training (trainer + job self-requeue
  + code snapshot), frame-table hang fix, batch evaluation jobs. Tests: 23 touch, full suite 100 passed (5886/5887);
  snapshot identical to the worktree (5890); GPU save-and-resume check 5897 on 1 H200 after C2 (the L40S runs out
  of memory at batch 1); fast20 is released only if it passes, otherwise the C1 rerun and fast40 are held too.
- 25 Nov midday (user: test 40 Hz touch / 10 Hz vision and T-Rex's 20 Hz / 5 Hz; read the paper): launcher
  `TACTILE_ASYNC_DELAYS_MS` for the fixed-split variant, job components `fast20` / `fast40`, `event_window.py
  --from-step`, `event_window_ab.sbatch EW_ARGS`; tests for both; probe of the multisplit model (trained with
  0/50/100/150 ms) evaluated at 50 / 100 ms (jobs 5805/5806, windows 5807/5816): no use of fresher touch.
  Contract opt-in `--tactile_async_touch` (the test suite caught the vanilla contract refusing delays).
  Tests: 19 touch, full suite 96 passed (5831/5832).
- 25 Nov afternoon (user: train on feedback-OFF data paired with C2): `--taptic_vqvae_source_identity`,
  `taptic_eval_other_dataset` + `offline_eval.py --exclude_sources`, `DATA=off`, OFF stats, `pred_behaviour.py`,
  CKPT patterns in `offline_eval.sbatch`; launcher passes the encoder flag only when set (the full suite caught an
  empty argument lost on the way to the parser). Tests: 16 touch tests, full suite 93 passed (jobs 5746, 5755).
  GPU smoke test of the cross-dataset evaluation (5768) failed on the contact-risk statistics (tied to v1; would
  also have stopped C2's own evaluation on the derived dataset) -> risk statistics follow the encoder rule;
  17 touch tests (5770), smoke rerun 5778, full suite 5779.
- 25 Nov: lane B results; event-window tool adds deployed-output-vs-reference and real-vs-zeroed-touch columns;
  `jobs/eval/event_window_ab.sbatch` takes `TAG` and `DIRS`; lane A results and lane B vs lane A.

RESTARTED 27 Nov ~01:20 (USER: 2 H200 + 1 L40S at a time, leave the rest free). jobs/resume_vq2_chain_20261126.sh
now chains the runs in two H200 lanes (A: IG baseline -> curriculum uniform -> OFF vanilla; B: curriculum
risk-weighted -> ours ON -> ours OFF) and all evals on one L40S. offline_eval.py: codes-off checkpoints (vqvae_config
null) use the training defaults window 16 / codebook 64; codes-on checkpoints unchanged.

27 Nov results/decisions: force only vs VQ2 = accuracy tie, but only the VQ2 model uses touch (touch-moment effect
-0.27 mm vs -0.02) -> the code tokens are what make the tactile expert listen. Smoke 6295: risk-gated config hung in a
threaded parquet read (anchor risk; trex-vq2 taptic/data.py clocks()/tactile() still use Arrow's thread pool, frames()
was fixed 25 Nov). Vanilla runs first; risk-gated runs held pending the user's OK for use_threads=False there.
USER OK ("fix it"): use_threads=False applied in clocks()/tactile() (same data); check 6535 passed (112 tests,
identical data, two-process read of every episode without a stall). Re-smoke 6541 of the risk-gated configs runs in
lane A after 6297; releaser 6542 frees the two risk-gated runs only if it passes.
27 Nov ~09:00 USER: all available H200 + one L40S -> up to 4 H200 jobs (per-user QOS): smoke 6541 + uniform curriculum
6298 started at once, feedback-off vanilla 6300 next, risk-gated 6301/6302 after round 1 (~Fri 18:00) if the smoke passes.
Smoke 6541 PASSED 09:26 (start + resume for both risk-gated configs, risk table built 4x without a freeze): 6301/6302
released, queued behind the 4-job limit.
27 Nov 10:39 USER needs 2 H200: 6300 (feedback-off vanilla) paused after its epoch-1 state save (requeue-hold, resumes
from step 1959 on release); 6301/6302 follow 6299/6297 one-for-one (<= 3 of our H200 jobs) until the user says resume.
10:42 USER: also free a slot for fpr2_1 -> 6298 (uniform curriculum) paused after its epoch-1 save (step 2400). Ours = 2 H200
jobs until resume; extra cpu comparison risk-weighted curriculum vs baseline (6566/6567) after their evals.
17:09 USER: up to 3 H200 -> 6300 resumed from its saved state (step 1959); 6298 still paused.
28 Nov: all runs done except 6298 (resumed 10:43, USER "all the gpus"); eval chain un-blocked (2 L40S).
STEP 2 RESULT (risk-weighted curriculum vs insert-game baseline): accuracy tie (-0.5 mm [-1.0, +0.1]); touch use not
increased (touch-moment effect -0.06 vs -0.19 mm); the tactile expert works without its context (nocache 32 vs 70 mm)
and is 4 mm better with all cameras blocked (47.7 vs 51.7), but touch gives only ~0.2-0.4 mm of that (state does the
rest). Mechanism works, touch use unchanged.
2x2 RESULT: risk-gated vs vanilla, feedback on = tie (-0.4 mm [-1.0, +0.0]), touch use about the same; feedback off
= tie/slightly worse (+0.3 mm [-0.1, +0.7]) and ignores touch (0.00 vs 0.16 mm). No clear gain (as with the old
encoder). Hardware check: L40S vs H200 evals agree within 0.003 mm on average -> evals may use H200.
