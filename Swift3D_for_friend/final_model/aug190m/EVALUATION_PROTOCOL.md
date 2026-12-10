# Final model-selection protocol (pre-registered)

Written: 2026-11-26, **before** any result of the final validation suite (`results/final_validation/`) was
generated. The only validation numbers known at this time are the legacy single-seed results listed in
`reports/FINAL_EVALUATION_PROGRESS.md` §2 (180M/190M/200M on CCW+CW; 180M and 190M-augmented on mixed).
Not yet observed at writing time: 190M CCW-control, 200M CCW-control and 200M augmented on the mixed
tracks, and every policy under the new multi-seed protocol.

This file is frozen once the first final-validation job is submitted. Any later change must be appended
as a dated amendment with its reason, never edited in place.

## Candidates (general-purpose, unwrapped policies)

| id | checkpoint |
|---|---|
| `baseline180m` | `saved_models/swift3d_180m_baseline.pt` |
| `ccw190m` | `checkpoints/swift3d_190m_ccw_control/final.pt` |
| `aug190m` | `checkpoints/swift3d_190m_cw_augmented/final.pt` |
| `ccw200m` | `checkpoints/swift3d_200m_ccw_control/final.pt` |
| `aug200m` | `checkpoints/swift3d_200m_cw_augmented/final.pt` |

Evaluated but **not** selection candidates:
* `noperc180m` (`saved_models/swift3d_180m_no_perception.pt`) is used only for the perception-reward ablation.
* `mirror180m` is the 180M baseline behind the mirrored-inference wrapper. It is a direction-aware method that needs
  the course reflection to be known in advance, so it is reported separately and never competes with the
  unwrapped policies.

## Validation data (only)

| category | tracks |
|---|---|
| CCW | `tracks/validation/additional/validation_new_00..09.yaml` |
| CW | `tracks/validation/mirrored/validation_mirror_00..09.yaml` (x-reflections of the CCW set) |
| Mixed | `tracks/validation/mixed_calibrated/validation_mixed_00..09.yaml` (5 left + 2 right path turns each) |

No file under `tracks/test/` or any future test directory is used in selection.

## Protocol

Every policy is evaluated with the same protocol:
* the canonical simulator settings in `configs/final_eval_base.yaml`;
* 512 episodes per (track, seed);
* evaluation seeds 1, 2 and 3;
* deterministic actions (tanh of the actor mean);
* each checkpoint's own frozen observation normalizer;
* no gradient updates;
* `training=False`, so there is no observation noise and domain randomization is off.

## Primary criterion

The primary score of a policy is

`S = (L_CCW + L_CW + L_Mixed) / 3`

where `L_cat` is the mean over the 10 tracks of the category of the per-track first-lap completion rate. Each
per-track rate is averaged over the 3 seeds, so each category is weighted equally and each track is weighted
equally within its category.

The candidate with the highest `S` is selected, unless the tie rule below applies.

## Tie rule and secondary criteria

If the top candidates are within **1.0 percentage point** of the best `S`, the tie is broken by applying these
criteria in order. Each uses the same category-balanced averaging, and the first one that separates
candidates by a meaningful margin decides.
1. Lower pre-lap crash rate, where the margin is ≥ 1.0 pp.
2. Lower overall crash rate, where the margin is ≥ 1.0 pp.
3. Faster median successful lap time, pooled over completed laps on all validation tracks, where the margin is ≥ 0.1 s.
4. Better consistency across tracks, meaning a lower standard deviation across the 30 tracks of per-track lap completion.

If no criterion separates the tied candidates, the policy with fewer training steps is preferred, because
it is simpler and was trained for less time.

## Reporting obligations

* Report `S` and each `L_cat` with a 95 % percentile-bootstrap CI over tracks (10 000 resamples,
  numpy seed 0). Also report the across-seed SD.
* Report paired per-track differences for the key contrasts. The CI is a bootstrap over tracks, together with
  the count of tracks improved and an exact two-sided sign-test p-value. The key contrasts are:
  * `aug190m − ccw190m` and `aug200m − ccw200m`, which isolate the effect of augmentation at a matched step
    count;
  * `ccw190m − baseline180m`, which isolates the effect of extra training alone.
* The 10 tracks of a category, not its episodes, are the independent units of generalisation.
  Episode counts are never treated as independent course samples.
