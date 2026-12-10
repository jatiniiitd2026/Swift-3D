# Independent final test protocol (`tracks/final_test_v1`)

Written 2026-11-26, after the suite was generated and **before any policy was evaluated on it**. The suite
files are read-only. Their SHA-256 hashes are in `tracks/final_test_v1/MANIFEST.json`, and the hash of the
whole suite is in `SUITE_SHA256.txt`:
`0125852c2c5b9d50d18424c27c2e706a75be5a15a69e2e3b64bb2c5af8b2e008`.

## Status of earlier test data
`tracks/test/heldout_7gate_v2.yaml` and `tracks/test/independent_7gate.yaml` were already used to evaluate an
earlier 50M model, so they have been **exposed**. They are not used here and must not be presented as
untouched confirmatory benchmarks. They are still included in the novelty check described below.

## Generation (`generate_test_suite.py`, deterministic)
* Master seed 20261126. Each category draws from its own `SeedSequence.spawn` child, with categories in a fixed
  order. There are 10 tracks per category and 7 gates per track.
* Base (in-distribution) family, matched to the validation and diverse training tracks:
  * angular step of 360/7 ± 8°;
  * radius uniform in 5.8–9.0 m;
  * height uniform in 2.5–5.0 m;
  * gate yaw = CCW tangent + 8–40°;
  * 2.4 × 2.4 m gates.
* Mixed family, matched to `validation/mixed_calibrated`: two non-adjacent gates sit on an inner radius of
  3.8–4.4 m, and the path must have exactly 5 left and 2 right turns.
* CW tracks are fresh draws reflected in x. They are **not** mirrors of the CCW test tracks.
* Acceptance checks:
  * all gates lie inside the world with a 2 m margin;
  * heights are in 0.8–8.5 m;
  * gate centres are pairwise at least 3 m apart;
  * the path-turn pattern is exact;
  * the gate-normal-versus-approach angle is at most 80° for ID tracks, at most 85° for OOD tracks and at most
    100° for `ood_orientation` (the validation sets reach at most about 76°).
* Novelty: each track's max gate-centre distance must be at least 1.0 m from every training, validation and
  earlier test track, and from every accepted test track. The distance is taken at the best cyclic shift and
  traversal order, and is checked under identity, x-mirror and y-mirror. No accepted track has an exact or
  mirrored duplicate. The smallest observed distance is 1.27 m.

Rejected draws were counted and recorded in the manifest. The first generation attempt was discarded before
any evaluation. In that attempt, some mixed tracks had gates whose normals faced more than 100° away from the
approach direction, which is not physically reasonable. The approach-angle limit above was added in response.

## Categories

| split | category | content |
|---|---|---|
| in-distribution | `id_ccw` | unseen CCW courses |
| in-distribution | `id_cw` | unseen CW courses |
| in-distribution | `id_mixed` | unseen mixed courses (5 L + 2 R) |
| in-distribution | `id_mixed_cwdom` | unseen mixed courses (5 R + 2 L) |
| OOD stress | `ood_spacing_tight` | 3.0–5.1 m spacing (5 CCW + 5 CW) |
| OOD stress | `ood_spacing_wide` | 7.9–12.8 m spacing |
| OOD stress | `ood_height` | alternating 1.2–1.8 m and 6.0–7.5 m gates |
| OOD stress | `ood_orientation` | gate yaw offset 45–65° |
| OOD stress | `ood_small_gates` | 1.8 × 1.8 m gates |
| OOD stress | `start_stress_id_*` | ID tracks with a harder spawn (`configs/final_test_start_stress.yaml`): position noise 1.0 m, speed 0–1 m/s, yaw noise 30° |

In-distribution and OOD results are reported separately and are never pooled.

## Evaluation (`run_final_test.py`, `slurm/final_test/final_test_v1.sbatch`)
* Only the single frozen package in `final_model/` is evaluated. Its `SHA256SUMS` and all suite hashes are
  verified before the run starts.
* Seeds are 101, 102 and 103, with 512 episodes per (track, seed). Actions are deterministic, the
  normalizer is frozen, and no gradients are computed.
* The metrics and denominators are the same as in validation (`evalkit/metrics.py`). Uncertainty is a 95%
  bootstrap CI over tracks, because the track is the unit.
* The script records who approved the run, and it refuses to run again once `results/final_test_v1/` exists.
* **No** test result may be used for training, reward tuning, architecture changes, checkpoint selection or
  threshold adjustment. The suite must not be modified after the evaluation.
