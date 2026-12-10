# Swift3D: final evaluation progress

Last updated: 2026-11-26. This is a simulation-only project; nothing here shows readiness for a physical drone.

## 1. Status

| phase | status |
|---|---|
| A: audit | **done**; no core-file bug requiring a change (details in §3) |
| B: final validation comparison | **done**; jobs 6029–6036, all COMPLETED with exit code 0 and empty error logs |
| C: evaluation framework | **done**: `evalkit/`, `run_validation_suite.py`, `analyze_validation.py` |
| D: model selection and freeze | **done**; the pre-registered rule selected `aug190m`, frozen in `final_model/aug190m/` |
| E: independent test suite | **prepared, NOT run.** It waits for your approval. |
| F: robustness | **plan only** (`reports/ROBUSTNESS_TEST_PLAN.md`); nothing implemented or run |

No training was run. No core simulator or training file was modified, and no checkpoint was overwritten.

## 2. Legacy numbers known before this phase (from the earlier, unseeded protocol)
* The 180M baseline completed 44.80% of laps on CCW and 4.84% on CW.
* The 190M augmented model completed 44.06% on CCW and 8.65% on CW.
* The mirror wrapper completed 44.02% on CW.
* On the mixed tracks, the 180M baseline completed 19.92% with a 77.34% crash rate. The 190M augmented model
  completed 27.68% with a 70.90% crash rate.

## 3. Phase A audit findings

### Verified correct
* **Gate crossing** (`env.py:168-193`): a gate counts as passed when the drone crosses the plane in the
  direction of the gate normal and the interpolated crossing point lies inside the opening, shrunk by the 0.18 m
  body radius.
* **First lap** (`evaluation.py:27`): the lap counts at the first step where `gates_passed >= 7`, starting from
  a random start gate, and only if the episode did not terminate on that step. A gate passed on a crash step
  therefore never completes a lap. This is conservative.
* **No laps after termination:** the evaluation loop never auto-resets and freezes each episode at its first
  `done`. `~finished` excludes later steps.
* **Simultaneous events:** gate pass and gate-frame collision are mutually exclusive by construction. A pass
  together with an out-of-bounds or ground crash on the same step counts as a crash with no lap.
* **Checkpoint loading:** every checkpoint stores `model`, `normalizer` and `config`. Evaluation loads each
  checkpoint's own normalizer into a fresh env with `training=False`, so the normalizer is never updated.
* **Determinism:** actions are `tanh(actor mean)`. With `training=False` there is no observation noise, and
  domain randomization is off. Two runs with the same seed reproduced every per-episode field bit for bit.
* **Reflection transform** (`diagnose_mirror_policy.py`):
  * The world x-reflection S = diag(−1,1,1) is paired with the body y-reflection T = diag(1,−1,1), so
    R′ = S·R·T is still a rotation.
  * Corners map to T·corners with the swaps 0↔1 and 2↔3, which matches how `track.py` orders corners.
  * Action signs [+, −, +, −] are consistent with the rotor layout and spin pattern of the X-frame mixer.
  * The mirrored validation tracks are exact x=0 reflections (checked).
  * Empirically, the wrapper on CW tracks scores 43.11% against 43.12% for the unwrapped baseline on the CCW
    originals, consistent with an exact symmetry.
* **Auto-reset and collision diagnostics:** `diagnose_mixed_signed_collisions.py` never calls `reset` and
  masks finished episodes, so collision positions are valid.
* **Leakage:** training configs only accept files under `tracks/train*`. No validation track is an exact,
  near (< 1 m) or mirrored duplicate of any of the 241 training files. The closest is 1.83 m
  (`results/final_validation/leakage_audit_validation_vs_train.json`). The CW validation set is as far from the
  mirrored training tracks as the CCW set is from the CCW training tracks, so the augmented model gets no
  leakage advantage.
* **Simulator identity:** the sim, vehicle, observation and robustness sections are identical across:
  * the canonical config;
  * every legacy evaluation config;
  * the training config embedded in all seven evaluated checkpoints.

### Problems found (none required a core-code change)
1. **The legacy evaluation was unseeded.** `evaluate.py` never seeds, and the CUDA default seed differs in every
   process (`legacy_reproduction_check.json`). Consequences:
   * the legacy numbers cannot be reproduced exactly;
   * different policies were never compared on identical initial conditions;
   * each legacy number is effectively a single random seed.

   Re-runs differed by sampling noise only, for example 71.5% against 69.5% lap completion. **Fix:** the new
   framework seeds explicitly (seeds 1, 2, 3), so every policy sees identical start states. `evaluate.py` is
   unchanged.
2. **The legacy `crash_rate` includes crashes after a completed lap.** Episodes keep flying until the 15 s limit.
   The framework now separates pre-lap and post-lap crashes.
3. The collision model is approximate:
   * only the current target gate is solid;
   * a frame hit is a plane crossing outside the opening but within 0.25 m of the frame extent;
   * `gate_frame_radius` is unused.

   This is documented as a limitation and not changed.
4. The mirror wrapper un-normalizes observations that were already clipped at ±10σ, which loses information
   if clipping occurs. Its CW score of 43.11% against 43.12% on CCW indicates this has no practical effect here.
5. On the mixed tracks, the turn description matches only if a turn means a **path** turn between gates. The
   gate-normal yaw still rotates monotonically left. Gate normals sit up to about 76° off the approach path,
   similar to the CCW validation set.

## 4. Phase B results (`results/final_validation/`)

Each policy was evaluated on 3 seeds × 512 episodes on each of 30 tracks: 46,080 episodes per policy and
15,360 for the wrapper, which runs on CW only. Each category value below is the mean over 10 tracks, with a
95% bootstrap CI over tracks. The across-seed SD of every category mean is at most 1.1 pp, so variation
between tracks dominates the uncertainty.

| policy | CCW lap % [CI] | CW lap % [CI] | Mixed lap % [CI] | **S** [CI] | crash % (avg) | pre-lap crash % |
|---|---|---|---|---|---|---|
| 180M baseline | 43.1 [27.6, 59.4] | 4.6 [2.1, 7.6] | 19.4 [11.2, 28.5] | 22.38 [16.3, 28.6] | 76.8 | 67.0 |
| 190M CCW-only | 40.7 [25.2, 56.2] | 3.5 [1.6, 6.1] | 12.7 [8.2, 17.5] | 18.98 [13.5, 24.5] | 80.2 | 69.1 |
| **190M CW/CCW aug.** | **44.3** [27.3, 62.1] | **8.4** [4.4, 13.3] | **28.4** [20.4, 36.7] | **27.03** [20.4, 33.7] | 71.4 | 63.3 |
| 200M CCW-only | 37.8 [23.3, 53.5] | 2.0 [1.0, 3.4] | 14.3 [7.6, 21.6] | 18.06 [12.6, 23.7] | 76.1 | 68.0 |
| 200M CW/CCW aug. | 41.3 [24.5, 59.6] | 6.7 [3.2, 11.2] | 22.1 [14.2, 30.4] | 23.36 [16.9, 30.2] | 71.1 | 64.8 |
| 180M no-perception *(ablation)* | 41.5 | 4.8 | 27.5 | n/a | 74.0 | 64.6 |
| 180M + mirror wrapper *(direction-aware, CW only)* | n/a | 43.1 [27.7, 59.2] | n/a | n/a | n/a | n/a |

More columns (post-lap crash per episode and conditional on a lap, timeouts, gate-frame crash rate, lap-time
mean, median and SD, gates passed, return, runtime) are in `summary/per_category.csv`. Per-track values are in
`per_track.csv`, and every run is in `per_run.csv`.

### Key paired contrasts (per-track differences over 10 tracks, bootstrap CI, exact sign test)

| contrast | CCW | CW | Mixed | all 30 tracks |
|---|---|---|---|---|
| **aug190m − ccw190m** (augmentation, matched steps) | +3.6 [−3.9, 10.8] | **+4.9 [2.3, 7.6]**, 9/10 tracks, p = .021 | **+15.7 [6.2, 25.9]**, 9/10, p = .021 | **+8.1 [3.7, 12.9]**, 23/30, p = .002 |
| aug200m − ccw200m | +3.5 [−4.9, 12.3] | **+4.7 [1.8, 9.0]**, 9/10 | +7.8 [−1.9, 15.9], 9/10 | **+5.3 [1.0, 9.6]**, 26/30 |
| ccw190m − baseline180m (extra CCW training only) | −2.4 [−9.6, 4.8] | −1.1 [−3.0, 0.3] | **−6.7 [−12.4, −2.0]** | −3.4 [−6.5, −0.4] |
| aug200m − aug190m | −2.9 | −1.8 | −6.3 [−16.2, 4.9] | −3.7 [−8.2, 0.8] |
| baseline − no-perception | +1.6 | −0.1 | −8.2 [−19.3, 3.5] | −2.2 [−7.7, 3.2] |

### Verified findings
1. **Augmentation helps, and it is not just extra training.** At matched step counts, CW/CCW augmentation beats
   the CCW-only control on CW at both 190M and 200M (9 of 10 tracks each) and on mixed tracks at 190M by
   +15.7 pp. Extra CCW-only training from 180M to 190M *reduced* mixed-track completion by 6.7 pp. The earlier
   180M-versus-190M comparison therefore *understated* the effect of augmentation.
2. **CW generalisation is still very poor** for every unwrapped policy: at most 8.4%, against about 44% on CCW.
   Augmentation with about 10M extra steps moves CW performance only a few points.
3. **The mirror wrapper fully transfers CCW skill to known-CW courses** (43.1%), consistent with the verified
   reflection symmetry. It needs the course direction in advance and does not apply to mixed courses.
4. **Training from 190M to 200M did not help** either lineage. The changes are negative and not significant.
5. **Gate-frame collisions cause almost all crashes:** for example, the gate-frame crash rate is 67.9% against
   a total crash rate of 70.4% for aug190m on mixed tracks.
6. **Perception-reward ablation:** there is no significant difference. The no-perception model is
   non-significantly better on mixed tracks (8.2 pp, with a wide CI).
7. **Variation between tracks is very large.** On CCW alone, per-track completion ranges from 0% to 93%.

Figures, as PDF and PNG in `results/final_validation/figures/`:
* fig1: lap completion by category;
* fig2: crash rate;
* fig2b: pre-lap and post-lap crash decomposition;
* fig3: per-track heatmap;
* fig4: lap-time distributions;
* fig5: CCW against CW;
* fig6: training steps against validation;
* fig7: perception ablation;
* fig8: mirror wrapper;
* fig9: paired contrasts forest plot.

## 5. Phase D: selection
* The rule was written before any result of the new suite existed (`reports/MODEL_SELECTION_PROTOCOL.md`).
* It selected **`aug190m`** (`checkpoints/swift3d_190m_cw_augmented/final.pt`, step 190,316,544, SHA-256
  `39c21f1d…c731`). Its S of 27.03% is ahead of the runner-up aug200m (23.36%) by more than the 1 pp tie
  margin.
* **Caveat:** the paired difference between aug190m and aug200m over all 30 tracks is −3.7 pp with CI
  [−8.2, +0.8]. The two are not statistically distinguishable. The choice follows the pre-specified rule, not a
  significant superiority.
* **Frozen package:** `final_model/aug190m/` contains:
  * a byte copy of the checkpoint, its normalizer, and the training and evaluation configs;
  * a standalone `inference.py`, checked to give identical actions to the framework;
  * the protocol, SELECTION.md, LIMITATIONS.md, versions.json and SHA256SUMS.

  All package files are read-only, and the original checkpoint is untouched (same hash).

## 6. Phase E: fresh test suite (prepared, awaiting approval)
* The old `tracks/test/*` were used to evaluate the 50M model, so they are **exposed** and not used.
* The new suite is `tracks/final_test_v1/`: 90 tracks in 9 categories.
  * Four in-distribution categories: CCW, CW, mixed with mostly left turns, and mixed with mostly right turns.
  * Five OOD categories: tight spacing, wide spacing, height extremes, gate orientation and small gates.
  * A start-position stress configuration on the in-distribution tracks.
* The suite was generated deterministically with seed 20261126. It is read-only and hash-frozen (suite
  SHA-256 `0125852c…e008`). Every track is at least 1.27 m from every training, validation and earlier test
  track, including mirrored versions. The generator and checks are documented in `reports/FINAL_TEST_PROTOCOL.md`.
* `run_final_test.py` and `slurm/final_test/final_test_v1.sbatch` are a one-shot run:
  * 3 seeds × 512 episodes, 390 runs, about 40 minutes;
  * all hashes are verified before the run starts;
  * the approver is recorded;
  * a second run is refused.

  **Not submitted.**

## 7. Job log

| job | purpose | result |
|---|---|---|
| 5992 | mixed-track signed collision diagnostic (earlier) | COMPLETED, 36 s; output in `results/validation/mixed_signed_collisions.json` |
| 6029 | legacy-protocol reproduction check | COMPLETED; shows legacy runs were unseeded |
| 6030–6035 | final validation: ccw190m, aug190m, baseline180m, ccw200m, aug200m, noperc180m | COMPLETED, about 9 min each |
| 6036 | final validation of the mirror wrapper (CW) | COMPLETED, 3 min |

Logs are in `logs/slurm/fv_*`.

## 8. Files added (nothing existing modified)
* Framework: `evalkit/{protocol,runner,metrics,track_audit}.py`.
* Scripts: `run_validation_suite.py`, `analyze_validation.py`, `freeze_model.py`, `generate_test_suite.py`,
  `run_final_test.py`.
* Configs: `configs/final_eval_base.yaml` and `configs/final_test_start_stress.yaml`.
* Slurm scripts in `slurm/final_validation/` and `slurm/final_test/`.
* Reports in `reports/`.

## 9. Limitations
* Simulation only, with an approximate collision model, no observation noise or disturbance in nominal tests,
  and no next-gate lookahead in the observation.
* Validation uses 10 tracks per category from a single generator family. The CIs are wide, and validation
  scores are optimistic because the same data was used for selection.
* The CW and mixed validation sets are derived from, or styled on, the CCW validation geometry.

## 10. Next recommended action
**Approve, or decline, the one-shot independent test** of `final_model/aug190m`:
`APPROVED_BY="<your name, date>" sbatch slurm/final_test/final_test_v1.sbatch`.

After that, implement the robustness harness from `ROBUSTNESS_TEST_PLAN.md`. Any further training, such as a
next-gate observation or longer CW/CCW training, needs your explicit approval.
