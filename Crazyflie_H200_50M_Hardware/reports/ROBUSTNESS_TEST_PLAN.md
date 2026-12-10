# Robustness test plan (separate from nominal testing; NOT yet executed)

Status 2026-11-26: plan only. Nothing below has been run, and nothing marked "harness-level" has been
implemented yet. The project is simulation-only, and no result from this plan would show readiness for
physical deployment.

## What the simulator actually supports (inspected in `src/swift3d/env.py` and `dynamics.py`)

| factor | support today | how |
|---|---|---|
| Position estimation noise | **native, but only in training mode** | `observation.position_noise_std`, applied in `_estimated_state` only when `training=True` |
| Velocity estimation noise | same as above | `observation.velocity_noise_std` |
| Orientation estimation noise | same as above | `observation.attitude_noise_deg` (random rotation multiplied onto the true attitude) |
| Motor response | **native** | `robustness.motor_tau_scale_range` (first-order motor time constant), when `domain_randomization: true` |
| Mass | **native** | `robustness.mass_scale_range` |
| Thrust | **native** | `robustness.thrust_scale_range` (scales max thrust and the rotor thrust coefficient) |
| Aerodynamic drag | **native** | `robustness.drag_scale_range` |
| Inertia | **not supported** | `dyn.J` is never randomised. A harness can scale `env.dyn.J` once after env construction, because there are no resets during evaluation. Not implemented yet. |
| External disturbance / wind | **not supported in env** | `QuadrotorDynamics.step` accepts `residual_force_body`, but `SwiftVecEnv.step` never passes it. A harness-level dynamics proxy is needed. Not implemented yet. |
| Observation latency | **not supported** | Needs a harness-level FIFO of past observations. Not implemented yet. |
| Control latency | **not supported** (only the motor lag exists) | Needs a harness-level action FIFO. Not implemented yet. |
| Gate localisation error | **not supported** | Needs the observed gate corners perturbed in `_raw_observation` (a harness subclass) while the physical gate stays put. Not implemented yet. |

Important: evaluation uses `training=False`, which **disables** observation noise. Calling the env with
`training=True` to obtain noise would also update the observation normalizer online, which contaminates the
evaluation. The robustness harness must therefore subclass `SwiftVecEnv`, so that noise is added in eval mode
while the normalizer stays frozen. The core simulator must not be modified.

## Proposed design (to implement as `evalkit/robustness.py` after nominal testing is finished)
* Frozen model only, on the **in-distribution test tracks**. Results are reported separately from nominal results.
* Vary one factor at a time on a predetermined grid. Every other factor stays nominal.
  * Position noise σ: 0.02, 0.05, 0.10, 0.20 m.
  * Velocity noise σ: 0.04, 0.10, 0.25 m/s.
  * Attitude noise: 0.4°, 1°, 2°, 4°.
  * Motor τ scale: 0.8, 1.25, 1.5.
  * Mass scale: 0.9, 1.1, 1.2.
  * Thrust scale: 0.85, 0.92, 1.05.
  * Inertia scale: 0.8, 1.25.
  * Drag scale: 0.8, 1.25, 1.5.
  * Constant wind: 1, 2, 4 m/s from a random horizontal direction, applied as a drag-consistent body force.
  * Gusts: an Ornstein–Uhlenbeck process with σ 1 or 2 m/s.
  * Observation latency: 1, 2, 4 control steps (10, 20, 40 ms).
  * Control latency: 1, 2, 4 steps.
  * Gate-corner localisation error σ: 0.05, 0.10, 0.20 m, both per-step and as a per-episode bias.
* Then a small combined "realistic" profile: the existing `configs/hardware_robust.yaml` ranges plus 20 ms
  latency and 0.1 m gate error.
* Use the same seeds, episodes and metrics as nominal testing. Report degradation relative to nominal, with a
  bootstrap CI over tracks.
* Unit tests for each harness feature:
  * a zero-magnitude setting must reproduce the nominal results bit-for-bit;
  * a latency of k steps must delay the observation or action by exactly k steps.
