# Mapping to Kaufmann et al., Nature 2023 (Swift)

This project is a clean-room, paper-inspired re-engineering. It is **not** the original Swift source.
The paper explicitly states that pseudocode is public but the full source is not released.

## Directly matched from the paper

- Control policy input: 31 dimensions
  - estimated platform position (3)
  - estimated velocity (3)
  - attitude rotation matrix (9)
  - four next-gate corners relative to the vehicle (12)
  - previous action (4)
- Policy action: 4 dimensions
  - mass-normalized collective thrust
  - roll, pitch, yaw body-rate commands
- Actor and value networks: two hidden layers, 128 units each, LeakyReLU slope 0.2
- PPO learning rate: 3e-4
- PPO discount gamma: 0.99
- PPO clipping epsilon: 0.2
- Paper reward coefficients:
  - lambda1 = 1.0
  - lambda2 = 0.02
  - lambda3 = -10.0
  - lambda4 = -2e-4
  - lambda5 = -2e-4
- Perception term uses exp(lambda3 * delta_cam^4)
- Episode length: 1500 control steps
- Paper training budget: 1e8 interactions; fine-tuning budget 2e7
- Value network receives privileged exact platform information during training
- Residual dynamics model: k-nearest-neighbor regression, k=5
- VIO drift filter state: translational position drift + drift velocity; process terms 0.05 and 0.1

## Re-engineered because exact parameters/source are not provided

The Nature paper omits the fitted coefficients for the grey-box aerodynamic model, battery/ESC map,
full Betaflight internal controller calibration, exact gate coordinates, exact action bounds, inertia,
propeller coefficients, and the complete PPO implementation details. Therefore this project provides
configurable engineering substitutes for these pieces.

Most importantly, the sample track is not the Nature competition track. Measure your own physical
track and replace `tracks/sample_7gate.yaml`.

## Deliberate engineering improvements

- Fully vectorized PyTorch simulation on CUDA to make multi-million-step training efficient.
- Tanh-squashed Gaussian actor to guarantee bounded actions and keep PPO log-probabilities consistent.
- Correct handling of true termination versus time-limit truncation in GAE.
- Checkpoint resume, deterministic evaluation and deployable TorchScript actor.
- Optional modest domain randomization config for the period before real residual data exist.

These are implementation choices, not claims about the unpublished Swift code.
