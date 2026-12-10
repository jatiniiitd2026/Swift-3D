# Swift3D — paper-inspired GPU drone-racing RL project

A from-scratch PyTorch implementation inspired by **Kaufmann et al., "Champion-level drone racing using deep reinforcement learning", Nature 2023**.

This is intended to replace the earlier 2-D proof-of-concept with a 3-D, GPU-vectorized research pipeline that can be trained at large scale and then *carefully* adapted toward real hardware.

## What is included

- GPU-vectorized 6-DoF quadrotor simulator
- quaternion attitude, body rates and four motor states
- motor first-order lag and rotor thrust/torque allocation
- aerodynamic drag and configurable vehicle parameters
- 3-D gate-plane crossing and gate-margin calculation
- exact 31-D policy-observation structure described in the paper
- PPO actor/critic with 2x128 LeakyReLU networks
- privileged critic input during training
- tanh-squashed Gaussian actions
- correct termination/truncation GAE handling
- paper reward structure and published coefficients
- parallel deterministic evaluation
- checkpoint/resume and TensorBoard logging
- TorchScript export with observation normalization embedded
- hardware-agnostic runtime that outputs only collective thrust + body rates
- paper-style VIO translational-drift Kalman filter
- GPU KNN residual-acceleration model (k=5) for the later real-data stage

## What is NOT included / cannot be inferred from the paper

The authors did not publish the complete source code or all system-identification coefficients. This
project therefore cannot honestly be called an exact reproduction of Swift. The exact competition
track coordinates, fitted aerodynamic coefficients, Betaflight internal calibration, battery/ESC
mapping, trained gate detector weights and platform-specific residual models are not provided in the
paper.

Those values must be measured for **your own drone** before hardware deployment.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
pip install -r requirements.txt
```

For a CUDA machine, install the PyTorch CUDA build appropriate for the GPU/driver before installing the
remaining requirements if necessary.

## First: smoke test

```bash
bash scripts/smoke_test.sh
```

This runs unit tests and a tiny PPO update. Do this before a multi-day training job.

## Base paper-style training

```bash
python train.py --config configs/swift_base.yaml
```

Default budget is `100,000,000` environment interactions, matching the paper's stated base-training
budget. The default simulator uses 2048 parallel environments; adjust `sim.num_envs` and PPO minibatch
size to your GPU memory.

Monitor:

```bash
tensorboard --logdir logs
```

Resume after interruption:

```bash
python train.py --config configs/swift_base.yaml --resume checkpoints/swift3d_base/latest.pt
```

## Evaluation

```bash
python evaluate.py checkpoints/swift3d_base/final.pt --config configs/swift_base.yaml --episodes 2048
```

Important metrics include crash rate, gates passed, one-lap completion rate, lap time and gate margin.
Do not choose a model based only on reward.

## Robustness phase before real residual data

```bash
python train.py --config configs/hardware_robust.yaml --resume checkpoints/swift3d_base/final.pt
```

This intentionally adds modest dynamics and observation randomization. The original paper did not use
dynamics randomization for its final method; it used real-data residual models instead. This config is
a practical interim step until your aircraft data are available.

## Real-data residual stage

The paper collected roughly 50 seconds of real flight, fitted stochastic observation residuals and a
k=5 dynamics residual model, then fine-tuned for 2e7 interactions. This repository includes the KNN
residual component and the VIO drift Kalman filter, but **you must collect synchronized logs from your
own vehicle** before this stage has physical meaning.

Recommended logged signals:

- timestamp
- ground-truth or best-reference position/orientation/velocity
- onboard VIO position/orientation/velocity
- commanded collective thrust and body rates
- measured body rates
- motor commands / RPM if available
- battery voltage/current
- IMU acceleration and angular velocity

## Export actor for deployment

```bash
python export_policy.py checkpoints/swift3d_base/final.pt --config configs/swift_base.yaml --out exported_policy
```

The result contains `policy.ts` and metadata. The TorchScript model takes one **raw 31-D observation**
and returns normalized actions in [-1,1]. Observation normalization is embedded in the exported model.

## Hardware interface

`src/swift3d/hardware/runtime.py` maps the exported normalized action to:

- mass-normalized collective thrust (m/s^2)
- roll/pitch/yaw body rates (rad/s)

It does **not** drive motors. Use an independently verified low-level flight controller and follow
`SAFETY.md`.

## The 31-D observation

```text
position estimate                  3
velocity estimate                  3
attitude rotation matrix           9
next gate's four 3-D corners      12
previous normalized action         4
                                  --
total                             31
```

The next-gate corners are expressed relative to the vehicle in body coordinates.

## Suggested training sequence

1. `smoke_test.yaml` — verify code and GPU.
2. `swift_base.yaml` — learn the task with the nominal model.
3. Evaluate over thousands of episodes and multiple seeds/config perturbations.
4. Calibrate simulator from your actual aircraft logs.
5. `hardware_robust.yaml` — stress test / modest pre-residual robustness.
6. Low-risk real data collection under a safe controller.
7. Fit observation and dynamics residuals.
8. Fine-tune the policy in the residual-augmented simulator.
9. SIL -> HIL -> tethered/guarded low-speed flight -> gradual envelope expansion.

Read `PAPER_MAPPING.md` before presenting this as a reproduction, and read `SAFETY.md` before any
hardware integration.
