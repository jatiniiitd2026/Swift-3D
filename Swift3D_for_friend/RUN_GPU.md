# Recommended GPU campaign

Do not judge the project by wall-clock time alone. Advance when the metrics support it.

## Stage 0 — validation

```bash
bash scripts/smoke_test.sh
```

Must pass all unit tests and complete PPO updates without NaNs.

## Stage 1 — nominal model

```bash
python train.py --config configs/swift_base.yaml
```

Target budget: 1e8 interactions (paper's stated base budget). Save/evaluate every 5e6 steps.
Do not automatically use the final checkpoint; pick a checkpoint using evaluation metrics.

Minimum useful metrics to inspect:
- one-lap completion rate
- crash rate
- gates passed
- successful-lap time
- average/minimum gate margin
- action saturation
- PPO KL and entropy

## Stage 2 — perturbation testing

Evaluate the selected nominal checkpoint with changed mass/thrust/drag/noise. A policy that succeeds
only in the exact nominal model is not a hardware candidate.

## Stage 3 — robust interim fine-tuning

```bash
python train.py --config configs/hardware_robust.yaml --resume checkpoints/swift3d_base/latest.pt
```

This is an engineering bridge, not the paper's final transfer method.

## Stage 4 — vehicle system identification

Replace the default mass, inertia, thrust, motor-time-constant and drag values with measurements from
your drone. Re-run evaluation and fine-tune.

## Stage 5 — low-risk real data + residuals

Use a safe controller, not the racing policy, to collect synchronized estimator, reference-state and
actuation logs. Fit perception and dynamics residuals. The paper used only about 50 seconds of real
flight for this stage and then fine-tuned for 2e7 simulated interactions.

## Stage 6 — deployment validation

Export with `export_policy.py`, then run log replay, SIL, HIL and protected low-speed tests. Only after
those pass should the operating envelope be expanded.

## GPU sizing

Start with 2048 environments. If GPU memory utilization is low, try 4096. If out of memory, reduce
`sim.num_envs` and `ppo.minibatch_size`. Keep rollout batch size = num_envs x rollout_steps large enough
for stable PPO updates. The network itself is small; simulation throughput and batch movement are the
main performance considerations.
