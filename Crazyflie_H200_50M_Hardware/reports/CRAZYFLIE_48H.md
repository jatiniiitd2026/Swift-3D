# Crazyflie deadline campaign

The first demonstration uses a surveyed gate map, the Crazyflie estimator and a laptop actor. The original Swift checkpoint remains the historical benchmark. The demo simulator uses provisional loaded mass, thrust, inertia, motor response, drag and rate-loop estimates. It uses a 50 Hz policy and a one-tick simulated command delay. The speed term is a training penalty. A physical speed limit requires flight supervision.

## Run order

1. Run the local scratch probe. Read JSON validation records before extending. Stage 1 starts near hover and ends on the first valid pass. The later stages use mirror-paired two-gate courses, a four-gate loop, two laps and moderate physical disturbances.
2. On the H100 host, run `sinfo -o '%P %l %G'` and check account/QoS limits before submission. Use one process per GPU. Run scratch and a capped 3M warm start on the same initial budget. For the local first run use 1024 environments. Sweep 1024 and 4096 on the H100, and compare rollout and validation wall time at the same stage. Keep minibatch size fixed for the first throughput comparison.
3. Continue the strongest run and favor repeatable valid laps. Reserve the final 12 hours for rehearsal, deployment checks and presentation artifacts. A cloud GPU is warranted only if throughput and learning curves show an actionable training bottleneck with time left to evaluate.
4. Freeze and copy `best_stage*.pt`, the course files and train log. Keep `latest.pt` for resume. Cross-device resume keeps weights, optimizer and normalization but restarts live episodes. Reduce environment count for the RTX 3060 and record the resulting smaller PPO batch. The learning rate is constant, so there is no scheduler state.
5. Capture Loco pose and timing before attempting flight. Independently verify course frame, estimate quality, actual loaded mass, motor/prop configuration, voltage under load and clearance. Use offline replay first, then approved hover and single-gate trials. Require a verified physical command map, watchdog/landing behavior, geofence, and independent stop before a course attempt.

## Fish commands

```fish
source .demo-venv/bin/activate.fish
python -u train_demo.py --out runs/scratch --envs 1024 --steps 3000000 --eval-every 262144
python -u train_demo.py --out runs/warm --envs 1024 --steps 3000000 --eval-every 262144 --warm-start final_model/aug190m/checkpoint.pt
python -u train_demo.py --out runs/scratch --resume runs/scratch/latest.pt --envs 512 --steps 6000000
python plot_demo.py runs/scratch/train.log runs/scratch/learning.png
python render_demo.py runs/scratch/best_stage0.pt runs/scratch/attempt.mp4
```

For Slurm, provide site-specific partition/account/wall time, one GPU per job and a GPU-enabled Python. The wrapper requests early wall-time warning and resumes from the same directory on a subsequent submission. It does not requeue automatically.

```fish
set -x DEMO_PYTHON /path/to/gpu-venv/bin/python
sbatch --time=02:00:00 slurm/demo/train.sbatch runs/h100-scratch --envs 4096 --steps 3000000
sbatch --time=02:00:00 slurm/demo/train.sbatch runs/h100-warm --envs 4096 --steps 3000000 --warm-start final_model/aug190m/checkpoint.pt
```

When continuing a warm-start job from its latest checkpoint, omit `--warm-start`; the checkpoint retains the screening budget limit.

For bench telemetry, close CFclient, then use your Crazyflie virtual environment.

```fish
source ~/Crazyflie_Project/.venv/bin/activate.fish
python bench_demo_radio.py --scan
python bench_demo_radio.py --uri 'REPLACE_WITH_DISCOVERED_URI' --seconds 20 > bench_state.csv
```

The rate-mode cflib commander is a candidate for preserving simulated rate semantics. Its thrust percentage is an interface unit and needs an identified mapping from requested collective acceleration. Verify axis signs, actual firmware support and control rate before flight. Replay emits normalized outputs and has no radio code. The bench script reads position/velocity and detection parameters, with no arming or setpoint calls.

## Initial local results

The first 262K CPU probe from uncentered initialization completed no single-gate validation episodes. A fresh scratch probe with the actor output centered near nominal hover reached 64/64 at 524,288 interactions. An additional simulation evaluation used three new reset seeds on the same gate geometry. Nominal success was 192/192. The synthetic disturbed case used 40 ms command delay, observation noise, and randomized mass, thrust, drag and motor response. It completed 188/192, with approximately 4 mm as the smallest simulated successful clearance. These are early single-gate results. They do not establish real flight, unseen-geometry performance, or full-lap reliability.

The first two-gate probe used random starting gates, which contaminated that stage with a wraparound from the second gate to the first on an open course. The current trainer fixes the starting gate and clips terminal lookahead for that stage. Compare any subsequent two-gate numbers only within the corrected protocol.

```fish
python evaluate_demo.py runs/crazyflie_cpu_hover_probe/best_stage0.pt --count 64
python evaluate_demo.py runs/crazyflie_cpu_hover_probe/best_stage0.pt --count 64 --disturbed
python replay_demo.py runs/crazyflie_cpu_hover_probe/best_stage0.pt bench_state.csv --course surveyed_course.yaml
```

The last command assembles a 43-value observation using the logged quaternion and a manually selected gate. It assumes the Loco world and map frames have already been aligned. The previous action is nominal hover because the replay sends no commands.

## Deadline gates

| Elapsed | Priority |
|---|---|
| Hours 0–4 | Run local probes and capture the surveyed map, assembled mass and bench telemetry in parallel. Preserve a simulation fallback immediately. |
| H100 allocation, first 45 minutes | Verify Slurm limits, measure rollout/PPO and validation wall time, and establish matched scratch and warm-start budgets. |
| Rest of the H100 block | Focus on reliable two-gate transitions and four-gate laps. Continue scratch on the strongest configuration. Once warm-start screening ends, use the second GPU for replication or a single transition-reward adjustment. Split long allocations into checkpointed submissions within the verified limit. |
| By hour 30–36 | Freeze the best demonstrable task and move compute to evaluation and plots. With working Loco telemetry, do command-free replay of the exact surveyed course. Physical hover and one gate follow only after command mapping, watchdog, flight boundary, emergency stop and explicit flight approval. |
| Final 12 hours | Rehearse with the frozen artifacts. Use the simulation video, evaluation plot and live telemetry if the flight prerequisites are incomplete. |

Defer GAP8 inference, vision training, large sweeps, cloud procurement and speed tuning that reduces completion. The initial small CPU runs measured roughly 24–29k training interactions/s per rollout plus PPO update on simple stages. That excludes validation and says little about four-gate or GPU throughput. Estimate hours after measuring representative stages, using total interactions divided by sustained interactions/s including validation.

The two-gate generator also emitted a zero normal at gate 1, which made a valid directional pass impossible. Earlier two-gate artifacts are invalid for policy comparison. The loader now rejects degenerate axes, and regression tests check both ordered starts and reflected corner order. After fixing the map, continuation from the single-gate checkpoint achieved 64/64 per direction at 1,048,576 total interactions. Three further reset seeds on the same validation geometries gave 383/384 nominal passes and 379/384 disturbed passes across the two directions. Median traversal was about 1.00 s nominal and 1.00–1.02 s disturbed. The smallest successful disturbed clearance was about 1 mm, so clearance under disturbance remains a concern. Full-loop success is a separate milestone.

At 2,999,808 interactions, the corrected CPU continuation scored 0/64 CCW and 1/64 CW on the four-gate loop, with 70.3% and 84.4% crashes respectively. An earlier checkpoint reached 5/64 CCW and 0/64 CW. Both results support prioritizing turn reliability over speed. Median rollout-plus-PPO throughput by stage was 24.8k, 24.2k and 22.5k interactions/s on CPU, excluding evaluation. The two-gate checkpoint is the current presentation fallback.

The RTX 3060 local launch uses the transient user unit `crazyflie-demo-3060.service`. It waits for CUDA-enabled PyTorch, then runs the scratch policy to a cap of 3M interactions. Inspect with `systemctl --user status crazyflie-demo-3060` or `tail -f runs/crazyflie_3060_scratch/train.log`.
