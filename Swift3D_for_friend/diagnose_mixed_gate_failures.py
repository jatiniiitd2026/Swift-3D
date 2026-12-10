from pathlib import Path
import json
import sys
import torch

from src.swift3d.config import load_config
from src.swift3d.networks import ActorCritic
from src.swift3d.env import SwiftVecEnv
from train import get_device

EPISODES = 512
KINDS = ("passes", "frame_crashes", "other_crashes", "timeouts")


@torch.no_grad()
def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python diagnose_mixed_gate_failures.py MODEL TRACK")

    model_name = sys.argv[1]
    track_number = int(sys.argv[2])

    checkpoints = {
        "baseline180m": "saved_models/swift3d_180m_baseline.pt",
        "augmented190m": "checkpoints/swift3d_190m_cw_augmented/final.pt",
    }

    assert model_name in checkpoints
    assert track_number in (0, 2)
    checkpoint = checkpoints[model_name]
    first_cfg = load_config(f"configs/eval_mixed_calibrated/mixed_{track_number:02d}.yaml")
    device = get_device(first_cfg.get("device", "auto"))

    ck = torch.load(checkpoint, map_location=device)
    p = first_cfg["ppo"]
    model = ActorCritic(
        hidden=tuple(p["hidden_sizes"]),
        slope=float(p["leaky_relu_slope"])
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    aggregate = {k: [0] * 7 for k in KINDS}
    aggregate_stage = [0] * 7
    aggregate_starts = [0] * 7
    records = []

    for i in [track_number]:
        cfg = load_config(f"configs/eval_mixed_calibrated/mixed_{i:02d}.yaml")
        env = SwiftVecEnv(cfg, device, num_envs=EPISODES, training=False)

        if ck.get("normalizer") is not None:
            env.obs_norm.load_state_dict(ck["normalizer"])

        obs = env.observe(False)
        priv = env.privileged(obs)

        finished = torch.zeros(EPISODES, dtype=torch.bool, device=device)
        completed_lap = torch.zeros_like(finished)

        hist = {
            k: torch.zeros(7, dtype=torch.long, device=device)
            for k in KINDS
        }
        stage_fail = torch.zeros(7, dtype=torch.long, device=device)
        starts = torch.bincount(env.gate_idx.clone(), minlength=7)

        total_crashes = torch.zeros((), dtype=torch.long, device=device)

        for _ in range(env.max_steps):
            target = env.gate_idx.clone()
            gates_before = env.gates_passed.clone()
            pre_lap = (~finished) & (~completed_lap)

            action, _, _ = model.act(obs, priv, deterministic=True)
            next_obs, next_priv, _, terminated, truncated, info = env.step(action)

            new_lap = (
                pre_lap
                & (~terminated)
                & (info["gates_passed"] >= env.track.num_gates)
            )

            passed = pre_lap & info["gate_pass"] & (~terminated)
            frame = pre_lap & terminated & info["gate_collision"]
            other = pre_lap & terminated & (~info["gate_collision"])
            timeout = pre_lap & truncated & (~terminated) & (~new_lap)

            for key, mask in zip(
                KINDS, (passed, frame, other, timeout)
            ):
                hist[key] += torch.bincount(target[mask], minlength=7)

            failed = frame | other | timeout
            stage_fail += torch.bincount(
                gates_before[failed], minlength=7
            )[:7]

            newly_done = (~finished) & (terminated | truncated)
            total_crashes += (newly_done & terminated).sum()

            completed_lap |= new_lap
            finished |= terminated | truncated

            if finished.all():
                break

            obs, priv = next_obs, next_priv

        counts = {k: hist[k].cpu().tolist() for k in KINDS}
        stages = stage_fail.cpu().tolist()
        starts_list = starts.cpu().tolist()

        laps = int(completed_lap.sum().item())
        crashes = int(total_crashes.item())
        pre_lap_crashes = (
            sum(counts["frame_crashes"])
            + sum(counts["other_crashes"])
        )

        record = {
            "track": f"{i:02d}",
            "episodes": EPISODES,
            "laps": laps,
            "crashes": crashes,
            "pre_lap_crashes": pre_lap_crashes,
            "post_lap_crashes": crashes - pre_lap_crashes,
            "by_gate": counts,
            "failures_by_gates_already_passed": stages,
            "starting_gate_counts": starts_list,
        }
        records.append(record)

        for k in KINDS:
            aggregate[k] = [
                a + b for a, b in zip(aggregate[k], counts[k])
            ]
        aggregate_stage = [
            a + b for a, b in zip(aggregate_stage, stages)
        ]
        aggregate_starts = [
            a + b for a, b in zip(aggregate_starts, starts_list)
        ]

        failures = [
            counts["frame_crashes"][g]
            + counts["other_crashes"][g]
            + counts["timeouts"][g]
            for g in range(7)
        ]
        worst = max(range(7), key=lambda g: failures[g])

        print(
            f"Track {i:02d}: lap={100*laps/EPISODES:.2f}% "
            f"crash={100*crashes/EPISODES:.2f}% "
            f"pre-lap crashes={pre_lap_crashes} "
            f"post-lap crashes={crashes-pre_lap_crashes} "
            f"most failures at gate={worst} ({failures[worst]})",
            flush=True,
        )

    print("\nAGGREGATE PER-GATE RESULTS")
    print("Gate   Passes   Frame crashes   Other crashes   Timeouts   Failure %")

    for g in range(7):
        passed = aggregate["passes"][g]
        frame = aggregate["frame_crashes"][g]
        other = aggregate["other_crashes"][g]
        timeout = aggregate["timeouts"][g]
        attempts = passed + frame + other + timeout
        failure_rate = 100 * (frame + other + timeout) / attempts if attempts else 0

        print(
            f"{g:>4} {passed:>8} {frame:>15} "
            f"{other:>15} {timeout:>10} {failure_rate:>10.2f}%"
        )

    print("\nFAILURES BY NUMBER OF GATES PASSED BEFORE FAILURE")
    for stage, count in enumerate(aggregate_stage):
        print(f"Gates passed {stage}: {count}")

    print("\nSTARTING GATE COUNTS:", aggregate_starts)

    out = Path(f"results/validation/mixed_gate_diagnostics/{model_name}_{track_number:02d}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "checkpoint": checkpoint,
        "tracks": records,
        "aggregate_by_gate": aggregate,
        "aggregate_failure_stage": aggregate_stage,
        "aggregate_starting_gates": aggregate_starts,
    }, indent=2))

    print("\nSAVED:", out)


if __name__ == "__main__":
    main()
