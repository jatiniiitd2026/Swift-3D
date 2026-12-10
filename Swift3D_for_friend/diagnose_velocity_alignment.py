import json
from pathlib import Path

import torch

from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from train import get_device

N = 512
LABELS = ["0-30", "30-60", "60-90", "90-120", "120-180"]
OUTCOMES = ["next_gate_pass", "frame_crash", "other_crash", "timeout"]


@torch.no_grad()
def main():
    checkpoint = "saved_models/swift3d_180m_baseline.pt"
    cfg0 = load_config("configs/eval_additional/baseline180m_00.yaml")
    device = get_device(cfg0.get("device", "auto"))

    ck = torch.load(checkpoint, map_location=device)
    p = cfg0["ppo"]

    model = ActorCritic(
        hidden=tuple(p["hidden_sizes"]),
        slope=float(p["leaky_relu_slope"])
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    edges = torch.tensor([30., 60., 90., 120.], device=device)
    total_hist = torch.zeros(4, 5, dtype=torch.long, device=device)
    total_gate_hist = torch.zeros(4, 7, dtype=torch.long, device=device)
    total_speed = torch.zeros(4, device=device)
    records = []

    for track_id in range(10):
        torch.manual_seed(20261122 + track_id)

        cfg = load_config(
            f"configs/eval_additional/baseline180m_{track_id:02d}.yaml"
        )
        env = SwiftVecEnv(cfg, device, num_envs=N, training=False)

        if ck.get("normalizer") is not None:
            env.obs_norm.load_state_dict(ck["normalizer"])

        obs = env.observe(False)
        priv = env.privileged(obs)

        finished = torch.zeros(N, dtype=torch.bool, device=device)
        pending = torch.zeros_like(finished)

        # Measurements saved at the preceding gate crossing.
        pending_angle = torch.zeros(N, device=device)
        pending_speed = torch.zeros(N, device=device)
        pending_gate = torch.zeros(N, dtype=torch.long, device=device)

        hist = torch.zeros(4, 5, dtype=torch.long, device=device)
        gate_hist = torch.zeros(4, 7, dtype=torch.long, device=device)
        speed_sum = torch.zeros(4, device=device)
        laps = 0

        for _ in range(env.max_steps):
            active = ~finished

            action, _, _ = model.act(obs, priv, deterministic=True)
            next_obs, next_priv, _, terminated, truncated, info = env.step(action)

            passed = active & info["gate_pass"] & ~terminated
            frame = active & terminated & info["gate_collision"]
            other = active & terminated & ~info["gate_collision"]
            timeout = active & truncated & ~terminated & ~passed

            # Resolve the transition started at the preceding gate.
            for outcome, event in enumerate((passed, frame, other, timeout)):
                mask = event & pending
                if mask.any():
                    bins = torch.bucketize(pending_angle[mask], edges)
                    hist[outcome] += torch.bincount(bins, minlength=5)
                    gate_hist[outcome] += torch.bincount(
                        pending_gate[mask], minlength=7
                    )
                    speed_sum[outcome] += pending_speed[mask].sum()

            pending[passed | frame | other | timeout] = False

            # Record velocity just after crossing a gate, targeting the next.
            start = (
                passed
                & ~truncated
                & (info["gates_passed"] < env.track.num_gates)
            )

            if start.any():
                next_center, *_ = env.track.gather(env.gate_idx)
                direction = next_center - env.state["pos"]
                velocity = env.state["vel"]

                speed = torch.linalg.vector_norm(velocity, dim=-1)
                distance = torch.linalg.vector_norm(direction, dim=-1)

                cosine = (velocity * direction).sum(-1) / (
                    speed * distance
                ).clamp_min(1e-6)

                angle = torch.rad2deg(
                    torch.acos(cosine.clamp(-1.0, 1.0))
                )

                pending_angle[start] = angle[start]
                pending_speed[start] = speed[start]
                pending_gate[start] = env.gate_idx[start]
                pending[start] = True

            new_lap = passed & (
                info["gates_passed"] >= env.track.num_gates
            )
            laps += int(new_lap.sum().item())

            # Stop tracking each episode at its first lap or termination.
            finished |= terminated | truncated | new_lap

            if finished.all():
                break

            obs, priv = next_obs, next_priv

        total_hist += hist
        total_gate_hist += gate_hist
        total_speed += speed_sum

        records.append({
            "track": track_id,
            "first_laps": laps,
            "angle_hist": hist.cpu().tolist(),
            "target_gate_hist": gate_hist.cpu().tolist(),
        })

        print(
            f"Track {track_id:02d}: "
            f"first-lap completion={100*laps/N:.2f}%, "
            f"resolved transitions={int(hist.sum())}",
            flush=True,
        )

    print("\nVELOCITY ANGLE TO NEXT GATE AT PREVIOUS CROSSING")
    print(
        f"{'Angle':<12} {'Passes':>9} {'Frame':>9} "
        f"{'Other':>9} {'Timeout':>9} {'Failure %':>11}"
    )

    for j, label in enumerate(LABELS):
        values = total_hist[:, j].cpu().tolist()
        attempts = sum(values)
        failures = sum(values[1:])
        rate = 100 * failures / attempts if attempts else 0

        print(
            f"{label:<12} {values[0]:>9} {values[1]:>9} "
            f"{values[2]:>9} {values[3]:>9} {rate:>10.2f}%"
        )

    print("\nFAILURE RATE BY NEXT TARGET GATE")
    for gate in range(7):
        values = total_gate_hist[:, gate].cpu().tolist()
        attempts = sum(values)
        failures = sum(values[1:])
        rate = 100 * failures / attempts if attempts else 0
        print(
            f"Gate {gate}: {failures}/{attempts} "
            f"({rate:.2f}%)"
        )

    print("\nMEAN SPEED AT PRECEDING GATE CROSSING")
    for i, outcome in enumerate(OUTCOMES):
        count = int(total_hist[i].sum())
        if count:
            print(
                f"{outcome}: "
                f"{float(total_speed[i])/count:.3f} m/s "
                f"(n={count})"
            )

    output = Path(
        "results/validation/velocity_alignment_180m_baseline.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "checkpoint": checkpoint,
        "tracks": records,
        "aggregate_angle_hist": total_hist.cpu().tolist(),
        "aggregate_target_gate_hist": total_gate_hist.cpu().tolist(),
    }, indent=2))

    print("\nSAVED:", output)


if __name__ == "__main__":
    main()
