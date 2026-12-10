import json
from pathlib import Path
import torch

from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from train import get_device

N = 512

@torch.no_grad()
def main():
    cfg0 = load_config("configs/eval_additional/baseline180m_00.yaml")
    device = get_device(cfg0.get("device", "auto"))
    ck = torch.load(
        "saved_models/swift3d_180m_baseline.pt",
        map_location=device
    )

    p = cfg0["ppo"]
    model = ActorCritic(
        hidden=tuple(p["hidden_sizes"]),
        slope=float(p["leaky_relu_slope"])
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    edges = torch.tensor([5., 7., 9., 11.], device=device)
    total = torch.zeros((2, 5), dtype=torch.long, device=device)
    speed_total = torch.zeros(2, device=device)
    miss_total = torch.zeros(3, dtype=torch.long, device=device)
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

        counts = torch.zeros((2, 5), dtype=torch.long, device=device)
        speeds = torch.zeros(2, device=device)
        misses = torch.zeros(3, dtype=torch.long, device=device)
        sides = torch.zeros(4, dtype=torch.long, device=device)

        for _ in range(env.max_steps):
            active = ~finished
            before = env.gates_passed.clone()
            old_pos = env.state["pos"].clone()

            c, n, r, u, width, height, _ = env.track.gather(
                env.gate_idx
            )

            action, _, _ = model.act(
                obs, priv, deterministic=True
            )
            next_obs, next_priv, _, terminated, truncated, info = (
                env.step(action)
            )

            eligible = active & (before >= 1) & (before < 7)
            passed = eligible & info["gate_pass"] & ~terminated
            frame = eligible & info["gate_collision"] & terminated

            new_pos = env.state["pos"]
            prev_sd = ((old_pos - c) * n).sum(-1)
            curr_sd = ((new_pos - c) * n).sum(-1)
            alpha = (
                -prev_sd / (curr_sd - prev_sd).clamp_min(1e-6)
            ).clamp(0., 1.)

            crossing = old_pos + alpha[:, None] * (
                new_pos - old_pos
            )
            relative = crossing - c

            x_signed = (relative * r).sum(-1)
            y_signed = (relative * u).sum(-1)
            xoff = x_signed.abs()
            yoff = y_signed.abs()

            xmiss = xoff > (width / 2 - env.body_radius)
            ymiss = yoff > (height / 2 - env.body_radius)

            misses[0] += (frame & xmiss & ~ymiss).sum()
            misses[1] += (frame & ~xmiss & ymiss).sum()
            misses[2] += (frame & xmiss & ymiss).sum()

            sides[0] += (frame & xmiss & ~ymiss & (x_signed < 0)).sum()
            sides[1] += (frame & xmiss & ~ymiss & (x_signed > 0)).sum()
            sides[2] += (frame & ~xmiss & ymiss & (y_signed < 0)).sum()
            sides[3] += (frame & ~xmiss & ymiss & (y_signed > 0)).sum()

            speed = torch.linalg.vector_norm(
                env.state["vel"], dim=-1
            )

            for outcome, mask in enumerate((passed, frame)):
                bins = torch.bucketize(speed[mask], edges)
                counts[outcome] += torch.bincount(
                    bins, minlength=5
                )
                speeds[outcome] += speed[mask].sum()

            first_lap = (
                active & ~terminated &
                (info["gates_passed"] >= 7)
            )
            finished |= terminated | truncated | first_lap

            if finished.all():
                break

            obs, priv = next_obs, next_priv

        total += counts
        speed_total += speeds
        miss_total += misses

        npass = int(counts[0].sum())
        nframe = int(counts[1].sum())
        rate = 100 * nframe / max(npass + nframe, 1)

        records.append({
            "track": track_id,
            "passes": npass,
            "frame_collisions": nframe,
            "frame_collision_rate": rate,
            "misses_horizontal_vertical_both": misses.cpu().tolist(),
            "signed_sides": sides.cpu().tolist()
        })

        print(
            f"Track {track_id:02d}: "
            f"frame collision rate={rate:.2f}% "
            f"({nframe}/{npass+nframe})",
            flush=True
        )

    print("\nSIGNED COLLISION DIRECTIONS")
    print(f"{'Track':<7} {'Left':>7} {'Right':>7} {'Below':>7} {'Above':>7}")
    for rec in records:
        left, right, below, above = rec["signed_sides"]
        print(f"{rec['track']:02d} {left:7d} {right:7d} {below:7d} {above:7d}")

    print("\nFRAME COLLISION LOCATION")
    for label, count in zip(
        ("Horizontal only", "Vertical only", "Both"),
        miss_total.cpu().tolist()
    ):
        print(f"{label}: {count}")

    print("\nCROSSING SPEED VS FRAME COLLISION")
    print(f"{'Speed':<12} {'Passes':>9} {'Frames':>9} {'Frame rate':>12}")

    labels = ["<5", "5-7", "7-9", "9-11", ">=11"]
    for j, label in enumerate(labels):
        passed = int(total[0, j])
        frame = int(total[1, j])
        rate = 100 * frame / max(passed + frame, 1)
        print(
            f"{label:<12} {passed:>9} {frame:>9} {rate:>11.2f}%"
        )

    print("\nMEAN SPEED AT GATE PLANE")
    for k, label in enumerate(("Successful pass", "Frame collision")):
        count = int(total[k].sum())
        print(f"{label}: {float(speed_total[k])/max(count,1):.3f} m/s")

    output = Path(
        "results/validation/signed_frame_collisions_180m_baseline.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "tracks": records,
        "speed_histogram": total.cpu().tolist(),
        "misses_horizontal_vertical_both": miss_total.cpu().tolist()
    }, indent=2))
    print("\nSAVED:", output)

if __name__ == "__main__":
    main()
