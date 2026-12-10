import json
from pathlib import Path

import torch

from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from train import get_device

N = 512

MODELS = {
    "baseline180m": "saved_models/swift3d_180m_baseline.pt",
    "augmented190m": "checkpoints/swift3d_190m_cw_augmented/final.pt",
}

TARGETS = {
    "00": (0,),
    "02": (2, 5),
}

FIELDS = (
    "passes", "frames",
    "initial_passes", "initial_frames",
    "transition_passes", "transition_frames",
    "horizontal_negative", "horizontal_positive",
    "below", "above", "both",
    "other_crashes", "timeouts",
)


@torch.no_grad()
def main():
    cfg0 = load_config("configs/eval_mixed_calibrated/mixed_00.yaml")
    device = get_device(cfg0.get("device", "auto"))
    p = cfg0["ppo"]
    records = []

    for model_name, checkpoint in MODELS.items():
        ck = torch.load(checkpoint, map_location=device)

        model = ActorCritic(
            hidden=tuple(p["hidden_sizes"]),
            slope=float(p["leaky_relu_slope"]),
        ).to(device)

        model.load_state_dict(ck["model"])
        model.eval()

        for track_id, gates in TARGETS.items():
            torch.manual_seed(20261122 + int(track_id))

            cfg = load_config(
                f"configs/eval_mixed_calibrated/mixed_{track_id}.yaml"
            )
            env = SwiftVecEnv(
                cfg, device, num_envs=N, training=False
            )

            if ck.get("normalizer") is not None:
                env.obs_norm.load_state_dict(ck["normalizer"])

            obs = env.observe(False)
            priv = env.privileged(obs)
            finished = torch.zeros(
                N, dtype=torch.bool, device=device
            )

            stats = {
                g: {
                    field: torch.zeros(
                        (), dtype=torch.long, device=device
                    )
                    for field in FIELDS
                }
                for g in gates
            }

            for _ in range(env.max_steps):
                active = ~finished
                target = env.gate_idx.clone()
                stage = env.gates_passed.clone()
                old_pos = env.state["pos"].clone()

                c, n, r, u, width, height, _ = (
                    env.track.gather(env.gate_idx)
                )

                action, _, _ = model.act(
                    obs, priv, deterministic=True
                )

                next_obs, next_priv, _, terminated, truncated, info = (
                    env.step(action)
                )

                new_lap = (
                    active
                    & ~terminated
                    & (info["gates_passed"] >= 7)
                )

                passed = active & info["gate_pass"] & ~terminated
                frame = active & info["gate_collision"] & terminated
                other = active & terminated & ~info["gate_collision"]
                timeout = (
                    active & truncated & ~terminated & ~new_lap
                )

                new_pos = env.state["pos"]

                prev_sd = ((old_pos - c) * n).sum(-1)
                delta_sd = ((new_pos - old_pos) * n).sum(-1)

                safe_delta = torch.where(
                    delta_sd.abs() > 1e-8,
                    delta_sd,
                    torch.ones_like(delta_sd),
                )

                alpha = (-prev_sd / safe_delta).clamp(0.0, 1.0)
                crossing = old_pos + alpha[:, None] * (
                    new_pos - old_pos
                )

                relative = crossing - c
                x = (relative * r).sum(-1)
                y = (relative * u).sum(-1)

                xmiss = x.abs() > (width / 2 - env.body_radius)
                ymiss = y.abs() > (height / 2 - env.body_radius)

                for g in gates:
                    s = stats[g]
                    at = target == g
                    gp = passed & at
                    gf = frame & at

                    s["passes"] += gp.sum()
                    s["frames"] += gf.sum()

                    s["initial_passes"] += (
                        gp & (stage == 0)
                    ).sum()
                    s["initial_frames"] += (
                        gf & (stage == 0)
                    ).sum()

                    s["transition_passes"] += (
                        gp & (stage >= 1)
                    ).sum()
                    s["transition_frames"] += (
                        gf & (stage >= 1)
                    ).sum()

                    s["horizontal_negative"] += (
                        gf & xmiss & ~ymiss & (x < 0)
                    ).sum()
                    s["horizontal_positive"] += (
                        gf & xmiss & ~ymiss & (x > 0)
                    ).sum()
                    s["below"] += (
                        gf & ~xmiss & ymiss & (y < 0)
                    ).sum()
                    s["above"] += (
                        gf & ~xmiss & ymiss & (y > 0)
                    ).sum()
                    s["both"] += (
                        gf & xmiss & ymiss
                    ).sum()

                    s["other_crashes"] += (other & at).sum()
                    s["timeouts"] += (timeout & at).sum()

                finished |= terminated | truncated | new_lap

                if finished.all():
                    break

                obs, priv = next_obs, next_priv

            for g in gates:
                counts = {
                    key: int(value.item())
                    for key, value in stats[g].items()
                }

                attempts = counts["passes"] + counts["frames"]
                rate = (
                    100 * counts["frames"] / attempts
                    if attempts else 0
                )

                classified = sum(
                    counts[key]
                    for key in (
                        "horizontal_negative",
                        "horizontal_positive",
                        "below", "above", "both",
                    )
                )

                record = {
                    "model": model_name,
                    "track": track_id,
                    "gate": g,
                    "episodes": N,
                    "frame_collision_rate_percent": rate,
                    "unclassified_frames": (
                        counts["frames"] - classified
                    ),
                    **counts,
                }
                records.append(record)

                print(
                    f"\n{model_name} | Track {track_id} | Gate {g}"
                )
                print(
                    f"Passes={counts['passes']} "
                    f"Frames={counts['frames']} "
                    f"Frame rate={rate:.2f}%"
                )
                print(
                    f"Initial: passes={counts['initial_passes']} "
                    f"frames={counts['initial_frames']}"
                )
                print(
                    f"Transition: passes={counts['transition_passes']} "
                    f"frames={counts['transition_frames']}"
                )
                print(
                    "Signed frame misses: "
                    f"H-={counts['horizontal_negative']} "
                    f"H+={counts['horizontal_positive']} "
                    f"Below={counts['below']} "
                    f"Above={counts['above']} "
                    f"Both={counts['both']} "
                    f"Unclassified={record['unclassified_frames']}",
                    flush=True,
                )

    output = Path(
        "results/validation/mixed_signed_collisions.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2))
    print("\nSAVED:", output)


if __name__ == "__main__":
    main()
