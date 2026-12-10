import argparse
import json
import torch

from src.swift3d.config import load_config
from src.swift3d.networks import ActorCritic
from src.swift3d.evaluation import evaluate


class MirroredPolicy:
    def __init__(self, model, normalizer, device):
        self.model = model
        self.mean = normalizer["mean"].to(device)
        self.std = torch.sqrt(normalizer["var"].to(device) + 1e-8)
        self.clip = float(normalizer.get("clip", 10.0))

        idx = torch.arange(31, device=device)
        sign = torch.ones(31, device=device)

        # World X reflection: position and velocity
        sign[0] = -1
        sign[3] = -1

        # Rotation: R_mirror = S @ R @ T
        S = [-1, 1, 1]
        T = [1, -1, 1]
        for i in range(3):
            for j in range(3):
                sign[6 + 3*i + j] = S[i] * T[j]

        # Gate corners: reflection swaps left/right ordering
        for corner, other in enumerate((1, 0, 3, 2)):
            for axis in range(3):
                idx[15 + 3*corner + axis] = 15 + 3*other + axis
                sign[15 + 3*corner + axis] = T[axis]

        # Previous action: thrust, roll, pitch, yaw
        sign[27:31] = torch.tensor([1, -1, 1, -1], device=device)

        self.idx = idx
        self.sign = sign
        self.action_sign = torch.tensor(
            [1, -1, 1, -1], device=device
        )

    def act(self, obs, priv, deterministic=True):
        # Undo CW observation normalization
        raw = obs * self.std + self.mean

        # Convert to equivalent CCW observation
        ccw_raw = raw[:, self.idx] * self.sign

        # Apply the original model's normalization
        ccw_obs = ((ccw_raw - self.mean) / self.std).clamp(
            -self.clip, self.clip
        )

        action, logp, value = self.model.act(
            ccw_obs, priv, deterministic=deterministic
        )

        # Convert CCW action back to CW coordinates
        return action * self.action_sign, logp, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg = load_config(args.config)
    p = cfg["ppo"]

    model = ActorCritic(
        hidden=tuple(p["hidden_sizes"]),
        slope=float(p["leaky_relu_slope"])
    ).to(device)

    checkpoint = torch.load(
        "saved_models/swift3d_180m_baseline.pt",
        map_location=device,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    wrapped = MirroredPolicy(
        model, checkpoint["normalizer"], device
    )

    metrics = evaluate(
        wrapped, cfg, device,
        normalizer_state=checkpoint["normalizer"],
        episodes=512
    )

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
