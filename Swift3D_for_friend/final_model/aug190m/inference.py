"""Standalone deterministic inference for the frozen Swift3D policy (no simulator dependency).

    pol = FrozenPolicy("final_model/<name>")
    action = pol.act(raw_obs31)       # raw (un-normalised) 31-D observation -> 4-D action in [-1, 1]

Observation layout (31): position(3), velocity(3), rotation matrix row-major(9),
current-gate corners in body frame(12), previous action(4). No next-gate lookahead.
Action: [collective thrust, roll rate, pitch rate, yaw rate], tanh-squashed, deterministic (mean).
"""
import hashlib
from pathlib import Path
import torch
import torch.nn as nn


def _mlp(i, hidden, o, slope):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LeakyReLU(slope)]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class FrozenPolicy:
    def __init__(self, package_dir, device="cpu", verify_hash=True):
        p = Path(package_dir)
        ck_path = p / "checkpoint.pt"
        if verify_hash:
            want = (p / "CHECKPOINT_SHA256").read_text().split()[0]
            got = hashlib.sha256(ck_path.read_bytes()).hexdigest()
            if got != want:
                raise RuntimeError(f"checkpoint hash mismatch: {got} != {want}")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        ppo = ck["config"]["ppo"]
        self.actor = _mlp(31, list(ppo["hidden_sizes"]), 4, float(ppo["leaky_relu_slope"])).to(device)
        self.actor.load_state_dict({k[len("actor."):]: v for k, v in ck["model"].items() if k.startswith("actor.")})
        self.actor.eval()
        n = ck["normalizer"]
        self.mean, self.std = n["mean"].to(device), torch.sqrt(n["var"].to(device) + 1e-8)
        self.clip = float(n.get("clip", 10.0))
        self.device = device

    @torch.no_grad()
    def act(self, raw_obs):
        x = torch.as_tensor(raw_obs, dtype=torch.float32, device=self.device)
        squeeze = x.dim() == 1
        x = x[None] if squeeze else x
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        a = torch.tanh(self.actor(z))
        return a[0] if squeeze else a
