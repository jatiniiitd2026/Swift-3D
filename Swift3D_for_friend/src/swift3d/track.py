from __future__ import annotations
from pathlib import Path
import yaml
import torch
from .math3d import normalize


class Track:
    def __init__(self, path: str | Path, device: torch.device):
        with Path(path).open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        gates = data["gates"]
        self.center = torch.tensor([g["center"] for g in gates], dtype=torch.float32, device=device)
        normals = torch.tensor([g["normal"] for g in gates], dtype=torch.float32, device=device)
        self.normal = normalize(normals)
        raw_up = normalize(torch.tensor([g["up"] for g in gates], dtype=torch.float32, device=device))
        right = torch.cross(self.normal, raw_up, dim=-1)
        invalid = (normals.norm(dim=-1) < 1e-6) | (right.norm(dim=-1) < 1e-6)
        if invalid.any() or not torch.isfinite(self.normal).all() or not torch.isfinite(raw_up).all():
            raise ValueError(f"Invalid gate normal or up axis in {path}")
        self.right = normalize(right)
        self.up = normalize(torch.cross(self.right, self.normal, dim=-1))
        self.width = torch.tensor([g["width"] for g in gates], dtype=torch.float32, device=device)
        self.height = torch.tensor([g["height"] for g in gates], dtype=torch.float32, device=device)
        self.num_gates = len(gates)
        corners = []
        for i in range(self.num_gates):
            c, r, u = self.center[i], self.right[i], self.up[i]
            hw, hh = self.width[i]/2, self.height[i]/2
            corners.append(torch.stack((c-r*hw-u*hh, c+r*hw-u*hh, c+r*hw+u*hh, c-r*hw+u*hh)))
        self.corners = torch.stack(corners, dim=0)

    def gather(self, gate_idx: torch.Tensor):
        idx = gate_idx % self.num_gates
        return (
            self.center[idx], self.normal[idx], self.right[idx], self.up[idx],
            self.width[idx], self.height[idx], self.corners[idx]
        )


class MultiTrack:
    """Multiple equal-length tracks with one track assigned per environment."""

    def __init__(self, paths, device, num_envs):
        if not paths:
            raise ValueError("At least one training track is required")

        tracks = [Track(path, device) for path in paths]
        counts = {track.num_gates for track in tracks}

        if len(counts) != 1:
            raise ValueError("All training tracks must have the same gate count")

        self.num_gates = tracks[0].num_gates
        self.num_tracks = len(tracks)
        self.device = device
        self.num_envs = num_envs

        for name in ("center", "normal", "right", "up",
                     "width", "height", "corners"):
            setattr(self, name, torch.stack(
                [getattr(track, name) for track in tracks], dim=0
            ))

        self.track_idx = torch.zeros(
            num_envs, dtype=torch.long, device=device
        )

    def reset_tracks(self, ids):
        self.track_idx[ids] = torch.randint(
            self.num_tracks, (ids.numel(),), device=self.device
        )

    def gather(self, gate_idx, env_ids=None):
        if env_ids is None:
            if gate_idx.shape[0] != self.num_envs:
                raise ValueError("env_ids required for partial batches")
            track_idx = self.track_idx
        else:
            track_idx = self.track_idx[env_ids]

        idx = gate_idx % self.num_gates

        return tuple(
            getattr(self, name)[track_idx, idx]
            for name in ("center", "normal", "right", "up",
                         "width", "height", "corners")
        )
