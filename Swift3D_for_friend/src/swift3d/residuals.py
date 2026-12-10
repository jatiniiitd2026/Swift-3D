from __future__ import annotations
from pathlib import Path
import numpy as np
import torch


class KNNResidualAcceleration:
    """Paper-inspired k=5 residual acceleration model (Eq. 11).

    Expected .npz keys:
      features: [M,D] (platform-state features + mass-normalized thrust)
      residual_accel: [M,3] body-frame acceleration residuals
      feature_mean, feature_std: [D]
    The paper reports 800-1000 samples and k=5. This implementation is GPU-friendly.
    """
    def __init__(self, path: str | Path, device: torch.device, k: int = 5):
        d = np.load(path)
        self.x = torch.tensor(d["features"], dtype=torch.float32, device=device)
        self.y = torch.tensor(d["residual_accel"], dtype=torch.float32, device=device)
        self.mean = torch.tensor(d.get("feature_mean", d["features"].mean(0)), dtype=torch.float32, device=device)
        self.std = torch.tensor(d.get("feature_std", d["features"].std(0)+1e-6), dtype=torch.float32, device=device)
        self.xn = (self.x-self.mean)/self.std.clamp_min(1e-6)
        self.k = min(k, self.x.shape[0])

    @torch.no_grad()
    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        q = (features-self.mean)/self.std.clamp_min(1e-6)
        dist = torch.cdist(q, self.xn)
        vals, idx = torch.topk(dist, self.k, largest=False, dim=-1)
        w = 1.0/(vals+1e-4); w = w/w.sum(-1,keepdim=True)
        neigh = self.y[idx]
        return (w[...,None]*neigh).sum(-2)


def build_residual_dataset(output_path: str | Path, state_features: np.ndarray,
                           commanded_thrust: np.ndarray, measured_accel: np.ndarray,
                           simulated_accel: np.ndarray):
    """Build the KNN dataset after synchronized real/simulator logging."""
    c = np.asarray(commanded_thrust).reshape(-1,1)
    x = np.concatenate([np.asarray(state_features), c], axis=1).astype(np.float32)
    y = (np.asarray(measured_accel)-np.asarray(simulated_accel)).astype(np.float32)
    mean=x.mean(0); std=x.std(0)+1e-6
    np.savez(output_path, features=x, residual_accel=y, feature_mean=mean, feature_std=std)
