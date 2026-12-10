from __future__ import annotations
import torch


class RunningNormalizer:
    def __init__(self, dim: int, device: torch.device, clip: float = 10.0, eps: float = 1e-5):
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = torch.tensor(eps, device=device)
        self.clip = clip

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        batch_count = torch.tensor(float(x.shape[0]), device=x.device)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * self.count * batch_count / total
        self.mean = new_mean
        self.var = (m2 / total).clamp_min(1e-8)
        self.count = total

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-self.clip, self.clip)

    def state_dict(self):
        return {"mean": self.mean, "var": self.var, "count": self.count, "clip": self.clip}

    def load_state_dict(self, d):
        self.mean.copy_(d["mean"].to(self.mean.device))
        self.var.copy_(d["var"].to(self.var.device))
        self.count.copy_(d["count"].to(self.count.device))
        self.clip = float(d.get("clip", self.clip))
