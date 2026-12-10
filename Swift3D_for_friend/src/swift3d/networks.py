from __future__ import annotations
import math
import torch
import torch.nn as nn


def mlp(in_dim: int, hidden: list[int], out_dim: int, slope: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LeakyReLU(slope)]
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=31, priv_dim=46, act_dim=4, hidden=(128,128), slope=0.2):
        super().__init__()
        self.actor = mlp(obs_dim, list(hidden), act_dim, slope)
        self.critic = mlp(priv_dim, list(hidden), 1, slope)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.7))

    def _dist(self, obs: torch.Tensor):
        mean = self.actor(obs)
        log_std = self.log_std.clamp(-5.0, 1.5)
        std = log_std.exp().expand_as(mean)
        return mean, std

    @staticmethod
    def _atanh(x: torch.Tensor):
        x = x.clamp(-0.999999, 0.999999)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def act(self, obs: torch.Tensor, privileged: torch.Tensor, deterministic=False):
        mean, std = self._dist(obs)
        if deterministic:
            z = mean
        else:
            z = mean + std * torch.randn_like(mean)
        action = torch.tanh(z)
        logp_normal = -0.5 * (((z-mean)/std).square() + 2*torch.log(std) + math.log(2*math.pi))
        logp = (logp_normal - torch.log(1-action.square()+1e-6)).sum(-1)
        value = self.critic(privileged).squeeze(-1)
        return action, logp, value

    def evaluate_actions(self, obs: torch.Tensor, privileged: torch.Tensor, action: torch.Tensor):
        mean, std = self._dist(obs)
        z = self._atanh(action)
        logp_normal = -0.5 * (((z-mean)/std).square() + 2*torch.log(std) + math.log(2*math.pi))
        logp = (logp_normal - torch.log(1-action.square()+1e-6)).sum(-1)
        entropy = (torch.log(std) + 0.5*math.log(2*math.pi*math.e)).sum(-1)
        value = self.critic(privileged).squeeze(-1)
        return logp, entropy, value

    def value(self, privileged: torch.Tensor):
        return self.critic(privileged).squeeze(-1)
