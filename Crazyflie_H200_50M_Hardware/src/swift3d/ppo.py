from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class Rollout:
    obs: torch.Tensor
    priv: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    values: torch.Tensor
    rewards: torch.Tensor
    done: torch.Tensor
    terminated: torch.Tensor
    next_values: torch.Tensor

    def advantages_returns(self, gamma: float, lam: float):
        T, N = self.rewards.shape
        adv = torch.zeros_like(self.rewards)
        last = torch.zeros(N, device=self.rewards.device)
        for t in reversed(range(T)):
            # True terminations have no bootstrap. Time limits do bootstrap.
            bootstrap_mask = 1.0 - self.terminated[t].float()
            delta = self.rewards[t] + gamma * bootstrap_mask * self.next_values[t] - self.values[t]
            # Do not propagate GAE across any episode reset.
            continue_mask = 1.0 - self.done[t].float()
            last = delta + gamma * lam * continue_mask * last
            adv[t] = last
        returns = adv + self.values
        return adv, returns


def ppo_update(model, optimizer, rollout: Rollout, cfg: dict):
    p = cfg["ppo"]
    adv, returns = rollout.advantages_returns(float(p["gamma"]), float(p["gae_lambda"]))
    T, N = rollout.rewards.shape
    B = T*N
    obs = rollout.obs.reshape(B, -1)
    priv = rollout.priv.reshape(B, -1)
    actions = rollout.actions.reshape(B, -1)
    old_logp = rollout.logp.reshape(B)
    old_values = rollout.values.reshape(B)
    adv = adv.reshape(B)
    returns = returns.reshape(B)
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    mb = min(int(p["minibatch_size"]), B)
    clip = float(p["clip_ratio"])
    stats = {"policy_loss":0.0,"value_loss":0.0,"entropy":0.0,"kl":0.0,"clipfrac":0.0,"updates":0}
    stop = False
    for _ in range(int(p["update_epochs"])):
        perm = torch.randperm(B, device=obs.device)
        for start in range(0, B, mb):
            idx = perm[start:start+mb]
            logp, ent, value = model.evaluate_actions(obs[idx], priv[idx], actions[idx])
            ratio = torch.exp(logp - old_logp[idx])
            s1 = ratio * adv[idx]
            s2 = ratio.clamp(1.0-clip, 1.0+clip) * adv[idx]
            policy_loss = -torch.minimum(s1, s2).mean()

            # Clipped value objective.
            v_clip = old_values[idx] + (value-old_values[idx]).clamp(-clip, clip)
            v_loss1 = (value-returns[idx]).square()
            v_loss2 = (v_clip-returns[idx]).square()
            value_loss = 0.5 * torch.maximum(v_loss1, v_loss2).mean()
            entropy = ent.mean()
            loss = policy_loss + float(p["value_coef"])*value_loss - float(p["entropy_coef"])*entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(p["max_grad_norm"]))
            optimizer.step()

            with torch.no_grad():
                kl = (old_logp[idx] - logp).mean().abs()
                clipfrac = ((ratio-1.0).abs() > clip).float().mean()
            stats["policy_loss"] += float(policy_loss.detach())
            stats["value_loss"] += float(value_loss.detach())
            stats["entropy"] += float(entropy.detach())
            stats["kl"] += float(kl)
            stats["clipfrac"] += float(clipfrac)
            stats["updates"] += 1
            if float(kl) > float(p.get("target_kl", 1e9)):
                stop = True
                break
        if stop:
            break
    k = max(stats.pop("updates"), 1)
    return {key: val/k for key,val in stats.items()}
