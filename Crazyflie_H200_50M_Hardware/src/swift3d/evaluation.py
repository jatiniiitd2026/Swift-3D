from __future__ import annotations
import torch
from .env import SwiftVecEnv


@torch.no_grad()
def evaluate(model, cfg: dict, device: torch.device, normalizer_state=None, episodes: int | None=None):
    n = int(episodes or cfg["ppo"].get("eval_episodes", 512))
    env = SwiftVecEnv(cfg, device, num_envs=n, training=False)
    if normalizer_state is not None:
        env.obs_norm.load_state_dict(normalizer_state)
    obs = env.observe(False)
    priv = env.privileged(obs)
    finished = torch.zeros(n, dtype=torch.bool, device=device)
    final_return = torch.zeros(n, device=device)
    final_steps = torch.zeros(n, device=device)
    final_gates = torch.zeros(n, device=device)
    crashed = torch.zeros(n, dtype=torch.bool, device=device)
    first_lap_step = torch.full((n,), -1, dtype=torch.long, device=device)
    margin_sum = torch.zeros(n, device=device)
    margin_count = torch.zeros(n, device=device)
    margin_min = torch.full((n,), float("inf"), device=device)

    for _ in range(env.max_steps):
        action, _, _ = model.act(obs, priv, deterministic=True)
        next_obs, next_priv, _, terminated, truncated, info = env.step(action)
        new_lap = (~finished) & (~terminated) & (first_lap_step < 0) & (info["gates_passed"] >= env.track.num_gates)
        first_lap_step[new_lap] = info["episode_steps"][new_lap]
        done = terminated | truncated
        newly = done & (~finished)
        final_return[newly] = info["episode_return"][newly]
        final_steps[newly] = info["episode_steps"][newly].float()
        final_gates[newly] = info["gates_passed"][newly].float()
        crashed[newly] = terminated[newly]
        margin_sum[newly] = info["episode_gate_margin_sum"][newly]
        margin_count[newly] = info["episode_gate_count"][newly]
        margin_min[newly] = info["episode_gate_margin_min"][newly]
        finished |= done
        if finished.all():
            break
        # Keep completed episodes inert by feeding zero action; metrics already frozen.
        obs, priv = next_obs, next_priv

    success = first_lap_step >= 0
    valid_margin = margin_count > 0
    metrics = {
        "episodes": n,
        "mean_return": float(final_return.mean()),
        "std_return": float(final_return.std(unbiased=False)),
        "crash_rate": float(crashed.float().mean()),
        "one_lap_completion_rate": float(success.float().mean()),
        "mean_gates_passed": float(final_gates.mean()),
        "mean_first_lap_time_s": float((first_lap_step[success].float()*env.dt).mean()) if success.any() else None,
        "mean_gate_margin_m": float((margin_sum[valid_margin]/margin_count[valid_margin]).mean()) if valid_margin.any() else None,
        "min_gate_margin_m": float(margin_min[valid_margin].min()) if valid_margin.any() else None,
    }
    return metrics
