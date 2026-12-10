"""Episode-level evaluation runner. Does NOT modify the simulator; it only observes SwiftVecEnv.

Per-episode outcome is a partition of four cases (first termination only, no auto-reset):
  lap_then_timeout   first lap completed, episode reached the step limit without crashing
  lap_then_crash     first lap completed, crashed later in the same episode   ("post-lap crash")
  crash_before_lap   crashed before completing the first lap                   ("pre-lap crash")
  timeout_no_lap     reached the step limit without crashing and without completing a lap

Conventions (mirroring src/swift3d/evaluation.py so legacy numbers are reproducible):
  * A lap is credited at the first step where gates_passed >= num_gates AND the env did not terminate on
    that same step. A gate "passed" on the crash step never completes a lap.
  * Lap time = step of lap completion * dt (time from spawn, spawn is 2-4 m before a random start gate).
  * gates_passed for crashed episodes excludes a gate credited on the crash step itself.
"""
from __future__ import annotations
import copy
import time
import torch

from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from .protocol import PROJECT_ROOT, CANONICAL_CONFIG

COMPARED_SECTIONS = ("sim", "vehicle", "observation", "robustness")

CRASH_TYPES = ("none", "gate_frame", "ground", "out_of_bounds", "nonfinite")


def canonical_config(track_file: str, config_path: str = CANONICAL_CONFIG) -> dict:
    cfg = load_config(PROJECT_ROOT / config_path)
    cfg = copy.deepcopy(cfg)
    cfg["track"] = {"file": track_file}
    return cfg


def sim_signature(cfg: dict) -> dict:
    return {k: cfg.get(k) for k in COMPARED_SECTIONS}


class LoadedPolicy:
    """Deterministic actor with the checkpoint's own frozen normalizer."""

    def __init__(self, ckpt_path: str, device, wrapper: str | None = None):
        ck = torch.load(PROJECT_ROOT / ckpt_path, map_location=device, weights_only=False)
        p = ck["config"]["ppo"]
        self.model = ActorCritic(hidden=tuple(p["hidden_sizes"]), slope=float(p["leaky_relu_slope"])).to(device)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.normalizer = ck["normalizer"]
        self.train_config = ck["config"]
        self.step = int(ck.get("step", -1))
        self.wrapper = wrapper
        if wrapper == "mirror_x":
            from diagnose_mirror_policy import MirroredPolicy   # the exact transform used for the 44.02% result
            self.actor = MirroredPolicy(self.model, self.normalizer, device)
        elif wrapper is None:
            self.actor = self.model
        else:
            raise ValueError(wrapper)

    @torch.no_grad()
    def act(self, obs, priv):
        action, _, _ = self.actor.act(obs, priv, deterministic=True)
        return action


@torch.no_grad()
def run_episodes(policy: LoadedPolicy, track_file: str, seed, episodes: int, device,
                 config_path: str = CANONICAL_CONFIG) -> dict:
    """Run `episodes` parallel episodes on one track with one evaluation seed. Returns per-episode tensors."""
    cfg = canonical_config(track_file, config_path)
    if seed != "legacy":
        torch.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))
    t0 = time.time()
    env = SwiftVecEnv(cfg, device, num_envs=episodes, training=False)
    env.obs_norm.load_state_dict(policy.normalizer)
    G = env.track.num_gates
    n = episodes
    obs = env.observe(False)
    priv = env.privileged(obs)
    start_gate = env.gate_idx.clone()

    finished = torch.zeros(n, dtype=torch.bool, device=device)
    lap_step = torch.full((n,), -1, dtype=torch.long, device=device)
    end_step = torch.zeros(n, dtype=torch.long, device=device)
    crashed = torch.zeros(n, dtype=torch.bool, device=device)
    timed_out = torch.zeros(n, dtype=torch.bool, device=device)
    crash_type = torch.zeros(n, dtype=torch.long, device=device)
    gates = torch.zeros(n, dtype=torch.long, device=device)
    ret = torch.zeros(n, device=device)
    wmin, wmax = env.world_min, env.world_max

    for _ in range(env.max_steps):
        action = policy.act(obs, priv)
        obs, priv, _, terminated, truncated, info = env.step(action)
        active = ~finished
        new_lap = active & (~terminated) & (lap_step < 0) & (info["gates_passed"] >= G)
        lap_step[new_lap] = info["episode_steps"][new_lap]

        newly = active & (terminated | truncated)
        if newly.any():
            pos = env.state["pos"]
            nonfinite = ~torch.isfinite(pos).all(-1)
            ground = pos[:, 2] < wmin[2]
            outside = (pos < wmin).any(-1) | (pos > wmax).any(-1)
            ctype = torch.where(info["gate_collision"], 1,
                    torch.where(nonfinite, 4, torch.where(ground, 2, torch.where(outside, 3, 0))))
            nc = newly & terminated
            crashed[nc] = True
            crash_type[nc] = ctype[nc]
            nt = newly & truncated & ~terminated
            timed_out[nt] = True
            end_step[newly] = info["episode_steps"][newly]
            g = info["gates_passed"] - (info["gate_pass"] & terminated).long()
            gates[newly] = g[newly]
            ret[newly] = info["episode_return"][newly]
        finished |= terminated | truncated
        if finished.all():
            break
    if not finished.all():
        raise RuntimeError("episodes unfinished after max_steps")
    if device.type == "cuda":
        torch.cuda.synchronize()
    runtime = time.time() - t0

    lap = lap_step >= 0
    outcome = torch.full((n,), -1, dtype=torch.long, device=device)
    outcome[lap & timed_out] = 0
    outcome[lap & crashed] = 1
    outcome[~lap & crashed] = 2
    outcome[~lap & timed_out] = 3
    assert (outcome >= 0).all()
    return {
        "num_gates": G, "dt": env.dt, "max_steps": env.max_steps, "runtime_s": runtime,
        "start_gate": start_gate.cpu(), "lap_step": lap_step.cpu(), "end_step": end_step.cpu(),
        "outcome": outcome.cpu(), "crash_type": crash_type.cpu(), "gates_passed": gates.cpu(),
        "episode_return": ret.cpu(),
    }


OUTCOME_NAMES = ("lap_then_timeout", "lap_then_crash", "crash_before_lap", "timeout_no_lap")
