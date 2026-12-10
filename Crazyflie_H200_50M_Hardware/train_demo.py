"""Train and evaluate the deadline Crazyflie curriculum. Simulation only."""
import argparse
import json
import math
from pathlib import Path
import signal
import time

import torch

from train import get_device, seed_all
from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from src.swift3d.ppo import Rollout, ppo_update


def make_env(cfg, device, stage, n, training, direction=None):
    config = {**cfg, "track": dict(cfg["track"]), "demo": dict(cfg["demo"])}
    if stage > 0:
        course = "double" if stage == 1 else "loop"
        split = "train" if training else "val"
        paths = [f"tracks/demo/{course}_{split}_{d}.yaml" for d in ("ccw", "cw")]
        config["track"] = {"file": paths[0 if direction == "ccw" else 1]}
        if training:
            config["track"]["train_files"] = paths + [
                f"tracks/demo/{course}_offset_{d}.yaml" for d in ("ccw", "cw")
            ]
    config["demo"]["fixed_start"] = stage == 1
    config["demo"]["target_laps"] = 2 if stage >= 3 else 1
    if stage > 0:
        config["demo"]["time_cost"] = 0.08
    if stage >= 4:
        config["demo"]["max_speed"] = 1.7
        config["demo"]["time_cost"] = 0.12
        config["robustness"] = dict(domain_randomization=True, mass_scale_range=[0.95, 1.05],
                                    thrust_scale_range=[0.93, 1.05], motor_tau_scale_range=[0.8, 1.2],
                                    drag_scale_range=[0.8, 1.2])
    return SwiftVecEnv(config, device, n, training)


@torch.no_grad()
def validate(model, cfg, device, stage, normalizer, count):
    results = {}
    for direction in (("ccw",) if stage == 0 else ("ccw", "cw")):
        env = make_env(cfg, device, stage, count, False, direction)
        env.obs_norm.load_state_dict(normalizer)
        active = torch.ones(env.n, dtype=torch.bool, device=device)
        completed = torch.zeros_like(active)
        crashed = torch.zeros_like(active)
        lap_step = torch.zeros_like(env.steps)
        passes = torch.zeros_like(env.steps)
        clearance = torch.full((env.n,), torch.inf, device=device)
        obs = env.observe()
        for step in range(1, env.max_steps + 1):
            obs, _, _, terminated, truncated, info = env.step(torch.tanh(model.actor(obs)))
            passes += active & info["gate_pass"]
            clearance = torch.where(active, info["episode_gate_margin_min"], clearance)
            first_lap = active & ~info["crash"] & (lap_step == 0) & (env.gates_passed >= env.track.num_gates)
            lap_step[first_lap] = step
            completed |= active & info["complete"]
            crashed |= active & info["crash"]
            active &= ~(terminated | truncated)
            if not active.any():
                break
        lap_time = lap_step[lap_step > 0].float() * env.dt
        results[direction] = {
            "task_success": completed.float().mean().item(),
            "first_lap": (lap_step > 0).float().mean().item(),
            "mean_gate_passes": passes.float().mean().item(),
            "crash": crashed.float().mean().item(),
            "mean_completed_laps": (passes // env.track.num_gates).float().mean().item(),
            "min_clearance_m": clearance[torch.isfinite(clearance)].min().item()
            if torch.isfinite(clearance).any() else None,
            "median_lap_s": lap_time.median().item() if lap_time.numel() else None,
        }
    return results


def atomic_save(state, path):
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/demo_crazyflie.yaml")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=500_000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warm-start", type=Path)
    args = parser.parse_args()
    if args.resume and args.warm_start:
        parser.error("Choose one initialization path")
    if args.warm_start and args.steps > 3_000_000:
        parser.error("Warm-start screening budget is capped at 3M interactions")
    cfg = load_config(args.config)
    device = get_device(args.device)
    seed_all(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(2)
    elif device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    fd = (args.out / ".lock").open("a")
    import fcntl
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (args.out / "latest.pt").exists() and (
        not args.resume or args.resume.resolve() != (args.out / "latest.pt").resolve()
    ):
        parser.error("Existing run requires resuming its latest.pt")
    model = ActorCritic(obs_dim=43, priv_dim=58).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["ppo"]["learning_rate"])
    step, stage, best = 0, 0, ()
    restored = None
    if args.resume:
        restored = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(restored["model"])
        optimizer.load_state_dict(restored["optimizer"])
        step, stage, best = restored["step"], restored["stage"], restored["best"]
        if restored.get("warm_start") and args.steps > 3_000_000:
            parser.error("Warm-start screening budget is capped at 3M interactions")
        torch.set_rng_state(restored["cpu_rng"])
        if device.type == "cuda" and restored.get("device_rng") is not None:
            torch.cuda.set_rng_state(restored["device_rng"], device)
    elif args.warm_start:
        baseline = torch.load(args.warm_start, map_location="cpu", weights_only=False)
        actor = {name.removeprefix("actor."): value for name, value in baseline["model"].items()
                 if name.startswith("actor.")}
        first = model.actor[0].weight.detach().cpu().clone()
        first[:, :31] = actor["0.weight"]
        first[:, 31:] = 0
        actor["0.weight"] = first
        model.actor.load_state_dict(actor)
    else:
        # Center the fresh policy near hover while retaining stochastic exploration.
        vehicle = cfg["vehicle"]
        hover = 2.0 * vehicle["mass"] * 9.81 / vehicle["max_total_thrust"] - 1.0
        with torch.no_grad():
            model.actor[-1].weight.mul_(0.1)
            model.actor[-1].bias.zero_()
            model.actor[-1].bias[0] = math.atanh(hover)
    env = make_env(cfg, device, stage, args.envs, True)
    if restored:
        env.obs_norm.load_state_dict(restored["normalizer"])
    elif args.warm_start:
        norm = baseline["normalizer"]
        env.obs_norm.mean[:31] = norm["mean"]
        env.obs_norm.var[:31] = norm["var"]
        env.obs_norm.count.fill_(float(args.envs * 8))
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    next_eval = step + args.eval_every
    obs = env.observe(update_normalizer=True)
    priv = env.privileged(obs)
    print(json.dumps({"device": str(device), "envs": env.n, "stage": stage, "step": step}), flush=True)
    while step + env.n <= args.steps and not stop:
        start = time.perf_counter()
        actor_eval_due = False
        length = min(cfg["ppo"]["rollout_steps"], (args.steps - step) // env.n)
        transitions = [[] for _ in range(9)]
        for _ in range(length):
            with torch.no_grad():
                action, logp, value = model.act(obs, priv)
                next_obs, next_priv, reward, terminated, truncated, _ = env.step(action)
                done = terminated | truncated
                fields = (obs, priv, action, logp, value, reward, done, terminated, model.value(next_priv))
                for bucket, field in zip(transitions, fields):
                    bucket.append(field)
                if done.any():
                    env.reset(done)
                    next_obs = env.observe(update_normalizer=True)
                    next_priv = env.privileged(next_obs)
                obs, priv = next_obs, next_priv
        rollout = Rollout(*(torch.stack(bucket) for bucket in transitions))
        stats = ppo_update(model, optimizer, rollout, cfg)
        interactions = length * env.n
        step += interactions
        print(json.dumps({"step": step, "stage": stage, "steps_per_second": round(interactions / (time.perf_counter()-start)), **stats}), flush=True)
        if step >= next_eval or step + env.n > args.steps or stop:
            actor_eval_due = not stop
            next_eval = step + args.eval_every
        if actor_eval_due or stop:
            best_now = False
            promoted = False
            if actor_eval_due:
                # Use common validation starts, without changing the learning RNG.
                devices = [torch.cuda.current_device()] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(1200)
                    metrics = validate(model, cfg, device, stage, env.obs_norm.state_dict(), args.eval_count)
                success = min(m["task_success"] for m in metrics.values())
                crash = max(m["crash"] for m in metrics.values())
                worst_time = max(m["median_lap_s"] or float("inf") for m in metrics.values())
                score = (stage, success, -crash, -worst_time)
                print(json.dumps({"step": step, "stage": stage, "validation": metrics}), flush=True)
                best_now = score > best
                if best_now:
                    best = score
                promoted = stage < 4 and success >= (0.95, 0.90, 0.90, 0.85)[stage] and crash <= 0.08
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "normalizer": env.obs_norm.state_dict(), "step": step, "stage": stage,
                     "best": best, "config": cfg, "cpu_rng": torch.get_rng_state(),
                     "device_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                     "warm_start": bool(args.warm_start or (restored and restored.get("warm_start")))}
            if best_now:
                atomic_save(state, args.out / f"best_stage{stage}.pt")
            if promoted:
                stage += 1
                state["stage"] = stage
                env = make_env(cfg, device, stage, args.envs, True)
                env.obs_norm.load_state_dict(state["normalizer"])
                obs = env.observe(update_normalizer=True)
                priv = env.privileged(obs)
            atomic_save(state, args.out / "latest.pt")


if __name__ == "__main__":
    main()
