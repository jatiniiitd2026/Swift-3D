from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            print("TensorBoard not installed; training will continue without TensorBoard logging.")
        def add_scalar(self, *args, **kwargs): pass
        def close(self): pass

from src.swift3d.config import load_config
from src.swift3d.env import SwiftVecEnv
from src.swift3d.networks import ActorCritic
from src.swift3d.ppo import Rollout, ppo_update
from src.swift3d.evaluation import evaluate


def get_device(name: str):
    if name == "auto":
        if torch.cuda.is_available(): return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def save_checkpoint(path, model, optimizer, env, step, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
        "normalizer": env.obs_norm.state_dict(), "config": cfg,
    }, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/swift_base.yaml")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=None, help="Override total environment interactions")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg.get("device", "auto"))
    seed_all(int(cfg["seed"]))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"Device: {device}; CUDA: {torch.cuda.get_device_name(0) if device.type=='cuda' else 'n/a'}")

    env = SwiftVecEnv(cfg, device, training=True)
    p = cfg["ppo"]
    model = ActorCritic(hidden=tuple(p["hidden_sizes"]), slope=float(p["leaky_relu_slope"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(p["learning_rate"]))
    step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"]); optimizer.load_state_dict(ckpt["optimizer"])
        env.obs_norm.load_state_dict(ckpt["normalizer"]); step = int(ckpt["step"])
        print(f"Resumed from step {step:,}")

    root = Path(cfg["_project_root"])
    run_dir = root / "logs" / cfg["run_name"]
    ckpt_dir = root / "checkpoints" / cfg["run_name"]
    writer = SummaryWriter(str(run_dir))
    total_steps = int(args.steps or p["total_env_steps"])
    save_every = int(p["save_every_steps"]); eval_every = int(p["eval_every_steps"])
    next_save = ((step//save_every)+1)*save_every
    next_eval = ((step//eval_every)+1)*eval_every

    obs = env.observe(update_normalizer=True); priv = env.privileged(obs)
    recent_returns=[]; recent_gates=[]; recent_crash=[]
    while step < total_steps:
        O=[]; P=[]; A=[]; LP=[]; V=[]; R=[]; D=[]; TERM=[]; NV=[]
        for _ in range(int(p["rollout_steps"])):
            with torch.no_grad():
                action, logp, value = model.act(obs, priv, deterministic=False)
            next_obs, next_priv, reward, terminated, truncated, info = env.step(action)
            done = terminated | truncated
            with torch.no_grad():
                next_value = model.value(next_priv)
            O.append(obs); P.append(priv); A.append(action); LP.append(logp); V.append(value)
            R.append(reward); D.append(done); TERM.append(terminated); NV.append(next_value)
            if done.any():
                ids = torch.where(done)[0]
                recent_returns += info["episode_return"][ids].detach().cpu().tolist()
                recent_gates += info["gates_passed"][ids].detach().cpu().tolist()
                recent_crash += terminated[ids].float().detach().cpu().tolist()
                env.reset(done)
                next_obs = env.observe(update_normalizer=True)
                next_priv = env.privileged(next_obs)
            obs, priv = next_obs, next_priv

        roll = Rollout(*(torch.stack(x) for x in (O,P,A,LP,V,R,D,TERM,NV)))
        stats = ppo_update(model, optimizer, roll, cfg)
        batch_steps = int(p["rollout_steps"]) * env.n
        step += batch_steps
        for k,v in stats.items(): writer.add_scalar(f"ppo/{k}", v, step)
        if recent_returns:
            writer.add_scalar("episodes/return_mean_100", np.mean(recent_returns[-100:]), step)
            writer.add_scalar("episodes/gates_mean_100", np.mean(recent_gates[-100:]), step)
            writer.add_scalar("episodes/crash_rate_100", np.mean(recent_crash[-100:]), step)
        print(f"step={step:,}/{total_steps:,} policy={stats['policy_loss']:.4f} value={stats['value_loss']:.4f} KL={stats['kl']:.4f}")

        if step >= next_eval:
            metrics = evaluate(model, cfg, device, env.obs_norm.state_dict(), int(p["eval_episodes"]))
            print("EVAL", json.dumps(metrics, indent=2))
            for k,v in metrics.items():
                if isinstance(v,(int,float)) and v is not None: writer.add_scalar(f"eval/{k}", v, step)
            next_eval += eval_every
        if step >= next_save:
            save_checkpoint(ckpt_dir / f"step_{step}.pt", model, optimizer, env, step, cfg)
            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, env, step, cfg)
            next_save += save_every

    save_checkpoint(ckpt_dir / "final.pt", model, optimizer, env, step, cfg)
    writer.close()

if __name__ == "__main__": main()
