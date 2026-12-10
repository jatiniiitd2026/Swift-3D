"""Render a deterministic simulation attempt with its actual outcome."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import torch

from src.swift3d.config import load_config
from src.swift3d.networks import ActorCritic
from train_demo import make_env


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--direction", choices=("ccw", "cw"), default="ccw")
    parser.add_argument("--seed", type=int, default=1200)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cpu")
    cfg = load_config("configs/demo_crazyflie.yaml")
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env = make_env(cfg, device, state["stage"], 1, False, args.direction)
    env.obs_norm.load_state_dict(state["normalizer"])
    actor = ActorCritic(obs_dim=43, priv_dim=58).eval()
    actor.load_state_dict(state["model"])
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    for gate in env.track.corners:
        corners = torch.cat((gate, gate[:1]), dim=0).numpy()
        ax.plot(*corners.T, color="#008f83", linewidth=2.5)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Height (m)")
    extent = max(1.6, float(env.track.center[:, :2].abs().max()) + 0.8)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), zlim=(0, 2.2))
    trail, = ax.plot([], [], [], linewidth=2.2, color="#3c55c3")
    drone, = ax.plot([], [], [], marker="o", color="#d77800")
    title = ax.set_title("")
    trace = []
    obs = env.observe()
    writer = FFMpegWriter(fps=25)
    with writer.saving(fig, str(args.output), dpi=125):
        for step in range(env.max_steps):
            obs, _, _, terminal, timeout, info = env.step(actor.actor(obs).tanh())
            trace.append(env.state["pos"][0].tolist())
            ended = bool(terminal.item() or timeout.item())
            if step % 2 and not ended:
                continue
            trail.set_data_3d(*zip(*trace))
            drone.set_data_3d(*[[coordinate] for coordinate in trace[-1]])
            outcome = "Crash" if info["crash"].item() else "Complete" if info["complete"].item() else "Timeout" if ended else "In progress"
            title.set_text(f"Crazyflie simulation | Stage {state['stage'] + 1}\n{(step+1)*env.dt:.2f} s   Gates {env.gates_passed.item()}   {outcome}")
            writer.grab_frame()
            if ended:
                for _ in range(20):
                    writer.grab_frame()
                break
    plt.close(fig)


if __name__ == "__main__":
    main()
