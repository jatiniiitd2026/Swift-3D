"""Evaluate a frozen demo checkpoint without updating its normalizer."""
import argparse
import json
from pathlib import Path

import torch

from src.swift3d.networks import ActorCritic
from train_demo import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--disturbed", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ActorCritic(obs_dim=43, priv_dim=58).to(device).eval()
    model.load_state_dict(state["model"])
    cfg = state["config"]
    cfg["_project_root"] = str(Path(__file__).resolve().parent)
    if args.disturbed:
        cfg["robustness"] = {
            "domain_randomization": True,
            "mass_scale_range": [0.95, 1.05],
            "thrust_scale_range": [0.93, 1.05],
            "motor_tau_scale_range": [0.8, 1.2],
            "drag_scale_range": [0.8, 1.2],
        }
        cfg["demo"]["command_delay_steps"] = 2
        cfg["demo"]["evaluation_noise"] = True
    for seed in args.seeds:
        torch.manual_seed(seed)
        metrics = validate(model, cfg, device, state["stage"], state["normalizer"], args.count)
        print(json.dumps({"seed": seed, "disturbed": args.disturbed,
                          "stage": state["stage"], "validation": metrics}))


if __name__ == "__main__":
    main()
