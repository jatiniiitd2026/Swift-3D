"""Replay a CSV of raw sim-compatible observations without any radio access."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from src.swift3d.math3d import quat_to_matrix
from src.swift3d.networks import ActorCritic
from src.swift3d.track import Track


def bench_observations(path, course, gate_index, hover_action, stage):
    """Build observations at a manually selected gate for a bench replay."""
    names = ("x", "y", "z", "vx", "vy", "vz", "qw", "qx", "qy", "qz")
    with path.open(newline="") as stream:
        rows = [[float(row[f"stateEstimate.{name}"]) for name in names]
                for row in csv.DictReader(stream)]
    state = torch.tensor(rows, dtype=torch.float32)
    if state.ndim != 2 or not state.isfinite().all():
        raise ValueError("Bench capture must contain finite logged pose data")
    position, velocity, quat = state.split((3, 3, 4), dim=-1)
    if ((quat.norm(dim=-1) - 1).abs() > 0.10).any():
        raise ValueError("Invalid estimator quaternion in bench capture")
    rotation = quat_to_matrix(quat)
    track = Track(course, torch.device("cpu"))
    if not 0 <= gate_index < track.num_gates:
        raise ValueError("Gate index outside surveyed map")
    next_index = gate_index + 1
    if stage == 1:
        next_index = min(next_index, track.num_gates - 1)
    current, upcoming = track.corners[[gate_index, next_index % track.num_gates]]
    current_body = (current - position[:, None]) @ rotation
    next_body = (upcoming - position[:, None]) @ rotation
    # Bench replay has no previous transmitted command. Use nominal hover.
    previous_action = torch.zeros(len(rows), 4)
    previous_action[:, 0] = hover_action
    return torch.cat((position, velocity, rotation.flatten(1), current_body.flatten(1),
                      previous_action, next_body.flatten(1)), dim=-1).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("observations", type=Path, help="Headerless CSV of raw 43-value observations")
    parser.add_argument("--course", type=Path, help="Interpret input as bench telemetry and use this surveyed map")
    parser.add_argument("--gate-index", type=int, default=0)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ActorCritic(obs_dim=43, priv_dim=58).eval()
    model.load_state_dict(checkpoint["model"])
    norm = checkpoint["normalizer"]
    if args.course:
        vehicle = checkpoint["config"]["vehicle"]
        hover = 2.0 * vehicle["mass"] * 9.81 / vehicle["max_total_thrust"] - 1.0
        data = bench_observations(args.observations, args.course, args.gate_index, hover, checkpoint["stage"])
    else:
        data = np.loadtxt(args.observations, dtype=np.float32, delimiter=",", ndmin=2)
    if data.shape[1] != 43 or not np.isfinite(data).all():
        parser.error("Expected 43 finite observation values in each row")
    with torch.inference_mode():
        normalized = ((torch.from_numpy(data) - norm["mean"]) / (norm["var"] + 1e-8).sqrt())
        action = model.actor(normalized.clamp(-norm["clip"], norm["clip"])).tanh()
    np.savetxt(sys.stdout, action.numpy(), delimiter=",")


if __name__ == "__main__":
    main()
