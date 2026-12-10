"""Create presentation plots from the Crazyflie trainer's JSON log."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for line in args.log.read_text().splitlines():
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for direction in ("ccw", "cw"):
        for stage in sorted({row["stage"] for row in rows}):
            validation = [row for row in rows if row["stage"] == stage and direction in row.get("validation", {})]
            if validation:
                axes[0].plot([row["step"] for row in validation],
                             [100 * row["validation"][direction]["task_success"] for row in validation],
                             marker="o", label=f"{direction.upper()}, stage {stage + 1}")
    steps = [row for row in rows if "steps_per_second" in row]
    axes[1].plot([row["step"] for row in steps], [row["steps_per_second"] for row in steps])
    axes[0].set(ylabel="Task success (%)", ylim=(-5, 105), title="Crazyflie PPO in simulation")
    if axes[0].lines:
        axes[0].legend()
    axes[1].set(xlabel="Environment interactions", ylabel="Interactions / s")
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
