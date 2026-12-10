#!/bin/bash
#SBATCH --job-name=fv_baseline180m
#SBATCH --account=mukesh
#SBATCH --partition=short
#SBATCH --qos=short
#SBATCH --nodelist=gpu01
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/fv_baseline180m_%j.out
#SBATCH --error=logs/slurm/fv_baseline180m_%j.err
# Final validation suite (evaluation only, no gradient updates). Protocol: reports/MODEL_SELECTION_PROTOCOL.md
set -euo pipefail
cd /home/yash23607/swift3d_workspace/swift3d_project
source .venv/bin/activate
nvidia-smi -L || true
python -u run_validation_suite.py --policies baseline180m
