#!/bin/bash
# DO NOT SUBMIT WITHOUT THE USER'S EXPLICIT APPROVAL. One-shot evaluation of the frozen model on tracks/final_test_v1.
# Usage after approval:  APPROVED_BY="yash 2026-11-XX" sbatch slurm/final_test/final_test_v1.sbatch
#SBATCH --job-name=final_test_v1
#SBATCH --account=mukesh
#SBATCH --partition=short
#SBATCH --qos=short
#SBATCH --nodelist=gpu01
#SBATCH --gres=gpu:3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/final_test_v1_%j.out
#SBATCH --error=logs/slurm/final_test_v1_%j.err
set -euo pipefail
: "${APPROVED_BY:?set APPROVED_BY to record the approval}"
cd /home/yash23607/swift3d_workspace/swift3d_project
source .venv/bin/activate
python -u run_final_test.py --approved-by "$APPROVED_BY"
