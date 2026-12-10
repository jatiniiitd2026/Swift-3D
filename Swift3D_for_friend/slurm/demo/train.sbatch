#!/usr/bin/env bash
#SBATCH --job-name=crazyflie_demo
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --signal=B:USR1@180
#SBATCH --output=demo-%j.log
set -euo pipefail
run_dir=${1:?provide a run directory}
shift
python_bin=${DEMO_PYTHON:-python}
resume=()
if [[ -f "$run_dir/latest.pt" ]]; then
    resume=(--resume "$run_dir/latest.pt")
fi
"$python_bin" -u train_demo.py --out "$run_dir" "${resume[@]}" "$@" &
trainer=$!
trap 'kill -USR1 "$trainer" 2>/dev/null || true' USR1
trap 'kill -TERM "$trainer" 2>/dev/null || true' TERM
while true; do
    if wait "$trainer"; then
        exit 0
    else
        status=$?
    fi
    if ! kill -0 "$trainer" 2>/dev/null; then
        exit "$status"
    fi
done
