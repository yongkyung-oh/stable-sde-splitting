#!/usr/bin/env bash
# Retrains all 120 classification runs: 3 models x 2 solvers x 4 step sizes x seeds 0-4. Resumable (existing files are skipped).
# Runs with h = 0.25, 1, 2 go to classification/results, runs with h = 0.5 to classification/results_h05, matching the stored files.
# Usage: classification/run_training.sh [parallel_jobs=4]
set -euo pipefail
cd "$(dirname "$0")"
J="${1:-4}"; PY="${PYTHON:-python}"
mkdir -p results results_h05 logs
for model in lsde lnsde gsde; do for solver in em split; do for h in 0.25 0.5 1 2; do for seed in 0 1 2 3 4; do
  dir=results; [ "$h" = "0.5" ] && dir=results_h05
  f="$dir/${model}_${solver}_h${h}_s${seed}.json"
  [ -s "$f" ] && continue
  echo "$PY train.py --model $model --solver $solver --h $h --seed $seed --out $dir --threads 1 > logs/${model}_${solver}_h${h}_s${seed}.log 2>&1"
done; done; done; done | xargs -P "$J" -I{} bash -c '{}'
