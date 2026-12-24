#!/usr/bin/env bash
# Regenerate all figures and tables from the stored classification runs (no training).
# Usage: ./run_all.sh [path/to/main.tex]   (with the LaTeX source, parity_check.py also checks the quoted numbers)
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
mkdir -p out figs
"$PY" scalar_linear.py      > out/scalar_linear.log
"$PY" nonlinear_positivity_convergence.py          > out/nonlinear_positivity_convergence.log
"$PY" coupled_paths.py      > out/coupled_paths.log
"$PY" coupled_paths_intervals.py > out/coupled_paths_intervals.log
"$PY" motivating_examples.py  > out/motivating_examples.log
"$PY" uncertainty.py > out/uncertainty.log
"$PY" classification_aggregate.py   > out/classification_aggregate.log
"$PY" make_tables.py    > out/make_tables.log
"$PY" make_figures.py   > out/make_figures.log
"$PY" parity_check.py "$@"
