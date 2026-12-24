# Exact-noise splitting for multiplicative-noise neural SDEs

Code for the paper *Step-Size-Uniform Wasserstein Contraction for Multiplicative-Noise Neural SDEs: Exact-Noise Splitting and a Coupling Analysis* (YongKyung Oh, 2026).

[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-b31b1b.svg)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](docs/environment.md)
[![CPU only](https://img.shields.io/badge/hardware-CPU%20only-lightgrey.svg)](docs/environment.md)

## Overview

The paper couples two solutions of a neural SDE with multiplicative noise through a shared Brownian motion and asks whether the solver keeps them contracting. A split-step integrator that solves the noise exactly contracts the Wasserstein-1 distance at every step size, while Euler–Maruyama loses the contraction at coarse steps. The scripts regenerate every figure and table, from Monte Carlo experiments on exactly solvable and nonlinear models to a small classification experiment with trained LSDE-, LNSDE- and GSDE-type models.

## Quick start

```bash
git clone https://github.com/yongkyung-oh/stable-sde-splitting.git
cd stable-sde-splitting
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` takes about a minute on a laptop. It writes `out/` and `figs/` and ends with the parity check, whose last line should be `ALL OK`. It aggregates the 120 stored classifier runs instead of retraining them; [docs/reproduction.md](docs/reproduction.md#retraining-the-classifiers) covers retraining.

## Reproducing the paper

| Result | Script | Time |
|---|---|---|
| Figure 1, Tables 2–4 | `motivating_examples.py` | 3 s |
| Figure 2 | `make_figures.py` (closed forms) | < 1 s |
| Figure 3a, Table 1 | `scalar_linear.py`, intervals from `uncertainty.py` | 1 s |
| Figure 3b–c, Table 6 | `coupled_paths.py`, intervals from `coupled_paths_intervals.py` | 22 s |
| Figure 4 | `nonlinear_positivity_convergence.py`, intervals from `uncertainty.py` | 27 s |
| Figure 5, Table 7 | `classification_aggregate.py` on the stored runs | < 1 s |
| Figure 5, Table 7, retrained | `classification/run_training.sh` | about 130 core-minutes |

Table 5 lists experiment settings and has no script. `make_tables.py` writes the table bodies to `out/` and `make_figures.py` writes one PDF per panel to `figs/`.

## Repository layout

```
.
├── run_all.sh                            runs every step below, then parity_check.py
├── common.py                             closed-form EM factor, test drifts, one-step maps
├── motivating_examples.py
├── scalar_linear.py
├── nonlinear_positivity_convergence.py
├── coupled_paths.py
├── coupled_paths_intervals.py
├── uncertainty.py
├── classification/
│   ├── train.py                          one training run
│   ├── run_training.sh                   all 120 runs
│   ├── results/                          stored runs, h = 0.25, 1, 2
│   └── results_h05/                      stored runs, h = 0.5
├── classification_aggregate.py
├── make_tables.py
├── make_figures.py
├── parity_check.py
└── docs/
    ├── reproduction.md                   step-by-step rerun, runtimes, expected outputs
    ├── experiments.md                    what each experiment computes, settings, seeds
    └── environment.md                    versions, CPU install of torch, platform notes
```

## Related

The paper builds on *Stable Neural Stochastic Differential Equations in Analyzing Irregular Time Series Data* by YongKyung Oh, Dong-Young Lim and Sungil Kim (ICLR 2024), available on [OpenReview](https://openreview.net/forum?id=4VIgNuQ1pY) and as [arXiv:2402.14989](https://arxiv.org/abs/2402.14989). Its code is at [yongkyung-oh/Stable-Neural-SDEs](https://github.com/yongkyung-oh/Stable-Neural-SDEs).

## Citation

```bibtex
@article{oh2026stepsize,
  title   = {Step-Size-Uniform Wasserstein Contraction for Multiplicative-Noise Neural {SDEs}:
             Exact-Noise Splitting and a Coupling Analysis},
  author  = {Oh, YongKyung},
  journal = {arXiv preprint (identifier to be added)},
  year    = {2026}
}
```

[CITATION.cff](CITATION.cff) has the same information for GitHub's "Cite this repository" button.

## License

The code is released under the MIT license (see [LICENSE](LICENSE)). For questions, contact YongKyung Oh, Pusan National University (yongkyung.oh@pusan.ac.kr).
