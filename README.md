# Exact-noise splitting for multiplicative-noise neural SDEs

Code for the paper

> YongKyung Oh. *Step-Size-Uniform Wasserstein Contraction for Multiplicative-Noise Neural SDEs: Exact-Noise Splitting and a Coupling Analysis.* arXiv preprint (link to be added), 2026.

Repository: <https://github.com/yongkyung-oh/stable-sde-splitting>

The scripts regenerate every figure and table of the paper. All experiments run on a CPU. The Monte Carlo experiments use only numpy, and the classification experiment uses PyTorch.

## Quick start

```bash
git clone https://github.com/yongkyung-oh/stable-sde-splitting.git && cd stable-sde-splitting
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh                 # about 1 minute; writes out/ and figs/, then runs parity_check.py
```

`run_all.sh` uses the stored run files in `classification/`, so it does not retrain the classifiers; see [Retraining the classifiers](#retraining-the-classifiers). To also check the numbers quoted in the paper, pass its LaTeX source: `./run_all.sh path/to/main.tex`.

## What each script reproduces

| Script | Output | Figures and tables |
|---|---|---|
| `motivating_examples.py` | `out/motivating_examples.json` | Figure 1a and Table 2 (geometric Brownian motion and the prior bound); Figure 1b and Table 3 (positivity); Table 4 (additive noise) |
| `make_figures.py` (closed forms) | `figs/fig2a.pdf`, `figs/fig2b.pdf` | Figure 2 (one-step factor of Euler–Maruyama and of the split scheme) |
| `scalar_linear.py` | `out/scalar_linear.json` | Figure 3a and Table 1 (one-step factor of the scalar linear model) |
| `nonlinear_positivity_convergence.py` | `out/nonlinear_positivity_convergence.json` | Nonlinear model, geometric model and convergence test: the values quoted in Section 5 |
| `coupled_paths.py` | `out/coupled_paths.json` | Figure 3b (coupled paths), Figure 3c and Table 6 (distance ratios of the nonlinear model) |
| `uncertainty.py` | `out/uncertainty.json` | Reruns the Monte Carlo experiments and adds intervals: Figure 3a, Figure 4a (geometric model), Figure 4b (minima with the DKW band), Figure 4c (convergence test, including the step h = 0.5) |
| `classification/train.py` | `classification/results*/*.json` | One training run of the classification experiment (stored: 120 runs) |
| `classification_aggregate.py` | `out/classification_agg.json`, `out/classification_paired.json` | Figure 5 and Table 7 (classification experiment) |
| `make_tables.py` | `out/table_*.tex` | Tables 1–4, 6 and 7 (LaTeX tabular bodies) |
| `make_figures.py` | `figs/fig*.pdf` | Figures 1–5, one vector PDF per panel |
| `parity_check.py` | console | Checks the outputs against each other, the closed forms and (optionally) the numbers in the paper |

`uncertainty.py` reruns the scalar linear model and the three blocks of `nonlinear_positivity_convergence.py` with the same seeds and order of draws, and checks that it reproduces their stored values, so it must run after them. `common.py` holds the shared helpers: the closed-form Euler–Maruyama factor, the test drifts and the one-step maps.

## Environment

- Python ≥ 3.10, CPU only.
- `requirements.txt`: numpy 1.26.4 and matplotlib 3.10.0, for the Monte Carlo experiments, the tables and the figures. The outputs were also reproduced with numpy 2.4 to within 1e-15 relative difference.
- `requirements-classification.txt`: torch 2.6.0 (CPU wheel) and numpy, only for retraining the classifiers.

The figures use Times New Roman if it is installed and fall back to STIX fonts otherwise.

## Commands

```bash
python scalar_linear.py
python nonlinear_positivity_convergence.py
python coupled_paths.py
python motivating_examples.py
python uncertainty.py                 # after scalar_linear.py and nonlinear_positivity_convergence.py
python classification_aggregate.py
python make_tables.py
python make_figures.py
python parity_check.py [path/to/main.tex]
```

Run every command from the repository root. Outputs go to `./out` and `./figs`.

## Expected runtimes

These were measured on one core of a recent laptop CPU.

| Step | Time | Peak memory |
|---|---|---|
| `scalar_linear.py` | 1 s | 0.1 GB |
| `nonlinear_positivity_convergence.py` | 14 s | 0.2 GB |
| `coupled_paths.py` | 11 s | 0.1 GB |
| `motivating_examples.py` | 3 s | 0.2 GB |
| `uncertainty.py` | 13 s | 0.2 GB |
| Aggregation, tables, figures | 3 s | < 0.1 GB |
| Retraining the classifiers, 120 runs | about 130 core-minutes (12–211 s per run; longest at h = 0.25) | < 1 GB per run |

## Seeds

| Experiment | Generator | Seed |
|---|---|---|
| Scalar linear model (`scalar_linear.py`, rerun in `uncertainty.py`) | `numpy.random.default_rng` | 0 |
| Nonlinear model, geometric model, convergence test (`nonlinear_positivity_convergence.py`, rerun in `uncertainty.py`) | one `default_rng`, drawn in this order | 1 |
| Coupled path pair of Figure 3b (`coupled_paths.py`) | `default_rng` | 0 |
| Distance ratios of Figure 3c and Table 6 (`coupled_paths.py`) | `default_rng`, same order of draws as the nonlinear model | 1 |
| Figure 1a and Table 2 (`motivating_examples.py`) | `default_rng` | 7 |
| Table 4 (`motivating_examples.py`) | `default_rng` | 8 |
| Figure 1b and Table 3 (`motivating_examples.py`) | `default_rng` | 9 |
| Classification data (`classification/train.py`) | `default_rng(20000 + s)`, with s = 0, 1, 2 for the training, validation and test sets | 20000, 20001, 20002 |
| Classification training (`classification/train.py --seed`) | `torch.manual_seed`, `numpy.random.seed` | 0–4 |

## Retraining the classifiers

```bash
pip install -r requirements-classification.txt --extra-index-url https://download.pytorch.org/whl/cpu
classification/run_training.sh 4     # 3 models x 2 solvers x 4 step sizes x 5 seeds, 4 parallel jobs
python classification_aggregate.py && python make_tables.py && python make_figures.py && python parity_check.py
```

`run_training.sh` skips runs whose result file already exists. To retrain everything, move the stored `classification/results/` and `classification/results_h05/` out of the way first.

Each training run is configured as follows:
- Adam, learning rate 3e-3, batch size 32, 50 epochs, gradient-norm clipping at 5.
- 400 training, 100 validation and 200 test series.
- The model is selected by validation accuracy.
- The test accuracy uses the softmax averaged over three noise draws.

The LNSDE- and GSDE-type runs at h = 0.25, 1 and 2 (`classification/results/`) and at h = 0.5 (`classification/results_h05/`) were trained on the CPUs of two different machines with the same code, seeds and torch 2.6.0, and the LSDE-type runs on a third CPU; each run file records its torch build. For the LSDE-type model (additive noise) the split update equals the Euler–Maruyama update, and `classification_aggregate.py` checks that its split and Euler–Maruyama runs are identical. Floating-point differences between CPUs can change a test accuracy by one test series (0.005).

A quick check that the training script runs, in about 3 s:

```bash
cd classification && python train.py --model gsde --solver split --h 1 --seed 0 --epochs 2 --ntrain 64 --nval 32 --ntest 32 --out smoke
```

## More detail

[reproduction-guide.md](reproduction-guide.md) gives the step-by-step procedure, the expected outputs and the checks.

## License and citation

MIT License; see [LICENSE](LICENSE). To cite the paper, use [CITATION.cff](CITATION.cff).

## Contact

YongKyung Oh, Pusan National University (yongkyung.oh@pusan.ac.kr).
