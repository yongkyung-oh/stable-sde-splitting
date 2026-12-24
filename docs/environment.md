# Environment

Everything runs on a CPU.

## Versions

| File | Packages | Needed for |
|---|---|---|
| `requirements.txt` | numpy 1.26.4, matplotlib 3.10.0 | Monte Carlo experiments, tables, figures |
| `requirements-classification.txt` | torch 2.6.0, numpy 1.26.4 | retraining the classifiers only |

Python 3.10 or later. The Monte Carlo outputs also reproduce with numpy 2.4, to within a relative difference of 1e-15.

## Installing

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

To retrain the classifiers, install the CPU wheel of torch, which is much smaller than the default CUDA build:

```bash
pip install -r requirements-classification.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

`train.py` sets one thread per run by default (`--threads 1`), and `run_training.sh` runs several runs in parallel instead.

## Platform notes

- `run_all.sh` and `classification/run_training.sh` are bash scripts. Without bash, run the Python commands listed in [reproduction.md](reproduction.md) one by one from the repository root.
- The figures use Times New Roman if it is installed and fall back to STIX fonts otherwise, so the glyphs can differ slightly between machines.

## Floating-point differences

The stored classifier runs were trained with the same code, seeds and torch 2.6.0 on three different CPUs: one for the LNSDE- and GSDE-type runs at h = 0.25, 1 and 2, one for those at h = 0.5, and one for the LSDE-type runs. Each run file records its torch build. Floating-point differences between CPUs can change a test accuracy by one test series (0.005), so a retrained cell mean can differ slightly from Table 7. The Monte Carlo experiments use numpy only and are deterministic given their seeds.
