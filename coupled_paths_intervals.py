"""Intervals for the distance ratios of the nonlinear model (Table 6).

Reruns the per-path ratio ||D_T||_1/||D_0||_1 at T = 6 with the seed (1) and draw order of coupled_paths.py,
checks that the stored means, medians and shares of out/coupled_paths.json are reproduced, and adds
  - standard errors of the mean ratios (95% CI = mean +- 1.96 se);
  - distribution-free 95% intervals for the medians from order statistics;
  - Wilson 95% intervals for the share of paths with ratio > 1.
Writes out/coupled_paths_intervals.json; make_tables.py turns it into out/table_nonlinear_ratio_ci.tex.
"""
import json, numpy as np
from math import sqrt
from common import *

def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; w = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return max(0.0, c-w), min(1.0, c+w)

def median_ci(x):
    """Order-statistic interval; normal approximation to Binomial(n, 1/2), adequate for n = 40000."""
    x = np.sort(x); n = len(x); lo = int(np.floor(n/2 - 1.96*sqrt(n)/2)); return float(x[lo]), float(x[n-lo-1])

old = json.load(open("out/coupled_paths.json"))["c"]
rng = np.random.default_rng(1); m = 1.0
d = 3; sig = np.array([0.5, 0.8, 1.0]); x0 = np.array([1.0, 2.0, 0.5]); y0 = np.array([0.2, 0.1, 3.0]); T = 6.0; P = 40000
D0 = float(np.abs(x0-y0).sum()); out = {"P": P, "T": T}; ok = True
for h in (0.05, 0.5, 1.0, 1.5):   # same order and draws as coupled_paths.py (c)
    N = int(round(T/h)); x = np.tile(x0, (P, 1)); y = np.tile(y0, (P, 1)); xs = x.copy(); ys = y.copy()
    for n in range(N):
        w = rng.normal(0, np.sqrt(h), (P, d))
        x = x + h*f_nl(x) + sig*x*w; y = y + h*f_nl(y) + sig*y*w
        xs = step_split(xs, h, w, sig, implicit_euler_nl); ys = step_split(ys, h, w, sig, implicit_euler_nl)
    de = np.abs(x-y).sum(1)/D0; ds = np.abs(xs-ys).sum(1)/D0
    ke, ks = int((de > 1).sum()), int((ds > 1).sum())
    o = old[str(h)]
    ok &= abs(de.mean()-o["em_mean"]) <= 1e-9*max(1, de.mean()) and abs(ds.mean()-o["sp_mean"]) < 1e-12
    ok &= abs(np.median(de)-o["em_q"][2]) <= 1e-9*max(1, o["em_q"][2]) and abs(np.median(ds)-o["sp_q"][2]) < 1e-12
    ok &= abs(ke/P-o["em_frac_gt1"]) < 1e-12 and abs(ks/P-o["sp_frac_gt1"]) < 1e-12
    out[str(h)] = dict(N=N, bound=float((1+m*h)**(-N)),
                       em_mean=float(de.mean()), em_hw=float(1.96*de.std(ddof=1)/sqrt(P)),
                       sp_mean=float(ds.mean()), sp_hw=float(1.96*ds.std(ddof=1)/sqrt(P)),
                       em_median=float(np.median(de)), em_median_ci=median_ci(de),
                       sp_median=float(np.median(ds)), sp_median_ci=median_ci(ds),
                       em_share=ke/P, em_share_ci=wilson(ke, P), sp_share=ks/P, sp_share_ci=wilson(ks, P))
    r = out[str(h)]
    print(f"h={h}: mean EM {r['em_mean']:.4g} +- {r['em_hw']:.2g}, split {r['sp_mean']:.4g} +- {r['sp_hw']:.2g}; "
          f"share>1 EM {r['em_share']:.4f} [{r['em_share_ci'][0]:.4f},{r['em_share_ci'][1]:.4f}], split {r['sp_share']:.4f} [{r['sp_share_ci'][0]:.4f},{r['sp_share_ci'][1]:.4f}]")
out["reproduces_coupled_paths"] = bool(ok)
print("reproduces stored coupled-path values:", ok)
json.dump(out, open("out/coupled_paths_intervals.json", "w"), indent=1)
print("saved out/coupled_paths_intervals.json")
