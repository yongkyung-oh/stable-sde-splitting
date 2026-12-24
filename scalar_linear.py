"""Figure 3a and Table 1: one-step W1 factor of dZ = -mZ dt + sigma Z dW, EM against the split scheme."""
import json, numpy as np, sys
from common import *
rng = np.random.default_rng(0)
m = 1.0
hs = np.concatenate([np.linspace(0.05, 1, 20), np.linspace(1.2, 4, 15)])
res = {}
NP = 400_000
for sig2 in (0.5, 2.0, 6.0):
    sig = np.sqrt(sig2); rows = []
    for h in hs:
        em_cf = em_w1_factor(m, sig2, h)
        dW = rng.normal(0, np.sqrt(h), NP)
        # x0 = 1, y0 = 0, so the factor is E|D_1|; EM multiplies by 1-mh+sig dW, the exact split by exp(-mh) M
        em_mc = np.mean(np.abs(1 - m*h + sig*dW))
        M = np.exp(sig*dW - 0.5*sig2*h)
        sp_mc = np.mean(np.exp(-m*h)*M)
        si_mc = np.mean(M/(1+m*h))
        rows.append(dict(h=float(h), em_closed=em_cf, em_mc=float(em_mc), split_exact_mc=float(sp_mc),
                         split_exact=float(np.exp(-m*h)), split_impl=float(1/(1+m*h)), split_impl_mc=float(si_mc)))
    res[str(sig2)] = rows
json.dump(res, open("out/scalar_linear.json", "w"), indent=1)
print("# Scalar linear model: per-step W1 factor, m=1 (EM closed form / split exact / split implicit)")
for sig2 in ("0.5", "2.0", "6.0"):
    for r in res[sig2]:
        if abs(r["h"]-0.5) < 0.03 or abs(r["h"]-1.0) < 0.001 or abs(r["h"]-2.0) < 0.1 or abs(r["h"]-4.0) < 0.001:
            print(f"sig2={sig2} h={r['h']:.2f} EM={r['em_closed']:.4f} (mc {r['em_mc']:.4f}) split={r['split_exact']:.4f} (mc {r['split_exact_mc']:.4f}) impl={r['split_impl']:.4f}")
