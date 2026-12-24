"""Motivating examples with exact solutions (numpy, CPU).
(a) Multiplicative noise (geometric Brownian motion) dZ=-mZdt+sigma Z dW, m=1, sigma^2=6, Z0=1.
     W1(Law(Z_t), delta_0) = E|Z_t| = e^{-mt} exactly. Bound of Oh et al. (2024, Thm 3.6(i)) with prefactor 2:
     2 exp(-(sigma^2/2-m) t). Euler-Maruyama and the split scheme (exact drift flow) at h=0.25 on the same
     Brownian increments; Monte Carlo estimate of E|Z_n| (= W1 of the discrete law to delta_0) with 95% CI.
(b) Additive noise (Ornstein-Uhlenbeck) dZ=-mZdt+sigma dW, m=1: W1 between the laws started at 1 and 0 is
     e^{-mt} for every sigma; for EM it is |1-mh|^n for every sigma (noise cancels in the difference).
     Checked by the empirical W1 of two independent samples (sorted-sample coupling), for several sigma and h.
(c) Positivity for GBM, m=1, sigma^2=2, T=4: share of EM paths with a negative state at some grid time,
     Monte Carlo (Wilson 95% CI) against the exact value 1-(1-p)^N, p=Phi((mh-1)/(sigma sqrt h)).
     The exact solution and the split scheme stay positive.
"""
import json, numpy as np
from math import erf, sqrt, exp, log
from common import em_w1_factor, Phi_N
out = {}
def ci_mean(x):
    mu = float(x.mean()); se = float(x.std(ddof=1)/np.sqrt(len(x))); return mu, mu-1.96*se, mu+1.96*se
def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; w = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-w, c+w
# ---------------- geometric Brownian motion ----------------
m, s2, h, T, NP, seed = 1.0, 6.0, 0.25, 1.5, 1_000_000, 7
rng = np.random.default_rng(seed); sig = sqrt(s2); N = int(round(T/h))
z_em = np.ones(NP); z_sp = np.ones(NP)
gbm = dict(m=m, sigma2=s2, h=h, T=T, paths=NP, seed=seed, t=[0.0], em=[1.0], em_lo=[1.0], em_hi=[1.0], sp=[1.0], sp_lo=[1.0], sp_hi=[1.0])
for n in range(N):
    dW = rng.normal(0, sqrt(h), NP)
    z_em = z_em*(1-m*h+sig*dW); z_sp = z_sp*np.exp(-m*h)*np.exp(sig*dW-0.5*s2*h)
    a, lo, hi = ci_mean(np.abs(z_em)); b, blo, bhi = ci_mean(np.abs(z_sp))
    gbm["t"].append((n+1)*h); gbm["em"].append(a); gbm["em_lo"].append(lo); gbm["em_hi"].append(hi)
    gbm["sp"].append(b); gbm["sp_lo"].append(blo); gbm["sp_hi"].append(bhi)
gbm["exact_at_grid"] = [exp(-m*t) for t in gbm["t"]]
gbm["em_closed_at_grid"] = [em_w1_factor(m, s2, h)**n for n in range(N+1)]
gbm["bound_at_grid"] = [2*exp(-(s2/2-m)*t) for t in gbm["t"]]
gbm["t_cross"] = log(2)/(s2/2-2*m)   # bound < exact for t > t_cross
out["gbm"] = gbm
print(f"GBM sigma2={s2} h={h}: bound below exact for t>{gbm['t_cross']:.3f}")
for i in range(N+1):
    print(f"  t={gbm['t'][i]:.2f} exact={gbm['exact_at_grid'][i]:.4f} bound={gbm['bound_at_grid'][i]:.4f} "
          f"split={gbm['sp'][i]:.4f} [{gbm['sp_lo'][i]:.4f},{gbm['sp_hi'][i]:.4f}] EM={gbm['em'][i]:.4f} [{gbm['em_lo'][i]:.4f},{gbm['em_hi'][i]:.4f}] EMclosed={gbm['em_closed_at_grid'][i]:.4f}")
# ---------------- additive noise ----------------
rng = np.random.default_rng(8); NP2 = 1_000_000; T2 = 3.0
add = dict(m=m, T=T2, paths=NP2, seed=8, rows=[])
for sg in (0.5, 2.0):
    for hh in (0.5, 1.5, 2.5):
        n = int(round(T2/hh)); x = np.ones(NP2); y = np.zeros(NP2)
        for _ in range(n):
            x = x*(1-m*hh)+sg*rng.normal(0, sqrt(hh), NP2)      # independent noise for the two laws
            y = y*(1-m*hh)+sg*rng.normal(0, sqrt(hh), NP2)
        w1 = float(np.mean(np.abs(np.sort(x)-np.sort(y))))      # empirical W1 (1-D, sorted coupling)
        # 95% interval from 10 disjoint batches of 1e5 samples (t distribution, 9 dof); batch estimates carry
        # the O(N^-1/2) upward bias of the empirical W1, so the interval is a spread indicator, not a bias bound
        bw = np.array([np.mean(np.abs(np.sort(xb)-np.sort(yb))) for xb, yb in zip(np.split(x, 10), np.split(y, 10))])
        half = 2.262*bw.std(ddof=1)/np.sqrt(10)
        add["rows"].append(dict(sigma=sg, h=hh, n=n, w1_mc=w1, batch_mean=float(bw.mean()), batch_ci=[float(bw.mean()-half), float(bw.mean()+half)],
                               w1_exact_em=abs(1-m*hh)**n, w1_exact_sde=exp(-m*n*hh)))
        print(f"ADD sigma={sg} h={hh} (n={n}): empirical W1 EM={w1:.4f} (batches {bw.mean():.4f} +- {half:.4f}) exact EM={abs(1-m*hh)**n:.4f} exact SDE={exp(-m*n*hh):.4f}")
out["additive"] = add
# ---------------- positivity ----------------
rng = np.random.default_rng(9); s2b = 2.0; sgb = sqrt(s2b); T3 = 4.0; NP3 = 100_000
hs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
pos = dict(m=m, sigma2=s2b, T=T3, paths=NP3, seed=9, h=hs, em_mc=[], em_lo=[], em_hi=[], em_exact=[], split_mc=[])
for hh in hs:
    n = int(round(T3/hh)); z = np.ones(NP3); w = np.ones(NP3); neg = np.zeros(NP3, bool); negs = np.zeros(NP3, bool)
    for _ in range(n):
        dW = rng.normal(0, sqrt(hh), NP3)
        z = z*(1-m*hh+sgb*dW); w = w*np.exp(-m*hh)*np.exp(sgb*dW-0.5*s2b*hh)
        neg |= z < 0; negs |= w <= 0
    p = Phi_N((m*hh-1)/(sgb*sqrt(hh))); ex = 1-(1-p)**n; k = int(neg.sum()); lo, hi = wilson(k, NP3)
    pos["em_mc"].append(k/NP3); pos["em_lo"].append(lo); pos["em_hi"].append(hi); pos["em_exact"].append(ex); pos["split_mc"].append(float(negs.mean()))
    print(f"POS h={hh}: EM negative share MC={k/NP3:.4f} [{lo:.4f},{hi:.4f}] exact={ex:.4f}; split={negs.mean():.4f}")
hfine = np.logspace(-2, np.log10(2.0), 200)
pos["h_fine"] = hfine.tolist(); pos["exact_fine"] = [1-(1-Phi_N((m*x-1)/(sgb*sqrt(x))))**int(round(T3/x)) for x in hfine]
out["positivity"] = pos
json.dump(out, open("out/motivating_examples.json", "w"))
print("saved out/motivating_examples.json")
