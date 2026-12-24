"""Uncertainty for the Monte Carlo figures and the step h=0.5 in the convergence test (numpy, CPU).
Re-runs the scalar linear model (seed 0) and the nonlinear, geometric and convergence blocks (seed 1) with the same seeds and order of draws as scalar_linear.py and nonlinear_positivity_convergence.py,
checks that every stored value is reproduced, and adds
  scalar linear: standard errors of the Monte Carlo one-step factors (95% CI = mean +- 1.96 se);
  geometric: Wilson 95% intervals for the share of paths with a negative coordinate, and the full sample of
      per-path minima at h=0.1 (for the empirical CDF with a DKW 95% band);
  convergence: per-path absolute errors (95% CI = mean +- 1.96 se) and the extra step h=2^-1, which uses the
      same fine Brownian increments, so the values for h<=2^-2 and the fitted slopes are unchanged.
  classification: per-seed share of training batches with a negative latent coordinate (from classification/results).
"""
import json, glob, numpy as np
from math import sqrt
from common import *

def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; w = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-w, c+w

out = {}
# ---------------- scalar linear (as scalar_linear.py) ----------------
old1 = json.load(open("out/scalar_linear.json"))
rng = np.random.default_rng(0); m = 1.0; NP = 400_000
hs = np.concatenate([np.linspace(0.05, 1, 20), np.linspace(1.2, 4, 15)])
sl = {}; ok1 = True
for sig2 in (0.5, 2.0, 6.0):
    sig = np.sqrt(sig2); rows = []
    for i, h in enumerate(hs):
        dW = rng.normal(0, np.sqrt(h), NP)
        x = np.abs(1 - m*h + sig*dW); M = np.exp(sig*dW - 0.5*sig2*h); y = np.exp(-m*h)*M
        r = dict(h=float(h), em_closed=em_w1_factor(m, sig2, h), em_mc=float(x.mean()), em_se=float(x.std(ddof=1)/sqrt(NP)),
                 split_exact_mc=float(y.mean()), split_exact_se=float(y.std(ddof=1)/sqrt(NP)))
        o = old1[str(sig2)][i]; ok1 &= abs(o["em_mc"]-r["em_mc"]) < 1e-12 and abs(o["split_exact_mc"]-r["split_exact_mc"]) < 1e-12
        rows.append(r)
    sl[str(sig2)] = rows
sl["reproduces_scalar_linear"] = bool(ok1); out["scalar_linear"] = sl
print("scalar linear reproduces stored means:", ok1)

# ---------------- nonlinear (as nonlinear_positivity_convergence.py; needed for the order of draws) ----------------
old = json.load(open("out/nonlinear_positivity_convergence.json"))
rng = np.random.default_rng(1)
d = 3; sig = np.array([0.5, 0.8, 1.0]); x0 = np.array([1.0, 2.0, 0.5]); y0 = np.array([0.2, 0.1, 3.0]); T = 6.0; P = 40000
D0 = float(np.abs(x0-y0).sum()); nl = {}; ok2 = True
for h in (0.05, 0.5, 1.0, 1.5):
    N = int(round(T/h)); x = np.tile(x0, (P, 1)); y = np.tile(y0, (P, 1)); xs = x.copy(); ys = y.copy()
    for n in range(N):
        dW = rng.normal(0, np.sqrt(h), (P, d))
        x = x + h*f_nl(x) + sig*x*dW; y = y + h*f_nl(y) + sig*y*dW
        xs = step_split(xs, h, dW, sig, implicit_euler_nl); ys = step_split(ys, h, dW, sig, implicit_euler_nl)
    de = np.abs(x-y).sum(1)/D0; ds = np.abs(xs-ys).sum(1)/D0
    o = old["nonlinear"][str(h)]
    ok2 &= abs(de.mean()-o["em_l1"][-1]/o["em_l1"][0]) < 1e-9*max(1, de.mean()) and abs(ds.mean()-o["sp_l1"][-1]/o["sp_l1"][0]) < 1e-12
    nl[str(h)] = dict(sp_mean=float(ds.mean()), sp_se=float(ds.std(ddof=1)/sqrt(P)), bound=float((1+m*h)**(-N)))
nl["reproduces_nonlinear"] = bool(ok2); out["nonlinear"] = nl
print("nonlinear reproduces stored means:", ok2)

# ---------------- geometric ----------------
d = 8; a = 3.0; sg = 1.0; T = 20.0; P = 4000
softplus = lambda z: np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)
def drift_pos(z): return -a*z + 0.5*softplus(z - 1.0) + 0.3
def sp_drift_step(z, h):
    c = 0.5*softplus(z - 1.0) + 0.3
    return np.exp(-a*h)*z + (1-np.exp(-a*h))*c/a
geo = {}; ok3 = True
for h in (0.05, 0.1, 0.2, 0.5, 1.0):
    N = int(T/h); z = np.full((P, d), 0.5); w = z.copy()
    neg_em = np.zeros(P, bool); neg_sp = np.zeros(P, bool); minz_em = np.full(P, np.inf); minz_sp = np.full(P, np.inf)
    for n in range(N):
        dW = rng.normal(0, np.sqrt(h), (P, d))
        z = z + h*drift_pos(z) + sg*z*dW
        w = step_split(w, h, dW, sg, sp_drift_step)
        neg_em |= (z < 0).any(1); neg_sp |= (w < 0).any(1)
        minz_em = np.minimum(minz_em, z.min(1)); minz_sp = np.minimum(minz_sp, w.min(1))
    ke, ks = int(neg_em.sum()), int(neg_sp.sum())
    o = old["geometric"][str(h)]; ok3 &= abs(ke/P-o["neg_em"]) < 1e-12 and abs(ks/P-o["neg_split"]) < 1e-12 and np.allclose(np.sort(minz_em)[::40], o["minz_em"], rtol=0, atol=1e-12)
    r = dict(P=P, neg_em=ke/P, neg_split=ks/P, em_ci=list(wilson(ke, P)), split_ci=list(wilson(ks, P)))
    if h == 0.1:
        r["minz_em"] = np.sort(minz_em).tolist(); r["minz_sp"] = np.sort(minz_sp).tolist()
        r["dkw_eps"] = float(sqrt(np.log(2/0.05)/(2*P)))
    geo[str(h)] = r
    print(f"geometric h={h}: EM {ke/P:.4f} [{r['em_ci'][0]:.4f},{r['em_ci'][1]:.4f}]  split {ks/P:.4f} [{r['split_ci'][0]:.4f},{r['split_ci'][1]:.4f}]")
geo["reproduces_geometric"] = bool(ok3); out["geometric"] = geo
print("geometric reproduces stored values:", ok3)

# ---------------- convergence (adds k=1, h=0.5) ----------------
T = 1.0; P = 3000; Nf = 2**12; hf = T/Nf; s = 0.8
z0 = np.full(P, 1.0)
inc_f = rng.normal(0, np.sqrt(hf), (P, Nf))
def run(inc, h, step):
    z = z0.copy()
    for k in range(inc.shape[1]): z = step(z, inc[:, k], h)
    return z
mil = lambda z, dW, h: z + h*f_nl(z) + s*z*dW + 0.5*s*s*z*(dW**2 - h)
spl = lambda z, dW, h: step_split(z, h, dW, s, implicit_euler_nl)
eul = lambda z, dW, h: z + h*f_nl(z) + s*z*dW
ref = run(inc_f, hf, mil)
conv = {"h": [], "split": [], "split_se": [], "em": [], "em_se": []}
for k in (1, 2, 3, 4, 5, 6, 7, 8):
    nk = 2**k; inc = inc_f.reshape(P, nk, Nf//nk).sum(2); h = T/nk
    xs = np.abs(run(inc, h, spl)-ref); xe = np.abs(run(inc, h, eul)-ref)
    conv["h"].append(h); conv["split"].append(float(xs.mean())); conv["em"].append(float(xe.mean()))
    conv["split_se"].append(float(xs.std(ddof=1)/sqrt(P))); conv["em_se"].append(float(xe.std(ddof=1)/sqrt(P)))
ok4 = np.allclose(conv["split"][1:], old["convergence"]["split"], rtol=1e-12, atol=0) and np.allclose(conv["em"][1:], old["convergence"]["em"], rtol=1e-12, atol=0)
hh = np.log(conv["h"])
conv["order_split"] = float(np.polyfit(hh[3:], np.log(conv["split"][3:]), 1)[0]); conv["order_em"] = float(np.polyfit(hh[3:], np.log(conv["em"][3:]), 1)[0])
conv["reproduces_convergence"] = bool(ok4 and abs(conv["order_split"]-old["convergence"]["order_split"]) < 1e-12 and abs(conv["order_em"]-old["convergence"]["order_em"]) < 1e-12)
out["convergence"] = conv
print("convergence h=0.5: split", f"{conv['split'][0]:.4g} +- {1.96*conv['split_se'][0]:.2g}", "EM", f"{conv['em'][0]:.4g} +- {1.96*conv['em_se'][0]:.2g}")
print("convergence reproduces stored values and slopes:", conv["reproduces_convergence"], f"{conv['order_split']:.3f} {conv['order_em']:.3f}")

# ---------------- classification per-seed negative share ----------------
R = {}
for f in glob.glob("classification/results/*.json"):
    r = json.load(open(f)); R.setdefault(f"{r['model']}|{r['solver']}|{r['h']}", []).append(r["train_batches_with_negative_state"]/r["train_batches"])
out["classification_neg_per_seed"] = {k: dict(n=len(v), mean=float(np.mean(v)), sd=float(np.std(v)), values=v) for k, v in sorted(R.items())}
for k, v in sorted(out["classification_neg_per_seed"].items()):
    if k.startswith("gsde"): print("classification", k, v["values"])
json.dump(out, open("out/uncertainty.json", "w"))
print("saved out/uncertainty.json")
