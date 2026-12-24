"""Nonlinear model (l1 contraction, d=3), geometric model (positivity, d=8) and convergence test (strong order).
One generator with seed 1 drives the three blocks in this order. numpy, CPU."""
import json, numpy as np
from common import *
rng = np.random.default_rng(1)
out = {}
# ---------------- nonlinear ----------------
d = 3; sig = np.array([0.5, 0.8, 1.0]); m = 1.0
x0 = np.array([1.0, 2.0, 0.5]); y0 = np.array([0.2, 0.1, 3.0]); T = 6.0; P = 40000
nl = {}
for h in (0.05, 0.5, 1.0, 1.5):
    N = int(round(T/h)); x = np.tile(x0, (P, 1)); y = np.tile(y0, (P, 1))
    xs = np.tile(x0, (P, 1)); ys = np.tile(y0, (P, 1))
    tr = {"t": [0.0], "em_l1": [np.abs(x0-y0).sum()], "sp_l1": [np.abs(x0-y0).sum()], "em_l2": [np.linalg.norm(x0-y0)], "sp_l2": [np.linalg.norm(x0-y0)]}
    for n in range(N):
        dW = rng.normal(0, np.sqrt(h), (P, d))
        x = x + h*f_nl(x) + sig*x*dW; y = y + h*f_nl(y) + sig*y*dW
        xs = step_split(xs, h, dW, sig, implicit_euler_nl); ys = step_split(ys, h, dW, sig, implicit_euler_nl)
        tr["t"].append((n+1)*h)
        tr["em_l1"].append(float(np.mean(np.abs(x-y).sum(1)))); tr["sp_l1"].append(float(np.mean(np.abs(xs-ys).sum(1))))
        tr["em_l2"].append(float(np.mean(np.linalg.norm(x-y, axis=1)))); tr["sp_l2"].append(float(np.mean(np.linalg.norm(xs-ys, axis=1))))
    tr["bound_l1"] = [float(np.abs(x0-y0).sum()*(1+m*h)**(-n)) for n in range(N+1)]
    nl[str(h)] = tr
    print(f"nonlinear h={h}: N={N} l1 ratio EM={tr['em_l1'][-1]/tr['em_l1'][0]:.4g} split={tr['sp_l1'][-1]/tr['sp_l1'][0]:.4g} bound={(1+m*h)**(-N):.4g}  "
          f"l2 ratio EM={tr['em_l2'][-1]/tr['em_l2'][0]:.4g} split={tr['sp_l2'][-1]/tr['sp_l2'][0]:.4g}")
out["nonlinear"] = nl
# ---------------- geometric ----------------
d = 8; a = 3.0; sg = 1.0; T = 20.0; P = 4000
softplus = lambda z: np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)   # c(z) >= 0
geo = {}
def drift_pos(z): return -a*z + 0.5*softplus(z - 1.0) + 0.3   # sign-preserving ODE on orthant (c>=0)
def sp_drift_step(z, h):
    # exact flow for linear part, frozen c: z' = e^{-a h} z + (1-e^{-a h}) c(z)/a  (positive if z>0, c>=0)
    c = 0.5*softplus(z - 1.0) + 0.3
    return np.exp(-a*h)*z + (1-np.exp(-a*h))*c/a
for h in (0.05, 0.1, 0.2, 0.5, 1.0):
    N = int(T/h); z = np.full((P, d), 0.5); w = z.copy()
    neg_em = np.zeros(P, bool); neg_sp = np.zeros(P, bool); minz_em = np.full(P, np.inf); minz_sp = np.full(P, np.inf)
    first_em = np.full(P, np.nan)
    for n in range(N):
        dW = rng.normal(0, np.sqrt(h), (P, d))
        z = z + h*drift_pos(z) + sg*z*dW
        w = step_split(w, h, dW, sg, sp_drift_step)
        ne = (z < 0).any(1); new = ne & ~neg_em; first_em[new] = (n+1)*h; neg_em |= ne
        neg_sp |= (w < 0).any(1)
        minz_em = np.minimum(minz_em, z.min(1)); minz_sp = np.minimum(minz_sp, w.min(1))
    geo[str(h)] = dict(neg_em=float(neg_em.mean()), neg_split=float(neg_sp.mean()), minz_em=np.sort(minz_em)[::40].tolist(), minz_sp=np.sort(minz_sp)[::40].tolist())
    print(f"geometric h={h}: negative-state paths EM={neg_em.mean():.3f} split={neg_sp.mean():.3f}")
out["geometric"] = geo
# ---------------- convergence ----------------
def sp_path(inc, h, z0, s, drift_step):
    z = z0.copy()
    for k in range(inc.shape[1]):
        z = step_split(z, h, inc[:, k], s, drift_step)
    return z
def em_path(inc, h, z0, s, drift):
    z = z0.copy()
    for k in range(inc.shape[1]):
        z = z + h*drift(z) + s*z*inc[:, k]
    return z
T = 1.0; P = 3000; Nf = 2**12; hf = T/Nf; s = 0.8
conv = {"split": [], "em": [], "h": []}
z0 = np.full(P, 1.0)
inc_f = rng.normal(0, np.sqrt(hf), (P, Nf))
def milstein_path(inc, h, z0, s):
    z = z0.copy()
    for k in range(inc.shape[1]):
        dW = inc[:, k]; z = z + h*f_nl(z) + s*z*dW + 0.5*s*s*z*(dW**2 - h)
    return z
ref = milstein_path(inc_f, hf, z0, s)   # independent reference scheme (explicit Milstein, h=2^-12)
for k in (2, 3, 4, 5, 6, 7, 8):
    nk = 2**k; step = Nf//nk; inc = inc_f.reshape(P, nk, step).sum(2); h = T/nk
    es = np.mean(np.abs(sp_path(inc, h, z0, s, implicit_euler_nl)-ref))
    ee = np.mean(np.abs(em_path(inc, h, z0, s, f_nl)-ref))
    conv["h"].append(h); conv["split"].append(float(es)); conv["em"].append(float(ee))
hh = np.log(conv["h"]); 
ord_s = np.polyfit(hh[2:], np.log(conv["split"][2:]), 1)[0]; ord_e = np.polyfit(hh[2:], np.log(conv["em"][2:]), 1)[0]
conv["order_split"] = float(ord_s); conv["order_em"] = float(ord_e)
print("convergence strong errors split:", [f"{v:.2e}" for v in conv["split"]]); print("convergence strong errors EM   :", [f"{v:.2e}" for v in conv["em"]])
print(f"convergence fitted strong order (h<=2^-4): split={ord_s:.2f} EM={ord_e:.2f} (reference = explicit Milstein at h=2^-12, same BM)")
out["convergence"] = conv
json.dump(out, open("out/nonlinear_positivity_convergence.json", "w"))
