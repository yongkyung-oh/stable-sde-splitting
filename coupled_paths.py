"""Coupled paths: data for Figure 3b-c and Table 6. numpy, CPU. Same settings as the nonlinear model.
(a) one coupled path pair (coordinate 3 of the nonlinear model: f(z)=-2z+sin z, sigma=1, x0=0.5, y0=3)
    under Euler-Maruyama and the split scheme (implicit Euler drift step), same Brownian increments (Figure 3b).
(b) closed-form one-step W1 factor of Euler-Maruyama on a (h, sigma^2) grid (kept for reference; Figure 2 is drawn
    from the closed form in make_figures.py).
(c) per-path l1 distance at T=6 for the nonlinear model (d=3), regenerated with the nonlinear seed and draw order,
    so that the path means reproduce out/nonlinear_positivity_convergence.json exactly (Figure 3c, Table 6)."""
import json, numpy as np
from common import *

out = {}
# ---------------- (a) sample paths ----------------
rng_a = np.random.default_rng(0)
h_a = 1.5; T_a = 12.0; N_a = int(round(T_a/h_a)); sig_a = 1.0; x0, y0 = 0.5, 3.0
dW = rng_a.normal(0, np.sqrt(h_a), N_a)
def run(step, z0):
    z = np.array([z0], float); path = [z0]
    for n in range(N_a):
        z = step(z, dW[n:n+1]); path.append(float(z[0]))
    return path
em = lambda z, w: step_em(z, h_a, w, sig_a, f_nl)
sp = lambda z, w: step_split(z, h_a, w, sig_a, implicit_euler_nl)
pa = dict(h=h_a, T=T_a, sigma=sig_a, x0=x0, y0=y0, seed=0,
          t=[n*h_a for n in range(N_a+1)],
          em_x=run(em, x0), em_y=run(em, y0), sp_x=run(sp, x0), sp_y=run(sp, y0))
out["a"] = pa
print("(a) EM x:", np.round(pa["em_x"], 3)); print("(a) EM y:", np.round(pa["em_y"], 3))
print("(a) SP x:", np.round(pa["sp_x"], 4)); print("(a) SP y:", np.round(pa["sp_y"], 4))
# ---------------- (b) factor map ----------------
m = 1.0
hs = np.logspace(-2, np.log10(5.0), 241); s2 = np.linspace(0.02, 8.0, 200)
R = np.array([[em_w1_factor(m, s, h) for h in hs] for s in s2])
# boundary rho=1 by bisection in h for each sigma^2
def h_cross(s):
    f = lambda h: em_w1_factor(m, s, h) - 1.0
    lo, hi = 1e-4, 10.0
    if f(lo) > 0: return lo
    for _ in range(80):
        mid = 0.5*(lo+hi)
        if f(mid) > 0: hi = mid
        else: lo = mid
    return 0.5*(lo+hi)
sb = np.linspace(0.02, 8.0, 120); hb = [h_cross(s) for s in sb]
out["b"] = dict(m=m, h=hs.tolist(), sigma2=s2.tolist(), rho_em=R.tolist(), boundary_sigma2=sb.tolist(), boundary_h=hb,
                split_exact_max=float(np.exp(-m*hs.min())), split_impl_max=float(1/(1+m*hs.min())),
                frac_grid_em_gt1=float((R > 1).mean()))
print(f"(b) EM factor >1 on {100*(R>1).mean():.1f}% of grid; boundary h at sigma2=0.02: {hb[0]:.3f}, at 2: {h_cross(2.0):.3f}, at 6: {h_cross(6.0):.3f}")
# ---------------- (c) nonlinear distances, regenerated ----------------
rng = np.random.default_rng(1)
d = 3; sig = np.array([0.5, 0.8, 1.0]); x0v = np.array([1.0, 2.0, 0.5]); y0v = np.array([0.2, 0.1, 3.0]); T = 6.0; P = 40000
D0 = float(np.abs(x0v-y0v).sum()); pc = {"D0": D0, "T": T, "P": P}
for h in (0.05, 0.5, 1.0, 1.5):   # same order and draws as nonlinear_positivity_convergence.py (nonlinear block)
    N = int(round(T/h)); x = np.tile(x0v, (P, 1)); y = np.tile(y0v, (P, 1)); xs = x.copy(); ys = y.copy()
    for n in range(N):
        w = rng.normal(0, np.sqrt(h), (P, d))
        x = x + h*f_nl(x) + sig*x*w; y = y + h*f_nl(y) + sig*y*w
        xs = step_split(xs, h, w, sig, implicit_euler_nl); ys = step_split(ys, h, w, sig, implicit_euler_nl)
    de = np.abs(x-y).sum(1)/D0; ds = np.abs(xs-ys).sum(1)/D0
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    pc[str(h)] = dict(N=N, em_mean=float(de.mean()), sp_mean=float(ds.mean()), bound=float((1+m*h)**(-N)),
                      em_q=np.quantile(de, q).tolist(), sp_q=np.quantile(ds, q).tolist(),
                      em_frac_gt1=float((de > 1).mean()), sp_frac_gt1=float((ds > 1).mean()),
                      em_log10=np.log10(np.maximum(de, 1e-300))[::4].tolist(), sp_log10=np.log10(ds)[::4].tolist())
    print(f"(c) h={h}: mean ratio EM={de.mean():.4g} split={ds.mean():.4g} bound={(1+m*h)**(-N):.4g}; "
          f"median EM={np.median(de):.3g} split={np.median(ds):.3g}; P(ratio>1) EM={(de>1).mean():.3f} split={(ds>1).mean():.3f}")
out["c"] = pc
json.dump(out, open("out/coupled_paths.json", "w"))
print("saved out/coupled_paths.json")
