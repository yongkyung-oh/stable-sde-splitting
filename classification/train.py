"""Classification experiment: small LSDE / LNSDE / GSDE-type classifier on a learnable synthetic irregular task; Euler-Maruyama vs Lie-Trotter split solver.
One run per invocation. CPU only. Usage:
  python train.py --model {lsde,lnsde,gsde} --solver {em,split} --h 1.0 --seed 0 --out results
Writes results/<model>_<solver>_h<h>_s<seed>.json
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["lsde", "lnsde", "gsde"], required=True)
p.add_argument("--solver", choices=["em", "split"], required=True)
p.add_argument("--h", type=float, required=True, help="maximum solver step size")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--d", type=int, default=16)
p.add_argument("--ntrain", type=int, default=400)
p.add_argument("--nval", type=int, default=100)
p.add_argument("--ntest", type=int, default=200)
p.add_argument("--nobs", type=int, default=24)
p.add_argument("--out", default="results")
p.add_argument("--sigma0", type=float, default=0.3, help="initial noise level")
p.add_argument("--eval_draws", type=int, default=3)
p.add_argument("--mu", type=float, default=0.3)
p.add_argument("--obs_sd", type=float, default=1.0)
p.add_argument("--threads", type=int, default=1)
args = p.parse_args()
torch.set_num_threads(args.threads)

def make_data(n, seed, nobs):
    """Task: class c in {0,1} has mean level (2c-1)*mu; observations = level + obs_sd*N(0,1); irregular gaps
    Exp(2) clipped to [0.5, 6]. The label needs evidence from many observations (best single-observation accuracy
    is about 0.62; the optimal mean-threshold rule reaches about 0.93)."""
    g = np.random.default_rng(20_000 + seed)
    y = g.integers(0, 2, n)
    gaps = np.clip(g.exponential(2.0, (n, nobs)), 0.5, 6.0)
    t = np.cumsum(gaps, axis=1)
    x = (2*y[:, None]-1)*args.mu + args.obs_sd*g.standard_normal((n, nobs))
    return (torch.tensor(t, dtype=torch.float32), torch.tensor(x[..., None], dtype=torch.float32), torch.tensor(y))

# data seed is fixed (same dataset for all runs); model/training seed varies
tr_t, tr_x, tr_y = make_data(args.ntrain, 0, args.nobs)
va_t, va_x, va_y = make_data(args.nval, 1, args.nobs)
te_t, te_x, te_y = make_data(args.ntest, 2, args.nobs)

class Net(nn.Module):
    def __init__(self, model, d, solver, hmax, args_sigma0=0.3):
        super().__init__()
        self.model, self.solver, self.hmax, self.d = model, solver, hmax, d
        self.enc = nn.Linear(1, d); self.upd = nn.Linear(1, d)
        self.a_raw = nn.Parameter(torch.full((d,), 0.5413))   # softplus -> ~1.0 (contraction rate)
        self.s_raw = nn.Parameter(torch.full((d,), math.log(math.expm1(args_sigma0))))   # softplus -> sigma0 (initial noise level)
        self.mlp = nn.Sequential(nn.Linear(d, 32), nn.Tanh(), nn.Linear(32, d))
        self.head = nn.Linear(d, 2)
    def a(self): return F.softplus(self.a_raw) + 1e-3
    def sigma(self): return F.softplus(self.s_raw)
    def g(self, z):    # nonlinear drift part: bounded (lsde, lnsde) or nonnegative (gsde)
        u = self.mlp(z)
        return 0.5*F.softplus(u) if self.model == "gsde" else 0.5*torch.tanh(u)
    def step(self, z, hi, xi):
        a, s = self.a(), self.sigma()
        sq = torch.sqrt(hi)
        if self.model == "lsde":                           # additive noise sigma*dW
            if self.solver == "em":
                return z + hi*(-a*z + self.g(z)) + s*sq*xi
            psi = z + hi*(-a*z + self.g(z))                # explicit drift step
            return psi + s*sq*xi                           # exact additive-noise flow; the update equals the Euler-Maruyama one
        if self.solver == "em":
            return z + hi*(-a*z + self.g(z)) + s*z*sq*xi
        M = torch.exp(s*sq*xi - 0.5*s*s*hi)                # exact multiplicative-noise flow
        e = torch.exp(-a*hi)
        psi = e*z + (1-e)*self.g(z)/a                      # exponential-Euler drift step
        return M*psi
    def forward(self, t, x):
        B, K = t.shape
        if self.model in ("lsde", "lnsde"):
            z = self.enc(x[:, 0]);  jump = lambda v: self.upd(v)
        else:
            z = F.softplus(self.enc(x[:, 0])) + 0.1;  jump = lambda v: F.softplus(self.upd(v))
        zmin = z.min().detach(); pooled = [z]
        for k in range(1, K):
            gap = (t[:, k] - t[:, k-1]).unsqueeze(1)
            n = int(math.ceil(float(gap.max())/self.hmax))
            hi = gap/n
            for _ in range(n):
                xi = torch.randn_like(z)
                z = self.step(z, hi, xi)
                zmin = torch.minimum(zmin, z.min().detach())
            z = z + jump(x[:, k]); pooled.append(z)
        return self.head(torch.stack(pooled).mean(0)), float(zmin), self.neg_frac(z)
    @staticmethod
    def neg_frac(z): return float((z < 0).any(1).float().mean())

torch.manual_seed(args.seed); np.random.seed(args.seed)
net = Net(args.model, args.d, args.solver, args.h, args.sigma0)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)

def evaluate(t, x, y):
    net.eval()
    with torch.no_grad():
        outs = [net(t, x) for _ in range(args.eval_draws)]
        zmin = min(o[1] for o in outs); probs = torch.stack([F.softmax(o[0], 1) for o in outs]).mean(0)
        loss = F.nll_loss(torch.log(probs + 1e-9), y).item(); acc = (probs.argmax(1) == y).float().mean().item()
    net.train(); return loss, acc, zmin

ref_acc = float((((te_x.mean((1, 2)) > 0).long()) == te_y).float().mean())   # optimal mean-threshold reference rule
res = dict(vars(args)); res.update(reference_acc=ref_acc, diverged=False, best_val_acc=0.0, test_acc=None, log=[])
best_state, t0 = None, time.time(); neg_batches = 0; nb_total = 0; zmin_all = float("inf")
for ep in range(args.epochs):
    perm = torch.randperm(args.ntrain); run_acc = []
    for i in range(0, args.ntrain, args.batch):
        idx = perm[i:i+args.batch]
        logits, zmin, nf = net(tr_t[idx], tr_x[idx])
        zmin_all = min(zmin_all, zmin); nb_total += 1; neg_batches += int(zmin < 0)
        loss = F.cross_entropy(logits, tr_y[idx]); run_acc.append(float((logits.argmax(1) == tr_y[idx]).float().mean()))
        if not torch.isfinite(loss):
            res["diverged"] = True; break
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    if res["diverged"]: break
    vl, va, _ = evaluate(va_t, va_x, va_y)
    if not math.isfinite(vl): res["diverged"] = True; break
    res["log"].append(dict(epoch=ep, train_loss=float(loss), train_acc=float(np.mean(run_acc)), val_loss=vl, val_acc=va))
    if va >= res["best_val_acc"]:
        res["best_val_acc"] = va; best_state = {k: v.clone() for k, v in net.state_dict().items()}
if best_state is not None:
    net.load_state_dict(best_state); tl, ta, tz = evaluate(te_t, te_x, te_y)
    res.update(test_acc=ta, test_loss=tl, test_min_state=tz)
res.update(train_min_state=zmin_all, train_batches_with_negative_state=neg_batches, train_batches=nb_total,
           seconds=time.time()-t0, torch=torch.__version__)
os.makedirs(args.out, exist_ok=True)
fn = f"{args.model}_{args.solver}_h{args.h:g}_s{args.seed}.json"
json.dump(res, open(os.path.join(args.out, fn), "w"))
print(fn, "diverged" if res["diverged"] else f"test_acc={res['test_acc']:.3f}", f"{res['seconds']:.0f}s")
