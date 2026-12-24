"""Numerical parity between the generated outputs (out/*.json, out/table_*.tex) and the paper.

  python parity_check.py              # data checks only
  python parity_check.py main.tex     # data checks and the numbers quoted in the LaTeX source of the paper

Every check prints OK or FAIL; the last line is ALL OK or SOME FAIL."""
import json, math, os, sys
import numpy as np

t = open(sys.argv[1]).read() if len(sys.argv) > 1 else None
def q(*snippets):
    """True if every snippet occurs in the LaTeX source (always True in data-only mode)."""
    return t is None or all(s in t for s in snippets)
res = []
def chk(name, ok, detail=""):
    res.append(bool(ok)); print(("OK   " if ok else "FAIL ")+name+(" "+detail if detail else ""))
def load(f): return json.load(open(os.path.join("out", f)))
def table(f): return open(os.path.join("out", f)).read()
print("mode:", "data and text ("+sys.argv[1]+")" if t is not None else "data only")

sl = load("scalar_linear.json"); e = load("nonlinear_positivity_convergence.json"); v = load("coupled_paths.json"); mo = load("motivating_examples.json")
u = load("uncertainty.json"); agg_c = load("classification_agg.json"); pair_c = load("classification_paired.json")

# Closed forms and Monte Carlo experiments
chk("e^-1 = 0.368 and 2e^-2 = 0.271 (prior bound at t=1)", abs(math.exp(-1)-0.368) < 5e-4 and abs(2*math.exp(-2)-0.271) < 5e-4 and q("0.368", "0.271"))
r = [x for x in sl["6.0"] if abs(x["h"]-1.0) < 1e-9][0]
chk("scalar linear sigma^2=6, h=1: EM factor 1.954, split 0.368", abs(r["em_closed"]-1.954) < 5e-4 and abs(r["split_exact"]-0.368) < 5e-4, f"{r['em_closed']:.4f},{r['split_exact']:.4f}")
chk("geometric EM negative share at h=0.1 is 0.80", abs(e["geometric"]["0.1"]["neg_em"]-0.80) < 0.01, f"{e['geometric']['0.1']['neg_em']:.3f}")
chk("Euclidean example: e^-0.08 = 0.923 and the quadrature value 1.222 quoted", abs(math.exp(-0.02*4)-0.923) < 5e-4 and q("1.222", "0.923"))
chk("bound (1+mh)^-n quoted", q("(1+mh)^{-n}"))
chk("convergence setup in nonlinear_positivity_convergence.py (z0=1, sigma=0.8, 3000 paths, reference step 2^-12) and in the settings table",
    all(x in open("nonlinear_positivity_convergence.py").read() for x in ("z0 = np.full(P, 1.0)", "s = 0.8", "P = 3000", "Nf = 2**12")) and q("$\\sigma=0.8$", "$3000$", "step $2^{-12}$"))
chk("settings table matches the scripts (scalar linear 4e5 paths, nonlinear 4e4, geometric 4000 and its step grid, nonlinear step grid)",
    "NP = 400_000" in open("scalar_linear.py").read() and "P = 40000" in open("nonlinear_positivity_convergence.py").read() and "P = 4000" in open("nonlinear_positivity_convergence.py").read()
    and q("$4\\cdot10^5$", "$4\\cdot10^4$", "$4000$", "$0.05,0.1,0.2,0.5,1$", "$0.05,0.5,1,1.5$"))

# Coupled paths (Figure 3b-c, Table 6)
c = v["c"]
chk("coupled paths: regenerated nonlinear path means equal nonlinear_positivity_convergence.json (EM and split, all h)",
    all(abs(c[h]["em_mean"]-e["nonlinear"][h]["em_l1"][-1]/e["nonlinear"][h]["em_l1"][0]) < 1e-9*max(1, c[h]["em_mean"]) and
        abs(c[h]["sp_mean"]-e["nonlinear"][h]["sp_l1"][-1]/e["nonlinear"][h]["sp_l1"][0]) < 1e-12 for h in ("0.05", "0.5", "1.0", "1.5")))
chk("coupled paths: split paths with ratio >1 are rare (<1/2000) and the split mean is below the bound, all h",
    all(c[h]["sp_frac_gt1"] < 5e-4 and c[h]["sp_mean"] < c[h]["bound"] for h in ("0.05", "0.5", "1.0", "1.5")) and q("almost none of the split samples"))
chk("coupled paths: most Euler paths farther apart at h=1.5; both means contract at h=0.5",
    c["1.5"]["em_frac_gt1"] > 0.5 and c["0.5"]["em_mean"] < 1 and c["0.5"]["sp_mean"] < 1 and q("most Euler--Maruyama samples"), f"{c['1.5']['em_frac_gt1']:.3f}")
ci6 = load("coupled_paths_intervals.json")
chk("coupled paths intervals: coupled_paths_intervals.py reproduces the stored means, medians and shares; split upper 95% limit below the bound, all h",
    ci6["reproduces_coupled_paths"] and all(ci6[h]["sp_mean"]+ci6[h]["sp_hw"] < ci6[h]["bound"] and ci6[h]["em_share_ci"][0] <= ci6[h]["em_share"] <= ci6[h]["em_share_ci"][1] for h in ("0.05", "0.5", "1.0", "1.5")))
pair6 = v["a"]; chk("coupled paths: split positive, EM path changes sign", min(pair6["sp_x"]+pair6["sp_y"]) > 0 and min(pair6["em_y"]) < 0 < max(pair6["em_y"][1:]))
chk("coupled paths: EM factor boundary tends to h=2/m as sigma^2 -> 0", abs(v["b"]["boundary_h"][0]-2.0) < 0.01, f"{v['b']['boundary_h'][0]:.4f}")

# Motivating (Figure 1, Tables 2-4)
gbm = mo["gbm"]
chk("motivating GBM: exact value inside the split 95% CI at every grid time", all(lo <= ex <= hi for lo, ex, hi in zip(gbm["sp_lo"], gbm["exact_at_grid"], gbm["sp_hi"])))
chk("motivating GBM: EM closed form rho^n inside the EM 95% CI at every grid time", all(lo-1e-12 <= ex <= hi+1e-12 for lo, ex, hi in zip(gbm["em_lo"], gbm["em_closed_at_grid"], gbm["em_hi"])))
chk("motivating GBM: prior bound below exact for t > ln2/(s2/2-2m) and above before",
    all((b < x) == (tt > gbm["t_cross"]) for tt, b, x in zip(gbm["t"], gbm["bound_at_grid"], gbm["exact_at_grid"])) and q("\\ln2/(\\sigma^2/2-2m)"), f"{gbm['t_cross']:.3f}")
chk("motivating GBM: EM distance increases at every step", all(gbm["em"][i+1] > gbm["em"][i] for i in range(len(gbm["em"])-1)))
chk("motivating GBM settings (sigma^2=6, h=0.25, 10^6 paths)", gbm["sigma2"] == 6 and gbm["h"] == 0.25 and gbm["paths"] == 10**6 and q("$10^6$"))
add = mo["additive"]; chk("motivating additive: empirical W1 within 0.005 of |1-mh|^n for both sigma", all(abs(r["w1_mc"]-r["w1_exact_em"]) < 0.005 for r in add["rows"]))
pos = mo["positivity"]
chk("motivating positivity: exact negative share inside the Wilson CI for every h; split never negative",
    all(lo <= ex <= hi for lo, ex, hi in zip(pos["em_lo"], pos["em_exact"], pos["em_hi"])) and all(x == 0 for x in pos["split_mc"]) and q("$10^5$"))
qm = e["geometric"]["0.1"]["minz_em"]
chk("geometric minima at h=0.1: EM median a few hundredths below zero, 5% tail beyond -0.1, split minimum > 0",
    -0.05 < np.quantile(qm, 0.5) < -0.01 and np.quantile(qm, 0.05) < -0.1 and min(e["geometric"]["0.1"]["minz_sp"]) > 0)

# Uncertainty intervals (Figures 3-4)
chk("uncertainty.py reproduces the stored scalar linear, nonlinear, geometric and convergence values with the same seeds",
    u["scalar_linear"]["reproduces_scalar_linear"] and u["nonlinear"]["reproduces_nonlinear"] and u["geometric"]["reproduces_geometric"] and u["convergence"]["reproduces_convergence"])
em_rel = max(abs(r["em_mc"]-r["em_closed"])/r["em_closed"] for k in ("0.5", "2.0", "6.0") for r in u["scalar_linear"][k])
sp_rel = max(abs(r["split_exact_mc"]-math.exp(-r["h"]))/math.exp(-r["h"]) for r in u["scalar_linear"]["0.5"])
chk("scalar linear Monte Carlo within 1% of the closed forms", em_rel < 0.01 and sp_rel < 0.01 and q("within $1\\%$"), f"{em_rel:.4f},{sp_rel:.4f}")
chk("geometric Wilson intervals contain the shares; split upper bound <= 0.001 at every h",
    all(u["geometric"][h]["em_ci"][0]-1e-12 <= u["geometric"][h]["neg_em"] <= u["geometric"][h]["em_ci"][1]+1e-12 and u["geometric"][h]["neg_split"] == 0 and u["geometric"][h]["split_ci"][1] <= 0.001 for h in ("0.05", "0.1", "0.2", "0.5", "1.0")))
chk("geometric DKW half-width for N=4000", abs(u["geometric"]["0.1"]["dkw_eps"]-math.sqrt(math.log(40)/8000)) < 1e-12 and q("$N=4000$"), f"{u['geometric']['0.1']['dkw_eps']:.4f}")
e4u = u["convergence"]
chk("convergence slopes 0.97 (split) and 0.60 (EM) for h <= 2^-4, step grid k=1..8",
    abs(e4u["h"][0]-0.5) < 1e-12 and len(e4u["h"]) == 8 and abs(e4u["order_split"]-0.97) < 0.005 and abs(e4u["order_em"]-0.60) < 0.005
    and abs(e["convergence"]["order_split"]-0.97) < 0.005 and abs(e["convergence"]["order_em"]-0.60) < 0.005 and q("$0.97$", "$0.60$", "$k=1,\\dots,8$"))
chk("classification GSDE negative-batch share identical for all seeds in the h=0.25, 1, 2 cells", all(x["sd"] == 0 and x["n"] == 5 for k, x in u["classification_neg_per_seed"].items() if k.startswith("gsde")))

# Classification (Figure 5, Table 7)
cells = [f"{m}|{s}|{h}" for m in ("lsde", "lnsde", "gsde") for s in ("em", "split") for h in ("0.25", "0.5", "1.0", "2.0")]
chk("classification: 24 cells of 5 runs, no divergence", all(k in agg_c and agg_c[k]["n"] == 5 and agg_c[k]["div"] == 0 for k in cells))
acc = [agg_c[k]["acc"] for k in cells]
chk("classification: cell means in [0.89, 0.91], minimum single run 0.88, maximum seed sd 0.012",
    min(acc) >= 0.89-5e-4 and max(acc) <= 0.91 and abs(min(agg_c[k]["min_acc"] for k in cells)-0.88) < 0.0051 and abs(max(agg_c[k]["sd"] for k in cells)-0.012) < 0.0006
    and q("$0.89$ to $0.91$", "$0.88$", "$0.012$"), f"{min(acc):.3f}-{max(acc):.3f}")
chk("classification: reference rule accuracy 0.925", all(abs(agg_c[k]["ref"]-0.925) < 5e-4 for k in cells) and q("$0.925$"))
d3 = max(abs(agg_c[f"{m}|em|{h}"]["acc"]-agg_c[f"{m}|split|{h}"]["acc"]) for m in ("lnsde", "gsde") for h in ("0.25", "0.5", "1.0", "2.0"))
chk("classification: largest solver difference 0.015", abs(d3-0.015) < 0.0006 and abs(pair_c["max_abs_mean"]-0.015) < 5e-4 and q("$0.015$"))
exc = [k for k, x in pair_c.items() if "|" in k and not k.startswith("lsde") and not (x["ci_lo"] <= 0 <= x["ci_hi"])]
chk("classification: exactly one of eight paired intervals excludes 0 (LNSDE, h=2: 0.015 [0.009, 0.021])",
    exc == ["lnsde|2.0"] and abs(pair_c["lnsde|2.0"]["ci_lo"]-0.009) < 5e-4 and abs(pair_c["lnsde|2.0"]["ci_hi"]-0.021) < 5e-4
    and q("seven of the eight", "$0.05/8$", "[$0.009,0.021$]"))
chk("classification: paired values at h=0.5 and GSDE h=1 (-0.002 [-0.011,0.007]; 0.003 [-0.005,0.011]; -0.007)",
    abs(pair_c["lnsde|0.5"]["mean"]+0.002) < 5e-4 and abs(pair_c["lnsde|0.5"]["ci_lo"]+0.011) < 5e-4 and abs(pair_c["lnsde|0.5"]["ci_hi"]-0.007) < 5e-4
    and abs(pair_c["gsde|0.5"]["mean"]-0.003) < 5e-4 and abs(pair_c["gsde|0.5"]["ci_lo"]+0.005) < 5e-4 and abs(pair_c["gsde|0.5"]["ci_hi"]-0.011) < 5e-4
    and abs(pair_c["gsde|1.0"]["mean"]+0.007) < 5e-4 and q("$-0.002$ [$-0.011,0.007$]", "$0.003$ [$-0.005,0.011$]", "$-0.007$"))
g5 = agg_c["gsde|em|0.5"]
chk("classification: GSDE EM negative share 0.885 at h=0.5 (seeds 0.83-0.95), 1 at h>=1; split 0 at every h",
    abs(g5["neg"]-0.885) < 5e-4 and abs(min(g5["neg_seed"])-0.83) < 0.005 and abs(max(g5["neg_seed"])-0.95) < 0.005 and q("$0.885$")
    and all(agg_c[f"gsde|split|{h}"]["neg"] == 0 for h in ("0.25", "0.5", "1.0", "2.0")) and all(agg_c[f"gsde|em|{h}"]["neg"] == 1 for h in ("1.0", "2.0")))
chk("classification: 120 runs", sum(agg_c[k]["n"] for k in cells) == 120 and q("$120$ runs"))
chk("classification: LSDE-type split runs identical to the EM runs (20 pairs; every epoch log and test value)",
    pair_c["lsde_runs_identical"] is True and pair_c["lsde_pairs"] == 20 and all(pair_c[f"lsde|{h}"]["diffs"] == [0.0]*5 for h in (0.25, 0.5, 1.0, 2.0)))
chk("classification: LSDE-type cell means 0.894-0.905", abs(min(agg_c[f"lsde|em|{h}"]["acc"] for h in ("0.25", "0.5", "1.0", "2.0"))-0.894) < 5e-4
    and abs(max(agg_c[f"lsde|em|{h}"]["acc"] for h in ("0.25", "0.5", "1.0", "2.0"))-0.905) < 5e-4 and q("$0.894$", "$0.905$"))

# Generated tables
for fn, keys in (("table_gbm.tex", ("0.368", "0.271")), ("table_nonlinear_ratio.tex", ("14.1", "0.0186", "0.0256")), ("table_scalar_factor.tex", ("1.954", "0.368")),
                 ("table_classification.tex", ("& 0.5 &", "0.885", r"$0.894\pm0.004$", r"LSDE & Split & 0.25 & $0.905\pm0.004$"))):
    chk(f"generated {fn} contains {keys}", all(k in table(fn) for k in keys))
print("ALL OK" if all(res) else "SOME FAIL")
