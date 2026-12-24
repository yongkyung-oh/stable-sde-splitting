"""Appendix tables as LaTeX tabular bodies. Reads out/*.json, writes out/table_*.tex."""
import json, math
from common import em_w1_factor
# Table 1 (scalar linear model)
sl=json.load(open("out/scalar_linear.json"))
L=[r"\begin{tabular}{rrrrrr}", r"\toprule", r"$h$ & EM, $\sigma^2=0.5$ & EM, $\sigma^2=2$ & EM, $\sigma^2=6$ & Split (exact) & Split (implicit) \\ \midrule"]
for h in (0.1,0.25,0.5,1.0,2.0,4.0):
    row=[]
    for k in ("0.5","2.0","6.0"):
        r=min(sl[k],key=lambda x:abs(x["h"]-h)); row.append(r)
    hh=row[0]["h"]
    L.append(rf"{hh:.2f} & {row[0]['em_closed']:.3f} & {row[1]['em_closed']:.3f} & {row[2]['em_closed']:.3f} & {row[0]['split_exact']:.3f} & {row[0]['split_impl']:.3f} \\")
L+= [r"\bottomrule", r"\end{tabular}"]
open("out/table_scalar_factor.tex","w").write("\n".join(L)+"\n"); print("\n".join(L))

# Tables 2-4 (motivating examples) and Table 6 (nonlinear model distances)
v = json.load(open("out/coupled_paths.json")); mo = json.load(open("out/motivating_examples.json"))
c = v["c"]
L = [r"\begin{tabular}{rrrrrrrr}", r"\toprule",
     r"& \multicolumn{2}{c}{Mean ratio} & & \multicolumn{2}{c}{Median ratio} & \multicolumn{2}{c}{Share $>1$} \\ \cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"$h$ & EM & Split & Bound & EM & Split & EM & Split \\ \midrule"]
for hk in ("0.05", "0.5", "1.0", "1.5"):
    r = c[hk]
    L.append(rf"{float(hk):g} & {r['em_mean']:.3g} & {r['sp_mean']:.3g} & {r['bound']:.3g} & {r['em_q'][2]:.3g} & {r['sp_q'][2]:.3g} & {r['em_frac_gt1']:.4f} & {r['sp_frac_gt1']:.4f} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_nonlinear_ratio.tex", "w").write("\n".join(L)+"\n")
# Table 6 with intervals (from coupled_paths_intervals.py)
ci = json.load(open("out/coupled_paths_intervals.json"))
def pm(mu, hw):
    dec = max(0, 2-int(math.floor(math.log10(abs(mu)))))   # three significant digits for the mean, same decimals for the half-width
    return rf"${mu:.{dec}f}\pm{hw:.{dec}f}$"
def pct(p, lo_hi):
    return rf"{100*p:.2f} [{100*lo_hi[0]:.2f}, {100*lo_hi[1]:.2f}]"
L = [r"\begin{tabular}{rcccrrcc}", r"\toprule",
     r"& \multicolumn{2}{c}{Mean ratio ($\pm$ 95\% CI)} & & \multicolumn{2}{c}{Median ratio} & \multicolumn{2}{c}{Share $>1$ in \% (95\% CI)} \\ \cmidrule(lr){2-3}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"$h$ & EM & Split & Bound & EM & Split & EM & Split \\ \midrule"]
for hk in ("0.05", "0.5", "1.0", "1.5"):
    r = ci[hk]
    L.append(rf"{float(hk):g} & {pm(r['em_mean'], r['em_hw'])} & {pm(r['sp_mean'], r['sp_hw'])} & {r['bound']:.3g} & {r['em_median']:.3g} & {r['sp_median']:.3g} & {pct(r['em_share'], r['em_share_ci'])} & {pct(r['sp_share'], r['sp_share_ci'])} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_nonlinear_ratio_ci.tex", "w").write("\n".join(L)+"\n")
GBM = mo["gbm"]
L = [r"\begin{tabular}{rrrcc}", r"\toprule", r"$t$ & Exact & Prior bound & Split (95\% CI) & EM (95\% CI) \\ \midrule"]
for i in range(1, len(GBM["t"]), 1):
    L.append(rf"{GBM['t'][i]:.2f} & {GBM['exact_at_grid'][i]:.3f} & {GBM['bound_at_grid'][i]:.3f} & {GBM['sp'][i]:.3f} [{GBM['sp_lo'][i]:.3f}, {GBM['sp_hi'][i]:.3f}] & {GBM['em'][i]:.3f} [{GBM['em_lo'][i]:.3f}, {GBM['em_hi'][i]:.3f}] \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_gbm.tex", "w").write("\n".join(L)+"\n")
ADD = mo["additive"]
L = [r"\begin{tabular}{rrrccc}", r"\toprule", r"$\sigma$ & $h$ & Steps & Empirical $W_1$ (batch 95\% CI) & EM exact & SDE exact \\ \midrule"]
for r in ADD["rows"]:
    L.append(rf"{r['sigma']:g} & {r['h']:g} & {r['n']} & {r['w1_mc']:.4f} [{r['batch_ci'][0]:.4f}, {r['batch_ci'][1]:.4f}] & {r['w1_exact_em']:.4f} & {r['w1_exact_sde']:.4f} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_additive.tex", "w").write("\n".join(L)+"\n")
POS = mo["positivity"]
L = [r"\begin{tabular}{rccc}", r"\toprule", r"$h$ & EM, Monte Carlo (95\% CI) & EM, exact & Split \\ \midrule"]
for i, h in enumerate(POS["h"]):
    L.append(rf"{h:g} & {POS['em_mc'][i]:.4f} [{POS['em_lo'][i]:.4f}, {POS['em_hi'][i]:.4f}] & {POS['em_exact'][i]:.4f} & {POS['split_mc'][i]:.4f} \\")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_positivity.tex", "w").write("\n".join(L)+"\n")
print(open("out/table_nonlinear_ratio.tex").read()); print(open("out/table_gbm.tex").read())

# Table 7 (classification experiment)
a = json.load(open("out/classification_agg.json"))
L = [r"\begin{tabular}{llcccc}", r"\toprule", r"Model & Solver & $h$ & Test accuracy & Train loss & Negative batches \\ \midrule"]
for m in ("lnsde", "gsde", "lsde"):
    for s in ("em", "split"):
        for h in ("0.25", "0.5", "1.0", "2.0"):
            x = a[f"{m}|{s}|{h}"]; neg = f"{x['neg']:.3f}" if m == "gsde" else "--"
            L.append(rf"{m.upper()} & {'EM' if s=='em' else 'Split'} & {float(h):g} & ${x['acc']:.3f}\pm{x['sd']:.3f}$ & {x['loss']:.3f} & {neg} \\")
    if m != "lsde": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
open("out/table_classification.tex", "w").write("\n".join(L)+"\n"); print("\n".join(L))

