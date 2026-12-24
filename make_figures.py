"""Figures 1-5, one vector PDF per panel (6.5 in text width). Reads out/*.json, writes figs/*.pdf.

Shaded regions mark where a factor or ratio exceeds one or a state is negative; bands show the stored intervals."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FixedLocator
from matplotlib.colors import LinearSegmentedColormap
from common import C_SP, C_EM, C_SI, C_AM, C_REF, C_DK
GRID = "#E9ECEF"; TXT = "#6B7480"

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "lines.linewidth": 1.0, "lines.markersize": 2.8, "legend.frameon": False, "legend.handlelength": 1.6,
    "errorbar.capsize": 1.5, "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
})
W, H = 2.08, 1.56                 # panel size in inches (3 panels at 0.32 of a 6.5 in text block)
L, B, R, T = 0.48, 0.39, 0.08, 0.06
AXW, AXH = W-L-R, H-B-T
F = "figs/"
import os; os.makedirs(F, exist_ok=True)
LAB = 7.5                         # direct-label font size
MS = 2.8; LW = 1.0; LWR = 0.8; ELW = 0.6
EB = dict(elinewidth=ELW, capsize=1.5)

def panel():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([L/W, B/H, AXW/W, AXH/H])
    grid(ax)
    return fig, ax
def grid(ax):
    ax.set_axisbelow(True); ax.yaxis.grid(True, color=GRID, lw=0.35, zorder=0)
def shade_y(ax, y0, y1, col, a=0.07):
    ax.axhspan(y0, y1, color=col, alpha=a, lw=0, zorder=0)
def shade_x(ax, x0, x1, col, a=0.07):
    ax.axvspan(x0, x1, color=col, alpha=a, lw=0, zorder=0)
def tag(ax, x, y, s, **kw):
    kw.setdefault("ha", "left"); kw.setdefault("va", "center")
    ax.text(x, y, s, color=TXT, fontsize=6.5, style="italic", **kw)
def band(ax, x, lo, hi, col, a=0.18, **kw):
    ax.fill_between(x, lo, hi, color=col, alpha=a, lw=0, zorder=1, **kw)
def finish(ax):
    ax.yaxis.set_label_coords(-0.32/AXW, 0.5)      # same y-label position in every panel
    ax.xaxis.set_label_coords(0.5, -0.215/AXH)     # same x-label baseline in every panel
def logminor(axis):
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)*0.1, numticks=50)); axis.set_minor_formatter(NullFormatter())
META = {"CreationDate": None}
def save(fig, ax, name):
    finish(ax); fig.savefig(F+name+".pdf", metadata=META); plt.close(fig)

sl = json.load(open("out/scalar_linear.json")); v = json.load(open("out/coupled_paths.json"))
u = json.load(open("out/uncertainty.json")); mo = json.load(open("out/motivating_examples.json"))
agg = json.load(open("out/classification_agg.json")); pd = json.load(open("out/classification_paired.json"))


# Figure 3 compares Euler-Maruyama with the split scheme (scalar linear model, coupled paths of the nonlinear model)
fig, ax = panel()
shade_y(ax, 1, 30, C_EM); shade_y(ax, 0.01, 1, C_SP, 0.05)
shades = {"0.5": C_AM, "2.0": C_EM, "6.0": C_DK}
r = sl["0.5"]; h = np.array([x["h"] for x in r])
for key in ("0.5", "2.0", "6.0"):
    ax.plot(h, [x["em_closed"] for x in sl[key]], color=shades[key], lw=LW, label={"0.5": r"$\sigma^2{=}0.5$", "2.0": r"$2$", "6.0": r"$6$"}[key], zorder=3)
ax.plot(h, [x["split_exact"] for x in r], color=C_SP, lw=LW+0.3, zorder=3); ax.plot(h, [x["split_impl"] for x in r], color=C_SI, ls="--", lw=LW, zorder=3)
hm = (0.25, 0.5, 1.0, 2.0, 4.0)
for key in ("0.5", "2.0", "6.0"):
    rows = [min(u["scalar_linear"][key], key=lambda x: abs(x["h"]-hq)) for hq in hm]
    xs = np.array([x["h"] for x in rows]); y = np.array([x["em_mc"] for x in rows]); e = 1.96*np.array([x["em_se"] for x in rows])
    band(ax, xs, y-e, y+e, shades[key])
    ax.errorbar(xs, y, yerr=e, color=shades[key], ls="none", marker="o", ms=MS, mfc="white", mew=0.8, zorder=4, **EB)
rows = [min(u["scalar_linear"]["0.5"], key=lambda x: abs(x["h"]-hq)) for hq in hm]   # split factor is free of sigma; sigma^2=0.5 keeps the log-normal mean well estimated
xs = np.array([x["h"] for x in rows]); y = np.array([x["split_exact_mc"] for x in rows]); e = 1.96*np.array([x["split_exact_se"] for x in rows])
band(ax, xs, np.maximum(y-e, 1e-3), y+e, C_SP)
ax.errorbar(xs, y, yerr=e, color=C_SP, ls="none", marker="s", ms=MS, mfc="white", mew=0.8, zorder=4, **EB)
ax.axhline(1, color=C_REF, lw=0.6, ls=":", zorder=2)
ax.set_yscale("log"); ax.set_ylim(0.01, 30); logminor(ax.yaxis); ax.set_xlim(0, 4.15); ax.set_xticks([0, 1, 2, 3, 4])
ax.set_xlabel(r"step size $h$"); ax.set_ylabel(r"one-step $W_1$ factor")
ax.text(0.12, 0.0135, "split, exact drift", color=C_SP, fontsize=LAB)
ax.text(1.85, 0.40, "split, implicit", color=C_SI, fontsize=LAB)
ax.text(0.12, 2.6, "EM", color=C_EM, fontsize=LAB)
tag(ax, 0.12, 8.0, "expansion", ha="left", va="center"); tag(ax, 2.35, 0.0125, "contraction", ha="left", va="bottom")
h_, l_ = ax.get_legend_handles_labels(); ax.legend(h_[:3], l_[:3], loc="upper right", ncol=3, handlelength=1.0, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
save(fig, ax, "fig3a")

a = v["a"]; t = np.array(a["t"])
fig, ax = panel()
shade_y(ax, -1000, 0, C_EM)
for key, col, mk, ls in (("em_y", C_EM, "o", "-"), ("em_x", C_EM, "o", "--"), ("sp_y", C_SP, "s", "-"), ("sp_x", C_SP, "s", "--")):
    ax.plot(t, a[key], color=col, ls=ls, lw=LWR+(0.3 if col == C_SP else 0), marker=mk, ms=MS, mfc=col if ls == "-" else "white", mew=0.8, zorder=3)
ax.set_yscale("symlog", linthresh=0.01, linscale=0.6)
ax.set_yticks([-100, -1, 0, 1, 100]); ax.set_yticklabels([r"$-10^2$", r"$-1$", "0", "1", r"$10^2$"]); ax.yaxis.set_minor_locator(FixedLocator([]))
ax.axhline(0, color=C_REF, lw=0.6, ls=":", zorder=2)
ax.set_ylim(-400, 400)
ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"state $Z_t$ (symlog)")
ax.set_xlim(-0.3, 15.6); ax.set_xticks([0, 4, 8, 12])
ax.text(12.5, a["em_y"][-1], "EM", color=C_EM, fontsize=LAB, ha="left", va="center")
ax.text(12.9, 0.03, "split", color=C_SP, fontsize=LAB, ha="left", va="bottom")
tag(ax, 15.4, -0.25, "negative", ha="right", va="center")
save(fig, ax, "fig3b")

c = v["c"]
fig, ax = panel()
shade_x(ax, 0, 4, C_EM); shade_x(ax, -6, 0, C_SP, 0.05)
bins = np.linspace(-6, 4, 61)
for hk, ls in (("0.5", "--"), ("1.5", "-")):
    for key, col in (("em_log10", C_EM), ("sp_log10", C_SP)):
        x = np.array(c[hk][key]); x = np.clip(x[np.isfinite(x)], bins[0], bins[-1])
        if hk == "1.5":
            ax.hist(x, bins=bins, density=True, histtype="stepfilled", color=col, alpha=0.28, lw=0, zorder=2)
        ax.hist(x, bins=bins, density=True, histtype="step", color=col, ls=ls, lw=LW if hk == "1.5" else 0.8, zorder=3)
ax.axvline(0, color=C_REF, lw=0.6, ls=":", zorder=2)
ax.set_xlabel(r"$\log_{10}\,\|D_T\|_1/\|D_0\|_1$"); ax.set_ylabel("density")
ax.set_xlim(-6, 4); ax.set_xticks([-6, -4, -2, 0, 2, 4])
ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.4, 0.8, 1.2])
ax.text(2.35, 0.82, "EM", color=C_EM, fontsize=LAB, ha="left", va="top")
ax.text(-5.85, 0.62, "EM", color=C_EM, fontsize=LAB, ha="left", va="top")
ax.text(-1.25, 0.90, "split", color=C_SP, fontsize=LAB, ha="left", va="top")
tag(ax, 3.95, 0.45, "grows", ha="right", va="center"); tag(ax, -5.85, 0.99, "contracts", ha="left", va="center")
ax.plot([], [], color="#333333", ls="--", lw=0.8, label=r"$h=0.5$"); ax.plot([], [], color="#333333", ls="-", lw=LW, label=r"$h=1.5$")
ax.legend(loc="upper center", ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.1)
save(fig, ax, "fig3c")

# Figure 4 shows positivity of the geometric model and the convergence test (intervals from uncertainty.py)
geo_u = u["geometric"]; hk = ["0.05", "0.1", "0.2", "0.5", "1.0"]; hv = [float(k) for k in hk]
fig, ax = panel()
for nm, ci, col, mk in (("neg_split", "split_ci", C_SP, "s"), ("neg_em", "em_ci", C_EM, "o")):
    y = np.array([geo_u[k][nm] for k in hk]); lo = np.array([geo_u[k][ci][0] for k in hk]); hi = np.array([geo_u[k][ci][1] for k in hk])
    band(ax, hv, lo, hi, col)
    ax.plot(hv, y, color=col, lw=LWR, zorder=2)
    ax.errorbar(hv, y, yerr=[np.maximum(y-lo, 0), np.maximum(hi-y, 0)], color=col, marker=mk, ms=MS+0.4, ls="none", zorder=4, **EB)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1"]); logminor(ax.xaxis)
ax.set_xlim(0.04, 1.25)
ax.set_ylim(-0.04, 1.06); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel(r"step size $h$"); ax.set_ylabel("share of paths")
ax.text(0.046, 0.95, "EM", color=C_EM, fontsize=LAB, ha="left", va="center"); ax.text(0.5, 0.09, "split", color=C_SP, fontsize=LAB, ha="center")
save(fig, ax, "fig4a")
fig, ax = panel(); eps = geo_u["0.1"]["dkw_eps"]
shade_x(ax, -0.4, 0, C_EM)
for nm, col in (("minz_em", C_EM), ("minz_sp", C_SP)):
    x = np.array(geo_u["0.1"][nm]); F_ = np.arange(1, len(x)+1)/len(x)
    ax.fill_between(x, np.clip(F_-eps, 0, 1), np.clip(F_+eps, 0, 1), step="post", color=col, alpha=0.22, lw=0, zorder=1)
    ax.step(x, F_, where="post", color=col, lw=LW+(0.3 if col == C_SP else 0), zorder=3)
ax.axvline(0, color=C_REF, lw=0.6, ls=":", zorder=2)
ax.set_xlim(-0.4, 0.2); ax.set_ylim(0, 1.02); ax.set_xticks([-0.4, -0.2, 0, 0.2]); ax.set_xticklabels(["", r"$-0.2$", "0", "0.2"])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel(r"minimum state per path"); ax.set_ylabel("empirical CDF")
ax.text(-0.13, 0.55, "EM", color=C_EM, fontsize=LAB, ha="right"); ax.text(0.065, 0.45, "split", color=C_SP, fontsize=LAB)
tag(ax, -0.385, 0.93, "negative", ha="left")
save(fig, ax, "fig4b")
conv = u["convergence"]; fig, ax = panel(); hh = np.array(conv["h"])
for nm, col, mk in (("em", C_EM, "o"), ("split", C_SP, "s")):
    y = np.array(conv[nm]); se = 1.96*np.array(conv[nm+"_se"])
    band(ax, hh, y-np.minimum(se, 0.95*y), y+se, col)
    ax.errorbar(hh, y, yerr=[np.minimum(se, 0.95*y), se], color=col, marker=mk, ms=MS, lw=LW+(0.3 if col == C_SP else 0), zorder=4, **EB)
ax.set_xscale("log"); ax.set_yscale("log")
ax.plot(hh[3:], 0.45*conv["split"][-1]*(hh[3:]/hh[-1]), color=C_REF, ls=":", lw=LWR, zorder=2)
ax.text(hh[4], 0.45*conv["split"][-1]*(hh[4]/hh[-1])*0.62, "slope 1", color=C_REF, fontsize=7, ha="left", va="top")
ax.plot(hh[-3:], 2.2*conv["em"][-1]*(hh[-3:]/hh[-1])**0.5, color=C_REF, ls="--", lw=0.7, zorder=2)
ax.text(hh[-1], 2.2*conv["em"][-1]*2.4, "slope 1/2", color=C_REF, fontsize=7, ha="left", va="bottom")
ax.set_xlabel(r"step size $h$"); ax.set_ylabel(r"strong error at $T=1$")
ax.set_xticks([2.0**-k for k in (8, 6, 4, 2)]); ax.set_xticklabels([r"$2^{-8}$", r"$2^{-6}$", r"$2^{-4}$", r"$2^{-2}$"])
ax.xaxis.set_minor_locator(FixedLocator([2.0**-k for k in (7, 5, 3, 1)])); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlim(2**-8.4, 2**-0.6); logminor(ax.yaxis)
ax.text(0.03, conv["em"][4]*1.25, "EM", color=C_EM, fontsize=LAB, ha="right", va="bottom")
ax.text(0.09, conv["split"][3]*0.95, "split", color=C_SP, fontsize=LAB, ha="left", va="top")
ax.set_ylim(2e-4, 0.4)
save(fig, ax, "fig4c")

# Figure 5 shows the trained classifiers (h = 0.25, 0.5, 1, 2), markers only
hs5 = [0.25, 0.5, 1.0, 2.0]; xt = ["0.25", "0.5", "1", "2"]
def xaxis5(ax):
    ax.set_xscale("log"); ax.set_xticks(hs5); ax.set_xticklabels(xt); logminor(ax.xaxis); ax.set_xlim(0.19, 2.65)
    ax.set_xlabel(r"maximum step size $h$")
fig, ax = panel()
for solver, col, mk, dx in (("em", C_EM, "o", 0.95), ("split", C_SP, "s", 1.05)):
    y = np.array([agg[f"gsde|{solver}|{h}"]["neg"] for h in hs5]); sd = np.array([agg[f"gsde|{solver}|{h}"]["neg_sd"] for h in hs5])
    xs = [h*dx for h in hs5]
    band(ax, xs, np.clip(y-sd, 0, 1), np.clip(y+sd, 0, 1), col)
    ax.plot(xs, y, color=col, lw=LWR, zorder=2)
    ax.errorbar(xs, y, yerr=sd, color=col, marker=mk, ms=MS+0.4, ls="none", zorder=4, **EB)
xaxis5(ax); ax.set_ylabel("share of batches"); ax.set_ylim(-0.04, 1.06)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.text(0.42, 0.80, "EM", color=C_EM, fontsize=LAB, ha="right", va="center"); ax.text(1.0, 0.09, "split", color=C_SP, fontsize=LAB, ha="center")
save(fig, ax, "fig5a")
fig, ax = panel()
off = {("lnsde", "em"): 0.81, ("lnsde", "split"): 0.89, ("gsde", "em"): 0.99, ("gsde", "split"): 1.08}
C_LS = C_REF   # LSDE-type control: its EM and split runs are identical, so it is one series
for model, mfc in (("lnsde", "white"), ("gsde", None)):
    for solver, col, mk in (("em", C_EM, "o"), ("split", C_SP, "s")):
        y = [agg[f"{model}|{solver}|{h}"]["acc"] for h in hs5]; sd = [agg[f"{model}|{solver}|{h}"]["sd"] for h in hs5]
        ax.errorbar([h*off[(model, solver)] for h in hs5], y, yerr=sd, color=col, ls="none", marker=mk, ms=MS+0.4,
                    mfc=mfc if mfc else col, mew=0.8, zorder=4, **EB)
y = [agg[f"lsde|em|{h}"]["acc"] for h in hs5]; sd = [agg[f"lsde|em|{h}"]["sd"] for h in hs5]
ax.errorbar([h*1.20 for h in hs5], y, yerr=sd, color=C_LS, ls="none", marker="D", ms=MS, mew=0.8, zorder=4, **EB)
ref = agg["gsde|em|1.0"]["ref"]; ax.axhline(ref, color=C_REF, ls=":", lw=LWR, zorder=2)
ax.text(2.6, ref-0.0015, "reference", color=C_REF, fontsize=7, ha="right", va="top")
xaxis5(ax); ax.set_ylabel("test accuracy"); ax.set_ylim(0.86, 0.957); ax.set_yticks([0.86, 0.88, 0.9, 0.92, 0.94])
hl = [ax.errorbar([], [], yerr=[], color=C_EM, marker="o", ls="none", ms=MS+0.4, **EB), ax.errorbar([], [], yerr=[], color=C_SP, marker="s", ls="none", ms=MS+0.4, **EB),
      ax.errorbar([], [], yerr=[], color="#333333", marker="o", ls="none", ms=MS+0.4, **EB), ax.errorbar([], [], yerr=[], color="#333333", marker="o", mfc="white", mew=0.8, ls="none", ms=MS+0.4, **EB),
      ax.errorbar([], [], yerr=[], color=C_LS, marker="D", ls="none", ms=MS, mew=0.8, **EB)]
ax.legend(hl, ["EM", "split", "GSDE", "LNSDE", "LSDE"], loc="upper left", ncol=3, fontsize=7, handlelength=0.7, handletextpad=0.2, columnspacing=0.4, borderaxespad=0.05)
save(fig, ax, "fig5b")
fig, ax = panel()
shade_y(ax, 0, 3.0, C_SP, 0.05); shade_y(ax, -2.5, 0, C_EM, 0.06)
C_PD = "#2B2F36"
for model, mfc, dx in (("lnsde", "white", 0.90), ("gsde", None, 1.0)):
    m_ = 100*np.array([pd[f"{model}|{h}"]["mean"] for h in hs5]); lo = 100*np.array([pd[f"{model}|{h}"]["ci_lo"] for h in hs5]); hi = 100*np.array([pd[f"{model}|{h}"]["ci_hi"] for h in hs5])
    ax.errorbar([h*dx for h in hs5], m_, yerr=[m_-lo, hi-m_], color=C_PD, marker="o", ms=MS+0.4, ls="none", mfc=mfc if mfc else C_PD, mew=0.8, zorder=4, **EB)
m_ = 100*np.array([pd[f"lsde|{h}"]["mean"] for h in hs5])
ax.errorbar([h*1.11 for h in hs5], m_, yerr=0*m_, color=C_LS, marker="D", ms=MS, ls="none", mew=0.8, zorder=4, **EB)
ax.axhline(0, color=C_REF, ls=":", lw=LWR, zorder=2)
xaxis5(ax); ax.set_ylabel(r"split $-$ EM accuracy (pp)"); ax.set_ylim(-2.5, 3.0); ax.set_yticks([-2, -1, 0, 1, 2, 3])
ax.set_yticklabels([r"$-2$", r"$-1$", "0", "1", "2", "3"])
tag(ax, 0.2, 1.75, "split higher", ha="left"); tag(ax, 0.2, -2.1, "EM higher", ha="left")
ax.plot([], [], color=C_PD, marker="o", ls="none", ms=MS+0.4, label="GSDE"); ax.plot([], [], color=C_PD, marker="o", mfc="white", mew=0.8, ls="none", ms=MS+0.4, label="LNSDE")
ax.plot([], [], color=C_LS, marker="D", ls="none", ms=MS, mew=0.8, label="LSDE")
ax.legend(loc="upper left", ncol=3, handlelength=0.8, handletextpad=0.25, columnspacing=0.8, borderaxespad=0.05)
save(fig, ax, "fig5c")

# Figure 1 (two panels at 0.48 of the text width) and Figure 2 (one-step factor maps, closed forms)
from matplotlib.colors import TwoSlopeNorm
mo = json.load(open("out/motivating_examples.json")); v = json.load(open("out/coupled_paths.json"))
WN = 3.12; H = 1.75; AXH = H-B-T                  # 0.48 x 6.5 in
def panel_n():
    fig = plt.figure(figsize=(WN, H)); ax = fig.add_axes([L/WN, B/H, (WN-L-R)/WN, AXH/H]); grid(ax); return fig, ax
def finish_n(ax, axw):
    ax.yaxis.set_label_coords(-0.32/axw, 0.5); ax.xaxis.set_label_coords(0.5, -0.215/AXH)

GBM = mo["gbm"]; t = np.array(GBM["t"]); tf = np.linspace(0, GBM["T"], 200)
fig, ax = panel_n()
ax.axvspan(GBM["t_cross"], GBM["T"]+0.05, color=C_AM, alpha=0.12, lw=0, zorder=0)
ax.axvline(GBM["t_cross"], color=C_AM, lw=0.6, ls="-", zorder=1)
ax.plot(tf, np.exp(-GBM["m"]*tf), color=C_SP, lw=LWR, zorder=2)
ax.plot(tf, 2*np.exp(-(GBM["sigma2"]/2-GBM["m"])*tf), color=C_REF, ls="--", lw=LWR, zorder=2)
for k, col, mk in (("em", C_EM, "o"), ("sp", C_SP, "s")):
    y = np.array(GBM[k]); lo = np.array(GBM[k+"_lo"]); hi = np.array(GBM[k+"_hi"])
    band(ax, t, lo, hi, col)
    ax.errorbar(t, y, yerr=[y-lo, hi-y], color=col, marker=mk, ms=MS+0.4, mfc="white", mew=0.8, lw=LW+(0.3 if col == C_SP else 0), zorder=4, **EB)
ax.set_yscale("log"); ax.set_xlim(0, GBM["T"]+0.05); ax.set_ylim(0.08, 4)
ax.set_yticks([0.1, 0.3, 1, 3]); ax.set_yticklabels(["0.1", "0.3", "1", "3"]); logminor(ax.yaxis)
ax.set_xticks([0, 0.5, 1, 1.5]); ax.set_xticklabels(["0", "0.5", "1", "1.5"])
ax.set_xlabel(r"time $t$"); ax.set_ylabel(r"$W_1(\mathrm{Law}(Z_t),\delta_0)$")
ax.text(0.55, 2.2, "EM", color=C_EM, fontsize=LAB, ha="center", va="bottom")
ax.text(0.04, 0.42, "exact, split", color=C_SP, fontsize=LAB, ha="left", va="top")
ax.text(1.12, 0.092, "bound", color=C_REF, fontsize=LAB, ha="center", va="bottom")
tag(ax, GBM["t_cross"]+0.03, 3.1, "bound below exact", ha="left", va="center")
finish_n(ax, WN-L-R); fig.savefig(F+"fig1a.pdf", metadata=META); plt.close(fig)

POS = mo["positivity"]
fig, ax = panel_n()
ax.fill_between(POS["h_fine"], 0, POS["exact_fine"], color=C_EM, alpha=0.08, lw=0, zorder=0)
ax.plot(POS["h_fine"], POS["exact_fine"], color=C_EM, lw=LWR, zorder=2)
y = np.array(POS["em_mc"]); lo = np.array(POS["em_lo"]); hi = np.array(POS["em_hi"])
band(ax, POS["h"], lo, hi, C_EM, 0.22)
ax.errorbar(POS["h"], y, yerr=[y-lo, hi-y], color=C_EM, marker="o", ms=MS+0.4, mfc="white", mew=0.8, ls="none", zorder=4, **EB)
ax.plot(POS["h"], POS["split_mc"], "-", color=C_SP, lw=LW+0.3, zorder=3)
ax.plot(POS["h"], POS["split_mc"], "s", color=C_SP, ms=MS+0.4, mfc="white", mew=0.8, zorder=4)
ax.set_xscale("log"); ax.set_xticks([0.01, 0.1, 1]); ax.set_xticklabels(["0.01", "0.1", "1"]); logminor(ax.xaxis)
ax.set_ylim(-0.04, 1.06); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
ax.set_xlabel(r"step size $h$"); ax.set_ylabel("share of paths")
ax.text(0.14, 0.45, "EM", color=C_EM, fontsize=LAB, ha="left"); ax.text(0.45, 0.80, "exact", color=C_EM, fontsize=LAB, ha="center")
ax.text(1.0, 0.07, "split", color=C_SP, fontsize=LAB, ha="center")
finish_n(ax, WN-L-R); fig.savefig(F+"fig1b.pdf", metadata=META); plt.close(fig)

# Factor maps from the closed forms, EM rho(h, sigma^2) from Proposition 3.5 and eq. (16), split with the exact drift flow kappa = e^{-mh}.
from common import em_w1_factor
m = 1.0
hh = np.linspace(0.005, 3.0, 400); ss = np.linspace(0.0, 4.0, 320)
HH, SS = np.meshgrid(hh, ss)
alpha = 1 - m*HH; beta = np.sqrt(SS*HH) + 1e-12
from math import erf
Phi = np.vectorize(lambda x: 0.5*(1+erf(x/np.sqrt(2))))
rho = alpha*(2*Phi(alpha/beta) - 1) + 2*beta*np.exp(-(alpha/beta)**2/2)/np.sqrt(2*np.pi)
chk = em_w1_factor(m, 2.0, 1.5); i, j = np.argmin(abs(ss-2.0)), np.argmin(abs(hh-1.5))
assert abs(rho[i, j] - em_w1_factor(m, ss[i], hh[j])) < 1e-9
logF = {"em": np.log(rho), "split": -m*HH}
norm = TwoSlopeNorm(vcenter=0.0, vmin=-2.0, vmax=2.0); lev = np.linspace(-2, 2, 17)
CM = LinearSegmentedColormap.from_list("navy_vermilion", ["#0E2147", C_SP, "#6F8FC4", "#DCE5F2", "#FFFFFF", "#F7D9CF", "#E88B70", C_EM, "#6E1E12"])
HF = 1.95; AXW2 = 2.30; AXH2 = HF-B-T
for key in ("em", "split"):
    wr = 0.10 if key == "em" else 0.62; Wb = L + AXW2 + wr
    fig = plt.figure(figsize=(Wb, HF)); ax = fig.add_axes([L/Wb, B/HF, AXW2/Wb, AXH2/HF])
    cf = ax.contourf(HH, SS, logF[key], levels=lev, cmap=CM, norm=norm, extend="both")
    if key == "em":
        ax.contour(HH, SS, rho, levels=[1.0], colors="black", linewidths=LW)
        sg = np.linspace(0.5, 4, 100); ax.plot(np.pi/2/sg, sg, color="black", lw=LWR, ls=":")
        ax.axvline(2.0/m, color="black", lw=LWR, ls="--")
        ax.text(2.45, 3.3, r"$\rho_{\rm EM}>1$", fontsize=LAB, ha="center", va="center", color="white")
        ax.text(0.55, 0.62, r"$\rho_{\rm EM}<1$", fontsize=LAB, ha="center", va="center", color="#111111")
        ax.text(2.04, 0.18, r"$h=2/m$", fontsize=6.5, ha="left", va="center")
        ax.text(0.62, 3.75, r"$\rho_{\rm EM}=1$", fontsize=6.5, ha="left", va="center")
    else:
        ax.text(1.5, 2.25, r"$\kappa=e^{-mh}<1$", fontsize=LAB, ha="center", va="center", color="white")
        ax.text(1.5, 1.7, r"for every $\sigma$", fontsize=LAB, ha="center", va="center", color="white")
        cax = fig.add_axes([(L+AXW2+0.08)/Wb, B/HF, 0.08/Wb, AXH2/HF])
        cb = fig.colorbar(cf, cax=cax, ticks=[-2, -1, 0, 1, 2]); cb.ax.tick_params(width=0.5, length=2, labelsize=7.5)
        cb.outline.set_linewidth(0.5); cb.set_label("log one-step factor", fontsize=8, labelpad=2)
    ax.set_xlim(0, 3); ax.set_ylim(0, 4); ax.set_xticks([0, 1, 2, 3]); ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel(r"step size $mh$"); ax.set_ylabel(r"noise level $\sigma^2/m$")
    for side in ("top", "right"): ax.spines[side].set_visible(True)
    ax.yaxis.set_label_coords(-0.32/AXW2, 0.5); ax.xaxis.set_label_coords(0.5, -0.215/AXH2)
    fig.savefig(F+("fig2a.pdf" if key == "em" else "fig2b.pdf"), metadata=META); plt.close(fig)
print("figures written to", F)
