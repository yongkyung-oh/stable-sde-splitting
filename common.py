"""Shared helpers for the Monte Carlo experiments: closed-form Euler-Maruyama factor, test drifts, one-step maps. numpy only."""
import numpy as np
from math import erf, exp, sqrt, pi

def Phi_N(x): return 0.5*(1+erf(x/sqrt(2)))
def phi(x): return exp(-x*x/2)/sqrt(2*pi)

def em_w1_factor(m, sig2, h):
    """Closed-form E|1-u+sqrt(s u) xi|, u=m h, s=sig2/m: one-step W1 factor of Euler-Maruyama
    (scalar linear drift -m z, multiplicative noise sigma z, same-W coupling)."""
    u = m*h; s = sig2/m; alpha = 1-u; beta = sqrt(s*u)          # alpha = 1-mh, beta = sigma sqrt(h) as in eq. (16)
    return alpha*(2*Phi_N(alpha/beta)-1)+2*beta*phi(alpha/beta)

def f_nl(z): return -2.0*z+np.sin(z)          # one-sided Lipschitz constant -m, m=1

def implicit_euler_nl(z, h, iters=40):
    """Solve w - h f(w) = z elementwise (g'(w)=1+2h-h cos w >= 1+h > 0, Newton)."""
    w = z/(1+2*h)
    for _ in range(iters):
        g = (1+2*h)*w - h*np.sin(w) - z
        w = w - g/(1+2*h-h*np.cos(w))
    return w

def step_em(z, h, dW, sig, drift):
    return z + h*drift(z) + sig*z*dW

def step_split(z, h, dW, sig, drift_step):
    M = np.exp(sig*dW - 0.5*sig**2*h)
    return M*drift_step(z, h)

def apply_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8.5,
        "axes.titlesize": 8.5, "legend.fontsize": 7, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "lines.linewidth": 1.3, "lines.markersize": 3.5, "figure.figsize": (2.6, 2.0),
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
# colour-blind-safe (Okabe-Ito)
C_EM = "#D55E00"; C_SP = "#0072B2"; C_SI = "#009E73"; C_REF = "#444444"
