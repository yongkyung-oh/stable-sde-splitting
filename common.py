"""Helpers shared by the Monte Carlo scripts (closed-form EM factor, test drifts, one-step maps)."""
import numpy as np
from math import erf, exp, sqrt, pi

def Phi_N(x): return 0.5*(1+erf(x/sqrt(2)))
def phi(x): return exp(-x*x/2)/sqrt(2*pi)

def em_w1_factor(m, sig2, h):
    """One-step W1 factor of EM for dZ = -mZ dt + sigma Z dW under the synchronous coupling.

    Returns E|1 - u + sqrt(s u) xi| with u = m h and s = sig2/m (eq. 16 of the paper)."""
    u = m*h; s = sig2/m; alpha = 1-u; beta = sqrt(s*u)          # alpha = 1-mh, beta = sigma sqrt(h) as in eq. (16)
    return alpha*(2*Phi_N(alpha/beta)-1)+2*beta*phi(alpha/beta)

def f_nl(z): return -2.0*z+np.sin(z)          # one-sided Lipschitz constant -m, m=1

def implicit_euler_nl(z, h, iters=40):
    """Solve w - h f(w) = z elementwise by Newton; g'(w) = 1 + 2h - h cos w >= 1 + h > 0."""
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
# figure palette: split (emphasis) navy, EM vermilion, implicit drift step teal, sigma steps amber, references slate
C_SP = "#1F3B73"; C_EM = "#D1462F"; C_SI = "#2A9D8F"; C_AM = "#E9A23B"; C_REF = "#5B6770"; C_DK = "#8C2A1C"
