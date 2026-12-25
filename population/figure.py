"""Supplement S1. Matched populations and random-pixel distributions.

Regenerate the random pixels for the three empirical survival curves.
All numerical lines join stored evaluations or are exact empirical step curves.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
ST = ROOT / "study"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

COL = {0: "#4B5563", 4: "#0072B2", 16: "#D55E00"}
MARK_COL = {0.3: "#56B4E9", 1.0: "#A63603"}
MODEL = {0: "Poisson", 4: r"Cox $\mu=4$", 16: r"Cox $\mu=16$"}
LW = 2.0

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.labelsize": 13,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def panel(ax, label):
    ax.text(0.0, 1.035, f"({label})", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=14, fontweight="bold",
            clip_on=False)


def finish(fig, name):
    # Fixed canvases keep size and typography consistent across the report.
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def light_grid(ax, axis="y"):
    ax.grid(axis=axis, which="major", color="#E2E6EA", lw=0.7, zorder=0)
    ax.set_axisbelow(True)


def pd_figure():
    hist = pd.read_csv(ST / "pgfl_hist31.csv").query("density == .04 and w == .75")
    tails = pd.read_csv(ST / "pgfl_tails31.csv").query("density == .04 and w == .75")
    moments = pd.read_csv(ST / "pgfl31.csv").query("density == .04 and w == .75")
    ref = moments[moments.model == "poisson"].iloc[0]
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 5.05))
    fig.subplots_adjust(left=.075, right=.987, bottom=.17, top=.82, wspace=.22)
    for mu, model in [(0, "poisson"), (4, "C4mark"), (16, "C16mark")]:
        h = hist[hist.model == model].sort_values("lo")
        edges = np.r_[h.lo.to_numpy(), h.hi.iloc[-1]]
        # A zero-count bin is a gap on the logarithmic axis, never a pseudocount.
        vals = np.where(h["count"].to_numpy() > 0, h.density_value.to_numpy(), np.nan)
        axs[0].stairs(vals, edges, color=COL[mu], lw=1.8, label=MODEL[mu])
        from simulate import ST as CACHE, mc_task
        CACHE.mkdir(exist_ok=True)
        if not (CACHE / f"pgfl_mc_0_{mu}.npz").exists():
            mc_task((0, mu))
        raw = np.load(CACHE / f"pgfl_mc_0_{mu}.npz")
        k = list(raw["models"]).index(model)
        s = np.sort(raw["values"][:, k, 1])
        threshold = (s-ref["mean"])/ref.sd
        survival = 1 - (np.arange(len(s))+1)/len(s)
        take = (threshold >= 0) & (threshold <= 15) & (survival > 0)
        axs[1].step(threshold[take], survival[take], where="post", color=COL[mu],
                    lw=1.8)
        q = tails[tails.model == model]
        pos = q.probability > 0
        good = q[pos]
        axs[1].errorbar(good.nsigma, good.probability,
                        yerr=np.array([good.probability-good.lo, good.hi-good.probability]),
                        fmt="o", color=COL[mu], mfc="white", ms=4, capsize=3,
                        elinewidth=1.1, zorder=4)
        for _, row in q[~pos].iterrows():
            axs[1].plot(row.nsigma, row.hi, marker="v", mfc="white", mec=COL[mu],
                        color=COL[mu], ms=6, zorder=4)
    axs[0].set(xlim=(0, .35), ylim=(5e-4, 250), yscale="log",
               xlabel="Pixel intensity I (intrinsic flux)", ylabel="Histogram density")
    axs[1].set(xlim=(0, 14), ylim=(1e-5, .5), yscale="log",
               xlabel=r"Threshold $z=(I_0-\bar I_{\rm P})/\sigma_{\rm P}$",
               ylabel=r"Exceedance probability $P(I>I_0)$",
               xticks=[0, 3, 5, 8, 12, 14])
    for ax in axs:
        light_grid(ax)
    fig.legend(handles=[Line2D([], [], color=COL[m], lw=LW,
                               label=MODEL[m] + (" (coupled marks)" if m else ""))
                        for m in [0, 4, 16]], loc="upper center", bbox_to_anchor=(.53, .985),
               frameon=False, ncol=3, columnspacing=1.9, handlelength=2.1)
    axs[1].legend(handles=[
        Line2D([], [], marker="o", mfc="white", color="#353535", ls="", ms=4,
               label="Pointwise 95% intervals"),
        Line2D([], [], marker="v", mfc="white", color="#353535", ls="", ms=6,
               label="Zero-count upper limit")], loc="lower left", frameon=False,
        fontsize=10.5, handletextpad=.5)
    for ax, letter in zip(axs, "ab"):
        panel(ax, letter)
    finish(fig, "FigS1")



import sys
from scipy.stats import ncx2, norm
from scipy.integrate import quad
sys.path.insert(0, str(ROOT.parent / 'synthetic/d1/p75/reference33/reference32/reference31'))
from process31 import CLUSTER_WIDTH, parameters, W
def theoretical(density, mu, radii):
    """Planar integrals; periodic errors are negligible at these radii."""
    lb, lc, kp = parameters(density, mu)
    a = CLUSTER_WIDTH
    out = []
    errors = []
    for r in radii:
        if mu == 0:
            contact = np.exp(-density * np.pi * r*r)
            Q = 1.
            err = 0.
        else:
            C = r + 12*a
            def p(c):
                return ncx2.cdf((r/a)**2, 2, (c/a)**2)
            j, e1 = quad(lambda c: 2*np.pi*c*np.expm1(-mu*p(c)), 0, C,
                         epsabs=1e-10, epsrel=1e-11, limit=150)
            Q, e2 = quad(lambda c: c/a**2*np.exp(-c*c/(2*a*a)-mu*p(c)),
                         0, C, epsabs=1e-11, epsrel=1e-11, limit=150)
            tail1 = 2*np.pi*a*a*np.exp(-72) + 2*np.pi*r*a*np.sqrt(2*np.pi)*norm.sf(12)
            tail2 = np.exp(-C*C/(2*a*a))
            contact = np.exp(-lb*np.pi*r*r+kp*j)
            err = kp*e1+e2+kp*mu*tail1+tail2
        pb = lc/density
        palm = contact * (1-pb+pb*Q)
        bh, bl = 1.6*pb, .4*pb
        out.append([1-contact, 1-palm,
                    1-contact*(1-bh+bh*Q), 1-contact*(1-bl+bl*Q)])
        errors.append(err)
    return np.array(out), np.array(errors)



if __name__ == "__main__":
    if "--regenerated" not in sys.argv:
        ST = ROOT / "reference"
    for mu, expected in [(4, .436878), (16, .359981)]:
        value = theoretical(.04, mu, [.45*W])[0][0, 1]
        print("offspring mean", mu, "neighbor probability", value)
        np.testing.assert_allclose(value, expected, atol=5e-7, rtol=0.)
    tails = pd.read_csv(ST / "pgfl_tails31.csv").query("density == .04 and w == .75")
    for z, target in [(3, .59), (8, 2.07)]:
        sub = tails[tails.nsigma == z].set_index("model").probability
        ratio = sub["C16mark"] / sub["C4mark"]
        np.testing.assert_allclose(ratio, target, atol=.005, rtol=0.)
        print("threshold", z, "tail ratio", ratio)
    pd_figure()
