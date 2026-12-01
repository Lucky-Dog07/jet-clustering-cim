"""Figures of the manuscript, read from results/ only.

  fig_eff.pdf       per-process efficiency: one-hot / bisection, float / 8 bit (bSB),
                    hardware bisection, best-permutation random null
  fig_scan.pdf      controlled K scan (all particles) and N scan (process K)
  fig_mass.pdf      resonance masses, hardware vs ee-kt reference, same pairing rule

usage: python make_figures_rev.py
output: results/figures/
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

OUT = os.path.join(paths.ROOT, "results", "figures")
PROCS = ("Z", "ZH", "ttbar")
PLAB = {"Z": r"$Z\to q\bar q$ ($K=2$)", "ZH": r"$ZH$ ($K=4$)", "ttbar": r"$t\bar t$ ($K=6$)"}
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "legend.frameon": False,
                     "xtick.direction": "in", "ytick.direction": "in", "pdf.fonttype": 42})


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x))


def fig_eff():
    b = pd.read_csv(os.path.join(paths.OFFLINE, "bsb_offline_real_data_delphes_it30000.csv"))
    n = pd.read_csv(os.path.join(paths.OFFLINE, "offline_null.csv"))
    arms = [("oh_tight_flt", "one-hot, float", "#9ecae1", None),
            ("oh_tight_T127", "one-hot, 8 bit", "#3182bd", None),
            ("bi_flt", "bisection, float", "#fdae6b", None),
            ("bi_T127", "bisection, 8 bit", "#e6550d", None),
            ("device", "bisection, WuYue", "#636363", "//")]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    w = 0.15
    for i, (col, lab, c, hatch) in enumerate(arms):
        src = n if col == "device" else b
        m = [src[src.process == p][col].mean() for p in PROCS]
        e = [se(src[src.process == p][col]) for p in PROCS]
        ax.bar(np.arange(3) + (i - 2) * w, m, w, yerr=e, color=c, hatch=hatch,
               edgecolor="k", lw=0.3, label=lab, error_kw=dict(lw=0.6, capsize=1.2))
    for j, p in enumerate(PROCS):
        v = n[n.process == p].null_occupancy.mean()
        ax.plot([j - 2.6 * w, j + 2.6 * w], [v, v], "k--", lw=0.8,
                label="random null" if j == 0 else None)
    ax.set_xticks(range(3))
    ax.set_xticklabels([PLAB[p] for p in PROCS])
    ax.set_ylabel("jet efficiency")
    ax.set_ylim(0, 1.18)
    ax.legend(ncol=3, fontsize=6, loc="upper center", handlelength=1.4, columnspacing=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_eff.pdf"))


def fig_scan():
    s = pd.read_csv(os.path.join(paths.OFFLINE, "controlled_scan.csv"))
    col = {"Z": "C0", "ZH": "C1", "ttbar": "C2"}
    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for p in PROCS:
        for ax, scan, x in ((axs[0], "K", "K"), (axs[1], "N", "N")):
            g = s[(s.scan == scan) & (s.process == p)]
            if scan == "N":
                g = g.groupby("N").filter(lambda t: len(t) >= 20)
            a = g.groupby(x)
            ax.errorbar(a.eff_T127.mean().index, a.eff_T127.mean(), a.eff_T127.apply(se),
                        color=col[p], marker="o", ms=2.5, lw=0.9, capsize=1.2, label=PLAB[p])
            ax.plot(a.eff_float.mean().index, a.eff_float.mean(), color=col[p], ls=":", lw=0.9)
            if scan == "K":
                ax.plot(a.null.mean().index, a.null.mean(), color=col[p], ls="--", lw=0.6, alpha=0.6)
    axs[0].set_xlabel("$K$ (all particles)")
    axs[1].set_xlabel("$N$ (hardest particles)")
    axs[0].set_ylabel("jet efficiency")
    axs[0].set_ylim(0.2, 1.02)
    axs[1].legend(fontsize=5.5, loc="lower left", handlelength=1.2)
    axs[0].text(0.04, 0.05, "solid: 8 bit\ndotted: float\ndashed: null", transform=axs[0].transAxes,
                fontsize=5.5, va="bottom")
    fig.tight_layout(w_pad=0.4)
    fig.savefig(os.path.join(OUT, "fig_scan.pdf"))


def fig_mass():
    e = pd.read_csv(os.path.join(paths.OFFLINE, "jet_observables_events.csv"))
    panels = [("ZH", ["mZ"], r"$m_{q\bar q}$ ($ZH$)", (40, 140)),
              ("ZH", ["mH"], r"$m_{b\bar b}$ ($ZH$)", (60, 170)),
              ("ttbar", ["mW1", "mW2"], r"$m_W$ ($t\bar t$)", (20, 140)),
              ("ttbar", ["mt1", "mt2"], r"$m_t$ ($t\bar t$)", (90, 240))]
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.7))
    for ax, (p, cols, lab, rng) in zip(axs, panels):
        g = e[e.process == p]
        bins = np.linspace(*rng, 23)
        r = np.concatenate([g[f"{c}_ref"] for c in cols])
        h = np.concatenate([g[f"{c}_hw"] for c in cols])
        ax.hist(r, bins, histtype="stepfilled", color="0.8", label="$ee$-$k_t$")
        ax.hist(h, bins, histtype="step", color="C3", lw=1.0, label="WuYue bisection")
        ax.set_xlabel(lab + " [GeV]")
        ax.set_yticks([])
    axs[0].set_ylabel("events")
    axs[0].legend(fontsize=6, loc="upper left")
    fig.tight_layout(w_pad=0.3)
    fig.savefig(os.path.join(OUT, "fig_mass.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_eff()
    fig_scan()
    fig_mass()
    print("wrote", OUT)
