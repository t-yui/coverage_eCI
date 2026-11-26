#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Create the figures of the paper from the results."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eci_intervals import PALETTE, LINESTYLES, INK, INK_SECONDARY, GRID

ROOT = Path(__file__).resolve().parents[1]

CONFIG = {
    "EXACT_DIR": ROOT / "results_exact",
    "REANALYSIS_DIR": ROOT / "results_reanalysis",
    "OUTPUT_DIR": ROOT / "results_for_paper" / "images",
    # number of GCMs in the panel for the population mean in the figure of the exact coverage
    "POPULATION_PANEL_L": 3,
}

plt.rcParams.update(
    {
        "font.size": 8.5,
        "axes.edgecolor": INK_SECONDARY,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
    }
)


def style(ax):
    ax.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def panel_label(ax, letter):
    ax.set_title(letter, loc="left", fontsize=10, fontweight="bold", color=INK)


def figure_exact():
    d = pd.read_csv(Path(CONFIG["EXACT_DIR"]) / "distant_gcm.csv")
    sp = pd.read_csv(Path(CONFIG["EXACT_DIR"]) / "superpopulation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)
    axes = axes.ravel()
    for ax, alpha, letter in zip(axes[:2], [0.05, 0.34], ["A", "B"]):
        sub = d[np.isclose(d["alpha"], alpha)]
        for k, L in enumerate(sorted(sub["L"].unique())):
            s = sub[sub["L"] == L]
            ax.plot(
                s["beta"],
                s["coverage_eci"],
                color=PALETTE[k],
                ls=LINESTYLES[k],
                lw=1.4,
            )
        ax.axhline(1 - alpha, color=INK_SECONDARY, lw=0.8, ls=":")
        ax.set_xlabel(r"$\beta$")
        ax.set_ylabel(r"Coverage of $I_{\mathrm{eCI}}$ for $\mu_L(\theta_0)$")
        ax.set_ylim(-0.02, 1.02)
        style(ax)
        panel_label(ax, letter)
    ax = axes[2]
    L = CONFIG["POPULATION_PANEL_L"]
    sub = sp[(sp["L"] == L) & (sp["rho"] > 0)]
    methods = ["coverage_eci", "coverage_mu", "coverage_re_t", "coverage_re_sim"]
    for k, col in enumerate(methods):
        ax.plot(sub["rho"], sub[col], color=PALETTE[k], ls=LINESTYLES[k], lw=1.4)
    ax.axhline(0.95, color=INK_SECONDARY, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$\tau^2 / V$")
    ax.set_ylabel(r"Coverage for $\mu_{\infty}(\theta_0)$")
    ax.set_ylim(0.4, 1.01)
    style(ax)
    panel_label(ax, "C")
    out = Path(CONFIG["OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "exact_coverage.pdf")
    plt.close(fig)


def figure_superpopulation():
    s = pd.read_csv(Path(CONFIG["EXACT_DIR"]) / "superpopulation.csv")
    Ls = sorted(s["L"].unique())
    fig, axes = plt.subplots(
        1,
        len(Ls),
        figsize=(7.2, 2.4),
        constrained_layout=True,
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    methods = ["coverage_eci", "coverage_mu", "coverage_re_t", "coverage_re_sim"]
    for j, (ax, L) in enumerate(zip(axes, Ls)):
        sub = s[(s["L"] == L) & (s["rho"] > 0)]
        for k, col in enumerate(methods):
            ax.plot(sub["rho"], sub[col], color=PALETTE[k], ls=LINESTYLES[k], lw=1.4)
        ax.axhline(0.95, color=INK_SECONDARY, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\tau^2 / V$")
        ax.set_ylim(0.4, 1.01)
        style(ax)
        panel_label(ax, chr(65 + j))
    axes[0].set_ylabel(r"Coverage for $\mu_{\infty}(\theta_0)$")
    fig.savefig(Path(CONFIG["OUTPUT_DIR"]) / "superpopulation_coverage.pdf")
    plt.close(fig)


def figure_reanalysis():
    path = Path(CONFIG["REANALYSIS_DIR"]) / "reanalysis_intervals.csv"
    if not path.exists():
        print("reanalysis results are not available")
        return
    r = pd.read_csv(path)
    r = r[np.isclose(r["alpha"], 0.05)]
    dec = r[r["aggregation"] == "decade"].copy()
    dec["time"] = dec["time"].astype(int)
    fig = plt.figure(figsize=(7.2, 5.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    letters = {"total": "A", "00_74": "B", "75plus": "C"}
    pos = {"total": (0, 0), "00_74": (0, 1), "75plus": (0, 2)}
    col = PALETTE[0]
    for age in ["total", "00_74", "75plus"]:
        ax = fig.add_subplot(gs[pos[age]])
        s = dec[dec["age_group"] == age].sort_values("time")
        ax.fill_between(
            s["time"],
            s["eci_low"],
            s["eci_high"],
            color=col,
            alpha=0.18,
            lw=0,
        )
        ax.fill_between(
            s["time"],
            s["mu_low"],
            s["mu_high"],
            color=col,
            alpha=0.45,
            lw=0,
        )
        ax.plot(s["time"], s["fit"], color=INK, lw=1.2)
        ax.set_xlabel("Decade")
        ax.set_ylabel("Annual heat-related deaths")
        style(ax)
        panel_label(ax, letters[age])
    ax = fig.add_subplot(gs[1, :])
    per = r[r["aggregation"] != "decade"]
    labels, x = [], 0
    ages = ["total", "00_74", "75plus"]
    for period, plabel in [
        ("gwl", r"$2\,^{\circ}$C warming level"),
        ("endcentury", "2079\u20132099"),
    ]:
        for age in ages:
            s = per[(per["aggregation"] == period) & (per["age_group"] == age)].iloc[0]
            for k, m in enumerate(["eci", "mu", "re_t"]):
                xx = x + (k - 1) * 0.22
                ax.plot(
                    [xx, xx],
                    [s[f"{m}_low"], s[f"{m}_high"]],
                    color=PALETTE[k],
                    lw=2.0,
                    solid_capstyle="round",
                )
            ax.plot([x], [s["fit"]], "o", color=INK, ms=4)
            labels.append(
                f"{plabel.replace('$2', '$2').replace('warming level', 'WL')}\n"
                + {"total": "Total", "00_74": "<75", "75plus": "≥75"}[age]
            )
            x += 1
    ax.axhline(0, color=INK_SECONDARY, lw=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Annual heat-related deaths")
    style(ax)
    panel_label(ax, "D")
    fig.savefig(Path(CONFIG["OUTPUT_DIR"]) / "reanalysis_london.pdf")
    plt.close(fig)


def main():
    out = Path(CONFIG["OUTPUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    figure_exact()
    if (Path(CONFIG["EXACT_DIR"]) / "superpopulation.csv").exists():
        figure_superpopulation()
    figure_reanalysis()


if __name__ == "__main__":
    main()
