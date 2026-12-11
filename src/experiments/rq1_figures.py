"""RQ1 figures: reads rq1_robustness.xlsx and rq1_threshold_sensitivity.xlsx and draws the figures for the thesis.

Run from the project folder:
    python -m src.experiments.rq1_figures
    python -m src.experiments.rq1_figures --out results/figures --dpi 300

Figures written (PNG), in the same style as the RQ2 figures:
    rq1_fig1_accuracy.png      accuracy per dataset and model, 95% interval over questions
    rq1_fig2_consistency.png   exact consistency per dataset and model, 95% interval over questions
                               (diamond: semantic consistency of the open-ended answers, no interval)
    rq1_fig3_threshold.png     open-ended MedQA accuracy at each similarity threshold

Needs: pandas, openpyxl, matplotlib. No API calls.
"""
import argparse
import os

import matplotlib
import pandas as pd

from src.experiments.rq2_figures import (BG, C_G, C_L, COL, DS, GRID, INK2, ORDER, ROOT, interval, model_legend,
                                         new_ax, save, setup, tidy)


def pct(v, d=1):
    return f"{float(v) * 100:.{d}f}"


def dataset_intervals(S, plt, Patch, out, dpi, show, est, lo, hi, xlabel, xlim, name, semantic=None, label_x=None):
    fig, ax = new_ax(plt, 7.2, 3.6, dpi)
    for i, ds in enumerate(ORDER):
        y0 = len(ORDER) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = S[(S.dataset == ds) & (S.model == m)].iloc[0]
            interval(ax, r[lo], r[hi], r[est], y0 + off, COL[m], fmt=pct, label_x=label_x)
            if semantic is not None and ds == "medqa_open":
                ax.plot(r[semantic] * 100, y0 + off, "D", ms=6, mfc=BG, mec=COL[m], mew=1.5, zorder=3)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([DS[d] for d in reversed(ORDER)])
    ax.set_xlim(*xlim)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    tidy(ax, xlabel)
    ax.set_xticks([t for t in range(0, 101, 20) if xlim[0] <= t <= 100])
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, name, show, plt)


def fig3(T, plt, Patch, out, dpi, show):
    fig, ax = new_ax(plt, 7.2, 3.8, dpi)
    for m in ("gpt4o", "llama3"):
        d = T[T.model == m].reset_index(drop=True)
        x = list(range(len(d)))
        ax.plot(x, d.accuracy_medqa_open * 100, color=COL[m], lw=2, marker="o", ms=6, mec=BG, mew=1.5, zorder=3)
        ax.axhline(d.accuracy_medqa.iloc[0] * 100, color=COL[m], lw=1, ls=(0, (4, 3)), zorder=1)
        cal = d.index[d.calibrated.astype(bool)][0]
        ax.plot(cal, d.accuracy_medqa_open[cal] * 100, "o", ms=11, mfc="none", mec=INK2, mew=1.2, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(t).replace("exact match only", "exact\nmatch") for t in d.threshold])
    ax.set_xlabel("Similarity threshold used to accept an open-ended answer (ring: calibrated value, 0.64)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(len(x) - 1, T[T.model == "gpt4o"].accuracy_medqa.iloc[0] * 100 + 1.5, "multiple-choice accuracy (dashed)",
            ha="right", fontsize=8, color=INK2)
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, "rq1_fig3_threshold.png", show, plt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    setup(plt)
    os.makedirs(a.out, exist_ok=True)
    S = pd.read_excel(os.path.join(ROOT, "rq1_robustness.xlsx"), sheet_name="CI_Over_Questions")
    S = S.dropna(subset=["dataset"])
    sem = pd.read_excel(os.path.join(ROOT, "rq1_results.xlsx"), sheet_name="Accuracy_Consistency").dropna(subset=["dataset"])
    S = S.merge(sem[["dataset", "model", "semantic_consistency"]], on=["dataset", "model"])
    dataset_intervals(S, plt, Patch, a.out, a.dpi, a.show, "accuracy", "accuracy_ci_lo", "accuracy_ci_hi",
                      "Accuracy (%, 95% interval over questions)", (0, 112), "rq1_fig1_accuracy.png")
    dataset_intervals(S, plt, Patch, a.out, a.dpi, a.show, "exact_consistency", "consistency_ci_lo", "consistency_ci_hi",
                      "Exact consistency across three runs (%, 95% interval over questions)",
                      (30, 130), "rq1_fig2_consistency.png", semantic="semantic_consistency", label_x=102)
    T = pd.read_excel(os.path.join(ROOT, "rq1_threshold_sensitivity.xlsx")).dropna(subset=["model"])
    fig3(T, plt, Patch, a.out, a.dpi, a.show)


if __name__ == "__main__":
    main()
