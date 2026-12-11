"""RQ3 figure: reads rq3_results.xlsx and draws the fall in measured accuracy under a corrupted answer key.

Run from the project folder:
    python -m src.experiments.rq3_figures
    python -m src.experiments.rq3_figures --out results/figures --dpi 300

Figure written (PNG), in the same style as the RQ1 and RQ2 figures:
    rq3_fig1_accuracy_drop.png   fall in accuracy at 10% corrupted keys, per dataset and model;
                                 dot: mean over seeds; line: 2.5th to 97.5th percentile over seeds;
                                 diamond: upper bound (10% of the clean accuracy)
    rq3_fig2_noise_levels.png    fall in accuracy at 5%, 10% and 20% corrupted keys, per dataset and model;
                                 dot: mean over seeds; band: 2.5th to 97.5th percentile; dotted: upper bound

Needs: pandas, openpyxl, matplotlib. No API calls.
"""
import argparse
import os

import matplotlib
import pandas as pd

from src.experiments.rq2_figures import BG, COL, DS, ORDER, ROOT, interval, model_legend, new_ax, save, setup, tidy


def pts(v, d=1):
    return f"{float(v) * 100:.{d}f}"


def fig1(S, plt, Patch, out, dpi, show):
    fig, ax = new_ax(plt, 7.2, 3.6, dpi)
    for i, ds in enumerate(ORDER):
        y0 = len(ORDER) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = S[(S.dataset == ds) & (S.model == m)].iloc[0]
            interval(ax, r.drop_p2_5, r.drop_p97_5, r.drop_mean, y0 + off, COL[m], fmt=pts, label_x=9.8)
            ax.plot(r.drop_upper_bound * 100, y0 + off, "D", ms=6, mfc=BG, mec=COL[m], mew=1.5, zorder=3)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([DS[d] for d in reversed(ORDER)])
    ax.set_xlim(0, 15.5)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    tidy(ax, "Fall in measured accuracy with 10% corrupted answer keys (percentage points)")
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, "rq3_fig1_accuracy_drop.png", show, plt)


def fig2(S, plt, out, dpi, show):
    fig, axs = plt.subplots(1, len(ORDER), figsize=(10.4, 3.4), dpi=dpi, sharey=True)
    fig.patch.set_facecolor(BG)
    for ax, ds in zip(axs, ORDER):
        ax.set_facecolor(BG)
        for m in ("gpt4o", "llama3"):
            r = S[(S.dataset == ds) & (S.model == m)].sort_values("rate")
            x = r.rate * 100
            ax.fill_between(x, r.drop_p2_5 * 100, r.drop_p97_5 * 100, color=COL[m], alpha=0.18, lw=0)
            ax.plot(x, r.drop_mean * 100, "-o", color=COL[m], ms=5, lw=1.8)
            ax.plot(x, r.drop_upper_bound * 100, ":", color=COL[m], lw=1.2)
        ax.set_xticks([5, 10, 20])
        ax.set_title(DS[ds], fontsize=10)
        ax.set_xlabel("Corrupted keys (%)", fontsize=9)
        ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Fall in measured accuracy (points)", fontsize=9)
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=COL["gpt4o"], marker="o", label="GPT-4o"),
         Line2D([0], [0], color=COL["llama3"], marker="o", label="Llama 3.3"),
         Line2D([0], [0], color="grey", ls=":", label="Upper bound (share x clean accuracy)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "rq3_fig2_noise_levels.png", show, plt)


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
    S = pd.read_excel(os.path.join(ROOT, "rq3_results.xlsx"), sheet_name="Summary")
    fig1(S[S.rate == 0.10], plt, Patch, a.out, a.dpi, a.show)
    fig2(S, plt, a.out, a.dpi, a.show)


if __name__ == "__main__":
    main()
