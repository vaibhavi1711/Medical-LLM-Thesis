"""RQ2 figures: reads rq2_results.xlsx (written by rq2_analysis.py) and draws the figures for the thesis.

Run from the project folder:
    python -m src.experiments.rq2_figures
    python -m src.experiments.rq2_figures --out results/figures --dpi 300 --show

Figures written (PNG):
    rq2_fig1_excess_change.png      excess change over noise, per dataset and model, 95% interval
    rq2_fig2_noise_and_excess.png   share of answers that changed, split into noise floor and excess
    rq2_fig3_model_difference.png   GPT-4o minus Llama 3.3 (paired), per dataset
    rq2_fig4_dataset_comparison.png difference in excess change between two datasets, per model
    rq2_fig5_accuracy.png           accuracy of original versus paraphrased questions
    rq2_fig6_subgroups.png          MedQA step and PubMedQA annotator subgroups

Needs: pandas, openpyxl, matplotlib. No API calls.
"""
import argparse
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

import matplotlib
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DS = {"medmcqa": "MedMCQA", "medqa": "MedQA", "medqa_open": "MedQA (open-ended)", "pubmedqa": "PubMedQA"}
MD = {"gpt4o": "GPT-4o", "llama3": "Llama 3.3"}
GROUP = {"step1": "Step 1", "step2&3": "Step 2 and 3", "annotator2_correct": "annotator right", "annotator2_wrong": "annotator wrong"}
ORDER = ["medmcqa", "medqa", "medqa_open", "pubmedqa"]

BG, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
C_G, C_L, C_N = "#2a78d6", "#eb6834", "#b9b8b0"   # GPT-4o, Llama 3.3, noise floor
COL = {"gpt4o": C_G, "llama3": C_L}


def pts(v, d=1):
    """Percentage points, rounded half-up as in the thesis tables; never prints a negative zero."""
    q = Decimal(1).scaleb(-d)
    r = Decimal(repr(round(float(v) * 100, 8))).quantize(q, rounding=ROUND_HALF_UP)
    return str(abs(r)) if r == 0 else str(r)


def setup(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK})


def new_ax(plt, w, h, dpi):
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    return fig, ax


def tidy(ax, xlabel, zero_line=False):
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if zero_line:
        ax.axvline(0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)


def model_legend(ax, Patch, loc="upper right", above=False):
    kw = {"loc": "lower right", "bbox_to_anchor": (1.0, 1.0)} if above else {"loc": loc}
    ax.legend(handles=[Patch(color=C_G, label="GPT-4o"), Patch(color=C_L, label="Llama 3.3")], frameon=False, ncol=2, **kw)


def interval(ax, lo, hi, est, y, col, bg=BG, label=True, fmt=pts, label_x=None):
    """Interval with a dot; the label sits after the interval, or in a fixed column at label_x (data units)."""
    ax.plot([lo * 100, hi * 100], [y, y], color=col, lw=1.8, solid_capstyle="round", zorder=2)
    ax.plot(est * 100, y, "o", ms=7, mfc=col, mec=bg, mew=1.5, zorder=3)
    if label:
        x = hi * 100 + 0.5 if label_x is None else label_x
        ax.text(x, y, f"{fmt(est)}  ({fmt(lo)} to {fmt(hi)})", va="center", fontsize=8, color=INK2)


def save(fig, out, name, show, plt):
    path = os.path.join(out, name)
    fig.savefig(path, facecolor=BG)
    print("wrote", os.path.relpath(path, ROOT))
    if not show:
        plt.close(fig)


# ---------------------------------------------------------------- figures
def fig1(X, plt, Patch, out, dpi, show):
    S = X["Summary"]
    fig, ax = new_ax(plt, 7.2, 3.6, dpi)
    for i, ds in enumerate(ORDER):
        y0 = len(ORDER) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = S[(S.dataset == ds) & (S.model == m)].iloc[0]
            interval(ax, r.excess_ci_lo, r.excess_ci_hi, r.excess_change, y0 + off, COL[m])
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([DS[d] for d in reversed(ORDER)])
    ax.set_xlim(-2, 26)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    tidy(ax, "Excess change over the noise floor (percentage points, 95% interval over questions)", zero_line=True)
    model_legend(ax, Patch)
    fig.tight_layout()
    save(fig, out, "rq2_fig1_excess_change.png", show, plt)


def fig2(X, plt, Patch, out, dpi, show):
    S = X["Summary"]
    fig, ax = new_ax(plt, 7.2, 3.9, dpi)
    ys, y = [], 0
    for ds in reversed(ORDER):
        for m in ("llama3", "gpt4o"):
            r = S[(S.dataset == ds) & (S.model == m)].iloc[0]
            nf, ex = r.noise_floor * 100, max(r.excess_change, 0) * 100
            ax.barh(y, nf, color=C_N, height=0.62, edgecolor=BG, linewidth=2)
            ax.barh(y, ex, left=nf, color=COL[m], height=0.62, edgecolor=BG, linewidth=2)
            ax.text(nf + ex + 0.5, y, f"{r.prediction_change_rate * 100:.1f}%", va="center", fontsize=8, color=INK2)
            ys.append((y, m))
            y += 1
        y += 0.55
    ax.set_yticks([v for v, _ in ys])
    ax.set_yticklabels([MD[m] for _, m in ys])
    for k, ds in enumerate(reversed(ORDER)):
        yy = (ys[2 * k][0] + ys[2 * k + 1][0]) / 2
        ax.text(-0.17, yy, DS[ds].replace(" (open-ended)", "\n(open-ended)"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, fontweight="bold")
    tidy(ax, "Share of answers that changed (percent)")
    ax.set_xlim(0, 26)
    fig.legend(handles=[Patch(color=C_N, label="Noise floor (would change anyway)"), Patch(color=C_G, label="Excess, GPT-4o"),
                        Patch(color=C_L, label="Excess, Llama 3.3")], loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.6, 0.995))
    fig.subplots_adjust(left=0.30, right=0.97, top=0.89, bottom=0.14)
    save(fig, out, "rq2_fig2_noise_and_excess.png", show, plt)


def fig3(X, plt, Patch, out, dpi, show):
    M = X["Model_Comparison"].set_index("dataset")
    fig, ax = new_ax(plt, 7.2, 3.0, dpi)
    for i, ds in enumerate(ORDER):
        r = M.loc[ds]
        y = len(ORDER) - 1 - i
        col = INK if r.interval_excludes_zero else INK2
        interval(ax, r.ci_lo, r.ci_hi, r.difference_gpt4o_minus_llama3, y, col, label_x=5)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([DS[d] for d in reversed(ORDER)])
    ax.set_xlim(-18, 17)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    tidy(ax, "GPT-4o minus Llama 3.3: excess change (percentage points, paired 95% interval)", zero_line=True)
    ax.text(0.01, 1.02, "Left of zero: Llama 3.3 changed more.  Dark: interval excludes zero.", transform=ax.transAxes,
            fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, out, "rq2_fig3_model_difference.png", show, plt)


def fig4(X, plt, Patch, out, dpi, show):
    D = X["Dataset_Comparison"]
    pairs = list(dict.fromkeys(zip(D.dataset_a, D.dataset_b)))
    fig, ax = new_ax(plt, 7.6, 4.2, dpi)
    for i, (a, b) in enumerate(pairs):
        y0 = len(pairs) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = D[(D.model == m) & (D.dataset_a == a) & (D.dataset_b == b)].iloc[0]
            interval(ax, r.ci_lo, r.ci_hi, r.difference_a_minus_b, y0 + off, COL[m], label_x=15.5)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels([f"{DS[a]}\nminus {DS[b]}" for a, b in reversed(pairs)], fontsize=8)
    ax.set_xlim(-9, 28)
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    tidy(ax, "Difference in excess change between two datasets (percentage points, 95% interval)", zero_line=True)
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, "rq2_fig4_dataset_comparison.png", show, plt)


def fig5(X, plt, Patch, out, dpi, show):
    S = X["Summary"]
    fig, ax = new_ax(plt, 7.2, 3.8, dpi)
    for i, ds in enumerate(ORDER):
        y0 = len(ORDER) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = S[(S.dataset == ds) & (S.model == m)].iloc[0]
            y = y0 + off
            a0, a1 = r.accuracy_original * 100, r.accuracy_paraphrased * 100
            ax.plot([a0, a1], [y, y], color=COL[m], lw=1.8, zorder=2)
            ax.plot(a0, y, "o", ms=7, mfc=BG, mec=COL[m], mew=1.8, zorder=3)
            ax.plot(a1, y, "o", ms=7, mfc=COL[m], mec=COL[m], mew=1.8, zorder=3)
            d = pts((a1 - a0) / 100)
            ax.text(max(a0, a1) + 1.4, y, d if d.startswith("-") or d == "0.0" else "+" + d, va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([DS[d] for d in reversed(ORDER)])
    ax.set_xlim(20, 95)
    ax.set_ylim(-0.6, len(ORDER) - 0.4)
    tidy(ax, "Accuracy (percent). Open circle: original question. Filled circle: paraphrased. Number: change in points")
    ax.xaxis.label.set_fontsize(8)
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, "rq2_fig5_accuracy.png", show, plt)


def fig6(X, plt, Patch, out, dpi, show):
    G = X["Subgroups"]
    keys = list(dict.fromkeys(zip(G.dataset, G.group_a, G.group_b)))
    fig, ax = new_ax(plt, 7.6, 3.8, dpi)
    for i, (ds, ga, gb) in enumerate(keys):
        y0 = len(keys) - 1 - i
        for m, off in (("gpt4o", 0.17), ("llama3", -0.17)):
            r = G[(G.model == m) & (G.dataset == ds) & (G.group_a == ga) & (G.group_b == gb)].iloc[0]
            interval(ax, r.diff_ci_lo, r.diff_ci_hi, r.difference_b_minus_a, y0 + off, COL[m], label_x=25.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{DS[d]}:\n{GROUP.get(b, b)} minus {GROUP.get(a, a)}" for d, a, b in reversed(keys)], fontsize=8)
    ax.set_xlim(-16, 40)
    ax.set_ylim(-0.6, len(keys) - 0.4)
    tidy(ax, "Excess change difference between subgroups (points, 95% interval)", zero_line=True)
    model_legend(ax, Patch, above=True)
    fig.tight_layout()
    save(fig, out, "rq2_fig6_subgroups.png", show, plt)


def main():
    ap = argparse.ArgumentParser(description="Draw the RQ2 figures from rq2_results.xlsx")
    ap.add_argument("--xlsx", default=os.path.join(ROOT, "rq2_results.xlsx"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    ap.add_argument("--dpi", type=int, default=220)
    ap.add_argument("--show", action="store_true", help="also open the figures in a window")
    a = ap.parse_args()
    if not a.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    if not os.path.exists(a.xlsx):
        sys.exit(f"{a.xlsx} not found. Run:  python -m src.experiments.rq2_analysis")
    X = pd.read_excel(a.xlsx, sheet_name=None)
    note = str(X["Notes"].iloc[-1, 0]) if "Notes" in X else ""
    if "full" not in note:
        print("warning: rq2_results.xlsx does not look like the full-mode file; figures may be from a test run")
    os.makedirs(a.out, exist_ok=True)
    setup(plt)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f(X, plt, Patch, a.out, a.dpi, a.show)
    if a.show:
        plt.show()


if __name__ == "__main__":
    main()
