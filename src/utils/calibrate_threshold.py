"""
Reads the manually-judged calibration_pairs.xlsx (Section 5.4/6.2's ~50-sample
manual validation pass), computes the real sentence-embedding cosine
similarity for every judged pair using the same semantic_similarity()
function used throughout the RQ1 pipeline, and sweeps candidate thresholds to
find the one that best agrees with the human judgments.

Usage: python -m src.utils.calibrate_threshold
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.metrics import semantic_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_FILE = PROJECT_ROOT / "calibration_pairs.xlsx"

JUDGMENT_COL = "your_judgment (1=same meaning, 0=different, blank=unsure)"

# Candidate thresholds to sweep, at a finer resolution than the previous
# default of 0.85 so the calibrated value isn't just rounded to a guess.
CANDIDATE_THRESHOLDS = np.arange(0.50, 0.96, 0.01)


def main():
    df = pd.read_excel(CALIBRATION_FILE)

    labeled = df[df[JUDGMENT_COL].isin([0, 1])].copy()
    excluded = len(df) - len(labeled)
    print(f"Loaded {len(df)} pairs; {len(labeled)} labeled (0/1), {excluded} left blank/excluded.\n")

    print("Computing real semantic similarity for each labeled pair...")
    labeled["similarity"] = [
        semantic_similarity(pred, gold)
        for pred, gold in zip(labeled["prediction"], labeled["gold_answer"])
    ]

    # Sanity check: show the score distribution split by human judgment, so
    # you can see *why* a given threshold does or doesn't separate them well,
    # not just the final number.
    print("\nSimilarity scores by human judgment:")
    print(labeled.groupby(JUDGMENT_COL)["similarity"].describe()[["count", "mean", "min", "max"]])

    y_true = labeled[JUDGMENT_COL].values
    sims = labeled["similarity"].values

    results = []
    for t in CANDIDATE_THRESHOLDS:
        y_pred = (sims >= t).astype(int)
        agreement = (y_pred == y_true).mean()

        # Also track false positives/negatives so ties in agreement can be
        # broken sensibly (a threshold that's too lenient inflates apparent
        # correctness/consistency; one that's too strict undercounts it).
        false_positives = ((y_pred == 1) & (y_true == 0)).sum()
        false_negatives = ((y_pred == 0) & (y_true == 1)).sum()

        results.append((t, agreement, false_positives, false_negatives))

    results_df = pd.DataFrame(results, columns=["threshold", "agreement", "false_positives", "false_negatives"])

    best_agreement = results_df["agreement"].max()
    best_rows = results_df[results_df["agreement"] == best_agreement]
    # Among equally-good thresholds, prefer the highest (more conservative /
    # stricter about counting things as matching), consistent with wanting
    # semantic consistency to not over-count matches.
    best = best_rows.sort_values("threshold", ascending=False).iloc[0]

    print(f"\nBest threshold: {best['threshold']:.2f}  "
          f"(agreement with your {len(labeled)} judgments: {best['agreement']*100:.1f}%, "
          f"false positives: {int(best['false_positives'])}, false negatives: {int(best['false_negatives'])})")

    print("\nFull sweep (every 0.05 for readability):")
    print(results_df[results_df["threshold"].round(2) % 0.05 < 1e-6].to_string(index=False))

    # Show which specific pairs the best threshold still gets wrong, so you
    # can sanity-check whether the errors are the ambiguous/borderline ones
    # you already flagged, or something unexpected.
    y_pred_best = (sims >= best["threshold"]).astype(int)
    misclassified = labeled[y_pred_best != y_true]
    if len(misclassified):
        print(f"\n{len(misclassified)} pair(s) still misclassified at the best threshold:")
        cols = ["prediction", "gold_answer", JUDGMENT_COL, "similarity"]
        print(misclassified[cols].to_string(index=False))
    else:
        print("\nNo misclassifications at the best threshold.")


if __name__ == "__main__":
    main()
