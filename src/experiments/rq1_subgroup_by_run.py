"""
Repeats the sub-question 3 subgroup accuracy tests on every run (0, 1, 2) and
on a two-of-three majority vote, instead of run 0 only. Makes no API calls.

For each condition the six accuracy comparisons (3 splits x 2 models) are
tested with a two-proportion chi-square test and Holm-corrected across those
six tests.

Usage: python -m src.experiments.rq1_subgroup_by_run
Output: rq1_subgroup_by_run.xlsx
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.rq1_analysis import MODELS, N_RUNS, SUBGROUP_SPECS, load_results
from src.experiments.rq1_robustness import correct_matrix
from src.utils.metrics import holm_adjust, two_proportion_test

OUTPUT_FILE = PROJECT_ROOT / "rq1_subgroup_by_run.xlsx"


def main():
    rows = []
    for label, dataset_key, group_fn, value_a, value_b in SUBGROUP_SPECS:
        group_by_id = group_fn()
        for model_key in MODELS:
            records = load_results(dataset_key, model_key)
            matrix = correct_matrix(records)  # questions x runs, boolean
            in_a = np.array([group_by_id.get(r["id"]) == value_a for r in records])
            in_b = np.array([group_by_id.get(r["id"]) == value_b for r in records])

            conditions = [(f"run {k}", matrix[:, k]) for k in range(N_RUNS)]
            conditions.append(("majority vote (>=2 of 3 runs)", matrix.sum(axis=1) >= 2))

            for cond, correct in conditions:
                a, b = correct[in_a], correct[in_b]
                stat, p = two_proportion_test(a, b)
                rows.append({"condition": cond, "comparison": label, "model": model_key,
                             "n_a": int(in_a.sum()), "n_b": int(in_b.sum()),
                             "accuracy_a": float(a.mean()), "accuracy_b": float(b.mean()),
                             "p_value": p})

    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for cond in df["condition"].unique():
        mask = df["condition"] == cond
        df.loc[mask, "p_holm"] = holm_adjust(df.loc[mask, "p_value"].tolist())

    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    df.to_excel(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
