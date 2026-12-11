"""
Compares your hand judgments in validation_sample.xlsx with the automatic
open-ended scoring recorded in validation_sample_key.csv, and estimates the
corrected open-ended accuracy per model.

Usage: python -m src.utils.evaluate_validation
"""

import json
import math
from pathlib import Path

import pandas as pd

from src.utils.helpers import normalize_text
from src.utils.metrics import is_correct
from src.utils.sample_validation_pairs import (
    JUDGMENT_COL, KEY_FILE, RESULTS, RUN_INDEX_USED, SAMPLE_FILE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    sheet = pd.read_excel(SAMPLE_FILE)
    key = pd.read_csv(KEY_FILE)
    df = sheet.merge(key, on="row")
    labeled = df[df[JUDGMENT_COL].isin([0, 1])].copy()
    print(f"{len(df)} pairs, {len(labeled)} labeled, {len(df) - len(labeled)} unsure/blank\n")

    labeled["human"] = labeled[JUDGMENT_COL].astype(int)
    agree = (labeled["human"] == labeled["auto_correct"]).sum()
    fp = ((labeled["auto_correct"] == 1) & (labeled["human"] == 0)).sum()
    fn = ((labeled["auto_correct"] == 0) & (labeled["human"] == 1)).sum()
    lo, hi = wilson(agree, len(labeled))
    print(f"Agreement on non-exact pairs: {agree}/{len(labeled)} = {agree / len(labeled):.1%} "
          f"(95% CI {lo:.1%}-{hi:.1%})")
    print(f"False positives (auto correct, human wrong): {fp}")
    print(f"False negatives (auto wrong, human correct): {fn}\n")

    print("Estimated corrected open-ended accuracy (run 0), per model:")
    for model_key, path in RESULTS.items():
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        n = len(records)
        exact = auto_yes = auto_no = 0
        for rec in records:
            run = next(r for r in rec["runs"] if r["run_index"] == RUN_INDEX_USED)
            pred, gold = run["prediction"], rec["correct_answer"]
            if pred is not None and normalize_text(pred) == normalize_text(gold):
                exact += 1

        sub = labeled[labeled["model"] == model_key]
        yes, no = sub[sub["auto_correct"] == 1], sub[sub["auto_correct"] == 0]
        precision = yes["human"].mean() if len(yes) else float("nan")
        miss_rate = no["human"].mean() if len(no) else float("nan")

        # the key only covers the sample, so re-score the full non-exact pool here
        for rec in records:
            run = next(r for r in rec["runs"] if r["run_index"] == RUN_INDEX_USED)
            pred, gold = run["prediction"], rec["correct_answer"]
            if pred is None or normalize_text(pred) == normalize_text(gold):
                continue
            if is_correct(pred, gold, "open_ended"):
                auto_yes += 1
            else:
                auto_no += 1

        automatic = (exact + auto_yes) / n
        corrected = (exact + auto_yes * precision + auto_no * miss_rate) / n
        print(f"  {model_key}: automatic {automatic:.1%} -> corrected {corrected:.1%} "
              f"(precision of 'correct' {precision:.0%}, wrongly-missed rate of 'wrong' {miss_rate:.0%}, "
              f"from {len(yes)} and {len(no)} labeled pairs)")

    print("\nOnly pairs you labeled 0/1 are used. Report the agreement and its CI in the thesis.")


if __name__ == "__main__":
    main()
