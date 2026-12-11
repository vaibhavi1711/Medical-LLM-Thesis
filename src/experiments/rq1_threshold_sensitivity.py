"""
How sensitive are the MedQA-open results to the 0.64 similarity threshold?

Re-scores the existing MedQA-open answers at a range of thresholds (no API
calls) and reports, per model:
  - accuracy (mean over the 3 runs): exact match OR similarity >= threshold
  - semantic consistency: all pairs of the 3 runs similar >= threshold
  - the accuracy drop from MedQA (with options) to MedQA-open

A threshold of 1.0 means "exact match only" (no semantic leniency).

Usage: python -m src.experiments.rq1_threshold_sensitivity
Output: rq1_threshold_sensitivity.xlsx
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.rq1_analysis import (
    MODELS, N_RUNS, load_results, sorted_predictions, gold_for_record, compute_accuracy_stats,
)
from src.utils.helpers import normalize_text
from src.utils.metrics import _get_embedder

OUTPUT_FILE = PROJECT_ROOT / "rq1_threshold_sensitivity.xlsx"

THRESHOLDS = [1.0, 0.90, 0.85, 0.80, 0.75, 0.70, 0.64, 0.60, 0.55, 0.50]
CALIBRATED = 0.64


def similarity_lookup(texts):
    """Returns a function sim(a, b) matching metrics.semantic_similarity (None -> 0, equal -> 1)."""
    unique = sorted({t for t in texts if t is not None})
    embeddings = _get_embedder().encode(unique, batch_size=64, normalize_embeddings=True)
    index = {t: i for i, t in enumerate(unique)}

    def sim(a, b):
        if a is None or b is None:
            return 0.0
        if normalize_text(a) == normalize_text(b):
            return 1.0
        return float(embeddings[index[a]] @ embeddings[index[b]])

    return sim


def main():
    # MedQA accuracy (multiple-choice, exact match) does not depend on the threshold.
    medqa_accuracy = {m: compute_accuracy_stats(load_results("medqa", m))["mean"] for m in MODELS}

    rows = []
    for model_key in MODELS:
        records = load_results("medqa_open", model_key)
        preds = [sorted_predictions(r) for r in records]
        golds = [gold_for_record(r) for r in records]

        texts = [p for runs in preds for p in runs] + golds
        sim = similarity_lookup(texts)

        # per (question, run) similarity to gold, and per-question pairwise similarity between runs
        gold_sims = np.array([[sim(p, g) for p in runs] for runs, g in zip(preds, golds)])
        pair_sims = []
        for runs in preds:
            valid = [p for p in runs if p is not None]
            pair_sims.append([sim(a, b) for a, b in combinations(valid, 2)])

        for t in THRESHOLDS:
            accuracy = float((gold_sims >= t).mean())
            consistent = [(len(ps) == 0) or all(s >= t for s in ps) for ps in pair_sims]
            rows.append({
                "model": model_key,
                "threshold": "exact match only" if t >= 1 else t,
                "accuracy_medqa_open": accuracy,
                "semantic_consistency": float(np.mean(consistent)),
                "accuracy_medqa": medqa_accuracy[model_key],
                "drop_in_points": (medqa_accuracy[model_key] - accuracy) * 100,
                "calibrated": t == CALIBRATED,
            })

    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    df.to_excel(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
