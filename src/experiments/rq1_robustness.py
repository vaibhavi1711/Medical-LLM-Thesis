"""
RQ1 robustness checks. Makes no API calls: reads results/baseline/*.json and
the standardized datasets, and writes rq1_robustness.xlsx. It leaves
rq1_results.xlsx untouched.

  1. CI_Over_Questions  - 95% bootstrap intervals that resample QUESTIONS
     (rq1_analysis.py bootstraps only the 3 run-level accuracies, which
     understates uncertainty about the choice of questions).
  2. McNemar_By_Run     - MedQA vs. MedQA-open accuracy McNemar test repeated
     on each run (0, 1, 2) and on a 2-of-3 majority vote, instead of run 0 only.
  3. Refusals           - empty predictions and refusal-style responses, plus
     multiple-choice answers whose "Answer:" line is not a bare letter (parse
     suspects).
  4. Near_Duplicates    - question pairs with very similar text (embedding
     cosine similarity >= DUP_THRESHOLD) inside MedQA and MedMCQA.

Usage: python -m src.experiments.rq1_robustness
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.rq1_analysis import (
    DATASETS, MODELS, N_RUNS, THRESHOLD,
    MEDQA_STANDARDIZED, load_results, sorted_predictions, gold_for_record,
)
from src.utils.helpers import extract_answer_line
from src.utils.metrics import (
    is_correct, exact_consistency_per_question, mcnemar_test, _get_embedder,
)

OUTPUT_FILE = PROJECT_ROOT / "rq1_robustness.xlsx"

N_BOOT = 1000
SEED = 42
DUP_THRESHOLD = 0.90

MEDMCQA_STANDARDIZED = PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_medmcqa_1000_standardized.json"

_REFUSAL_RE = re.compile(
    r"\b(i'?m sorry|i am sorry|i cannot|i can'?t|unable to|without (the|an|any) (image|figure|information))\b",
    re.IGNORECASE,
)
_BARE_LETTER_RE = re.compile(r"\(?[A-Ea-e]\)?[.:)]?(\s.*)?")


def correct_matrix(records):
    """(n_questions x N_RUNS) boolean array of per-run correctness."""
    rows = []
    for r in records:
        preds = sorted_predictions(r)
        gold = gold_for_record(r)
        rows.append([is_correct(p, gold, r["question_type"], threshold=THRESHOLD) for p in preds])
    return np.array(rows, dtype=bool)


def bootstrap_over_questions(per_question_values, rng):
    values = np.asarray(per_question_values, dtype=float)
    n = len(values)
    means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def build_ci_table(matrices):
    rng = np.random.default_rng(SEED)
    rows = []
    for dataset_key in DATASETS:
        for model_key in MODELS:
            records = load_results(dataset_key, model_key)
            acc_per_q = matrices[(dataset_key, model_key)].mean(axis=1)
            cons_per_q = [exact_consistency_per_question(sorted_predictions(r)) for r in records]

            acc, acc_lo, acc_hi = bootstrap_over_questions(acc_per_q, rng)
            cons, cons_lo, cons_hi = bootstrap_over_questions(cons_per_q, rng)
            rows.append({
                "dataset": dataset_key, "model": model_key, "n_items": len(records),
                "accuracy": acc, "accuracy_ci_lo": acc_lo, "accuracy_ci_hi": acc_hi,
                "exact_consistency": cons, "consistency_ci_lo": cons_lo, "consistency_ci_hi": cons_hi,
            })
    return pd.DataFrame(rows)


def build_mcnemar_by_run(matrices):
    rows = []
    for model_key in MODELS:
        a_records = load_results("medqa", model_key)
        b_records = load_results("medqa_open", model_key)
        a_index = {r["id"]: i for i, r in enumerate(a_records)}
        b_index = {r["id"]: i for i, r in enumerate(b_records)}
        ids = sorted(set(a_index) & set(b_index))

        a_mat = matrices[("medqa", model_key)][[a_index[i] for i in ids]]
        b_mat = matrices[("medqa_open", model_key)][[b_index[i] for i in ids]]

        conditions = [(f"run {k}", a_mat[:, k], b_mat[:, k]) for k in range(N_RUNS)]
        conditions.append(("majority vote (>=2 of 3 runs correct)",
                           a_mat.sum(axis=1) >= 2, b_mat.sum(axis=1) >= 2))

        for label, a, b in conditions:
            stat, p = mcnemar_test(a, b)
            rows.append({
                "model": model_key, "condition": label, "n_paired_items": len(ids),
                "accuracy_medqa": float(np.mean(a)), "accuracy_medqa_open": float(np.mean(b)),
                "statistic": stat, "p_value": p,
            })
    return pd.DataFrame(rows)


def build_refusal_table():
    rows = []
    for dataset_key in DATASETS:
        for model_key in MODELS:
            records = load_results(dataset_key, model_key)
            empty = refusal_like = parse_suspect = 0
            examples = []

            for rec in records:
                for run in rec["runs"]:
                    raw = run.get("raw_response") or ""
                    pred = run["prediction"]

                    if pred is None:
                        empty += 1
                    if _REFUSAL_RE.search(raw):
                        refusal_like += 1
                        if len(examples) < 3:
                            examples.append(f'{rec["id"]}: {raw[:90]!r}')
                    if rec["question_type"] == "multiple_choice" and pred is not None:
                        line = extract_answer_line(raw) or ""
                        if not _BARE_LETTER_RE.fullmatch(line.strip()):
                            parse_suspect += 1
                            if len(examples) < 3:
                                examples.append(f'{rec["id"]} (suspect parse -> {pred}): {line[:70]!r}')

            rows.append({
                "dataset": dataset_key, "model": model_key,
                "answers_total": len(records) * N_RUNS,
                "empty_predictions": empty,
                "refusal_style_responses": refusal_like,
                "mcq_parse_suspects": parse_suspect,
                "examples": " | ".join(examples),
            })
    return pd.DataFrame(rows)


def build_near_duplicate_table():
    embedder = _get_embedder()
    rows = []

    for label, path in [("medqa", MEDQA_STANDARDIZED), ("medmcqa", MEDMCQA_STANDARDIZED)]:
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        texts = [r["question"] for r in records]
        embeddings = embedder.encode(texts, batch_size=64, normalize_embeddings=True)
        sims = embeddings @ embeddings.T
        np.fill_diagonal(sims, 0.0)

        ii, jj = np.where(np.triu(sims, k=1) >= DUP_THRESHOLD)
        for i, j in zip(ii, jj):
            rows.append({
                "dataset": label,
                "id_a": records[i]["id"], "id_b": records[j]["id"],
                "similarity": float(sims[i, j]),
                "same_gold_answer": records[i].get("correct_answer") == records[j].get("correct_answer"),
                "question_a": texts[i][:160], "question_b": texts[j][:160],
            })

    return pd.DataFrame(rows)


def main():
    print("Scoring every run (this reuses the open-ended similarity scorer; takes a few minutes)...")
    matrices = {(d, m): correct_matrix(load_results(d, m)) for d in DATASETS for m in MODELS}

    print("\n1. Confidence intervals over questions")
    ci = build_ci_table(matrices)
    print(ci.round(3).to_string(index=False))

    print("\n2. McNemar MedQA vs. MedQA-open on every run and on a majority vote")
    mc = build_mcnemar_by_run(matrices)
    print(mc.round(4).to_string(index=False))

    print("\n3. Refusals and parse suspects")
    ref = build_refusal_table()
    print(ref.drop(columns=["examples"]).to_string(index=False))

    print(f"\n4. Near-duplicate questions (similarity >= {DUP_THRESHOLD})")
    dup = build_near_duplicate_table()
    print(f"{len(dup)} pairs found")
    if len(dup):
        print(dup.drop(columns=["question_a", "question_b"]).round(3).to_string(index=False))

    with pd.ExcelWriter(OUTPUT_FILE) as writer:
        ci.to_excel(writer, sheet_name="CI_Over_Questions", index=False)
        mc.to_excel(writer, sheet_name="McNemar_By_Run", index=False)
        ref.to_excel(writer, sheet_name="Refusals", index=False)
        dup.to_excel(writer, sheet_name="Near_Duplicates", index=False)

    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
