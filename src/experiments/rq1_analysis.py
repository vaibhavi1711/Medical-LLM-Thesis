"""
RQ1 analysis: turns the 8 already-collected baseline result files into the
actual accuracy, consistency, paired-significance, and reasoning-complexity
figures for RQ1's three sub-questions (Section 5.6/5.7; Chapter 3.4-3.7 of
Thesis.docx).

Does not make any API calls - it only reads results/baseline/*.json (from
rq1_dataset_structure.py) and data/processed/standardized/*.json (for the
reasoning-complexity metadata not stored in the results files).

Usage: python -m src.experiments.rq1_analysis
Output: rq1_results.xlsx in the project root (one sheet per analysis).
"""

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.metrics import (
    accuracy_by_type,
    exact_consistency_rate,
    exact_consistency_per_question,
    semantic_consistency_rate,
    is_correct,
    mean_std,
    bootstrap_ci,
    mcnemar_test,
    two_proportion_test,
    holm_adjust,
)

# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"

DATASETS = ["medmcqa", "medqa", "medqa_open", "pubmedqa"]
MODELS = ["gpt4o", "llama3"]
N_RUNS = 3

# Calibrated against the 50-sample manual validation set (Section 5.4/6.2;
# src/utils/calibrate_threshold.py) - 87.0% agreement with human judgment.
THRESHOLD = 0.64

PUBMEDQA_STANDARDIZED = PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_pubmedqa_1000_standardized.json"
MEDQA_STANDARDIZED = PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_medqa_1000_standardized.json"

OUTPUT_FILE = PROJECT_ROOT / "rq1_results.xlsx"


# ============================================================
# I/O helpers
# ============================================================

def load_results(dataset_key, model_key):
    path = RESULTS_DIR / f"{dataset_key}__{model_key}.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sorted_predictions(record):
    """A record's 3 predictions, ordered by run_index (None for any missing run)."""
    runs_by_index = {r["run_index"]: r["prediction"] for r in record["runs"]}
    return [runs_by_index.get(i) for i in range(N_RUNS)]


def gold_for_record(record):
    """
    The right gold value to compare a prediction against depends on
    question_type: multiple_choice predictions are parsed as a letter
    (see parse_mcq_answer in helpers.py), so the gold must be
    correct_answer_idx (also a letter), not correct_answer (the option's
    text). yes_no_maybe and open_ended predictions are already text, so
    correct_answer (text) is the right comparison there.
    """

    if record["question_type"] == "multiple_choice":
        return record["correct_answer_idx"]

    return record["correct_answer"]


def get_run_arrays(records, run_index):
    """(predictions, golds, question_types) for one run index across all records."""
    preds, golds, qtypes = [], [], []

    for r in records:
        run = next((x for x in r["runs"] if x["run_index"] == run_index), None)
        preds.append(run["prediction"] if run else None)
        golds.append(gold_for_record(r))
        qtypes.append(r["question_type"])

    return preds, golds, qtypes


# ============================================================
# Accuracy / consistency for one dataset x model
# ============================================================

def compute_accuracy_stats(records):
    if not records:
        return {"mean": None, "std": None, "ci_lo": None, "ci_hi": None, "n_items": 0}

    per_run_acc = []
    for run_index in range(N_RUNS):
        preds, golds, qtypes = get_run_arrays(records, run_index)
        per_run_acc.append(accuracy_by_type(preds, golds, qtypes, threshold=THRESHOLD))

    mean, std = mean_std(per_run_acc)
    _, lo, hi = bootstrap_ci(per_run_acc)

    return {"mean": mean, "std": std, "ci_lo": lo, "ci_hi": hi, "n_items": len(records),
            "per_run": per_run_acc}


def compute_consistency_stats(records):
    if not records:
        return {"exact": None, "semantic": None, "n_items": 0}

    all_runs = [sorted_predictions(r) for r in records]

    # Every record in one dataset (or subgroup of it) shares a question_type.
    question_type = records[0]["question_type"]

    return {
        "exact": exact_consistency_rate(all_runs),
        "semantic": semantic_consistency_rate(all_runs, question_type, threshold=THRESHOLD),
        "n_items": len(records),
    }


# ============================================================
# Main accuracy/consistency table (all 4 datasets x 2 models)
# ============================================================

def build_main_table():
    rows = []

    for dataset_key in DATASETS:
        for model_key in MODELS:
            records = load_results(dataset_key, model_key)
            acc = compute_accuracy_stats(records)
            cons = compute_consistency_stats(records)

            rows.append({
                "dataset": dataset_key,
                "model": model_key,
                "n_items": acc["n_items"],
                "accuracy_mean": acc["mean"],
                "accuracy_std": acc["std"],
                "accuracy_ci_lo": acc["ci_lo"],
                "accuracy_ci_hi": acc["ci_hi"],
                "exact_consistency": cons["exact"],
                "semantic_consistency": cons["semantic"],
            })

    return pd.DataFrame(rows)


# ============================================================
# McNemar's test: medqa vs. medqa_open (paired, same underlying items)
#
# Uses run_index=0 as the single designated run for this paired,
# item-level comparison (Section 5.6) - a single run per item is what
# McNemar's test requires (one binary outcome per item per condition),
# so one run index is fixed rather than pooling all 3 runs as if they
# were independent additional pairs.
# ============================================================

def build_mcnemar_table():
    rows = []

    for model_key in MODELS:
        medqa_records = {r["id"]: r for r in load_results("medqa", model_key)}
        medqa_open_records = {r["id"]: r for r in load_results("medqa_open", model_key)}

        common_ids = sorted(set(medqa_records) & set(medqa_open_records))

        # --- Accuracy (sub-question 1) ---
        correct_medqa, correct_open = [], []
        for id_ in common_ids:
            r1, r2 = medqa_records[id_], medqa_open_records[id_]
            run1 = next(x for x in r1["runs"] if x["run_index"] == 0)
            run2 = next(x for x in r2["runs"] if x["run_index"] == 0)
            correct_medqa.append(is_correct(run1["prediction"], gold_for_record(r1), r1["question_type"], threshold=THRESHOLD))
            correct_open.append(is_correct(run2["prediction"], gold_for_record(r2), r2["question_type"], threshold=THRESHOLD))

        acc_stat, acc_p = mcnemar_test(correct_medqa, correct_open)

        # --- Exact consistency (sub-question 2) ---
        exact_medqa = [exact_consistency_per_question(sorted_predictions(medqa_records[id_])) for id_ in common_ids]
        exact_open = [exact_consistency_per_question(sorted_predictions(medqa_open_records[id_])) for id_ in common_ids]
        exact_stat, exact_p = mcnemar_test(exact_medqa, exact_open)

        rows.append({
            "model": model_key,
            "n_paired_items": len(common_ids),
            "comparison": "accuracy (medqa vs. medqa_open, run_index=0)",
            "statistic": acc_stat,
            "p_value": acc_p,
        })
        rows.append({
            "model": model_key,
            "n_paired_items": len(common_ids),
            "comparison": "exact consistency (medqa vs. medqa_open)",
            "statistic": exact_stat,
            "p_value": exact_p,
        })

    return pd.DataFrame(rows)


# ============================================================
# Subgroup analyses for sub-question 3 (reasoning complexity / difficulty)
#
# NOTE on PubMedQA: its fields "reasoning_required_pred" and
# "reasoning_free_pred" are NOT per-question complexity flags. In the PubMedQA
# paper (Jin et al., 2019, Section 3) they are the yes/no/maybe labels given by
# two annotators working in two settings: annotator 1 could see the abstract's
# long answer (reasoning-free), annotator 2 could not (reasoning-required).
# Splitting on reasoning_required_pred therefore just splits on the answer
# label, so it is not used as a reasoning measure. Instead, PubMedQA is split
# by whether annotator 2 (reasoning over the context alone) reached the final
# label - a difficulty/ambiguity proxy, not a measure of reasoning complexity.
#
# MedQA is split by USMLE step (step1 vs. step2&3), on both the multiple-choice
# and the open-ended version of the same questions. The step split reflects the
# kind of knowledge tested as much as the reasoning required.
# ============================================================

def _load_source(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def medqa_step_groups():
    return {r["id"]: r.get("meta_info") for r in _load_source(MEDQA_STANDARDIZED)}


def pubmedqa_annotator_groups():
    groups = {}
    for r in _load_source(PUBMEDQA_STANDARDIZED):
        agrees = r.get("reasoning_required_pred") == r.get("correct_answer")
        groups[r["id"]] = "annotator2_correct" if agrees else "annotator2_wrong"
    return groups


# (label, dataset_key, group map builder, first group, second group)
SUBGROUP_SPECS = [
    ("MedQA step1 vs step2&3", "medqa", medqa_step_groups, "step1", "step2&3"),
    ("MedQA-open step1 vs step2&3", "medqa_open", medqa_step_groups, "step1", "step2&3"),
    ("PubMedQA annotator-2 correct vs wrong", "pubmedqa", pubmedqa_annotator_groups,
     "annotator2_correct", "annotator2_wrong"),
]


def build_subgroup_table():
    """Accuracy and consistency per subgroup, per model."""
    rows = []

    for label, dataset_key, group_fn, value_a, value_b in SUBGROUP_SPECS:
        group_by_id = group_fn()

        for model_key in MODELS:
            records = load_results(dataset_key, model_key)

            for value in (value_a, value_b):
                subset = [r for r in records if group_by_id.get(r["id"]) == value]
                acc = compute_accuracy_stats(subset)
                cons = compute_consistency_stats(subset)
                rows.append({
                    "comparison": label,
                    "model": model_key,
                    "subgroup": value,
                    "n_items": acc["n_items"],
                    "accuracy_mean": acc["mean"],
                    "accuracy_std": acc["std"],
                    "exact_consistency": cons["exact"],
                    "semantic_consistency": cons["semantic"],
                })

    return pd.DataFrame(rows)


# ============================================================
# Significance tests for the subgroup differences
#
# The two subgroups contain different questions, so they are independent
# groups: a chi-square test of two proportions, not McNemar's paired test.
# Run_index=0 is the single designated run for accuracy, as in the McNemar
# table. Holm correction is applied across all tests in this table because
# several are run on the same data.
# ============================================================

def build_subgroup_tests_table():
    rows = []

    for label, dataset_key, group_fn, value_a, value_b in SUBGROUP_SPECS:
        group_by_id = group_fn()

        for model_key in MODELS:
            records = load_results(dataset_key, model_key)
            group_a = [r for r in records if group_by_id.get(r["id"]) == value_a]
            group_b = [r for r in records if group_by_id.get(r["id"]) == value_b]

            def acc_flags(group):
                flags = []
                for r in group:
                    run = next(x for x in r["runs"] if x["run_index"] == 0)
                    flags.append(is_correct(run["prediction"], gold_for_record(r),
                                            r["question_type"], threshold=THRESHOLD))
                return flags

            def cons_flags(group):
                return [exact_consistency_per_question(sorted_predictions(r)) for r in group]

            for measure, fn in [("accuracy (run_index=0)", acc_flags),
                                ("exact consistency", cons_flags)]:
                flags_a, flags_b = fn(group_a), fn(group_b)
                stat, p = two_proportion_test(flags_a, flags_b)
                rows.append({
                    "comparison": label,
                    "model": model_key,
                    "measure": measure,
                    "n_a": len(group_a),
                    "n_b": len(group_b),
                    "rate_a": sum(flags_a) / len(flags_a),
                    "rate_b": sum(flags_b) / len(flags_b),
                    "statistic": stat,
                    "p_value": p,
                })

    adjusted = holm_adjust([row["p_value"] for row in rows])
    for row, p_adj in zip(rows, adjusted):
        row["p_value_holm"] = p_adj

    return pd.DataFrame(rows)


# ============================================================
# Main
# ============================================================

def main():
    print("Building main accuracy/consistency table (4 datasets x 2 models)...")
    main_table = build_main_table()
    print(main_table.to_string(index=False))

    print("\nRunning McNemar's tests (medqa vs. medqa_open)...")
    mcnemar_table = build_mcnemar_table()
    print(mcnemar_table.to_string(index=False))

    print("\nComputing subgroup tables (MedQA step, MedQA-open step, PubMedQA annotator-2)...")
    subgroup_table = build_subgroup_table()
    print(subgroup_table.to_string(index=False))

    print("\nTesting subgroup differences (Holm-corrected)...")
    subgroup_tests = build_subgroup_tests_table()
    print(subgroup_tests.to_string(index=False))

    with pd.ExcelWriter(OUTPUT_FILE) as writer:
        main_table.to_excel(writer, sheet_name="Accuracy_Consistency", index=False)
        mcnemar_table.to_excel(writer, sheet_name="McNemar_Tests", index=False)
        subgroup_table.to_excel(writer, sheet_name="Subgroups", index=False)
        subgroup_tests.to_excel(writer, sheet_name="Subgroup_Tests", index=False)

    print(f"\nSaved all results to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
