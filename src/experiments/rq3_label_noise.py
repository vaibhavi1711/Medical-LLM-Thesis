"""
RQ3 analysis: how much does a corrupted answer key lower the measured accuracy?

The models are used as they are, without training, and never see the answer key. Corrupting
the key therefore changes only how their stored answers are scored, not the answers. This
script re-scores the 8 baseline result files (results/baseline/*.json) against keys in which
a share of the questions (10% = the thesis condition; 5% and 20% as a sensitivity check) has
a wrong label, and compares the result with the clean-key accuracy. It makes no API calls.

How a key is corrupted (fixed seed, so every run is repeatable):
  - MedMCQA, MedQA (multiple choice): the correct letter is replaced by another option letter.
  - PubMedQA: the label is replaced by one of the other two of yes / no / maybe.
  - Open-ended MedQA: the gold answer is replaced by the text of the same wrong option that the
    multiple-choice version of that question received. MedQA and open-ended MedQA therefore
    have the same corrupted questions and the same wrong answers.
  - The same corrupted questions are used for both models, so the model comparison is paired.
  - The corruption is repeated for N_SEEDS different seeds, because the result depends a little
    on which questions happen to be chosen.

Because the answers do not change, exact and semantic consistency are identical under a
corrupted key by construction; only accuracy can change.

Usage: python -m src.experiments.rq3_label_noise
Output: rq3_results.xlsx in the project root.
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import normalize_text
from src.utils.metrics import _get_embedder, holm_adjust, is_correct, mcnemar_test

# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"
STANDARDIZED_DIR = PROJECT_ROOT / "data" / "processed" / "standardized"
OUTPUT_FILE = PROJECT_ROOT / "rq3_results.xlsx"

DATASETS = ["medmcqa", "medqa", "medqa_open", "pubmedqa"]
MODELS = ["gpt4o", "llama3"]
N_RUNS = 3
THRESHOLD = 0.64  # the calibrated open-ended similarity threshold used throughout the thesis

PRIMARY_RATE = 0.10
RATES = [0.05, 0.10, 0.20]
N_SEEDS = 100
PRIMARY_SEED = 42  # the single corruption used for the paired McNemar tests

# MedQA and open-ended MedQA are the same questions, so they share one corruption.
FAMILY = {"medmcqa": "medmcqa", "medqa": "medqa", "medqa_open": "medqa", "pubmedqa": "pubmedqa"}
STANDARDIZED_FILE = {
    "medmcqa": "rq1_medmcqa_1000_standardized.json",
    "medqa": "rq1_medqa_1000_standardized.json",
    "pubmedqa": "rq1_pubmedqa_1000_standardized.json",
}
PUBMEDQA_LABELS = ["yes", "no", "maybe"]


# ============================================================
# Loading
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_standardized():
    return {fam: load_json(STANDARDIZED_DIR / name) for fam, name in STANDARDIZED_FILE.items()}


def sorted_predictions(record):
    by_index = {r["run_index"]: r["prediction"] for r in record["runs"]}
    return [by_index.get(i) for i in range(N_RUNS)]


def gold_for_record(record):
    """Same rule as rq1_analysis: multiple choice is scored on the letter, the others on the text."""
    if record["question_type"] == "multiple_choice":
        return record["correct_answer_idx"]
    return record["correct_answer"]


# ============================================================
# Corrupting the answer key
# ============================================================

def corrupt_key(family, std_records, rate, seed):
    """
    {question position: wrong label}. Positions follow the standardized file, which has the same
    order and ids as the baseline files (checked in main). Deterministic for a given
    (family, rate, seed), and shared by every dataset in the family.
    """
    n = len(std_records)
    rng = random.Random(f"{family}|{rate}|{seed}")
    chosen = sorted(rng.sample(range(n), round(rate * n)))
    wrong = {}
    for j in chosen:
        rec = std_records[j]
        if family == "pubmedqa":
            options = [lab for lab in PUBMEDQA_LABELS if lab != rec["correct_answer"]]
        else:
            options = [letter for letter in sorted(rec["options"]) if letter != rec["correct_answer_idx"]]
        wrong[j] = rng.choice(options)
    return wrong


# ============================================================
# Per dataset and model: stored answers, clean scoring, noisy scoring
# ============================================================

class Scorer:
    """Holds one dataset/model's stored answers and scores them against any (corrupted) key."""

    def __init__(self, dataset, model, records, std_records):
        self.dataset = dataset
        self.model = model
        self.qtype = records[0]["question_type"]
        self.preds = [sorted_predictions(r) for r in records]
        self.n = len(records)

        self.clean = np.array(
            [[is_correct(p, gold_for_record(r), r["question_type"], threshold=THRESHOLD) for p in preds]
             for r, preds in zip(records, self.preds)],
            dtype=bool,
        )
        self.pred_norm = [[normalize_text(p) for p in preds] for preds in self.preds]

        self.sim = None
        self.batch_mismatch = 0
        if self.qtype == "open_ended":
            self._build_similarities(records, std_records)

    def _build_similarities(self, records, std_records):
        """
        Cosine similarity of every stored open-ended answer to every option text of its question,
        so that any wrong option can be used as the corrupted key without re-encoding.
        """
        embedder = _get_embedder()
        flat_preds = [p if p is not None else "" for preds in self.preds for p in preds]
        pred_emb = embedder.encode(flat_preds, batch_size=128, show_progress_bar=False)
        pred_emb = pred_emb / np.maximum(np.linalg.norm(pred_emb, axis=1, keepdims=True), 1e-12)
        pred_emb = pred_emb.reshape(self.n, N_RUNS, -1)

        letters = sorted({letter for rec in std_records for letter in rec["options"]})
        texts = [std_records[j]["options"].get(letter, "") for j in range(self.n) for letter in letters]
        opt_emb = embedder.encode(texts, batch_size=128, show_progress_bar=False)
        opt_emb = opt_emb / np.maximum(np.linalg.norm(opt_emb, axis=1, keepdims=True), 1e-12)
        opt_emb = opt_emb.reshape(self.n, len(letters), -1)

        sim = np.einsum("nrd,nld->nrl", pred_emb, opt_emb)
        for j in range(self.n):
            for r in range(N_RUNS):
                p = self.preds[j][r]
                for li, letter in enumerate(letters):
                    text = std_records[j]["options"].get(letter)
                    if p is None or text is None:
                        sim[j, r, li] = 0.0
                    elif normalize_text(p) == normalize_text(text):
                        sim[j, r, li] = 1.0  # same exact-match rule as semantic_similarity()
        self.sim = sim
        self.letters = {letter: i for i, letter in enumerate(letters)}

        # self-check: the batch route must reproduce is_correct() on the clean key
        batch_clean = np.array(
            [[sim[j, r, self.letters[std_records[j]["correct_answer_idx"]]] >= THRESHOLD for r in range(N_RUNS)]
             for j in range(self.n)],
            dtype=bool,
        )
        self.batch_mismatch = int((batch_clean != self.clean).sum())

    def noisy(self, wrong):
        """Correctness matrix against a corrupted key {position: wrong label}."""
        m = self.clean.copy()
        for j, label in wrong.items():
            for r in range(N_RUNS):
                if self.qtype == "open_ended":
                    m[j, r] = self.sim[j, r, self.letters[label]] >= THRESHOLD
                else:
                    m[j, r] = self.pred_norm[j][r] == normalize_text(label)
        return m


# ============================================================
# Main analysis
# ============================================================

def summarise(per_seed):
    rows = []
    for (rate, dataset, model), g in per_seed.groupby(["rate", "dataset", "model"]):
        clean = g["clean_accuracy"].iloc[0]
        drop = g["drop"].to_numpy()
        rows.append({
            "rate": rate,
            "dataset": dataset,
            "model": model,
            "n_items": int(g["n_items"].iloc[0]),
            "n_corrupted": int(g["n_corrupted"].iloc[0]),
            "n_seeds": len(g),
            "clean_accuracy": clean,
            "noisy_accuracy_mean": g["noisy_accuracy"].mean(),
            "noisy_accuracy_sd": g["noisy_accuracy"].std(ddof=1),
            "drop_mean": drop.mean(),
            "drop_sd": drop.std(ddof=1),
            "drop_p2_5": np.quantile(drop, 0.025),
            "drop_p97_5": np.quantile(drop, 0.975),
            "drop_upper_bound": rate * clean,
        })
    return pd.DataFrame(rows)


def run_sd(m):
    """Standard deviation of the three per-run accuracies, in accuracy units (0 to 1)."""
    return float(m.mean(axis=0).std(ddof=1))


def unstable_share(m):
    """Share of questions that are correct in some runs and wrong in others."""
    return float((m.any(axis=1) & ~m.all(axis=1)).mean())


def run_variance(per_seed):
    """Variation across the three runs under the clean and the corrupted key (RQ3, third sub-question)."""
    rows = []
    for (rate, dataset, model), g in per_seed.groupby(["rate", "dataset", "model"]):
        rows.append({
            "rate": rate,
            "dataset": dataset,
            "model": model,
            "clean_run_sd": g["clean_run_sd"].iloc[0],
            "noisy_run_sd_mean": g["noisy_run_sd"].mean(),
            "noisy_run_sd_p2_5": np.quantile(g["noisy_run_sd"], 0.025),
            "noisy_run_sd_p97_5": np.quantile(g["noisy_run_sd"], 0.975),
            "clean_unstable": g["clean_unstable"].iloc[0],
            "noisy_unstable_mean": g["noisy_unstable"].mean(),
            "noisy_unstable_p2_5": np.quantile(g["noisy_unstable"], 0.025),
            "noisy_unstable_p97_5": np.quantile(g["noisy_unstable"], 0.975),
            "share_seeds_run_sd_above_clean": float((g["noisy_run_sd"] > g["clean_run_sd"]).mean()),
        })
    return pd.DataFrame(rows)


def model_gap(per_seed):
    rows = []
    for (rate, dataset), g in per_seed.groupby(["rate", "dataset"]):
        piv = g.pivot(index="seed", columns="model", values="noisy_accuracy")
        clean_g = g[g.model == "gpt4o"]["clean_accuracy"].iloc[0]
        clean_l = g[g.model == "llama3"]["clean_accuracy"].iloc[0]
        gap_noisy = piv["gpt4o"] - piv["llama3"]
        clean_sign = np.sign(clean_g - clean_l)
        rows.append({
            "rate": rate,
            "dataset": dataset,
            "gpt4o_minus_llama_clean": clean_g - clean_l,
            "gpt4o_minus_llama_noisy_mean": gap_noisy.mean(),
            "gap_noisy_p2_5": np.quantile(gap_noisy, 0.025),
            "gap_noisy_p97_5": np.quantile(gap_noisy, 0.975),
            "share_seeds_same_leader_as_clean": float((np.sign(gap_noisy) == clean_sign).mean()),
        })
    return pd.DataFrame(rows)


def main():
    std = load_standardized()
    scorers = {}
    for dataset in DATASETS:
        for model in MODELS:
            records = load_json(RESULTS_DIR / f"{dataset}__{model}.json")
            std_records = std[FAMILY[dataset]]
            assert [r["id"] for r in records] == [r["id"] for r in std_records], f"id mismatch: {dataset}"
            print(f"Loading and scoring clean key: {dataset} / {model}", flush=True)
            scorers[(dataset, model)] = Scorer(dataset, model, records, std_records)

    per_seed_rows = []
    for rate in RATES:
        for seed in range(N_SEEDS):
            keys = {fam: corrupt_key(fam, std[fam], rate, seed) for fam in std}
            for (dataset, model), sc in scorers.items():
                wrong = keys[FAMILY[dataset]]
                noisy_m = sc.noisy(wrong)
                noisy_acc = float(noisy_m.mean())
                clean_acc = float(sc.clean.mean())
                per_seed_rows.append({
                    "rate": rate, "seed": seed, "dataset": dataset, "model": model,
                    "n_items": sc.n, "n_corrupted": len(wrong),
                    "clean_accuracy": clean_acc, "noisy_accuracy": noisy_acc, "drop": clean_acc - noisy_acc,
                    "clean_run_sd": run_sd(sc.clean), "noisy_run_sd": run_sd(noisy_m),
                    "clean_unstable": unstable_share(sc.clean), "noisy_unstable": unstable_share(noisy_m),
                })
    per_seed = pd.DataFrame(per_seed_rows)

    summary = summarise(per_seed)
    gap = model_gap(per_seed)
    variance = run_variance(per_seed)

    # Paired McNemar, clean vs corrupted key, one corruption (PRIMARY_SEED), first run, as in RQ1.
    keys = {fam: corrupt_key(fam, std[fam], PRIMARY_RATE, PRIMARY_SEED) for fam in std}
    mc_rows = []
    for (dataset, model), sc in scorers.items():
        wrong = keys[FAMILY[dataset]]
        a, b = sc.clean[:, 0], sc.noisy(wrong)[:, 0]
        stat, p = mcnemar_test(a, b)
        mc_rows.append({
            "dataset": dataset, "model": model, "rate": PRIMARY_RATE, "seed": PRIMARY_SEED, "run_index": 0,
            "correct_to_wrong": int((a & ~b).sum()), "wrong_to_correct": int((~a & b).sum()),
            "statistic": stat, "p_value": p,
        })
    mcnemar = pd.DataFrame(mc_rows)
    mcnemar["p_holm"] = holm_adjust(mcnemar["p_value"].tolist())

    # Checks: clean accuracy must reproduce RQ1; the batch similarity route must reproduce is_correct().
    rq1 = pd.read_excel(PROJECT_ROOT / "rq1_results.xlsx", "Accuracy_Consistency").dropna(subset=["dataset"])
    chk_rows = []
    for (dataset, model), sc in scorers.items():
        ref = float(rq1[(rq1.dataset == dataset) & (rq1.model == model)]["accuracy_mean"].iloc[0])
        chk_rows.append({
            "dataset": dataset, "model": model,
            "clean_accuracy_here": float(sc.clean.mean()), "accuracy_in_rq1_results": ref,
            "difference": float(sc.clean.mean()) - ref,
            "open_ended_batch_vs_is_correct_mismatches": sc.batch_mismatch,
        })
    checks = pd.DataFrame(chk_rows)

    notes = pd.DataFrame({"note": [
        "RQ3 re-scores the stored answers of the RQ1 baseline; no model was queried.",
        "Consistency (exact and semantic) is computed from the answers only, so it is identical under a corrupted key by construction.",
        "Keys are corrupted per question with a fixed seed; the same corrupted questions are used for both models. MedQA and open-ended MedQA share one corruption, and the open-ended wrong key is the text of the same wrong option the multiple-choice version received.",
        f"Main condition: {PRIMARY_RATE:.0%} of keys, {N_SEEDS} seeds. Rates {', '.join(f'{r:.0%}' for r in RATES)} are a sensitivity check. McNemar tests use seed {PRIMARY_SEED}, run 0.",
        "drop_upper_bound = rate x clean accuracy: the drop if no corrupted question were answered 'correctly' by chance against its wrong key.",
        f"Open-ended answers are accepted at similarity >= {THRESHOLD}, as elsewhere in the thesis.",
        "Run_Variance: run_sd is the standard deviation of the three per-run accuracies; unstable is the share of questions that are correct in some runs and wrong in others. Both are computed for the clean key and, as means over seeds, for the corrupted key.",
    ]})

    with pd.ExcelWriter(OUTPUT_FILE) as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        gap.to_excel(w, sheet_name="Model_Gap", index=False)
        mcnemar.to_excel(w, sheet_name="McNemar", index=False)
        variance.to_excel(w, sheet_name="Run_Variance", index=False)
        per_seed.to_excel(w, sheet_name="Per_Seed", index=False)
        checks.to_excel(w, sheet_name="Checks", index=False)
        notes.to_excel(w, sheet_name="Notes", index=False)

    pd.set_option("display.width", 220)
    print("\n=== 10% corruption: mean over seeds ===")
    print(summary[summary.rate == PRIMARY_RATE].round(4).to_string(index=False))
    print("\n=== Model gap ===")
    print(gap[gap.rate == PRIMARY_RATE].round(4).to_string(index=False))
    print("\n=== Variation across the three runs, 10% corruption ===")
    print(variance[variance.rate == PRIMARY_RATE].round(4).to_string(index=False))
    print("\n=== McNemar (seed 42, run 0) ===")
    print(mcnemar.round(6).to_string(index=False))
    print("\n=== Checks ===")
    print(checks.round(5).to_string(index=False))
    print(f"\nSaved {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
