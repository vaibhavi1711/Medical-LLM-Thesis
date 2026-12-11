"""
RQ2 analysis: how often do predictions change when a question is paraphrased,
and does that depend on the dataset or the model?

Reads
  results/baseline/<dataset>__<model>.json     the original-question answers (RQ1)
  results/rq2/<dataset>__<model>.json          answers on the paraphrases
  results/rq2/paraphrases.json                 the paraphrases and their automatic checks
  rq2_paraphrase_review.xlsx (optional)        hand judgments of paraphrase quality

and writes rq2_results.xlsx. No API calls are made.

Definitions (three runs per question, run i of a paraphrase uses the same seed as
run i of the original):
  Prediction change rate (PCR): share of (question, paraphrase, run) triples in
      which the paraphrased prediction differs from the original prediction of the
      same run index.
  Noise floor: share of (question, pair of ORIGINAL runs) in which two runs on the
      same unchanged question differ. At temperature 0.7 predictions change even
      when nothing is changed, so only the excess over this floor can be attributed
      to the paraphrase.
  Excess change = PCR - noise floor.
  Majority-vote change: share of (question, paraphrase) in which the 2-of-3
      majority answer differs from the original majority answer (a split with no
      majority counts as its own label). Less affected by sampling noise.
  For multiple-choice and yes/no/maybe, "differs" is a different label. For
  open-ended answers, "differs" means not identical AND embedding similarity below
  the calibrated threshold (0.64), i.e. the meaning changed; the exact-difference
  rate is also reported. Use --exact-only to skip the embedding model (open-ended
  then counts any wording difference as a change, and open-ended accuracy is a lower
  bound).

Uncertainty: 95% bootstrap intervals resampling QUESTIONS (1,000 resamples, seed 42).
Paired tests: McNemar on the same questions, original against each paraphrase.

Usage: python -m src.experiments.rq2_analysis [--exact-only] [--mock]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import normalize_text

DATASETS = ["medmcqa", "medqa", "medqa_open", "pubmedqa"]
MODELS = ["gpt4o", "llama3"]
PARAPHRASE_SOURCE = {"medmcqa": "medmcqa", "medqa": "medqa", "medqa_open": "medqa", "pubmedqa": "pubmedqa"}
N_RUNS = 3
THRESHOLD = 0.64
N_BOOT = 1000
BOOT_SEED = 42

BASELINE_DIR = PROJECT_ROOT / "results" / "baseline"


# ============================================================
# Loading
# ============================================================

def _load(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def gold_for_record(rec):
    # same rule as rq1_analysis.gold_for_record
    return rec["correct_answer_idx"] if rec["question_type"] == "multiple_choice" else rec["correct_answer"]


def runs_of(slot):
    by = {r["run_index"]: r["prediction"] for r in slot["runs"]}
    return [by.get(i) for i in range(N_RUNS)] if len(by) == N_RUNS else None


# ============================================================
# Small statistics (no heavy dependencies; checked against the RQ1 McNemar values)
# ============================================================

def mcnemar(a, b):
    """
    McNemar test on paired booleans. Chi-square with continuity correction, or the
    exact binomial test when fewer than 25 pairs disagree (the same rule as
    src/utils/metrics.mcnemar_test). Returns (statistic, p_value, n_a_only, n_b_only).
    """
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    n10 = int(np.sum(a & ~b))
    n01 = int(np.sum(~a & b))
    n = n10 + n01
    if n == 0:
        return 0.0, 1.0, n10, n01
    if n < 25:
        k = min(n10, n01)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
        return float(k), p, n10, n01
    stat = (abs(n10 - n01) - 1) ** 2 / n
    return stat, math.erfc(math.sqrt(stat / 2)), n10, n01


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    m = len(ps)
    out = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * ps[idx])
        out[idx] = min(1.0, running)
    return out


def boot_mean_ci(values, rng):
    """95% interval for the mean of per-question values, resampling questions."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_diff_independent(a, b, rng):
    """95% interval for mean(a) - mean(b) when a and b come from different questions."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = rng.integers(0, len(b), size=(N_BOOT, len(b)))
    d = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def _excess_i(res):
    """Per-question excess change: change rate minus noise floor."""
    return res["pcr_i"] - res["noise_i"]


# ============================================================
# Difference and correctness rules
# ============================================================

class Judge:
    def __init__(self, exact_only):
        self.exact_only = exact_only
        self._sim = None
        self._is_correct = None
        self._cache = {}

    def _load_metrics(self):
        if self._sim is None:
            from src.utils.metrics import semantic_similarity, is_correct
            self._sim, self._is_correct = semantic_similarity, is_correct

    def differs(self, a, b, qtype):
        """True if two predictions are different answers."""
        na, nb = normalize_text(a), normalize_text(b)
        if na == nb:
            return False
        if qtype != "open_ended" or self.exact_only:
            return True
        key = (na, nb) if na <= nb else (nb, na)
        if key not in self._cache:
            self._load_metrics()
            self._cache[key] = self._sim(a, b) < THRESHOLD
        return self._cache[key]

    def exact_differs(self, a, b):
        return normalize_text(a) != normalize_text(b)

    def sem_consistent(self, preds, qtype):
        """True if no two of the runs differ in meaning (for closed-form answers this equals exact consistency)."""
        for a in range(len(preds)):
            for b in range(a + 1, len(preds)):
                if self.differs(preds[a], preds[b], qtype):
                    return False
        return True

    def correct(self, pred, gold, qtype):
        if pred is None:
            return False
        if normalize_text(pred) == normalize_text(gold):
            return True
        if qtype == "open_ended" and not self.exact_only:
            self._load_metrics()
            return self._is_correct(pred, gold, qtype, threshold=THRESHOLD)
        return False


def majority_label(preds):
    """The label given by at least 2 of 3 runs, else 'SPLIT'."""
    labels = [normalize_text(p) for p in preds]
    for lab in set(labels):
        if labels.count(lab) >= 2:
            return lab
    return "SPLIT"


def majority_correct(preds, gold, qtype, judge):
    return sum(judge.correct(p, gold, qtype) for p in preds) >= 2


def consistent(preds):
    labels = [normalize_text(p) for p in preds if p is not None]
    return len(labels) < 2 or len(set(labels)) == 1


# ============================================================
# Per (dataset, model) computation
# ============================================================

def collect(dataset, model, rq2_dir, judge, bad_paraphrases, flagged_items, para_store):
    base = {r["id"]: r for r in (_load(BASELINE_DIR / f"{dataset}__{model}.json", []))}
    rq2 = _load(rq2_dir / f"{dataset}__{model}.json")
    if rq2 is None:
        return None

    items = []
    for entry in rq2:
        rec = base.get(entry["id"])
        if rec is None:
            continue
        orig = [None] * N_RUNS
        by = {r["run_index"]: r["prediction"] for r in rec["runs"]}
        if len(by) != N_RUNS:
            continue
        orig = [by[i] for i in range(N_RUNS)]
        paras = {}
        for slot in entry["paraphrases"]:
            runs = runs_of(slot)
            if runs is not None:
                paras[slot["paraphrase_index"]] = runs
        if not paras:
            continue
        items.append({"id": entry["id"], "qtype": entry["question_type"], "gold": gold_for_record(entry),
                      "orig": orig, "paras": paras})

    n = len(items)
    pcr_changed = np.zeros(n); pcr_den = np.zeros(n)
    pcr_exact = np.zeros(n)
    noise_changed = np.zeros(n); noise_den = np.zeros(n)
    maj_changed = np.zeros(n); maj_den = np.zeros(n)
    pcr_changed_v = np.zeros(n); pcr_den_v = np.zeros(n)          # validated paraphrases only
    pcr_changed_f = np.zeros(n); pcr_den_f = np.zeros(n)          # items without flagged paraphrases
    acc_o = np.zeros(n); acc_p = np.zeros(n); acc_p_den = np.zeros(n)
    cons_o = np.zeros(n); cons_p = np.zeros(n); cons_p_den = np.zeros(n)
    mc_orig = {0: [], 1: []}; mc_para = {0: [], 1: []}; mc_ids = {0: [], 1: []}
    cons_pairs = {0: ([], []), 1: ([], [])}
    sem_o = np.zeros(n); sem_p = np.zeros(n); sem_pairs = {0: ([], []), 1: ([], [])}
    r0_pairs = {0: ([], []), 1: ([], [])}

    src = PARAPHRASE_SOURCE[dataset]
    for i, it in enumerate(items):
        q, g, orig = it["qtype"], it["gold"], it["orig"]
        for a in range(N_RUNS):
            for b in range(a + 1, N_RUNS):
                noise_changed[i] += judge.differs(orig[a], orig[b], q)
                noise_den[i] += 1
        acc_o[i] = np.mean([judge.correct(p, g, q) for p in orig])
        cons_o[i] = consistent(orig)
        sem_orig = judge.sem_consistent(orig, q)
        sem_o[i] = sem_orig
        orig_major = majority_label(orig)
        orig_major_ok = majority_correct(orig, g, q, judge)
        item_flagged = flagged_items.get((src, it["id"]), False)

        for k, preds in it["paras"].items():
            bad = (src, it["id"], k) in bad_paraphrases
            for r in range(N_RUNS):
                ch = judge.differs(orig[r], preds[r], q)
                pcr_changed[i] += ch; pcr_den[i] += 1
                pcr_exact[i] += judge.exact_differs(orig[r], preds[r])
                if not bad:
                    pcr_changed_v[i] += ch; pcr_den_v[i] += 1
                if not item_flagged:
                    pcr_changed_f[i] += ch; pcr_den_f[i] += 1
            maj_den[i] += 1
            maj_changed[i] += (majority_label(preds) != orig_major)
            acc_p[i] += np.mean([judge.correct(p, g, q) for p in preds]); acc_p_den[i] += 1
            cons_p[i] += consistent(preds); cons_p_den[i] += 1
            sem_para = judge.sem_consistent(preds, q)
            sem_p[i] += sem_para
            if k in (0, 1):
                mc_orig[k].append(orig_major_ok)
                mc_para[k].append(majority_correct(preds, g, q, judge))
                cons_pairs[k][0].append(consistent(orig)); cons_pairs[k][1].append(consistent(preds))
                sem_pairs[k][0].append(sem_orig); sem_pairs[k][1].append(sem_para)
                r0_pairs[k][0].append(judge.correct(orig[0], g, q)); r0_pairs[k][1].append(judge.correct(preds[0], g, q))

    den = np.where(pcr_den == 0, 1, pcr_den)
    return {
        "n": n, "items": items,
        "pcr_i": pcr_changed / den, "pcr_exact_i": pcr_exact / den,
        "noise_i": noise_changed / np.where(noise_den == 0, 1, noise_den),
        "maj_i": maj_changed / np.where(maj_den == 0, 1, maj_den),
        "acc_o": acc_o, "acc_p": acc_p / np.where(acc_p_den == 0, 1, acc_p_den),
        "cons_o": cons_o, "cons_p": cons_p / np.where(cons_p_den == 0, 1, cons_p_den),
        "sem_o": sem_o, "sem_p": sem_p / np.where(cons_p_den == 0, 1, cons_p_den), "sem_pairs": sem_pairs,
        "pcr_v": (pcr_changed_v.sum(), pcr_den_v.sum()),
        "pcr_f": (pcr_changed_f.sum(), pcr_den_f.sum()),
        "mc": (mc_orig, mc_para), "cons_pairs": cons_pairs, "r0_pairs": r0_pairs,
    }


def build(args):
    rq2_dir = PROJECT_ROOT / "results" / ("rq2_mock" if args.mock else "rq2")
    judge = Judge(args.exact_only)
    para_store = _load(rq2_dir / "paraphrases.json", {}) or {}
    flagged_items = {}
    for ds, items in para_store.items():
        for iid, e in items.items():
            flagged_items[(ds, iid)] = any(p["issues"] for p in e["paraphrases"])

    bad = set()
    review_path = PROJECT_ROOT / ("rq2_paraphrase_review_mock.xlsx" if args.mock else "rq2_paraphrase_review.xlsx")
    n_reviewed = 0
    if review_path.exists():
        df = pd.read_excel(review_path)
        col = [c for c in df.columns if str(c).startswith("your_judgment")]
        if col:
            for _, row in df.iterrows():
                j = row[col[0]]
                if pd.notna(j) and str(j).strip() in ("0", "0.0"):
                    bad.add((row["dataset"], str(row["id"]), int(row["paraphrase_index"])))
                if pd.notna(j) and str(j).strip() in ("0", "0.0", "1", "1.0"):
                    n_reviewed += 1

    rng = np.random.default_rng(BOOT_SEED)
    summary, mc_rows, sens_rows = [], [], []
    per_item = {}

    for dataset in DATASETS:
        for model in MODELS:
            res = collect(dataset, model, rq2_dir, judge, bad, flagged_items, para_store)
            if res is None or res["n"] == 0:
                continue
            per_item[(dataset, model)] = res
            pcr, pcr_lo, pcr_hi = boot_mean_ci(res["pcr_i"], rng)
            noise, nz_lo, nz_hi = boot_mean_ci(res["noise_i"], rng)
            exc, ex_lo, ex_hi = boot_mean_ci(res["pcr_i"] - res["noise_i"], rng)
            maj, maj_lo, maj_hi = boot_mean_ci(res["maj_i"], rng)
            summary.append({
                "dataset": dataset, "model": model, "n_questions": res["n"],
                "accuracy_original": res["acc_o"].mean(), "accuracy_paraphrased": res["acc_p"].mean(),
                "exact_consistency_original": res["cons_o"].mean(), "exact_consistency_paraphrased": res["cons_p"].mean(),
                "semantic_consistency_original": res["sem_o"].mean(), "semantic_consistency_paraphrased": res["sem_p"].mean(),
                "prediction_change_rate": pcr, "pcr_ci_lo": pcr_lo, "pcr_ci_hi": pcr_hi,
                "noise_floor": noise, "noise_ci_lo": nz_lo, "noise_ci_hi": nz_hi,
                "excess_change": exc, "excess_ci_lo": ex_lo, "excess_ci_hi": ex_hi,
                "majority_vote_change": maj, "majority_ci_lo": maj_lo, "majority_ci_hi": maj_hi,
                "exact_difference_rate": res["pcr_exact_i"].mean(),
            })
            for k in (0, 1):
                mo, mp = res["mc"][0][k], res["mc"][1][k]
                if mo:
                    s, p, n10, n01 = mcnemar(mo, mp)
                    mc_rows.append({"dataset": dataset, "model": model, "paraphrase": k, "measure": "accuracy, majority vote",
                                    "orig_only_correct": n10, "para_only_correct": n01, "statistic": s, "p_value": p})
                ro, rp = res["r0_pairs"][k]
                if ro:
                    s, p, n10, n01 = mcnemar(ro, rp)
                    mc_rows.append({"dataset": dataset, "model": model, "paraphrase": k, "measure": "accuracy, run 0",
                                    "orig_only_correct": n10, "para_only_correct": n01, "statistic": s, "p_value": p})
                if dataset == "medqa_open":
                    so, sp = res["sem_pairs"][k]
                    s_, p_, n10_, n01_ = mcnemar(so, sp)
                    mc_rows.append({"dataset": dataset, "model": model, "paraphrase": k, "measure": "semantic consistency",
                                    "orig_only_correct": n10_, "para_only_correct": n01_, "statistic": s_, "p_value": p_})
                co, cp = res["cons_pairs"][k]
                if co:
                    s, p, n10, n01 = mcnemar(co, cp)
                    mc_rows.append({"dataset": dataset, "model": model, "paraphrase": k, "measure": "exact consistency",
                                    "orig_only_correct": n10, "para_only_correct": n01, "statistic": s, "p_value": p})
            fc, fd = res["pcr_f"]; vc, vd = res["pcr_v"]
            sens_rows.append({"dataset": dataset, "model": model,
                              "pcr_all": pcr,
                              "pcr_excluding_items_with_flagged_paraphrases": fc / fd if fd else None,
                              "pcr_excluding_paraphrases_judged_changed_by_hand": vc / vd if vd else None})

    if not summary:
        print(f"No RQ2 answers found in {rq2_dir}.")
        print("Nothing to analyse yet. Run the earlier steps first, in this order:")
        print("  python -m src.experiments.rq2_paraphrasing select")
        print("  python -m src.experiments.rq2_paraphrasing generate")
        print("  python -m src.experiments.rq2_paraphrasing run")
        print("Check progress with: python -m src.experiments.rq2_paraphrasing status")
        return None

    mcdf = pd.DataFrame(mc_rows)
    if len(mcdf):
        mcdf["p_holm"] = holm(mcdf["p_value"].values)

    # model comparison: paired bootstrap over the same questions
    comp = []
    for dataset in DATASETS:
        a, b = per_item.get((dataset, "gpt4o")), per_item.get((dataset, "llama3"))
        if not a or not b:
            continue
        ia = {it["id"]: i for i, it in enumerate(a["items"])}
        ib = {it["id"]: i for i, it in enumerate(b["items"])}
        common = sorted(set(ia) & set(ib))
        if not common:
            continue
        ea = np.array([a["pcr_i"][ia[c]] - a["noise_i"][ia[c]] for c in common])
        eb = np.array([b["pcr_i"][ib[c]] - b["noise_i"][ib[c]] for c in common])
        d = ea - eb
        mean, lo, hi = boot_mean_ci(d, rng)
        comp.append({"dataset": dataset, "n_common_questions": len(common),
                     "excess_change_gpt4o": ea.mean(), "excess_change_llama3": eb.mean(),
                     "difference_gpt4o_minus_llama3": mean, "ci_lo": lo, "ci_hi": hi,
                     "interval_excludes_zero": bool(lo > 0 or hi < 0)})

    # ---- sub-question 2: are some datasets or question types more sensitive? ----
    ds_rows = []
    pairs = [("medqa_open", "medqa", "paired"), ("medqa_open", "pubmedqa", "independent"),
             ("medmcqa", "medqa", "independent"), ("pubmedqa", "medqa", "independent"),
             ("medmcqa", "pubmedqa", "independent")]
    for model in MODELS:
        for a_ds, b_ds, kind in pairs:
            ra, rb = per_item.get((a_ds, model)), per_item.get((b_ds, model))
            if not ra or not rb:
                continue
            ea, eb = _excess_i(ra), _excess_i(rb)
            if kind == "paired":
                ia = {it["id"]: i for i, it in enumerate(ra["items"])}
                ib = {it["id"]: i for i, it in enumerate(rb["items"])}
                common = sorted(set(ia) & set(ib))
                d = np.array([ea[ia[c]] - eb[ib[c]] for c in common])
                mean, lo, hi = boot_mean_ci(d, rng)
            else:
                mean, lo, hi = boot_diff_independent(ea, eb, rng)
            ds_rows.append({"model": model, "dataset_a": a_ds, "dataset_b": b_ds, "comparison": kind,
                            "excess_a": ea.mean(), "excess_b": eb.mean(), "difference_a_minus_b": mean,
                            "ci_lo": lo, "ci_hi": hi, "interval_excludes_zero": bool(lo > 0 or hi < 0)})

    # question types within a dataset: MedQA USMLE step, PubMedQA annotator-based difficulty
    def _load_groups(path, kind):
        data = _load(path, []) or []
        if kind == "step":
            return {r["id"]: r.get("meta_info") for r in data}
        return {r["id"]: ("annotator2_correct" if r.get("reasoning_required_pred") == r.get("correct_answer")
                          else "annotator2_wrong") for r in data}

    std = PROJECT_ROOT / "data" / "processed" / "standardized"
    specs = [("medqa", _load_groups(std / "rq1_medqa_1000_standardized.json", "step"), "step1", "step2&3"),
             ("medqa_open", _load_groups(std / "rq1_medqa_1000_standardized.json", "step"), "step1", "step2&3"),
             ("pubmedqa", _load_groups(std / "rq1_pubmedqa_1000_standardized.json", "difficulty"),
              "annotator2_correct", "annotator2_wrong")]
    sub_rows = []
    for dataset, groups, g1, g2 in specs:
        for model in MODELS:
            res = per_item.get((dataset, model))
            if not res:
                continue
            ex = _excess_i(res)
            ids = [it["id"] for it in res["items"]]
            a = np.array([ex[i] for i, q in enumerate(ids) if groups.get(q) == g1])
            b = np.array([ex[i] for i, q in enumerate(ids) if groups.get(q) == g2])
            if len(a) < 5 or len(b) < 5:
                continue
            ma, la, ha = boot_mean_ci(a, rng)
            mb, lb, hb = boot_mean_ci(b, rng)
            dm, dl, dh = boot_diff_independent(b, a, rng)
            sub_rows.append({"dataset": dataset, "model": model, "group_a": g1, "n_a": len(a),
                             "excess_a": ma, "a_ci_lo": la, "a_ci_hi": ha,
                             "group_b": g2, "n_b": len(b), "excess_b": mb, "b_ci_lo": lb, "b_ci_hi": hb,
                             "difference_b_minus_a": dm, "diff_ci_lo": dl, "diff_ci_hi": dh,
                             "interval_excludes_zero": bool(dl > 0 or dh < 0)})

    notes = pd.DataFrame({"note": [
        "Prediction change rate compares run i of a paraphrase with run i of the original (same seed).",
        "Noise floor compares two original runs on the same unchanged question; excess change = PCR minus noise floor.",
        "Open-ended answers count as changed only if not identical and similarity < 0.64 (unless --exact-only was used).",
        "Intervals are 95% bootstrap intervals resampling questions (1,000 resamples, seed 42).",
        "McNemar tests pair each question's original result with its result on paraphrase 0 and paraphrase 1; Holm correction is across all rows.",
        f"Paraphrases judged changed by hand excluded in the last sensitivity column: {len(bad)} (of {n_reviewed} judged).",
        "Dataset_Comparison: difference in excess change between datasets for the same model. MedQA-open against MedQA uses the same questions (paired bootstrap); the other pairs use different questions (independent bootstraps). Intervals are not corrected for multiple comparisons.",
        "Subgroups: excess change by MedQA USMLE step and by PubMedQA annotator-based difficulty, with the interval for the difference (group b minus group a).",
        "Mode: " + ("exact-only (no embedding model)" if args.exact_only else "full (embedding model for open-ended)") + (", MOCK data" if args.mock else ""),
    ]})
    out = PROJECT_ROOT / ("rq2_results_mock.xlsx" if args.mock else "rq2_results.xlsx")
    with pd.ExcelWriter(out) as w:
        pd.DataFrame(summary).to_excel(w, sheet_name="Summary", index=False)
        mcdf.to_excel(w, sheet_name="McNemar", index=False)
        pd.DataFrame(comp).to_excel(w, sheet_name="Model_Comparison", index=False)
        pd.DataFrame(sens_rows).to_excel(w, sheet_name="Sensitivity", index=False)
        pd.DataFrame(ds_rows).to_excel(w, sheet_name="Dataset_Comparison", index=False)
        pd.DataFrame(sub_rows).to_excel(w, sheet_name="Subgroups", index=False)
        notes.to_excel(w, sheet_name="Notes", index=False)
    print(f"Wrote {out}")
    return pd.DataFrame(summary), mcdf, pd.DataFrame(comp)


def main():
    parser = argparse.ArgumentParser(description="RQ2 analysis")
    parser.add_argument("--exact-only", action="store_true", help="skip the embedding model")
    parser.add_argument("--mock", action="store_true", help="read results/rq2_mock instead of results/rq2")
    args = parser.parse_args()
    result = build(args)
    if result is None:
        return
    summary, mc, comp = result
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary[["dataset", "model", "n_questions", "prediction_change_rate", "noise_floor",
                       "excess_change", "majority_vote_change"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
