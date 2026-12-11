from functools import lru_cache
from itertools import combinations

import numpy as np
from sklearn.metrics import f1_score

from src.utils.helpers import normalize_text


# ============================================================
# Accuracy / F1
# ============================================================

def accuracy(predictions, golds):
    """
    predictions, golds: parallel lists of labels (letters, yes/no/maybe,
    or normalized open-ended strings). None predictions count as wrong.
    """

    if len(predictions) != len(golds):
        raise ValueError("predictions and golds must be the same length.")

    if not predictions:
        return 0.0

    correct = sum(
        1
        for pred, gold in zip(predictions, golds)
        if pred is not None and normalize_text(pred) == normalize_text(gold)
    )

    return correct / len(predictions)


def f1_macro(predictions, golds):
    """
    Macro-averaged F1 over normalized labels. Used for mapped
    open-ended outputs and for yes/no/maybe, where class imbalance
    makes accuracy alone insufficient.
    """

    if len(predictions) != len(golds):
        raise ValueError("predictions and golds must be the same length.")

    norm_preds = [normalize_text(p) if p is not None else "__none__" for p in predictions]
    norm_golds = [normalize_text(g) for g in golds]

    return f1_score(norm_golds, norm_preds, average="macro", zero_division=0)


# ============================================================
# Exact consistency
# ============================================================

def exact_consistency_per_question(runs):
    """
    runs: list of predictions for ONE question, one per run
    (e.g. [pred_run1, pred_run2, pred_run3]).

    Returns True if all non-None runs are identical after normalization.
    A question with fewer than 2 valid runs is treated as consistent
    (nothing to disagree with).
    """

    normalized = [normalize_text(r) for r in runs if r is not None]

    if len(normalized) < 2:
        return True

    return len(set(normalized)) == 1


def exact_consistency_rate(all_questions_runs):
    """
    all_questions_runs: list of per-question run lists, i.e.
    [[q1_run1, q1_run2, q1_run3], [q2_run1, q2_run2, q2_run3], ...]

    Returns the fraction of questions with fully consistent predictions
    across runs.
    """

    if not all_questions_runs:
        return 0.0

    flags = [exact_consistency_per_question(runs) for runs in all_questions_runs]

    return sum(flags) / len(flags)


# ============================================================
# Semantic consistency
# ============================================================

@lru_cache(maxsize=1)
def _get_embedder():
    """
    Lazily loaded so importing this module doesn't force a model
    download / GPU init unless semantic consistency is actually used.
    """

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def semantic_similarity(text_a, text_b):
    """
    Cosine similarity between two answer strings using sentence
    embeddings. Intended for open-ended answers where exact string
    match is too strict (e.g. "heart attack" vs "myocardial infarction").
    """

    if text_a is None or text_b is None:
        return 0.0

    if normalize_text(text_a) == normalize_text(text_b):
        return 1.0

    embedder = _get_embedder()

    embeddings = embedder.encode([text_a, text_b])

    a, b = embeddings[0], embeddings[1]

    denom = np.linalg.norm(a) * np.linalg.norm(b)

    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


def semantic_consistency_per_question(runs, question_type, threshold=0.64):
    """
    Same shape as exact_consistency_per_question, but predictions count
    as consistent if every pair of (non-None) runs has cosine similarity
    >= threshold.

    Only open_ended predictions are compared by embedding. For
    multiple_choice and yes_no_maybe the answer is a single label (a
    letter, or yes/no/maybe), and embedding similarity is meaningless
    there: all-MiniLM-L6-v2 scores "A" vs "B" at 0.64, "B" vs "D" at 0.68
    and "yes" vs "no" at 0.73 - all >= the 0.64 threshold - so different
    labels would wrongly count as "the same meaning". For those types
    this falls back to exact consistency.

    Threshold calibrated against a 50-sample manual validation set
    (Section 5.4/6.2; see calibration_pairs.xlsx and
    src/utils/calibrate_threshold.py) - 0.64 gave 87.0% agreement with
    human judgment (46 labeled pairs, 2 false positives, 4 false
    negatives). The general-purpose sentence embedding used here
    (all-MiniLM-L6-v2) has known blind spots on medical terminology that
    requires domain knowledge to connect (e.g. a drug to its class), and
    can over-score short list-style answers that share surface tokens
    without asserting the same fact - see the misclassified examples
    logged by calibrate_threshold.py.
    """

    if question_type != "open_ended":
        return exact_consistency_per_question(runs)

    valid = [r for r in runs if r is not None]

    if len(valid) < 2:
        return True

    for a, b in combinations(valid, 2):
        if semantic_similarity(a, b) < threshold:
            return False

    return True


def semantic_consistency_rate(all_questions_runs, question_type, threshold=0.64):
    if not all_questions_runs:
        return 0.0

    flags = [
        semantic_consistency_per_question(runs, question_type, threshold=threshold)
        for runs in all_questions_runs
    ]

    return sum(flags) / len(flags)


# ============================================================
# Correctness scoring (dispatches by question_type)
# ============================================================

def is_correct(prediction, gold, question_type, threshold=0.64):
    """
    Correctness check for a single prediction.

    multiple_choice / yes_no_maybe: exact match on the normalized
    label. The answer space is constrained (a letter, or yes/no/maybe),
    so exact match is the right check - semantic similarity doesn't
    apply to single tokens like that.

    open_ended: exact match OR semantic similarity >= threshold. Free-
    text answers can be clinically correct while worded differently
    (e.g. "myocardial infarction" vs "heart attack"), so a plain string
    comparison would undercount correct answers. This is the hybrid
    evaluation approach described in Section 5.4; threshold calibrated
    against a 50-sample manual validation set (see
    src/utils/calibrate_threshold.py) at 87.0% agreement with human
    judgment.
    """

    if prediction is None:
        return False

    if normalize_text(prediction) == normalize_text(gold):
        return True

    if question_type == "open_ended":
        return semantic_similarity(prediction, gold) >= threshold

    return False


def accuracy_by_type(predictions, golds, question_types, threshold=0.64):
    """
    Like accuracy(), but uses is_correct() so open-ended predictions
    are scored with semantic matching instead of requiring an exact
    string match.
    """

    if not (len(predictions) == len(golds) == len(question_types)):
        raise ValueError("predictions, golds, and question_types must be the same length.")

    if not predictions:
        return 0.0

    correct = sum(
        1
        for pred, gold, qtype in zip(predictions, golds, question_types)
        if is_correct(pred, gold, qtype, threshold=threshold)
    )

    return correct / len(predictions)


# ============================================================
# RQ2: robustness / prediction change rate
# ============================================================

def prediction_change_rate(original_predictions, paraphrase_predictions):
    """
    Fraction of questions where the prediction on the paraphrased input
    differs (after normalization) from the prediction on the original
    input. original_predictions and paraphrase_predictions must be
    parallel lists over the same questions.
    """

    if len(original_predictions) != len(paraphrase_predictions):
        raise ValueError("original_predictions and paraphrase_predictions must be the same length.")

    if not original_predictions:
        return 0.0

    changed = sum(
        1
        for orig, para in zip(original_predictions, paraphrase_predictions)
        if normalize_text(orig) != normalize_text(para)
    )

    return changed / len(original_predictions)


# ============================================================
# RQ3: label noise
# ============================================================

def performance_degradation(clean_accuracy, noisy_accuracy):
    """Relative accuracy drop (%) when scored against noisy labels."""

    if clean_accuracy == 0:
        return 0.0

    return (clean_accuracy - noisy_accuracy) / clean_accuracy * 100


def consistency_drop(clean_consistency, perturbed_consistency):
    """Same idea as performance_degradation, for a consistency metric."""

    if clean_consistency == 0:
        return 0.0

    return (clean_consistency - perturbed_consistency) / clean_consistency * 100


# ============================================================
# Statistical analysis (Section 4.9)
# ============================================================

def mean_std(values):
    values = np.asarray(values, dtype=float)

    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def bootstrap_ci(values, statistic=np.mean, n_boot=1000, ci=0.95, seed=42):
    """
    Bootstrap confidence interval for a statistic (default: mean) over
    `values`. Returns (point_estimate, lower_bound, upper_bound).
    """

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return 0.0, 0.0, 0.0

    rng = np.random.default_rng(seed)

    boot_stats = np.array([
        statistic(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_boot)
    ])

    alpha = (1 - ci) / 2

    lower = float(np.quantile(boot_stats, alpha))
    upper = float(np.quantile(boot_stats, 1 - alpha))

    return float(statistic(values)), lower, upper


def mcnemar_test(outcomes_a, outcomes_b, correction=True):
    """
    McNemar's test for a paired binary comparison - e.g. the same items
    scored correct/incorrect (or consistent/inconsistent) under two
    different conditions (clean vs. paraphrased, medqa vs. medqa_open).

    outcomes_a, outcomes_b: parallel lists/arrays of booleans (or 0/1),
    one pair per item, aligned by position (align by item id before
    calling this - it has no way to check that itself).

    Uses the exact binomial form when the number of discordant pairs
    (items where the two conditions disagree) is small (<25, the usual
    rule of thumb), since the chi-square approximation is unreliable
    there; otherwise uses the chi-square form with continuity correction.

    Returns (statistic, p_value).
    """

    from statsmodels.stats.contingency_tables import mcnemar as _mcnemar

    a = np.asarray(outcomes_a, dtype=bool)
    b = np.asarray(outcomes_b, dtype=bool)

    if len(a) != len(b):
        raise ValueError("outcomes_a and outcomes_b must be the same length (paired by item).")

    table = np.array([
        [np.sum(a & b), np.sum(a & ~b)],
        [np.sum(~a & b), np.sum(~a & ~b)],
    ])

    discordant = table[0, 1] + table[1, 0]
    exact = discordant < 25

    result = _mcnemar(table, exact=exact, correction=correction)

    return float(result.statistic), float(result.pvalue)


def two_proportion_test(outcomes_a, outcomes_b):
    """
    Chi-square test (with continuity correction) comparing the share of
    True outcomes in two INDEPENDENT groups - e.g. accuracy on
    reasoning-required vs. reasoning-free questions, which are different
    questions, so McNemar's paired test does not apply.

    Returns (statistic, p_value).
    """

    from scipy.stats import chi2_contingency

    a = np.asarray(outcomes_a, dtype=bool)
    b = np.asarray(outcomes_b, dtype=bool)

    table = np.array([
        [np.sum(a), np.sum(~a)],
        [np.sum(b), np.sum(~b)],
    ])

    stat, p, _, _ = chi2_contingency(table, correction=True)

    return float(stat), float(p)


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values, returned in the input order."""

    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    m = len(p)

    adjusted = np.empty(m)
    running_max = 0.0

    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running_max)

    return adjusted.tolist()
