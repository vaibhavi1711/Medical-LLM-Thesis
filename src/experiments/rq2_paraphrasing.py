"""
RQ2 (robustness to input variation): paraphrase the questions, then re-query
both models on the paraphrases with the same protocol as RQ1.

Design (Section 7 of the proposal; Chapter 3 of Thesis.docx):
  - A fixed, seeded subset of N_PER_DATASET items per dataset is drawn from the
    1,000 items used in RQ1, so the "original" condition is the matching subset
    of the RQ1 baseline predictions (no new calls for it).
  - Each question is paraphrased N_PARAPHRASES times by ONE designated model,
    once, and the same paraphrases are shown to both models. Only the question
    text is paraphrased: answer options (MedMCQA, MedQA) and the abstract
    (PubMedQA) are left untouched, so a changed answer cannot come from
    reordered options or altered evidence.
  - MedQA and MedQA-open contain the same question text, so they share one set
    of paraphrases.
  - Both models are queried on each paraphrase for N_RUNS runs, with the same
    seeds as RQ1 (101, 202, 303), so run i of a paraphrase pairs with run i of
    the original.

Steps (each can be re-run; finished work is skipped):
  python -m src.experiments.rq2_paraphrasing select
  python -m src.experiments.rq2_paraphrasing generate [--limit N]
  python -m src.experiments.rq2_paraphrasing recheck         (re-applies the automatic checks, no API calls)
  python -m src.experiments.rq2_paraphrasing review          (writes a sheet to hand-check)
  python -m src.experiments.rq2_paraphrasing run [--limit N] [--models gpt4o llama3]
  python -m src.experiments.rq2_paraphrasing status

Add --mock to any step to test the whole flow without API calls; mock output
goes to results/rq2_mock/ and never touches real results.

Output: results/rq2/subset_ids.json, results/rq2/paraphrases.json,
        results/rq2/<dataset>__<model>.json
"""

import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.helpers import (
    build_paraphrase_prompt,
    build_prompt,
    normalize_text,
    parse_answer,
)


# ============================================================
# Configuration
# ============================================================

RQ2_SEED = 42
N_PER_DATASET = 200
N_PARAPHRASES = 2
N_RUNS = 3

# Same seeds as RQ1 (rq1_dataset_structure.RUN_SEEDS), so run i of a
# paraphrase pairs with run i of the original question. Defined here, not
# imported, so this file can be used (and tested with --mock) without the
# API client libraries installed.
RUN_SEEDS = [101, 202, 303]

# Paraphrase generator: one fixed model for everything (see module docstring).
PARAPHRASE_MODEL = "gpt4o"
PARAPHRASE_TEMPERATURE = 0.7
PARAPHRASE_BASE_SEEDS = [11, 22]  # one per paraphrase index
PARAPHRASE_MAX_TOKENS = 900       # MedQA vignettes are long; RQ1's 300 would cut them off
MAX_ATTEMPTS = 3                  # regenerations before a paraphrase is kept but flagged

PARAPHRASE_SYSTEM_PROMPT = (
    "You are a careful medical editor. You rewrite questions without changing "
    "their meaning, their clinical facts or their numbers."
)

STANDARDIZED = PROJECT_ROOT / "data" / "processed" / "standardized"
SOURCE_FILES = {
    "medmcqa": STANDARDIZED / "rq1_medmcqa_1000_standardized.json",
    "medqa": STANDARDIZED / "rq1_medqa_1000_standardized.json",
    "medqa_open": PROJECT_ROOT / "data" / "processed" / "rq1_medqa_open_1000.json",
    "pubmedqa": STANDARDIZED / "rq1_pubmedqa_1000_standardized.json",
}

# Datasets that are queried, and which dataset's paraphrases each one uses.
DATASETS = ["medmcqa", "medqa", "medqa_open", "pubmedqa"]
PARAPHRASE_SOURCE = {
    "medmcqa": "medmcqa",
    "medqa": "medqa",
    "medqa_open": "medqa",  # identical question text, so shared
    "pubmedqa": "pubmedqa",
}
PARAPHRASED_DATASETS = ["medmcqa", "medqa", "pubmedqa"]

MODELS = ["gpt4o", "llama3"]
DEFAULT_MAX_WORKERS = 8


def results_dir(mock):
    return PROJECT_ROOT / "results" / ("rq2_mock" if mock else "rq2")


# ============================================================
# I/O helpers
# ============================================================

def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)  # a crash mid-write cannot leave a half-written file


def load_source(dataset_key):
    return load_json(SOURCE_FILES[dataset_key])


def get_generate_fn(model_key, mock):
    """Model call functions are imported lazily so --mock needs no API client."""

    if mock:
        return _mock_generate

    if model_key == "gpt4o":
        from src.models import gpt4o
        return gpt4o.generate

    if model_key == "llama3":
        from src.models import llama3
        return llama3.generate

    raise ValueError(f"Unknown model key: {model_key!r}")


def _mock_generate(prompt, system_prompt=None, temperature=0.7, seed=None, max_tokens=300):
    """Deterministic fake model for testing the flow without API calls."""

    rng = random.Random(f"{seed}-{prompt}")

    if prompt.startswith("Paraphrase the following medical question"):
        original = prompt.split("Original question:\n", 1)[1].split("\n\nRespond with only", 1)[0]
        openers = ["Regarding this case: ", "Consider the following. ", "In this scenario, "]
        # same facts and numbers, different surface form; the opener depends on the seed
        # so the two paraphrases of one question differ from each other
        return "Restated: " + openers[(seed or 0) % len(openers)] + original

    if "Options:" in prompt:
        return f"Answer: {rng.choice('ABCD')}\nReasoning: mock"

    if "exactly one of: yes, no, maybe" in prompt:
        return f"Answer: {rng.choice(['yes', 'no', 'maybe'])}\nReasoning: mock"

    return f"Answer: mock answer {rng.randint(1, 3)}\nReasoning: mock"


# ============================================================
# Step 1: select the subset
# ============================================================

def select_subset(mock=False):
    """
    N_PER_DATASET ids per source dataset, drawn with a seeded generator from
    the RQ1 pool. medqa_open reuses the medqa ids.
    """

    out = {}

    for dataset_key in PARAPHRASED_DATASETS:
        ids = [r["id"] for r in load_source(dataset_key)]
        rng = random.Random(f"{RQ2_SEED}-{dataset_key}")
        out[dataset_key] = rng.sample(ids, N_PER_DATASET)

    out["medqa_open"] = list(out["medqa"])

    path = results_dir(mock) / "subset_ids.json"
    save_json(path, out)

    print(f"Wrote {path}")
    for k, v in out.items():
        print(f"  {k}: {len(v)} ids")

    n_items = sum(len(out[d]) for d in DATASETS)
    print(f"\nPlanned calls: {len(PARAPHRASED_DATASETS) * N_PER_DATASET * N_PARAPHRASES} paraphrase-generation calls, "
          f"{n_items * N_PARAPHRASES * N_RUNS * len(MODELS)} model calls "
          f"({n_items} items x {N_PARAPHRASES} paraphrases x {N_RUNS} runs x {len(MODELS)} models).")


def load_subset(mock=False):
    subset = load_json(results_dir(mock) / "subset_ids.json")
    if subset is None:
        raise SystemExit("No subset yet. Run: python -m src.experiments.rq2_paraphrasing select")
    return subset


# ============================================================
# Step 2: generate and check paraphrases
# ============================================================

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_LABEL_RE = re.compile(r"^\s*(?:paraphrased question|paraphrase|restated|rewritten question)\s*[:\-]\s*", re.IGNORECASE)


def clean_paraphrase(text):
    """Strip a leading label, wrapping quotes and surrounding whitespace."""

    if text is None:
        return ""

    text = text.strip()
    text = _LABEL_RE.sub("", text)
    text = text.strip().strip('"').strip("“”").strip()

    return text


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
# Standalone numbers only: digits glued to a letter before them (pO2, pCO2, CYP2D6) are
# part of a name or a scanning typo, not a quantity.
_STANDALONE_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?")


_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
    "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
}
_ONE_UNIT_RE = re.compile(r"\b(?:a|an)\s+(?:year|month|week|day|hour|minute)s?\b|\b(?:year|month|week|day)-?long\b", re.I)
_ATYPO_RE = re.compile(r"(?<![A-Za-z0-9])[Aa](\d+)(?![A-Za-z0-9])")        # scanning typo "A6 month old" for "A 6 month old"
_GP_RE = re.compile(r"\bG(\d+)P(\d+)\b")                                      # "G4P0" for "gravida 4, para 0"


def _numbers(text):
    """Standalone numbers written as digits ('3rd' counts as 3; 'A6' and 'G4P0' are read as the numbers they stand for)."""
    found = {m.replace(",", ".").rstrip(".") for m in _STANDALONE_NUMBER_RE.findall(text)}
    found |= set(_ATYPO_RE.findall(text))
    for g, p in _GP_RE.findall(text):
        found |= {g, p}
    return found


def _number_words(text):
    """Numbers written as words, as digit strings: 'one pack', 'third', and 'a year' / 'year-long' (= 1)."""
    words = re.findall(r"[A-Za-z]+", text.lower())
    out = {str(_NUMBER_WORDS[w]) for w in words if w in _NUMBER_WORDS}
    out |= {str(_ORDINAL_WORDS[w]) for w in words if w in _ORDINAL_WORDS}
    if _ONE_UNIT_RE.search(text):
        out.add("1")
    return out


_WH_WORDS = ("how", "what", "which", "why", "when", "where", "who", "whom", "whose")


def _first_word(text):
    words = re.findall(r"[A-Za-z]+", text)
    return words[0].lower() if words else ""


def check_paraphrase(original, paraphrase, other_paraphrases, qtype=None):
    """
    Automatic sanity checks. Returns a list of issue strings (empty = passes).
    These catch obvious failures; they do not replace reading a sample by hand
    (see the `review` step).
    """

    issues = []

    if not paraphrase:
        return ["empty"]

    if normalize_text(paraphrase) == normalize_text(original):
        issues.append("identical to original")

    for other in other_paraphrases:
        if other and normalize_text(paraphrase) == normalize_text(other):
            issues.append("identical to the other paraphrase")

    # Every number in the question (ages, lab values, doses) must survive, as digits or as a
    # number word ("1 pack" -> "one pack"), and no new standalone number may appear.
    o_digits, p_digits = _numbers(original), _numbers(paraphrase)
    if not o_digits <= (p_digits | _number_words(paraphrase)) or not p_digits <= (o_digits | _number_words(original)):
        issues.append("numbers differ")

    # Too short means content was dropped (the whole abstract or data table of a long question,
    # for example). Too long only matters for full-length questions: a four-word stem such as
    # "Retromolar pad:" cannot become a complete question without growing.
    ratio = len(paraphrase) / max(1, len(original))
    if ratio < 0.5 or (ratio > 1.8 and len(original) >= 60):
        issues.append(f"length ratio {ratio:.2f}")

    # A paraphrase must still be a question or statement, not an answer.
    lowered = paraphrase.lower()
    if lowered.startswith(("answer:", "i cannot", "i can't", "sorry", "as an ai")):
        issues.append("looks like a refusal or an answer")

    # A yes/no question must stay a yes/no question: "Do X impact Y?" must not become
    # "How do X influence Y?", because the model is then asked something it cannot answer
    # with yes, no or maybe and the answer format changes along with the wording.
    if qtype == "yes_no_maybe" and _first_word(original) not in _WH_WORDS and _first_word(paraphrase) in _WH_WORDS:
        issues.append("yes/no question turned into an open question")

    return issues


def is_blocking(issues):
    """
    Issues serious enough that the paraphrase is not sent to the models: nothing generated,
    a copy of the original, a refusal, a yes/no question turned into an open one, or content
    dropped (paraphrase under half the original's length). The other flags ('numbers differ',
    'length ratio' above 1.8, duplicate of the other paraphrase) are often harmless rewrites and
    are left for the hand check and the sensitivity analysis.
    """
    for i in issues:
        if i.startswith(("empty", "API error", "not generated", "identical to original",
                         "looks like a refusal", "yes/no question turned")):
            return True
        if i.startswith("length ratio"):
            try:
                if float(i.split()[-1]) < 0.5:
                    return True
            except ValueError:
                pass
    return False


def recheck_paraphrases(mock=False):
    """Re-apply the automatic checks to the saved paraphrases (no API calls)."""
    path = results_dir(mock) / "paraphrases.json"
    store = load_json(path)
    if not store:
        raise SystemExit("No paraphrases yet. Run the generate step first.")

    changed = total = flagged = blocking = 0
    for dataset_key, items in store.items():
        qtype = "yes_no_maybe" if dataset_key == "pubmedqa" else None
        for entry in items.values():
            for p in entry["paraphrases"]:
                others = [q["question"] for q in entry["paraphrases"] if q is not p]
                new = check_paraphrase(entry["original"], p["question"], others, qtype)
                if new != p["issues"]:
                    changed += 1
                    p["issues"] = new
                total += 1
                flagged += bool(new)
                blocking += is_blocking(new)
    save_json(path, store)
    print(f"Re-checked {total} paraphrases: {changed} flag(s) changed, {flagged} flagged, "
          f"{blocking} unusable (will not be sent to the models).")


def _paraphrase_one(generate_fn, original, paraphrase_index, other_paraphrases, qtype=None):
    """Generate one paraphrase, retrying with a new seed if the checks fail."""

    prompt = build_paraphrase_prompt(original)
    if qtype == "yes_no_maybe":
        prompt += ("\n\nAdditional requirement: the original is a yes/no question. The paraphrase must also be a "
                   "question that can be answered with yes, no or maybe; do not turn it into a 'how' or 'what' question.")
    if other_paraphrases:
        # Short questions leave little room, and a second paraphrase often comes out identical to
        # the first. Telling the model about the earlier one keeps the two genuinely different.
        prompt += ("\n\nAdditional requirement: the wording and sentence structure must also differ clearly "
                   "from this earlier paraphrase of the same question, while keeping every fact and number:\n"
                   + other_paraphrases[-1])
    last_text, last_issues, attempts = "", ["not generated"], 0

    for attempt in range(MAX_ATTEMPTS):
        attempts = attempt + 1
        seed = PARAPHRASE_BASE_SEEDS[paraphrase_index] + 1000 * attempt

        try:
            raw = generate_fn(
                prompt,
                system_prompt=PARAPHRASE_SYSTEM_PROMPT,
                temperature=PARAPHRASE_TEMPERATURE,
                seed=seed,
                max_tokens=PARAPHRASE_MAX_TOKENS,
            )
        except Exception as e:  # the model file already retried; record and move on
            last_text, last_issues = "", [f"API error: {e}"]
            print(f"  API error (attempt {attempts}): {str(e)[:200]}")
            continue

        text = clean_paraphrase(raw)
        issues = check_paraphrase(original, text, other_paraphrases, qtype)
        last_text, last_issues = text, issues

        if not issues:
            break

    return {
        "paraphrase_index": paraphrase_index,
        "question": last_text,
        "attempts": attempts,
        "issues": last_issues,
    }


def _paraphrase_item(generate_fn, record):
    original = record["question"]
    made = []

    for p in range(N_PARAPHRASES):
        made.append(_paraphrase_one(generate_fn, original, p, [m["question"] for m in made],
                                    record.get("question_type")))

    return record["id"], {"original": original, "paraphrases": made}


def generate_paraphrases(limit=None, mock=False, max_workers=DEFAULT_MAX_WORKERS, save_every=25):
    subset = load_subset(mock)
    path = results_dir(mock) / "paraphrases.json"
    store = load_json(path, default={})
    generate_fn = get_generate_fn(PARAPHRASE_MODEL, mock)

    for dataset_key in PARAPHRASED_DATASETS:
        by_id = {r["id"]: r for r in load_source(dataset_key)}
        ids = subset[dataset_key][:limit] if limit else subset[dataset_key]
        done = store.setdefault(dataset_key, {})
        todo = [by_id[i] for i in ids if i not in done]

        if not todo:
            print(f"paraphrases {dataset_key}: nothing to do ({len(done)} already done)")
            continue

        lock = threading.Lock()
        since_save = 0

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_paraphrase_item, generate_fn, r) for r in todo]

            for fut in as_completed(futures):
                item_id, entry = fut.result()

                with lock:
                    done[item_id] = entry
                    since_save += 1

                    if since_save >= save_every:
                        save_json(path, store)  # silent checkpoint
                        since_save = 0

        save_json(path, store)
        flagged_here = sum(1 for i in ids if i in done for p in done[i]["paraphrases"] if p["issues"])
        print(f"paraphrases {dataset_key}: done ({len(todo)} new questions, {flagged_here} paraphrases flagged)")

    flagged = sum(1 for d in store.values() for e in d.values() for p in e["paraphrases"] if p["issues"])
    total = sum(len(e["paraphrases"]) for d in store.values() for e in d.values())
    print(f"\nParaphrases saved to {path}: {total} total, {flagged} still flagged after {MAX_ATTEMPTS} attempts.")


# ============================================================
# Step 3: review sheet for the hand check
# ============================================================

def format_review_sheet(path):
    """Make the sheet readable: wide wrapped text columns, top-aligned cells, frozen header."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font

    wb = load_workbook(path)
    ws = wb.active
    widths = {"dataset": 11, "id": 16, "paraphrase_index": 11, "original": 70, "paraphrase": 70,
              "automatic_issues": 22, "notes (optional)": 30}
    for cell in ws[1]:
        name = str(cell.value)
        ws.column_dimensions[cell.column_letter].width = widths.get(name, 24 if name.startswith("your_judgment") else 15)
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    wb.save(path)


def write_review_sheet(n_per_dataset=15, mock=False):
    """
    A random sample of paraphrases, plus every flagged one, for a human to
    read and mark 1 (same meaning, same facts) or 0 (meaning changed).
    """

    import pandas as pd

    store = load_json(results_dir(mock) / "paraphrases.json")
    if not store:
        raise SystemExit("No paraphrases yet. Run the generate step first.")

    rng = random.Random(RQ2_SEED)
    rows = []

    for dataset_key, items in store.items():
        flat = [(i, p) for i, e in items.items() for p in e["paraphrases"]]
        flagged = [(i, p) for i, p in flat if p["issues"]]
        clean = [(i, p) for i, p in flat if not p["issues"]]
        picked = flagged + rng.sample(clean, min(n_per_dataset, len(clean)))

        for item_id, p in picked:
            rows.append({
                "dataset": dataset_key,
                "id": item_id,
                "paraphrase_index": p["paraphrase_index"],
                "original": items[item_id]["original"],
                "paraphrase": p["question"],
                "automatic_issues": "; ".join(p["issues"]),
                "your_judgment (1=same meaning and facts, 0=changed, blank=unsure)": "",
                "notes (optional)": "",
            })

    out = PROJECT_ROOT / ("rq2_paraphrase_review_mock.xlsx" if mock else "rq2_paraphrase_review.xlsx")
    pd.DataFrame(rows).to_excel(out, index=False)
    format_review_sheet(out)
    print(f"Wrote {out} ({len(rows)} rows). Fill in the judgment column by hand.")


# ============================================================
# Step 4: query the models on the paraphrases
# ============================================================

def output_path(dataset_key, model_key, mock):
    return results_dir(mock) / f"{dataset_key}__{model_key}.json"


def _call_one(generate_fn, record, paraphrase_text, run_index):
    """One API call on a paraphrased question; parsed against the ORIGINAL record."""

    shown = dict(record)
    shown["question"] = paraphrase_text
    prompt = build_prompt(shown)
    seed = RUN_SEEDS[run_index]

    try:
        raw = generate_fn(prompt, seed=seed)
        prediction = parse_answer(raw, record)
    except Exception as e:
        raw, prediction = None, None
        print(f"  id={record['id']} run={run_index} ERROR: {e}")

    return record["id"], run_index, seed, raw, prediction


def run_dataset_model(dataset_key, model_key, limit=None, mock=False,
                      max_workers=DEFAULT_MAX_WORKERS, save_every=50):
    subset = load_subset(mock)
    paraphrases = load_json(results_dir(mock) / "paraphrases.json")
    if not paraphrases:
        raise SystemExit("No paraphrases yet. Run the generate step first.")

    source = PARAPHRASE_SOURCE[dataset_key]
    para_by_id = paraphrases.get(source, {})
    by_id = {r["id"]: r for r in load_source(dataset_key)}

    ids = subset[dataset_key][:limit] if limit else subset[dataset_key]
    ids = [i for i in ids if i in para_by_id]  # only items whose paraphrases exist

    path = output_path(dataset_key, model_key, mock)
    existing = {e["id"]: e for e in (load_json(path, default=[]))}
    generate_fn = get_generate_fn(model_key, mock)

    results = {}
    pending = []
    skipped = 0

    for item_id in ids:
        record = by_id[item_id]
        entry = existing.get(item_id) or {
            "id": item_id,
            "dataset": record.get("dataset"),
            "question_type": record.get("question_type"),
            "correct_answer": record.get("correct_answer"),
            "correct_answer_idx": record.get("correct_answer_idx"),
            "paraphrases": [],
        }
        results[item_id] = entry

        by_index = {p["paraphrase_index"]: p for p in entry["paraphrases"]}

        for p in para_by_id[item_id]["paraphrases"]:
            if is_blocking(p["issues"]) or (p["paraphrase_index"] > 0 and "identical to the other paraphrase" in p["issues"]):
                skipped += 1
                continue
            slot = by_index.get(p["paraphrase_index"])
            if slot is None:
                slot = {"paraphrase_index": p["paraphrase_index"], "question": p["question"], "runs": []}
                entry["paraphrases"].append(slot)

            for run_index in range(len(slot["runs"]), N_RUNS):
                pending.append((record, slot, run_index))

    if not pending:
        save_json(path, list(results.values()))
        print(f"{dataset_key} x {model_key}: nothing to do ({len(results)} questions already complete"
              f"{f', {skipped} unusable paraphrases skipped' if skipped else ''})")
        return

    lock = threading.Lock()
    since_save = 0

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_call_one, generate_fn, record, slot["question"], run_index): slot
                   for record, slot, run_index in pending}

        for fut in as_completed(futures):
            _, run_index, seed, raw, prediction = fut.result()
            slot = futures[fut]

            with lock:
                slot["runs"].append({
                    "run_index": run_index,
                    "seed": seed,
                    "raw_response": raw,
                    "prediction": prediction,
                })
                since_save += 1

                if since_save >= save_every:
                    save_json(path, list(results.values()))  # silent checkpoint
                    since_save = 0

    for entry in results.values():
        for slot in entry["paraphrases"]:
            slot["runs"].sort(key=lambda r: r["run_index"])
        entry["paraphrases"].sort(key=lambda s: s["paraphrase_index"])

    save_json(path, list(results.values()))
    unusable = sum(1 for e in results.values() for sl in e["paraphrases"] for r in sl["runs"] if r["prediction"] is None)
    print(f"{dataset_key} x {model_key}: done ({len(pending)} calls, {unusable} without a usable answer"
          f"{f', {skipped} unusable paraphrases skipped' if skipped else ''})")


# ============================================================
# Status
# ============================================================

def print_status(mock=False):
    base = results_dir(mock)
    subset = load_json(base / "subset_ids.json")
    paraphrases = load_json(base / "paraphrases.json")

    print(f"Folder: {base}")
    print(f"Subset selected: {'yes' if subset else 'no'}")

    if paraphrases:
        for d, items in paraphrases.items():
            total = sum(len(e["paraphrases"]) for e in items.values())
            flagged = sum(1 for e in items.values() for p in e["paraphrases"] if p["issues"])
            print(f"  paraphrases {d}: {len(items)} items, {total} paraphrases, {flagged} flagged")
    else:
        print("Paraphrases: none yet")

    for d in DATASETS:
        for m in MODELS:
            data = load_json(output_path(d, m, mock), default=None)
            if data is None:
                print(f"  {d} x {m}: not run")
                continue
            calls = sum(len(s["runs"]) for e in data for s in e["paraphrases"])
            print(f"  {d} x {m}: {len(data)} items, {calls} calls saved")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RQ2: paraphrase robustness pipeline")
    parser.add_argument("step", choices=["select", "generate", "recheck", "review", "run", "status"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N selected items per dataset (for a pilot).")
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument("--mock", action="store_true",
                        help="Fake model outputs, written to results/rq2_mock/. No API calls.")
    args = parser.parse_args()

    start = time.time()

    if args.step == "select":
        select_subset(mock=args.mock)

    elif args.step == "generate":
        generate_paraphrases(limit=args.limit, mock=args.mock, max_workers=args.max_workers)

    elif args.step == "recheck":
        recheck_paraphrases(mock=args.mock)

    elif args.step == "review":
        write_review_sheet(mock=args.mock)

    elif args.step == "run":
        for dataset_key in args.datasets:
            for model_key in args.models:
                run_dataset_model(dataset_key, model_key, limit=args.limit,
                                  mock=args.mock, max_workers=args.max_workers)

    elif args.step == "status":
        print_status(mock=args.mock)

    print(f"\nFinished in {(time.time() - start) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
