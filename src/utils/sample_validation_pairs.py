"""
Draws a fresh random sample of open-ended (prediction, gold_answer) pairs to
check how well the automatic open-ended scoring (exact match OR cosine
similarity >= THRESHOLD) agrees with a human reader.

Differences from sample_calibration_pairs.py:
  - excludes every (id, model) pair already judged in calibration_pairs.xlsx,
    because the threshold was tuned on those and they can't validate it;
  - samples only pairs that are NOT an exact match, since exact matches are
    always scored correct and only the non-exact ones depend on the threshold;
  - hides the automatic verdict and similarity from the sheet you label (they
    go in a separate key file) so they can't influence your judgment.

Usage: python -m src.utils.sample_validation_pairs
Output: validation_sample.xlsx (fill in the judgment column by hand) and
        validation_sample_key.csv (do not open until you have finished).
Then:  python -m src.utils.evaluate_validation
"""

import json
import random
from pathlib import Path

import pandas as pd

from src.utils.helpers import normalize_text
from src.utils.metrics import semantic_similarity

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS = {
    "gpt4o": PROJECT_ROOT / "results" / "baseline" / "medqa_open__gpt4o.json",
    "llama3": PROJECT_ROOT / "results" / "baseline" / "medqa_open__llama3.json",
}
QUESTIONS_FILE = PROJECT_ROOT / "data" / "processed" / "rq1_medqa_open_1000.json"
ALREADY_JUDGED_FILE = PROJECT_ROOT / "calibration_pairs.xlsx"

SAMPLE_FILE = PROJECT_ROOT / "validation_sample.xlsx"
KEY_FILE = PROJECT_ROOT / "validation_sample_key.csv"

SEED = 2026  # differs from the calibration sample's seed (42)
N_PER_MODEL = 50  # 100 pairs total
RUN_INDEX_USED = 0
THRESHOLD = 0.64
JUDGMENT_COL = "your_judgment (1=same meaning, 0=different, blank=unsure)"


def main():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        questions = {r["id"]: r["question"] for r in json.load(f)}

    judged = pd.read_excel(ALREADY_JUDGED_FILE)
    judged_keys = set(zip(judged["id"], judged["model"]))

    rng = random.Random(SEED)
    rows = []

    for model_key, path in RESULTS.items():
        with open(path, "r", encoding="utf-8") as f:
            records = json.load(f)

        pool = []
        for rec in records:
            run = next(r for r in rec["runs"] if r["run_index"] == RUN_INDEX_USED)
            pred, gold = run["prediction"], rec["correct_answer"]

            if pred is None or (rec["id"], model_key) in judged_keys:
                continue
            if normalize_text(pred) == normalize_text(gold):
                continue  # exact matches don't depend on the threshold

            pool.append((rec["id"], model_key, pred, gold))

        rows.extend(rng.sample(pool, N_PER_MODEL))
        print(f"{model_key}: {len(pool)} eligible non-exact pairs, sampled {N_PER_MODEL}")

    rng.shuffle(rows)

    sheet, key = [], []
    for i, (id_, model_key, pred, gold) in enumerate(rows, start=1):
        sim = semantic_similarity(pred, gold)
        sheet.append({
            "row": i,
            "question": questions.get(id_, "(question text not found)"),
            "prediction": pred,
            "gold_answer": gold,
            JUDGMENT_COL: "",
            "notes (optional)": "",
        })
        key.append({
            "row": i, "id": id_, "model": model_key,
            "similarity": round(sim, 4), "auto_correct": int(sim >= THRESHOLD),
        })

    pd.DataFrame(sheet).to_excel(SAMPLE_FILE, index=False)
    pd.DataFrame(key).to_csv(KEY_FILE, index=False)

    print(f"\nWrote {len(sheet)} pairs to {SAMPLE_FILE.name} and the hidden key to {KEY_FILE.name}.")
    print("Judge each pair: 1 = same medical meaning, 0 = different, blank = unsure.")
    print("Do not open the key file until you are done.")


if __name__ == "__main__":
    main()
