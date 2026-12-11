"""
Samples (prediction, gold_answer) pairs from the RQ1 medqa_open baseline
results for manual semantic-similarity threshold calibration (Section 5.4 /
6.2). Draws from both models so the calibrated threshold isn't biased toward
one model's phrasing style.

Usage: python -m src.utils.sample_calibration_pairs
Output: calibration_pairs.xlsx in the project root, ready to open and fill
in the 'your_judgment' column by hand (1 = same medical meaning, 0 = not,
leave blank if genuinely unsure).
"""

import json
import random
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS = {
    "gpt4o": PROJECT_ROOT / "results" / "baseline" / "medqa_open__gpt4o.json",
    "llama3": PROJECT_ROOT / "results" / "baseline" / "medqa_open__llama3.json",
}

# The result files don't store the question text itself (only id, gold
# answer, and runs) -- pull it back in from the source dataset by id so the
# exported pairs are actually judgeable without needing to look anything up.
QUESTIONS_FILE = PROJECT_ROOT / "data" / "processed" / "rq1_medqa_open_1000.json"

OUTPUT_FILE = PROJECT_ROOT / "calibration_pairs.xlsx"

SEED = 42
N_PER_MODEL = 25  # 25 + 25 = 50 total, split evenly across both models
RUN_INDEX_USED = 0  # which of the 3 runs to draw the prediction from


def load_questions():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)
    return {record["id"]: record["question"] for record in records}


def load_pairs(model_key, questions_by_id):
    with open(RESULTS[model_key], "r", encoding="utf-8") as f:
        records = json.load(f)

    pairs = []
    for record in records:
        run = next((r for r in record["runs"] if r["run_index"] == RUN_INDEX_USED), None)
        if run is None or run["prediction"] is None:
            continue  # skip items with no usable prediction (e.g. the image-dependent refusals)

        pairs.append({
            "id": record["id"],
            "model": model_key,
            "question": questions_by_id.get(record["id"], "(question text not found)"),
            "prediction": run["prediction"],
            "gold_answer": record["correct_answer"],
        })

    return pairs


def main():
    rng = random.Random(SEED)
    questions_by_id = load_questions()

    all_rows = []
    for model_key in RESULTS:
        pairs = load_pairs(model_key, questions_by_id)
        sampled = rng.sample(pairs, N_PER_MODEL)
        all_rows.extend(sampled)

    rng.shuffle(all_rows)  # mix the two models together rather than gpt4o block then llama3 block

    df = pd.DataFrame(all_rows)
    df["your_judgment (1=same meaning, 0=different, blank=unsure)"] = ""
    df["notes (optional)"] = ""

    df.to_excel(OUTPUT_FILE, index=False)
    print(f"Wrote {len(df)} pairs to {OUTPUT_FILE}")
    print("Open it, read each prediction vs. gold_answer pair, and fill in the judgment column.")


if __name__ == "__main__":
    main()
