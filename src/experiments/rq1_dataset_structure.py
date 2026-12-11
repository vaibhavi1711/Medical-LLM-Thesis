import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import gpt4o, llama3
from src.utils.helpers import build_prompt, parse_answer


# ============================================================
# Configuration
# ============================================================

DATASETS = {
    "medmcqa": PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_medmcqa_1000_standardized.json",
    "medqa": PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_medqa_1000_standardized.json",
    "medqa_open": PROJECT_ROOT / "data" / "processed" / "rq1_medqa_open_1000.json",
    "pubmedqa": PROJECT_ROOT / "data" / "processed" / "standardized" / "rq1_pubmedqa_1000_standardized.json",
}

MODELS = {
    "gpt4o": gpt4o.generate,
    "llama3": llama3.generate,
}

N_RUNS = 3

# One fixed seed per run index, so re-running "run 2" for a given
# question is itself reproducible, while the 3 runs still differ from
# each other (needed for the consistency metric to mean anything).
RUN_SEEDS = [101, 202, 303]

RESULTS_DIR = PROJECT_ROOT / "results" / "baseline"

# Calls are I/O-bound (waiting on the network), so a thread pool gives
# a real speedup despite Python's GIL. Each model's own retry/backoff
# (see src/models/gpt4o.py, llama3.py) absorbs rate-limit errors, so
# this doesn't need its own rate limiter - if 429s show up a lot in
# the logs, lower this number.
DEFAULT_MAX_WORKERS = 8


# ============================================================
# I/O helpers
# ============================================================

def load_records(dataset_key, limit=None):
    path = DATASETS[dataset_key]

    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    if limit is not None:
        records = records[:limit]

    return records


def output_path(dataset_key, model_key):
    return RESULTS_DIR / f"{dataset_key}__{model_key}.json"


def load_existing_results(dataset_key, model_key):
    """
    Load already-collected results for this dataset/model pair, if any,
    keyed by record id, so a re-run can skip work already done. This
    matters for a ~24,000-call run - a crash halfway through should not
    mean starting over.
    """

    path = output_path(dataset_key, model_key)

    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as f:
        existing = json.load(f)

    return {entry["id"]: entry for entry in existing}


def save_results(dataset_key, model_key, results_by_id):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = output_path(dataset_key, model_key)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(results_by_id.values()), f, indent=2, ensure_ascii=False)


# ============================================================
# Core run loop
# ============================================================

def _call_one(generate_fn, record, run_index):
    """Runs in a worker thread: make one API call, parse the answer."""

    prompt = build_prompt(record)
    seed = RUN_SEEDS[run_index]

    try:
        raw_response = generate_fn(prompt, seed=seed)
        prediction = parse_answer(raw_response, record)

    except Exception as e:
        raw_response = None
        prediction = None
        print(f"  id={record['id']} run={run_index} ERROR: {e}")

    return record["id"], run_index, seed, raw_response, prediction


def run_dataset_model(dataset_key, model_key, records, save_every=50, max_workers=DEFAULT_MAX_WORKERS):
    generate_fn = MODELS[model_key]

    results_by_id = load_existing_results(dataset_key, model_key)

    print(f"\n{'=' * 70}")
    print(f"{dataset_key} x {model_key}  (concurrency={max_workers})")
    print(f"{'=' * 70}")
    print(f"Total records: {len(records)}")
    print(f"Already completed: {len(results_by_id)}")

    # Build the flat list of (record, run_index) calls still needed,
    # and make sure every record has a results entry to append into.
    pending = []

    for record in records:
        record_id = record["id"]

        if record_id not in results_by_id:
            results_by_id[record_id] = {
                "id": record_id,
                "dataset": record.get("dataset"),
                "question_type": record.get("question_type"),
                "correct_answer": record.get("correct_answer"),
                "correct_answer_idx": record.get("correct_answer_idx"),
                "runs": [],
            }

        runs_done = results_by_id[record_id]["runs"]

        for run_index in range(len(runs_done), N_RUNS):
            pending.append((record, run_index))

    print(f"Calls still needed: {len(pending)}")

    if not pending:
        print("Nothing to do.")
        return

    lock = threading.Lock()
    completed = 0
    since_last_save = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(_call_one, generate_fn, record, run_index)
            for record, run_index in pending
        ]

        for future in as_completed(futures):
            record_id, run_index, seed, raw_response, prediction = future.result()

            with lock:
                results_by_id[record_id]["runs"].append({
                    "run_index": run_index,
                    "seed": seed,
                    "raw_response": raw_response,
                    "prediction": prediction,
                })

                completed += 1
                since_last_save += 1

                if since_last_save >= save_every:
                    save_results(dataset_key, model_key, results_by_id)
                    since_last_save = 0
                    print(f"  [{completed}/{len(pending)}] checkpoint saved")

    save_results(dataset_key, model_key, results_by_id)
    print(f"Done. {len(results_by_id)} records saved to {output_path(dataset_key, model_key)}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="RQ1: dataset structure baseline runner")

    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(DATASETS.keys()),
        default=list(DATASETS.keys()),
        help="Which dataset variants to run.",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Which models to run.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N records of each dataset (for a pilot run).",
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Concurrent in-flight API calls per dataset/model. Lower this if you see lots of rate-limit errors.",
    )

    args = parser.parse_args()

    start = time.time()

    for dataset_key in args.datasets:
        records = load_records(dataset_key, limit=args.limit)

        for model_key in args.models:
            run_dataset_model(dataset_key, model_key, records, max_workers=args.max_workers)

    elapsed = time.time() - start

    print(f"\nAll requested runs complete in {elapsed / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
