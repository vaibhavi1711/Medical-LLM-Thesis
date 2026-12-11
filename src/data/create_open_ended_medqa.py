import json
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

INPUT_FILE = Path(
    "data/processed/standardized/rq1_medqa_1000_standardized.json"
)

OUTPUT_FILE = Path(
    "data/processed/rq1_medqa_open_1000.json"
)


# ============================================================
# Load JSON
# ============================================================

def load_json(file_path):
    print(f"Loading: {file_path}")

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Records loaded: {len(data)}")

    return data


# ============================================================
# Create open-ended dataset
# ============================================================

def create_open_ended_dataset(data):

    open_ended = []

    for record in data:

        new_record = {
            "id": record["id"],
            "dataset": "MedQA",
            "question_type": "open_ended",
            "question": record["question"],

            # Keep the gold answer for evaluation.
            # This will NOT be shown to the LLM.
            "correct_answer": record["correct_answer"],
            "correct_answer_idx": record["correct_answer_idx"],

            "explanation": record.get("explanation"),

            "subject": record.get("subject"),
            "topic": record.get("topic"),
            "meta_info": record.get("meta_info")
        }

        open_ended.append(new_record)

    return open_ended


# ============================================================
# Validate
# ============================================================

def validate_dataset(data):

    print("\n" + "-" * 60)
    print("Validating open-ended MedQA")
    print("-" * 60)

    errors = 0
    questions = set()

    for i, record in enumerate(data):

        # Check question
        if not record.get("question"):
            print(f"ERROR: Record {i} has no question.")
            errors += 1

        # Check gold answer
        if not record.get("correct_answer"):
            print(f"ERROR: Record {i} has no correct answer.")
            errors += 1

        # Check duplicate questions
        question = record.get("question")

        if question in questions:
            print(f"ERROR: Duplicate question at record {i}.")
            errors += 1

        questions.add(question)

    if errors == 0:
        print("✓ Validation passed.")
    else:
        print(f"✗ Validation found {errors} error(s).")

    print(f"Questions: {len(questions)}")

    return errors == 0


# ============================================================
# Save JSON
# ============================================================

def save_json(data, file_path):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nSaved to:")
    print(file_path.resolve())


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 60)
    print("CREATING OPEN-ENDED MEDQA DATASET")
    print("=" * 60)

    print(f"\nInput:")
    print(INPUT_FILE.resolve())

    print(f"\nOutput:")
    print(OUTPUT_FILE.resolve())

    # --------------------------------------------------------
    # Load original standardized MedQA
    # --------------------------------------------------------

    medqa = load_json(INPUT_FILE)

    # --------------------------------------------------------
    # Create derived open-ended version
    # --------------------------------------------------------

    open_ended = create_open_ended_dataset(medqa)

    print("\n" + "-" * 60)
    print("Open-ended dataset created")
    print("-" * 60)

    print(f"Original records : {len(medqa)}")
    print(f"Open-ended records: {len(open_ended)}")

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    valid = validate_dataset(open_ended)

    if not valid:
        print("\nDataset was NOT saved because validation failed.")
        return

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_json(
        open_ended,
        OUTPUT_FILE
    )

    # --------------------------------------------------------
    # Display example
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("OPEN-ENDED MEDQA — EXAMPLE")
    print("=" * 60)

    print(
        json.dumps(
            open_ended[0],
            indent=2,
            ensure_ascii=False
        )
    )

    print("\n" + "=" * 60)
    print("OPEN-ENDED MEDQA CREATION COMPLETE")
    print("=" * 60)

    print("\nYou now have:")
    print("✓ Original standardized MedQA : 1000 MCQ")
    print("✓ Derived open-ended MedQA    : 1000 questions")

    print("\nImportant:")
    print("The correct answers are retained for evaluation.")
    print("They must NOT be included in the LLM prompt.")


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()