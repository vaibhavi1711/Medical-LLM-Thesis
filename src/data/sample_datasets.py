import json
import random
from pathlib import Path


# ============================================================
# Configuration
# ============================================================

SEED = 42
SAMPLE_SIZE = 1000


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ============================================================
# Dataset paths
# ============================================================

# MedMCQA test set
MEDMCQA_FILE = (
    RAW_DIR
    / "medmcqa"
    / "dev.json"
)


# MedQA test set
MEDQA_FILE = (
    RAW_DIR
    / "medqa"
    / "test.jsonl"
)


# PubMedQA original file
PUBMEDQA_FILE = (
    RAW_DIR
    / "pubmedqa"
    / "ori_pqal.json"
)


# ============================================================
# Load JSON / JSONL automatically
# ============================================================

def load_dataset_file(file_path):
    """
    Load either a normal JSON file or a JSONL file.

    Returns:
        list or dict
    """

    print(f"\nLoading: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found:\n{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as f:

        content = f.read().strip()

    if not content:

        print("WARNING: File is empty.")

        return []


    # --------------------------------------------------------
    # Try normal JSON
    # --------------------------------------------------------

    try:

        data = json.loads(content)

        print("Detected format: JSON")

        return data


    except json.JSONDecodeError:

        print(
            "Normal JSON parsing failed."
        )

        print(
            "Trying JSONL format..."
        )


    # --------------------------------------------------------
    # Try JSONL
    # --------------------------------------------------------

    records = []

    for line_number, line in enumerate(
        content.splitlines(),
        start=1
    ):

        line = line.strip()

        if not line:
            continue

        try:

            record = json.loads(line)

            records.append(record)

        except json.JSONDecodeError as e:

            raise ValueError(
                f"Could not parse "
                f"{file_path.name} "
                f"at line {line_number}:\n{e}"
            )

    print("Detected format: JSONL")

    return records


# ============================================================
# Convert dataset into list of records
# ============================================================

def convert_to_records(data):
    """
    Convert different dataset structures into
    a standard list of records.

    MedMCQA / MedQA:
        already lists

    PubMedQA:
        dictionary where each question ID
        is a key.
    """

    # --------------------------------------------------------
    # List
    # --------------------------------------------------------

    if isinstance(data, list):

        return data


    # --------------------------------------------------------
    # Dictionary
    # --------------------------------------------------------

    if isinstance(data, dict):

        records = []

        for question_id, record in data.items():

            if isinstance(record, dict):

                record_copy = record.copy()

                # Preserve the original PubMedQA ID
                record_copy["id"] = question_id

                records.append(
                    record_copy
                )

            else:

                records.append(
                    {
                        "id": question_id,
                        "data": record
                    }
                )

        return records


    # --------------------------------------------------------
    # Unexpected type
    # --------------------------------------------------------

    raise TypeError(
        "Unsupported dataset structure: "
        f"{type(data)}"
    )


# ============================================================
# Sample records
# ============================================================

def sample_records(
    records,
    sample_size,
    seed
):
    """
    Randomly select sample_size records
    using a fixed random seed.
    """

    if len(records) < sample_size:

        raise ValueError(
            f"Dataset contains only "
            f"{len(records)} records, but "
            f"{sample_size} are required."
        )

    random_generator = random.Random(seed)

    return random_generator.sample(
        records,
        sample_size
    )


# ============================================================
# Check duplicate questions
# ============================================================

def check_duplicate_questions(
    records,
    question_field
):
    """
    Check whether duplicate questions exist.
    """

    question_map = {}

    for index, record in enumerate(records):

        question = record.get(
            question_field
        )

        if not question:
            continue

        question = question.strip()

        if question not in question_map:

            question_map[question] = []

        question_map[question].append(
            index
        )


    duplicate_groups = {
        question: indices
        for question, indices
        in question_map.items()
        if len(indices) > 1
    }


    if not duplicate_groups:

        print(
            "Duplicate questions: "
            "None"
        )

        return True


    print(
        "Duplicate questions: "
        f"WARNING - "
        f"{len(duplicate_groups)} "
        f"group(s)"
    )


    for group_number, (
        question,
        indices
    ) in enumerate(
        duplicate_groups.items(),
        start=1
    ):

        print(
            f"\nDuplicate group "
            f"{group_number}"
        )

        print(
            f"Indices: {indices}"
        )

        print(
            f"Question: {question[:300]}"
        )


    return False


# ============================================================
# Save JSON
# ============================================================

def save_json(
    records,
    output_file
):
    """
    Save records as a JSON array.
    """

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            records,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nSaved to:"
        f"\n{output_file}"
    )


# ============================================================
# Print dataset summary
# ============================================================

def print_summary(
    dataset_name,
    original_count,
    sample_count
):

    print(
        "\n" + "-" * 70
    )

    print(
        f"{dataset_name} summary"
    )

    print(
        "-" * 70
    )

    print(
        f"Original records : "
        f"{original_count}"
    )

    print(
        f"Selected records : "
        f"{sample_count}"
    )

    print(
        f"Random seed      : "
        f"{SEED}"
    )


# ============================================================
# Process MedMCQA
# ============================================================

def process_medmcqa():

    print(
        "\n" + "=" * 70
    )

    print(
        "Processing MedMCQA"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Load test set
    # --------------------------------------------------------

    data = load_dataset_file(
        MEDMCQA_FILE
    )


    # --------------------------------------------------------
    # Convert to list
    # --------------------------------------------------------

    records = convert_to_records(
        data
    )


    print(
        f"\nMedMCQA test records: "
        f"{len(records)}"
    )


    # --------------------------------------------------------
    # Sample 1,000
    # --------------------------------------------------------

    sampled_records = sample_records(
        records,
        SAMPLE_SIZE,
        SEED
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_summary(
        "MedMCQA",
        len(records),
        len(sampled_records)
    )


    # --------------------------------------------------------
    # Check duplicates
    # --------------------------------------------------------

    check_duplicate_questions(
        sampled_records,
        "question"
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        PROCESSED_DIR
        / "rq1_medmcqa_1000.json"
    )


    save_json(
        sampled_records,
        output_file
    )


    return sampled_records


# ============================================================
# Process MedQA
# ============================================================

def process_medqa():

    print(
        "\n" + "=" * 70
    )

    print(
        "Processing MedQA"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Load test set
    # --------------------------------------------------------

    data = load_dataset_file(
        MEDQA_FILE
    )


    # --------------------------------------------------------
    # Convert to list
    # --------------------------------------------------------

    records = convert_to_records(
        data
    )


    print(
        f"\nMedQA test records: "
        f"{len(records)}"
    )


    # --------------------------------------------------------
    # Sample 1,000
    # --------------------------------------------------------

    sampled_records = sample_records(
        records,
        SAMPLE_SIZE,
        SEED
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_summary(
        "MedQA",
        len(records),
        len(sampled_records)
    )


    # --------------------------------------------------------
    # Check duplicates
    # --------------------------------------------------------

    check_duplicate_questions(
        sampled_records,
        "question"
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        PROCESSED_DIR
        / "rq1_medqa_1000.json"
    )


    save_json(
        sampled_records,
        output_file
    )


    return sampled_records


# ============================================================
# Process PubMedQA
# ============================================================

def process_pubmedqa():

    print(
        "\n" + "=" * 70
    )

    print(
        "Processing PubMedQA"
    )

    print(
        "=" * 70
    )


    # --------------------------------------------------------
    # Load original PubMedQA
    # --------------------------------------------------------

    data = load_dataset_file(
        PUBMEDQA_FILE
    )


    # --------------------------------------------------------
    # Convert dictionary to records
    # --------------------------------------------------------

    records = convert_to_records(
        data
    )


    print(
        f"\nPubMedQA records: "
        f"{len(records)}"
    )


    # --------------------------------------------------------
    # PubMedQA already contains exactly
    # 1,000 records
    # --------------------------------------------------------

    if len(records) != SAMPLE_SIZE:

        print(
            "\nWARNING:"
        )

        print(
            "PubMedQA does not contain "
            f"exactly {SAMPLE_SIZE} records."
        )

        print(
            f"Available records: "
            f"{len(records)}"
        )

        print(
            "The complete available dataset "
            "will be used."
        )


    sampled_records = records


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_summary(
        "PubMedQA",
        len(records),
        len(sampled_records)
    )


    # --------------------------------------------------------
    # Check duplicates
    # --------------------------------------------------------

    check_duplicate_questions(
        sampled_records,
        "QUESTION"
    )


    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_file = (
        PROCESSED_DIR
        / "rq1_pubmedqa_1000.json"
    )


    save_json(
        sampled_records,
        output_file
    )


    return sampled_records


# ============================================================
# Main
# ============================================================

def main():

    print(
        "\n" + "=" * 70
    )

    print(
        "RQ1 DATASET SAMPLING"
    )

    print(
        "=" * 70
    )


    print(
        f"\nRandom seed: {SEED}"
    )

    print(
        f"Target sample size: "
        f"{SAMPLE_SIZE}"
    )


    print(
        "\nRaw dataset directory:"
    )

    print(
        RAW_DIR
    )


    print(
        "\nProcessed dataset directory:"
    )

    print(
        PROCESSED_DIR
    )


    # ========================================================
    # Check input files
    # ========================================================

    print(
        "\n" + "-" * 70
    )

    print(
        "Checking input files"
    )

    print(
        "-" * 70
    )


    input_files = [
        (
            "MedMCQA",
            MEDMCQA_FILE
        ),
        (
            "MedQA",
            MEDQA_FILE
        ),
        (
            "PubMedQA",
            PUBMEDQA_FILE
        )
    ]


    missing_files = []


    for dataset_name, file_path in input_files:

        if file_path.exists():

            print(
                f"{dataset_name}: "
                f"{file_path}"
            )

        else:

            print(
                f"{dataset_name}: "
                f"NOT FOUND"
            )

            missing_files.append(
                file_path
            )


    if missing_files:

        print(
            "\n" + "=" * 70
        )

        print(
            "ERROR: Missing dataset files"
        )

        print(
            "=" * 70
        )

        print(
            "\nPlease check that your "
            "files are located at:"
        )

        for file_path in missing_files:

            print(
                f"  {file_path}"
            )

        return


    # ========================================================
    # Process datasets
    # ========================================================

    try:

        medmcqa_sample = (
            process_medmcqa()
        )

        medqa_sample = (
            process_medqa()
        )

        pubmedqa_sample = (
            process_pubmedqa()
        )


    except Exception as e:

        print(
            "\n" + "=" * 70
        )

        print(
            "ERROR DURING SAMPLING"
        )

        print(
            "=" * 70
        )

        print(
            f"\n{type(e).__name__}: "
            f"{e}"
        )

        return


    # ========================================================
    # Final summary
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "RQ1 SAMPLING COMPLETE"
    )

    print(
        "=" * 70
    )


    print(
        "\nFinal datasets:"
    )


    print(
        f"MedMCQA  : "
        f"{len(medmcqa_sample)} questions"
    )

    print(
        f"MedQA    : "
        f"{len(medqa_sample)} questions"
    )

    print(
        f"PubMedQA : "
        f"{len(pubmedqa_sample)} questions"
    )


    total_questions = (
        len(medmcqa_sample)
        + len(medqa_sample)
        + len(pubmedqa_sample)
    )


    print(
        f"\nTotal RQ1 questions: "
        f"{total_questions}"
    )


    print(
        "\nOutput files:"
    )

    print(
        f"  {PROCESSED_DIR / 'rq1_medmcqa_1000.json'}"
    )

    print(
        f"  {PROCESSED_DIR / 'rq1_medqa_1000.json'}"
    )

    print(
        f"  {PROCESSED_DIR / 'rq1_pubmedqa_1000.json'}"
    )


  
# ============================================================
# Run
# ============================================================

if __name__ == "__main__":

    main()