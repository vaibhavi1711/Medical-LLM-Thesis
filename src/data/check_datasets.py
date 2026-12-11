import json
from pathlib import Path
from collections import Counter


# ============================================================
# Load dataset automatically
# ============================================================

def load_dataset_file(file_path):

    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if not content:
        return []

    # --------------------------------------------------------
    # Try normal JSON
    # --------------------------------------------------------

    try:
        data = json.loads(content)

        # Normal JSON should usually be a list
        if isinstance(data, list):
            return data

        # In case it is a single JSON object
        return [data]

    except json.JSONDecodeError:

        # ----------------------------------------------------
        # If normal JSON fails, try JSONL
        # ----------------------------------------------------

        records = []

        for line_number, line in enumerate(
            content.splitlines(),
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as e:

                print(
                    f"ERROR in {file_path.name}, "
                    f"line {line_number}:"
                )
                print(e)

                return None

        return records


# ============================================================
# Inspect MedMCQA / MedQA
# ============================================================

def inspect_dataset(file_path):

    print("\n" + "=" * 70)
    print(f"Checking: {file_path.name}")
    print("=" * 70)

    data = load_dataset_file(file_path)

    if data is None:
        print("Dataset could not be loaded.")
        return

    print(f"Number of records: {len(data)}")

    if len(data) == 0:
        print("WARNING: Dataset is empty.")
        return

    # --------------------------------------------------------
    # Columns
    # --------------------------------------------------------

    print("\nColumns:")

    columns = list(data[0].keys())

    for column in columns:
        print(f"  - {column}")

    # --------------------------------------------------------
    # First record
    # --------------------------------------------------------

    print("\nFirst record:")

    print(
        json.dumps(
            data[0],
            indent=2,
            ensure_ascii=False
        )
    )

    # --------------------------------------------------------
    # MedQA answer consistency
    # --------------------------------------------------------

    if (
        "answer_idx" in data[0]
        and "options" in data[0]
    ):

        print("\nChecking answer consistency...")

        errors = 0

        for i, record in enumerate(data):

            answer_idx = record.get("answer_idx")
            answer = record.get("answer")
            options = record.get("options", {})

            # Check answer index exists
            if answer_idx not in options:

                print(
                    f"ERROR: Record {i}: "
                    f"answer_idx '{answer_idx}' "
                    f"not found in options."
                )

                errors += 1
                continue

            option_answer = options[answer_idx]

            # Check answer matches option
            if answer != option_answer:

                print(
                    f"ERROR: Record {i}: "
                    f"answer='{answer}' but "
                    f"options[{answer_idx}]="
                    f"'{option_answer}'"
                )

                errors += 1

        if errors == 0:

            print(
                "✓ All answer indices match "
                "their answers."
            )

        else:

            print(
                f"✗ Found {errors} "
                f"answer inconsistencies."
            )

    # --------------------------------------------------------
    # Check number of options
    # --------------------------------------------------------

    if "options" in data[0]:

        print("\nChecking number of options...")

        option_counts = {}

        for record in data:

            options = record.get("options", {})

            count = len(options)

            option_counts[count] = (
                option_counts.get(count, 0) + 1
            )

        for count, frequency in sorted(
            option_counts.items()
        ):

            print(
                f"  {count} options: "
                f"{frequency} records"
            )

    # --------------------------------------------------------
    # Check duplicate questions
    # --------------------------------------------------------

    question_map = {}

    for i, record in enumerate(data):

        question = record.get("question")

        if not question:
            continue

        if question not in question_map:
            question_map[question] = []

        question_map[question].append(i)

    duplicate_groups = {
        question: indices
        for question, indices in question_map.items()
        if len(indices) > 1
    }

    print("\nDuplicate questions:")

    if not duplicate_groups:

        print("✓ No duplicate questions found.")

    else:

        print(
            f"WARNING: {len(duplicate_groups)} "
            f"duplicate question group(s) found."
        )

        for group_number, (question, indices) in enumerate(
            duplicate_groups.items(),
            start=1
        ):

            print("\n" + "-" * 70)
            print(f"Duplicate group {group_number}")
            print("-" * 70)

            print(f"Question:\n{question}")

            for index in indices:

                record = data[index]

                print(f"\nRecord index: {index}")

                if "id" in record:
                    print(f"ID: {record['id']}")

                if "answer" in record:
                    print(f"Answer: {record['answer']}")

                if "answer_idx" in record:
                    print(
                        f"Answer index: "
                        f"{record['answer_idx']}"
                    )


# ============================================================
# Inspect PubMedQA
# ============================================================

def inspect_pubmedqa(file_path):

    print("\n" + "=" * 70)
    print(f"Checking PubMedQA: {file_path.name}")
    print("=" * 70)

    # --------------------------------------------------------
    # Load original PubMedQA JSON
    # --------------------------------------------------------

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            data = json.load(f)

    except json.JSONDecodeError as e:

        print(
            f"ERROR: Could not read "
            f"{file_path.name}"
        )

        print(e)

        return

    # --------------------------------------------------------
    # Check top-level structure
    # --------------------------------------------------------

    print(
        f"Top-level data type: "
        f"{type(data).__name__}"
    )

    if not isinstance(data, dict):

        print(
            "WARNING: Expected PubMedQA "
            "ori_pqal.json to contain "
            "a dictionary."
        )

        return

    print(
        f"Number of records: {len(data)}"
    )

    if len(data) == 0:

        print("WARNING: Dataset is empty.")

        return

    # --------------------------------------------------------
    # First record
    # --------------------------------------------------------

    first_id = next(iter(data))

    first_record = data[first_id]

    print("\nFirst record ID:")

    print(first_id)

    print("\nFirst record:")

    print(
        json.dumps(
            first_record,
            indent=2,
            ensure_ascii=False
        )
    )

    # --------------------------------------------------------
    # Check fields
    # --------------------------------------------------------

    print("\nFields in first record:")

    if isinstance(first_record, dict):

        for field in first_record.keys():

            print(f"  - {field}")

    else:

        print(
            "WARNING: First record is not "
            "a dictionary."
        )

        return

    # --------------------------------------------------------
    # Check expected PubMedQA fields
    # --------------------------------------------------------

    print("\nChecking PubMedQA structure...")

    expected_fields = [
        "QUESTION",
        "CONTEXTS",
        "LABELS",
        "MESHES"
    ]

    missing_fields = []

    for field in expected_fields:

        if field not in first_record:

            missing_fields.append(field)

    if not missing_fields:

        print(
            "✓ Expected PubMedQA fields found."
        )

    else:

        print(
            "WARNING: The following expected "
            "fields were not found:"
        )

        for field in missing_fields:

            print(f"  - {field}")

    # --------------------------------------------------------
    # Check questions
    # --------------------------------------------------------

    print("\nChecking questions...")

    questions = []

    missing_questions = 0

    for record_id, record in data.items():

        if not isinstance(record, dict):
            continue

        question = record.get("QUESTION")

        if question:

            questions.append(question)

        else:

            missing_questions += 1

    print(
        f"Questions found: {len(questions)}"
    )

    if missing_questions == 0:

        print(
            "✓ All records contain questions."
        )

    else:

        print(
            f"WARNING: {missing_questions} "
            "records have no QUESTION field."
        )

    # --------------------------------------------------------
    # Check labels
    # --------------------------------------------------------

    print("\nChecking labels...")

    labels = []

    missing_labels = 0

    for record_id, record in data.items():

        if not isinstance(record, dict):
            continue

        label = record.get("final_decision")

        if label is not None:

            labels.append(label)

        else:

            missing_labels += 1

    if labels:

        print(
            f"Records with labels: "
            f"{len(labels)}"
        )

        label_counts = Counter(labels)

        print("\nLabel distribution:")

        for label, count in sorted(
            label_counts.items(),
            key=lambda x: str(x[0])
        ):

            print(
                f"  - {label}: {count}"
            )

    else:

        print(
            "WARNING: No final_decision "
            "labels found."
        )

    if missing_labels > 0:

        print(
            f"WARNING: {missing_labels} "
            "records have no final_decision."
        )

    # --------------------------------------------------------
    # Check valid labels
    # --------------------------------------------------------

    print("\nChecking label values...")

    valid_labels = {
        "yes",
        "no",
        "maybe"
    }

    invalid_labels = []

    for label in labels:

        if str(label).lower() not in valid_labels:

            invalid_labels.append(label)

    if not invalid_labels:

        print(
            "✓ All labels are "
            "yes / no / maybe."
        )

    else:

        print(
            "WARNING: Unexpected labels found:"
        )

        for label in sorted(
            set(invalid_labels),
            key=str
        ):

            print(f"  - {label}")

    # --------------------------------------------------------
    # Check contexts
    # --------------------------------------------------------

    print("\nChecking contexts...")

    missing_contexts = 0

    for record_id, record in data.items():

        if not isinstance(record, dict):
            continue

        contexts = record.get("CONTEXTS")

        if not contexts:

            missing_contexts += 1

    if missing_contexts == 0:

        print(
            "✓ All records contain contexts."
        )

    else:

        print(
            f"WARNING: {missing_contexts} "
            "records have no contexts."
        )

    # --------------------------------------------------------
    # Check duplicate questions
    # --------------------------------------------------------

    print("\nDuplicate questions:")

    question_counts = Counter(questions)

    duplicate_groups = {
        question: count
        for question, count
        in question_counts.items()
        if count > 1
    }

    if not duplicate_groups:

        print(
            "✓ No duplicate questions found."
        )

    else:

        duplicate_count = sum(
            count - 1
            for count in duplicate_groups.values()
        )

        print(
            f"WARNING: "
            f"{len(duplicate_groups)} "
            f"duplicate question group(s) "
            f"found."
        )

        print(
            f"Total duplicate records: "
            f"{duplicate_count}"
        )

        for group_number, (
            question,
            count
        ) in enumerate(
            duplicate_groups.items(),
            start=1
        ):

            print("\n" + "-" * 70)

            print(
                f"Duplicate group "
                f"{group_number}"
            )

            print("-" * 70)

            print(
                f"Occurrences: {count}"
            )

            print(
                f"Question:\n{question}"
            )

    # --------------------------------------------------------
    # PubMedQA summary
    # --------------------------------------------------------

    print("\nPubMedQA verification summary:")

    print(
        f"  Total records: {len(data)}"
    )

    print(
        f"  Questions: {len(questions)}"
    )

    print(
        f"  Records with labels: "
        f"{len(labels)}"
    )

    print(
        f"  Records missing labels: "
        f"{missing_labels}"
    )

    print(
        f"  Records missing contexts: "
        f"{missing_contexts}"
    )

    print(
        f"  Duplicate question groups: "
        f"{len(duplicate_groups)}"
    )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # Dataset folders
    # --------------------------------------------------------

    datasets = [
        Path("data/raw/medmcqa"),
        Path("data/raw/medqa")
    ]

    pubmedqa_folder = Path(
        "data/raw/pubmedqa"
    )

    # --------------------------------------------------------
    # Find MedMCQA and MedQA files
    # --------------------------------------------------------

    all_files = []

    for dataset_folder in datasets:

        if not dataset_folder.exists():

            print(
                f"\nWARNING: Folder not found: "
                f"{dataset_folder}"
            )

            continue

        all_files.extend(
            dataset_folder.glob("*.json")
        )

        all_files.extend(
            dataset_folder.glob("*.jsonl")
        )

    print(
        f"Found {len(all_files)} "
        f"dataset file(s)."
    )

    # --------------------------------------------------------
    # Inspect MedMCQA and MedQA
    # --------------------------------------------------------

    for file_path in all_files:

        inspect_dataset(file_path)

    # ========================================================
    # Inspect PubMedQA
    # ========================================================

    pubmedqa_file = (
        pubmedqa_folder /
        "ori_pqal.json"
    )

    if pubmedqa_file.exists():

        inspect_pubmedqa(
            pubmedqa_file
        )

    else:

        print(
            "\nWARNING: PubMedQA file not found:"
        )

        print(pubmedqa_file)

    # ========================================================
    # Verification complete
    # ========================================================

    print("\n" + "=" * 70)

    print(
        "Verification complete."
    )

    print("=" * 70)