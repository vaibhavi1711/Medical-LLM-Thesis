import json
from pathlib import Path


# ============================================================
# Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
STANDARDIZED_DIR = PROCESSED_DIR / "standardized"

MEDMCQA_FILE = PROCESSED_DIR / "rq1_medmcqa_1000.json"
MEDQA_FILE = PROCESSED_DIR / "rq1_medqa_1000.json"
PUBMEDQA_FILE = PROCESSED_DIR / "rq1_pubmedqa_1000.json"


# ============================================================
# Create output directory
# ============================================================

STANDARDIZED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Generic JSON loader
# ============================================================

def load_json(file_path):

    print(f"\nLoading: {file_path}")

    if not file_path.exists():

        raise FileNotFoundError(
            f"File not found:\n{file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(f)

    print(
        f"Records loaded: "
        f"{len(data) if hasattr(data, '__len__') else 'unknown'}"
    )

    return data


# ============================================================
# Utility functions
# ============================================================

def check_duplicate_questions(records):

    question_map = {}

    for i, record in enumerate(records):

        question = record.get("question")

        if not question:
            continue

        question_map.setdefault(
            question,
            []
        ).append(i)

    duplicates = {
        question: indices
        for question, indices
        in question_map.items()
        if len(indices) > 1
    }

    return duplicates


def save_json(data, output_file):

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"Saved to: {output_file}")


# ============================================================
# MEDMCQA
# ============================================================

def standardize_medmcqa(data):

    print("\n" + "=" * 60)
    print("Processing MedMCQA")
    print("=" * 60)

    if not isinstance(data, list):

        raise ValueError(
            "MedMCQA data must be a list."
        )

    standardized = []

    errors = 0

    for i, record in enumerate(data):

        # ----------------------------------------------------
        # Question
        # ----------------------------------------------------

        question = record.get("question")

        if not question:

            print(
                f"ERROR: MedMCQA record {i} "
                f"has no question."
            )

            errors += 1

        # ----------------------------------------------------
        # Options
        # ----------------------------------------------------

        options = {
            "A": record.get("opa"),
            "B": record.get("opb"),
            "C": record.get("opc"),
            "D": record.get("opd")
        }

        # ----------------------------------------------------
        # Correct answer
        #
        # MedMCQA 'cop':
        # 1 = A
        # 2 = B
        # 3 = C
        # 4 = D
        # ----------------------------------------------------

        cop = record.get("cop")

        correct_answer_idx = None
        correct_answer = None

        if cop is not None:

            try:

                cop_int = int(cop)

                index_map = {
                    1: "A",
                    2: "B",
                    3: "C",
                    4: "D"
                }

                correct_answer_idx = index_map.get(
                    cop_int
                )

                if correct_answer_idx:

                    correct_answer = options[
                        correct_answer_idx
                    ]

            except (
                ValueError,
                TypeError
            ):

                correct_answer_idx = None

        # ----------------------------------------------------
        # Validate correct answer
        # ----------------------------------------------------

        if correct_answer_idx is None:

            print(
                f"ERROR: MedMCQA record {i} "
                f"has no correct answer."
            )

            errors += 1

        # ----------------------------------------------------
        # Standardized record
        # ----------------------------------------------------

        standardized_record = {

            "id": record.get(
                "id",
                f"medmcqa_{i}"
            ),

            "dataset": "MedMCQA",

            "question_type": "multiple_choice",

            "question": question,

            "options": options,

            "correct_answer": correct_answer,

            "correct_answer_idx":
                correct_answer_idx,

            "explanation": record.get(
                "exp"
            ),

            "subject": record.get(
                "subject_name"
            ),

            "topic": record.get(
                "topic_name"
            ),

            "choice_type": record.get(
                "choice_type"
            )
        }

        standardized.append(
            standardized_record
        )

    # --------------------------------------------------------
    # Validation summary
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("MedMCQA validation")
    print("-" * 60)

    print(
        f"Number of records: "
        f"{len(standardized)}"
    )

    if errors == 0:

        print(
            "✓ All MedMCQA records "
            "have valid correct answers."
        )

    else:

        print(
            f"✗ Validation found "
            f"{errors} error(s)."
        )

    duplicates = check_duplicate_questions(
        standardized
    )

    if not duplicates:

        print(
            "Duplicate questions: ✓ None"
        )

    else:

        print(
            f"Duplicate questions: "
            f"✗ {len(duplicates)} groups"
        )

    return standardized


# ============================================================
# MEDQA
# ============================================================

def standardize_medqa(data):

    print("\n" + "=" * 60)
    print("Processing MedQA")
    print("=" * 60)

    if not isinstance(data, list):

        raise ValueError(
            "MedQA data must be a list."
        )

    standardized = []

    errors = 0

    for i, record in enumerate(data):

        # ----------------------------------------------------
        # Question
        # ----------------------------------------------------

        question = record.get("question")

        if not question:

            print(
                f"ERROR: MedQA record {i} "
                f"has no question."
            )

            errors += 1

        # ----------------------------------------------------
        # Options
        # ----------------------------------------------------

        options = record.get(
            "options",
            {}
        )

        # ----------------------------------------------------
        # Correct answer
        # ----------------------------------------------------

        correct_answer_idx = record.get(
            "answer_idx"
        )

        correct_answer = record.get(
            "answer"
        )

        # ----------------------------------------------------
        # Validate answer index
        # ----------------------------------------------------

        if (
            correct_answer_idx is None
            or correct_answer_idx
            not in options
        ):

            print(
                f"ERROR: MedQA record {i} "
                f"has invalid answer index."
            )

            errors += 1

        # ----------------------------------------------------
        # Validate answer text
        # ----------------------------------------------------

        elif (
            correct_answer
            != options.get(
                correct_answer_idx
            )
        ):

            print(
                f"ERROR: MedQA record {i}: "
                f"answer does not match "
                f"answer_idx."
            )

            errors += 1

        # ----------------------------------------------------
        # Standardized record
        # ----------------------------------------------------

        standardized_record = {

            "id": record.get(
                "id",
                f"medqa_{i}"
            ),

            "dataset": "MedQA",

            "question_type": "multiple_choice",

            "question": question,

            "options": options,

            "correct_answer": correct_answer,

            "correct_answer_idx":
                correct_answer_idx,

            "explanation": None,

            "subject": None,

            "topic": None,

            "meta_info": record.get(
                "meta_info"
            )
        }

        standardized.append(
            standardized_record
        )

    # --------------------------------------------------------
    # Validation summary
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("MedQA validation")
    print("-" * 60)

    print(
        f"Number of records: "
        f"{len(standardized)}"
    )

    if errors == 0:

        print(
            "✓ Validation passed."
        )

    else:

        print(
            f"✗ Validation found "
            f"{errors} error(s)."
        )

    duplicates = check_duplicate_questions(
        standardized
    )

    if not duplicates:

        print(
            "Duplicate questions: ✓ None"
        )

    else:

        print(
            f"Duplicate questions: "
            f"✗ {len(duplicates)} groups"
        )

    return standardized


# ============================================================
# PUBMEDQA
# ============================================================

def standardize_pubmedqa(data):

    print("\n" + "=" * 60)
    print("Processing PubMedQA")
    print("=" * 60)

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Original PubMedQA:
    # {
    #     "21645374": {...},
    #     "21645375": {...}
    # }
    #
    # Sampled PubMedQA:
    # [
    #     {...},
    #     {...}
    # ]
    #
    # We support BOTH.
    # --------------------------------------------------------

    if isinstance(data, dict):

        records = []

        for record_id, record in data.items():

            if isinstance(record, dict):

                record_copy = record.copy()

                record_copy["_record_id"] = str(
                    record_id
                )

                records.append(
                    record_copy
                )

    elif isinstance(data, list):

        records = data

    else:

        raise ValueError(
            "PubMedQA must be either "
            "a dictionary or a list."
        )

    print(
        f"PubMedQA records: "
        f"{len(records)}"
    )

    standardized = []

    errors = 0

    # --------------------------------------------------------
    # Process records
    # --------------------------------------------------------

    for i, record in enumerate(records):

        # ----------------------------------------------------
        # Handle both original uppercase format and
        # possible lowercase format
        # ----------------------------------------------------

        question = (
            record.get("QUESTION")
            or record.get("question")
        )

        contexts = (
            record.get("CONTEXTS")
            or record.get("contexts")
            or []
        )

        labels = (
            record.get("LABELS")
            or record.get("labels")
            or []
        )

        meshes = (
            record.get("MESHES")
            or record.get("meshes")
            or []
        )

        year = (
            record.get("YEAR")
            or record.get("year")
        )

        reasoning_required = (
            record.get(
                "reasoning_required_pred"
            )
        )

        reasoning_free = (
            record.get(
                "reasoning_free_pred"
            )
        )

        final_decision = (
            record.get(
                "final_decision"
            )
        )

        long_answer = (
            record.get(
                "LONG_ANSWER"
            )
            or record.get(
                "long_answer"
            )
        )

        record_id = (
            record.get("_record_id")
            or record.get("id")
            or f"pubmedqa_{i}"
        )

        # ----------------------------------------------------
        # Question validation
        # ----------------------------------------------------

        if not question:

            print(
                f"ERROR: PubMedQA record {i} "
                f"has no question."
            )

            errors += 1

        # ----------------------------------------------------
        # Context validation
        # ----------------------------------------------------

        if not contexts:

            print(
                f"ERROR: PubMedQA record {i} "
                f"has no contexts."
            )

            errors += 1

        # ----------------------------------------------------
        # Final decision validation
        #
        # PubMedQA:
        # yes / no / maybe
        # ----------------------------------------------------

        valid_decisions = {
            "yes",
            "no",
            "maybe"
        }

        normalized_decision = None

        if isinstance(
            final_decision,
            str
        ):

            normalized_decision = (
                final_decision
                .strip()
                .lower()
            )

        if normalized_decision not in valid_decisions:

            print(
                f"ERROR: PubMedQA record {i} "
                f"has invalid final_decision: "
                f"{final_decision}"
            )

            errors += 1

        # ----------------------------------------------------
        # Standardized record
        #
        # PubMedQA is NOT multiple choice.
        # Therefore options and correct_answer_idx
        # are not applicable.
        # ----------------------------------------------------

        standardized_record = {

            "id": str(record_id),

            "dataset": "PubMedQA",

            "question_type":
                "yes_no_maybe",

            "question": question,

            "options": None,

            "correct_answer":
                normalized_decision,

            "correct_answer_idx": None,

            "explanation": long_answer,

            "contexts": contexts,

            "labels": labels,

            "meshes": meshes,

            "year": year,

            "reasoning_required_pred":
                reasoning_required,

            "reasoning_free_pred":
                reasoning_free
        }

        standardized.append(
            standardized_record
        )

    # --------------------------------------------------------
    # Validation summary
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("PubMedQA validation")
    print("-" * 60)

    print(
        f"Number of records: "
        f"{len(standardized)}"
    )

    if errors == 0:

        print(
            "✓ Validation passed."
        )

    else:

        print(
            f"✗ Validation found "
            f"{errors} error(s)."
        )

    duplicates = check_duplicate_questions(
        standardized
    )

    if not duplicates:

        print(
            "Duplicate questions: ✓ None"
        )

    else:

        print(
            f"Duplicate questions: "
            f"✗ {len(duplicates)} groups"
        )

    return standardized


# ============================================================
# Print standardized example
# ============================================================

def print_example(
    dataset_name,
    data
):

    print("\n" + "=" * 60)

    print(
        f"{dataset_name} — "
        f"STANDARDIZED EXAMPLE"
    )

    print("=" * 60)

    if data:

        print(
            json.dumps(
                data[0],
                indent=2,
                ensure_ascii=False
            )
        )


# ============================================================
# Main
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("RQ1 DATA STANDARDIZATION")
    print("=" * 60)

    print(
        f"\nInput directory:\n"
        f"{PROCESSED_DIR}"
    )

    print(
        f"\nOutput directory:\n"
        f"{STANDARDIZED_DIR}"
    )

    # ========================================================
    # MEDMCQA
    # ========================================================

    medmcqa = load_json(
        MEDMCQA_FILE
    )

    medmcqa_std = standardize_medmcqa(
        medmcqa
    )

    medmcqa_output = (
        STANDARDIZED_DIR
        / "rq1_medmcqa_1000_standardized.json"
    )

    save_json(
        medmcqa_std,
        medmcqa_output
    )

    print_example(
        "MedMCQA",
        medmcqa_std
    )

    # ========================================================
    # MEDQA
    # ========================================================

    medqa = load_json(
        MEDQA_FILE
    )

    medqa_std = standardize_medqa(
        medqa
    )

    medqa_output = (
        STANDARDIZED_DIR
        / "rq1_medqa_1000_standardized.json"
    )

    save_json(
        medqa_std,
        medqa_output
    )

    print_example(
        "MedQA",
        medqa_std
    )

    # ========================================================
    # PUBMEDQA
    # ========================================================

    pubmedqa = load_json(
        PUBMEDQA_FILE
    )

    pubmedqa_std = standardize_pubmedqa(
        pubmedqa
    )

    pubmedqa_output = (
        STANDARDIZED_DIR
        / "rq1_pubmedqa_1000_standardized.json"
    )

    save_json(
        pubmedqa_std,
        pubmedqa_output
    )

    print_example(
        "PubMedQA",
        pubmedqa_std
    )

    # ========================================================
    # Final summary
    # ========================================================

    print("\n" + "=" * 60)
    print("RQ1 STANDARDIZATION COMPLETE")
    print("=" * 60)

    print(
        f"\nMedMCQA : "
        f"{len(medmcqa_std)} records"
    )

    print(
        f"MedQA   : "
        f"{len(medqa_std)} records"
    )

    print(
        f"PubMedQA: "
        f"{len(pubmedqa_std)} records"
    )

    print(
        f"\nTotal RQ1 records: "
        f"{len(medmcqa_std) + len(medqa_std) + len(pubmedqa_std)}"
    )

    print("\nOutput files:")

    print(
        f"  {medmcqa_output}"
    )

    print(
        f"  {medqa_output}"
    )

    print(
        f"  {pubmedqa_output}"
    )

    print("\n" + "=" * 60)


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    main()