from datasets import load_dataset
import time


def download_dataset(name, dataset_id, config=None):
    print("\n" + "=" * 70)
    print(f"Loading {name}...")
    print("=" * 70)

    start = time.time()

    try:
        if config:
            dataset = load_dataset(dataset_id, config)
        else:
            dataset = load_dataset(dataset_id)

        end = time.time()

        print(f"{name} downloaded successfully!")
        print(f"Time taken: {end - start:.2f} seconds")
        print(dataset)

        return dataset

    except Exception as e:
        print(f"Failed to download {name}")
        print(f"Error: {e}")

        return None


# --------------------------------------------------
# Download Datasets
# --------------------------------------------------

medmcqa = download_dataset(
    "MedMCQA",
    "medmcqa"
)

medqa = download_dataset(
    "MEDQA",
    "GBaker/MedQA-USMLE-4-options-hf"
)

pubmedqa = download_dataset(
    "PubMedQA",
    "pubmed_qa",
    "pqa_labeled"
)

print("\n" + "=" * 70)

if medmcqa and medqa and pubmedqa:
    print("All datasets downloaded successfully!")
else:
    print("Some datasets could not be downloaded.")

print("=" * 70)