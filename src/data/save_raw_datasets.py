from datasets import load_dataset

print("Loading datasets...")

medmcqa = load_dataset("medmcqa")
medqa = load_dataset("GBaker/MedQA-USMLE-4-options-hf")

print("Saving MedMCQA...")
medmcqa.save_to_disk("data/raw/medmcqa")

print("Saving MEDQA...")
medqa.save_to_disk("data/raw/medqa")

print("Done!")