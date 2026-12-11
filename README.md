# Use of LLMs in Medical Diagnosis – code and results

Code, data samples and results for the master's thesis *Use of LLMs in Medical Diagnosis*
(M.Sc. Web and Data Science, University of Koblenz). Author: Vaibhavi Rane.

> **Warning:** this is research code for evaluating models. It is **not** a medical tool: do not use any
> model answer for diagnosis or treatment.

The thesis compares **GPT-4o** (`gpt-4o-2024-08-06`, OpenAI API) and **Llama 3.3 70B**
(`meta-llama/Llama-3.3-70B-Instruct-Turbo`, Together.ai API) on medical question answering.
Beyond accuracy it measures how **consistent** the answers are when the same question is asked
three times. It has three research questions:

| | Question | Experiment |
|---|---|---|
| **RQ1** | How does dataset structure (multiple-choice vs. open-ended) influence performance and prediction consistency? | Same 1,000 questions from MedMCQA, MedQA, MedQA without options ("MedQA-open") and PubMedQA, 3 runs per model |
| **RQ2** | How robust are predictions to meaning-preserving paraphrases of the question? | 200 questions per dataset, 2 GPT-4o paraphrases each, both models re-queried |
| **RQ3** | How sensitive is the measured score to label noise? | The stored RQ1 answers are re-scored against answer keys with 5%, 10% and 20% wrong labels (no new model calls) |

**Which section do I need?**

| I want to... | Go to |
|---|---|
| reproduce the numbers and figures of the thesis (free, no API keys) | [Setup](#setup) and [Reproducing the thesis results](#reproducing-the-thesis-results) |
| see the whole study step by step | [Full pipeline in order](#full-pipeline-in-order) |
| query the models again (costs money) | [Running the experiments again](#running-the-experiments-again-needs-api-keys-and-costs-money) |
| use other samples or other models | [Using a different set of samples](#using-a-different-set-of-samples), [Working with different models](#working-with-different-models) |
| fix an error | [Troubleshooting](#troubleshooting) |

## Folder structure

```
src/
  data/          download, sample, standardise the datasets, build open-ended MedQA
  models/        gpt4o.py, llama3.py   (one generate() function per model)
  utils/         prompts and answer parsing (helpers.py), metrics (metrics.py),
                 scorer calibration and validation scripts
  experiments/   rq1_*.py, rq2_*.py, rq3_*.py   (query models, analyse, draw figures)
data/processed/  the sampled questions used in the experiments (JSON)
results/
  baseline/      RQ1: all stored replies of both models (3 runs per question)
  rq2/           RQ2: paraphrases and the replies to them
  figures/       figures of RQ1, RQ2 and RQ3 (PNG)
rq1_*.xlsx, rq2_results.xlsx, rq3_results.xlsx   analysis results (written by the analysis scripts)
calibration_pairs.xlsx, validation_sample.xlsx,
validation_sample_key.csv, rq2_paraphrase_review.xlsx   hand labels (see "Hand labels")
requirements.txt, .env.example
```

## Setup

Python 3.11. Run **every** command from the project folder, with `python -m ...`.
Tested on Windows 11 only.

```bash
python -m venv venv
venv\Scripts\activate            # Windows (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
```

The installation pulls in PyTorch (several GB), and the first scoring run downloads the sentence-embedding model
`all-MiniLM-L6-v2` (about 90 MB), so it needs an internet connection and some time.

**API keys** are only needed for the scripts that query the models. Copy `.env.example`
to `.env` and fill in your own keys (`.env` is listed in `.gitignore`; never commit it):

```
OPENAI_API_KEY=...
TOGETHER_API_KEY=...
```

> **Warning:** your API keys give access to paid accounts. Keep them only in `.env`; never write them into
> code or commit them. If a key is ever pushed, revoke it at the provider and create a new one.

## Reproducing the thesis results

All saved model replies are in `results/`, so every analysis and figure script runs **without API keys
and without cost**. This reproduces the numbers, tables and figures of the thesis from the replies that were
collected for it.

**All analyses and figures at once** (Windows PowerShell, from the project folder; about 20 minutes on a laptop).
It stops at the first script that fails:

```powershell
$steps = "rq1_analysis","rq1_robustness","rq1_subgroup_by_run","rq1_threshold_sensitivity","rq1_f1","rq1_figures","rq2_analysis","rq2_figures","rq3_label_noise","rq3_figures"
foreach ($s in $steps) { .\venv\Scripts\python.exe -m "src.experiments.$s"; if ($LASTEXITCODE -ne 0) { break } }
```

Linux/macOS (environment activated): `for s in rq1_analysis rq1_robustness rq1_subgroup_by_run rq1_threshold_sensitivity rq1_f1 rq1_figures rq2_analysis rq2_figures rq3_label_noise rq3_figures; do python -m src.experiments.$s || break; done`

Or one at a time, in this order (the figure scripts need the spreadsheets written before them):

```bash
python -m src.experiments.rq1_analysis              # accuracy, consistency, McNemar, subgroups -> rq1_results.xlsx
python -m src.experiments.rq1_robustness            # intervals over questions, per-run tests    -> rq1_robustness.xlsx
python -m src.experiments.rq1_subgroup_by_run       #                                             -> rq1_subgroup_by_run.xlsx
python -m src.experiments.rq1_threshold_sensitivity # other similarity thresholds                -> rq1_threshold_sensitivity.xlsx
python -m src.experiments.rq1_f1                    # macro-averaged F1                          -> rq1_f1.xlsx
python -m src.experiments.rq1_figures               # figures of RQ1
python -m src.experiments.rq2_analysis              # paraphrase change rates, tests             -> rq2_results.xlsx
python -m src.experiments.rq2_figures               # figures of RQ2
python -m src.experiments.rq3_label_noise           # corrupted answer keys                      -> rq3_results.xlsx
python -m src.experiments.rq3_figures               # figures of RQ3
```

Two further scripts check the open-ended scorer against the hand labels (also free):

```bash
python -m src.utils.calibrate_threshold    # best threshold on the 46 judged calibration pairs: 0.64, 87.0% agreement
python -m src.utils.evaluate_validation    # 99 judged validation pairs: 84.8% agreement (95% CI 76.5%-90.6%)
```

**What you should see:** the result spreadsheets and the figures in `results/figures/` are rewritten with the same
values as the ones already in this repository (the files themselves may differ in metadata). All random choices
are seeded. The headline numbers of the thesis, to check against:

| | Value |
|---|---|
| MedQA accuracy, with options -> without options (RQ1) | GPT-4o 86.0% -> 41.9%; Llama 3.3 75.0% -> 26.6% |
| Exact consistency, MedQA with -> without options | GPT-4o 94.0% -> 48.2%; Llama 3.3 95.1% -> 66.7% |
| Excess change under paraphrasing (RQ2) | 3.2 to 12.6 percentage points, interval excludes zero in all 8 cases |
| Fall in accuracy with 10% corrupted keys (RQ3) | 2.0 to 8.2 points, always below 10% of the clean accuracy |

> **Warning:** these scripts **overwrite** the result spreadsheets and figures. Work in a copy if you want to keep
> the originals. Do **not** delete `results/`: the saved replies cannot be recreated exactly.

There is no single script for the whole study: the other steps call paid APIs or need hand judgements,
so they are run one at a time (see the pipeline below).

## Full pipeline in order

This is the order in which the whole study was run. Each step needs the output of the steps before it.
Steps marked **(API)** call the models and need keys; **(hand)** means you fill in a spreadsheet yourself.
If you only want to reproduce the numbers and figures, the section above is enough.

> **Warning:** steps 5, 11 and 17 write new, empty label sheets and **overwrite** the filled
> `calibration_pairs.xlsx`, `validation_sample.xlsx` and `rq2_paraphrase_review.xlsx` in this repository
> without asking. Copy those files elsewhere first if you run these steps.
>
> Steps 1-3 overwrite `data/processed/`, and the analysis steps overwrite the result spreadsheets and figures.
> Steps marked **(API)** cost money. Work in a copy if you want to keep the thesis files unchanged.
> Do not open `validation_sample_key.csv` before you finish step 12: it shows the scorer's verdicts.

| # | Step | Command | Needs / produces |
|---|---|---|---|
| 1 | Sample the questions | `python -m src.data.sample_datasets` | raw files in `data/raw/` -> `data/processed/rq1_*_1000.json` |
| 2 | Standardise them | `python -m src.data.preprocess` | -> `data/processed/standardized/` |
| 3 | Build open-ended MedQA | `python -m src.data.create_open_ended_medqa` | -> `data/processed/rq1_medqa_open_1000.json` |
| 4 | **RQ1:** query both models **(API)** | `python -m src.experiments.rq1_dataset_structure` | -> `results/baseline/*.json` (4 variants x 2 models x 3 runs) |
| 5 | Sample pairs for the scorer threshold | `python -m src.utils.sample_calibration_pairs` | needs step 4 -> `calibration_pairs.xlsx` |
| 6 | Judge the pairs **(hand)** | fill the `your_judgment` column (1 = same meaning, 0 = not, blank = unsure) | |
| 7 | Find the best threshold | `python -m src.utils.calibrate_threshold` | prints the best threshold (0.64 in the thesis; it is set as `THRESHOLD`/`threshold=0.64` in `src/experiments/rq1_analysis.py` and `src/utils/metrics.py`) |
| 8 | RQ1 analysis | `python -m src.experiments.rq1_analysis` | -> `rq1_results.xlsx` |
| 9 | RQ1 extra analyses | `python -m src.experiments.rq1_robustness`, `rq1_subgroup_by_run`, `rq1_threshold_sensitivity`, `rq1_f1` | -> `rq1_robustness.xlsx`, `rq1_subgroup_by_run.xlsx`, `rq1_threshold_sensitivity.xlsx`, `rq1_f1.xlsx` |
| 10 | RQ1 figures | `python -m src.experiments.rq1_figures` | needs steps 8-9 -> `results/figures/rq1_*.png` |
| 11 | Check the scorer on new pairs | `python -m src.utils.sample_validation_pairs` | needs step 5 (excludes those pairs) -> `validation_sample.xlsx`, `validation_sample_key.csv` |
| 12 | Judge the new pairs **(hand)** | fill the `your_judgment` column of `validation_sample.xlsx` | |
| 13 | Evaluate the scorer | `python -m src.utils.evaluate_validation` | agreement with the hand labels (84.8% in the thesis) |
| 14 | **RQ2:** choose the question subset | `python -m src.experiments.rq2_paraphrasing select` | -> `results/rq2/subset_ids.json` |
| 15 | Write the paraphrases **(API)** | `python -m src.experiments.rq2_paraphrasing generate` | -> `results/rq2/paraphrases.json` |
| 16 | Re-apply the automatic checks | `python -m src.experiments.rq2_paraphrasing recheck` | no API calls |
| 17 | Hand-review sheet **(hand)** | `python -m src.experiments.rq2_paraphrasing review`, then fill the sheet | -> `rq2_paraphrase_review.xlsx` (1 = same meaning and facts, 0 = changed) |
| 18 | Query both models on the paraphrases **(API)** | `python -m src.experiments.rq2_paraphrasing run` | -> `results/rq2/<dataset>__<model>.json` |
| 19 | RQ2 analysis | `python -m src.experiments.rq2_analysis` | needs steps 4, 15, 18 (uses the review sheet if present) -> `rq2_results.xlsx` |
| 20 | RQ2 figures | `python -m src.experiments.rq2_figures` | -> `results/figures/rq2_*.png` |
| 21 | **RQ3:** corrupted answer keys | `python -m src.experiments.rq3_label_noise` | needs step 4 (no API calls) -> `rq3_results.xlsx` |
| 22 | RQ3 figures | `python -m src.experiments.rq3_figures` | -> `results/figures/rq3_*.png` |

Optional at any time: `python -m src.utils.check_model_version` prints the exact GPT-4o snapshot behind the model
name (one cheap API call), and `python -m src.experiments.rq2_paraphrasing status` shows RQ2 progress.

## Running the experiments again (needs API keys and costs money)

Repeating the model calls may give different replies: seeds on hosted models are a best effort,
and hosted models can change. RQ1 (24,000 calls) cost about $15.90 on the OpenAI side.

```bash
# RQ1: query both models, 4 dataset variants x 3 runs (seeds 101, 202, 303)
python -m src.experiments.rq1_dataset_structure [--datasets ...] [--models gpt4o llama3] [--limit N] [--max-workers 8]

# RQ2: choose the subset, write and check paraphrases, query both models on them
python -m src.experiments.rq2_paraphrasing select
python -m src.experiments.rq2_paraphrasing generate      # GPT-4o writes 2 paraphrases per question
python -m src.experiments.rq2_paraphrasing recheck       # re-applies the automatic checks (no API calls)
python -m src.experiments.rq2_paraphrasing review        # writes the sheet for the hand review
python -m src.experiments.rq2_paraphrasing run           # query both models on the paraphrases
python -m src.experiments.rq2_paraphrasing status        # progress
```

Each step can be re-run and skips finished work. `--limit N` runs a small test, and `--mock`
tests the whole flow without API calls (mock output goes to `results/rq2_mock/`, never to the real results).

> **Warning:** with the saved replies in place, the query scripts skip finished work and nothing new is asked.
> To query again, work in a **copy** and delete `results/` there. Never delete it in your only copy: the
> saved replies cannot be recreated exactly. `review` above overwrites the filled review sheet.

## How it works

- **Prompts and parsing** (`src/utils/helpers.py`): one shared system prompt and one prompt template per
  question type (multiple choice, yes/no/maybe, open-ended). Every reply must follow
  `Answer: ...` / `Reasoning: ...`, and the answer line is parsed into a label.
- **Models** (`src/models/`): both are called through an OpenAI-compatible client with temperature 0.7,
  a fixed seed per run, at most 300 output tokens (900 for paraphrases) and automatic retries.
- **Open-ended scoring** (`src/utils/metrics.py`): an answer is correct if it matches the gold answer
  after normalisation, **or** its cosine similarity (sentence embeddings) to the gold answer is at least
  the calibrated threshold **0.64**.
- **Consistency**: *exact* = the 3 answers to a question are identical; *semantic* (open-ended only) =
  every pair of the 3 answers has similarity above the threshold.
- **RQ2 change rate**: share of (question, paraphrase, run) answers that differ from the original question's
  answer in the same run; the *noise floor* (change between two runs of the unchanged question) is
  subtracted to get the *excess change*. Each paraphrase is screened by automatic checks (numbers
  preserved, length, no refusal, yes/no stays yes/no) and a sample was reviewed by hand.
- **RQ3**: the stored answers are re-scored against keys with a share of wrong labels, repeated for 100 seeds.
- **Statistics**: McNemar's test for paired comparisons, bootstrap 95% intervals over questions, Holm correction.

## Preparing the data (only needed to rebuild the samples)

The sampled questions are already in `data/processed/`, so this is not needed to reproduce the results.
The raw dataset files are **not** included (they are large and keep their own licences). To rebuild the samples,
place the original files under `data/raw/` as follows:

```
data/raw/medmcqa/dev.json          # MedMCQA (the labelled validation split is sampled)
data/raw/medqa/test.jsonl          # MedQA (USMLE, 4 options)
data/raw/pubmedqa/ori_pqal.json    # PubMedQA, labelled subset (PQA-Labeled)
```

> **Warning:** the commands below overwrite `data/processed/`. If your raw files differ from the ones used in
> the thesis (another release or order), the new samples will not match the saved replies in `results/`.

`src/data/download_datasets.py` and `save_raw_datasets.py` fetch the Hugging Face versions
(`medmcqa`, `GBaker/MedQA-USMLE-4-options-hf`, `pubmed_qa`) for reference. They do **not** create the
three files above, so get those from the original dataset releases. Then:

```bash
python -m src.data.sample_datasets            # 1,000 questions per dataset, seed 42
python -m src.data.preprocess                 # standardised copies in data/processed/standardized/
python -m src.data.create_open_ended_medqa    # MedQA-open: same questions without answer options
python -m src.data.check_datasets             # optional inspection of the datasets
```

With the same raw files these four scripts rebuild exactly the files in `data/processed/`.

## Using a different set of samples

All sampling is seeded, so running the scripts unchanged gives the same samples as in the thesis.
To draw other samples, change the seed:

| Sample | File | Setting (thesis value) |
|---|---|---|
| Questions (1,000 per dataset) | `src/data/sample_datasets.py` | `SEED` (42) |
| RQ2 subset (200 per dataset) | `src/experiments/rq2_paraphrasing.py` | `RQ2_SEED` (42) |
| Calibration pairs | `src/utils/sample_calibration_pairs.py` | `SEED` (42) |
| Validation pairs | `src/utils/sample_validation_pairs.py` | `SEED` (2026) |

For a new set of **questions**:

1. Work in a **copy** of this repository.
2. In the copy, delete the `results/` folder and the three filled label sheets. The query scripts keep finished
   work, so old and new replies would otherwise be mixed.
3. Put the raw dataset files under `data/raw/` (see above).
4. Change `SEED` in `sample_datasets.py` and run steps 1-3 of the pipeline table.
5. Add your API keys, continue from step 4 (this calls both models again and costs money) and label the new sheets.

All 1,000 labelled PubMedQA questions are already used, so that set stays the same; MedQA (1,000 of 1,273)
overlaps heavily, and MedMCQA (1,000 of 4,183) changes most. Results will differ from the thesis.
This procedure has not been tested with a different seed.

## Working with different models

If you want to work with different models, make these changes.

1. Work in a **copy** of this repository and delete the `results/` folder. Replies are saved under the keys
   `gpt4o` and `llama3`, so the scripts would otherwise treat the work as done and keep the old replies.
2. Change `MODEL_NAME`:

   | File | Thesis value | Replace with |
   |---|---|---|
   | `src/models/gpt4o.py` | `gpt-4o-2024-08-06` | another OpenAI chat model |
   | `src/models/llama3.py` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | another chat model available on Together.ai |

3. Check that the new model accepts temperature 0.7, a `seed` and `max_tokens`, and that 300 output tokens are
   enough for an answer. Some reasoning models do not, and then the code in `src/models/` needs changes too.
4. The RQ2 paraphrases are written by the model in the `gpt4o` slot (`PARAPHRASE_MODEL` in
   `src/experiments/rq2_paraphrasing.py`), so replacing that model also changes the paraphraser.
5. Run the pipeline again from step 4 (this calls the models and costs money). The open-ended scorer was
   calibrated on the answers of the thesis models, so judge new label sheets for the new models.
6. Tables and figures still say "GPT-4o" and "Llama 3.3". Change those labels in `src/experiments/`
   (for example in `rq2_figures.py` and `rq3_figures.py`).

> **Warning:** before a full run, test with a few questions in your copy (72 calls for both models) and check
> that the replies in `results/baseline/` contain clear answers:
>
> ```bash
> python -m src.experiments.rq1_dataset_structure --limit 3
> ```

Adding a **third** model needs a new file in `src/models/` and its key in the `MODELS` list of each experiment
and analysis script. Changing models has not been tested.

**Limits to keep in mind:**

- The code supports chat models on **OpenAI** and **Together.ai** only. Models from other providers need a new file in
  `src/models/`.
- The similarity threshold of **0.64** and the hand labels were made for the answers of GPT-4o and Llama 3.3.
  For other models the open-ended scores are less certain until the scorer has been checked again with new labels
  (steps 5-7 and 11-13 of the pipeline).
- Every full run calls the models again and costs money, and the new results will differ from the thesis.

## Hand labels

The open-ended scorer was checked against human judgement. The scripts below create or evaluate the sheets;
the filled sheets are included. The two `sample_...` scripts (and `rq2_paraphrasing review`) **overwrite**
the filled sheets, so back them up before running them.

```bash
python -m src.utils.sample_calibration_pairs   # -> calibration_pairs.xlsx (50 pairs, fill the judgement column by hand)
python -m src.utils.calibrate_threshold        # sweeps thresholds, finds the best (0.64)
python -m src.utils.sample_validation_pairs    # -> validation_sample.xlsx + validation_sample_key.csv (new pairs)
python -m src.utils.evaluate_validation        # agreement of the scorer with the hand labels
python -m src.utils.check_model_version        # prints the exact GPT-4o snapshot behind the alias (one cheap API call)
```

`rq2_paraphrase_review.xlsx` holds the hand review of 53 paraphrases (1 = same meaning and facts, 0 = changed).
All hand labels were made by a single rater who is not a clinician.

## Troubleshooting

| Problem | Cause and fix |
|---|---|
| `No module named src` | Run every command from the project folder, with `python -m ...` (not `python src/...`) |
| `OPENAI_API_KEY is not set` / `TOGETHER_API_KEY is not set` | Only the query steps need keys: create `.env` from `.env.example` and fill in your keys |
| Model not found, or `Unable to access non-serverless model` | Hosted models are retired over time (this already happened to Llama 3 during the thesis). Choose a current model in `src/models/` (see "Working with different models") |
| `429` / rate-limit errors | Lower the load: `--max-workers 2`. Failed calls are retried up to 6 times and finished work is kept |
| `UnicodeEncodeError` on Windows | Happens when output is redirected (for example to a file or an IDE panel) and a data script prints special characters from the datasets. In PowerShell run `$env:PYTHONUTF8 = "1"` first, or start Python with `python -X utf8 -m ...`. With this set, all four `src.data` scripts ran without errors and rebuilt the same files |
| `PermissionError` when a script saves an `.xlsx` file | Close the file in Excel and run the script again |
| `FileNotFoundError` in `src.data.sample_datasets` | The raw dataset files are not included: see "Preparing the data" |
| First run is slow or needs internet | Installing the packages pulls in PyTorch (several GB) and the first scoring run downloads `all-MiniLM-L6-v2` (about 90 MB). `rq1_analysis` alone takes about 5 minutes; all analyses about 20 minutes |
| Warnings about Hugging Face tokens, symlinks or "Loading weights" progress bars | Harmless. A token is not needed for these public datasets and models |
| Last-digit differences from the thesis | Possible with other library versions or processors. Values exactly on a rounding boundary may round the other way. Use Python 3.11 and the pinned `requirements.txt` for the closest match |
| New replies differ from the thesis | Expected: hosted models are not fully repeatable even with a seed. Use the saved replies in `results/` to reproduce the thesis numbers |

## Licence

- **Code** (`src/`): GNU General Public License v3.0, see `LICENSE`.
- **Collected data** (model replies, paraphrases, hand labels and result files): CC BY-SA 4.0, as stated in the thesis.
- **The datasets** (MedMCQA, MedQA, PubMedQA) keep their original licences; `data/processed/` contains samples of them, which are not covered by the licences above.

## Notes

- This repository contains no API keys. `.env`, the virtual environment and the large raw data are excluded by `.gitignore`.
- The thesis text is not part of this repository.
