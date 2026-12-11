"""RQ1 supplement: macro-averaged F1 on the datasets with a fixed label set.

Reads the stored baseline answers (no API calls) and writes rq1_f1.xlsx.
Open-ended MedQA is not included: its answers are free text, so there is no
fixed label set over which a macro average would be meaningful.

Run from the project folder:
    python -m src.experiments.rq1_f1
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.experiments.rq1_analysis import get_run_arrays, load_results
from src.utils.helpers import normalize_text

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS = ["medmcqa", "medqa", "pubmedqa"]
MODELS = ["gpt4o", "llama3"]


def macro_f1(preds, golds):
    p = [normalize_text(x) if x is not None else "__none__" for x in preds]
    g = [normalize_text(x) for x in golds]
    # average only over the real answer labels; an unparseable reply is a wrong
    # prediction but does not count as an extra label of its own
    return f1_score(g, p, labels=sorted(set(g)), average="macro", zero_division=0)


def main():
    rows, per_class = [], []
    for ds in DATASETS:
        for m in MODELS:
            records = load_results(ds, m)
            f1s, accs = [], []
            for run in range(3):
                preds, golds, _ = get_run_arrays(records, run)
                f1s.append(macro_f1(preds, golds))
                accs.append(np.mean([normalize_text(p) == normalize_text(g) if p is not None else False
                                     for p, g in zip(preds, golds)]))
                if ds == "pubmedqa":
                    labels = ["yes", "no", "maybe"]
                    p = [normalize_text(x) if x is not None else "__none__" for x in preds]
                    g = [normalize_text(x) for x in golds]
                    for lab, v in zip(labels, f1_score(g, p, labels=labels, average=None, zero_division=0)):
                        per_class.append({"dataset": ds, "model": m, "run": run, "label": lab, "f1": v})
            rows.append({"dataset": ds, "model": m, "n_items": len(records),
                         "macro_f1_mean": np.mean(f1s), "macro_f1_sd": np.std(f1s, ddof=1),
                         "macro_f1_run0": f1s[0], "macro_f1_run1": f1s[1], "macro_f1_run2": f1s[2],
                         "accuracy_mean": np.mean(accs)})
    summ = pd.DataFrame(rows)
    pc = pd.DataFrame(per_class).groupby(["dataset", "model", "label"], as_index=False)["f1"].mean()
    out = os.path.join(ROOT, "rq1_f1.xlsx")
    with pd.ExcelWriter(out) as w:
        summ.to_excel(w, sheet_name="Macro_F1", index=False)
        pc.to_excel(w, sheet_name="PubMedQA_per_class", index=False)
        pd.DataFrame({"note": [
            "Macro-F1 is the unweighted mean of the per-label F1 scores, computed per run and averaged over the 3 runs.",
            "An unparseable reply counts as a wrong prediction but is not averaged as a label of its own (labels = the gold label set).",
            "Open-ended MedQA is not included (free-text answers, no fixed label set).",
            "Accuracy_mean should equal the accuracy in rq1_results.xlsx (check).",
        ]}).to_excel(w, sheet_name="Notes", index=False)
    print(summ.round(4).to_string())
    print(pc.round(3).to_string())


if __name__ == "__main__":
    main()
