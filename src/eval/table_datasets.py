"""Dataset table of the paper (overleaf/tables/datasets.tex), computed from the split files in data/splits
and the leakage report runs/analysis/leakage.json. Re-run after make_splits.py."""
import collections
import csv
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SPLITS = os.path.join(ROOT, "data", "splits")
OUT = os.path.join(ROOT, "overleaf", "tables", "datasets.tex")

# name, split stem, modality, evaluation protocol, pre-training pool used in this study
ROWS = [
    ("HyperKvasir", "hk__g5_16", "Gastroscopy, colonoscopy", "Grouped 5-fold", "Images + video frames"),
    ("Kvasir-Capsule", "kc__vg2", "Capsule endoscopy", "Patient-grouped 2-fold", "Video frames (24 videos)"),
    ("GastroVision", "gv__g5", "Gastroscopy, colonoscopy", "Grouped 5-fold", "--"),
    ("Kvasir v2", "kv2__g5", "Gastroscopy, colonoscopy", "Grouped 5-fold", "--"),
    ("UCF101", "ucf__s1", "Natural video", "Official split 1", "Video frames"),
]


def stats(stem):
    info = json.load(open(os.path.join(SPLITS, stem + ".json")))
    lab = [int(r["label"]) for r in csv.DictReader(open(os.path.join(SPLITS, stem + ".csv"))) if int(r["label"]) >= 0]
    cnt = sorted(collections.Counter(lab).values())
    return len(info["classes"]), len(lab), cnt[-1] / cnt[0]


def fmt(n):
    return f"{n:,}".replace(",", "{,}")


def main():
    lines = [r"\begin{table*}[!t]",
             r"\caption{Datasets used in this study. Images: labelled images or frames used for evaluation; "
             r"IR: imbalance ratio (largest / smallest class).}",
             r"\label{tab:datasets}",
             r"\centering\footnotesize",
             r"\begin{tabular}{@{}lllrrrl@{}}",
             r"\toprule",
             r"Dataset & Modality & Evaluation protocol & Classes & Images & IR & Pre-training pool \\",
             r"\midrule"]
    for name, stem, mod, prot, pool in ROWS:
        if not os.path.exists(os.path.join(SPLITS, stem + ".json")):
            print("skip (no split yet):", stem)
            continue
        c, n, ir = stats(stem)
        lines.append(f"{name} & {mod} & {prot} & {c} & {fmt(n)} & {ir:.1f} & {pool} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
