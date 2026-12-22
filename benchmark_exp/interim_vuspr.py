"""Intermediate VUS-PR for a partial RAFA run (from saved .npy score files).

Usage:
    python interim_vuspr.py RAFA_both [RAFA_densityonly RAFA_distanceonly ...]

Reads benchmark_exp/eval/score/uni/<AD_Name>/*.npy (already-completed series),
recomputes VUS-PR (+ a few rank metrics) per series and prints the mean over
the completed subset. This works mid-run (no final CSV required).
"""
import sys, os
import numpy as np
import pandas as pd

BENCH = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(BENCH, "..")))

from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve  # noqa: E402
from TSB_AD.utils.slidingWindows import find_length_rank  # noqa: E402

DATASET_DIR = os.path.join(BENCH, "..", "Datasets", "TSB-AD-U")
FILE_LIST_CSV = os.path.join(BENCH, "..", "Datasets", "File_List", "TSB-AD-U-Eva.csv")
SCORE_DIR = os.path.join(BENCH, "eval", "score", "uni")


def _fast_metrics(s, label, slidingWindow):
    """Only the threshold-free metrics (fast). Skips oracle-threshold F1 scans."""
    grader = basic_metricor()
    AUC_PR = grader.metric_PR(label, s)
    AUC_ROC = grader.metric_ROC(label, s)
    _, _, _, _, _, _, VUS_ROC, VUS_PR = generate_curve(
        label.astype(int), s, slidingWindow, "opt", 250)
    return {"VUS-PR": VUS_PR, "VUS-ROC": VUS_ROC, "AUC-PR": AUC_PR, "AUC-ROC": AUC_ROC}


def _report(ad_name, file_list):
    rows = 0
    vals = []
    for filename in file_list:
        score_path = os.path.join(SCORE_DIR, ad_name, filename.split(".")[0] + ".npy")
        if not os.path.exists(score_path):
            continue
        s = np.load(score_path).astype(np.float64)
        df = pd.read_csv(os.path.join(DATASET_DIR, filename)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df["Label"].astype(int).to_numpy()
        slidingWindow = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        vals.append(_fast_metrics(s, label, slidingWindow))
        rows += 1
    if not vals:
        print(f"{ad_name:<20} no completed series yet (0/{len(file_list)})")
        return
    d = pd.DataFrame(vals)
    cols = [c for c in ["VUS-PR", "VUS-ROC", "AUC-PR", "AUC-ROC"] if c in d.columns]
    line = "  ".join(f"{c}={d[c].mean():.4f}" for c in cols)
    print(f"{ad_name:<20} n={rows}/{len(file_list)}   {line}", flush=True)


def main():
    names = sys.argv[1:] or ["RAFA_both", "RAFA_densityonly", "RAFA_distanceonly"]
    file_list = pd.read_csv(FILE_LIST_CSV)["file_name"].tolist()
    for name in names:
        _report(name, file_list)


if __name__ == "__main__":
    main()