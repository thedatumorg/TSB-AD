"""Debug RAFA on one HARD series: write the in-radius neighbour counts to a file.

Replays the exact production pipeline (RAFA.fit: window -> zscore -> HNSW
ingest -> radius calibration -> count-based scoring) on the worst series in
the current RAFA_ZS partial run, then writes to a file:

  * which series it is (name + path),
  * the calibrated radius and the AVERAGE in-radius count
    (avg_samples_in_radius — the normalised baseline),
  * the ANOMALY window count and the NORMAL window count (label-based),
  * the detector-side split (windows scored anomalous vs normal),
  * mean in-radius count inside anomaly vs normal windows (the core
    question: do anomaly windows actually look sparser?).

Output: /home/jpvilla1990/TSB-AD/rafa_debug_counts.txt

Usage:
    ./.venv/bin/python debug_rafa_hard_series.py [percentile]

percentile (default 5): the percentile of the kNN distance sample used as
the radius, matching RAFA's ``expected_anomaly_rate = p/100``.
"""
from __future__ import annotations

import sys
import time

sys.path.insert(0, "/home/jpvilla1990/TSB-AD")

import numpy as np
import pandas as pd

from TSB_AD.models.RAFA import RAFA
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.evaluation.metrics import get_metrics

REPO = "/home/jpvilla1990/TSB-AD"

# Hard series = lowest VUS-PR in benchmark_exp/eval/metrics/uni/RAFA_ZS.csv
# (0.000405), i.e. the hardest series completed so far in this run.
SERIES = "117_WSD_id_89_WebService_tr_3251_1st_3351.csv"
PCT = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
OUT_FILE = f"{REPO}/rafa_debug_counts_P{PCT:g}.txt"

# HP exactly as in TSB_AD/HP_list.py (RAFA_ZS)
W = 64          # slidingWindow
K = 100         # n_neighbors
CALIB = 1000    # calib_samples
MARGIN = 20     # margin


def main():
    path = f"{REPO}/Datasets/TSB-AD-U/{SERIES}"
    df = pd.read_csv(path)
    X = df["Data"].values.astype(np.float64)
    y = df["Label"].values.astype(int)

    n = len(X)
    n_anom_ts = int(y.sum())
    n_norm_ts = n - n_anom_ts
    first = int(np.argmax(y)) if n_anom_ts else -1
    last = int(n - 1 - np.argmax(y[::-1])) if n_anom_ts else -1

    t0 = time.time()
    clf = RAFA(slidingWindow=W, n_neighbors=K,
               calib_samples=CALIB, margin=MARGIN,
               expected_anomaly_rate=PCT / 100.0)
    clf.fit(X)
    dt = time.time() - t0

    Z, idx = clf._window_and_zscore(X)
    M = Z.shape[0]
    radius = clf._calib["radius"]
    avg_count = clf._calib["avg_samples_in_radius"]
    s_in_r = clf._s_in_r                       # per-window in-radius counts
    win_score = np.maximum(1.0 - s_in_r / avg_count, 0.0)

    # Label-based window split (window = anomalous if ANY timestep is anomalous)
    win_is_anom = np.array([y[idx[i]:idx[i] + W].any() for i in range(M)])
    anom_i = np.where(win_is_anom)[0]
    norm_i = np.where(~win_is_anom)[0]

    # Detector-side split
    det_anom = int((win_score > 0).sum())
    det_norm = M - det_anom

    def stats(arr):
        if len(arr) == 0:
            return "n=0 (none)"
        c = s_in_r[arr]
        return (f"n={len(arr):>6}  in-radius count "
                f"mean={c.mean():8.2f}  median={np.median(c):7.2f}  "
                f"min={c.min():5.0f}  max={c.max():5.0f}  "
                f"zero-count={int((c == 0).sum())}  "
                f"| score mean={win_score[arr].mean():.4f}")

    sep = "=" * 78
    lines = [
        sep,
        "RAFA debug — in-radius neighbour counts on one HARD series",
        sep,
        f"Series file        : {SERIES}",
        f"Series path        : {path}",
        f"Series length n    : {n} timesteps",
        f"Ground-truth       : anomaly timesteps = {n_anom_ts} "
        f"(span {first}..{last}, rate {n_anom_ts / n:.5f}) | "
        f"normal timesteps = {n_norm_ts}",
        f"HP                 : W={W}, k={K}, calib_samples={CALIB}, "
        f"margin={MARGIN}, expected_anomaly_rate={clf.expected_anomaly_rate}",
        f"Windows M          : {M} (stride "
        f"{'1' if M == n - W + 1 else 'capped'})",
        "",
        "--- CALIBRATION ---",
        f"radius (squared L2, P{PCT:g} of kNN sample) : {radius:.4f}",
        f"AVG COUNT (avg_samples_in_radius, full collection) : {avg_count:.4f}",
        "",
        "--- WINDOW COUNTS (label-based) ---",
        f"TOTAL windows      : {M}",
        f"ANOMALY windows    : {len(anom_i)}   (overlap >=1 ground-truth anomaly)",
        f"NORMAL windows     : {len(norm_i)}   (fully clean)",
        "",
        "--- WINDOW COUNTS (detector-scored) ---",
        f"scored ANOMALOUS (score > 0) : {det_anom}",
        f"scored NORMAL  (score == 0)  : {det_norm}",
        "",
        "--- IN-RADIUS COUNT BY CLASS ---",
        f"ANOMALY windows  : {stats(anom_i)}",
        f"NORMAL  windows  : {stats(norm_i)}",
        "",
        "--- SEPARATION ---",
        f"count gap (normal_mean - anom_mean) : "
        f"{(s_in_r[norm_i].mean() if len(norm_i) else float('nan')) - (s_in_r[anom_i].mean() if len(anom_i) else float('nan')):.4f}",
        f"anomalous windows with count >= collection avg: "
        f"{int((s_in_r[anom_i] >= avg_count).sum())} / {len(anom_i)}",
        f"normal    windows with count >= collection avg: "
        f"{int((s_in_r[norm_i] >= avg_count).sum())} / {len(norm_i)}",
        "",
        f"fit() wall time    : {dt:.1f}s",
        sep,
    ]
    # Benchmark metrics (same call Run_Detector_U.py makes)
    try:
        sw = find_length_rank(X.reshape(-1, 1), rank=1) or 1
        res = get_metrics(clf.decision_scores_, y, slidingWindow=sw)
        lines += ["--- BENCHMARK METRICS (oracle threshold, same as runner) ---"]
        for k in ("VUS-PR", "AUC-PR", "AUC-ROC", "Standard-F1", "PA-F1",
                  "Event-based-F1"):
            if k in res:
                lines.append(f"{k:<18}: {res[k]:.6f}")
        lines.append(sep)
    except Exception as exc:  # noqa: BLE001
        lines.append(f"metrics failed: {exc!r}")
    text = "\n".join(lines) + "\n"
    with open(OUT_FILE, "w") as f:
        f.write(text)
    print(text)
    print(f"[written to {OUT_FILE}]")

    clf.close()


if __name__ == "__main__":
    main()
