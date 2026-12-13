"""Debug RAFA's per-window in-radius neighbour counts on a low-scoring series.

Replays RAFA.fit() step by step (windowing -> zscore -> ingest ->
calibrate -> score) and, for a sample of anomaly/normal windows, prints:

  * the count of genuine neighbours within the calibrated radius (what the
    detector actually uses, via HNSW),
  * the *exact* brute-force count (to expose HNSW recall gaps),
  * the distance of the nearest genuine neighbour vs the radius,
  * the resulting score.

Usage:
    ./.venv/bin/python debug_rafa_counts.py [series.csv]
"""
from __future__ import annotations

import sys
import tempfile

sys.path.insert(0, "/home/jpvilla1990/TSB-AD")

import numpy as np
import pandas as pd

from TSB_AD.models.RAFA import RAFA
from TSB_AD.models.vector_db import VectorDB

REPO = "/home/jpvilla1990/TSB-AD"

# --- HP exactly as in TSB_AD/HP_list.py (RAFA_ZS) -----------------------
W = 64          # slidingWindow
K = 100         # n_neighbors
CALIB = 1000    # calib_samples
MARGIN = 20     # margin


def exact_count(Z, idx, i, radius):
    """Exact # genuine neighbours (|start diff| >= W, j != i) within radius."""
    Zf = np.ascontiguousarray(Z, dtype=np.float64)
    nrm = (Zf ** 2).sum(axis=1)
    d2 = np.maximum(nrm[i] + nrm - 2.0 * (Zf @ Zf[i]), 0.0)
    genuine = (np.arange(len(idx)) != i) & (np.abs(idx - idx[i]) >= W)
    d2 = d2[genuine]
    return int((d2 <= radius).sum()), float(d2.min()) if d2.size else float("nan")


def main():
    series = sys.argv[1] if len(sys.argv) > 1 else \
        "022_NAB_id_22_Facility_tr_1007_1st_2980.csv"
    path = series if "/" in series else f"{REPO}/Datasets/TSB-AD-U/{series}"
    df = pd.read_csv(path)
    X = df["Data"].values.astype(np.float64)
    y = df["Label"].values.astype(int)

    n_anom = int(y.sum())
    span = (int(np.argmax(y)) if n_anom else 0,
            int(len(y) - 1 - np.argmax(y[::-1])) if n_anom else 0)
    print(f"Series           : {series}")
    print(f"Length           : {len(X)}")
    print(f"Anomaly timesteps: {n_anom}  (span {span[0]}..{span[1]}, "
          f"rate {n_anom/len(X):.4f})")
    print(f"HP               : W={W}, k={K}, calib_samples={CALIB}, margin={MARGIN}")

    # --- Step 1: window + zscore (same call fit() makes) ----------------
    clf = RAFA(slidingWindow=W, n_neighbors=K,
               calib_samples=CALIB, margin=MARGIN)
    Z, idx = clf._window_and_zscore(X)
    M = Z.shape[0]
    print(f"\nWindows M        : {M} (stride=1)" if M == len(X) - W + 1
          else f"\nWindows M        : {M} (strided)")

    # --- Step 2: ingest into chroma --------------------------------------
    db_dir = tempfile.mkdtemp(prefix="dbg_rafa_")
    db = VectorDB(path=db_dir)
    db.set_collection(name="dbg")
    db.ingest(Z)

    # --- Step 3: calibrate ----------------------------------------------
    radius, avg_count = clf._calibrate(Z, idx)
    print("\n=== CALIBRATION (fit-time reference) ===")
    print(f"radius (squared L2, P50 of kNN sample) : {radius:.4f}")
    print(f"avg_samples_in_radius                  : {avg_count:.2f}")
    print(f"k (calibration neighbours per row)     : {K}")
    print(f"k_fetch used at scoring time           : "
          f"{max(K, min(K + 2*W + MARGIN, M))}")
    # --- Step 4: score (HNSW-based, what the detector uses) -------------
    k_fetch = max(K, min(K + 2 * W + MARGIN, M))
    ids, dists = db.query_batch(Z, k_fetch)

    counts = np.zeros(M, dtype=np.float64)
    n_genuine = np.zeros(M, dtype=np.int64)
    for i in range(M):
        mask = (ids[i] >= 0) & np.isfinite(dists[i])
        cand = ids[i][mask]
        d = dists[i][mask]
        if cand.size == 0:
            continue
        genuine = (cand != i) & (np.abs(cand - i) >= W)
        d = d[genuine]
        n_genuine[i] = d.size
        counts[i] = (d <= radius).sum()
    scores = np.maximum(1.0 - counts / avg_count, 0.0)

    # --- Step 5: classify windows by labels ------------------------------
    win_is_anom = np.array([y[idx[i]:idx[i] + W].any() for i in range(M)])
    anom_i = np.where(win_is_anom)[0]
    norm_i = np.where(~win_is_anom)[0]
    print(f"\nWindows: {M} total | {len(anom_i)} overlapping anomaly "
          f"| {len(norm_i)} fully normal")

    def pick(idx_arr, n=10):
        if len(idx_arr) <= n:
            return idx_arr
        pos = np.linspace(0, len(idx_arr) - 1, n).astype(int)
        return idx_arr[pos]

    print("\n=== PER-WINDOW DETAIL (10 anomalous + 10 normal) ===")
    hdr = (f"{'LB':<5} {'win_start':>9} {'d2_nearest':>12} {'radius':>9} "
           f"{'cnt_HNSW':>9} {'cnt_exact':>10} {'score':>7}")
    print(hdr)
    print("-" * len(hdr))
    for tag, arr in (("ANOM", pick(anom_i)), ("NORM", pick(norm_i))):
        for i in arr:
            e_count, e_nearest = exact_count(Z, idx, i, radius)
            flag = " <== HNSW<EXACT" if e_count > counts[i] else ""
            print(f"{tag:<5} {idx[i]:>9} {e_nearest:>12.2f} {radius:>9.2f} "
                  f"{counts[i]:>9.0f} {e_count:>10} {scores[i]:>7.4f}{flag}")
        if tag == "ANOM":
            print("-" * len(hdr))


    # --- Step 6: aggregate stats -----------------------------------------
    print("\n=== AGGREGATE ===")
    for tag, arr in (("ANOM windows", anom_i), ("NORM windows", norm_i)):
        c = counts[arr]
        print(f"{tag:<13}: n={len(arr):>6}  count_in_radius "
              f"mean={c.mean():7.2f} median={np.median(c):7.2f} "
              f"min={c.min():5.0f} max={c.max():5.0f}  |  score "
              f"mean={scores[arr].mean():.3f}  "
              f"frac_score>0={(scores[arr] > 0).mean():.3f}")
    capped = int((n_genuine < k_fetch).sum())
    print(f"windows where HNSW returned fewer than k_fetch candidates "
          f"after overlap filter: {capped}/{M}")

    # exact counts for ALL anomaly windows (brute force, one row at a time)
    if len(anom_i) <= 4000:
        ec = np.array([exact_count(Z, idx, i, radius)[0] for i in anom_i])
        hc = counts[anom_i]
        gap = int((ec > hc).sum())
        print(f"exact-vs-HNSW count gap on anomaly windows: {gap}/{len(anom_i)} "
              f"(HNSW undercounts) | exact count "
              f"mean={ec.mean():.2f} vs HNSW mean={hc.mean():.2f}")

    db.close()
    import shutil
    shutil.rmtree(db_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
