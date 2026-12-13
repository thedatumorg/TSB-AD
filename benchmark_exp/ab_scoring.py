# -*- coding: utf-8 -*-
"""A/B scoring harness for RAFA.

Builds the expensive core ONCE per series (z-scored windows + kNN genuine
neighbour distances, squared-L2), then reuses it to score several transforms
and reports VUS-PR / AUC-PR for each.  The committed v3.5 transform
(``1 - density/avg`` with ``density = (d_k <= radius) / k_use``) is included
so the comparison is apples-to-apples on the SAME neighbours.

Hypothesis under test: the score is DISCRETE in v3.5 (only ~k levels, k=100)
so ties collapse the precision-recall curve.  A CONTINUOUS signal built from
the same genuine-neighbor distances (raw k-th distance, mean, percentile
rank) should rank strictly better on AUC-PR / VUS-PR.

Run from the repo root:
    PYTHONPATH=. python benchmark_exp/ab_scoring.py [--n 12] [--k 100]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from TSB_AD.models.RAFA import RAFA
from TSB_AD.models.vector_db import VectorDB
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                       "../Datasets/TSB-AD-U"))


def load_series(path):
    df = pd.read_csv(path).dropna()
    data = df.iloc[:, 0:-1].values.astype(float).reshape(-1)
    label = df["Label"].astype(int).to_numpy()
    return data, label


def build_core(data, k, W, calib_samples=1000, margin=20):
    """Return (genuine_d, radius, idx). genuine_d[i] is the array of genuine
    neighbour squared-L2 distances for window i (excluding self and |dt| < W).
    Mirrors RAFA._window_and_zscore / _calibrate / the query in _score_windows.
    """
    tmp = RAFA(slidingWindow=W, n_neighbors=k, margin=margin)
    Z, idx = tmp._window_and_zscore(data)
    M = Z.shape[0]
    db_dir = None
    try:
        import tempfile
        db_dir = tempfile.mkdtemp(prefix="ab_")
        db = VectorDB(path=db_dir)
        db.set_collection(name="abcol", search_ef=max(1024, 2 * k))
        db.ingest(Z)
        radius = tmp._calibrate(Z)
        k_fetch = max(k, min(k + 2 * W + margin, M))
        ids, dists = db.query_batch(Z, k_fetch)
        rows = np.arange(M)
        genuine_d = []
        for i in range(M):
            cand = ids[i]
            d = dists[i]
            mask = (cand >= 0) & np.isfinite(d)
            cand = cand[mask].astype(np.int64)
            d = d[mask]
            genuine = (cand != i) & (np.abs(cand - i) >= W)
            genuine_d.append(d[genuine])
        return genuine_d, float(radius), idx
    finally:
        try:
            db.close()
        except Exception:
            pass
        if db_dir is not None:
            import shutil
            shutil.rmtree(db_dir, ignore_errors=True)


def fold_to_timeline(win_score, idx, n, W):
    timeline = np.zeros(n, dtype=np.float64)
    for r, i in enumerate(idx):
        lo = i
        hi = min(i + W, n)
        timeline[lo:hi] = np.maximum(timeline[lo:hi], win_score[r])
    return timeline


def score_variant(name, genuine_d, radius, k):
    """Return per-window scores for a given transform."""
    M = len(genuine_d)
    out = np.zeros(M)
    for i in range(M):
        d = np.asarray(genuine_d[i], dtype=np.float64)
        if d.size == 0:
            continue
        k_use = min(k, d.size)
        dk = np.partition(d, k_use - 1)[:k_use]
        if name == "V35":
            out[i] = (dk <= radius).sum() / k_use          # density (pre-avg)
        elif name == "KNN":
            out[i] = np.max(dk)                              # k-th nearest (sq L2)
        elif name == "MEAN":
            out[i] = np.mean(dk)
        elif name == "LOG":
            out[i] = np.log1p(np.max(dk))
        elif name == "RATIO":
            out[i] = np.max(dk) / max(radius, 1e-9)
        elif name == "ALLMEAN":
            out[i] = np.mean(d)
        else:
            raise ValueError(name)
    if name == "V35":
        avg = out.mean()
        if avg < 1e-12:
            return np.ones(M)
        s = 1.0 - out / avg
        return np.where(np.isfinite(s), s, 1.0)
    return out


def process_one(fname, k, W, variants):
    """Score one series with all variants. Returns (fname, per-variant metrics,
    n_unique_v35_levels) or None if the series is too short."""
    path = os.path.join(DATA_DIR, fname)
    try:
        data, label = load_series(path)
    except Exception:
        return None
    n = data.shape[0]
    if n < 2 * W:
        return None
    slidingWindow = find_length_rank(data.reshape(-1, 1), rank=1)
    t0 = time.time()
    genuine_d, radius, idx = build_core(data, k, W)
    build_t = time.time() - t0
    M = len(genuine_d)
    v35w = score_variant("V35", genuine_d, radius, k)
    n_levels = int(len(np.unique(v35w)))

    per = {}
    for v in variants:
        try:
            win = score_variant(v, genuine_d, radius, k)
            timeline = fold_to_timeline(win, idx, n, W)
            timeline = np.where(np.isfinite(timeline), timeline, 0.0)
            if timeline.std() < 1e-12:
                timeline = timeline + np.linspace(0, 1, n) * 1e-6
            pred = timeline > (np.mean(timeline) + 3 * np.std(timeline))
            m = get_metrics(timeline, label, slidingWindow=slidingWindow,
                            pred=pred)
            per[v] = {key: (float(m[key]) if m.get(key) is not None
                            and np.isfinite(m[key]) else None)
                      for key in ("VUS-PR", "AUC-PR", "AUC-ROC")}
        except Exception as e:  # noqa: BLE001
            import traceback
            print(f"  {fname} {v} ERROR: {e!r}"[:120], flush=True)
            if os.environ.get("AB_DEBUG"):
                traceback.print_exc()
            per[v] = {key: None for key in ("VUS-PR", "AUC-PR", "AUC-ROC")}
    info = f"n={n:6d} M={M:6d} rad={radius:8.3f} v35lvl={n_levels:3d} " \
           f"build={build_t:5.1f}s"
    print(f"[worker] {fname:55s} {info}", flush=True)
    return fname, per, n_levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--W", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    files = sorted(os.listdir(DATA_DIR))
    files = [f for f in files if f.endswith(".csv")][:args.n]
    variants = ["V35", "KNN", "MEAN", "LOG", "RATIO", "ALLMEAN"]
    print(f"Testing {len(files)} series, k={args.k}, W={args.W}, "
          f"workers={args.workers}", flush=True)
    for f in files:
        print("  ", f)

    agg = {v: {"VUS-PR": [], "AUC-PR": [], "AUC-ROC": []} for v in variants}
    if args.workers <= 1:
        results = [process_one(f, args.k, args.W, variants) for f in files]
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=args.workers, backend="loky",
                           max_nbytes=None, return_as="list")(
            delayed(process_one)(f, args.k, args.W, variants)
            for f in files)

    n_level_hist = {}
    for res in results:
        if res is None:
            continue
        fname, per, n_levels = res
        n_level_hist[n_levels] = n_level_hist.get(n_levels, 0) + 1
        for v in variants:
            if v not in per:
                continue
            for key in ("VUS-PR", "AUC-PR", "AUC-ROC"):
                val = per[v][key]
                if val is not None:
                    agg[v][key].append(val)

    n_valid = sum(1 for r in results if r is not None)
    print(f"\n=== MEAN over {n_valid} series (VUS-PR | AUC-PR | AUC-ROC) ===")
    print(f"{'variant':10s} {'VUS-PR':>10s} {'AUC-PR':>10s} {'AUC-ROC':>10s} {'n':>4s}")
    for v in variants:
        a = agg[v]
        if len(a["VUS-PR"]):
            print(f"{v:10s} {np.mean(a['VUS-PR']):10.4f} "
                  f"{np.mean(a['AUC-PR']):10.4f} {np.mean(a['AUC-ROC']):10.4f} "
                  f"{len(a['VUS-PR']):4d}")
        else:
            print(f"{v:10s}      (no valid series)")

    print("\nV35 unique-level histogram (discreteness check):")
    for lvl, cnt in sorted(n_level_hist.items()):
        print(f"  levels={lvl:4d}  series={cnt}")


if __name__ == "__main__":
    main()