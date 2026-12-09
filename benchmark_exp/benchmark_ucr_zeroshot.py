# -*- coding: utf-8 -*-
"""RAFA zero-shot TSB-AD run using the WHOLE UCR corpus as the retrieval DB.

Design (per requirements):
* NO per-file fit.  The main vector DB is built once from a pool of <=10000
  sliding windows sampled **randomly across the UCR sub-datasets** of TSB-AD-U.
  Every ingested window stores its ``norm_mean`` / ``norm_std`` and a
  distance-only ``anomaly_score`` (RAFA._ingest_main).
* The main DB stays on disk (persistent) for the entire benchmark.
* Inference is run over every TSB-AD-U eval file against that persistent DB.
  Only the self-updating *auxiliar* collection is deleted between files
  (RAFA.close_aux); the UCR main DB is kept intact.
"""
import argparse
import logging
import os
import random
import time

import numpy as np
import pandas as pd

from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.models.RAFA import RAFA
from TSB_AD.models.feature import Window
from TSB_AD.utils.slidingWindows import find_length_rank

seed = 2024
random.seed(seed)
np.random.seed(seed)


def _random_windows(path, W, take, rng):
    """Return `take` uniformly random sliding windows from one CSV file."""
    df = pd.read_csv(path).dropna()
    x = df.iloc[:, 0:-1].values.astype(float).ravel()
    if len(x) < W:
        return None
    wins = np.asarray(Window(window=W).convert(x), dtype=float)
    choice = rng.choice(len(wins), size=take, replace=False)
    return wins[choice]


def build_ucr_pool(dataset_dir, ucr_files, W, max_windows=10000,
                   per_file_cap=200, seed=2024):
    """Fill a pool with exactly max_windows sliding windows from the UCR files.

    While the pool is not full: go through the UCR files in random order and
    take up to per_file_cap random windows from each one.  Keeps going until
    len(pool) == max_windows (the UCR corpus has ~45k candidate windows at
    cap=200, so one pass normally suffices).
    """
    rng = np.random.default_rng(seed)
    pool = []
    passes = 0
    while len(pool) < max_windows and passes < 10:
        passes += 1
        order = list(ucr_files)
        rng.shuffle(order)
        for fname in order:
            if len(pool) >= max_windows:
                break
            need = max_windows - len(pool)
            try:
                chunk = _random_windows(os.path.join(dataset_dir, fname),
                                       W, min(need, per_file_cap), rng)
            except Exception:
                continue
            if chunk is not None:
                pool.append(chunk)
    arr = np.vstack(pool)[:max_windows]
    if len(arr) < max_windows:
        raise RuntimeError(
            f"UCR pool under-filled: {len(arr)}/{max_windows} windows "
            f"(not enough candidate windows in {len(ucr_files)} UCR files?)")
    return arr


def main():
    parser = argparse.ArgumentParser(description="RAFA zero-shot UCR TSB-AD-U")
    parser.add_argument('--dataset_dir', type=str, default='../Datasets/TSB-AD-U/')
    parser.add_argument('--file_list', type=str, default='../Datasets/File_List/TSB-AD-U-Eva.csv')
    parser.add_argument('--score_dir', type=str, default='eval/score/uni/RAFA_UCR_ZS')
    parser.add_argument('--save_dir', type=str, default='eval/metrics/uni/')
    parser.add_argument('--db_dir', type=str, default='eval/db/RAFA_UCR_main')
    parser.add_argument('--max_windows', type=int, default=10000)
    args = parser.parse_args()

    W = 100  # RAFA slidingWindow (Optimal_Uni_algo_HP_dict['RAFA'])
    os.makedirs(args.score_dir, exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    logging.basicConfig(
        filename=f'{args.score_dir}/000_run_RAFA_UCR_ZS.log',
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s')

    # ---- 1. main DB source: the UCR sub-datasets of TSB-AD-U ---------------
    all_files = os.listdir(args.dataset_dir)
    ucr_files = sorted(f for f in all_files if f.endswith('.csv') and '_UCR_' in f)
    print(f'UCR files found: {len(ucr_files)} (of {len(all_files)})')
    assert len(ucr_files) > 0, 'No UCR files found in dataset_dir'

    print('Building UCR window pool ...')
    t0 = time.time()
    windows = build_ucr_pool(args.dataset_dir, ucr_files, W,
                             max_windows=args.max_windows, seed=seed)
    print(f'UCR pool: {windows.shape} windows in {time.time()-t0:.1f}s')

    # ---- 2. build the persistent main DB (ingestion only, no inference) ----
    clf = RAFA(slidingWindow=W, n_neighbors=1, max_distance=1.0, n_jobs=1,
               database_max_distance=1.5, max_size_collection=1_000_000,
               k_auxiliar_db=1, contamination=0.1)
    import json
    marker = os.path.join(args.db_dir, 'RAFA_ucr_ready.json')
    if os.path.exists(marker):
        with open(marker) as f:
            meta = json.load(f)
        print(f'Main DB already built ({meta["n_windows"]} windows) at {args.db_dir}; reusing.')
        from TSB_AD.models.vector_db import VectorDB
        clf._main_db = VectorDB(path=args.db_dir)
        clf._main_db.setCollection("RAFA", "main_ucr")
        clf._main_path = os.path.abspath(args.db_dir)
        clf._run_id = "ucr"
        clf._main_ids = clf._main_db.getIds()  # keep self-exclusion valid (e.g. UCR files in eval set)
        clf._closed = False
    else:
        t0 = time.time()
        clf.build_database(windows, args.db_dir)
        print(f'Main DB built at {args.db_dir} in {time.time()-t0:.1f}s')
        with open(marker, 'w') as f:
            json.dump({'n_windows': int(windows.shape[0]), 'slidingWindow': W}, f)

    # ---- 3. inference over the full TSB-AD-U eval set ----------------------
    file_list = pd.read_csv(args.file_list)['file_name'].values
    print(f'Eval files: {len(file_list)}')

    write_csv = []
    col_w = None
    for filename in file_list:
        npy_path = os.path.join(args.score_dir, filename.split('.')[0] + '.npy')
        if os.path.exists(npy_path):
            continue
        print(f'Processing: {filename}')
        file_path = os.path.join(args.dataset_dir, filename)
        df = pd.read_csv(file_path).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        series = data[:, 0].reshape(-1, 1)
        slidingWindow = find_length_rank(series, rank=1)

        t1 = time.time()
        score = clf.decision_function(series)
        run_time = time.time() - t1
        np.save(npy_path, score)
        clf.close_aux()  # drop self-updating aux; KEEP the persistent UCR main DB

        try:
            res = get_metrics(score, label, slidingWindow=slidingWindow)
            list_w = list(res.values())
        except Exception:
            list_w = [0] * 9
        list_w.insert(0, run_time)
        list_w.insert(0, filename)
        write_csv.append(list_w)

        if col_w is None:
            col_w = list(res.keys())
            col_w.insert(0, 'Time')
            col_w.insert(0, 'file')
        pd.DataFrame(write_csv, columns=col_w).to_csv(
            f'{args.save_dir}/RAFA_UCR_ZS.csv', index=False)
        logging.info(f'{filename} | {run_time:.1f}s | len={len(label)} | '
                     f'VUS-PR={res.get("VUS-PR", float("nan")):.4f}')

    # keep the persistent main DB for reuse; do NOT delete it here.
    print('DONE. Main DB retained at', os.path.abspath(args.db_dir))


if __name__ == '__main__':
    main()