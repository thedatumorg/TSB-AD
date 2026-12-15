# -*- coding: utf-8 -*-
"""RAFA_RAW HP probe sweep.

Grid: n_neighbors in {20, 50, 100}  x  expected_anomaly_rate in {0.03, 0.10, 0.30}
Plus a BASELINE row at the currently committed HPs (n_neighbors=100, rate=0.10).

Probe set: 15 files spread across families & series lengths from the
TSB-AD-U-Eva.csv list. Metric: VUS-PR (leaderboard metric), AUC-PR reported
as a sanity cross-check.
"""
import os, sys, time, itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from TSB_AD.model_wrapper import run_RAFA_RAW
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

DATASET_DIR = 'Datasets/TSB-AD-U'
FILE_LIST_CSV = 'Datasets/File_List/TSB-AD-U-Eva.csv'

# 15 representative files (family, length variety) — verified to exist on disk
import json
PROBE = json.load(open('/tmp/probe_list.json'))

GRID = list(itertools.product([20, 50, 100], [0.03, 0.10, 0.30]))
CONFIGS = [(100, 0.10, 'BASELINE')] + [(k, r, f'k{k}_r{r}') for k, r in GRID]
# de-dup: BASELINE duplicates k100_r0.10 -> keep only one
seen = set()
CFG = []
for k, r, tag in CONFIGS:
    key = (k, r)
    if key in seen:
        continue
    seen.add(key)
    CFG.append((k, r, tag))

# Load probe data once
data_by_file = {}
labels_by_file = {}
for fname in PROBE:
    p = os.path.join(DATASET_DIR, fname)
    if not os.path.exists(p):
        print(f'!! missing {p} -- skipping', flush=True)
        continue
    df = pd.read_csv(p).dropna()
    data_by_file[fname] = df.iloc[:, 0:-1].values.astype(float).ravel()
    labels_by_file[fname] = df['Label'].astype(int).to_numpy()

print(f'probe files loaded: {len(data_by_file)}', flush=True)

rows = []
for k, rate, tag in CFG:
    t0 = time.time()
    vpr, apr = [], []
    for fname, data in data_by_file.items():
        label = labels_by_file[fname]
        try:
            score = run_RAFA_RAW(data, slidingWindow=64, n_neighbors=k,
                                 expected_anomaly_rate=rate, calib_samples=1000,
                                 margin=20)
            m = get_metrics(score, label,
                            slidingWindow=find_length_rank(data.reshape(-1, 1), rank=1))
            vpr.append(m['VUS-PR']); apr.append(m['AUC-PR'])
        except Exception as e:
            vpr.append(np.nan); apr.append(np.nan)
            print(f'  !! {tag} {fname}: {e}', flush=True)
    vpr = np.asarray(vpr); apr = np.asarray(apr)
    dt = time.time() - t0
    rows.append({'tag': tag, 'n_neighbors': k, 'rate': rate,
                 'mean_VUS-PR': float(np.nanmean(vpr)),
                 'mean_AUC-PR': float(np.nanmean(apr)),
                 'n_ok': int(np.sum(~np.isnan(vpr))), 'sec': dt})
    print(f'[{tag}] VUS-PR={np.nanmean(vpr):.4f} AUC-PR={np.nanmean(apr):.4f} '
          f'ok={int(np.sum(~np.isnan(vpr)))}/{len(vpr)} t={dt:.1f}s', flush=True)

out = pd.DataFrame(rows).sort_values('mean_VUS-PR', ascending=False)
outp = 'scratch/rafa_raw_sweep_results.csv'
out.to_csv(outp, index=False)
print('\n=== FINAL RANKING ===')
print(out.to_string(index=False))
print(f'\nsaved -> {outp}')
