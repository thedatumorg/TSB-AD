# -*- coding: utf-8 -*-
"""Aggregate per-series metrics from saved score npys (consistent coverage across methods).

Usage:
    python aggregate_rafa.py RAFA_both RAFA_densityonly RAFA_distanceonly MOMENT_ZS
"""
import os
import sys
import numpy as np
import pandas as pd
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

EVA_CSV = '../Datasets/File_List/TSB-AD-U-Eva.csv'
DATASET_DIR = '../Datasets/TSB-AD-U/'
SCORE_DIR = 'eval/score/uni/'
METRIC_COLS = ['AUC-PR', 'AUC-ROC', 'VUS-PR', 'VUS-ROC', 'Standard-F1',
               'PA-F1', 'Event-based-F1', 'R-based-F1', 'Affiliation-F']


def per_series_scores(name):
    fl = pd.read_csv(EVA_CSV)['file_name'].values
    out = {}
    for filename in fl:
        p = os.path.join(SCORE_DIR, name, filename.split('.')[0] + '.npy')
        if not os.path.exists(p):
            continue
        df = pd.read_csv(os.path.join(DATASET_DIR, filename)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        scores = np.load(p)
        try:
            m = get_metrics(scores, label, slidingWindow=sw)
        except Exception as exc:
            print(f'  metrics failed at {filename}: {exc!r}')
            continue
        out[filename] = m
    return out


def main():
    names = sys.argv[1:] if len(sys.argv) > 1 else ['RAFA_both', 'RAFA_densityonly', 'RAFA_distanceonly', 'MOMENT_ZS']
    per_method = {n: per_series_scores(n) for n in names}

    rows = {}
    for n, m in per_method.items():
        if not m:
            continue
        df = pd.DataFrame.from_dict(m, orient='index')[METRIC_COLS]
        rows[n] = df.mean().round(4).rename(n)

    table = pd.DataFrame(rows).T
    print('=== Mean metrics (from saved score npys) ===')
    for n, r in table.iterrows():
        print(f'\n{n}  (n_series={len(per_method[n])})')
        print(r.to_string())

    # win-rate vs MOMENT_ZS on VUS-PR over common series
    if 'MOMENT_ZS' in per_method:
        base = per_method['MOMENT_ZS']
        print('\n=== Head-to-head VUS-PR win-rate vs MOMENT_ZS ===')
        for n in names:
            if n == 'MOMENT_ZS' or not per_method[n]:
                continue
            common = set(per_method[n]) & set(base)
            wins = sum(1 for f in common if per_method[n][f]['VUS-PR'] > base[f]['VUS-PR'])
            print(f'{n}: {wins}/{len(common)} = {wins/max(len(common),1):.1%}')


if __name__ == '__main__':
    main()
