"""Compare current RAFA score runs against leaderboard_results/Uni_RAFA*.csv,
series by series, using the official VUS-PR (identical to get_metrics)."""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from TSB_AD.evaluation.basic_metrics import basic_metricor, generate_curve
from TSB_AD.utils.slidingWindows import find_length_rank

BASE = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(BASE, '..', 'Datasets', 'TSB-AD-U')
LEADER = os.path.join(BASE, 'leaderboard_results')
SCORE = os.path.join(BASE, 'eval', 'score', 'uni')

NAMES = ['RAFA_densityonly', 'RAFA_distanceonly', 'RAFA_both']

for name in NAMES:
    lb = pd.read_csv(os.path.join(LEADER, f'Uni_{name}.csv'))
    lb_file_set = set(lb['file'])
    sdir = os.path.join(SCORE, name)
    files = sorted(f for f in os.listdir(sdir) if f.endswith('.npy'))
    rows = []
    for f in files:
        stem = f[:-4]
        key = stem if stem in lb_file_set else stem + '.csv'
        if key not in lb_file_set:
            continue
        path = os.path.join(DATASET, key)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        score = np.load(os.path.join(sdir, f))
        if score.shape[0] != len(label):
            continue
        sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        _, _, _, _, _, _, _, vus_pr = generate_curve(label, score, sw, 'opt', 250)
        rows.append({'file': key, 'new': vus_pr, 'leaderboard': lb.set_index('file').loc[key, 'VUS-PR']})
    if not rows:
        print(f'{name}: no comparable files yet')
        continue
    d = pd.DataFrame(rows)
    d['diff'] = d['new'] - d['leaderboard']
    n_imp = int((d['diff'] > 0).sum())
    n_deg = int((d['diff'] < 0).sum())
    print(f'{name}: n={len(d)}  NEW mean VUS-PR={d["new"].mean():.4f}  '
          f'LEADER mean={d["leaderboard"].mean():.4f}  Δ={d["diff"].mean():+.4f}  '
          f'improved={n_imp} degraded={n_deg} flat={len(d)-n_imp-n_deg}')
    print(f'  top5 improved : {d.nlargest(5, "diff")[["file", "new", "leaderboard", "diff"]].to_string(index=False)}')
    print(f'  top5 degraded : {d.nsmallest(5, "diff")[["file", "new", "leaderboard", "diff"]].to_string(index=False)}')
    print()
print('DONE')