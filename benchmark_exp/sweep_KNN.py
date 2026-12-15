# -*- coding: utf-8 -*-
# KNN HP sweep over the repo grid: n_neighbors x method -> mean VUS-PR on TSB-AD-U eval
import os, time, itertools, logging
import numpy as np, pandas as pd, torch, random
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.model_wrapper import *

seed = 2024
torch.manual_seed(seed); torch.cuda.manual_seed(seed); torch.cuda.manual_seed_all(seed)
np.random.seed(seed); random.seed(seed)
torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True

DATASET_DIR = '../Datasets/TSB-AD-U/'
file_list = pd.read_csv('../Datasets/File_List/TSB-AD-U-Eva.csv')['file_name'].values

def run_combo(n, method):
    ad = f'KNN_k{n}_{method}'
    target_dir = f'eval/score/uni/{ad}'
    csv_path = f'eval/metrics/uni/{ad}.csv'
    os.makedirs(target_dir, exist_ok=True)
    write_csv, cols = [], None
    for filename in file_list:
        out_path = os.path.join(target_dir, filename.split('.')[0] + '.npy')
        if os.path.exists(out_path):
            continue
        df = pd.read_csv(os.path.join(DATASET_DIR, filename)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        slidingWindow = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        t0 = time.time()
        output = run_Unsupervise_AD('KNN', data, n_neighbors=n, method=method)
        if isinstance(output, np.ndarray):
            np.save(out_path, output)
            res = get_metrics(output, label, slidingWindow=slidingWindow)
            write_csv.append([filename, round(time.time() - t0, 3)] + list(res.values()))
            cols = ['file', 'Time'] + list(res.keys())
            pd.DataFrame(write_csv, columns=cols).to_csv(csv_path, index=False)
        else:
            logging.error(f'FAIL {filename}: {output}')
    print(f'DONE {ad}: {len(write_csv)} rows', flush=True)

summary = []
for n, method in itertools.product([10, 20, 30, 40, 50], ['largest', 'mean', 'median']):
    run_combo(n, method)
    d = pd.read_csv(f'eval/metrics/uni/KNN_k{n}_{method}.csv')
    summary.append((n, method, len(d), round(d['VUS-PR'].mean(), 4), round(d['AUC-PR'].mean(), 4)))
    print(f'>> k={n} {method}: VUS-PR={summary[-1][3]} (n={summary[-1][2]})', flush=True)

s = pd.DataFrame(summary, columns=['n_neighbors', 'method', 'rows', 'VUS-PR', 'AUC-PR'])
s.to_csv('eval/metrics/uni/KNN_sweep_summary.csv', index=False)
print(s.to_string(index=False))
