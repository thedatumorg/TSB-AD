import pandas as pd, numpy as np, os, sys
sys.path.insert(0, '/home/jpvilla1990/TSB-AD')
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank

BASE = '/home/jpvilla1990/TSB-AD'
score_dir = f'{BASE}/benchmark_exp/eval/score/uni/MOMENT_ZS'
file_list = pd.read_csv(f'{BASE}/Datasets/File_List/TSB-AD-U-Eva.csv')['file_name'].values
ds_dir = f'{BASE}/Datasets/TSB-AD-U'

rows = []
cols = ['AUC-PR','AUC-ROC','VUS-PR','VUS-ROC','Standard-F1','PA-F1','Event-based-F1','R-based-F1','Affiliation-F']
for fn in file_list:
    sp = f'{score_dir}/{fn.split(".")[0]}.npy'
    if not os.path.exists(sp):
        print('MISSING SCORE', fn); continue
    score = np.load(sp)
    df = pd.read_csv(os.path.join(ds_dir, fn)).dropna()
    data = df.iloc[:, 0:-1].values.astype(float)
    label = df['Label'].astype(int).to_numpy()
    sw = find_length_rank(data[:,0].reshape(-1,1), rank=1)
    try:
        m = get_metrics(score, label, slidingWindow=sw)
        r = [fn, 0.0] + [round(float(m[c]), 6) for c in cols]
    except Exception as e:
        print('ERR', fn, e); continue
    rows.append(r)

out = pd.DataFrame(rows, columns=['file','Time']+cols)
print('rows:', len(out), 'nan VUS-PR:', out['VUS-PR'].isna().sum())
out.to_csv(f'{BASE}/benchmark_exp/eval/metrics/uni/MOMENT_ZS.csv', index=False)
for c in cols:
    print(c, round(out[c].mean(),4))
