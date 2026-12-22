import os, sys, numpy as np, pandas as pd
from TSB_AD.evaluation.basic_metrics import generate_curve, basic_metricor

ROOT='/home/jpvilla1990/TSB-AD/benchmark_exp'
DS='/home/jpvilla1990/TSB-AD/Datasets/TSB-AD-U'

def run(name):
    d=os.path.join(ROOT,'eval/score/uni',name)
    fs=sorted(f for f in os.listdir(d) if f.endswith('.npy'))
    g=basic_metricor()
    vals={'VUS-PR':[], 'VUS-ROC':[], 'AUC-PR':[], 'AUC-ROC':[]}
    for i,f in enumerate(fs):
        s=np.load(os.path.join(d,f), allow_pickle=True)
        df=pd.read_csv(os.path.join(DS,f[:-4]+'.csv')).dropna()
        lab=df['Label'].astype(int).to_numpy()
        AUC_PR=g.metric_PR(lab,s); AUC_ROC=g.metric_ROC(lab,s)
        _,_,_,_,_,_,VUS_ROC,VUS_PR=generate_curve(lab,s,100,'opt',250)
        vals['VUS-PR'].append(VUS_PR); vals['VUS-ROC'].append(VUS_ROC)
        vals['AUC-PR'].append(AUC_PR); vals['AUC-ROC'].append(AUC_ROC)
        print(f'  [{i+1}/{len(fs)}] {f} VUS-PR={VUS_PR:.4f}', flush=True)
    n=len(vals['VUS-PR'])
    m={k:(np.nanmean(v) if v else float('nan')) for k,v in vals.items()}
    print(f'{name:20s} n={n}  VUS-PR={m["VUS-PR"]:.4f}  VUS-ROC={m["VUS-ROC"]:.4f}  AUC-PR={m["AUC-PR"]:.4f}  AUC-ROC={m["AUC-ROC"]:.4f}', flush=True)

for name in sys.argv[1:]:
    run(name)
