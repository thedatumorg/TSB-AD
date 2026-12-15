import pandas as pd

BASE = '.'
runs = {
    'MOMENT_ZS': f'{BASE}/benchmark_exp/eval/metrics/uni/MOMENT_ZS.csv',
    'RAFA_RAW (center-join)': f'{BASE}/benchmark_exp/eval/metrics/uni/RAFA_RAW.csv',
    'RAFA_RAW (max-pool)': f'{BASE}/scores_archive/RAFA_RAW_maxpool_metrics_2026-12-15.csv',
    'RAFA_ZS (zero-shot, legacy)': f'{BASE}/scores_archive/RAFA_ZS_metrics_2026-12-14.csv',
}
metric_cols = ['AUC-PR', 'AUC-ROC', 'VUS-PR', 'VUS-ROC',
               'Standard-F1', 'PA-F1', 'Event-based-F1', 'R-based-F1', 'Affiliation-F']

# ---- 1) per-detector summary (all 350 files, recomputed means) ----
rows = []
for name, path in runs.items():
    df = pd.read_csv(path)
    valid = df.dropna(subset=['VUS-PR', 'AUC-PR'])
    r = {'detector': name, 'n_files': len(valid), 'n_total': len(df)}
    for c in metric_cols:
        r[c] = round(float(valid[c].mean()), 4)
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(f'{BASE}/scores_archive/TSB-AD-U_final_summary.csv', index=False)
print('SUMMARY')
print(summary.to_string(index=False))

# ---- 2) merged per-file table for all runs ----
base = pd.read_csv(runs['RAFA_RAW (center-join)'])
frames = [base]
for name, path in runs.items():
    if name == 'RAFA_RAW (center-join)':
        continue
    df = pd.read_csv(path)[['file'] + metric_cols]
    tag = name.split(' (')[0]
    df = df.rename(columns={c: c + '_' + tag for c in metric_cols})
    frames.append(df)
merged = frames[0]
for df in frames[1:]:
    merged = merged.merge(df, on='file', how='outer')
merged.to_csv(f'{BASE}/scores_archive/TSB-AD-U_final_per_file.csv', index=False)
print('\nPER-FILE rows:', len(merged), 'cols:', len(merged.columns))
