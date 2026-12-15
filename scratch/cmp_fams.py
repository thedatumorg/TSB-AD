import pandas as pd, re
new = pd.read_csv('benchmark_exp/eval/metrics/uni/RAFA_RAW.csv')
old = pd.read_csv('scores_archive/RAFA_RAW_maxpool_metrics_2026-12-15.csv')
def fam(f):
    m = re.match(r'\d+_(.+?)_id', f)
    return m.group(1) if m else 'other'
m = new.merge(old, on='file', suffixes=('_new', '_old'), how='inner')
m['fam'] = m['file'].map(fam)
print('common series:', len(m))
rows = []
for f, g in m.groupby('fam'):
    rows.append((f, len(g), g['VUS-PR_new'].mean(), g['VUS-PR_old'].mean(),
                 g['VUS-PR_new'].mean() - g['VUS-PR_old'].mean(),
                 g['PA-F1_new'].mean(), g['PA-F1_old'].mean()))
t = pd.DataFrame(rows, columns=['fam', 'n', 'vus_new', 'vus_old', 'dvus', 'pa_new', 'pa_old']).sort_values('n', ascending=False)
pd.set_option('display.float_format', lambda x: f'{x:.3f}')
print(t.to_string(index=False))
print()
print('overall common: VUS new', round(m['VUS-PR_new'].mean(), 4), 'old', round(m['VUS-PR_old'].mean(), 4))
print('PA new', round(m['PA-F1_new'].mean(), 4), 'old', round(m['PA-F1_old'].mean(), 4))
print('center wins', (m['VUS-PR_new'] > m['VUS-PR_old']).sum(), 'of', len(m))
