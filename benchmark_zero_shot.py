# Zero-shot benchmark: run listed detectors over TSB-AD-U eval series,
# save per-series scores (npy) + metrics (CSV), resume-safe, parallel workers.
import argparse, multiprocessing as mp, os, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.model_wrapper import run_Unsupervise_AD, run_Semisupervise_AD, Semisupervise_AD_Pool
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

DEFAULT_MODELS = ['MOMENT_ZS', 'RAFA']

def work(filename, dataset_dir, hp, score_dir, model_name):
    try:
        df = pd.read_csv(os.path.join(dataset_dir, filename)).dropna()
        data = df.iloc[:, 0:-1].values.astype(float)
        label = df['Label'].astype(int).to_numpy()
        sw = find_length_rank(data[:, 0].reshape(-1, 1), rank=1)
        t0 = time.time()
        if model_name in Semisupervise_AD_Pool:
            train_index = filename.split('.')[0].split('_')[-3]
            data_train = data[:int(train_index), :]
            score = np.asarray(run_Semisupervise_AD(model_name, data_train, data, **hp), dtype=float).ravel()
        else:
            score = np.asarray(run_Unsupervise_AD(model_name, data, **hp), dtype=float).ravel()
        if score.shape[0] != label.shape[0]:
            return {'file': filename, 'error': f'len mismatch {score.shape[0]} vs {label.shape[0]}'}
        np.save(os.path.join(score_dir, filename.split('.')[0] + '.npy'), score)
        rt = time.time() - t0
        try:
            m = get_metrics(score, label, slidingWindow=sw)
            row = {'file': filename, 'Time': rt, **m}
        except Exception as e:
            row = {'file': filename, 'Time': rt, 'VUS-PR': 0, 'VUS-ROC': 0, 'error': str(e)}
        return row
    except Exception as e:
        return {'file': filename, 'error': f'{type(e).__name__}: {e}'}

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=DEFAULT_MODELS)
    p.add_argument('--dataset_dir', default='Datasets/TSB-AD-U/')
    p.add_argument('--file_list', default='Datasets/File_List/TSB-AD-U-Eva.csv')
    p.add_argument('--out', default='eval_results')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--limit', type=int, default=0, help='debug: only first N files')
    p.add_argument('--resume', action='store_true', help='skip files with existing scores+metrics')
    args = p.parse_args()

    files = list(pd.read_csv(args.file_list)['file_name'].values)
    if args.limit: files = files[:args.limit]

    for model in args.models:
        hp = Optimal_Uni_algo_HP_dict[model]
        score_dir = os.path.join(args.out, 'scores', model)
        csv_path = os.path.join(args.out, 'metrics', f'{model}_per_file.csv')
        os.makedirs(score_dir, exist_ok=True)
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        # resume: load prior results
        rows = {}
        if args.resume and os.path.exists(csv_path):
            prev = pd.read_csv(csv_path)
            rows = {r['file']: r for _, r in prev.iterrows()}

        todo = []
        for f in files:
            npy = os.path.join(score_dir, f.split('.')[0] + '.npy')
            if f in rows and 'VUS-PR' in rows[f].index and rows[f].get('error') is None:
                continue
            if not args.resume and os.path.exists(npy) and f in rows:
                continue
            todo.append(f)

        print(f'=== {model} | {len(todo)}/{len(files)} todo | HP: {hp}')
        t0 = time.time()

        for i, f in enumerate(todo):
            row = work(f, args.dataset_dir, hp, score_dir, model)
            rows[f] = row
            if 'error' not in row:
                print(f'[{model}] {i+1}/{len(todo)} {f} VUS-PR={row["VUS-PR"]:.4f} ({row["Time"]:.1f}s)')
            else:
                print(f'[{model}] {i+1}/{len(todo)} {f} ERROR {row["error"]}')
            # temp save after each file
            pd.DataFrame(list(rows.values())).to_csv(csv_path, index=False)
        # final save
        all_rows = pd.DataFrame(list(rows.values()))
        all_rows.to_csv(csv_path, index=False)
        ok = all_rows.dropna(subset=['VUS-PR']) if 'VUS-PR' in all_rows else all_rows
        if 'VUS-PR' in all_rows and len(ok):
            print(f'### {model}: mean VUS-PR = {ok["VUS-PR"].mean():.4f} over {len(ok)} series '
                  f'(elapsed {time.time()-t0:.0f}s)')

if __name__ == '__main__':
    main()
