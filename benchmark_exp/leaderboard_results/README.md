# Leaderboard Results Submission

This folder collects **per-series evaluation CSVs** (the full metric table from `get_metrics()`,
one row per series) that are submitted for inclusion in the
[🏆 TSB-AD Leaderboard](https://thedatumorg.github.io/TSB-AD/#leaderboard).

## Naming convention

```
Uni_<Method>.csv      # TSB-AD-U (univariate) results — 350 series rows
Multi_<Method>.csv    # TSB-AD-M (multivariate) results — 180 series rows
```

- The first column is the series filename, matching `eval/metrics/{uni,multi}/<AD_Name>.csv`
  produced by `Run_Detector_U.py` / `Run_Detector_M.py`.
- For multiple variants of one method, use a variant suffix, e.g. `Uni_RAFA_densityonly.csv`,
  `Uni_RAFA_distanceonly.csv`, `Uni_RAFA_both.csv`.
- `*_mergedTable_VUS-PR.csv` files here are the merged per-series VUS-PR tables used for
  per-detector comparisons (see `../benchmark_eval_results/`).

## How a method gets onto the leaderboard

1. **Run the detector** with the benchmark runners (from `benchmark_exp/`):

   ```bash
   PYTHONPATH=.. ../.venv/bin/python Run_Detector_U.py --AD_Name RAFA_both --save True
   PYTHONPATH=.. ../.venv/bin/python Run_Detector_M.py --AD_Name RAFA_both --save True
   ```

   (hyperparameters come from `TSB_AD/HP_list.py`, not the CLI).

2. **Copy the per-series metric CSVs** into this folder following the naming convention:

   ```bash
   cp eval/metrics/uni/RAFA_both.csv     Uni_RAFA_both.csv
   cp eval/metrics/multi/RAFA_both.csv   Multi_RAFA_both.csv
   ```

3. **Open a pull request to the `main` branch** (or contact the benchmark maintainers).
   The maintainers verify the results, then:
   - add the method's per-series VUS-PR columns to the merged tables in
     `../benchmark_eval_results/` (`uni_mergedTable_VUS-PR.csv`, `multi_mergedTable_VUS-PR.csv`),
   - add a row to the leaderboard tables in `../../docs/static/leaderboard/`
     (Method | TSB-AD-U | TSB-AD-M | Pretrained; rows sorted by TSB-AD-U descending).

> ⚠️ The leaderboard HTML tables are maintained **manually** by the benchmark maintainers —
> submit your CSVs here; they (not you) add the HTML row once verified.
