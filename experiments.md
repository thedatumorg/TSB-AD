# TSB-AD Reproduction — Experiment Log

> Living document. Append one section per experiment; keep entries compact
> (settings / results / outcome). Newest at the bottom.
>
> Baseline reference (leaderboard `docs/static/leaderboard/TSB-AD-updated.html`):
> **MOMENT (ZS) = 0.38 mean VUS-PR over TSB-AD-U** (win_size=64, zero-shot).
> Runner convention: from `benchmark_exp/`, `PYTHONPATH=.. ../.venv/bin/python
> Run_Detector_U.py --AD_Name <NAME> --save True`.

## Common environment / setup

- Python: repo `.venv` (torch cu128, RTX 5090). `pip install momentfm --no-deps`.
- Datasets: `Datasets/TSB-AD-U/` (zip from thedatum.org); split list
  `Datasets/File_List/TSB-AD-U-Eva.csv` (350 series).
- RAFA HPs (`TSB_AD/HP_list.py`):
  - `RAFA_ZS`: slidingWindow=100, n_neighbors=1, max_distance=1.0,
    use_distance_score=True, use_anomaly_score=False, use_aux_score=False,
    coverage_radius=0.08.
  - `RAFA` (supervised pool): as above + use_anomaly_score=True,
    use_aux_score=True, contamination=0.1, max_windows=1M, seed=2024.

---

## Exp 0 — MOMENT_ZS full benchmark (baseline) — ✅ DONE

- **Settings:** `MOMENT_ZS` (HF `AutonLab/MOMENT-1-base`), win_size=64, zero-shot,
  per-window last-timestep reconstruction MSE. Full TSB-AD-U eval.
- **Results** (337 series, `eval/metrics/uni/MOMENT_ZS.csv`):
  - VUS-PR **0.3644** (leaderboard: 0.38) | AUC-PR 0.2986 | AUC-ROC 0.6833
  - Standard-F1 0.3493 | PA-F1 0.5906 | Event-based-F1 0.4847
- **Outcome:** baseline reproduced (slightly under leaderboard). Reference for all RAFA comparisons.

## Exp 1 — RAFA_ZS probe (fast10 / probe10 subsets) — ✅ DONE

- **Purpose:** cheap sanity check vs MOMENT on the same small series sets
  (`Datasets/File_List/RAFA_fast10.csv`, `RAFA_probe10.csv`,
  compare script `benchmark_exp/probe10_compare.py`).
- **Settings:** `RAFA_ZS` HPs above; UCR main-DB ingest (anomaly-free windows).
- **Results** (`eval/metrics/uni_nek2/RAFA_ZS.csv`, 8 series):
  - VUS-PR **0.0885** | AUC-PR 0.0896 | AUC-ROC 0.1751 | PA-F1 0.2649
- **Outcome:** far below MOMENT at this stage → drove the ingest/UX refactor work.

## Exp 2 — RAFA_ZS full TSB-AD-U benchmark (old ingest code) — ✅ DONE

- **Results** (57 series finished, `eval/metrics/uni/RAFA_UCR_ZS.csv`):
  - VUS-PR **0.1443** | AUC-PR 0.0739 | AUC-ROC 0.3579 | PA-F1 0.5052
- **Per-subdataset snapshot** (partial, vs MOMENT full 0.3644): NAB 0.156, WSD 0.010,
  MSL 0.288, Stock 0.433 — see `eval/metrics/uni/RAFA_ZS_vs_MOMENT_preview.md` / `_full.md`.
- **Outcome:** gap too large (Δ ~ +0.21 VUS-PR in favor of MOMENT) → RAFA rewrite (below).

## RAFA rewrite (code changes, not an experiment) — Dec 9–10

- `get_random_sample_ucr` → **infinite generator**: random file + random window per
  `next()`; `_seen` dedup on `(fname, start)`; re-roll cap `max_iterations_per_loop`.
- Window semantics: `window_target` (fixed ingest size), `window_sizes` (capture list,
  biggest-first, shared center `±w/2`, linear-interp to target = augmentation).
- Generator filters anomaly-free draws (biggest window gates the draw; subsets skipped).
- `_ingest_main`: per-window dedup (`dist/√W < coverage_radius` → skip that window only);
  saturation guard `consec_skip` (5000).
- `reset_generator()` frees `self._x / _labels / _fnames` after ingest.
- **Aux DB (kept disabled, `use_aux_score=False`):** semi-supervised — ingests *every*
  incoming window; at `min_k=100` samples: retrieve `min_k` nearest, count `n_in` within
  `anomaly_cluster_radius=0.01`; `max_anomaly_cluster=5`; score =
  `1 / (1 + exp(n_in - max_anomaly_cluster))` (0.993 @ 0 in-radius, 0.5 @ 5, ~0 @ 100).
- Dead code removed (`_fit_cluster_score` ref, uuid, `_shared_main_db`, ...).
- Commits on `moment-exp`: …→ `36778220` → `caadede8`.

## Exp 3 — RAFA_ZS full benchmark (rewritten generator + per-window dedup) — 🔄 RUNNING

- **Started:** Dec 10 11:17, log `/tmp/rafa_run.log`, `nohup Run_Detector_U.py --AD_Name RAFA_ZS --save True`.
- **Settings:** `RAFA_ZS` HPs (as above), fresh main DB `eval/db/RAFA_UCR_main`
  (1,000,000-window cap), full TSB-AD-U eval.
- **Status (last check):** ingest **386,275 / 1,000,000** (39%, 579k windows checked).
- **Results:** pending.

---

*Append new experiments below this line.*
