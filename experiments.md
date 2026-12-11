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

- **Diagnosis (Dec 12):** probe AUC-ROC 0.28/0.38 — signal *inverted* on most series
  (anomalous windows closer to the UCR reference). Cross-domain "normal" retrieval
  is the wrong signal. Killed.

## Exp 4 — RAFA_ZS self-reference (reference = the series' own windows)

- **Insight:** the original sklearn RAFA (the one that scored VUS-PR 0.2546 on TSB-AD)
  is *self-kNN*: it scores each window against its k nearest windows **within the same
  series** (excluding itself). The Chroma port had changed the semantics to a cross-domain
  UCR corpus — that is why it underperformed.
- **Settings:** `RAFA_ZS` + `self_reference: True, n_neighbors: 5` (`TSB_AD/HP_list.py`);
  `RAFA(self_reference=...)` + `exclude_ids` on the vector DB; score = distance to k
  nearest self-windows, self-excluded, `max_distance=1.0` sigmoid.
- **Head-to-head (3 probes, vs original sklearn RAFA):**
  | series | orig-kNN AUC-ROC/VUS-PR | self-ref AUC-ROC/VUS-PR |
  |---|---|---|
  | 001 | 0.258 / 0.078 | **0.873 / 0.510** |
  | 005 | 0.378 / 0.121 | 0.406 / 0.176 |
  | 008 | 0.820 / 0.736 | **0.886 / 0.823** |
- **10-probe vs MOMENT (fresh NAB 018–028, `eval/metrics/uni/RAFA_ZS.csv`):**
  | metric | RAFA self-ref | MOMENT (ZS) | RAFA wins |
  |---|---|---|---|
  | AUC-PR | 0.2485 | 0.3002 | 3/10 |
  | AUC-ROC | **0.5937** | 0.6219 | 5/10 |
  | VUS-PR | 0.2557 | 0.3107 | 2/10 |
  | Standard-F1 | 0.3677 | 0.3400 | 4/10 |
  - Signal no longer inverted (AUC-ROC 0.59 vs 0.33 in Exp 3). Competitive but a
    step below MOMENT; wins big on 019/023/028, loses on 022/026.
- **Full benchmark:** 🔄 RUNNING (PID 904277, Dec 12, log `/tmp/rafa_selfref_full.log`).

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

## Exp 3 — RAFA_ZS full benchmark (cross-domain UCR reference) — ❌ ABANDONED


- **Started:** Dec 10 11:17, log `/tmp/rafa_run.log`, `nohup Run_Detector_U.py --AD_Name RAFA_ZS --save True`.
- **Settings:** `RAFA_ZS` HPs (as above), fresh main DB `eval/db/RAFA_UCR_main`
  (1,000,000-window cap), full TSB-AD-U eval.
- **Status (last check):** ingest **386,275 / 1,000,000** (39%, 579k windows checked).
- **Results:** pending.

## Cleanup — Dec 11: final branch state

- RAFA is now **self-reference only** (no UCR/cross-domain corpus, no aux DB,
  no cluster score). 600-line RAFA.py → ~108 lines; `run_RAFA` (semi-supervised)
  and its HP entries removed; `RAFA` dropped from `Semisupervise_AD_Pool`.
- Stale experiment artifacts deleted: probe file lists (`RAFA_*.csv`,
  `NEK_only.csv`), `RAFA_UCR_ZS.csv`, `uni_nek2/`, `uni_fast/`,
  `probe10_compare.py`, RAFA score `.npy` dirs, stale metrics CSVs.
- Killed the in-flight full benchmark (was running pre-cleanup code, 43/350).
- Kept: MOMENT_ZS baseline (metrics + scores), this log.
- Next: rerun `Run_Detector_U.py --AD_Name RAFA_ZS --save True` fresh on the
  cleaned code.

---

*Append new experiments below this line.*
