# RAFA v2 — Self-Reference Sparsity Detector (Implementation Spec)

## 1. Goal

Replace the far-neighbour count and sigmoid in `RAFA._score_windows` with a
**distance-based sparsity score**. A window is anomalous if the region around
it, in z-scored window space, is sparse: you have to go unusually far to find
tau genuine lookalikes elsewhere in the database.

There is no assumption about anomaly cluster size, no sigmoid, and no
dependence on index stride.

**What stays:**
- Chroma vector DB (HNSW, `hnsw:space="l2"`)
- Raw z-scored windows (W-dim vectors)
- Stride-1 indexing, per-window z-scoring
- Cumsum overlap-averaging for per-timestep scores

**What goes away:**
- Far-neighbour count + sigmoid
- `k_query` parameter
- "First hit is myself" special-casing
- `exclude_row` parameter

---

## 2. Setting

- The vector DB holds windows from **many series** (past measurements plus
  the current one). All windows are indexed at stride 1 and z-scored
  per window.
- Each window is identified by `(series_id, start_time)`.
- Chroma with `hnsw:space="l2"` returns **squared L2** distance.
  Convert once at read time: `rms = sqrt(max(d, 0) / W)`.

---

## 3. Changes to VectorDB

### 3.1 Deterministic IDs

Replace `uuid4()` with `f"{sid}:{t}"` where `sid` is the series identifier
and `t` is the integer start-timestep.

- `ingestTimeseriesBatch` takes a `series_id` and a start-time array.
- Parse ids with `rsplit(":", 1)`.
- IDs must never collide across series (use a unique `sid` per series).

### 3.2 Query returns IDs and distances only

```python
include=["distances"]
```

- **Remove** `include=["embeddings"]` — the `(M, k, W)` neighbour-embedding
  array is unused and costs gigabytes of memory.
- **Remove** the "first hit is myself" logic and the unused `exclude_row`
  parameter. Trivial-match filtering happens in the **caller** using
  the parsed `(sid, t)` ids.

### 3.3 Distance initialisation

Initialise the distance matrix with `np.nan`, **not zeros**, so that
missing neighbours are never read as distance 0.

### 3.4 HNSW parameters

Set explicitly at collection creation:

```python
collection_kwargs = {
    "hnsw:space": "l2",
    "hnsw:construction_ef": 200,   # sensible build-time recall
    "hnsw:M": 16,                  # default, fine
}
```

At query time:

```python
# search_ef >= 2 * k_fetch for adequate recall at large k
query_kwargs = {"hnsw:search_ef": max(2 * k_fetch, 100)}
```

Without this, recall at large `k` is poor and Chroma can raise the
"contiguous 2D array" error.

### 3.5 Optional: replace Chroma

For the small-DB case (N <= ~50k), an exact in-memory kNN via
`sklearn.neighbors.NearestNeighbors` or a pure-numpy brute-force
search is simpler and avoids HNSW recall issues entirely. Keep the
`(sid, t)` id convention either way.

---

## 4. Definitions

| Symbol | Meaning |
|---|---|
| `W` | Window length (timesteps) |
| `N` | Total number of windows in the DB |
| `p` | Agreed fraction (0.5–0.7). Two roles: positions the radius between P5 and P95 distances; scales tau. |
| `tau` | Number of genuine neighbours needed for a region to count as representative |
| `lo`, `hi` | Calibration percentiles of `d_tau` (P5, P95 by default) |
| `r` | Decision radius: `lo + p * (hi - lo)` |
| `d_tau` | RMS distance from a window to its tau-th genuine neighbour |

**Trivial match** for window `(s_i, t_i)` and neighbour `(s_j, t_j)`:

```
s_j == s_i  AND  |t_j - t_i| < W
```

These are shifted copies of the same data (overlapping windows from the same
series). They are **always discarded**. Windows from other series are never
trivial.

**tau formula:**

```python
tau = clip(round(p * N * expected_anomaly_rate), tau_min, tau_max)
```

---

## 5. Algorithm

**Dependency order:** `p -> tau -> d_tau -> lo, hi -> r`. No circularity.

### Step 1: Compute tau

```python
tau = clip(round(p * N * expected_anomaly_rate), tau_min, tau_max)
```

### Step 2: Per-window distance computation

```python
k_fetch = tau + 2 * W + margin   # margin ~ 20 for HNSW recall
```

For each window `(s_i, t_i)`:

1. Fetch `k_fetch` nearest neighbours from the DB.
2. Parse each neighbour id to `(s_j, t_j)`.
3. **Drop trivial matches** (same series AND `|t_j - t_i| < W`).
4. Convert squared L2 to RMS: `rms = sqrt(max(d, 0) / W)`.
5. `d_tau[i]` = RMS distance to the **tau-th remaining** (valid) neighbour.
   - If fewer than `tau` valid neighbours remain: `d_tau[i] = +inf`.
   - This is not an error — it means the window is maximally sparse.

### Step 3: Calibration (unsupervised, per distribution)

On a random sample of windows (1k–5k, or all if N is small), over the
**finite** `d_tau` values:

```python
finite = d_tau[np.isfinite(d_tau)]
lo = np.percentile(finite, lo_q)    # default lo_q = 5
hi = np.percentile(finite, hi_q)    # default hi_q = 95
r  = lo + p * (hi - lo)
```

### Step 4: Binary decision

A window is **sparse** (anomalous) if:

```
d_tau > r
```

Equivalently: fewer than `tau` genuine neighbours lie within radius `r`.

### Step 5: Continuous score

```python
score_w = (d_tau - lo) / max(hi - lo, eps)
```

- ~0 means dense (normal)
- ~1 means at the upper end of the typical range
- > 1 means sparser than almost everything

Replace `+inf` with `1.5 * max(finite_scores)` before storing.

**The binary decision `score_w > p` is identical to `d_tau > r`.**

Proof: `score_w > p`
iff `(d_tau - lo) / (hi - lo) > p`
iff `d_tau - lo > p * (hi - lo)`
iff `d_tau > lo + p * (hi - lo)`
iff `d_tau > r`  ∎

### Step 6: Back to timesteps

Keep the existing cumsum overlap-averaging in `fit`, applied to each
series' window scores indexed by `t`.

```python
# window_scores: (M,) for this series, indexed by start-time t
# Pad to per-timestep via sliding-window mean (identical to v1)
csum = np.concatenate([[0.0], np.cumsum(window_scores)])
t_arr = np.arange(T)
hi_idx = np.minimum(t_arr, M - 1)
lo_idx = np.clip(t_arr - W + 1, 0, M - 1)
score = (csum[hi_idx+1] - csum[lo_idx]) / np.maximum(hi_idx - lo_idx + 1, 1)
```


---

## 6. Parameters

| Name | Meaning | Default |
|---|---|---|
| `slidingWindow` (W) | Window length (timesteps) | as before |
| `p` | Radius position between P5 and P95 distance; scale factor of tau | 0.5–0.7, tune on held-out normal series |
| `expected_anomaly_rate` | Scales tau | as before |
| `tau_min` | Lower clamp on tau | 5 |
| `tau_max` | Upper clamp on tau (cost cap) | 500 |
| `lo_q` | Calibration lower percentile | 5 |
| `hi_q` | Calibration upper percentile | 95 |
| `margin` | Extra neighbours fetched beyond tau for HNSW recall | 20 |

**Removed parameters** (do not include in `HP_list.py`):
- `k_query` — replaced by `tau`
- `T` (sigmoid temperature) — no longer exists
- `far_count_threshold` — no longer exists

### HP_list.py entry

```python
RAFA_ZS = {
    'slidingWindow': 64,
    'p': 0.5,
    'expected_anomaly_rate': 0.10,
    'tau_min': 5,
    'tau_max': 500,
    'lo_q': 5,
    'hi_q': 95,
}
```

---

## 7. Edge Cases

| Case | Handling |
|---|---|
| `n < W` (series shorter than window) | **Raise an error** or shrink W. Never create length-1 windows. |
| Multivariate input | Do **not** `ravel()`. Either build per-channel windows and concatenate the vectors, or score channels separately and combine. |
| Flat windows (std ≈ 0) | They z-score to near-zero vectors that collide. Add a tiny noise term (`1e-6 * np.random.randn`) or flag them separately. |
| Small DB (N <= ~50k) | Replace HNSW with exact in-memory kNN (`sklearn.NearestNeighbors` or brute-force numpy). Same id and filter logic, no recall concerns. |
| Scoring a new series | Add its windows to the DB first (so same-series overlap rule applies), but compute `lo` and `hi` from the **existing** DB so calibration does not depend on the new series. |
| Clamps active (tau hits tau_min or tau_max) | `p` only affects the radius, not tau. |
| Fewer than tau valid neighbours | `d_tau = +inf`. Replaced with `1.5 * max(finite)` in the score. Not an error. |
| `dist` matrix entries | Initialise with `np.nan`, never 0. Missing neighbours stay NaN until filled. |

---

## 8. Known Limits (document in code)

1. **Repeated patterns look normal.** A pattern that appears more than
   `tau` times in the DB (including in past anomalous series) will score
   as normal.

2. **High anomaly rate inflates hi.** If more than ~5% of windows are
   anomalous, `hi` (P95) is inflated by the anomalous tail. Mitigation:
   lower `hi_q` (e.g. 90) or calibrate on mostly-normal series.

3. **Mixed regimes.** Quiet and noisy regimes make a single global
   `lo`/`hi` flag the noisy regime as anomalous. Optional fix: divide
   each window's `d_tau` by the median `d_tau` of its neighbours
   (LOF-style local scaling).

4. **p affects both tau and r.** Because `p` enters the tau formula,
   changing `p` changes `d_tau` itself (different neighbour set), so the
   continuous score depends on `p`. For pure ranking (AUC), fix `p` and
   tune the other parameters. For the binary cut, `p` moves both `tau`
   and `r` simultaneously.

---

## 9. Cleanup and Quality

- `fit` must free the previous temp dir if called twice (call `close()`
  before creating a new Chroma collection).
- Add `__enter__` / `__exit__` and `__del__` that call `close()`.
- Comments must say distances are on **z-scored windows**, not "raw L2".
- No `uuid4()` anywhere — all IDs are deterministic `(sid, t)`.

---

## 10. Tests

1. **Sine wave + injected spike.** Generate a sine wave, inject one spike.
   The spike window must have the highest score; shifted copies (same series,
   `|dt| < W`) must not suppress it.

2. **Chroma vs brute-force.** On a small DB (N ≤ 2000), compare `d_tau`
   computed via Chroma HNSW against exact `scipy.spatial.distance.cdist`
   (or `sklearn.NearestNeighbors` with `algorithm="brute"`). They must agree
   within HNSW recall tolerance (default `search_ef` may miss the true
   tau-th neighbour — verify with `search_ef = N`).

3. **Stride invariance.** Index at stride 1 vs stride `s`. With `tau` scaled
   by `1/s`, the relative ranking of windows should be similar (Spearman
   rho > 0.9 on a synthetic DB).

4. **Multi-series cross-match.** Two series: A has one anomalous segment,
   B is normal. The anomalous windows in A must score high even when B is
   in the DB. The trivial filter must NOT remove cross-series neighbours.

5. **Fewer than tau valid neighbours.** Construct a window so that after
   dropping trivial matches, < tau neighbours remain. Expect `d_tau = +inf`,
   score = `1.5 * max(finite)`, no crash, no zero distances in the output.

6. **ID uniqueness and round-trip.** Ingest 3 series, query back. Assert:
   - No duplicate IDs in the collection.
   - Every ID parses cleanly via `rsplit(":", 1)` back to `(sid, t)` where
     `t` is an integer.

7. **Binary/continuous consistency.** For a batch of windows, assert that
   `score_w > p` and `d_tau > r` give identical boolean flags (the proof in
   §5 Step 5 holds numerically).

8. **Tau formula.** For several values of `p` (0.1, 0.5, 0.9), `N`, and
   `expected_anomaly_rate`, assert:
   `tau == np.clip(round(p * N * rate), tau_min, tau_max)`.

