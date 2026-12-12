# RAFA v2 — Review & Action Items (from Claude)

> "Much better: it z-scores, the filter is vectorised, ids are ints, the guard
> exists, and the inf fill is now on the right scale. These are still wrong or
> fragile, most severe first."

---

## Bugs

### 1. Tiny negative distances are still dropped

`valid = (nb_dists >= 0) & ...` throws away float32 negatives — the near-identical
windows — so dense windows look sparser. **Clamp instead:**

```python
valid = ~np.isnan(nb_dists) & (dt >= W)
masked = np.where(valid, np.maximum(nb_dists, 0.0), np.inf)
```

### 2. `search_ef` is still not tied to `k_fetch`

`fit` calls `set_collection("rafa_v2")` with default 1024 **before** `k_fetch` is
known. With `tau_max=500` and `W=64`, `k_fetch` is 648 → under `2*k_fetch`. If
someone raises `tau_max` or `W`, `k_fetch` exceeds `search_ef` and Chroma errors
or returns short rows.

**Fix:** Move `set_collection` into `_score_windows`, after `k_fetch` is computed.

### 3. Z-score threshold is scale-dependent

`std < 1e-12 → 1.0` only catches exactly-flat windows. A near-flat window (sensor
noise at 1e-6 in a series with scale 1) gets amplified to unit variance → noise
becomes a full-scale random shape → false anomalies in quiet segments.

**Fix — use a floor relative to the series scale:**

```python
gstd = Xw.std()
std = np.maximum(Xw.std(axis=1, keepdims=True), 1e-3 * gstd + 1e-12)
```

This dampens quiet windows instead of amplifying them.

### 4. The guard checks the wrong thing and fails silently

`nb_ids.shape[1] < tau` only fires when the DB has fewer than `tau` windows total.
The real limit is *genuine* neighbours: at most `2W-1` windows are trivial, so
every window has at least `M - 2W + 1` genuine ones. If `tau > M - 2W + 1`, every
`d_tau` is inf → constant 2.0 → **AUC 0.5 with no error**.

**Fix:** Clamp `tau` to `M - 2W + 1` and raise if `M < 2W`.

### 5. `denom` still explodes on repetitive series

`denom = max(hi - lo, 1e-12)` blows up when `hi ≈ lo`.

**Fix:** `denom = max(hi - lo, 1e-3 * hi, 1e-9)`

### 6. `hi_q=95` contradicts `expected_anomaly_rate=0.10`

If up to 10% of windows are anomalous, P95 lands inside the anomalies and `hi` is
inflated.

**Fix:** Tie to the rate: `hi_q = 100 * (1 - rate) - 5`, or lower the default to 85.

---

## Performance & Robustness

| Issue | Fix |
|-------|-----|
| ID parsing is a Python loop of `M * k_fetch` `int()` calls (65M for 100k windows) | `np.asarray(n_ids).astype(np.int64)` per row |
| `Z.tolist()` of the whole matrix doubles memory | Call `.tolist()` per batch inside the loop; remove the "serialise once" comment |
| `_windows(...).copy()` is unnecessary (mean/std allocate new arrays anyway) | Drop the `.copy()` |
| Temp dir leak on exceptions between `mkdtemp` and end of `fit` | Wrap in `try/finally` and call `close()`. Scoring is transductive; DB not needed after fit. |
| `clear()` is unused | Remove it or use it |
| Newer Chroma deprecates `hnsw:*` metadata in favour of `configuration=` | **Verify your Chroma version** — if keys are silently ignored, `search_ef`/`M` do nothing |

---

## Key Insight: What Actually Affects Ranking

> `score_w = (d_tau - lo) / (hi - lo)` is an **increasing affine function** of
> `d_tau`, and the cumsum averaging is linear. So `lo`, `hi`, and `p`'s radius
> role do **not** affect the ranking → not AUC or VUS. They only matter for the
> binary cut.
>
> The ranking is determined by `d_tau`, i.e. by **`tau`**, and `p` influences it
> only through `tau`.
>
> **When tuning for threshold-free metrics, tune `tau` (via `p`, `rate`,
> `tau_min`, `tau_max`), not `lo_q`/`hi_q`.**

---

## Proposed Patch

### `_score_windows`

```python
def _score_windows(self, Xw, N=None):
    M, W = Xw.shape
    if M < 2 * W:
        raise ValueError(f"Series too short: need >= 3W-1 points for W={W}")
    N = M if N is None else N
    tau = self._compute_tau(N, self.p, self.expected_anomaly_rate,
                            self.tau_min, self.tau_max)
    tau = max(1, min(tau, M - 2 * W + 1))          # genuine neighbours per window
    k_fetch = min(tau + 2 * W + self.margin, M)

    mean = Xw.mean(axis=1, keepdims=True)
    std = np.maximum(Xw.std(axis=1, keepdims=True), 1e-3 * Xw.std() + 1e-12)
    Xz = (Xw - mean) / std

    self._db.set_collection("rafa_v2", search_ef=2 * k_fetch)
    self._db.ingest(Xz)
    nb_ids, nb_d2 = self._db.query_batch(Xz, k_fetch=k_fetch)

    dt = np.abs(nb_ids - np.arange(M)[:, None])
    valid = ~np.isnan(nb_d2) & (nb_ids >= 0) & (dt >= W)
    masked = np.where(valid, np.maximum(nb_d2, 0.0), np.inf)
    tau = min(tau, masked.shape[1])
    d_tau = np.sqrt(np.partition(masked, tau - 1, axis=1)[:, tau - 1] / W)

    finite = np.isfinite(d_tau)
    if finite.sum() < 2:
        raise RuntimeError("Fewer than 2 windows have tau genuine neighbours; "
                           "reduce tau/p/rate or W.")
    lo, hi = np.percentile(d_tau[finite], [self.lo_q, self.hi_q])
    denom = max(hi - lo, 1e-3 * hi, 1e-9)
    scores = (d_tau - lo) / denom
    scores[~finite] = scores[finite].max() + 1.0
    self._calib_lo, self._calib_hi = lo, hi
    self._calib_r, self._tau = lo + self.p * (hi - lo), tau
    return scores, d_tau
```

### `fit`

```python
self._db = VectorDB(path=self._db_dir)      # remove the set_collection line here
try:
    wscores, d_tau = self._score_windows(Xw)
finally:
    self.close()
```

### `query_batch` ID parsing

```python
ids_arr[row, :n] = np.asarray(n_ids).astype(np.int64)
```

### Docstring note

> I'd drop the negative clipping at 0 on scores. Negative scores for very dense
> windows are harmless, and they keep ranking information. The docstring should
> just say `[~0, ~1+]` approximately.

---

## Tests Still Worth Adding

1. **Brute-force exact `d_tau`** on a 2k-point series vs. the Chroma path
   (recall + off-by-one check).
2. **Sine wave with a spike**, a long flat segment, and a near-flat noisy segment
   (to verify fix 3 — no false anomalies in quiet segments).
3. **Edge cases:** `M = 2W` (minimum valid) and `M = 2W - 1` (must raise).
4. **Ranking invariance:** Confirm the ranking is unchanged when varying
   `lo_q`/`hi_q` (validates the key insight above).
