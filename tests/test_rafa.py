"""Tests for the RAFA v3 self-reference sparsity detector.

Covers:
  1. Score shape/finiteness and bounds: default (density-only) score =
     max(0, 1 - count/median_s_in_r), so 0 <= score <= 1.
  2. Calibration: radius = P50 of the kNN squared-L2 distance sample
     (checked against a brute-force recompute).
  3. Spike detection: a level spike must score above quiet segments.
  4. Edge cases: series shorter than 2W must raise an actionable error
     (too short for RAFA calibration with that window).
  5. Scoring path: per-window count vs. brute force (Chroma/HNSW
     path), on a small series.

Run with pytest, or standalone:
    ./.venv/bin/python tests/test_rafa.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from TSB_AD.models.RAFA import RAFA  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Range + quantization
# --------------------------------------------------------------------------- #
def test_scores_shape_and_bounds():
    W = 32
    k = 5
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 2000))
    d = RAFA(slidingWindow=W, n_neighbors=k).fit(x)
    s = d.decision_scores_
    assert s.shape == (len(x),)
    assert np.isfinite(s).all()
    # Default = density only: score = max(0, 1 - count/median_s_in_r) in [0, 1]
    # (median_s_in_r = median in-radius count over the calibration rows).
    assert s.max() <= 1.0 + 1e-9
    assert s.min() >= 0.0  # ReLU clamped
    d.close()


# --------------------------------------------------------------------------- #
# 2. Calibration values vs. brute force
# --------------------------------------------------------------------------- #
def _knn_dist_sample(Z, k, n_calib, step=1, seed=0):
    """kNN (squared L2) distance distribution within a sample of rows.

    Mirrors RAFA._calibrate_pooled: sample rows on a stride-W grid, full
    pairwise matrix on the sample (diagonal -> inf; grid spacing >= W makes
    every off-diagonal pair genuine), per-row k smallest distances.
    ``Z`` is the exact window matrix RAFA._make_windows produces (raw,
    strided by RAFA.step), so the row set matches the detector's.
    """
    W = Z.shape[1]
    M = Z.shape[0]
    s = min(n_calib, M)
    grid = np.arange(0, M, max(W // step, 1))
    if grid.size <= s:
        sel = grid
    else:
        sel = grid[np.unique(np.linspace(0, grid.size - 1, s).astype(int))]
    s = sel.size
    k_eff = min(k, s - 1)
    S = Z[sel]
    sq = (S ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (S @ S.T), 0.0)
    np.fill_diagonal(d2, np.inf)  # only the self-pair is excluded (as in RAFA)
    part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
    return d2[np.arange(s)[:, None], part]


def test_calibration_matches_brute_force():
    W = 32
    k = 5
    n_calib = 200
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 3000))
    # Calibration is exposed as RETURN VALUES (no stored _calib state):
    # radius, med_dist, median_s_in_r (median in-radius count, calib rows),
    # max_s_in_r.
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=n_calib)
    Z, _ = d._make_windows(x)
    d._calibrate_pooled(Z)  # stores results on the instance
    radius, med_dist, median_s_in_r, _ = (
        d._radius, d._calib_med, d._median_s_in_r, d._max_s_in_r)
    assert radius > 0.0 and np.isfinite(radius)
    assert np.isfinite(med_dist) and med_dist >= 0.0
    assert np.isfinite(median_s_in_r) and median_s_in_r > 0.0

    d2s = _knn_dist_sample(Z, k, n_calib, step=d.step)  # squared-L2, same as Chroma
    # radius = P(radius_percentile*100); default radius_percentile=0.15 -> P15
    pct = d.radius_percentile * 100
    p = float(np.percentile(d2s, pct))
    assert abs(radius / p - 1.0) < 0.02, (radius, p)
    d.close()


# --------------------------------------------------------------------------- #
# 3. Spike detection vs. quiet segments
# --------------------------------------------------------------------------- #
def test_spike_scores_higher_than_quiet():
    W = 32
    t = np.arange(1500)
    series = np.sin(2 * np.pi * t / 20.0) * 2.0
    flat = np.full(400, 5.0)
    series = np.concatenate([series, flat])
    spike_start = len(series)
    series = np.concatenate([series, np.full(50, 80.0)])
    spike = slice(spike_start, spike_start + 50)
    quiet = slice(200, 800)

    d = RAFA(slidingWindow=W, n_neighbors=5).fit(series)
    s = d.decision_scores_
    assert np.median(s[spike]) > np.median(s[quiet]), (
        np.median(s[spike]), np.median(s[quiet]))
    d.close()


# --------------------------------------------------------------------------- #
# 4. Edge cases
# --------------------------------------------------------------------------- #
def test_shorter_than_window_raises():
    W = 16
    x = np.random.default_rng(2).normal(0, 1, W - 1)
    d = RAFA(slidingWindow=W)
    try:
        d.fit(x)
        raised = False
    except ValueError:
        raised = True
    finally:
        d.close()
    assert raised, "expected ValueError for n < W"


def test_too_short_for_window_raises():
    W = 16
    # n = W < 2W => the single window has no genuine (W-separated)
    # neighbour, so calibration cannot run: fit() must raise up front,
    # telling the caller to use a shorter window or a longer series.
    x = np.random.default_rng(3).normal(0, 1, W)
    d = RAFA(slidingWindow=W)
    try:
        d.fit(x)
        raised = False
    except ValueError:
        raised = True
    finally:
        d.close()
    assert raised, "expected ValueError for n < 2W"


# --------------------------------------------------------------------------- #
# 5. Scoring path vs. brute force
# --------------------------------------------------------------------------- #
def _brute_window_scores(Z, gidx, k, radius, median_count, margin=20):
    """Per-window score = max(0, 1 - count/median_count), brute force.

    Mirrors RAFA._score_windows: fetch the top ``k_fetch`` candidates
    (including self/overlaps), drop non-genuine rows, and count ALL
    remaining genuine neighbours within radius:

        s_in_r_i  = # genuine neighbours within radius (squared L2)
        score_i   = max(0, 1 - s_in_r_i / median_count)

    ``Z`` / ``gidx`` are the exact window rows and GLOBAL start positions
    RAFA._make_windows produces (raw, strided by RAFA.step), so the row
    set and the genuine-ness test (|dt| >= W) match the detector's.
    """
    n = gidx[-1] + Z.shape[1]
    M = Z.shape[0]
    W = Z.shape[1]
    sq = (Z ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    k_fetch = max(k, min(k + 2 * W + margin, M))
    if k_fetch >= M:  # argpartition kth must be < M; take all columns
        part = np.arange(M)[:, None].repeat(M, axis=1)
    else:
        part = np.argpartition(d2, k_fetch, axis=1)[:, :k_fetch]
    cand = part
    cdist = d2[np.arange(M)[:, None], part]
    s_in_r = np.zeros(M)
    pos = np.asarray(gidx)
    for i in range(M):
        # cand[i] = candidate ROW index; convert to GLOBAL positions
        # (gidx) and test genuine-ness there (|dt| >= W), exactly as
        # RAFA._score_windows does with its ingestion IDs.
        candg = pos[cand[i]]
        genuine = (candg != pos[i]) & (np.abs(candg - pos[i]) >= W)
        cc = candg[genuine]
        dd = cdist[i][genuine]
        # radius filter FIRST (mirrors RAFA._score_windows): drop
        # out-of-radius candidates before dedup, so a far candidate can
        # never anchor the dedup and block a near one.
        in_r = dd <= radius
        cc, dd = cc[in_r], dd[in_r]
        # mutual dedup (mirrors RAFA._mutual_dedup): sort by ID, keep a
        # candidate only when it is >= W away from the last kept one
        if cc.size > 1:
            order = np.argsort(cc, kind="stable")
            cc, dd = cc[order], dd[order]
            keep = [0]
            for j in range(1, cc.size):
                if cc[j] - cc[keep[-1]] >= W:
                    keep.append(j)
            cc, dd = cc[keep], dd[keep]
        s_in_r[i] = float(cc.size)
    if median_count < 1e-12:
        return np.ones(M)
    exp_win = np.maximum(1.0 - s_in_r / median_count, 0.0)
    return exp_win


def test_scoring_matches_brute_force():
    # Monotone ramp + small noise: RAW windows of a linear ramp are all
    # distinct (each is shifted by a constant offset), and their pairwise
    # squared-L2 distances are monotone in the offset gap, so HNSW's
    # top-k_fetch candidates match the exact top-k_fetch.
    W = 32
    k = 5
    rng = np.random.default_rng(1)
    x = np.linspace(1.0, 500.0, 1200) + 0.01 * rng.normal(0, 1, 1200)
    # Same calibration fit() computes (n < max_chunk -> one chunk, so its
    # per-chunk window set is exactly this): radius + median in-radius
    # count over the calibration rows (the scoring baseline).
    # step=1: the brute-force reference below builds stride-1 windows.
    proto = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=300, step=1)
    Z, idx = proto._make_windows(x)
    proto._calibrate_pooled(Z)  # stores results on the instance
    radius, median_s_in_r = proto._radius, proto._median_s_in_r
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=300, step=1,
             use_knn_distance=False).fit(x)
    expected = _brute_window_scores(Z, idx, k, radius, median_s_in_r)
    # Fold window scores onto the timeline exactly as RAFA.fit does:
    # center-join (score at window center, max-merge duplicates) +
    # linear interpolation between centers.
    n = len(x)
    centers = np.clip(idx + W // 2, 0, n - 1)
    unique_c, inv = np.unique(centers, return_inverse=True)
    merged = np.zeros(unique_c.size)
    np.maximum.at(merged, inv, expected)
    exp_tl = np.interp(np.arange(n), unique_c, merged)
    got = d.decision_scores_
    diff = np.abs(got - exp_tl)
    assert diff.max() < 0.1, f"max diff {diff.max()}"
    assert diff.mean() < 0.05, f"mean diff {diff.mean()}"
    d.close()


def _run_all():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} RAFA tests passed.")


if __name__ == "__main__":
    _run_all()
