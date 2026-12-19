"""Tests for the RAFA v3 self-reference sparsity detector.

Covers:
  1. Score shape/finiteness and bounds: default (density-only) score =
     2.0 * max(0, 1 - count/avg) (cap ablation), so 0 <= score <= 2.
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
    # Default = density only: score = 2.0 * max(0, 1 - count/avg) in [0, 2]
    # (cap ablation rescales density to [0, 2]; see RAFA.fit).
    assert s.max() <= 2.0 + 1e-9
    assert s.min() >= 0.0  # ReLU clamped
    d.close()


# --------------------------------------------------------------------------- #
# 2. Calibration values vs. brute force
# --------------------------------------------------------------------------- #
def _knn_dist_sample(x, W, k, n_calib, seed=0):
    """kNN (squared L2) distance distribution within a sample of rows.

    Mirrors RAFA._calibrate_pooled: sample rows on a stride-W grid, full
    pairwise matrix on the sample (diagonal -> inf; grid spacing >= W makes
    every off-diagonal pair genuine), per-row k smallest distances.
    Windows are RAW (un-normalized), exactly as _make_windows produces.
    """
    n = len(x)
    M = n - W + 1
    X = x.reshape(-1)
    Z = np.stack([X[i:i + W] for i in range(M)])
    s = min(n_calib, M)
    grid = np.arange(0, M, W)
    if grid.size <= s:
        sel = grid
    else:
        sel = grid[np.unique(np.linspace(0, grid.size - 1, s).astype(int))]
    s = sel.size
    k_eff = min(k, s - 1)
    S = Z[sel]
    sq = (S ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (S @ S.T), 0.0)
    overlap = np.abs(sel[:, None] - sel[None, :]) < W  # diagonal + near-duplicates
    d2[overlap] = np.inf
    part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
    return d2[np.arange(s)[:, None], part]


def test_calibration_matches_brute_force():
    W = 32
    k = 5
    n_calib = 200
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 3000))
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=n_calib).fit(x)
    cal = d._calib
    assert set(cal) == {'radius', 'avg_samples_in_radius', 'n_sample'}
    M = len(x) - W + 1
        # pooled calibration samples up to calib_samples rows
    assert cal['n_sample'] == min(n_calib, M)
    assert np.isfinite(cal['avg_samples_in_radius']) and cal['avg_samples_in_radius'] > 0.0

    d2s = _knn_dist_sample(x, W, k, n_calib)  # squared-L2, same as Chroma
    # radius = P(radius_percentile*100); default radius_percentile=0.15 -> P15
    pct = d.radius_percentile * 100
    p = float(np.percentile(d2s, pct))
    assert abs(cal['radius'] / p - 1.0) < 0.02, (cal['radius'], p)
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
def _brute_window_scores(x, W, k, radius, avg_count, margin=20):
    """Per-window score = max(0, 1 - count/avg_count), brute force.

    Mirrors RAFA._score_windows: fetch the top ``k_fetch`` candidates
    (including self/overlaps), drop non-genuine rows, and count ALL
    remaining genuine neighbours within radius:

        s_in_r_i  = # genuine neighbours within radius (squared L2)
        score_i   = max(0, 1 - s_in_r_i / avg_count)

    Windows are RAW (un-normalized), matching RAFA._make_windows — the
    detector no longer z-scores each window (see RAFA module docstring).
    """
    n = len(x)
    M = n - W + 1
    X = x.reshape(-1)
    Z = np.stack([X[i:i + W] for i in range(M)])
    idx = np.arange(M)
    sq = (Z ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    k_fetch = max(k, min(k + 2 * W + margin, M))
    part = np.argpartition(d2, k_fetch, axis=1)[:, :k_fetch]
    cand = part
    cdist = d2[np.arange(M)[:, None], part]
    s_in_r = np.zeros(M)
    for i in range(M):
        genuine = (cand[i] != i) & (np.abs(cand[i] - i) >= W)
        cc = cand[i][genuine]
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
    if avg_count < 1e-12:
        return np.ones(M)
    exp_win = np.maximum(1.0 - s_in_r / avg_count, 0.0)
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
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=300, use_knn_distance=False).fit(x)
    radius = d._calib['radius']
    expected = _brute_window_scores(x, W, k, radius, d._calib['avg_samples_in_radius'])
    # Fold window scores onto the timeline exactly as RAFA.fit does:
    # center-join (score at window center, max-merge duplicates) +
    # linear interpolation between centers.
    n = len(x)
    M = n - W + 1
    centers = np.clip(np.arange(M) + W // 2, 0, n - 1)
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
