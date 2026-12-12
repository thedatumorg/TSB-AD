"""Tests for the RAFA v3 self-reference sparsity detector.

Covers:
  1. Score range and quantization: score = 1 - (k_in_radius / k) must lie
     in [0, 1] and be a multiple of 1/k on the window grid.
  2. Calibration: radius = P(q_hi) and p = P(q_lo)/P(q_hi) of the kNN
     distance distribution (checked against a brute-force recompute).
  3. Spike detection: a level spike must score above quiet segments.
  4. Edge cases: n < W must raise; n == W must run and produce finite
     scores.
  5. Scoring path: per-window in-radius counts vs. brute force
     (Chroma/HNSW path), on a small series.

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
def test_scores_range_and_quantization():
    W = 32
    k = 5
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 2000))
    d = RAFA(slidingWindow=W, n_neighbors=k).fit(x)
    s = d.decision_scores_
    assert s.shape == (len(x),)
    assert np.isfinite(s).all()
    assert s.min() >= 0.0 and s.max() <= 1.0
    allowed = np.round(np.arange(k + 1) / k, 10)
    vals = np.unique(np.round(s, 10))
    for v in vals:
        assert min(abs(v - a) for a in allowed) < 1e-8, (v, allowed)
    d.close()


# --------------------------------------------------------------------------- #
# 2. Calibration values vs. brute force
# --------------------------------------------------------------------------- #
def _knn_dist_sample(x, W, k, n_calib, seed=0):
    """kNN (squared L2) distance distribution within a sample of rows.

    Mirrors RAFA._calibrate: sample rows, full pairwise matrix on the
    sample (diagonal -> inf), per-row k smallest off-diagonal distances.
    """
    n = len(x)
    M = n - W + 1
    X = x.reshape(-1)
    rows = [X[i:i + W] for i in range(M)]
    Z = np.stack([r if r.std() < 1e-12 else (r - r.mean()) / r.std()
                  for r in rows])
    sel = np.random.default_rng(seed).choice(M, n_calib, replace=False)
    S = Z[sel]
    sq = (S ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (S @ S.T), 0.0)
    np.fill_diagonal(d2, np.inf)
    part = np.argpartition(d2, k, axis=1)[:, :k]
    return d2[np.arange(n_calib)[:, None], part]


def test_calibration_matches_brute_force():
    W = 32
    k = 5
    rate = 0.05
    n_calib = 200
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 3000))
    d = RAFA(slidingWindow=W, n_neighbors=k, expected_anomaly_rate=rate,
             calib_samples=n_calib).fit(x)
    cal = d._calib
    assert cal['q_lo'] == 5.0 and cal['q_hi'] == 95.0
    assert cal['n_sample'] == n_calib

    d2s = _knn_dist_sample(x, W, k, n_calib)  # squared-L2, same as Chroma
    p_lo = float(np.percentile(d2s, 5))
    p_hi = float(np.percentile(d2s, 95))
    assert abs(cal['radius'] / p_hi - 1.0) < 0.02, (cal['radius'], p_hi)
    assert abs(cal['p'] / (p_lo / p_hi) - 1.0) < 0.05, (cal['p'], p_lo / p_hi)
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


def test_minimum_length_runs():
    W = 16
    # n = W  =>  M = 1 window.  Must run and produce finite scores.
    x = np.random.default_rng(3).normal(0, 1, W)
    d = RAFA(slidingWindow=W).fit(x)
    assert d.decision_scores_.shape == (W,)
    assert np.isfinite(d.decision_scores_).all()
    d.close()


# --------------------------------------------------------------------------- #
# 5. Scoring path vs. brute force
# --------------------------------------------------------------------------- #
def _brute_window_scores(x, W, k, radius):
    """Per-window score = 1 - (#genuine kNN within radius)/k, brute force."""
    n = len(x)
    M = n - W + 1
    X = x.reshape(-1)
    Z = np.stack([r if r.std() < 1e-12 else (r - r.mean()) / r.std()
                  for r in [X[i:i + W] for i in range(M)]])
    idx = np.arange(M)
    sq = (Z ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    mask = (np.abs(idx[:, None] - idx[None, :]) >= W)
    d2f = np.where(mask, d2, np.inf)
    part = np.argpartition(d2f, k, axis=1)[:, :k]
    kdist = d2f[np.arange(M)[:, None], part]
    inr = (kdist <= radius).sum(axis=1)
    return 1.0 - inr / k


def test_scoring_matches_brute_force():
    # Strict monotone ramp: every window is unique, and the k true nearest
    # neighbours of any window are the |dt|-farthest windows (all
    # genuine).  So HNSW must return them exactly, and because no other
    # window folds into a window-start position with a higher score,
    # timeline[start] == win_score[start] holds exactly.
    W = 32
    k = 5
    x = np.linspace(1.0, 500.0, 1200)
    d = RAFA(slidingWindow=W, n_neighbors=k,
             expected_anomaly_rate=0.05, calib_samples=300).fit(x)
    radius = d._calib['radius']
    expected = _brute_window_scores(x, W, k, radius)
    got = d.decision_scores_
    got_w = got[np.arange(len(x) - W + 1)]
    diff = np.abs(got_w - expected)
    # Ties at equal |dt| on a perfect ramp let HNSW and brute force pick
    # different 5th neighbours; allow one quantization step of slack.
    assert diff.max() <= 0.2 + 1e-9, f"max diff {diff.max()}"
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
