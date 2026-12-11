"""Tests for the RAFA v2 self-reference sparsity detector.

Covers the "Tests Still Worth Adding" items from REVIEW_RAFA.md:

1. Brute-force exact ``d_tau`` vs. the Chroma path (recall + off-by-one).
2. Sine wave + spike, long flat segment, near-flat noisy segment — quiet
   segments must not be flagged as anomalies (fix #3, scale-relative z-floor).
3. Edge cases: ``M = 2W`` (minimum valid, must run) and
   ``M = 2W - 1`` (must raise).
4. Ranking invariance: varying ``lo_q``/``hi_q`` must not change the ranking
   (score is an increasing affine function of ``d_tau``).

Run with pytest, or standalone:
    ./.venv/bin/python tests/test_rafa.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

# Make the repo importable when running standalone from the tests/ dir.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from TSB_AD.models.RAFA import RAFA  # noqa: E402


def _windows(x, W):
    n = len(x)
    if n < W:
        raise ValueError("too short")
    return np.lib.stride_tricks.sliding_window_view(x, W)


def _brute_d_tau(Xw, W, tau):
    """Exact d_tau: RMS distance to the tau-th genuine (|dt|>=W) neighbour."""
    M = Xw.shape[0]
    mean = Xw.mean(axis=1, keepdims=True)
    gstd = Xw.std()
    std = np.maximum(Xw.std(axis=1, keepdims=True), 1e-3 * gstd + 1e-12)
    Xz = (Xw - mean) / std

    sq = (Xz ** 2).sum(axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (Xz @ Xz.T)
    d2 = np.maximum(d2, 0.0)

    idx = np.arange(M)
    mask = np.abs(idx[:, None] - idx[None, :]) >= W  # genuine neighbours only
    d2f = np.where(mask, d2, np.inf)
    d2f = np.sort(d2f, axis=1)
    # RMS distance (divide by W) to match RAFA's d_tau = sqrt(d2 / W).
    return np.sqrt(d2f[:, tau - 1] / W)


def _rafa_tau(M, p, rate, tau_min, tau_max, W):
    tau = int(np.clip(round(p * M * rate), tau_min, tau_max))
    return max(1, min(tau, M - 2 * W + 1))


# --------------------------------------------------------------------------- #
# 1. Brute-force exact d_tau vs. Chroma path
# --------------------------------------------------------------------------- #
def test_d_tau_matches_brute_force():
    W = 64
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 2000))

    p, rate, tau_min, tau_max = 0.5, 0.10, 5, 500
    d = RAFA(slidingWindow=W, p=p, expected_anomaly_rate=rate,
             tau_min=tau_min, tau_max=tau_max).fit(x)

    Xw = _windows(x, W)
    M = Xw.shape[0]
    tau = _rafa_tau(M, p, rate, tau_min, tau_max, W)
    exact = _brute_d_tau(Xw, W, tau)

    got = d.d_tau_
    finite = np.isfinite(got)
    assert finite.sum() > 0.9 * M, "too many non-finite d_tau"

    g, e = got[finite], exact[finite]
    corr = np.corrcoef(g, e)[0, 1]
    assert corr > 0.99, f"d_tau rank correlation too low: {corr:.4f}"
    assert np.median(g) > 0.0
    assert abs(np.median(g) / np.median(e) - 1.0) < 0.2, (
        f"median d_tau mismatch: chroma={np.median(g):.4f} exact={np.median(e):.4f}"
    )
    d.close()


# --------------------------------------------------------------------------- #
# 2. Quiet segments must not be flagged as anomalies
# --------------------------------------------------------------------------- #
def test_quiet_segments_not_flagged():
    W = 32
    t = np.arange(1200)
    series = np.sin(2 * np.pi * t / 20.0) * 2.0
    series = np.concatenate([
        series,
        np.full(300, 5.0),
        np.full(200, 7.0) + np.random.default_rng(1).normal(0, 1e-3, 200),
    ])
    spike_start = len(series)
    series = np.concatenate([series, np.full(30, 50.0)])
    spike = slice(spike_start, spike_start + 30)
    flat = slice(1200, 1500)
    nearflat = slice(1500, 1700)

    d = RAFA(slidingWindow=W).fit(series)
    s = d.decision_scores_

    spike_med = np.median(s[spike])
    flat_med = np.median(s[flat])
    nearflat_med = np.median(s[nearflat])

    assert spike_med > flat_med, (spike_med, flat_med)
    assert spike_med > nearflat_med, (spike_med, nearflat_med)
    thr = np.quantile(s, 0.9)
    assert flat_med < thr, (flat_med, thr)
    assert nearflat_med < thr, (nearflat_med, thr)


# --------------------------------------------------------------------------- #
# 3. Edge cases around the M >= 2W boundary
# --------------------------------------------------------------------------- #
def test_edge_case_minimum_valid_runs():
    W = 16
    # M = n - W + 1 = 2W  =>  n = 3W - 1
    n = 3 * W - 1
    x = np.random.default_rng(2).normal(0, 1, n)
    d = RAFA(slidingWindow=W).fit(x)
    assert d.decision_scores_.shape == (n,)
    assert np.isfinite(d.decision_scores_).all()
    d.close()


def test_edge_case_below_minimum_raises():
    W = 16
    # M = 2W - 1  =>  n = 3W - 2  (M < 2W -> must raise)
    n = 3 * W - 2
    x = np.random.default_rng(3).normal(0, 1, n)
    d = RAFA(slidingWindow=W)
    raised = False
    try:
        d.fit(x)
    except (ValueError, RuntimeError):
        raised = True
    finally:
        d.close()
    assert raised, "expected ValueError/RuntimeError for M < 2W"


# --------------------------------------------------------------------------- #
# 4. Ranking invariance to lo_q / hi_q
# --------------------------------------------------------------------------- #
def test_ranking_invariant_to_calibration_percentiles():
    W = 32
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.normal(0, 1, 1500))

    base = RAFA(slidingWindow=W, lo_q=5, hi_q=85).fit(x)
    base_rank = np.argsort(base.decision_scores_)
    base.close()

    for lo_q, hi_q in [(1, 99), (10, 70)]:
        alt = RAFA(slidingWindow=W, lo_q=lo_q, hi_q=hi_q).fit(x)
        alt_rank = np.argsort(alt.decision_scores_)
        alt.close()
        assert (base_rank == alt_rank).mean() > 0.99, (lo_q, hi_q)


# --------------------------------------------------------------------------- #
def _run_all():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} RAFA tests passed.")


if __name__ == "__main__":
    _run_all()