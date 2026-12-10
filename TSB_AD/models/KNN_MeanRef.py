"""
KNN_MeanRef: raw-window k-nearest-neighbour detector with a neighbour-mean reference.

Unsupervised: the detector scores the whole series against itself. It does not
use the training prefix, a pretrained model, the filename or the labels.

The series is min-max scaled and cut into sliding windows of one period
(p = find_length_rank, at least 8 points). Each window's neighbours are its
nearest windows in Euclidean distance, excluding trivial matches (windows that
start fewer than p points away). Two window scores are computed:

1. D, the mean distance to the k_dist nearest non-trivial windows.
2. R, the largest absolute pointwise residual between the window and the mean
   of its k_ref nearest non-trivial windows.

Each window score is spread to the points the window covers (a point takes the
mean over its covering windows), min-max scaled and robust-z normalised over
the series (median / MAD, no labels). The point score is max(z(D), z(R)),
min-max scaled.

Series with more than max_windows windows use a stride > 1 so that at most
max_windows windows are compared. One global configuration, nothing is fitted.

Author: Matias Ortiz Diez, Courant Institute of Mathematical Sciences, New York University (mo2273@nyu.edu)
License: Apache-2.0
"""
import numpy as np

from .base import BaseDetector
from ..utils.slidingWindows import find_length_rank

EPS = 1e-12
CHUNK = 4096


def _minmax(p):
    return (p - p.min()) / (p.max() - p.min() + EPS)


def _robust_z(s):
    med = np.median(s)
    return (s - med) / (1.4826 * np.median(np.abs(s - med)) + EPS)


def _fill_nan(s):
    # windows with no admissible neighbour take the largest finite score
    top = np.nanmax(s) if np.isfinite(s).any() else 0.0
    return np.where(np.isnan(s), top, s)


def _spread(starts, s, w, n):
    """Window scores -> point scores: mean over the windows covering each point."""
    acc = np.zeros(n)
    cnt = np.zeros(n)
    for a, v in zip(starts, s):
        acc[a:a + w] += v
        cnt[a:a + w] += 1
    cov = cnt > 0
    out = np.where(cov, acc / np.maximum(cnt, 1), np.nan)
    # points not covered (tail, when stride > 1) take the nearest earlier covered value
    idx = np.where(cov, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


def _window_scores(W, starts, w, k_dist, k_ref):
    import torch

    A = torch.tensor(W, dtype=torch.float32)
    st = torch.tensor(starts)
    k = min(max(k_dist, k_ref), A.shape[0])
    d_out, r_out = [], []
    for i in range(0, len(A), CHUNK):
        B = A[i:i + CHUNK]
        d = torch.cdist(B, A)
        trivial = (st[i:i + CHUNK][:, None] - st[None, :]).abs() < w
        d = d.masked_fill(trivial, float("inf"))
        v, idx = d.topk(k, largest=False)

        vd = v[:, :min(k_dist, k)]
        vd = torch.where(torch.isinf(vd), torch.nan, vd)
        d_out.append(torch.nanmean(vd, 1))

        vr, ir = v[:, :min(k_ref, k)], idx[:, :min(k_ref, k)]
        ok = torch.isfinite(vr).float()
        ref = (A[ir] * ok[:, :, None]).sum(1) / ok.sum(1, keepdim=True).clamp(min=1)
        r = (B - ref).abs().max(1).values
        r[ok.sum(1) == 0] = torch.nan
        r_out.append(r)
    return [_fill_nan(torch.cat(a).numpy().astype(float)) for a in (d_out, r_out)]


class KNN_MeanRef(BaseDetector):
    """
    Parameters
    ----------
    k_dist : int
        Number of nearest non-trivial windows in the distance score.
    k_ref : int
        Number of nearest non-trivial windows averaged into the reference window.
    periodicity : int
        Rank passed to find_length_rank for the window length.
    min_window : int
        Lower bound on the window length.
    max_windows : int
        Upper bound on the number of windows compared (sets the stride).
    """

    def __init__(self, k_dist=5, k_ref=10, periodicity=1, min_window=8, max_windows=20000):
        self.k_dist = k_dist
        self.k_ref = k_ref
        self.periodicity = periodicity
        self.min_window = min_window
        self.max_windows = max_windows

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 2 and X.shape[1] > 1:
            raise ValueError("KNN_MeanRef is a univariate detector.")
        period = find_length_rank(X.reshape(-1, 1), rank=self.periodicity)
        x = _minmax(X.ravel())
        n = len(x)
        w = min(max(int(period), self.min_window), n)
        stride = max(1, int(np.ceil((n - w + 1) / self.max_windows)))
        starts = np.arange(0, n - w + 1, stride)
        W = x[starts[:, None] + np.arange(w)[None, :]]

        s_dist, s_ref = _window_scores(W, starts, w, self.k_dist, self.k_ref)
        p_dist = _minmax(_spread(starts, s_dist, w, n))
        p_ref = _minmax(_spread(starts, s_ref, w, n))
        self.window_ = w
        self.stride_ = stride
        self.decision_scores_ = _minmax(np.maximum(_robust_z(p_dist), _robust_z(p_ref)))
        return self

    def decision_function(self, X):
        """Unsupervised: scores X against itself (nothing is carried over from fit)."""
        return KNN_MeanRef(self.k_dist, self.k_ref, self.periodicity, self.min_window,
                           self.max_windows).fit(X).decision_scores_
