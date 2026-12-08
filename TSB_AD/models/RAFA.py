"""
RAFA -- Retrieval-Augmented Forward Anomaly (zero-shot, self-contained port).

Adapted from ``eeg/anomaly_detection`` ``RafaModel``.  In the TSB-AD benchmark
there is no external ingestion collection, so the reference "collection" is
built from the input series itself: every sliding window is normalised
(zero mean / unit variance), indexed, and each window is scored against its k
nearest normalised windows (self excluded).  The per-window anomaly score is
the L1 distance to the masked mean of the in-bounds neighbours, matching the
``retrieved_distance`` term of the original model (already >= 0, so the ReLU
step is a no-op).

The scoring is otherwise identical in spirit to :class:`KNN`: windows are
produced with :class:`Window` and the score array is padded back to the
original series length.
"""

from __future__ import division
from __future__ import print_function

import math

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_array

from .base import BaseDetector
from .feature import Window


class RAFA(BaseDetector):
    """Zero-shot RAFA detector for univariate time-series anomaly detection.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Proportion of outliers used to derive the decision threshold.

    slidingWindow : int, optional (default=100)
        Length of the sliding window used to build the reference collection.

    n_neighbors : int, optional (default=5)
        Number of nearest normalised windows (self excluded) used to form the
        masked neighbour mean.

    max_distance : float, optional (default=1.0)
        Neighbours whose L2 distance exceeds ``max_distance * window`` are
        masked out of the mean (mirrors the original ``max_distance``).

    n_jobs : int, optional (default=1)
        Jobs for the nearest-neighbour index.

    **kwargs
        Extra keyword arguments forwarded to :class:`BaseDetector`.
    """

    def __init__(self, contamination=0.1, slidingWindow=100, n_neighbors=5,
                 max_distance=1.0, n_jobs=1, **kwargs):
        super(RAFA, self).__init__(contamination=contamination, **kwargs)
        self.slidingWindow = slidingWindow
        self.n_neighbors = n_neighbors
        self.max_distance = max_distance
        self.n_jobs = n_jobs

    def _normalize_windows(self, X):
        """Zero-mean / unit-variance normalisation along each window's axis."""
        mu = X.mean(axis=1, keepdims=True)
        sigma = X.std(axis=1, keepdims=True)
        return (X - mu) / (sigma + 1e-6)

    def _window_scores(self, Xw):
        """Per-window anomaly score from k-NN retrieval (self excluded)."""
        Xn = self._normalize_windows(Xw)
        n = Xn.shape[0]
        k = min(self.n_neighbors, n - 1)
        # query k+1 so that after dropping self we keep k neighbours
        nn = NearestNeighbors(n_neighbors=k + 1, metric='euclidean',
                              n_jobs=self.n_jobs).fit(Xn)
        dist, idx = nn.kneighbors(Xn)

        length = Xn.shape[1]
        bound = self.max_distance * length
        scores = np.zeros(n)
        for i in range(n):
            neigh_idx = idx[i, 1:]
            neigh_dist = dist[i, 1:]
            neigh = Xn[neigh_idx]
            mask = (neigh_dist < bound).astype(float)
            count = mask.sum()
            if count > 0:
                queried = (neigh * mask[:, None]).sum(axis=0) / count
            else:
                queried = neigh[0]
            scores[i] = np.abs(Xn[i] - queried).mean()
        return scores

    def fit(self, X, y=None):
        """Fit the detector and compute per-timestep decision scores.

        Parameters
        ----------
        X : numpy array of shape (n_samples,) or (n_samples, 1)
            The input time series.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        X = check_array(X)

        w = self.slidingWindow
        if n_samples <= w:
            # Not enough samples to form a window: fall back to a global
            # z-score based outlyingness so the detector stays well defined.
            z = np.abs((X - X.mean(axis=0, keepdims=True)) /
                       (X.std(axis=0, keepdims=True) + 1e-6))
            self.decision_scores_ = z.ravel()
            self._process_decision_scores()
            return self

        Xw = Window(window=w).convert(X)  # (n - w + 1, w)
        win_scores = self._window_scores(Xw)

        # pad back to the original length (same scheme as KNN)
        if win_scores.shape[0] < n_samples:
            pad = math.ceil((w - 1) / 2)
            self.decision_scores_ = np.array(
                [win_scores[0]] * pad + list(win_scores) +
                [win_scores[-1]] * ((w - 1) // 2))
        else:
            self.decision_scores_ = win_scores[:n_samples]

        self._process_decision_scores()
        return self

    def decision_function(self, X):
        """Return the anomaly scores computed during :meth:`fit`.

        The zero-shot RAFA model scores the fitted series; for a given ``X``
        the stored per-timestep decision scores are returned.
        """
        check_is_fitted_attr = getattr(self, 'decision_scores_', None)
        if check_is_fitted_attr is None:
            raise ValueError("RAFA instance is not fitted yet. Call 'fit' "
                             "before using decision_function.")
        return self.decision_scores_
