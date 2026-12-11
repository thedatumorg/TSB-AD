"""RAFA — self-reference far-neighbour anomaly scoring (Chroma-backed).

All sliding windows of a series are ingested into one temporary Chroma
HNSW collection (cleaned up afterwards).  Every window then retrieves its
``k`` nearest neighbours (excluding itself) and counts how many of them are
*far* (RMS distance > ``T``, where ``T`` is the ``(1 - expected_anomaly_rate)``
percentile of the per-window nearest-neighbour RMS distances, e.g. rate 10% ->
the 90th percentile of the distances).  That far-neighbour count ``c``
is mapped to a [0, 1] anomaly score with a logistic curve anchored at:

    c = 0              -> 0    (all k neighbours close  => normal)
    c = k - C          -> 0.5  (C = expected_anomaly_rate * k)
    c = k              -> 1    (all k neighbours far    => anomalous)

Windows whose own neighbourhood is mostly far from them are the anomalies.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid

import numpy as np

from .base import BaseDetector
from .vector_db import VectorDB


class RAFA(BaseDetector):
    """Self-reference far-neighbour count anomaly detector.

    Parameters
    ----------
    slidingWindow : int
        Window length (timesteps) used for retrieval and scoring.
    k_query : int
        Number of self nearest neighbours retrieved per window.
    expected_anomaly_rate : float
        Expected fraction of anomalous windows (e.g. 0.05 = 5%).  Used twice:
        the far-neighbour threshold ``T`` is the ``(1 - expected_anomaly_rate)``
        percentile of the per-window nearest-neighbour RMS distances (so ~
        ``expected_anomaly_rate`` of the windows sit beyond it), and the
        sigmoid anchor C is ``expected_anomaly_rate * k``.
    n_jobs : int
        Accepted for API compatibility (unused; Chroma handles parallelism).
    """

    def __init__(self, slidingWindow=100, k_query=100,
                 expected_anomaly_rate=0.05, n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.k_query = int(k_query)
        self.expected_anomaly_rate = float(expected_anomaly_rate)
        self.n_jobs = int(n_jobs)
        self._db_dir = None
        self._db = None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _windows(x, w):
        n = len(x)
        if n < w:
            return np.atleast_2d(x).T
        return np.array([x[i:i + w] for i in range(n - w + 1)])

    @staticmethod
    def _sigmoid(far, k, rate):
        """Logistic map anchored at far=0 -> ~0, far=k-C -> 0.5, far=k -> ~1.

        ``1 / (1 + exp(-a * (far - (k - C))))`` with ``C = rate * k`` and
        ``a = log(999) / C`` so the top anchor lands at 0.999 and the bottom
        at ~0 (e.g. k=100, rate=0.05: C=5, a = 1.38).
        """
        c = max(rate * k, 1.0)
        a = np.log(999.0) / c
        mid = max(k - c, 0)
        return 1.0 / (1.0 + np.exp(-a * (np.asarray(far, dtype=float) - mid)))

    def _score_windows(self, Xw):
        M, W = Xw.shape
        k = min(self.k_query, max(M - 1, 1))
        self._db.ingestTimeseriesBatch(Xw)
        _, dists = self._db.queryTimeseriesBatch(
            Xw, k=k, exclude_row=list(range(M)))
        # Normalise raw L2 to per-dimension RMS so distances are scale-free
        # (identical windows -> 0, orthogonal z-scored windows -> ~sqrt(2)).
        rms = dists / np.sqrt(max(W, 1))
        # Per-series calibration: "far" = beyond the percentile of NN
        # distances matching the expected anomaly rate (rate 10% -> 90th pct)
        T = float(np.percentile(rms[:, 0], 100.0 * (1.0 - self.expected_anomaly_rate)))
        far = (rms > T).sum(axis=1)
        return self._sigmoid(far, k, self.expected_anomaly_rate), far, k

    # ------------------------------------------------------------------ #
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).ravel()
        W = self.slidingWindow
        Xw = self._windows(X, W)
        self._db_dir = tempfile.mkdtemp(prefix="rafa_selfref_")
        self._db = VectorDB(path=self._db_dir)
        self._db.setCollection("rafa", uuid.uuid4().hex)

        wscores, far, k = self._score_windows(Xw)

        # pad per-window scores back to per-timestep resolution (mean overlap)
        M = len(wscores)
        csum = np.concatenate([[0.0], np.cumsum(wscores)])
        t = np.arange(len(X))
        hi = np.minimum(t, M - 1)
        lo = np.clip(t - W + 1, 0, M - 1)
        raw = csum[hi + 1] - csum[lo]
        count = (hi - lo + 1).astype(float)
        score = np.where(count > 0, raw / np.maximum(count, 1), 0.0)
        self.decision_scores_ = score
        self.far_counts_ = far
        self.effective_k_ = k
        return self._set_n_classes(y)._process_decision_scores()

    def decision_function(self, X):
        return self.decision_scores_

    def close(self):
        """Release the Chroma client and drop the temporary DB directory."""
        if self._db is not None:
            self._db.close()
            shutil.rmtree(self._db_dir, ignore_errors=True)
            self._db = None
        return self
