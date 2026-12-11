"""RAFA — self-reference far-neighbour anomaly scoring (Chroma-backed).

All sliding windows of a series are ingested into one temporary Chroma
HNSW collection (cleaned up afterwards).  Every window then retrieves its
``k`` nearest neighbours (excluding itself) and counts how many of them are
*far* (L2 distance > ``anomaly_distance``).  That far-neighbour count ``c``
is mapped to a [0, 1] anomaly score with a logistic curve anchored at:

    c = 0              -> 0    (all k neighbours close  => normal)
    c = k - C          -> 0.5  (C = max_anomalies_cluster)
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
    max_anomalies_cluster : int
        Sigmoid anchor offset C: far count ``k - C`` maps to 0.5.
    anomaly_distance : float
        Distance threshold above which a neighbour counts as "far".
    n_jobs : int
        Accepted for API compatibility (unused; Chroma handles parallelism).
    """

    def __init__(self, slidingWindow=100, k_query=100,
                 max_anomalies_cluster=5, anomaly_distance=0.5, n_jobs=1,
                 contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.k_query = int(k_query)
        self.max_anomalies_cluster = int(max_anomalies_cluster)
        self.anomaly_distance = float(anomaly_distance)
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
    def _sigmoid(far, k, cluster):
        """Logistic map anchored at far=0 -> ~0, far=k-C -> 0.5, far=k -> ~1.

        ``1 / (1 + exp(-a * (far - (k - C))))`` with
        ``a = log(999) / C`` so the top anchor lands at 0.999 and the bottom
        at ~0 (e.g. k=100, C=5: a = 1.38).
        """
        c = max(cluster, 1)
        a = np.log(999.0) / c
        mid = max(k - c, 0)
        return 1.0 / (1.0 + np.exp(-a * (np.asarray(far, dtype=float) - mid)))

    def _score_windows(self, Xw):
        M, W = Xw.shape
        k = min(self.k_query, max(M - 1, 1))
        self._db.ingestTimeseriesBatch(Xw)
        _, dists = self._db.queryTimeseriesBatch(
            Xw, k=k, exclude_row=list(range(M)))
        # Normalise raw L2 to per-dimension RMS so ``anomaly_distance`` is
        # scale-free (identical windows -> 0, orthogonal z-scored windows ->
        # ~sqrt(2)). On this scale, 0.5 ~ cosine-similarity below ~0.875.
        rms = dists / np.sqrt(max(W, 1))
        far = (rms > self.anomaly_distance).sum(axis=1)
        return self._sigmoid(far, k, self.max_anomalies_cluster), far, k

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
