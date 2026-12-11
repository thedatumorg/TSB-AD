"""RAFA — self-reference neighbour-distance anomaly scoring (Chroma-backed).

All sliding windows of a series are ingested into one temporary Chroma
HNSW collection (cleaned up afterwards).  Every window retrieves its ``k``
nearest neighbours (excluding itself) and scores how *isolated* it is.

Score is a **non-saturating** isolation measure: the mean RMS-normalised
distance to those ``k`` neighbours, warped with ``log1p`` so large (anomalous)
distances keep their ordering without clipping to a ceiling (the old
sigmoid far-count saturated, flattening the whole series).  The result is a
continuous, monotone-in-isolation per-window score, so windows that sit far
from their local neighbourhood (anomalies) rank highest without the
near-flat collapse seen on low-variance series.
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
        Number of self nearest neighbours used per window for the isolation score.
    n_jobs : int
        Accepted for API compatibility (unused; Chroma handles parallelism).
    anomaly_distance : float
        Kept for API compatibility (unused by the non-saturating score).
    max_anomalies_cluster : int
        Kept for API compatibility (unused by the non-saturating score).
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

    def _score_windows(self, Xw):
        M, W = Xw.shape
        k = min(self.k_query, max(M - 1, 1))
        self._db.ingestTimeseriesBatch(Xw)
        _, dists = self._db.queryTimeseriesBatch(
            Xw, k=k, exclude_row=list(range(M)))
        # Per-dimension RMS so the score is scale-free (identical windows ->
        # 0, orthogonal z-scored windows -> ~sqrt(2)).
        rms = dists / np.sqrt(max(W, 1))
        # Non-saturating isolation score: mean log1p distance to the k
        # self-neighbours.  log1p keeps the ordering of raw distance while
        # compressing only the very top, so anomalous (isolated) windows rank
        # highest without the whole series clipping to a flat ceiling.
        score = np.log1p(rms).mean(axis=1)
        return score

    # ------------------------------------------------------------------ #
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float).ravel()
        W = self.slidingWindow
        Xw = self._windows(X, W)
        self._db_dir = tempfile.mkdtemp(prefix="rafa_selfref_")
        self._db = VectorDB(path=self._db_dir)
        self._db.setCollection("rafa", uuid.uuid4().hex)

        wscores = self._score_windows(Xw)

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
