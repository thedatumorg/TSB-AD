"""RAFA — self-reference kNN anomaly scoring (Chroma-backed).

Each sliding window is scored against the series' *own* windows: retrieve the
k nearest windows (excluding itself) via a Chroma HNSW collection, build a
local normal reference as the mean of the relevant neighbours (L2 distance <
``max_distance * W``), and score the window by its L1 distance to that
reference.  Windows far from their own local context are anomalous.
"""

from __future__ import annotations

import tempfile
import uuid

import numpy as np

from .base import BaseDetector
from .vector_db import VectorDB


class RAFA(BaseDetector):
    """Self-reference kNN anomaly detector.

    Parameters
    ----------
    slidingWindow : int
        Window length (timesteps) used for retrieval and scoring.
    n_neighbors : int
        Number of self nearest neighbours (k) per window.
    max_distance : float
        Neighbour relevance threshold, scaled by window length.
    n_jobs : int
        Accepted for API compatibility (unused; Chroma handles parallelism).
    """

    def __init__(self, slidingWindow=100, n_neighbors=5, max_distance=1.0,
                 n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.n_neighbors = int(n_neighbors)
        self.max_distance = float(max_distance)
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
        M = Xw.shape[0]
        self._db.ingestTimeseriesBatch(Xw)
        neigh, dists = self._db.queryTimeseriesBatch(
            Xw, k=self.n_neighbors, exclude_row=list(range(M)))
        limit = self.max_distance * Xw.shape[1]
        mask = dists < limit
        # per-row neighbour mean over relevant neighbours (fallback: all)
        nnz = mask.sum(axis=1)
        ref = (neigh * mask[:, :, None]).sum(axis=1) / np.where(
            mask.any(axis=1), nnz, neigh.shape[1])[:, None]
        qz = (Xw - Xw.mean(axis=1, keepdims=True)) / (Xw.std(axis=1, keepdims=True) + 1e-6)
        return np.abs(qz - ref).sum(axis=1)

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
            import shutil
            shutil.rmtree(self._db_dir, ignore_errors=True)
            self._db = None
        return self
