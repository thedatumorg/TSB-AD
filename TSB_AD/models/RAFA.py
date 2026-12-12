"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in z-scored window space,
is sparse: none (or few) of its nearest neighbours lie within the
calibrated "normal" radius.

Calibration (fit time)
----------------------
1. Sample ``calib_samples`` (<= 1000) rows from the collection.
2. Compute the full pairwise distance matrix on the sample.
3. Take the ``q_lo`` / ``q_hi`` percentiles of those distances, where the
   percentiles are derived from the expected anomaly rate (not hardcoded):
   ``q_lo = clip(100 * rate, 1, 50)``, ``q_hi = 100 - q_lo``.
4. ``radius = P(q_hi)`` and ``p = P(q_lo) / P(q_hi)`` (calibrated, not
   a hyperparameter).

Scoring
-------
For every window, fetch its ``n_neighbors`` nearest genuine neighbours
(same-series overlap ``|dt| < W`` excluded) and set

    density = (# neighbours within radius) / n_neighbors        in [0, 1]
    score   = 1 - density

    density 0  ->  all neighbours outside the radius  ->  anomaly
    density 1  ->  dense lookalikes inside the radius ->  normal

``decision_scores_`` uses the higher-is-more-anomalous convention
(expected by the benchmark metrics), so ``score = 1 - density``.
The binary cut is ``score > 1 - p`` (equivalently ``density < p``),
replacing the default contamination-percentile threshold.

Notes
-----
- All windows are z-scored per-window and indexed at stride 1; row index
  = window start-time ID, which enables trivial-match filtering.
- The detector is transductive: ``X`` in ``decision_function`` is ignored.
"""

from __future__ import annotations

import shutil
import tempfile

import numpy as np

from .base import BaseDetector
from .vector_db import VectorDB


class RAFA(BaseDetector):
    """Self-reference sparsity anomaly detector (radius-ratio scoring).

    Parameters
    ----------
    slidingWindow : int
        Window length W (timesteps).
    n_neighbors : int
        Number of genuine nearest neighbours ``k`` used for the density
        ratio (default 5).
    expected_anomaly_rate : float
        Expected fraction of anomalous windows.  Drives the calibration
        percentiles ``q_lo = clip(100*rate, 1, 50)`` and
        ``q_hi = 100 - q_lo`` (e.g. rate=0.05 -> 5/95).
    calib_samples : int
        Maximum number of rows sampled for the pairwise-distance
        calibration (default 1000; the whole collection is used if it is
        smaller).
    margin : int
        Extra neighbours fetched beyond ``k + 2W`` for HNSW recall.
    contamination : float
        Passed to BaseDetector for API compatibility; the binary cut is
        the calibrated ``1 - p`` threshold, not a contamination
        percentile.
    """

    def __init__(self, slidingWindow=64, n_neighbors=5,
                 expected_anomaly_rate=0.05, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.n_neighbors = int(n_neighbors)
        self.expected_anomaly_rate = float(expected_anomaly_rate)
        self.calib_samples = int(calib_samples)
        self.margin = int(margin)
        self.n_jobs = int(n_jobs)
        # Calibration percentiles derived from the expected anomaly rate.
        self.q_lo = float(np.clip(100.0 * self.expected_anomaly_rate, 1.0, 50.0))
        self.q_hi = float(100.0 - self.q_lo)
        self._db_dir = None
        self._db = None
        self._calib = None
        self.decision_scores_ = None

    # ------------------------------------------------------------------ #
    def _window_and_zscore(self, X):
        """Stride-1 windows of length W, each row z-scored.

        Returns (M, W). Raises ValueError if X is shorter than W.
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1)
        n = X.shape[0]
        W = self.slidingWindow
        if n < W:
            raise ValueError(
                f"series length {n} is shorter than slidingWindow {W}")
        M = n - W + 1
        if M > 250_000:
            # Cap memory: stride = ceil((n - W + 1) / 250_000)
            stride = (M + 249_999) // 250_000
            idx = np.arange(0, M, stride)
            M = idx.size
        else:
            stride = 1
            idx = np.arange(M)
        rows = [X[i:i + W] for i in idx]
        Z = np.empty((M, W), dtype=np.float64)
        for r, row in enumerate(rows):
            mu = row.mean()
            sd = row.std()
            Z[r] = row if sd < 1e-12 else (row - mu) / sd
        return Z, idx

    # ------------------------------------------------------------------ #
    def _calibrate(self, Z):
        """Calibrate radius and p on the *neighbourhood (kNN) distance*
        distribution.

        1. Sample ``calib_samples`` (<= 1000) rows from the collection
           (whole collection if smaller), without replacement.
        2. Full pairwise squared-L2 matrix on the sample, minus the
           diagonal; take each row's ``k`` smallest off-diagonal
           distances -> the kNN distance sample (~ s*k values, i.e.
           ~1 million distances for s=1000, k=1000-scale samples).
        3. ``p_lo = P(q_lo)``, ``p_hi = P(q_hi)`` of *that* distribution.
        4. ``radius = p_hi`` and ``p = p_lo / radius``.

        Calibrating on the kNN scale (not the raw all-pairs scale) is
        what makes the scoring threshold meaningful: scoring counts how
        many of a window's ``k`` nearest neighbours fall inside
        ``radius``, so the radius must live on the same distance
        distribution the neighbours are drawn from.
        """
        M = Z.shape[0]
        s = min(self.calib_samples, M)
        k = self.n_neighbors
        if s <= k:
            # Degenerate collection (fewer rows than neighbours): no
            # meaningful radius. radius=inf lets any finite neighbour
            # count as in-radius; windows with no genuine neighbours
            # still score as anomalies.
            self._calib = {'radius': float('inf'), 'p': 0.0,
                           'q_lo': self.q_lo, 'q_hi': self.q_hi,
                           'n_sample': s}
            return float('inf'), 0.0
        rng = np.random.default_rng(0)
        sel = rng.choice(M, size=s, replace=False)
        S = Z[sel]
        # Squared L2, matching Chroma's hnsw:space="l2" distances.
        nrm = (S ** 2).sum(axis=1)
        d2 = nrm[:, None] + nrm[None, :] - 2.0 * (S @ S.T)
        d2 = np.maximum(d2, 0.0)
        np.fill_diagonal(d2, np.inf)
        # Per-row k nearest off-diagonal distances (kNN distribution).
        part = np.argpartition(d2, k, axis=1)[:, :k]
        rows_idx = np.arange(s)[:, None]
        d_knn = d2[rows_idx, part]
        p_lo = float(np.percentile(d_knn, self.q_lo))
        p_hi = float(np.percentile(d_knn, self.q_hi))
        radius = max(p_hi, 1e-9)
        p = min(max(p_lo / radius, 0.0), 1.0)
        self._calib = {'radius': radius, 'p': p,
                       'q_lo': self.q_lo, 'q_hi': self.q_hi,
                       'n_sample': s}
        return radius, p

    # ------------------------------------------------------------------ #
    def _score_windows(self, Z, radius):
        """Per-window anomaly score in [0, 1]: 1 - (k_in_radius / k).

        For each window, fetch k + 2W + margin neighbours (HNSW recall
        headroom to survive filtering), drop the row itself and same-series
        overlaps (|dt| < W), keep the first ``n_neighbors`` genuine
        neighbours, and count how many lie within the calibrated radius.
        """
        M, W = Z.shape
        k = self.n_neighbors
        k_fetch = max(k, min(k + 2 * W + self.margin, M))
        ids, dists = self._db.query_batch(Z, k_fetch)
        rows = np.arange(M)[:, None]
        out = np.ones(M, dtype=np.float64)
        for i in range(M):
            cand = ids[i]
            d = dists[i]
            mask = (cand >= 0) & np.isfinite(d)
            cand = cand[mask]
            d = d[mask]
            if cand.size == 0:
                continue
            # Genuine neighbours: not self, not a same-series overlap.
            genuine = (cand != i) & (np.abs(cand - rows[i, 0]) >= W)
            cand = cand[genuine]
            d = d[genuine]
            if cand.size == 0:
                # No genuine neighbours at all -> fully sparse -> anomaly.
                out[i] = 1.0
                continue
            d = d[:k]
            in_radius = (d <= radius).sum()
            out[i] = 1.0 - in_radius / k
        return out

    # ------------------------------------------------------------------ #
    def fit(self, X):
        """Build the self-reference index, calibrate, and score.

        Parameters
        ----------
        X : array-like, shape (n,)
            The univariate series to be scored (transductive: the score is
            computed on X itself and cached in ``decision_scores_``).

        Returns
        -------
        self
        """
        Z, idx = self._window_and_zscore(X)
        self._db_dir = tempfile.mkdtemp(prefix="rafa_")
        try:
            self._db = VectorDB(path=self._db_dir)
            self._db.set_collection(name="rafa")
            self._db.ingest(Z)
            radius, _p = self._calibrate(Z)
            win_score = self._score_windows(Z, radius)
            # Fold window scores back onto the series timeline (max over
            # overlapping windows), giving one score per timestep.
            n = np.asarray(X).reshape(-1).shape[0]
            timeline = np.zeros(n, dtype=np.float64)
            for r, i in enumerate(idx):
                lo = i
                hi = min(i + self.slidingWindow, n)
                timeline[lo:hi] = np.maximum(timeline[lo:hi], win_score[r])
            self.decision_scores_ = timeline
            return self
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ #
    def decision_function(self, X):
        """Return the cached per-timestep anomaly scores.

        The detector is transductive: ``X`` is ignored and the scores
        computed during ``fit`` are returned (higher = more anomalous).
        """
        if self.decision_scores_ is None:
            raise RuntimeError("fit() must be called before decision_function().")
        return self.decision_scores_

    def close(self):
        """Release the Chroma client and remove the temp DB directory."""
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass
            self._db = None
        if self._db_dir is not None:
            try:
                shutil.rmtree(self._db_dir, ignore_errors=True)
            finally:
                self._db_dir = None

