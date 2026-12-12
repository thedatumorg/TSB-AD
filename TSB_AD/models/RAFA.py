"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in z-scored window space,
is sparse: none (or few) of its nearest neighbours lie within the
calibrated "normal" radius.

Calibration (fit time)
----------------------
1. Sample ``calib_samples`` (<= 1000) rows from the collection.
2. Compute the per-row ``n_neighbors`` nearest genuine (off-diagonal,
   non-overlapping: start times >= W apart) squared L2 distances.
3. ``radius = P50`` of that distance sample (calibrated, not a
   hyperparameter).

Scoring
-------
For every window, fetch enough candidates from HNSW to survive
same-series overlap filtering (``|dt| < W`` excluded), then use **all**
remaining genuine neighbours:

    density = (# genuine neighbours within radius) / (pi * radius^2)
    score   = max(0, 1 - density / avg_density)   # ReLU: score in [0, 1]

    score = 0  -> as dense or denser than the collection average (normal)
    score > 0  -> sparser than the collection average (anomalous)
    score = 1  -> no genuine neighbour within radius

``decision_scores_`` uses the higher-is-more-anomalous convention
(expected by the benchmark metrics).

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
        Accepted for wrapper/HP compatibility; not used by the P50
        radius calibration.
    calib_samples : int
        Maximum number of rows sampled for the pairwise-distance
        calibration (default 1000; the whole collection is used if it is
        smaller).
    margin : int
        Extra neighbours fetched beyond ``k + 2W`` for HNSW recall.
    contamination : float
        Passed to BaseDetector for API compatibility; unused (the metric
        layer sweeps thresholds).
    """

    def __init__(self, slidingWindow=64, n_neighbors=100,
                 expected_anomaly_rate=0.05, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.n_neighbors = int(n_neighbors)
        self.expected_anomaly_rate = float(expected_anomaly_rate)
        self.calib_samples = int(calib_samples)
        self.margin = int(margin)
        self.n_jobs = int(n_jobs)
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
    def _calibrate(self, Z, idx):
        """Calibrate radius as P50 of the kNN distance sample.

        Sample rows, compute the per-row k nearest genuine (off-diagonal,
        non-overlapping: |start_i - start_j| >= W) squared L2 distances,
        and take the 50th percentile of the whole sample. Also computes the
        average density (mean per-row count of genuine neighbours within the
        radius divided by ``pi * radius**2``) used to normalise scores.

        Overlap pairs are excluded so the radius is not deflated by the
        stride-1 near-duplicate windows (same rule as ``_score_windows``).

        Returns ``(radius, avg_density)``.
        """
        M = Z.shape[0]
        W = self.slidingWindow
        # Sample evenly over the whole window set (spacing may be < W; overlap
        # pairs are filtered per-row below).  A row keeps >= s - 1 - 2W genuine
        # distances, so require that to cover k neighbours.
        s = min(self.calib_samples, M)
        k = self.n_neighbors
        if s <= 1:
            self._calib = {'radius': float('inf'), 'avg_density': 1.0, 'n_sample': s}
            return float('inf'), 1.0
        k_eff = min(k, max(1, s - 1 - 2 * W))
        sel = np.unique(np.linspace(0, M - 1, s).astype(int))
        s = sel.size
        S = Z[sel]
        nrm = (S ** 2).sum(axis=1)
        d2 = np.maximum(nrm[:, None] + nrm[None, :] - 2.0 * (S @ S.T), 0.0)
        overlap = np.abs(idx[sel][:, None] - idx[sel][None, :]) < self.slidingWindow
        d2[overlap] = np.inf  # diagonal + same-window near-duplicates
        part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
        d_knn = d2[np.arange(s)[:, None], part]
        d_knn = d_knn[np.isfinite(d_knn)]
        if d_knn.size == 0:
            self._calib = {'radius': float('inf'), 'avg_density': 1.0, 'n_sample': s}
            return float('inf'), 1.0
        radius = max(float(np.percentile(d_knn, 50)), 1e-9)
        # Average density: per-row fraction of genuine neighbours within the
        # radius, averaged over the sample. Used by ``_score_windows`` to
        # normalise the per-window density deficit.
        per_row = np.empty(s)
        ok_rows = 0
        for r in range(s):
            row = d2[r]
            g = row[np.isfinite(row) & (row > 0)]  # genuine (non-overlap) distances
            if g.size == 0:
                per_row[r] = np.nan
                continue
            # density = count of points in the ball / (pi * radius^2)
            per_row[r] = (g <= radius).sum() / (np.pi * radius ** 2)
            ok_rows += 1
        avg_density = float(np.nanmean(per_row)) if ok_rows else 1.0
        if not np.isfinite(avg_density) or avg_density < 1e-12:
            avg_density = 1.0
        self._calib = {'radius': radius, 'avg_density': avg_density, 'n_sample': s}
        return radius, avg_density

    # ------------------------------------------------------------------ #
    def _score_windows(self, Z, radius, avg_density):
        """Per-window anomaly score: relative density deficit.

        For each window, fetch enough candidates from HNSW to survive
        same-series overlap filtering, drop the row itself and overlaps
        (|dt| < W), then use **all** remaining genuine neighbours:

            density_i = (# genuine neighbours within radius) / (pi * radius^2)

        The anomaly score is the relative deficit from the mean density:

            score_i = max(0, 1 - (density_i / avg_density))

            score = 0 -> as dense or denser than average (normal)
            score > 0 -> sparser than average (anomalous)

        The score range is [0, 1]; higher is more anomalous.
        """
        M, W = Z.shape
        k = self.n_neighbors
        k_fetch = max(k, min(k + 2 * W + self.margin, M))
        ids, dists = self._db.query_batch(Z, k_fetch)
        density = np.zeros(M, dtype=np.float64)
        for i in range(M):
            cand = ids[i]
            d = dists[i]
            mask = (cand >= 0) & np.isfinite(d)
            cand = cand[mask]
            d = d[mask]
            if cand.size == 0:
                continue
            genuine = (cand != i) & (np.abs(cand - i) >= W)
            d = d[genuine]
            if d.size == 0:
                continue
            density[i] = (d <= radius).sum() / (np.pi * radius ** 2)
        if avg_density < 1e-12:
            return np.ones(M, dtype=np.float64)
        out = 1.0 - density / avg_density
        out = np.where(np.isfinite(out), out, 1.0)
        return np.maximum(out, 0.0)  # ReLU: denser-than-average -> 0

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
            radius, avg_density = self._calibrate(Z, idx)
            win_score = self._score_windows(Z, radius, avg_density)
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

