"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in z-scored window space,
is sparse: none (or few) of its nearest neighbours lie within the
calibrated "normal" radius.

Calibration (fit time)
----------------------
1. Sample ``calib_samples`` (<= 1000) rows from the collection.
2. Compute the full pairwise distance matrix on the sample.
3. ``radius = median`` of those distances (the 50th percentile — the
   "typical neighbour" scale), and ``p = 0.5``.

Scoring
-------
For every window, fetch its ``n_neighbors`` nearest genuine neighbours
(same-series overlap ``|dt| < W`` excluded) and compute the *within-radius
proportion*

    density = (# neighbours within radius) / n_neighbors        in [0, 1]

At fit time the "normal sparsity" level ``p0`` is the mean of that
proportion over up to ``calib_samples`` (<= 1000) calibration windows.
The anomaly score is then normalised against ``p0``:

    score = clip(1 - density / p0, 0, 1)

    density == 0   ->  no neighbours inside the radius   ->  anomaly (1)
    density == p0  ->  as sparse/dense as a normal window ->  normal (0)
    in between     ->  linear in between

Denser-than-mean windows (density > p0) clamp to 0 (normal).
``decision_scores_`` uses the higher-is-more-anomalous convention expected
by the benchmark metrics.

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
    expected_anomaly_rate : float
        Expected fraction of anomalous windows; stored as calibration
        metadata (``q_lo``/``q_hi``) for provenance.  The radius itself
        is the median of the calibration distances (see Notes).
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

    n_neighbors = 5

    def __init__(self, slidingWindow=64,
                 expected_anomaly_rate=0.05, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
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
        self.p0 = None  # normal sparsity level (mean within-radius proportion)
        self.decision_scores_ = None

    # ------------------------------------------------------------------ #
    def _window_and_zscore(self, X):
        """Stride-1 windows of length W, each row z-scored.

        Returns (M, W). Raises ValueError if X is shorter than W.
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1)
        # Sanitize non-finite values (NAB series can contain NaN/inf):
        # linearly interpolate interior gaps, edge-fill the rest.
        if not np.all(np.isfinite(X)):
            X = np.where(np.isfinite(X), X, np.nan)
            idx_all = np.arange(X.size)
            good = np.isfinite(X)
            if good.any():
                X[~good] = np.interp(idx_all[~good], idx_all[good], X[good])
            else:
                X = np.zeros_like(X)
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
        """Calibrate the radius on the *neighbourhood (kNN) distance*
        distribution.

        1. Sample ``calib_samples`` (<= 1000) rows from the collection
           (whole collection if smaller), without replacement.
        2. Full pairwise squared-L2 matrix on the sample, minus the
           diagonal; take each row's ``k`` smallest off-diagonal
           distances -> the kNN distance sample (~ s*k values, i.e.
           ~1 million distances for s=1000, k=1000-scale samples).
        3. ``radius = P50`` (median) of *that* distribution.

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
            self._calib = {'radius': float('inf'),
                           'q_lo': self.q_lo, 'q_hi': self.q_hi,
                           'n_sample': s}
            return float('inf')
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
        # Radius = median of the calibration distances (not a rate-derived
        # percentile): the 50th percentile is the natural "typical
        # neighbour" scale, so windows with more than half their k
        # neighbours closer than a typical neighbour read as dense/normal.
        radius = max(float(np.percentile(d_knn, 50.0)), 1e-9)
        self._calib = {'radius': radius,
                       'radius_quantile': 50.0,
                       'q_lo': self.q_lo, 'q_hi': self.q_hi,
                       'n_sample': s}
        return radius

    # ------------------------------------------------------------------ #
    def _density_windows(self, Z, radius):
        """Per-window within-radius proportion (density) in [0, 1]:
        density[i] = (# genuine neighbours within radius) / k_used,
        where k_used = min(n_neighbors, #genuine neighbours available).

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
        out = np.zeros(M, dtype=np.float64)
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
                # No genuine neighbours at all -> fully sparse -> density 0.
                out[i] = 0.0
                continue
            # k_used: the actual number of genuine neighbours available
            # (capped at k).  Normalising by k_used -- not the fixed k --
            # keeps the density a true within-radius proportion even when
            # fewer than k genuine neighbours exist.
            k_used = min(k, d.size)
            d = d[:k_used]
            in_radius = (d <= radius).sum()
            out[i] = in_radius / k_used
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
            radius = self._calibrate(Z)
            density = self._density_windows(Z, radius)
            # p0: "normal sparsity" level = mean within-radius proportion over
            # up to calib_samples (<= 1000) calibration windows.
            M = Z.shape[0]
            s = min(self.calib_samples, M)
            rng = np.random.default_rng(0)
            sel = rng.choice(M, size=s, replace=False)
            p0 = float(np.mean(density[sel]))
            self.p0 = max(p0, 1e-9)
            # score: density == p0 -> 0 (normal); density == 0 -> 1 (anomaly);
            # denser-than-mean windows clamp to 0. Linear in between.
            win_score = np.clip(1.0 - density / self.p0, 0.0, 1.0)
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

