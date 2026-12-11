"""RAFA v2 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in z-scored window space,
is sparse: you have to go unusually far to find ``tau`` genuine lookalikes
elsewhere in the database.  No sigmoid, no far-neighbour count, no
assumption about anomaly cluster size.

Key ideas:
- All windows are z-scored per-window and indexed at stride 1.
- Window index IDs enable trivial-match filtering:
  neighbours within ``|dt| < W`` are discarded (same-series overlap).
- Score: ``d_tau`` = RMS distance to the tau-th genuine neighbour.
  Calibration (P5, P95 of d_tau) gives a continuous [0, ~1+] scale.
- Binary decision ``d_tau > r`` is equivalent to ``score_w > p``.

Notes
-----
tau counts *rows*, not *occurrences*.  A single lookalike window
contributes up to ~W adjacent rows to the HNSW neighbour list (all
shifted by < W positions), so ``tau_min`` smaller than ~W/2 is
effectively "seen at least once elsewhere".
"""

from __future__ import annotations

import shutil
import tempfile

import numpy as np

from .base import BaseDetector
from .vector_db import VectorDB


class RAFA(BaseDetector):
    """Self-reference sparsity anomaly detector.

    Parameters
    ----------
    slidingWindow : int
        Window length W (timesteps).
    p : float
        Radius position between P``lo_q`` and P``hi_q`` distances.
        Also scales tau: ``tau = clip(round(p * N * rate), tau_min, tau_max)``.
    expected_anomaly_rate : float
        Expected fraction of anomalous windows; scales tau.
    tau_min : int
        Lower clamp on tau.
    tau_max : int
        Upper clamp on tau (cost cap).
    lo_q : float
        Calibration lower percentile (default 5).
    hi_q : float
        Calibration upper percentile (default 95).
    margin : int
        Extra neighbours fetched beyond tau for HNSW recall.
    contamination : float
        Passed to BaseDetector (unused for scoring).
    """

    def __init__(self, slidingWindow=64, p=0.5, expected_anomaly_rate=0.10,
                 tau_min=5, tau_max=500, lo_q=5, hi_q=95, margin=20,
                 n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.p = float(p)
        self.expected_anomaly_rate = float(expected_anomaly_rate)
        self.tau_min = int(tau_min)
        self.tau_max = int(tau_max)
        self.lo_q = float(lo_q)
        self.hi_q = float(hi_q)
        self.margin = int(margin)
        self.n_jobs = int(n_jobs)
        self._db_dir = None
        self._db = None

    # ------------------------------------------------------------------ #
    @staticmethod
    def _windows(x, W):
        """Sliding windows of length W at stride 1. Returns (M, W)."""
        n = len(x)
        M = max(n - W + 1, 1)
        if n < W:
            raise ValueError(
                f"Series length {n} < slidingWindow {W}; "
                f"shrink W or pad the series."
            )
        # Efficient via stride tricks
        shape = (M, W)
        strides = (x.strides[0], x.strides[0])
        return np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides).copy()

    @staticmethod
    def _compute_tau(N, p, rate, tau_min, tau_max):
        """tau = clip(round(p * N * rate), tau_min, tau_max)."""
        return int(np.clip(round(p * N * rate), tau_min, tau_max))

    def _score_windows(self, Xw):
        """Compute per-window sparsity scores.

        Returns
        -------
        scores : (M,) float array — continuous [~0, ~1.5] scores.
        d_tau : (M,) float array — RMS distance to tau-th genuine neighbour.
        """
        M, W = Xw.shape
        N = M  # single-series case: total DB = M windows
        tau = self._compute_tau(N, self.p, self.expected_anomaly_rate,
                                self.tau_min, self.tau_max)
        k_fetch = tau + 2 * W + self.margin

        # Ingest all windows (row index = ID)
        self._db.ingest(Xw)

        # Query k_fetch neighbours for each window
        nb_ids, nb_dists = self._db.query_batch(Xw, k_fetch=k_fetch)

        # --- Vectorised trivial-match filtering & d_tau ---
        # nb_ids: (M, k_fetch) int64; nb_dists: (M, k_fetch) float
        my_t = np.arange(M)[:, None]                     # (M, 1)
        dt = np.abs(nb_ids - my_t)                       # (M, k_fetch)
        valid = (nb_dists >= 0) & ~np.isnan(nb_dists) & (dt >= W)

        # Replace invalid entries with +inf; keep original (ascending) order
        masked = np.where(valid, nb_dists, np.inf)

        # tau-th smallest (1-indexed) = partition at position tau-1
        d_tau_sq = np.partition(masked, tau - 1, axis=1)[:, tau - 1]
        d_tau = np.sqrt(d_tau_sq / max(W, 1))

        # Calibration (unsupervised, on finite d_tau values)
        finite = d_tau[np.isfinite(d_tau)]
        if len(finite) < 2:
            # Degenerate case: all windows inf — score all as 1.0
            scores = np.ones(M)
            return scores, d_tau

        lo = float(np.percentile(finite, self.lo_q))
        hi = float(np.percentile(finite, self.hi_q))
        r = lo + self.p * (hi - lo)

        # Continuous score
        eps = 1e-12
        denom = max(hi - lo, eps)
        finite_mask = np.isfinite(d_tau)
        scores = np.full(M, 1.5 * np.max(finite / denom), dtype=float)
        scores[finite_mask] = (d_tau[finite_mask] - lo) / denom

        self._calib_lo = lo
        self._calib_hi = hi
        self._calib_r = r
        self._tau = tau
        return scores, d_tau

    # ------------------------------------------------------------------ #
    def fit(self, X, y=None):
        """Fit the RAFA v2 sparsity detector on a univariate series.

        Parameters
        ----------
        X : array-like of shape (n,) or (n, 1)
            Univariate time series.
        y : ignored.
        """
        X = np.asarray(X, dtype=float).ravel()
        W = self.slidingWindow
        Xw = self._windows(X, W)
        M = Xw.shape[0]

        # Create temp DB
        if self._db is not None:
            self.close()
        self._db_dir = tempfile.mkdtemp(prefix="rafa_v2_")
        self._db = VectorDB(path=self._db_dir)
        self._db.set_collection("rafa_v2")

        # Score windows
        wscores, d_tau = self._score_windows(Xw)

        # Back to per-timestep via cumsum overlap-averaging
        csum = np.concatenate([[0.0], np.cumsum(wscores)])
        t_arr = np.arange(len(X))
        hi_idx = np.minimum(t_arr, M - 1)
        lo_idx = np.clip(t_arr - W + 1, 0, M - 1)
        score = (csum[hi_idx + 1] - csum[lo_idx]) / np.maximum(hi_idx - lo_idx + 1, 1)

        self.decision_scores_ = score
        self.d_tau_ = d_tau
        return self._set_n_classes(y)._process_decision_scores()

    def decision_function(self, X):
        return self.decision_scores_

    def close(self):
        """Release the Chroma client and drop the temporary DB directory."""
        if self._db is not None:
            self._db.close()
            if self._db_dir is not None:
                shutil.rmtree(self._db_dir, ignore_errors=True)
                self._db_dir = None
            self._db = None
        return self
