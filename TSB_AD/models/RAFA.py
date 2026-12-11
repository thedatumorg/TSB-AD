"""RAFA v2 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in z-scored window space,
is sparse: you have to go unusually far to find ``tau`` genuine lookalikes
elsewhere in the database.  No sigmoid, no far-neighbour count, no
assumption about anomaly cluster size.

Key ideas:
- All windows are z-scored per-window and indexed at stride 1.
- Deterministic IDs ``(sid, t)`` enable trivial-match filtering:
  same-series neighbours within ``|dt| < W`` are discarded.
- Score: ``d_tau`` = RMS distance to the tau-th genuine neighbour.
  Calibration (P5, P95 of d_tau) gives a continuous [0, ~1+] scale.
- Binary decision ``d_tau > r`` is equivalent to ``score_w > p``.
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

    def _score_windows(self, Xw, series_id="s"):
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

        # Ingest all windows with deterministic IDs
        start_times = np.arange(M)
        self._db.ingest(series_id, Xw, start_times)

        # Query k_fetch neighbours for each window
        nb_ids, nb_dists = self._db.query_batch(Xw, k_fetch=k_fetch)

        # Filter trivial matches and compute d_tau
        d_tau = np.full(M, np.inf, dtype=float)
        for i in range(M):
            my_t = start_times[i]
            # Parse neighbour IDs: "sid:t"
            valid_dists = []
            for j in range(nb_ids.shape[1]):
                nb_id = nb_ids[i, j]
                dist_sq = nb_dists[i, j]
                if np.isnan(dist_sq) or dist_sq < 0:
                    continue
                # Parse (sid, t)
                try:
                    parts = str(nb_id).rsplit(":", 1)
                    nb_sid = parts[0]
                    nb_t = int(parts[1])
                except (ValueError, IndexError):
                    continue
                # Trivial match: same series AND |dt| < W
                if nb_sid == series_id and abs(nb_t - my_t) < W:
                    continue
                valid_dists.append(dist_sq)
            if len(valid_dists) < tau:
                d_tau[i] = np.inf  # maximally sparse
            else:
                # tau-th valid neighbour (0-indexed: index tau-1)
                # distances are already sorted ascending by Chroma
                dist_sq_tau = valid_dists[tau - 1]
                d_tau[i] = np.sqrt(max(dist_sq_tau, 0.0) / max(W, 1))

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
        self._db.setCollection("rafa_v2")

        # Score windows
        wscores, d_tau = self._score_windows(Xw, series_id="s")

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
