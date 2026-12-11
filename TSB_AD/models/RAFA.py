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
  Calibration percentiles give a continuous [~0, ~1+] scale.
- Binary decision ``d_tau > r`` is equivalent to ``score_w > p``
  (``r = lo + p * denom`` uses the same denominator as the score).

Notes
-----
``tau`` counts *neighbour rows*, not distinct regions: a single lookalike
region can contribute up to ~W rows (one per adjacent index) to the
filtered neighbour list, so a "tau-th neighbour" may lie in the same
region the query has seen before.  ``tau`` is clamped to the number of
valid rows, so small series degrade to nearest-genuine-neighbour.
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
        Upper clamp on tau.  At 5000 it rarely binds on single-series DBs
        (scale guard, not a cost cap).
    lo_q : float
        Calibration lower percentile (default 5).
    hi_q : float, optional
        Calibration upper percentile.  If None (default), derived from the
        expected anomaly rate: ``hi_q = clip(100 * (1 - rate) - 5, 50, 99)``.
    margin : int
        Extra neighbours fetched beyond tau for HNSW recall.
    contamination : float
        Passed to BaseDetector (unused for scoring).
    """

    def __init__(self, slidingWindow=64, p=0.5, expected_anomaly_rate=0.10,
                 tau_min=5, tau_max=5000, lo_q=5, hi_q=None, margin=20,
                 n_jobs=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = int(slidingWindow)
        self.p = float(p)
        self.expected_anomaly_rate = float(expected_anomaly_rate)
        self.tau_min = int(tau_min)
        self.tau_max = int(tau_max)
        self.lo_q = float(lo_q)
        if hi_q is None:
            hi_q = float(np.clip(100.0 * (1.0 - self.expected_anomaly_rate) - 5.0,
                                 50.0, 99.0))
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
        if n < W:
            raise ValueError(
                f"Series length {n} < slidingWindow {W}; "
                f"shrink W or pad the series."
            )
        # sliding_window_view is the recommended API (numpy >= 1.20)
        return np.lib.stride_tricks.sliding_window_view(x, W)

    @staticmethod
    def _compute_tau(N, p, rate, tau_min, tau_max):
        """tau = clip(round(p * N * rate), tau_min, tau_max)."""
        return int(np.clip(round(p * N * rate), tau_min, tau_max))

    def _score_windows(self, Xw, N=None):
        """Compute per-window sparsity scores.

        Parameters
        ----------
        Xw : (M, W) float array
            Window matrix to score.
        N : int, optional
            Total number of windows in the database.  Defaults to ``M``
            (single-series case).  Pass explicitly when the DB spans
            multiple series and ``M < N``.

        Returns
        -------
        scores : (M,) float array — continuous [~0, ~1+] scores.
        d_tau : (M,) float array — RMS distance to tau-th genuine neighbour
                (inf when fewer than ``tau`` genuine neighbours exist).
        """
        M, W = Xw.shape
        if M < 2 * W:
            raise ValueError(
                f"Series too short: need >= {3 * W - 1} points for W={W} "
                f"(got M={M} windows)"
            )
        if N is None:
            N = M
        tau = self._compute_tau(N, self.p, self.expected_anomaly_rate,
                                self.tau_min, self.tau_max)
        # Clamp tau to the number of genuine (non-trivial) neighbours per window
        max_genuine = M - 2 * W + 1
        tau = max(1, min(tau, max_genuine))
        k_fetch = min(tau + 2 * W + self.margin, M)

        # Z-score each window (per-row zero mean, unit std) so that
        # L2 distance is a meaningful similarity in unit-sphere space.
        # Use a floor relative to the global std to avoid amplifying
        # near-flat windows into full-scale random shapes.
        mean = Xw.mean(axis=1, keepdims=True)
        gstd = Xw.std()
        std = np.maximum(Xw.std(axis=1, keepdims=True), 1e-3 * gstd + 1e-12)
        Xz = (Xw - mean) / std

        # Set up collection with search_ef tied to k_fetch for reliable recall
        self._db.set_collection("rafa_v2", search_ef=2 * k_fetch)

        # Ingest all windows (row index = ID)
        self._db.ingest(Xz)

        # Query k_fetch neighbours for each window
        nb_ids, nb_d2 = self._db.query_batch(Xz, k_fetch=k_fetch)

        # --- Vectorised trivial-match filtering & d_tau ---
        # nb_ids:   (M, k) int64   (-1  = missing)
        # nb_d2:    (M, k) float   (NaN = missing)
        my_t = np.arange(M)[:, None]                     # (M, 1)
        dt = np.abs(nb_ids - my_t)                       # (M, k)
        valid = ~np.isnan(nb_d2) & (nb_ids >= 0) & (dt >= W)
        masked = np.where(valid, np.maximum(nb_d2, 0.0), np.inf)

        # Squared-L2 distance to the tau-th genuine neighbour (Chroma)
        tau = min(tau, masked.shape[1])
        d2 = np.partition(masked, tau - 1, axis=1)[:, tau - 1]
        d_tau = np.sqrt(d2 / W)

        # --- Calibration (unsupervised, on finite d_tau values) ---
        finite = np.isfinite(d_tau)
        if finite.sum() < 2:
            raise RuntimeError(
                "Fewer than 2 windows have tau genuine neighbours; "
                "reduce tau/p/rate or W."
            )

        lo, hi = np.percentile(d_tau[finite], [self.lo_q, self.hi_q])
        denom = max(hi - lo, 1e-3 * hi, 1e-9)

        scores = (d_tau - lo) / denom
        scores[~finite] = scores[finite].max() + 1.0

        self._calib_lo = lo
        self._calib_hi = hi
        self._calib_r = lo + self.p * denom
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

        # Create temp DB inside the try so a construction failure
        # doesn't leak the temp dir.
        if self._db is not None:
            self.close()
        try:
            self._db_dir = tempfile.mkdtemp(prefix="rafa_v2_")
            self._db = VectorDB(path=self._db_dir)
            wscores, d_tau = self._score_windows(Xw)
        finally:
            self.close()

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
        """Return the scores computed during fit.

        Note
        ----
        The detector is transductive: ``X`` is ignored and the returned
        array always corresponds to the series passed to :meth:`fit`.
        """
        return self.decision_scores_

    def close(self):
        """Release the Chroma client and drop the temporary DB directory.

        Calibration attributes (``_calib_lo/_calib_hi/_calib_r/_tau``)
        are intentionally preserved so callers can read them after fit.
        """
        if self._db is not None:
            self._db.close()
            if self._db_dir is not None:
                shutil.rmtree(self._db_dir, ignore_errors=True)
                self._db_dir = None
            self._db = None
        return self
