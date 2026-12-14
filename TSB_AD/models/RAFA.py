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

    count   = # genuine neighbours within radius
    score   = max(0, 1 - count / avg_count)       # ReLU: score in [0, 1]

    score = 0  -> as many neighbours as the collection average (normal)
    score > 0  -> fewer neighbours than the collection average (anomalous)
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
from bisect import bisect_left as _bisect_left, insort as _bisect_insert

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
        Number of genuine nearest neighbours ``k`` used for calibration
        (default 5).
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
    @staticmethod
    def _effective_window(length, max_window, k, min_window):
        """Shrink the window (and, if needed, widen the stride) so a series
        of `length` yields enough windows for kNN. Returns (window, stride),
        or None if too short.

        Same convention as benchmark_exp/Run_CHARM.py so the window layout is
        fair across detectors.
        """
        if length < min_window:
            return None
        min_windows = max(2 * k, 10)
        ws = min(max_window, length - (min_windows - 1))
        if ws >= min_window:
            return ws, 1
        ws = min(max_window, length)
        if length - ws + 1 >= min_windows:
            return ws, max(1, (length - ws) // (min_windows - 1))
        return ws, 1

    def _window_and_zscore(self, X):
        """Stride-1 windows (window size from ``_effective_window``), each row
        z-scored. Returns (Z, idx) where Z has shape (M, ws) and idx =
        np.arange(M) (window start-time IDs).
        """
        X = np.asarray(X, dtype=np.float64).reshape(-1)
        n = X.shape[0]
        max_window = self.slidingWindow
        min_window = min(max_window, max(16, n // 4))  # CHARM-equivalent guard
        fit = self._effective_window(n, max_window, self.n_neighbors, min_window)
        if fit is None:
            raise ValueError(
                f"series length {n} is too short for RAFA windowing")
        ws, stride = fit
        M = (n - ws) // stride + 1
        if stride == 1:
            idx = np.arange(M)
        else:
            idx = np.arange(0, M * stride, stride)
        Z = np.empty((M, ws), dtype=np.float64)
        for r, i in enumerate(idx):
            row = X[i:i + ws]
            mu = row.mean()
            sd = row.std()
            # Zero-variance windows map to the zero vector: every normalized
            # difference (x - mu)/sd is 0. Keeping the raw row (e.g. a flat
            # segment at level 5) would place it ~sqrt(ws)*level away from
            # all z-scored neighbours and break both calibration and scoring.
            Z[r] = np.zeros(ws) if sd < 1e-12 else (row - mu) / sd
        return Z, idx

    # ------------------------------------------------------------------ #
    def _calibrate(self, Z, idx):
        """Calibrate radius as P50 of the kNN squared-L2 distance sample.

        Rows are sampled on a stride-``W`` grid so every pair of sampled
        rows is at least one window apart. Per sampled row, compute the
        k nearest genuine (off-diagonal, non-overlapping:
        |start_i - start_j| >= W) squared L2 distances and take the
        percentile of the whole sample.

        Overlap pairs are excluded so the radius is not deflated by the
        stride-1 near-duplicate windows (same rule as ``_score_windows``).

        Returns ``radius`` (squared L2). The ``avg_samples_in_radius``
        baseline is measured over the full ingested collection inside
        ``_score_windows`` with the exact same query path.
        """
        M = Z.shape[0]
        W = self.slidingWindow
        s = min(self.calib_samples, M)
        k = self.n_neighbors
        if s <= 1:
            self._calib = {'radius': float('inf'), 'avg_samples_in_radius': 1.0, 'n_sample': s}
            return float('inf'), 1.0
        # Sample on the stride-W grid {0, W, 2W, ...}: distinct grid points
        # are exactly W apart, so every pair of sampled rows is at least
        # one window apart (a linspace over [0, M) can land two samples
        # < W apart, double-counting the same neighbourhood).
        grid = np.arange(0, M, W)
        if grid.size <= s:
            sel = grid
        else:
            sel = grid[np.unique(np.linspace(0, grid.size - 1, s).astype(int))]
        s = sel.size
        # No overlap pairs beyond the diagonal remain on a stride-W grid.
        k_eff = min(k, s - 1)
        S = Z[sel]
        nrm = (S ** 2).sum(axis=1)
        d2 = np.maximum(nrm[:, None] + nrm[None, :] - 2.0 * (S @ S.T), 0.0)
        overlap = np.abs(idx[sel][:, None] - idx[sel][None, :]) < self.slidingWindow
        d2[overlap] = np.inf  # diagonal + same-window near-duplicates
        part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
        d_knn = d2[np.arange(s)[:, None], part]
        d_knn = d_knn[np.isfinite(d_knn)]
        if d_knn.size == 0:
            self._calib = {'radius': float('inf'), 'avg_samples_in_radius': 1.0, 'n_sample': s}
            return float('inf'), 1.0
        pct = self.expected_anomaly_rate * 100  # e.g. 0.10 → P10
        # Snap floating-point noise (duplicates z-scored from different raw
        # values land at ~1e-14, not exactly 0) to exact zero.
        eps = 1e-7
        d_knn[d_knn < eps] = 0.0
        radius = float(np.percentile(d_knn, pct))
        # Degenerate case: the percentile lands on zero (duplicate vectors,
        # e.g. flat sensor segments that z-score to identical rows). Fall
        # back to the midpoint between the last zero distance and the
        # first strictly-positive distance in the sorted sample — i.e.
        # half of the smallest positive distance — so the radius covers
        # the zero-distance tie cluster but no non-duplicate neighbours.
        if radius <= 1e-9:
            pos = d_knn[d_knn > 0]
            radius = (float(pos[0]) if pos.size > 0 else 2.0) * 0.5
        radius = max(radius, 1e-9)
        self._calib = {'radius': radius, 'n_sample': s}
        return radius

    # ------------------------------------------------------------------ #
    @staticmethod
    def _mutual_dedup(cand, d, W):
        """Keep a mutually W-separated subset of candidate rows.

        The genuine filter only ensures each candidate is >= W away from
        the *query* row; it does NOT separate candidates from each other.
        Sustained anomaly segments return many mutually near-duplicate
        neighbours (< W apart), which would be counted as repeated noise.
        Greedy keep: sort by distance, accept a candidate only if it is
        >= W away from every already-accepted one.

        O(n log n): after sorting by distance, use a sorted list of
        accepted positions and binary-search for any accepted position
        within [cand-W+1, cand+W-1].
        """
        n = cand.size
        if n <= 1:
            return cand, d
        order = np.argsort(d, kind="stable")
        c = cand[order]
        dd = d[order]
        # Greedy with sorted-list membership check
        kept_c = []  # accepted candidate values (sorted insert)
        keep_mask = np.zeros(n, dtype=bool)
        for j in range(n):
            val = c[j]
            lo = val - W + 1
            hi = val + W - 1
            # Binary search in kept_c for any value in [lo, hi]
            pos = _bisect_left(kept_c, lo)
            if pos < len(kept_c) and kept_c[pos] <= hi:
                continue  # conflict with an already-kept candidate
            keep_mask[j] = True
            _bisect_insert(kept_c, val)
        return c[keep_mask], dd[keep_mask]

    def _score_windows(self, Z, radius):
        """Per-window anomaly score: relative sample-count deficit.

        For each window, fetch enough candidates from HNSW to survive
        same-series overlap filtering, drop the row itself and overlaps
        (|dt| < W), then count **all** remaining genuine neighbours:

            s_in_r_i = # genuine neighbours within radius (squared L2)

        The anomaly score is the relative deficit from the average count:

            score_i = max(0, 1 - (s_in_r_i / avg_samples_in_radius))

            score = 0 -> as many neighbours as the collection average (normal)
            score > 0 -> fewer neighbours than the collection average (anomalous)
            score = 1 -> no genuine neighbour within radius

        The score range is [0, 1]; higher is more anomalous.
        """
        M, W = Z.shape
        k = self.n_neighbors
        k_fetch = max(k, min(k + 2 * W + self.margin, M - 1)) if M > 1 else max(k, 1)
        s_in_r = np.zeros(M, dtype=np.float64)
        resolved = np.zeros(M, dtype=bool)
        cur_k = k_fetch
        while True:
            todo = np.where(~resolved)[0]
            if todo.size == 0:
                break
            k_max = M - 1 if M > 1 else 1
            k_cur = min(cur_k, k_max)
            ids, dists = self._db.query_batch(Z[todo], k_cur)
            need_more = []
            for j, i in enumerate(todo):
                cand = ids[j]
                d = dists[j]
                mask = (cand >= 0) & np.isfinite(d)
                cand = cand[mask]
                d = d[mask]
                if cand.size == 0:
                    resolved[i] = True
                    continue
                genuine = (cand != i) & (np.abs(cand - i) >= W)
                cand = cand[genuine]
                d = d[genuine]
                if d.size == 0:
                    resolved[i] = True
                    continue
                cand, d = self._mutual_dedup(cand, d, W)
                in_r = d <= radius
                if in_r.all() and k_cur < k_max:
                    # top-k truncated: every returned genuine candidate is
                    # still inside the radius, so the true in-radius count
                    # is larger than what we fetched. Re-query with a
                    # bigger k (only for the affected rows).
                    need_more.append(i)
                    continue
                s_in_r[i] = float(in_r.sum())
                resolved[i] = True
            if not need_more:
                break
            cur_k = min(cur_k * 2, M)
        # HNSW is approximate: rows whose full top-k fit inside the radius
        # were still left unresolved (truncated). Resolve them EXACTLY over
        # the ingested collection, with the very same validity rules as the
        # HNSW path (exclude self, exclude overlap |i-j| < W, d <= radius).
        stored = self._db._stored
        if stored is not None and len(need_more):
            stored = stored[0]
            idx = np.asarray(need_more, dtype=np.int64)
            n_rows = stored.shape[0]
            sq_stored = (stored ** 2).sum(1)  # (n_rows,)
            # Chunk to avoid O(N*M) memory blowup on large collections
            chunk_size = max(200, min(4000, 4_000_000 // max(n_rows, 1)))
            for start in range(0, len(idx), chunk_size):
                c = idx[start:start + chunk_size]
                d2 = (sq_stored[None, :] + (Z[c] ** 2).sum(1)[:, None]
                      - 2.0 * (Z[c] @ stored.T))
                ar = np.arange(n_rows)[None, :]
                valid = (c[:, None] != ar) & (np.abs(c[:, None] - ar) >= W)
                d2 = np.where(valid, np.maximum(d2, 0.0), np.inf)
                s_in_r[c] = (d2 <= radius).sum(axis=1).astype(np.float64)
                del d2
            need_more.clear()
        # Baseline: average genuine neighbours within radius over the FULL
        # ingested collection, measured with this exact same query path
        # (HNSW fetch + genuine/overlap filter + radius filter). Using the
        # collection mean (not a separate sampled estimate) keeps calibration
        # and scoring fully consistent.
        avg_samples_in_radius = float(s_in_r.mean())
        self._s_in_r = s_in_r  # expose for diagnostics
        if avg_samples_in_radius < 1e-12:
            return np.ones(M, dtype=np.float64)
        self._calib['avg_samples_in_radius'] = avg_samples_in_radius
        out = 1.0 - s_in_r / avg_samples_in_radius
        out = np.where(np.isfinite(out), out, 1.0)
        return np.maximum(out, 0.0)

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
            radius = self._calibrate(Z, idx)
            win_score = self._score_windows(Z, radius)
            # Fold window scores back onto the series timeline (max over
            # overlapping windows), giving one score per timestep.
            n = np.asarray(X).reshape(-1).shape[0]
            timeline = np.zeros(n, dtype=np.float64)
            if len(idx) > 1000:
                # Vectorized: use scatter-reduce via np.maximum.at
                for offset in range(min(self.slidingWindow, 64)):
                    valid = idx + offset < n
                    if not valid.any():
                        break
                    positions = idx[valid] + offset
                    scores = win_score[valid]
                    np.maximum.at(timeline, positions, scores)
            else:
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

