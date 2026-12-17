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
    radius_percentile : float
        Percentile (as a fraction, e.g. 0.10 -> P10, 0.05 -> P5,
        0.02 -> P2) of the sampled pairwise kNN distances that defines
        the scoring radius used to count points within reach.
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
                 radius_percentile=0.05, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1, max_chunk=100_000,
                 normalize=True, use_density=True, use_knn_distance=False):
        super().__init__(contamination=contamination)
        self.normalize = bool(normalize)
        # Score toggles: final score = mean of the enabled components.
        #   use_density       -> ReLU(1 - count_in_radius / avg_count_in_radius)
        #   use_knn_distance  -> ReLU(median_dist_in_radius / calib_median_dist - 1)
        # (if both are off we fall back to density so a run never degrades)
        self.use_density = bool(use_density)
        self.use_knn_distance = bool(use_knn_distance)
        if not (self.use_density or self.use_knn_distance):
            self.use_density = True
        self.slidingWindow = int(slidingWindow)
        self.n_neighbors = int(n_neighbors)
        self.radius_percentile = float(radius_percentile)
        self.calib_samples = int(calib_samples)
        self.margin = int(margin)
        self.n_jobs = int(n_jobs)
        self.max_chunk = int(max_chunk)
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
        """Stride-1 windows, each row z-scored.

        X can be:
          - 1D array of shape (n,) for a univariate series
          - 2D array of shape (n, d) for a multivariate series (d channels)

        Returns (Z, idx) where Z has shape (M, W) for univariate input or
        (M, d*W) for multivariate input (each d×W window flattened to a
        d*W-length vector), and idx = window start indices.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1)
            n = X.shape[0]
            d = 1
        elif X.ndim == 2:
            n, d = X.shape
            if d == 1:
                # Univariate passed as (n, 1): treat as a 1D series so the
                # windowing below yields (M, ws) rows, not (M, ws, 1).
                X = X.reshape(-1)
                n = X.shape[0]
                d = 1
        else:
            raise ValueError(f"X must be 1D (n,) or 2D (n, d); got shape {X.shape}")
        max_window = self.slidingWindow
        min_window = min(max_window, max(16, n // 4))  # CHARM-equivalent guard
        fit = self._effective_window(n, max_window, self.n_neighbors, min_window)
        if fit is None:
            raise ValueError(
                f"series length {n} is too short for RAFA windowing")
        ws, stride = fit
        M = (n - ws) // stride + 1
        # Keep the per-chunk collection small (HNSW + exact passes scale
        # with this): subsample the stride-1 starts to at most ~4000 rows,
        # spanning the whole chunk so every region of the timeline is
        # still covered by some window (scores fold back by max-pool).
        max_rows = 4000
        if M > max_rows:
            step = max(2, int(np.ceil(M / max_rows)))
            idx = np.arange(0, M, step)
            M = idx.size
        elif stride == 1:
            idx = np.arange(M)
        else:
            idx = np.arange(0, M * stride, stride)
        if d == 1:
            Z = X[np.add.outer(idx, np.arange(ws))].copy()
        else:
            # Multivariate: each window is (ws, d) → flatten to (ws*d,)
            # sliding_window_view(X, ws, axis=0) → (n-ws+1, ws, d)
            wv = np.lib.stride_tricks.sliding_window_view(X, ws, axis=0)
            Z = wv[idx].reshape(idx.size, -1).copy()
        if self.normalize:
            for r in range(Z.shape[0]):
                mu = Z[r].mean()
                sd = Z[r].std()
                # Zero-variance windows: keep the centered row (row - mu) — for a
                # truly flat window this is 0, but near-constant windows keep
                # their residual shape instead of being flattened to all-zeros.
                Z[r] = Z[r] - mu if sd < 1e-12 else (Z[r] - mu) / sd
        # else: raw (un-normalized) window rows — calibration and scoring
        # both operate on the un-normalized values.
        return Z.astype(np.float64, copy=False), idx

    # ------------------------------------------------------------------ #
    def _calibrate_pooled(self, Z_list, idx_list):
        """Calibrate the radius from samples drawn across ALL chunks of the
        series (the radius is one global value, not per-chunk).
        """
        W = self.slidingWindow
        s_target = self.calib_samples
        per = max(2, s_target // max(len(Z_list), 1))
        parts = []          # pooled genuine kNN distances (radius estimation)
        d2_blocks = []      # (pairwise squared-L2, m) per chunk, kept for
                            # the optional within-radius distance baseline
        for Z, idx in zip(Z_list, idx_list):
            M = Z.shape[0]
            grid = np.arange(0, M, W)
            m = min(per, grid.size)
            if m <= 1:
                continue
            sel = grid if m == grid.size else grid[np.unique(
                np.linspace(0, grid.size - 1, m).astype(int))]
            m = sel.size
            k_eff = min(self.n_neighbors, m - 1)
            S = Z[sel]
            nrm = (S ** 2).sum(axis=1)
            d2 = np.maximum(nrm[:, None] + nrm[None, :] - 2.0 * (S @ S.T), 0.0)
            overlap = np.abs(idx[sel][:, None] - idx[sel][None, :]) < W
            d2[overlap] = np.inf
            part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
            d = d2[np.arange(m)[:, None], part]
            d = d[np.isfinite(d)]
            if d.size:
                parts.append(d)
                d2_blocks.append((d2, m))
        if not parts:
            radius = 2.0
        else:
            d_knn = np.concatenate(parts)
            d_knn[d_knn < 1e-7] = 0.0
            pct = self.radius_percentile * 100
            radius = float(np.percentile(d_knn, pct))
            if radius <= 1e-9:
                pos = d_knn[d_knn > 0]
                radius = (float(pos[0]) if pos.size > 0 else 2.0) * 0.5
            radius = max(radius, 1e-9)
        # Calibration baseline for the kNN-distance score (same calibration
        # samples / genuine-neighbour rules as the density path): for every
        # calibration sample take the MEDIAN squared-L2 distance of its
        # genuine neighbours within the radius, then pool those per-sample
        # medians (median of medians) — the analogue of the density
        # baseline (avg_samples_in_radius) being a global statistic of the
        # within-radius neighbourhood.
        calib_med = 0.0
        if self.use_knn_distance and d2_blocks:
            per_sample_meds = []
            for d2, m in d2_blocks:
                in_r = np.isfinite(d2) & (d2 <= radius)
                mask = in_r.any(axis=1)
                if not mask.any():
                    continue
                per_sample_meds.append(np.median(d2[mask], axis=1))
            if per_sample_meds:
                calib_med = float(np.median(np.concatenate(per_sample_meds)))
        self._calib = {'radius': radius, 'n_sample': s_target,
                       'calib_med_dist': calib_med}
        return radius

    def _calibrate(self, Z, idx):
        """Calibration distance sample (pooled squared-L2 kNN distances).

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
        pct = self.radius_percentile * 100  # e.g. 0.10 → P10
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
    def _mutual_dedup(cand, d, W, pos=None):
        """Keep a mutually W-separated subset of candidate rows.

        ``pos`` holds the GLOBAL series positions of the candidates (the
        same array used by the genuine filter). When ``pos`` is given it is
        used for the W-separation test; otherwise the candidate values
        themselves are assumed to already be the positions.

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
        pos_arr = pos if pos is not None else cand
        order = np.argsort(d, kind="stable")
        c = cand[order]
        dd = d[order]
        p = pos_arr[order]
        # Greedy with sorted-list membership check
        kept_c = []  # accepted positions (sorted insert)
        keep_mask = np.zeros(n, dtype=bool)
        for j in range(n):
            val = p[j]
            lo = val - W + 1
            hi = val + W - 1
            # Binary search in kept_c for any value in [lo, hi]
            pos = _bisect_left(kept_c, lo)
            if pos < len(kept_c) and kept_c[pos] <= hi:
                continue  # conflict with an already-kept candidate
            keep_mask[j] = True
            _bisect_insert(kept_c, val)
        return c[keep_mask], dd[keep_mask]

    def _score_windows(self, Z, radius, gidx):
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
        M = Z.shape[0]
        W = self.slidingWindow  # timestep units (Z may be (M, d*W) when multivariate)
        k = self.n_neighbors
        k_fetch = max(k, min(k + 2 * W + self.margin, M - 1)) if M > 1 else max(k, 1)
        s_in_r = np.zeros(M, dtype=np.float64)
        med_dist = np.full(M, np.nan)  # median squared-L2 dist of in-radius
        # genuine neighbours (kNN-distance score; NaN -> filled at the end)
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
                cpos = gidx[cand]
                genuine = (cand != i) & (np.abs(cpos - gidx[i]) >= W)
                cand = cand[genuine]
                d = d[genuine]
                if d.size == 0:
                    resolved[i] = True
                    continue
                cand, d = self._mutual_dedup(cand, d, W, gidx[cand])
                in_r = d <= radius
                if in_r.all() and k_cur < k_max:
                    # top-k truncated: every returned genuine candidate is
                    # still inside the radius, so the true in-radius count
                    # is larger than what we fetched. Re-query with a
                    # bigger k (only for the affected rows).
                    need_more.append(i)
                    continue
                s_in_r[i] = float(in_r.sum())
                # Median distance of the in-radius genuine neighbours; if
                # none fit in the radius fall back to the median over ALL
                # fetched genuine neighbours (>= radius -> high score, the
                # point is isolated).
                med_dist[i] = (float(np.median(d[in_r])) if in_r.any()
                               else float(np.median(d)))
                resolved[i] = True
            if not need_more:
                break
            cur_k = min(cur_k * 2, M)
        # HNSW is approximate: rows whose full top-k fit inside the radius
        # were still left unresolved (truncated). Resolve them EXACTLY over
        # this chunk's ingested collection (bounded by max_chunk, so the
        # O(M_chunk * M) pass is cheap), with the same validity rules as the
        # HNSW path (exclude self, exclude overlap |i-j| < W, d <= radius).
        stored = self._db._stored
        if stored is not None and len(need_more):
            stored = stored[0]
            idx = np.asarray(need_more, dtype=np.int64)
            n_rows = stored.shape[0]
            sq_stored = (stored ** 2).sum(1)  # (n_rows,)
            chunk_size = max(200, min(4000, 4_000_000 // max(n_rows, 1)))
            for start in range(0, len(idx), chunk_size):
                c = idx[start:start + chunk_size]
                d2 = (sq_stored[None, :] + (Z[c] ** 2).sum(1)[:, None]
                      - 2.0 * (Z[c] @ stored.T))
                ar = np.arange(n_rows)[None, :]
                valid = (c[:, None] != ar) & (np.abs(c[:, None] - ar) >= W)
                d2 = np.where(valid, np.maximum(d2, 0.0), np.inf)
                in_r = d2 <= radius
                s_in_r[c] = in_r.sum(axis=1).astype(np.float64)
                # Median in-radius distance per row; NaN where a row had
                # no genuine in-radius neighbour (filled below).
                med_chunk = np.full(c.shape[0], np.nan)
                m_has = in_r.any(axis=1)
                if m_has.any():
                    med_chunk[m_has] = np.median(np.where(in_r[m_has], d2[m_has], np.inf), axis=1)
                if np.any(np.isnan(med_chunk)):
                    v = np.where(valid, d2, np.inf)
                    med_chunk[np.isnan(med_chunk)] = np.median(v, axis=1)
                med_dist[c] = med_chunk
                del d2
        # Baseline: average genuine neighbours within radius over the FULL
        # ingested collection, measured with this exact same query path
        # (HNSW fetch + genuine/overlap filter + radius filter). Using the
        # collection mean (not a separate sampled estimate) keeps calibration
        # and scoring fully consistent.
        # Isolated rows (no genuine neighbour at all, e.g. tiny series)
        # get the most anomalous distance score: fill their NaN median
        # with the largest finite median seen in this chunk.
        nan_rows = ~np.isfinite(med_dist)
        if nan_rows.any():
            fill = (np.nanmax(med_dist) if np.isfinite(med_dist).any()
                    else radius)
            med_dist[nan_rows] = fill
        self._s_in_r = s_in_r  # expose for diagnostics
        return s_in_r, med_dist  # combined into the score in fit()

    # ------------------------------------------------------------------ #
    def fit(self, X):
        """Build the self-reference index, calibrate, and score.

        Parameters
        ----------
        X : array-like, shape (n,) or (n, d)
            The series to be scored — univariate (n,) or multivariate (n, d).
            Transductive: the score is computed on X itself and cached in
            ``decision_scores_`` (shape (n,)).

        Returns
        -------
        self
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1)
        elif X.ndim != 2:
            raise ValueError(f"X must be 1D (n,) or 2D (n, d); got shape {X.shape}")
        n = X.shape[0]
        max_chunk = max(self.max_chunk, self.slidingWindow + 1)
        # ---- 1) per-chunk windowing (window-continuous) --------------- #
        # Chunks must be window-continuous: stride = max_chunk - W + 1 so
        # consecutive chunks overlap by (W - 1) timesteps. Every stride-1
        # window of the full series (start s, span [s, s+W)) is therefore
        # fully contained in at least one chunk, and the join (score placed
        # at the window center) never has a gap at a chunk boundary.
        Wmax = self.slidingWindow
        stride_h = max(1, max_chunk - Wmax + 1)
        starts = [s for s in range(0, n, stride_h) if s + max_chunk <= n]
        if not starts or starts[-1] + max_chunk < n:
            starts.append(max(0, n - max_chunk))
        chunks = []  # (offset, Z_chunk, idx_local)
        for start in starts:
            seg = X[start:min(start + max_chunk, n)]
            Zc, idxc = self._window_and_zscore(seg)
            chunks.append((start, Zc, idxc))
        # ---- 2) global radius (samples drawn across ALL chunks) -------- #
        radius = self._calibrate_pooled([c[1] for c in chunks],
                                        [c[2] for c in chunks])
        # ---- 3) per-chunk scoring with isolated vector DBs -------------- #
        s_in_r_parts = []
        med_dist_parts = []
        all_idx = []
        for offset, Zc, idxc in chunks:
            gidx = np.asarray(idxc) + offset  # GLOBAL series positions
            self._db_dir = tempfile.mkdtemp(prefix="rafa_")
            self._db = VectorDB(path=self._db_dir)
            self._db.set_collection(name="rafa")
            self._db.ingest(Zc)
            s_in_r_c, med_dist_c = self._score_windows(Zc, radius, gidx)
            s_in_r_parts.append(s_in_r_c)
            med_dist_parts.append(med_dist_c)
            self.close()  # drop this chunk's DB before the next one
            all_idx.append(gidx)
        all_idx = np.concatenate(all_idx)
        s_in_r = np.concatenate(s_in_r_parts)
        med_dist = np.concatenate(med_dist_parts)
        # ---- 4) global baselines + rescale ------------------------------ #
        avg = float(s_in_r.mean())
        self._calib['avg_samples_in_radius'] = avg
        # kNN-distance baseline: the calibration-sample median within-radius
        # median distance (computed in _calibrate_pooled); fall back to the
        # global median of the per-window medians if that was not usable.
        calib_med = float(self._calib.get('calib_med_dist', 0.0) or 0.0)
        if calib_med <= 1e-12:
            calib_med = float(np.nanmedian(med_dist))
            if calib_med <= 1e-12:
                calib_med = float(radius)
        calib_med = max(calib_med, 1e-12)
        self._calib['calib_med_dist'] = calib_med
        # Density score: relative neighbour-count deficit (the original
        # RAFA_RAW score), in [0, 1].
        if avg < 1e-12:
            dens_score = np.ones_like(s_in_r)
        else:
            dens_score = np.maximum(1.0 - s_in_r / avg, 0.0)
        dens_score = np.where(np.isfinite(dens_score), dens_score, 1.0)
        # kNN-distance score: relative median-distance inflation, in [0, 1].
        dist_score = np.maximum(med_dist / calib_med - 1.0, 0.0)
        dist_score = np.where(np.isfinite(dist_score), dist_score, 1.0)
        # Final score: mean of the enabled components (see __init__).
        parts = [p for p, on in ((dens_score, self.use_density),
                                 (dist_score, self.use_knn_distance)) if on]
        win_score = np.mean(parts, axis=0)
        # ---- 5) fold window scores back onto the series timeline -------- #
        # Center-join: each window's score is placed at the window CENTER
        # (start + W//2). With window-continuous chunking, centers of
        # consecutive windows are <= W apart, so a direct assignment
        # (no mean/max pooling needed) leaves at most (W-1)-step gaps,
        # which we fill by linear interpolation; only the two ends of the
        # full series are padded (constant) with the first/last score.
        centers = all_idx + self.slidingWindow // 2
        centers = np.clip(centers, 0, n - 1)
        # Merge duplicate centers (chunk overlap can yield the same center):
        # keep the MAX score (most anomalous view wins).
        unique_c, inv = np.unique(centers, return_inverse=True)
        merged = np.zeros(unique_c.size, dtype=np.float64)
        np.maximum.at(merged, inv, win_score)
        timeline = np.interp(np.arange(n), unique_c, merged)
        self.decision_scores_ = timeline
        return self

    # ------------------------------------------------------------------ #
    def decision_function(self, X=None):
        """Return the cached per-timestep anomaly scores.

        The detector is transductive: ``X`` is ignored and the scores
        computed during ``fit`` are returned (higher = more anomalous).
        ``X`` is accepted (and ignored) so the signature matches the
        ``BaseDetector.decision_function(X)`` API used by the benchmark.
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

