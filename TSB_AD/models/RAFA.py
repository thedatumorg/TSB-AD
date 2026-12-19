"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in raw window space,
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
- All windows are raw (un-normalized) and indexed at stride 1; row index
  = window start-time ID, which enables trivial-match filtering.
- The detector is transductive: ``X`` in ``decision_function`` is ignored.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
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

    def __init__(self, slidingWindow=100, n_neighbors=100,
                 radius_percentile=0.15, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1, max_chunk=100_000,
                 use_density=True, use_knn_distance=False):
        super().__init__(contamination=contamination)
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

    def _make_windows(self, X):
        """Stride-1 windows of the raw series (no normalization).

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
        else:
            raise ValueError(f"X must be 1D (n,) or 2D (n, d); got shape {X.shape}")
        # FIXED window: always self.slidingWindow (a class attribute). Never
        # recomputed per call — ingestion and inference must use the SAME
        # window width or the kNN distance scores become inconsistent.
        ws = self.slidingWindow
        if n < ws:
            raise ValueError(
                f"series length {n} is too short for RAFA window size {ws}")
        stride = 1  # stride-1 windows (subsampled to max_rows below if long)
        M = n - ws + 1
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
        # Raw (un-normalized) window rows — calibration and scoring both
        # operate on the raw values.
        return Z.astype(np.float64, copy=False), idx

    # ------------------------------------------------------------------ #
    def _calibrate_pooled(self, Z_list, idx_list):
        """Calibrate the radius from samples drawn across ALL chunks of the
        series (the radius is one global value, not per-chunk).

        Returns ``(radius, med_dist)``: the global radius and the median
        squared-L2 distance of the pooled calibration pairs that fall
        within it (baseline for the kNN-distance score).
        """
        W = self.slidingWindow
        s_target = self.calib_samples
        per = max(2, s_target // max(len(Z_list), 1))
        parts = []    # pooled genuine kNN distances (radius estimation)
        dist_pool = []  # all finite genuine squared-L2 distances (median)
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
            np.fill_diagonal(d2, np.inf)  # self-pair; grid spacing >= W
            part = np.argpartition(d2, k_eff, axis=1)[:, :k_eff]
            d = d2[np.arange(m)[:, None], part]
            d = d[np.isfinite(d)]
            if d.size:
                parts.append(d)
                # Pool every finite genuine distance of this chunk in one
                # shot (diagonal is inf, off-diagonals are the pairs).
                pool = d2[np.isfinite(d2)]
                dist_pool.append(pool)
        if not parts:
            raise ValueError(
                "RAFA calibration failed: no calibration samples with >= 2 "
                "genuine neighbours in any chunk of the series")
        d_knn = np.concatenate(parts)
        d_knn[d_knn < 1e-7] = 0.0
        pct = self.radius_percentile * 100
        radius = float(np.percentile(d_knn, pct))
        if radius <= 1e-9:
            pos = d_knn[d_knn > 0]
            radius = (float(pos[0]) if pos.size > 0 else 1e-9) * 0.5
        radius = max(radius, 1e-9)
        # kNN-distance baseline: median of ALL pooled calibration distances
        # within the radius. Always non-empty: the radius is the P15
        # percentile of these very distances, so ~15% of the pool is <= it
        # (and if the radius is 0, the pool is all zeros, still <= radius).
        dists = np.concatenate(dist_pool)
        med_dist = float(np.median(dists[dists <= radius]))
        self._calib = {'radius': radius, 'n_sample': s_target,
                       'calib_med_dist': med_dist}
        return radius, med_dist

    # ------------------------------------------------------------------ #
    def _calibrate_chroma(self, Z_list, idx_list, run_id):
        """Fallback calibration THROUGH CHROMA (same ingest + query path
        used for scoring) when ``_calibrate_pooled`` has nothing to work
        with (degenerate series: no chunk has >= 2 mutually genuine
        windows, e.g. n == W -> a single window).

        All chunks' windows are ingested into ONE collection with their
        GLOBAL start positions as IDs (unique, collision-free, same
        scheme as the scoring pass), then sampled rows are kNN-queried
        exactly like ``_score_windows`` (drop the row itself, drop
        overlaps |dt| < W). For a genuinely degenerate series no such
        genuine neighbour can exist in the WHOLE collection — relaxing
        the filter there would fabricate neighbours that are guaranteed
        absent, so instead the row's own chroma distance (self / closest
        overlap) is used as the only available distance sample. The
        resulting radius stays valid for scoring: it only ever *shrinks*
        the in-radius neighbour set relative to the main path.
        """
        W = self.slidingWindow
        k = self.n_neighbors
        s_target = self.calib_samples
        per = max(2, s_target // max(len(Z_list), 1))
        total_rows = int(sum(int(Z.shape[0]) for Z in Z_list))
        # Same k_fetch formula as _score_windows, over the FULL collection
        # (HNSW cannot return k close to the collection size -> cap).
        k_max = max(1, total_rows - 1) if total_rows > 1 else 1
        k_fetch = max(k, min(k + 2 * W + self.margin, total_rows)) \
            if total_rows > 1 else max(k, 1)
        k_fetch = min(k_fetch, k_max)
        self._db_dir = tempfile.mkdtemp(prefix="rafa_calib_")
        self._db = VectorDB(path=self._db_dir)
        self._db.set_collection(name=f"rafa_{run_id}")
        dists = []  # squared-L2 distance samples within the radius
        try:
            gidx_all = []
            for Zc, idxc in zip(Z_list, idx_list):
                gidx_all.append(np.asarray(idxc))
            # Ingest every chunk (global positions as IDs; no collisions).
            all_Z = []
            all_g = []
            for Zc, g in zip(Z_list, gidx_all):
                all_Z.append(Zc)
                all_g.append([str(int(v)) for v in g])
            self._db.ingest(
                np.concatenate(all_Z, axis=0), ids=[i for ids in all_g for i in ids])
            # Sampled kNN through the SAME chroma query path as scoring.
            for Zc, idxc in zip(Z_list, idx_list):
                M = Zc.shape[0]
                gidx = np.asarray(idxc)
                grid = np.arange(0, M, W)
                m = min(per, grid.size)
                sel = grid if m == grid.size else grid[np.unique(
                    np.linspace(0, grid.size - 1, m).astype(int))]
                ids, darr = self._db.query_batch(Zc[sel], k_fetch)
                for j, i in enumerate(sel):
                    cand = ids[j]
                    d = darr[j]
                    mask = (cand >= 0) & np.isfinite(d)
                    cand = cand[mask]
                    d = d[mask]
                    genuine = (cand != gidx[i]) & (np.abs(cand - gidx[i]) >= W)
                    if genuine.any():
                        g_d = d[genuine]
                    else:
                        # Degenerate: no genuine neighbour anywhere in the
                        # collection -> use the row's own distance (the only
                        # distance chroma can report for it).
                        g_d = d
                    if g_d.size:
                        med_i = float(np.median(g_d))
                        dists.append(med_i)
        finally:
            self.close()
        if not dists:
            raise ValueError(
                "RAFA calibration failed: chroma fallback produced no "
                "distance samples for any calibration window of the series")
        d_pool = np.asarray(dists, dtype=np.float64)
        d_pool[d_pool < 1e-7] = 0.0
        pct = self.radius_percentile * 100
        radius = float(np.percentile(d_pool, pct))
        if radius <= 1e-9:
            pos = d_pool[d_pool > 0]
            radius = (float(pos[0]) if pos.size > 0 else 1e-9) * 0.5
        radius = max(radius, 1e-9)
        med_dist = float(np.median(d_pool[d_pool <= radius]))
        self._calib = {'radius': radius, 'n_sample': len(dists),
                       'calib_med_dist': med_dist}
        return radius, med_dist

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
        need_more = []  # rows truncated at top-k (resolved exactly below)
        while True:
            todo = np.where(~resolved)[0]
            if todo.size == 0:
                break
            k_max = M - 1 if M > 1 else 1
            if cur_k >= k_max:
                # HNSW cannot return k close to the collection size
                # ("Cannot return the results in a contiguous 2D array");
                # leave the remaining rows to the exact full-collection
                # path below instead of re-querying.
                break
            k_cur = min(cur_k, k_max)
            try:
                ids, dists = self._db.query_batch(Z[todo], k_cur)
            except RuntimeError:
                # HNSW cannot return this k reliably (k is a large fraction
                # of the collection, e.g. dense regions full of near-
                # duplicate windows -> "Cannot return the results in a
                # contiguous 2D array"). Route every still-unresolved row
                # to the exact full-collection numpy path below instead of
                # crashing; that path is exact and always works.
                need_more = list(todo)
                break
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
                # Candidate IDs ARE the global window positions (ingested
                # with gidx), so no local-row lookup is needed.
                genuine = (cand != gidx[i]) & (np.abs(cand - gidx[i]) >= W)
                cand = cand[genuine]
                d = d[genuine]
                if d.size == 0:
                    resolved[i] = True
                    continue
                cand, d = self._mutual_dedup(cand, d, W)  # IDs == positions
                in_r = d <= radius
                if in_r.all() and k_cur < k_max:
                    # (k_cur == k_max is handled below by the exact
                    # full-collection path — HNSW cannot return k that
                    # large, so never re-query in the doubling loop.)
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
            if cur_k >= k_max:
                # Exhausted the doubling room: stop querying HNSW (it
                # cannot return k close to the collection size) and let
                # the remaining rows fall through to the exact
                # full-collection path below.
                break
            cur_k = min(cur_k * 2, M)
        # HNSW is approximate: rows whose full top-k fit inside the radius
        # were still left unresolved (truncated). Resolve them by re-querying
        # Chroma with k = the whole collection: HNSW returns the same
        # deterministic top-k prefix, so a full-collection fetch is an exact
        # kNN over the ingested chunk, with the same validity rules as the
        # HNSW path (exclude self, exclude overlap |i-j| < W, d <= radius).
        if len(need_more):
            idx = np.asarray(need_more, dtype=np.int64)
            # EXACT full-collection kNN in numpy. Chroma/HNSW cannot
            # reliably return k close to the collection size (hnswlib
            # raises "Cannot return the results in a contiguous 2D array"),
            # and the collection holds exactly this chunk's M rows, so a
            # direct pairwise computation is exact. Distances stay in
            # squared-L2 units (Chroma "hnsw:space=l2"), comparable to the
            # HNSW-path distances and the radius.
            S = Z[idx].astype(np.float32)
            Zf = Z.astype(np.float32)
            nrm_q = (S ** 2).sum(axis=1, keepdims=True)
            nrm_db = (Zf ** 2).sum(axis=1)
            d2 = np.maximum(nrm_q + nrm_db[None, :] - 2.0 * (S @ Zf.T), 0.0)
            ar = np.arange(M)[None, :]
            valid = (idx[:, None] != ar) & (np.abs(idx[:, None] - ar) >= W)
            d2 = np.where(valid, d2, np.inf)
            in_r = d2 <= radius
            s_in_r[idx] = in_r.sum(axis=1).astype(np.float64)
            # Median in-radius (squared-L2) distance per row; NaN where a
            # row had no genuine in-radius neighbour (filled below).
            med_chunk = np.full(idx.shape[0], np.nan)
            m_has = in_r.any(axis=1)
            if m_has.any():
                mm = in_r[m_has] & np.isfinite(d2[m_has])
                with np.errstate(invalid="ignore"):
                    med_chunk[m_has] = np.median(
                        np.where(mm, d2[m_has], np.nan), axis=1)
            if np.any(np.isnan(med_chunk)):
                med_chunk[np.isnan(med_chunk)] = np.median(d2, axis=1)
            med_dist[idx] = med_chunk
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
            Zc, idxc = self._make_windows(seg)
            chunks.append((start, Zc, idxc))
        # ---- 2) global radius (samples drawn across ALL chunks) -------- #
        # Unique per fit() call, so parallel runs (e.g. the three ablation
        # experiments on the same series) can never share or collide on a
        # collection name.
        run_id = uuid.uuid4().hex[:8]
        try:
            radius, calib_med = self._calibrate_pooled([c[1] for c in chunks],
                                                       [c[2] for c in chunks])
        except ValueError:
            # Degenerate series (no chunk has >= 2 genuine neighbours,
            # e.g. n == W). Calibrate through CHROMA — the same ingest +
            # query path used for scoring — instead of a separate numpy
            # recompute.
            radius, calib_med = self._calibrate_chroma(
                [c[1] for c in chunks], [c[2] for c in chunks], run_id)
        # ---- 3) per-chunk scoring with isolated vector DBs -------------- #
        s_in_r_parts = []
        med_dist_parts = []
        all_idx = []
        for offset, Zc, idxc in chunks:
            gidx = np.asarray(idxc) + offset  # GLOBAL series positions
            self._db_dir = tempfile.mkdtemp(prefix="rafa_")
            self._db = VectorDB(path=self._db_dir)
            self._db.set_collection(name=f"rafa_{run_id}")
            # Ingest with GLOBAL window positions as IDs (unique across
            # chunks, no collisions) instead of the per-chunk row index.
            self._db.ingest(Zc, ids=[str(int(g)) for g in gidx])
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
        # kNN-distance baseline: median of the pooled calibration distances
        # within the radius (computed in _calibrate_pooled).
        calib_med = max(calib_med, 1e-12)
        self._calib['calib_med_dist'] = calib_med
        # Density score: relative neighbour-count deficit.
        if avg < 1e-12:
            dens_score = np.ones_like(s_in_r)
        else:
            dens_score = np.maximum(1.0 - s_in_r / avg, 0.0)
        dens_score = np.where(np.isfinite(dens_score), dens_score, 1.0)
        # kNN-distance score: relative median-distance inflation, in [0, 1].
        dist_score = np.maximum(med_dist / calib_med - 1.0, 0.0)
        dist_score = np.minimum(dist_score, 1.0)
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

