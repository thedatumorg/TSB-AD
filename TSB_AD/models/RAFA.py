"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in raw window space,
is sparse: none (or few) of its nearest neighbours lie within the
calibrated "normal" radius.

Calibration (fit time)
----------------------
1. Sample ``calib_samples`` (<= 1000) rows from the collection.
2. Compute the per-row ``n_neighbors`` nearest genuine (off-diagonal,
   non-overlapping: start times >= W apart) squared L2 distances.
3. ``radius = P{radius_percentile}`` of that distance sample (calibrated,
   not a hyperparameter).
4. ``median_s_in_r`` = MEDIAN, over the sampled calibration rows, of the
   number of their genuine neighbours within the radius (baseline count;
   measured on calibration data, never on the inference set).
   ``max_s_in_r`` = MAX of that same per-row in-radius count (the scale).

Scoring
-------
For every window, fetch enough candidates from HNSW to survive
same-series overlap filtering (``|dt| < W`` excluded), then use **all**
remaining genuine neighbours:

    s_in_r   = # genuine neighbours within radius (per window)
    med_dist = median squared-L2 distance of the in-radius neighbours

    median_s_in_r is the MEDIAN in-radius count measured on the CALIBRATION
    rows (calibration data — never aggregated over the inference set).

    density score  = (C / (max_s_in_r - median_s_in_r)^3)
                     * (median_s_in_r - s_in_r)^3
    distance score = (C / (radius - calib_med)^3)
                     * (med_dist - calib_med)^3   (clamped at 0)

  Both are CUBED (scaled by the same factor C, default 100) and measured
  against CALIBRATION statistics. The density component is unclipped (can be
  negative when denser than baseline); the distance component is clamped at
  0 (always non-negative). final = mean of the enabled components.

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
    C : float
        Global scaling factor applied to both the density and distance
        score components (which are cubed and unclipped). Defaults to 100
        (also exposed as the RAFA class attribute ``C``).
    contamination : float
        Passed to BaseDetector for API compatibility; unused (the metric
        layer sweeps thresholds).
    """

    # Global scaling factor for both score components (see fit()). Exposed
    # as a class attribute so it can be read/overridden globally; the
    # constructor param below defaults to this value.
    C = 100.0

    def __init__(self, slidingWindow=100, n_neighbors=100,
                 radius_percentile=0.15, calib_samples=1000,
                 margin=20, n_jobs=1, contamination=0.1, max_chunk=100_000,
                 use_density=True, use_knn_distance=False, C=100.0):
        super().__init__(contamination=contamination)
        self.C = float(C)
        # Score toggles: final score = mean of the enabled components
        # (density is cubed and unclipped; kNN-distance is cubed and clamped
        # at 0; C, default 100, scales them and is also exposed as the RAFA
        # class attribute ``C``).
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
    def _calibrate_pooled(self, Z_list):
        """Calibrate the radius AND the baseline in-radius count from
        samples drawn across ALL chunks of the series (one global value,
        not per-chunk).

        The baseline count (``median_s_in_r``) is measured on the
        CALIBRATION data: for every sampled row, count how many of its
        genuine neighbours (from ``d2_list``) fall within the radius.
        It is never aggregated over the inference set.

        Returns ``(radius, med_dist, median_s_in_r, max_s_in_r)``: the
        global radius, the median squared-L2 distance of the pooled
        calibration pairs within it (baseline for the kNN-distance score),
        the MEDIAN in-radius neighbour count over the calibration rows
        (baseline for the density score), and the MAX of that same per-row
        in-radius count (the density scale).
        """
        W = self.slidingWindow
        s_target = self.calib_samples
        per = max(2, s_target // max(len(Z_list), 1))
        parts = []    # pooled genuine kNN distances (radius estimation)
        d2_list = []  # FULL (m, m) squared-L2 distance matrices (one per
        # chunk) — the row structure is preserved so the per-row in-radius
        # count is measured per calibration row, not per chunk
        for Z in Z_list:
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
                # Keep the FULL (m, m) matrix (diagonal = inf) so the row
                # structure survives: a flattened array would let us only
                # count in-radius pairs for the whole chunk, not per row.
                d2_list.append(d2)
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
        # within the radius. Always non-empty: the radius is a percentile
        # of these very distances, so a fixed share of the pool is <= it
        # (and if the radius is 0, the pool is all zeros, still <= radius).
        # 1) all genuine pair distances (finite off-diagonals across every
        # chunk), for the median distance. Always non-empty: the radius is a
        # percentile of these very distances, so a fixed share is <= it.
        dists = np.concatenate([d2[np.isfinite(d2)] for d2 in d2_list])
        med_dist = float(np.median(dists[dists <= radius]))
        # 2) per calibration ROW, count how many of its genuine neighbours
        # fall within the radius (the diagonal is inf, so it never counts),
        # then take the MEDIAN across all calibration rows.
        per_row = np.concatenate(
            [(d2 <= radius).sum(axis=1) for d2 in d2_list]).astype(np.float64)
        median_s_in_r = max(float(np.median(per_row)), 0.0)
        max_s_in_r = float(per_row.max())
        return radius, med_dist, median_s_in_r, max_s_in_r


    # ------------------------------------------------------------------ #
    @staticmethod
    def _mutual_dedup(cand, d, W):
        """Keep a mutually W-separated subset of candidate rows.

        ``cand`` holds the candidates' GLOBAL series positions (they are
        the ingestion IDs). Sort the pairs by ID, then walk them in order
        keeping a candidate only when it is >= W away from the last kept
        one. This drops sustained-anomaly clusters of near-duplicate
        neighbours (< W apart) that the genuine filter (separation from
        the query row) does not separate from each other.
        """
        order = np.argsort(cand, kind="stable")
        c = cand[order]
        dd = d[order]
        kept = [0]  # indices into c/dd of kept rows (first one always kept)
        for j in range(1, c.size):
            if c[j] - c[kept[-1]] >= W:
                kept.append(j)
        return c[kept], dd[kept]

    def _score_windows(self, Z, radius, gidx):
        """Per-window raw features: in-radius count and neighbour distance.

        For each window, fetch enough candidates from HNSW to survive
        same-series overlap filtering, drop the row itself and overlaps
        (|dt| < W), then consider **all** remaining genuine neighbours:

            s_in_r_i = # genuine neighbours within radius (squared L2)
            med_dist_i = median squared-L2 distance of those neighbours

        The anomaly score is NOT computed here — ``fit()`` rescales these
        against the CALIBRATION baselines (median/max in-radius count,
        median neighbour distance and the radius, all from calibration data
        and never aggregated over the inference set) into the final cubed
        density and kNN-distance components.
        """
        M = Z.shape[0]
        W = self.slidingWindow  # timestep units (Z may be (M, d*W) when multivariate)
        k = self.n_neighbors
        # Cap the fetch at the same percentage of the collection the radius
        # covers (radius = P{radius_percentile} of kNN distances -> at most
        # that fraction of rows can lie in-radius in a well-spread series):
        # no need — and no HNSW risk — to fetch beyond it.
        k_cap = max(1, int(self.radius_percentile * M))
        k_max = min(M - 1, k_cap) if M > 1 else 1
        k_fetch = max(1, min(k + 2 * W + self.margin, k_max)) if M > 1 else max(k, 1)
        s_in_r = np.zeros(M, dtype=np.float64)
        med_dist = np.full(M, radius)  # median squared-L2 dist of in-radius
        # genuine neighbours (kNN-distance score); rows with no genuine
        # neighbour keep the radius itself (max in-radius distance).
        resolved = np.zeros(M, dtype=bool)
        best = {}  # row -> (cand, d): last successful Chroma candidates for
        # rows awaiting a larger-k re-query (top-k truncated inside radius)
        cur_k = k_fetch
        while True:
            todo = np.where(~resolved)[0]
            if todo.size == 0:
                break
            k_cur = min(cur_k, k_max)
            try:
                ids, dists = self._db.query_batch(Z[todo], k_cur)
            except Exception as exc:
                raise RuntimeError(
                    f"RAFA: Chroma kNN query failed "
                    f"(k={k_cur}, M={M}, {len(todo)} rows)") from exc
            for j, i in enumerate(todo):
                cand = ids[j]
                d = dists[j]
                # Drop invalid Chroma slots (negative ids / non-finite
                # distances) before any use.
                mask = (cand >= 0) & np.isfinite(d)
                cand = cand[mask]
                d = d[mask]
                if cand.size == 0:
                    raise RuntimeError(
                        "RAFA: Chroma returned no candidates for this "
                        "query — the collection appears to be empty.")
                # Candidate IDs ARE the global window positions (ingested
                # with gidx), so no local-row lookup is needed.
                genuine = (cand != gidx[i]) & (np.abs(cand - gidx[i]) >= W)
                cand = cand[genuine]
                d = d[genuine]
                if d.size == 0:
                    resolved[i] = True
                    best.pop(i, None)
                    continue
                in_r = d <= radius
                if not in_r.any():
                    # Isolated row: no genuine neighbour in radius.
                    # (med_dist keeps its initial value, radius.)
                    resolved[i] = True
                    best.pop(i, None)
                    continue
                # top-k truncated: every returned genuine candidate is
                # still inside the radius, so the true in-radius count is
                # larger than what we fetched. Keep this (already
                # radius-filtered) Chroma result as the fallback and
                # re-query with a bigger k (only for the affected rows).
                if in_r.all() and k_cur < k_max:
                    cand, d = self._mutual_dedup(cand[in_r], d[in_r], W)
                    best[i] = (cand, d)
                    continue
                # Radius filter FIRST (drop out-of-radius candidates),
                # then dedup the much smaller in-radius set.
                cand, d = self._mutual_dedup(cand[in_r], d[in_r], W)
                s_in_r[i] = float(cand.size)
                med_dist[i] = float(np.median(d))
                resolved[i] = True
                # Drop any stale truncated entry from the previous round so
                # the final commit loop below cannot overwrite this correct
                # count with the old (smaller) one.
                best.pop(i, None)
            if len(best) == 0:
                break
            if cur_k >= k_max:
                # Exhausted the doubling room (k capped at the radius
                # percentile of the collection); commit the pending rows'
                # last successful Chroma candidates below.
                break
            cur_k = min(cur_k * 2, k_max)
        # Commit any rows whose last successful Chroma fetch was truncated
        # (all returned candidates inside the radius) instead of leaving
        # them at the zero score. Since the fetched count <= the true
        # in-radius count, committing it over-estimates the score for these
        # rows (biased toward anomalous) — a conservative resolution that
        # keeps the whole pass Chroma-only.
        for i, (cand, d) in best.items():
            s_in_r[i] = float(cand.size)
            med_dist[i] = float(np.median(d))
        # Baseline: median genuine neighbours within radius over the
        # calibration rows, measured in _calibrate_pooled (calibration
        # data, not aggregated over the inference set). It is combined
        # with these per-window counts into the score in fit().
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
        # FAIL FAST: calibration needs >= 2 genuinely (W-separated) windows,
        # i.e. starts 0 and W must both fit => n >= 2W. Series shorter than
        # that cannot be scored — tell the caller up front.
        if n < 2 * self.slidingWindow:
            raise ValueError(
                f"series length {n} is too short for RAFA window "
                f"{self.slidingWindow}: at least {2 * self.slidingWindow} "
                f"samples are required so every window has a non-overlapping "
                f"genuine neighbour for calibration. Use a smaller "
                f"slidingWindow or provide a longer series.")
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
        # (n < 2W already raised above, so pooled calibration always has
        # at least one genuine (W-separated) neighbour pair to work with.)
        radius, calib_med, median_s_in_r, max_s_in_r = self._calibrate_pooled([c[1] for c in chunks])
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
        # ---- 4) baselines + rescale -------------------------------------- #
        # Density baseline/scale: MEDIAN and MAX in-radius count over the
        # calibration rows (from _calibrate_pooled — calibration data, NOT
        # aggregated over the inference set).
        # kNN-distance baseline/scale: median of the pooled calibration
        # distances within the radius and the radius itself (from
        # _calibrate_pooled).
        # Both scores are CUBED relative deviations scaled by the same global
        # factor self.C. The density component stays unclipped (can go
        # negative when denser than baseline); the distance component is
        # clamped at 0 so it is always non-negative.
        eps = 1e-12
        # Density score:
        #   density score = (C / (max_s_in_r - median_s_in_r)^3)
        #                   * (median_s_in_r - s_in_r)^3
        #   baseline = calibration median, scale = calibration max, both
        #   measured on the calibration rows (never the inference set).
        #   s_in_r < median  -> positive (sparser  -> more anomalous)
        #   s_in_r > median  -> negative (denser than the normal baseline)
        den_dens = max(max_s_in_r - median_s_in_r, eps)
        dens_score = (self.C / den_dens ** 3) * (median_s_in_r - s_in_r) ** 3
        # kNN-distance score:
        #   distance score = (C / (radius - calib_med)^3)
        #                    * (med_dist - calib_med)^3
        #   med_dist > calib_med -> positive (further out -> more anomalous)
        #   Always non-negative: any negative values are clamped to 0.
        den_dist = max(radius - calib_med, eps)
        dist_score = (self.C / den_dist ** 3) * (med_dist - calib_med) ** 3
        dist_score = np.maximum(dist_score, 0.0)
        # Final score: mean of the enabled components (see __init__).
        parts = [p for p, on in ((dens_score, self.use_density),
                                 (dist_score, self.use_knn_distance)) if on]
        win_score = np.mean(parts, axis=0)
        win_score = np.where(np.isfinite(win_score), win_score, 0.0)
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

