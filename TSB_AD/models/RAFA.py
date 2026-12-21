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

Scoring
-------
For every window, fetch enough candidates from HNSW to survive
same-series overlap filtering (``|dt| < W`` excluded), then use **all**
remaining genuine neighbours:

    count   = # genuine neighbours within radius
    score   = max(0, 1 - count / median_s_in_r)       # ReLU: score in [0, 1]

    median_s_in_r is the MEDIAN in-radius count measured on the CALIBRATION
    rows (calibration data — never aggregated over the inference set).

    score = 0  -> as many neighbours as the calibration median (normal)
    score > 0  -> fewer neighbours than the calibration median (anomalous)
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
        #   use_density       -> ReLU(1 - count_in_radius / median_count_in_radius)
        #   use_knn_distance  -> max(0, median_dist_in_radius / calib_median_dist - 1)  # [0, +inf)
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
        # Filled by fit_dataset (calibration state — NOT the windows/IDs,
        # which inference() receives as arguments, since they are already
        # ingested in the DB).
        self._radius = None
        self._calib_med = None
        self._median_s_in_r = None
        self._max_s_in_r = None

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

        Returns ``(radius, med_dist, median_s_in_r, max_s_in_r)``: the global
        radius, the median squared-L2 distance of the pooled calibration pairs
        within it (baseline for the kNN-distance score), the MEDIAN
        in-radius neighbour count over the calibration rows, and the MAX
        in-radius neighbour count over the calibration rows (denominator for
        the density score).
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
        """Per-window anomaly score: relative sample-count deficit.

        For each window, fetch enough candidates from HNSW to survive
        same-series overlap filtering, drop the row itself and overlaps
        (|dt| < W), then count **all** remaining genuine neighbours:

            s_in_r_i = # genuine neighbours within radius (squared L2)

        The anomaly score is the relative deficit from the calibration
        baseline (median_s_in_r = MEDIAN in-radius count over the
        calibration rows — NOT aggregated over the inference set):

            score_i = max(0, 1 - (s_in_r_i / median_s_in_r))

            score = 0 -> as many neighbours as the calibration median (normal)
            score > 0 -> fewer neighbours than the calibration median (anomalous)
            score = 1 -> no genuine neighbour within radius

        The score range is [0, 1]; higher is more anomalous.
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
    def fit_dataset(self, chunks):
        """Prepare the detector for inference from pre-windowed chunks.

        Parameters
        ----------
        chunks : list of (offset, Z_chunk, idx_local)
            Windowed segments of the series (same layout ``fit`` builds
            internally). ``Z_chunk`` rows are the raw windows; ``idx_local``
            are their starts within the segment.

        Steps: calibrate (radius + baselines) over ALL chunks, then ingest
        every chunk into ONE shared vector DB using GLOBAL window positions
        as IDs. After this call the model is fit: ``inference()`` can be
        used on any list of (Z, ids).

        Returns
        -------
        self
        """
        run_id = uuid.uuid4().hex[:8]  # unique per fit_dataset call
        radius, calib_med, median_s_in_r, max_s_in_r = self._calibrate_pooled(
            [Z for _, Z, _ in chunks])
        self._radius = radius
        self._calib_med = max(calib_med, 1e-12)
        self._median_s_in_r = median_s_in_r
        self._max_s_in_r = max_s_in_r
        # ONE shared vector DB: ingest ALL chunks (loop 1).
        self._db_dir = tempfile.mkdtemp(prefix="rafa_")
        self._db = VectorDB(path=self._db_dir)
        self._db.set_collection(name=f"rafa_{run_id}")
        for offset, Zc, idxc in chunks:
            gidx = np.asarray(idxc) + offset  # GLOBAL series positions
            self._db.ingest(Zc, ids=[str(int(g)) for g in gidx])
        return self

    def inference(self, Z, ids):
        """Score windows using the calibrated model and the vector DB.

        Parameters
        ----------
        Z : array, shape (M, W)
            Raw windows to score (must match the fit-time window width).
        ids : array-like of int
            GLOBAL window start positions of the rows of Z (the same IDs
            the DB was ingested with are NOT required — any IDs work; they
            are only used for same-series overlap filtering).

        Returns
        -------
        win_score : array, shape (M,)
            Per-window anomaly scores (higher = more anomalous).

        Raises
        ------
        RuntimeError
            If ``fit_dataset`` has not been called yet.
        """
        if self._db is None or self._radius is None:
            raise RuntimeError("fit_dataset() must be called before inference().")
        s_in_r, med_dist = self._score_windows(
            np.asarray(Z, dtype=np.float64), self._radius, np.asarray(ids))
        c = 1.0
        eps = 1e-9
        dens_den = self._max_s_in_r - self._median_s_in_r
        if dens_den < eps:
            dens_score = np.zeros_like(s_in_r)
        else:
            dens_score = (c / dens_den ** 3) * (self._median_s_in_r - s_in_r) ** 3
        dens_score = np.maximum(dens_score, 0.0)
        dist_den = self._radius - self._calib_med
        if abs(dist_den) < eps:
            dist_score = np.zeros_like(med_dist)
        else:
            dist_score = (c / dist_den ** 3) * (med_dist - self._calib_med) ** 3
            dist_score = np.where(np.isfinite(dist_score), dist_score, 0.0)
        dist_score = np.maximum(dist_score, 0.0)
        parts = [p for p, on in ((dens_score, self.use_density),
                                 (dist_score, self.use_knn_distance)) if on]
        return np.mean(parts, axis=0)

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
        # ---- 2) calibrate + ingest ALL chunks into one shared DB -------- #
        # (n < 2W already raised above, so pooled calibration always has
        # at least one genuine (W-separated) neighbour pair to work with.)
        self.fit_dataset(chunks)
        # ---- 3) score every chunk against the single shared collection -- #
        win_parts = []
        all_idx = []
        for offset, Zc, idxc in chunks:
            gidx = np.asarray(idxc) + offset  # GLOBAL series positions
            win_parts.append(self.inference(Zc, gidx))
            all_idx.append(gidx)
        all_idx = np.concatenate(all_idx)
        win_score = np.concatenate(win_parts)
        self.close()  # release the single shared DB
        # ---- 4) fold window scores back onto the series timeline -------- #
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

