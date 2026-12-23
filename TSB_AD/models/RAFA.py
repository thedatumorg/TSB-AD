"""RAFA v3 — Self-Reference Sparsity Detector (Chroma-backed).

A window is anomalous if the region around it, in raw window space,
is sparse: none (or few) of its nearest neighbours lie within the
calibrated "normal" radius.

Calibration (fit time)
----------------------
1. Calibrate the fetch count ``k`` (``_k_for``); sample ``calib_samples``
   (<= 1000) rows from the ingested Chroma collection.
2. For each sampled row, fetch its ``k`` nearest neighbours from Chroma
   and drop the self row and overlaps (|dt| < W) — the same filter
   inference uses.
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

import os
import shutil
import tempfile

import numpy as np

from .base import BaseDetector
from .vector_db import VectorDB
from .SR import SR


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
    step : int
        Window stride (default 25). Every ``step``-th window start is
        used; set to 1 for all contiguous windows.
    calib_samples : int
        Maximum number of rows sampled for the pairwise-distance
        calibration (default 1000; the whole collection is used if it is
        smaller).
    chunk_size : int or None
        If an int, the series is split into consecutive chunks of this
        length and each chunk is scored independently (its own windows,
        calibration and collection); the per-chunk timelines are then
        concatenated. If None (default), the whole series is scored in
        one pass.
    margin : int
        Extra neighbours fetched beyond ``k + 2W`` for HNSW recall.
    k_min : int
        Lower bound on the number of candidates fetched per window at
        inference time (default 200). The planned ``k + 2W + margin``
        fetch is raised to this value when it is smaller (still capped
        at the collection size), so short collections are scored with
        at least this many candidates.
    contamination : float
        Passed to BaseDetector for API compatibility; unused (the metric
        layer sweeps thresholds).
    """

    def __init__(self, slidingWindow=100, n_neighbors=100,
                 radius_percentile=0.15, calib_samples=1000,
                 margin=20, k_min=200, step=25, n_jobs=1, contamination=0.1,
                 use_density=True, use_knn_distance=False,
                 undecision_range=None,
                 chunk_size=None, debug_csv=None):
        super().__init__(contamination=contamination)
        # Optional debug dump: if set to a path, append one row per scored
        # series (n_samples, n_windows, k_inference) to that CSV.
        self.debug_csv = debug_csv
        self.debug_label = ''
        self._last_k_fetch = None
        self._last_k_used = None
        self._last_s_in_r = None
        self._last_med_dist = None
        # Score toggles: final score = mean of the enabled components.
        #   use_density       -> ReLU(1 - count_in_radius / median_count_in_radius)
        #   use_knn_distance  -> max(0, median_dist_in_radius / calib_median_dist - 1)  # [0, +inf)
        # (if both are off we fall back to density so a run never degrades)
        self.use_density = bool(use_density)
        self.use_knn_distance = bool(use_knn_distance)
        if not (self.use_density or self.use_knn_distance):
            self.use_density = True
        # Optional undecision-range blending: windows whose (normalized) RAFA
        # score falls within [start, end] are re-scored with Spectral Residual.
        if undecision_range is not None:
            try:
                _s, _e = float(undecision_range[0]), float(undecision_range[1])
            except (TypeError, ValueError, IndexError):
                raise ValueError(
                    "undecision_range must be [start, end] floats, got "
                    f"{undecision_range!r}")
            if _s > _e:
                raise ValueError(
                    "undecision_range start must be <= end, got "
                    f"{undecision_range!r}")
            self.undecision_range = [_s, _e]
        else:
            self.undecision_range = None
        self.slidingWindow = int(slidingWindow)
        self.n_neighbors = int(n_neighbors)
        self.radius_percentile = float(radius_percentile)
        self.calib_samples = int(calib_samples)
        self.margin = int(margin)
        self.k_min = max(1, int(k_min))
        self.step = max(1, int(step))
        self.chunk_size = chunk_size
        self.n_jobs = int(n_jobs)
        self._db_dir = None
        self._db = None
        self._run_id = None
        self.decision_scores_ = None
        # Filled by fit() (calibration state).
        self._radius = None
        self._calib_med = None
        self._median_s_in_r = None
        self._k_calibrated = None

    def _make_windows(self, X):
        """Strided windows of the raw series (no normalization).

        X can be:
          - 1D array of shape (n,) for a univariate series
          - 2D array of shape (n, d) for a multivariate series (d channels)

        Windows are taken every ``self.step``-th start (default 25; set
        step=1 for all contiguous windows).

        Returns (Z, idx) where Z has shape (M, W) for univariate input or
        (M, d*W) for multivariate input (each d×W window flattened), and
        idx = window start indices.
        """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1)
            d = 1
        elif X.ndim == 2:
            if X.shape[1] == 1:
                X = X.reshape(-1)
                d = 1
            d = 1 if X.ndim == 1 else X.shape[1]
        else:
            raise ValueError(f"X must be 1D (n,) or 2D (n, d); got shape {X.shape}")
        ws = self.slidingWindow
        n = X.shape[0]
        if n < ws:
            raise ValueError(
                f"series length {n} is too short for RAFA window size {ws}")
        idx = np.arange(0, n - ws + 1, self.step)   # strided window starts
        if d == 1:
            Z = X[np.add.outer(idx, np.arange(ws))].copy()
        else:
            # Multivariate: each window is (ws, d) → flatten to (ws*d,)
            wv = np.lib.stride_tricks.sliding_window_view(X, ws, axis=0)
            Z = wv[idx].reshape(idx.size, -1).copy()
        # Raw (un-normalized) window rows — calibration and scoring both
        # operate on the raw values.
        return Z.astype(np.float64, copy=False), idx

    # ------------------------------------------------------------------ #
    def _k_for(self, M):
        """Calibrated fetch count for a collection of ``M`` rows.

        One formula, used BOTH at calibration time (to calibrate ``k``)
        and at inference time (as the calibrated ``k``): planned
        ``n_neighbors + 2W + margin``, floored by ``k_min`` (capped at the
        collection size) and capped at the share of the collection the
        radius can cover (``P{radius_percentile}``).
        """
        W = self.slidingWindow
        if M <= 1:
            return max(1, min(self.n_neighbors, M))
        k_cap = max(1, int(self.radius_percentile * M))
        n_coll = self._db.count() if self._db is not None else M
        floor = min(self.k_min, n_coll)
        k_max = min(M - 1, k_cap)
        k_max = max(k_max, floor)
        return max(1, min(max(self.n_neighbors + 2 * W + self.margin, floor), k_max))

    # ------------------------------------------------------------------ #
    def _calibrate_pooled(self, Z, gidx):
        """Calibrate k, the radius, and the baselines — via the Chroma DB.

        Everything the detector uses is calibrated on the ingested
        collection (never aggregated over the inference set):

        1. ``k`` = :meth:`_k_for` (stored as ``self._k_calibrated``; the
           very fetch count reused at inference time).
        2. Sample <= ``calib_samples`` (1000) rows from the collection.
        3. Query Chroma for the ``k`` nearest neighbours of each sampled
           row; drop invalid slots and non-genuine rows (|dt| < W) — the
           SAME filter inference uses.
        4. ``radius`` = ``P{radius_percentile}`` of the pooled genuine
           kNN distances.
        5. Baselines over the calibration rows only (dedup with the same
           :meth:`_mutual_dedup` rule): MEDIAN in-radius count
           (``self._median_s_in_r``) and MEDIAN in-radius distance
           (``self._calib_med``).
        """
        Z = np.asarray(Z, dtype=np.float64)
        gidx = np.asarray(gidx, dtype=np.int64)
        W = self.slidingWindow
        M = Z.shape[0]
        self._k_calibrated = self._k_for(M)
        k = self._k_calibrated
        grid = np.arange(0, M, int(np.ceil(W / self.step)))
        m = min(max(self.calib_samples, 2), grid.size)
        if m <= 1:
            raise ValueError(
                "RAFA calibration failed: the series has no pair of "
                "genuinely (W-separated) windows to calibrate on")
        sel = grid if m == grid.size else grid[np.unique(
            np.linspace(0, grid.size - 1, m).astype(int))]
        S = Z[sel]
        qids, dists = self._db.query_batch(S, k)
        # Per sampled row: drop invalid slots and non-genuine candidates
        # (same rule as _score_windows: self row + |dt| < W).
        rows = []
        for j in range(m):
            cand = qids[j]
            d = dists[j]
            mask = (cand >= 0) & np.isfinite(d)
            cand = cand[mask]
            d = d[mask]
            if cand.size == 0:
                raise RuntimeError(
                    "RAFA calibration failed: Chroma returned no candidates "
                    "— the collection appears to be empty.")
            genuine = (cand != gidx[sel[j]]) & (np.abs(cand - gidx[sel[j]]) >= W)
            rows.append((cand[genuine], d[genuine]))
        # FIRST step: obtain the REAL candidates — apply the shared
        # within-window dedup to each row's genuine kNN set *before* any
        # radius/count/distance is derived, so every quantity below is
        # computed on the deduplicated candidate set (mirrors inference).
        real = [self._mutual_dedup(cand, d, W) for cand, d in rows]
        d_pool = np.concatenate([d for _, d in real if d.size]) if real else np.zeros(0)
        if d_pool.size == 0:
            raise ValueError(
                "RAFA calibration failed: no calibration samples with >= 1 "
                "genuine neighbour")
        d_pool[d_pool < 1e-7] = 0.0
        radius = float(np.percentile(d_pool, self.radius_percentile * 100))
        if radius <= 1e-9:
            pos = d_pool[d_pool > 0]
            radius = (float(pos[0]) if pos.size > 0 else 1e-9) * 0.5
        radius = max(radius, 1e-9)
        # Per calibration ROW (over the REAL/deduped candidates): count the
        # in-radius neighbours and their median distance.
        counts = np.zeros(m, dtype=np.float64)
        dmeds = np.full(m, radius, dtype=np.float64)
        for j, (cand, d) in enumerate(real):
            if cand.size == 0:
                continue
            in_r = d <= radius
            if not in_r.any():
                continue
            counts[j] = float(in_r.sum())
            dmeds[j] = float(np.median(d[in_r]))
        self._radius = radius
        self._calib_med = max(float(np.median(dmeds)), 1e-12)
        # Baseline in-radius count: prefer the median over calibration rows;
        # if it is zero (majority of calibration rows had no in-radius
        # neighbour), fall back to the mean; if that is also zero, there is
        # nothing to normalise against — leave it at 0 (callers guard).
        self._median_s_in_r = float(np.median(counts))
        if self._median_s_in_r <= 0.0:
            self._median_s_in_r = float(np.mean(counts))
        self._median_s_in_r = max(self._median_s_in_r, 0.0)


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
        if c.size == 0:
            return c, dd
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
        if self._k_calibrated is None:
            raise RuntimeError("fit() must be called before scoring.")
        # The calibrated fetch count (see _calibrate_pooled / _k_for): the
        # SAME k used to calibrate the radius and the baselines.
        k_fetch = self._k_calibrated
        k_max = k_fetch
        self._last_k_fetch = k_fetch
        s_in_r = np.zeros(M, dtype=np.float64)
        med_dist = np.full(M, radius)  # median squared-L2 dist of in-radius
        # genuine neighbours (kNN-distance score); rows with no genuine
        # neighbour keep the radius itself (max in-radius distance).
        resolved = np.zeros(M, dtype=bool)
        best = {}  # row -> (cand, d): last successful Chroma candidates for
        # rows awaiting a larger-k re-query (top-k truncated inside radius)
        dall = {}  # row -> full genuine d_knn array of its LAST fetch (debug)
        cur_k = k_fetch
        while True:
            todo = np.where(~resolved)[0]
            if todo.size == 0:
                break
            k_cur = min(cur_k, k_max)
            self._last_k_used = k_cur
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
                if d.size > 0:
                    dall[i] = d  # keeps the LAST (largest-k) fetch per row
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
        if dall:
            self._last_d_all = np.concatenate(list(dall.values()))
        else:
            self._last_d_all = np.zeros(0, dtype=np.float64)
        return s_in_r, med_dist  # combined into the score in fit()

    # ------------------------------------------------------------------ #
    def _score_all_windows(self, Z, gidx):
        """Combine the calibrated model and the vector DB into a per-window
        score (higher = more anomalous) for the whole window set.

        Parameters
        ----------
        Z : array, shape (M, W) or (M, d*W)
            Raw windows to score (the very rows ingested at fit time).
        gidx : array-like of int
            GLOBAL window start positions of the rows of Z (the ingestion
            IDs; used for same-series overlap filtering).

        Returns
        -------
        win_score : array, shape (M,)
        """
        if self._db is None or self._radius is None:
            raise RuntimeError("fit() must be called before scoring.")
        s_in_r, med_dist = self._score_windows(Z, self._radius, gidx)
        self._last_s_in_r = s_in_r
        self._last_med_dist = med_dist
        avg = self._median_s_in_r
        if avg < 1e-12:
            dens_score = np.ones_like(s_in_r)
        else:
            dens_score = np.maximum(1.0 - s_in_r / avg, 0.0)
        dens_score = np.where(np.isfinite(dens_score), dens_score, 1.0)
        # kNN-distance score: relative median-distance inflation, clipped to [0, 1].
        dist_score = np.clip(med_dist / self._calib_med - 1.0, 0.0, 1.0)
        dist_score = np.where(np.isfinite(dist_score), dist_score, 1.0)
        parts = [p for p, on in ((dens_score, self.use_density),
                                 (dist_score, self.use_knn_distance)) if on]
        win_score = np.mean(parts, axis=0)
        # Optional undecision-range blending: windows whose (normalized) RAFA
        # score falls within [start, end] are re-scored with the Spectral
        # Residual (``SR`` from SR.py) of the window's raw values.
        if self.undecision_range is not None:
            win_score = self._blend_undecision_windows(Z, win_score)
        return win_score

    @staticmethod
    def _sr_window_score(w):
        """Scalar Spectral-Residual anomaly score for one window.

        Applies ``SR`` (spectral residual, ``SR.py``) to the window's raw
        values and returns the mean of the time-domain residual signal
        (higher = more anomalous). Falls back to 0.0 if the transform is
        undefined for this window length.
        """
        w = np.asarray(w, dtype=np.float64).ravel()
        if w.size < 2:
            return 0.0
        try:
            sr = np.asarray(SR(w, window_size=100), dtype=np.float64)
        except Exception:
            return 0.0
        sr = sr[np.isfinite(sr)]
        return float(sr.mean()) if sr.size else 0.0

    def _blend_undecision_windows(self, Z, win_score):
        """Re-score "undecided" windows with the Spectral-Residual score.

        ``self.undecision_range`` = [start, end]. A window is "undecided" if
        its (min-max normalized) RAFA window score lies within [start, end].
        For those windows the score is replaced by the Spectral Residual
        (``SR`` from ``SR.py``) of the window's raw values. Both the RAFA and
        SR scores are returned on a common [0, 1] scale (min-max normalized
        over all windows), so the output remains threshold-free for the
        benchmark metrics.

        Parameters
        ----------
        Z : array, shape (M, W) or (M, d*W)
            Raw windows (the very rows ingested at fit time).
        win_score : array, shape (M,)
            The RAFA window score computed in :meth:`_score_all_windows`.

        Returns
        -------
        array, shape (M,)
        """
        start, end = self.undecision_range
        Z = np.asarray(Z, dtype=np.float64)
        win_score = np.asarray(win_score, dtype=np.float64).ravel()
        M = win_score.shape[0]

        # Per-window Spectral-Residual score (per channel, averaged).
        sc = np.empty(M, dtype=np.float64)
        for i in range(M):
            row = Z[i]
            if row.ndim > 1:  # (W, d) -> per-channel SR, then average
                sc[i] = float(np.mean([self._sr_window_score(row[:, c])
                                       for c in range(row.shape[1])]))
            else:
                sc[i] = self._sr_window_score(row)

        eps = 1e-12
        smin, smax = float(win_score.min()), float(win_score.max())
        base_norm = (win_score - smin) / (smax - smin + eps)
        cmin, cmax = float(sc.min()), float(sc.max())
        sc_norm = (sc - cmin) / (cmax - cmin + eps)
        undecided = (base_norm >= start) & (base_norm <= end)
        return np.where(undecided, sc_norm, base_norm)

    # ------------------------------------------------------------------ #
    def fit(self, X):
        """Score the series and cache the result in ``decision_scores_``.

        If ``chunk_size`` is a positive int, the series is split into
        consecutive chunks of at most ``chunk_size`` samples and each chunk
        is scored independently by :meth:`fit_chunk`; the per-chunk
        timelines are concatenated into the final score. Otherwise the
        whole series is scored in a single :meth:`fit_chunk` call.

        Parameters
        ----------
        X : array-like, shape (n,) or (n, d)
            The series to be scored — univariate (n,) or multivariate (n, d).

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
        if self.chunk_size is None:
            self.decision_scores_ = self.fit_chunk(X)
        else:
            cs = int(self.chunk_size)
            if cs < 1:
                raise ValueError(f"chunk_size must be a positive int or None, got {self.chunk_size}")
            self.decision_scores_ = np.concatenate(
                [self.fit_chunk(X[i:i + cs]) for i in range(0, n, cs)])
        return self

    def fit_chunk(self, X):
        """Build the self-reference index, calibrate, and score one chunk.

        Flow: window the chunk -> ingest all windows into ONE Chroma DB ->
        calibrate k, radius and baselines BY QUERYING THAT DB (<= 1000
        sampled rows, same genuine-neighbour filter as inference) -> score
        every window against the collection with the calibrated k.

        Parameters
        ----------
        X : array-like, shape (n,) or (n, d)
            The chunk to be scored.

        Returns
        -------
        timeline : ndarray, shape (n,)
            The per-sample anomaly timeline for this chunk (does NOT touch
            ``decision_scores_`` — :meth:`fit` assembles the final one).
        """
        X = np.asarray(X, dtype=np.float64)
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
        # ---- 1) window the chunk (one matrix) --------------------------- #
        Z, idx = self._make_windows(X)
        gidx = np.asarray(idx)  # window start positions within this chunk
        # ---- 2) ingest ALL window rows into ONE vector DB --------------- #
        self.ingest_series(Z, gidx)
        # ---- 3) calibrate (k + radius + baselines) via the vector DB ---- #
        # (n < 2W already raised above, so calibration always has at least
        # one genuine (W-separated) neighbour pair to work with.)
        self._calibrate_pooled(Z, gidx)
        # ---- 4) score every window against the collection --------------- #
        try:
            win_score = self._score_all_windows(Z, gidx)
        finally:
            self.close()  # release the DB regardless of scoring outcome
        # ---- 5) optional debug row -------------------------------------- #
        if self.debug_csv:
            import csv, os as _os
            s = getattr(self, '_last_s_in_r', None)
            fin = np.isfinite(s) if s is not None else None
            d_all = np.asarray(getattr(self, '_last_d_all', None),
                               dtype=np.float64)
            if d_all.size:
                d_all = d_all[np.isfinite(d_all)]
            new = not _os.path.exists(self.debug_csv)
            with open(self.debug_csv, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['series', 'n_samples', 'n_windows',
                                'k_inference', 'k_inference_used',
                                'radius_percentile', 'radius',
                                'median_s_in_r', 's_in_r_min', 's_in_r_max',
                                'd_knn_min', 'd_knn_max', 'd_knn_mean',
                                'median_dist'])
                w.writerow([self.debug_label, int(n), int(Z.shape[0]),
                            int(self._last_k_fetch),
                            int(self._last_k_used or 0),
                            self.radius_percentile,
                            float(self._radius),
                            float(np.median(s[fin])) if fin is not None and fin.any() else '',
                            float(s[fin].min()) if fin is not None and fin.any() else '',
                            float(s[fin].max()) if fin is not None and fin.any() else '',
                            float(d_all.min()) if d_all.size else '',
                            float(d_all.max()) if d_all.size else '',
                            float(d_all.mean()) if d_all.size else '',
                            self._fmt_med_dist()])
        return self._fold_timeline(n, gidx, win_score)

    def _fmt_med_dist(self):
        """Median per-window median-distance for the last series (debug)."""
        d = getattr(self, '_last_med_dist', None)
        if d is None:
            return ''
        d = np.asarray(d)
        d = d[np.isfinite(d)]
        return float(np.median(d)) if d.size else ''

    def ingest_series(self, Z, gidx):
        """Create a fresh vector DB for this run and ingest the windows.

        Creates a unique temporary folder, assigns it as the run id,
        opens the vector DB, sets the collection (named after the run id)
        and ingests ALL window rows, keyed by their GLOBAL window start
        positions so candidate IDs can be compared against time gaps.

        Parameters
        ----------
        Z : array-like, shape (M, dim)
            Raw windows to ingest.
        gidx : array-like of int, shape (M,)
            GLOBAL window start positions used as the ingestion IDs.
        """
        gidx = np.asarray(gidx)
        self._db_dir = tempfile.mkdtemp(prefix="rafa_")
        self._run_id = os.path.basename(self._db_dir)
        self._db = VectorDB(path=self._db_dir)
        # Chroma rejects names with trailing non-alphanumerics (mkdtemp
        # produces e.g. "rafa_bho89x1_"); strip trailing underscores.
        self._db.set_collection(name=self._run_id.rstrip("_"))
        self._db.ingest(Z, ids=[str(int(g)) for g in gidx])

    def _fold_timeline(self, n, gidx, win_score):
        """Fold per-window scores back onto the series timeline.

        Each window's score is placed at its CENTER (start + W//2); the
        remaining timesteps are filled by linear interpolation, and the
        two ends of the series are constant-padded with the first/last
        center score. Colliding centers are merged with the MAX score.

        Parameters
        ----------
        n : int
            Length of the original series.
        gidx : array-like of int, shape (M,)
            Window start indices (global positions).
        win_score : array-like of float, shape (M,)
            Anomaly score of each window (higher = more anomalous).

        Returns
        -------
        np.ndarray of shape (n,)
            Anomaly score of every timestep in the series.
        """
        gidx = np.asarray(gidx, dtype=np.int64)
        win_score = np.asarray(win_score, dtype=np.float64)
        centers = np.clip(gidx + self.slidingWindow // 2, 0, n - 1)
        unique_c, inv = np.unique(centers, return_inverse=True)
        merged = np.zeros(unique_c.size, dtype=np.float64)
        np.maximum.at(merged, inv, win_score)
        return np.interp(np.arange(n), unique_c, merged)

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
        self._run_id = None
        if self._db_dir is not None:
            try:
                shutil.rmtree(self._db_dir, ignore_errors=True)
            finally:
                self._db_dir = None

