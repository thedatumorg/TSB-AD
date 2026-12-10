"""RAFA — Retrieval-Augmented Forward Anomaly (zero-shot TSB-AD port).

Ported from the EEG repo's ``RafaModel`` (Chroma-based retrieval) into the
TSB-AD ``BaseDetector`` interface.

Responsibility split (matches the EEG design)
---------------------------------------------
* ``fit(X)``            -> build the **main** vector collection only: ingest the
                           sliding windows of the training series with their
                           per-window ``norm_mean`` / ``norm_std`` and a stored
                           ``anomaly_score`` (the ground-truth labels of the
                           window's timesteps, as EEG ingestion stores them).
                           No inference happens here; the database
                           is left on disk for later inference passes.
* ``decision_function`` -> the **inference** pass (called separately, after
                           ``fit``): for every window retrieve
                           from the main collection, combine the
                           retrieved-distance, retrieved-anomaly-score and
                           self-updating auxiliar-collection terms, and pad the
                           per-window scores back to per-timestep resolution.
* ``close``             -> delete the main and auxiliar collections.

Usage (mirrors the EEG ingest/infer split)::

    clf = RAFA(...)
    clf.fit(train_windows)           # build the database (no scoring)
    score = clf.decision_function(x) # score any series against that database
    clf.close()                      # delete the databases

The TSB-AD wrapper calls ``fit`` then ``decision_function`` and reads
``decision_scores_``; ``close`` tears the databases down.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile

import numpy as np
import pandas as pd

from .base import BaseDetector
from .feature import Window
from .vector_db import VectorDB


class RAFA(BaseDetector):
    """Retrieval-Augmented Forward Anomaly detector (zero-shot, TSB-AD).

    Parameters
    ----------
    slidingWindow : int
        Length of each sliding window.
    n_neighbors : int
        Number of nearest neighbours (k) retrieved per window.
    max_distance : float
        In-bounds threshold for the ``retrieved_distance`` mask.
    n_jobs : int
        HP-list compatibility; not used.
    database_max_distance : float
        Kept for HP-list compatibility; no longer gates auxiliar ingestion
        (the aux DB is semi-supervised and ingests every incoming window).
    max_size_collection : int
        Auxiliar collection size cap; a random entry is evicted when full.
    k_auxiliar_db : int
        Kept for HP-list compatibility; superseded by ``min_k``.
    min_k : int
        Retrieval count for the auxiliar cluster test; the aux term stays
        inactive until the collection holds at least this many windows.
    max_anomaly_cluster : int
        Decision boundary of the cluster test: more than this many of the
        ``min_k`` retrieved windows within ``anomaly_cluster_radius`` =>
        normal cluster, otherwise anomaly. Also the 0.5 anchor of the
        score curve.
    anomaly_cluster_radius : float
        Max per-window L_inf distance for a retrieved window to count as
        "within the cluster".
    contamination : float
        Prior estimate of anomaly proportion for ``labels_`` / ``threshold_``.
    """

    @property
    def _default_ingest_db(self):
        return os.path.join(os.path.dirname(__file__), "..", "..",
                            "benchmark_exp", "eval", "db", "RAFA_UCR_main")

    def __init__(self, slidingWindow=100, n_neighbors=5, max_distance=1.0,
                 n_jobs=1, database_max_distance=1.5, max_size_collection=1_000_000,
                 k_auxiliar_db=1, contamination=0.1,
                 min_k=100, max_anomaly_cluster=5, anomaly_cluster_radius=0.01,
                 ingest_dir=None, ingest_db=None,
                 max_windows=1_000_000, min_anomaly_rate=0.05, seed=2024,
                 force_rebuild=False, coverage_radius=0.01,
                  window_target=None, window_sizes=None,
                  max_iterations_per_loop=100000,
                  use_distance_score=True, use_anomaly_score=False,
                  use_aux_score=False):
        """Zero-shot UCR mode: when ``ingest_dir`` is given, the UCR corpus is
        ingested into a **persistent** main collection *at construction time*
        (never via ``fit``).  ``fit`` is not used at all in that flow; only
        ``decision_function`` (inference) is called afterwards.

        The persistent UCR collection is built **once** and then reused by
        every later experiment.  Pass ``force_rebuild=True`` to wipe and
        re-ingest it from scratch.
        """
        super().__init__(contamination=contamination)
        self.slidingWindow = slidingWindow
        self.n_neighbors = n_neighbors
        self.max_distance = max_distance
        self.n_jobs = n_jobs
        self.database_max_distance = database_max_distance
        self.max_size_collection = max_size_collection
        self.k_auxiliar_db = k_auxiliar_db
        self.min_k = int(min_k)
        self.max_anomaly_cluster = int(max_anomaly_cluster)
        self.anomaly_cluster_radius = float(anomaly_cluster_radius)
        if not (0 < self.max_anomaly_cluster < self.min_k):
            raise ValueError(
                "require 0 < max_anomaly_cluster < min_k, got "
                f"{self.max_anomaly_cluster} and {self.min_k}"
            )
        self.max_windows = int(max_windows)
        self.seed = int(seed)
        self.force_rebuild = bool(force_rebuild)
        self.coverage_radius = float(coverage_radius)
        self.window_target = int(window_target) if window_target is not None else int(self.slidingWindow)
        if window_sizes is None:
            self.window_sizes = [self.window_target]
        else:
            self.window_sizes = [int(t) for t in window_sizes]
        self.max_iterations_per_loop = int(max_iterations_per_loop)
        self.use_distance_score = bool(use_distance_score)
        self.use_anomaly_score = bool(use_anomaly_score)
        self.use_aux_score = bool(use_aux_score)
        self._closed = False
        self._main_db = None
        self._aux_db = None
        self._main_persistent = False
        self._run_id = None
        self._tmpdir = None
        self._aux_dir = None
        self._main_path = None
        if ingest_dir is not None:
            self._init_ingest(ingest_dir, ingest_db)

    def _window_is_normal(self, label_row):
        """Filter hook: True if window is normal. Change here to alter criterion."""
        return not np.any(np.asarray(label_row) > 0)

    def get_random_sample_ucr(self, dataset_dir, ucr_files):
        """Infinite generator of random augmented windows from the UCR corpus.

        Every window is captured at a random size from ``self.window_sizes``
        (a center index is picked once per draw) and then up/down-sampled to
        ``self.window_target`` — that resampling is the augmentation.

        All usable files are loaded into RAM once (``self._x``,
        ``self._labels``, ``self._fnames``); :meth:`reset_generator` frees them.

        Only anomaly-free windows are produced: the generator checks the
        biggest capture window (widest range) and discards the draw if it
        contains any anomaly (all smaller windows are subsets of that range,
        so they are clean too).

        Yields per ``next()``: ``wins`` — a list of windows (one per capture
        size, each resampled to length ``window_target``). No labels.
        """
        target = int(self.window_target)
        # Ordered biggest-first, no duplicates: checking the biggest window's
        # range for anomalies is enough (all smaller ones are subsets of it).
        capture = sorted({int(t) for t in self.window_sizes}, reverse=True)
        max_w = capture[0]
        half = max_w // 2

        # Load every usable file into RAM once.
        self._x, self._labels, self._fnames = [], [], []
        for fname in ucr_files:
            try:
                df = pd.read_csv(os.path.join(dataset_dir, fname)).dropna()
                x = df.iloc[:, 0].values.astype(float).ravel()
                lab = df.iloc[:, 1].values.astype(np.uint8).ravel()
            except Exception:
                continue
            if len(x) >= max_w and len(lab) >= max_w:
                self._x.append(x); self._labels.append(lab); self._fnames.append(fname)
        if not self._x:
            raise RuntimeError(f"No usable UCR files under {dataset_dir}")

        self._seen = set()
        n = len(self._x)
        rng = np.random.default_rng(self.seed)

        while True:
            x = None
            for _ in range(self.max_iterations_per_loop):
                fi = int(rng.integers(0, n))
                lo = half
                hi = len(self._x[fi]) - half
                center = int(rng.integers(lo, hi + 1))
                key = (self._fnames[fi], center)
                if key in self._seen:
                    continue
                self._seen.add(key)
                lab = self._labels[fi]
                # Filter here: the biggest window spans the widest range; if it
                # is clean, every smaller window (a subset of that range) is too.
                if not self._window_is_normal(lab[center - half:center + half + 1]):
                    continue
                x = self._x[fi]
                break
            if x is None:
                continue  # corpus exhausted for this size; keep re-rolling
            wins = []
            for W in capture:
                h = W // 2
                s = max(0, center - h)
                e = min(len(x), center + h)
                raw = x[s:e]
                if len(raw) == 1:
                    tgt = np.full(target, float(raw[0]))
                else:
                    x_new = np.linspace(0, len(raw) - 1, target)
                    tgt = np.interp(x_new, np.arange(len(raw), dtype=float), raw)
                wins.append(tgt)
            yield wins

    def reset_generator(self):
        """Free all in-RAM corpus state held by :meth:`get_random_sample_ucr`."""
        for attr in ("_x", "_labels", "_fnames", "_seen"):
            if hasattr(self, attr):
                delattr(self, attr)

    def _ingest_main(self, main_db, dataset_dir, ucr_files):
        """Ingest anomaly-free UCR windows in a while loop until max_windows.

        Each iteration: pull one (already anomaly-free) window from
        get_random_sample_ucr, dedup (dist/sqrt(W) < cr), then ingest.
        """
        max_samples = self.max_windows
        cr = self.coverage_radius
        n_kept = 0
        n_checked = 0
        consec_skip = 0
        max_consec_skip = 5000  # liveness guard: corpus saturated when no new window survives
        gen = self.get_random_sample_ucr(dataset_dir, ucr_files)
        while n_kept < max_samples and consec_skip < max_consec_skip:
            aug_list = next(gen)  # generator already yields anomaly-free windows
            n_checked += 1
            # Dedup per window: ingest each window that is far enough from
            # the existing pool; skip only the close ones.
            kept_here = 0
            for w in aug_list:
                w = np.asarray(w, dtype=float)
                if n_kept + kept_here > 0:
                    q = main_db.queryTimeseries(w, k=1)
                    dist = float(np.sqrt(max(q["scores"][0], 0.0)))
                    if dist / math.sqrt(len(w)) < cr:
                        continue
                main_db.ingestTimeseries(
                    w, {"norm_mean": float(w.mean()), "norm_std": float(w.std())}
                )
                kept_here += 1
            if kept_here == 0:
                consec_skip += 1
                continue
            n_kept += kept_here
            consec_skip = 0
            if n_checked % 500 == 0:
                print(f"[RAFA] Ingested {n_kept}/{max_samples} (checked {n_checked})", flush=True)
        if n_kept < max_samples and consec_skip >= max_consec_skip:
            print(f"[RAFA] Stopped early: {consec_skip} consecutive skips "
                  f"(corpus saturated); kept {n_kept}/{max_samples}", flush=True)
        print(f"[RAFA] Done: {n_kept}/{max_samples} ingested, {n_checked} total sampled", flush=True)

    def fit(self, X=None, y=None):
        """No-op: RAFA ingests (normal-only) windows at construction time.

        Kept only to satisfy the ``BaseDetector`` abstract contract. In the
        zero-shot flow this is never called — see ``__init__``/``_init_ingest``.
        """
        return self

    def decision_function(self, X=None):
        """Inference: score windows against the main collection with the
        auxiliar self-updating term, then pad to per-timestep resolution.

        Parameters
        ----------
        X : array-like, optional
            Query series.  When ``None`` (default) the windows stored by
            :meth:`fit` are scored — the zero-shot self-scoring pass.  When a
            new series is given it is windowed and scored against the
            ingested database.

        Returns a per-timestep score array (also stored in
        ``decision_scores_``).  The databases are *not* deleted here; call
        :meth:`close` for that.
        """
        if self._main_db is None or self._closed:
            raise RuntimeError("RAFA.decision_function: no database built — construct RAFA with ingest_dir")

        if X is None:
            raise RuntimeError(
                "RAFA.decision_function(X=None): pass the series to score as X"
            )
        X = np.asarray(X, dtype=float).ravel()
        # Query width must match the ingested vector dimension.
        W = int(self.window_target)
        n = X.shape[0]
        if n < W:
            W = max(2, min(W, n - 1))
        windows = np.asarray(Window(window=W).convert(X), dtype=float)

        if self.use_aux_score:
            aux_db = self._aux_db if self._aux_db is not None else self._open_aux()
        else:
            aux_db = None
        # Query windows are scored against the ingested normal pool.  No
        # self-exclusion is needed: in zero-shot inference the test windows are
        # never present in the main DB (ingest = UCR corpus only), so there is
        # nothing to exclude.
        window_scores = self._infer_pass(windows, self._main_db, aux_db)

        # Per-window anomaly = mean distance across the window (raw, unbounded,
        # flat-scaled). Remap through a saturating sigmoid curve anchored at
        #   d = 0 -> 0.0   (perfect match  -> normal)
        #   d = 1 -> 0.5
        #   d -> inf -> 1.0 (far from normal pool -> anomaly)
        # d/(d+1) is the sigmoid-shaped curve satisfying both anchors (a plain
        # logistic is 0.5 at d=0 and cannot hit 0->0). Compresses the wide raw
        # distance range into (0,1) so rank ordering is less dominated by a few
        # extreme windows.
        win_mean = window_scores.mean(axis=1)
        win_mean = win_mean / (win_mean + 1.0)

        self.decision_scores_ = self._pad_to_full(win_mean, n, W)
        return self.decision_scores_

    def _open_aux(self):
        if self._aux_db is None:
            self._aux_dir = tempfile.mkdtemp(prefix="rafa_aux_")
            self._aux_db = VectorDB(path=self._aux_dir)
            self._aux_db.setCollection("RAFA", "aux")
        return self._aux_db

    # ------------------------------------------------------------------ #
    # Zero-shot UCR ingestion (happens at construction, NEVER via fit())  #
    # ------------------------------------------------------------------ #
    def _init_ingest(self, ingest_dir, ingest_db=None):
        """Ingest the UCR corpus into a **persistent** main collection.

        Called from ``__init__`` when ``ingest_dir`` is given.  If a ready
        marker exists at ``ingest_db``, re-attach to the existing persistent
        DB; otherwise build the UCR pool of windows and ingest it once.
        ``fit`` is NOT used in this flow — only ``decision_function``.
        """
        import glob
        import json

        self._main_path = os.path.abspath(ingest_db or self._default_ingest_db)
        os.makedirs(self._main_path, exist_ok=True)
        self._tmpdir = None          # persistent: close() must not rmtree
        self._run_id = "ucr"
        self._main_persistent = True # close() must not delete the shared main DB
        self._main_db = VectorDB(path=self._main_path)
        self._main_db.setCollection("RAFA", "main_ucr")

        ready = os.path.join(self._main_path, "RAFA_ucr_ready.json")
        if os.path.exists(ready):
            if not self.force_rebuild:
                return  # persistent DB already built and ready — reuse it
            # force_rebuild: close the live client FIRST (its sqlite handle
            # must be released and the path-keyed Chroma cache evicted before
            # the file is removed — otherwise every subsequent write lands on
            # a dead fd → "readonly database"), then wipe the whole DB dir
            # and re-ingest from scratch.
            main_db = self._main_db
            self.close()
            if main_db is not None:
                main_db.close()
            shutil.rmtree(self._main_path, ignore_errors=True)
            os.makedirs(self._main_path, exist_ok=True)
            self._main_db = VectorDB(path=self._main_path)
            self._main_db.setCollection("RAFA", "main_ucr")

        ucr_files = sorted(
            os.path.basename(p) for p in glob.glob(os.path.join(ingest_dir, "*UCR*.csv"))
        )
        if not ucr_files:
            raise RuntimeError(f"No UCR files found under {ingest_dir}")

        self._ingest_main(self._main_db, ingest_dir, ucr_files)
        self.reset_generator()
        self._closed = False

        with open(ready, "w") as fh:
            json.dump({"n_windows": self.max_windows, "slidingWindow": self.slidingWindow,
                       "window_target": self.window_target, "window_sizes": self.window_sizes}, fh)

    def close(self):
        """Clean up the databases. Idempotent.

        The main collection is only deleted when it is a *per-run* (non
        persistent) database. The persistent UCR main DB (built at
        construction for zero-shot) is shared across calls and must survive.
        """
        if self._closed:
            return
        run_id = self._run_id
        tmpdir = self._tmpdir
        persistent_main = self._main_persistent
        try:
            if self._main_db is not None and not persistent_main:
                self._main_db.deleteCollection("RAFA", f"main_{run_id}")
            if self._aux_db is not None:
                self._aux_db.deleteCollection("RAFA", "aux")
        finally:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
            if self._aux_dir is not None:
                shutil.rmtree(self._aux_dir, ignore_errors=True)
            self._main_db = None
            self._aux_db = None
            self._tmpdir = None
            self._aux_dir = None
            self._run_id = None
            self._main_persistent = False
            self._closed = True

    def _infer_pass(self, windows, main_db, aux_db):
        """Full inference scoring (M x W): distance + anomaly + auxiliar terms.

        Low-scoring windows are ingested back into ``aux_db`` (self-updating),
        exactly as in the EEG ``infer`` loop.
        """
        M, W = windows.shape
        scores = np.zeros((M, W), dtype=float)
        aux_count = 0

        # Window by window: normalize *this* window, retrieve *this* window's
        # nearest neighbours from the main DB, score from them — never a
        # batch-wide query/normalization.
        for i in range(M):
            ts = self._zscore(windows[i])
            q = main_db.queryTimeseries(ts, k=self.n_neighbors)
            retrieved = self._as_2d(q["retrieved"])
            q_meta, q_scores = q["metadata"], np.asarray(q["scores"], float)

            mask = (q_scores < self.max_distance * W).astype(float)
            count = float(mask.sum())
            queried = (retrieved * mask[:, None]).sum(axis=0) / count if count > 0 else retrieved[0]

            terms = []
            if self.use_distance_score:
                terms.append(np.abs(ts - queried))
            if self.use_anomaly_score:
                ras = self._retrieved_anomaly_score(q_meta, q_scores, W)
                if ras is not None:
                    terms.append(ras)
            if self.use_aux_score:
                aux = self._aux_cluster_score(ts, aux_db, aux_count)
                if aux is not None:
                    terms.append(aux)
            if not terms:
                terms.append(np.zeros(W))

            combined = np.mean(np.stack(terms, axis=0), axis=0)
            combined = np.maximum(combined, 0.0)  # ReLU
            scores[i] = combined

            if self.use_aux_score:
                if aux_count >= self.max_size_collection:
                    aux_db.deleteRandomEntry(1)
                    aux_count -= 1
                # Semi-supervised: ingest every incoming window (no normality
                # decision); the cluster test decides anomaly at query time.
                aux_db.ingestTimeseries(ts, {"collection": "aux"})
                aux_count += 1

        return scores

    @staticmethod
    def _as_2d(arr):
        a = np.asarray(arr, dtype=float)
        return a[None, :] if a.ndim == 1 else a

    @staticmethod
    def _zscore(arr):
        arr = np.asarray(arr, dtype=float)
        return (arr - arr.mean()) / (arr.std() + 1e-6)

    def _pad_to_full(self, window_scores, n_samples, W=None):
        """Pad window scores (M,) back to a per-timestep vector (n_samples,)."""
        W = int(W if W is not None else self.slidingWindow)
        head = math.ceil((W - 1) / 2)
        tail = (W - 1) // 2
        out = np.array(
            [window_scores[0]] * head + list(window_scores) + [window_scores[-1]] * tail
        )
        return out[:n_samples]

    def _retrieved_anomaly_score(self, metadata, q_scores, length):
        """Proximity-weighted anomaly score from neighbour metadata."""
        rows = []
        for meta, qs in zip(metadata, q_scores):
            arr = self._parse_scores((meta or {}).get("anomaly_score"), length)
            if arr is None:
                continue
            denom = max(float(qs) / length, 1.0 / self.n_neighbors)
            rows.append(arr / denom)
        if not rows:
            return None
        return np.mean(np.stack(rows, axis=0), axis=0)

    def _aux_cluster_score(self, ts, aux_db, aux_count):
        """Semi-supervised cluster score from the auxiliar database.

        Once the aux DB holds at least ``min_k`` windows, retrieve the
        ``min_k`` nearest and count how many lie within
        ``anomaly_cluster_radius`` (``n_in``):

        * ``n_in > max_anomaly_cluster`` -> dense (normal) cluster
        * otherwise                      -> sparse cluster (anomaly)

        The score is a smooth 0..1 sigmoid anchored at
            n_in = max_anomaly_cluster -> 0.5
            n_in large                -> 0.0 (dense / normal)
            n_in = 0                  -> ~1.0 (sparse / anomaly)
        i.e. ``score = 1 / (1 + exp(n_in - max_anomaly_cluster))``.
        """
        if aux_count < self.min_k:
            return None
        q = aux_db.queryTimeseries(ts, k=self.min_k)
        scores = np.asarray(q["scores"], dtype=float)
        dist = np.sqrt(np.maximum(scores, 0.0))
        r = self.anomaly_cluster_radius * math.sqrt(len(ts))
        n_in = int((dist <= r).sum())
        n_in = min(n_in, self.min_k)
        score = 1.0 / (1.0 + math.exp(n_in - self.max_anomaly_cluster))
        return np.full(len(ts), float(np.clip(score, 0.0, 1.0)), dtype=float)

    @staticmethod
    def _parse_scores(field, length):
        if field is None:
            return None
        parts = str(field).split(",")
        if len(parts) == 1:
            try:
                return np.full(length, float(parts[0]), dtype=np.float64)
            except ValueError:
                return None
        if len(parts) != length:
            return None
        try:
            return np.asarray([float(p) for p in parts], dtype=np.float64)
        except ValueError:
            return None
