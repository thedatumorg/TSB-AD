"""RAFA — Retrieval-Augmented Forward Anomaly (zero-shot TSB-AD port).

Ported from the EEG repo's ``RafaModel`` (Chroma-based retrieval) into the
TSB-AD ``BaseDetector`` interface.

Responsibility split (matches the EEG design)
---------------------------------------------
* ``fit(X)``            -> build the **main** vector collection only: ingest the
                           sliding windows of the training series with their
                           per-window ``norm_mean`` / ``norm_std`` and a stored
                           ``anomaly_score`` (a distance-only self-score, in the
                           role of the reference labels EEG ingestion stores
                           offline).  No inference happens here; the database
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
import uuid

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
        Auxiliar ingestion threshold and in-bounds threshold for its term.
    max_size_collection : int
        Auxiliar collection size cap; a random entry is evicted when full.
    k_auxiliar_db : int
        Number of auxiliar neighbours to retrieve.
    contamination : float
        Prior estimate of anomaly proportion for ``labels_`` / ``threshold_``.
    """

    _shared_main_db = {}

    @property
    def _default_ingest_db(self):
        return os.path.join(os.path.dirname(__file__), "..", "..",
                            "benchmark_exp", "eval", "db", "RAFA_UCR_main")

    def __init__(self, slidingWindow=100, n_neighbors=5, max_distance=1.0,
                 n_jobs=1, database_max_distance=1.5, max_size_collection=1_000_000,
                 k_auxiliar_db=1, contamination=0.1,
                 ingest_dir=None, ingest_db=None,
                 max_windows=10_000, per_file_cap=200, seed=2024,
                 force_rebuild=False):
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
        self.max_windows = int(max_windows)
        self.per_file_cap = int(per_file_cap)
        self.seed = int(seed)
        self.force_rebuild = bool(force_rebuild)
        self._aux_count = 0
        self._closed = False
        self._main_db = None
        self._aux_db = None
        self._main_persistent = False
        self._run_id = None
        self._tmpdir = None
        self._aux_dir = None
        self._main_path = None
        self._n_samples = None
        if ingest_dir is not None:
            self._init_ingest(ingest_dir, ingest_db)

    def fit(self, X, y=None):
        """Build the main collection from ``X`` (training). Ingestion only.

        This method only *ingests* the training windows into the main
        collection (windows + ``norm_mean`` / ``norm_std`` / ``anomaly_score``)
        and leaves the database on disk.  Scoring is a separate call to
        :meth:`decision_function`, mirroring the EEG split between ingestion
        and ``infer``.  Call :meth:`close` when done to delete the databases.
        """
        self.close()  # drop any previous databases before starting fresh
        self._closed = False
        self._main_persistent = False
        X = np.asarray(X, dtype=float).ravel()
        self._n_samples = X.shape[0]
        W = int(self.slidingWindow)
        self._windows = np.asarray(Window(window=W).convert(X), dtype=float)

        tmpdir = tempfile.mkdtemp(prefix="rafa_")
        run_id = str(uuid.uuid4())[:8]
        self._tmpdir = tmpdir
        self._run_id = run_id
        self._main_db = VectorDB(path=tmpdir)
        self._main_db.setCollection("RAFA", f"main_{run_id}")

        # ---- ingest training windows (the only fit-time work) --------------
        # One pass: each window is ingested once, with its full metadata
        # (norm_mean / norm_std / anomaly_score) attached at ingest time.
        self._main_ids = self._ingest_main(self._main_db, self._windows)
        return self

    def _ingest_main(self, main_db, windows):
        """Ingest ``windows`` (M x W) into ``main_db`` in a **single** pass.

        Iterate window by window: each window is ingested exactly once, with
        its full metadata (``norm_mean`` / ``norm_std`` / ``anomaly_score``)
        attached at ingest time.  ``anomaly_score`` is computed *online* — the
        distance of the window to the collection as it stands before the
        window is added (its nearest previously-ingested windows) — so no
        second pass or ``updateEntries`` round-trip is needed.
        """
        M, W = windows.shape
        ids = []
        for i in range(M):
            w = windows[i]
            meta = {
                "norm_mean": float(w.mean()),
                "norm_std": float(w.std()),
            }
            if i > 0:
                q = main_db.queryTimeseries(w, k=self.n_neighbors)
                retrieved = self._as_2d(q["retrieved"])
                q_scores = np.asarray(q["scores"], float)
                mask = (q_scores < self.max_distance * W).astype(float)
                count = float(mask.sum())
                queried = (
                    (retrieved * mask[:, None]).sum(axis=0) / count
                    if count > 0 else retrieved[0]
                )
                score = np.maximum(np.abs(self._zscore(w) - queried), 0.0)
                meta["anomaly_score"] = ",".join(map(str, score))
            else:
                meta["anomaly_score"] = "0"
            ids.append(main_db.ingestTimeseries(w, meta))
        return ids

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
            raise RuntimeError("RAFA.decision_function: no database built — call fit() first")

        if X is None:
            windows = self._windows
            n_samples = self._n_samples
        else:
            X = np.asarray(X, dtype=float).ravel()
            windows = np.asarray(Window(window=int(self.slidingWindow)).convert(X), dtype=float)
            n_samples = X.shape[0]

        aux_db = self._aux_db if self._aux_db is not None else self._open_aux()
        self._aux_count = 0
        if X is None:
            # Zero-shot self-scoring pass over the ingested windows: self-exclude
            # each window from its own neighbours via its stored id.
            ids = self._main_ids
        else:
            # Test windows are not present in the main DB, so no self-exclusion
            # applies.  Pass non-matching sentinels (correct length) to the
            # retrieval loop; see _infer_pass for the self-exclusion logic.
            ids = ["__rafa_query__"] * len(windows)
        window_scores = self._infer_pass(windows, self._main_db, aux_db, ids)

        self.decision_scores_ = self._pad_to_full(window_scores.mean(axis=1), n_samples)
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
            # force_rebuild: wipe the whole DB dir and re-ingest from scratch
            self.close()
            self._closed = False
            self._tmpdir = None
            self._main_persistent = True
            shutil.rmtree(self._main_path, ignore_errors=True)
            os.makedirs(self._main_path, exist_ok=True)
            self._main_db = VectorDB(path=self._main_path)
            self._main_db.setCollection("RAFA", "main_ucr")

        ucr_files = sorted(
            os.path.basename(p) for p in glob.glob(os.path.join(ingest_dir, "*UCR*.csv"))
        )
        if not ucr_files:
            raise RuntimeError(f"No UCR files found under {ingest_dir}")

        windows = self._build_ucr_pool(ingest_dir, ucr_files)
        self._main_ids = self._ingest_main(self._main_db, windows)
        self._windows = windows
        self._n_samples = windows.shape[0]
        self._closed = False

        with open(ready, "w") as fh:
            json.dump({"n_windows": windows.shape[0], "slidingWindow": self.slidingWindow}, fh)

    def _build_ucr_pool(self, dataset_dir, ucr_files):
        """Sample exactly ``max_windows`` random sliding windows from UCR files.

        Infinite loop: keep making passes over all files, taking ``per_file_cap``
        random windows from each, until the pool is full — no fixed pass count.
        """
        rng = np.random.default_rng(self.seed)
        W = int(self.slidingWindow)
        pool = []
        while len(pool) < self.max_windows:
            order = list(ucr_files)
            rng.shuffle(order)
            for fname in order:
                if len(pool) >= self.max_windows:
                    break
                need = min(self.max_windows - len(pool), self.per_file_cap)
                try:
                    df = pd.read_csv(os.path.join(dataset_dir, fname)).dropna()
                    x = df.iloc[:, 0:-1].values.astype(float).ravel()
                    if len(x) < W:
                        continue
                    wins = np.asarray(Window(window=W).convert(x), dtype=float)
                    choice = rng.choice(len(wins), size=min(need, len(wins)),
                                        replace=len(wins) < need)
                    pool.append(wins[choice])
                except Exception:
                    continue
        return np.vstack(pool)[: self.max_windows]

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

    def _infer_pass(self, windows, main_db, aux_db, ids):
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
            q_meta, q_scores, q_ids = q["metadata"], np.asarray(q["scores"], float), q["ids"]

            keep = [j for j in range(len(q_ids)) if q_ids[j] != ids[i]] or list(range(len(q_ids)))
            retrieved = retrieved[keep]
            q_meta = [q_meta[j] for j in keep]
            q_scores = np.asarray([q_scores[j] for j in keep], float)

            mask = (q_scores < self.max_distance * W).astype(float)
            count = float(mask.sum())
            queried = (retrieved * mask[:, None]).sum(axis=0) / count if count > 0 else retrieved[0]

            terms = [np.abs(ts - queried)]
            ras = self._retrieved_anomaly_score(q_meta, q_scores, W)
            if ras is not None:
                terms.append(ras)
            aux = self._auxiliar_score(ts, aux_db, ids[i], aux_count)
            if aux is not None:
                terms.append(aux)

            combined = np.mean(np.stack(terms, axis=0), axis=0)
            combined = np.maximum(combined, 0.0)  # ReLU
            scores[i] = combined

            if aux_count >= self.max_size_collection:
                aux_db.deleteRandomEntry(1)
                aux_count -= 1
            if float(combined.max()) < self.database_max_distance:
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

    def _pad_to_full(self, window_scores, n_samples):
        """Pad window scores (M,) back to a per-timestep vector (n_samples,)."""
        W = self.slidingWindow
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

    def _auxiliar_score(self, ts, aux_db, self_id, aux_count):
        """Distance to the nearest *other* auxiliar sample (self excluded)."""
        if aux_count <= 0:
            return None
        closer = aux_db.queryTimeseries(ts, k=max(self.k_auxiliar_db + 1, 2))
        ids = closer["ids"]
        retrieved = self._as_2d(closer["retrieved"])
        idx = next((j for j in range(len(ids)) if ids[j] != self_id), None)
        if idx is None:
            return None
        distances = np.abs(retrieved[idx] - ts)
        if float(distances.max()) > self.database_max_distance:
            return None
        return distances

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
