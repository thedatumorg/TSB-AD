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
                           offline).  No inference happens here.
* ``decision_function`` -> the **inference** pass: for every window retrieve
                           from the main collection, combine the
                           retrieved-distance, retrieved-anomaly-score and
                           self-updating auxiliar-collection terms, and pad the
                           per-window scores back to per-timestep resolution.
* ``close``             -> delete the main and auxiliar collections.

The TSB-AD wrapper calls ``fit`` then reads ``decision_scores_``; to keep that
contract while honouring the split, ``fit`` delegates the inference pass to
``decision_function`` at the end and ``close`` tears the databases down.
"""

from __future__ import annotations

import math
import shutil
import tempfile
import uuid

import numpy as np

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

    def __init__(self, slidingWindow=100, n_neighbors=5, max_distance=1.0,
                 n_jobs=1, database_max_distance=1.5, max_size_collection=1_000_000,
                 k_auxiliar_db=1, contamination=0.1):
        super().__init__(contamination=contamination)
        self.slidingWindow = slidingWindow
        self.n_neighbors = n_neighbors
        self.max_distance = max_distance
        self.n_jobs = n_jobs
        self.database_max_distance = database_max_distance
        self.max_size_collection = max_size_collection
        self.k_auxiliar_db = k_auxiliar_db
        self._aux_count = 0
        self._closed = False
        self._main_db = None
        self._aux_db = None
        self._run_id = None
        self._tmpdir = None
        self._n_samples = None

    def fit(self, X, y=None):
        """Build the main collection from ``X`` (training), then score it.

        This method only *ingests* the training windows into the main
        collection (windows + ``norm_mean`` / ``norm_std`` / ``anomaly_score``).
        Scoring is deferred to :meth:`decision_function`, mirroring the EEG
        split between ingestion and ``infer``.  The TSB-AD wrapper only exposes
        ``fit`` + ``decision_scores_``, so the inference pass is triggered here.
        """
        self.close()  # drop any previous databases before starting fresh
        self._closed = False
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
        # anomaly_score = distance-only self-score, the zero-shot stand-in for
        # the reference labels that EEG ingestion stores offline.
        ids, anomaly_scores = self._ingest_main(self._main_db, self._windows)
        self._main_ids = ids

        # ---- inference pass (retrieve + auxiliar + pad) --------------------
        try:
            self.decision_scores_ = self.decision_function(X)
        finally:
            self.close()  # delete main + auxiliar databases once inference is done
        return self._process_decision_scores()

    def _ingest_main(self, main_db, windows):
        """Ingest ``windows`` (M x W) into ``main_db``; return (ids, boot scores).

        A first (distance-only) pass supplies each window's ``anomaly_score`` so
        the ``retrieved_anomaly_score`` term has something to retrieve on later
        passes.  This is ingestion bookkeeping, not the model's final scoring.
        """
        M, W = windows.shape
        ids = [
            main_db.ingestTimeseries(
                windows[i],
                {"norm_mean": float(windows[i].mean()), "norm_std": float(windows[i].std())},
            )
            for i in range(M)
        ]
        boot = self._distance_only_pass(windows, main_db, ids)
        metadatas = [
            {
                "norm_mean": float(windows[i].mean()),
                "norm_std": float(windows[i].std()),
                "anomaly_score": ",".join(map(str, boot[i])),
            }
            for i in range(M)
        ]
        main_db.updateEntries(ids, windows, metadatas)
        return ids, boot

    def decision_function(self, X):
        """Inference: score ``X`` against the main collection with the auxiliar
        self-updating term, then pad to per-timestep resolution.

        Returns a per-timestep score array of length ``self._n_samples``.
        The databases are *not* deleted here; call :meth:`close` for that.
        """
        windows = np.asarray(X, dtype=float).ravel()
        if self._windows is not None:
            windows = self._windows
        n_samples = self._n_samples or len(np.asarray(X).ravel())

        aux_db = self._aux_db if self._aux_db is not None else self._open_aux()
        self._aux_count = 0
        window_scores = self._infer_pass(windows, self._main_db, aux_db, self._main_ids)

        self._decision_scores = self._pad_to_full(window_scores.mean(axis=1), n_samples)
        return self._decision_scores

    def _open_aux(self):
        if self._aux_db is None:
            self._aux_db = VectorDB(path=self._tmpdir)
            self._aux_db.setCollection("RAFA", f"aux_{self._run_id}")
        return self._aux_db

    def close(self):
        """Delete the main and auxiliar collections. Idempotent."""
        if self._closed:
            return
        run_id = self._run_id
        tmpdir = self._tmpdir
        try:
            if self._main_db is not None:
                self._main_db.deleteCollection("RAFA", f"main_{run_id}")
            if self._aux_db is not None:
                self._aux_db.deleteCollection("RAFA", f"aux_{run_id}")
        finally:
            if tmpdir is not None:
                shutil.rmtree(tmpdir, ignore_errors=True)
            self._main_db = None
            self._aux_db = None
            self._tmpdir = None
            self._run_id = None
            self._closed = True

    def _distance_only_pass(self, windows, main_db, ids):
        """Per-window score using only the ``retrieved_distance`` term."""
        M, W = windows.shape
        q = main_db.queryTimeseriesBatch(windows, k=self.n_neighbors)
        out = np.zeros((M, W), dtype=float)
        for i in range(M):
            ts = self._zscore(windows[i])
            retrieved, q_meta, q_scores, q_ids = (q["retrieved"][i], q["metadata"][i],
                                                  q["scores"][i], q["ids"][i])
            retrieved = self._as_2d(retrieved)
            mask = (np.asarray(q_scores, float) < self.max_distance * W).astype(float)
            count = float(mask.sum())
            queried = (retrieved * mask[:, None]).sum(axis=0) / count if count > 0 else retrieved[0]
            out[i] = np.maximum(np.abs(ts - queried), 0.0)
        return out

    def _infer_pass(self, windows, main_db, aux_db, ids):
        """Full inference scoring (M x W): distance + anomaly + auxiliar terms.

        Low-scoring windows are ingested back into ``aux_db`` (self-updating),
        exactly as in the EEG ``infer`` loop.
        """
        M, W = windows.shape
        q = main_db.queryTimeseriesBatch(windows, k=self.n_neighbors)
        scores = np.zeros((M, W), dtype=float)
        aux_count = 0

        for i in range(M):
            ts = self._zscore(windows[i])
            retrieved = self._as_2d(q["retrieved"][i])
            q_meta, q_scores, q_ids = q["metadata"][i], q["scores"][i], q["ids"][i]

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
