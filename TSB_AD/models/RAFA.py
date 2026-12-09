"""RAFA — Retrieval-Augmented Forward Anomaly (zero-shot TSB-AD port).

Ported from the EEG repo's ``RafaModel`` (Chroma-based retrieval) into the
TSB-AD ``BaseDetector`` interface.

Zero-shot adaptation
--------------------
The EEG reference scores new samples against a *pre-populated* ingestion
collection.  In TSB-AD ``fit(X)`` receives the raw test series with no
reference corpus, so each ``fit`` call builds its own main Chroma collection
from the sliding windows of ``X`` and runs two passes:

* Pass 1 — score every window with the ``retrieved_distance`` term only, then
  write each window's per-timestep score back into its entry metadata as
  ``anomaly_score``.
* Pass 2 — rescore with the full term set (distance + proximity-weighted
  ``retrieved_anomaly_score`` + the self-updating auxiliar collection, which
  starts empty and ingests every low-scoring window as it goes).

Both collections live in a temporary directory and are deleted on exit.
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
        In-bounds threshold for the ``retrieved_distance`` mask
        (compared against ``max_distance * window_length``).
    n_jobs : int
        HP-list compatibility; not used.
    database_max_distance : float
        Auxiliar ingestion threshold (``score.max()`` must stay below it) and
        in-bounds threshold for the auxiliar term.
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

    def fit(self, X, y=None):
        """Score ``X`` and set ``decision_scores_`` (len == n_samples)."""
        X = np.asarray(X, dtype=float).ravel()
        n_samples = X.shape[0]
        W = int(self.slidingWindow)

        windows = np.asarray(Window(window=W).convert(X), dtype=float)
        M = windows.shape[0]

        tmpdir = tempfile.mkdtemp(prefix="rafa_")
        run_id = str(uuid.uuid4())[:8]
        main_db = VectorDB(path=tmpdir)
        aux_db = VectorDB(path=tmpdir)
        main_db.setCollection("RAFA", f"main_{run_id}")
        aux_db.setCollection("RAFA", f"aux_{run_id}")
        try:
            ids = [
                main_db.ingestTimeseries(
                    windows[i], {"norm_std": float(windows[i].std())}
                )
                for i in range(M)
            ]
            # Pass 1: distance-only bootstrap scores -> anomaly_score metadata.
            pass1 = self._score_pass(windows, main_db, aux_db, ids, use_aux=False)
            metadatas = [
                {
                    "norm_std": float(windows[i].std()),
                    "anomaly_score": ",".join(map(str, pass1[i])),
                }
                for i in range(M)
            ]
            main_db.updateEntries(ids, windows, metadatas)
            # Pass 2: full term set with self-updating auxiliar collection.
            self._aux_count = 0
            pass2 = self._score_pass(windows, main_db, aux_db, ids, use_aux=True)
        finally:
            main_db.deleteCollection("RAFA", f"main_{run_id}")
            aux_db.deleteCollection("RAFA", f"aux_{run_id}")
            shutil.rmtree(tmpdir, ignore_errors=True)

        window_scores = pass2.mean(axis=1)
        self.decision_scores_ = self._pad_to_full(window_scores, n_samples)
        return self._process_decision_scores()

    def decision_function(self, X):
        """Return the anomaly scores computed during ``fit`` (zero-shot)."""
        return np.asarray(self.decision_scores_, dtype=float)

    def _score_pass(self, windows, main_db, aux_db, ids, use_aux=True):
        """Score every window in ``windows`` (M x W) and return (M x W) scores.

        With ``use_aux`` the auxiliar collection term is enabled and low-scoring
        windows are ingested back into it (self-updating).  The query window
        itself is always excluded from its own neighbour set.
        """
        M, W = windows.shape
        # Batched main retrieval (each row z-scored) in one HNSW call.
        q = main_db.queryTimeseriesBatch(windows, k=self.n_neighbors)
        scores = np.zeros((M, W), dtype=float)
        aux_count = self._aux_count

        for i in range(M):
            ts = self._zscore(windows[i])
            retrieved = np.asarray(q["retrieved"][i], dtype=float)
            if retrieved.ndim == 1:
                retrieved = retrieved[None, :]
            q_meta = q["metadata"][i]
            q_scores = np.asarray(q["scores"][i], dtype=float)
            q_ids = q["ids"][i]

            # Drop the window itself from its own neighbour set.
            keep = [j for j in range(len(q_ids)) if q_ids[j] != ids[i]]
            if not keep:
                keep = list(range(len(q_ids)))
            retrieved = retrieved[keep]
            q_meta = [q_meta[j] for j in keep]
            q_scores = q_scores[keep]

            mask = (q_scores < self.max_distance * W).astype(float)
            count = float(mask.sum())
            if count > 0:
                queried = (retrieved * mask[:, None]).sum(axis=0) / count
            else:
                queried = retrieved[0]

            terms = [np.abs(ts - queried)]

            ras = self._retrieved_anomaly_score(q_meta, q_scores, W)
            if ras is not None:
                terms.append(ras)

            if use_aux:
                aux = self._auxiliar_score(ts, aux_db, ids[i], aux_count)
                if aux is not None:
                    terms.append(aux)

            combined = np.mean(np.stack(terms, axis=0), axis=0) if terms else np.abs(ts - queried)
            combined = np.maximum(combined, 0.0)  # ReLU
            scores[i] = combined

            if use_aux:
                if aux_count >= self.max_size_collection:
                    aux_db.deleteRandomEntry(1)
                    aux_count -= 1
                if float(np.asarray(combined).max()) < self.database_max_distance:
                    aux_db.ingestTimeseries(ts, {"collection": "aux"})
                    aux_count += 1

        self._aux_count = aux_count
        return scores

    def _pad_to_full(self, window_scores, n_samples):
        """Pad window scores (M,) back to a per-timestep vector (n_samples,)."""
        W = self.slidingWindow
        head = math.ceil((W - 1) / 2)
        tail = (W - 1) // 2
        out = np.array(
            [window_scores[0]] * head
            + list(window_scores)
            + [window_scores[-1]] * tail
        )
        return out[:n_samples]

    @staticmethod
    def _zscore(arr):
        arr = np.asarray(arr, dtype=float)
        return (arr - arr.mean()) / (arr.std() + 1e-6)

    def _retrieved_anomaly_score(self, metadata, q_scores, length):
        """Proximity-weighted anomaly score from neighbour metadata.

        Reads each neighbour's per-timestep ``anomaly_score`` (comma-separated),
        divides by its proximity (clamped), and averages over neighbours.
        Returns ``None`` if no neighbour carries a parseable score field.
        """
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
        """Distance to the nearest *other* auxiliar sample (self excluded).

        Returns a per-timestep vector, or ``None`` when the auxiliar collection
        is empty, only self is present, or the nearest other sample is too far
        (``database_max_distance``).
        """
        if aux_count <= 0:
            return None
        closer = aux_db.queryTimeseries(ts, k=max(self.k_auxiliar_db + 1, 2))
        ids = closer["ids"]
        retrieved = np.asarray(closer["retrieved"], dtype=float)
        if retrieved.ndim == 1:
            retrieved = retrieved[None, :]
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

