"""Self-contained Chroma-backed vector database (ported from the EEG repo).

This is a dependency-free port of ``anomaly_detection.vector.VectorDB``.  The
only change is that the persistence directory is passed explicitly (``path``)
instead of being read from the EEG repo's ``datasets_manager`` settings, so the
class works inside the TSB-AD environment.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings
from chromadb.errors import InvalidCollectionException


class VectorDB:
    """Chroma-based vector store for raw time-series windows.

    Parameters
    ----------
    path : str, optional
        Persistence directory for the Chroma client.  A fresh in-memory-like
        directory (``./vectorDatabase``) is used when omitted.
    """

    def __init__(self, path: str | None = None):
        db_path = path or str(Path("vectorDatabase"))
        self.__chromaClient = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )

    def close(self):
        """Release the shared Chroma System for this persistence directory.

        Chroma caches its client *per persist path* — a stale System keeps
        the sqlite file handle open even after the file is unlinked, and
        returning it for a freshly recreated directory breaks every write
        ("attempt to write a readonly database").  Evict the cache so a
        later ``PersistentClient(path)`` starts clean.  Safe to call more
        than once; other clients (different paths) are unaffected.
        """
        try:
            self.__chromaClient.clear_system_cache()
        except Exception:
            pass

    def setCollection(self, collection, dataset, similarity_metric="l2"):
        """Open (or create) a collection keyed by ``{collection}_{dataset}``."""
        self.__collection = self.__chromaClient.get_or_create_collection(
            name=f"{collection}_{dataset}",
            metadata={"hnsw:space": similarity_metric},
        )

    def deleteCollection(self, collectionName, dataset):
        """Delete a collection (no-op if it does not exist)."""
        try:
            self.__chromaClient.delete_collection(name=f"{collectionName}_{dataset}")
        except Exception:
            pass  # not found (any chroma exception variant) -> no-op

    def ingestTimeseriesBatch(self, contexts, metadatas=None, batch_size=2000):
        """Z-score each row of ``contexts`` (M x W) and add them to the collection.

        Windows are appended in chunks of ``batch_size`` via a single Chroma
        ``add`` call per chunk — dramatically faster than one ``add`` per
        window (Chroma does per-call commit overhead).  ``metadatas`` is
        optional (Chroma requires a dict/None per row); it defaults to None.
        Returns the list of new ids (same order).
        """
        contexts = np.atleast_2d(np.asarray(contexts, dtype=float))
        M = contexts.shape[0]
        if metadatas is not None and len(metadatas) != M:
            raise ValueError(f"metadatas length {len(metadatas)} != {M} windows")
        contexts = (contexts - contexts.mean(axis=1, keepdims=True)) / (
            contexts.std(axis=1, keepdims=True) + 1e-6
        )
        ids = [str(uuid.uuid4()) for _ in range(M)]
        metas = [None] * M if metadatas is None else list(metadatas)
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            self.__collection.add(
                ids=ids[s:e],
                embeddings=contexts[s:e].tolist(),
                metadatas=metas[s:e],
            )
        return ids

    def queryTimeseriesBatch(self, queries, k=1, exclude_row=None, batch_size=512):
        """Batched kNN: query ``k`` nearest windows for each row of ``queries`` (M x W).

        Rows are z-scored the same way as at ingestion.  ``exclude_row[i]``
        (optional list of row indices) removes the query's own row from its
        neighbour set (over-fetch k+1, filter client-side).  Returns
        ``(neigh (M x k x W), dists (M x k))``.
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=float))
        M, W = queries.shape
        queries = (queries - queries.mean(axis=1, keepdims=True)) / (
            queries.std(axis=1, keepdims=True) + 1e-6
        )
        count = int(self.__collection.count())
        exclude = exclude_row is not None and len(exclude_row) > 0
        k = max(1, min(int(k), count))
        k_fetch = k + 1 if exclude else k
        neigh = np.zeros((M, k, W))
        dists = np.zeros((M, k))
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            q = self.__collection.query(
                n_results=k_fetch,
                query_embeddings=queries[s:e].tolist(),
                include=["embeddings", "distances"],
            )
            nb = np.asarray(q["embeddings"], dtype=float)   # (B, k_fetch, W)
            db = np.asarray(q["distances"], dtype=float)    # (B, k_fetch)
            ids = [list(r) for r in q["ids"]]
            for r in range(nb.shape[0]):
                if exclude:
                    self_id = ids[r][0]  # own (unique) id is always a top hit
                    keep = [j for j in range(nb.shape[1]) if ids[r][j] != self_id][:k]
                else:
                    keep = list(range(nb.shape[1]))[:k]
                neigh[s + r, : len(keep)] = nb[r, keep]
                dists[s + r, : len(keep)] = db[r, keep]
        return neigh, dists

    def queryTimeseries(self, query, k=1, exclude_ids=None):
        """Query ``k`` nearest windows (L2) and return vectors, scores, metadata.

        ``k`` is clamped to the collection size (``count - 1``, min 1): asking
        HNSW for as many / more results than it stores raises
        ``"Cannot return the results in a contiguous 2D array. Probably ef or
        M is too small"`` — which breaks small collections (few windows).
        """
        query = np.asarray(query, dtype=float).ravel()
        query = (query - query.mean()) / (query.std() + 1e-6)
        count = int(self.__collection.count())
        exclude = list(exclude_ids) if exclude_ids else []
        if count - len(exclude) <= 0:
            raise ValueError("queryTimeseries: no vectors left after exclusion")
        k = max(1, min(int(k), count - len(exclude)))
        # chromadb has no native exclude_ids: over-fetch (capped) then filter.
        k_fetch = k if not exclude else min(count, k + max(len(exclude), 32))
        queried = self.__collection.query(
            n_results=k_fetch,
            query_embeddings=[query.tolist()],
            include=["embeddings", "metadatas", "distances"],
        )
        ids = list(queried["ids"][0])
        emb = queried["embeddings"][0]
        metas = queried["metadatas"][0]
        dists = queried["distances"][0]
        if exclude:
            exset = set(exclude)
            keep = [i for i in range(len(ids)) if ids[i] not in exset][:k]
            ids = [ids[i] for i in keep]
            emb = [emb[i] for i in keep]
            metas = [metas[i] for i in keep]
            dists = [dists[i] for i in keep]
        if self.__collection.metadata.get("hnsw:space") == "cosine":
            scores = [1 - d for d in dists]
        else:
            scores = list(dists)
        return {
            "retrieved": np.asarray(emb, dtype=float),
            "scores": [float(s) for s in scores],
            "metadata": metas,
            "ids": np.asarray(ids, dtype=object).ravel(),
        }