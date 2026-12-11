"""Chroma-backed vector database for z-scored time-series windows.

Provides deterministic-ID ingestion and batched kNN queries returning only
neighbour IDs and distances (no embeddings).  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d, 0) / W)``.
"""

from __future__ import annotations

import numpy as np
import chromadb
from chromadb.config import Settings
from chromadb.errors import InvalidCollectionException


class VectorDB:
    """Chroma-based vector store for z-scored time-series windows.

    Parameters
    ----------
    path : str, optional
        Persistence directory for the Chroma client.
    """

    def __init__(self, path: str | None = None):
        db_path = path or "./vectorDatabase"
        self._client = chromadb.PersistentClient(
            path=db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = None

    # ------------------------------------------------------------------ #
    def close(self):
        """Release the Chroma client and drop the sqlite handle."""
        try:
            self._client.clear_system_cache()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    # ------------------------------------------------------------------ #
    def setCollection(self, name: str = "rafa"):
        """Create (or open) the HNSW collection with explicit build params."""
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": "l2",
                "hnsw:construction_ef": 200,
                "hnsw:M": 16,
                "hnsw:search_ef": 256,
            },
        )

    # ------------------------------------------------------------------ #
    def ingest(self, series_id: str, contexts: np.ndarray,
               start_times: np.ndarray, batch_size: int = 2000):
        """Z-score each row and add to the collection with deterministic IDs.

        Parameters
        ----------
        series_id : str
            Unique identifier for this series (e.g. filename stem).
        contexts : (M, W) array
            Raw window values.  Each row is z-scored independently.
        start_times : (M,) int array
            Integer start-timestep for each window.
        batch_size : int
            Rows per Chroma ``add`` call.
        """
        contexts = np.atleast_2d(np.asarray(contexts, dtype=float))
        M = contexts.shape[0]
        assert len(start_times) == M, f"start_times len {len(start_times)} != {M}"
        # Per-row z-scoring (flat windows -> near-zero vectors)
        mean = contexts.mean(axis=1, keepdims=True)
        std = contexts.std(axis=1, keepdims=True) + 1e-6
        z = (contexts - mean) / std
        # Deterministic IDs: "sid:t"
        ids = [f"{series_id}:{int(t)}" for t in start_times]
        metas = [None] * M
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            self._collection.add(
                ids=ids[s:e],
                embeddings=z[s:e].tolist(),
                metadatas=metas[s:e],
            )
        return ids

    # ------------------------------------------------------------------ #
    def query_batch(self, queries: np.ndarray, k_fetch: int,
                    batch_size: int = 512):
        """Return neighbour IDs and squared-L2 distances for each query row.

        Parameters
        ----------
        queries : (M, W) array — z-scored identically to ingestion.
        k_fetch : int — number of neighbours to retrieve.
        batch_size : int — rows per Chroma query call.

        Returns
        -------
        ids : (M, k_fetch) str array
        dists : (M, k_fetch) float array — NaN where neighbour is missing.
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=float))
        M, W = queries.shape
        # Re-apply z-scoring (same as at ingestion)
        z = (queries - queries.mean(axis=1, keepdims=True)) / (
            queries.std(axis=1, keepdims=True) + 1e-6
        )
        count = int(self._collection.count())
        k_fetch = max(1, min(k_fetch, count))

        ids_arr = np.empty((M, k_fetch), dtype=object)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=float)

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            result = self._collection.query(
                n_results=k_fetch,
                query_embeddings=z[s:e].tolist(),
                include=["distances"],
            )
            B = e - s
            for r in range(B):
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids)
                ids_arr[s + r, :n] = n_ids
                dists_arr[s + r, :n] = n_dists
        return ids_arr, dists_arr
