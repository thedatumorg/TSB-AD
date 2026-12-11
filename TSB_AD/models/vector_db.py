"""Chroma-backed vector database for z-scored time-series windows.

Provides index-based ID ingestion and batched kNN queries returning only
neighbour IDs and squared L2 distances.  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d2, 0) / W)``.

The caller is responsible for z-scoring rows before calling ``ingest``
and ``query_batch`` so that both sides see the same geometry.
"""

from __future__ import annotations

import numpy as np
import chromadb
from chromadb.config import Settings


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
        self._collection = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ #
    def set_collection(self, name: str = "rafa", search_ef: int = 1024):
        """Create (or open) the HNSW collection with explicit build params.

        Parameters
        ----------
        name : str
            Collection name.
        search_ef : int
            HNSW search-time beam width.  Should be >= 2 * k_fetch for
            reliable recall.
        """
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": "l2",
                "hnsw:construction_ef": 200,
                "hnsw:M": 16,
                "hnsw:search_ef": search_ef,
            },
        )

    # ------------------------------------------------------------------ #
    def clear(self):
        """Remove all documents from the current collection."""
        if self._collection is not None:
            data = self._collection.get(include=[])
            if data["ids"]:
                self._collection.delete(ids=data["ids"])

    # ------------------------------------------------------------------ #
    def ingest(self, Z: np.ndarray, batch_size: int = 2000):
        """Add already-z-scored windows to the collection.

        Row *i* gets ID ``str(i)`` (= its start-time index).

        Parameters
        ----------
        Z : (M, W) float array
            Already z-scored window vectors (per-row zero mean, unit var).
        batch_size : int
            Rows per Chroma ``add`` call.
        """
        Z = np.atleast_2d(np.ascontiguousarray(Z, dtype=np.float64))
        M = Z.shape[0]
        z_list = Z.tolist()  # serialise once, reuse per batch
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            self._collection.add(
                ids=[str(i) for i in range(s, e)],
                embeddings=z_list[s:e],
            )

    # ------------------------------------------------------------------ #
    def query_batch(self, Z: np.ndarray, k_fetch: int,
                    batch_size: int = 512):
        """Return neighbour int64 IDs and squared-L2 distances.

        Parameters
        ----------
        Z : (M, W) float array
            Already z-scored query vectors (same transform as ingest).
        k_fetch : int
            Number of neighbours to retrieve.
        batch_size : int
            Rows per Chroma query call.

        Returns
        -------
        ids   : (M, k_fetch) int64 array  (−1 = missing)
        dists : (M, k_fetch) float array  (squared L2; NaN = missing)
        """
        Z = np.atleast_2d(np.ascontiguousarray(Z, dtype=np.float64))
        M = Z.shape[0]
        count = int(self._collection.count())
        k_fetch = max(1, min(k_fetch, count))

        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)
        z_list = Z.tolist()

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            result = self._collection.query(
                n_results=k_fetch,
                query_embeddings=z_list[s:e],
                include=["distances"],
            )
            for r in range(e - s):
                row = s + r
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids) if n_ids is not None else 0
                if n > 0:
                    # Chroma returns IDs as strings; convert explicitly to int64
                    ids_arr[row, :n] = np.array([int(x) for x in n_ids], dtype=np.int64)
                    dists_arr[row, :n] = np.asarray(n_dists, dtype=np.float64)
        return ids_arr, dists_arr
