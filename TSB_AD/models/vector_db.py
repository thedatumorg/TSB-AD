"""Chroma-backed vector database for z-scored time-series windows.

Provides index-based ID ingestion and batched kNN queries returning only
neighbour IDs and squared L2 distances.  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d2, 0) / W)``.

The caller is responsible for z-scoring rows before calling ``ingest``
and ``query_batch`` so that both sides see the same geometry.
"""

from __future__ import annotations

import time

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
        # In-memory copy of ingested vectors (float32) used as an exact
        # brute-force kNN fallback when the HNSW graph cannot serve a query.
        self._stored = None

    # ------------------------------------------------------------------ #
    def close(self):
        """Release the Chroma client and drop the sqlite handle."""
        try:
            self._client.clear_system_cache()
        except Exception:
            pass
        self._collection = None
        self._stored = None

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
        Z = np.atleast_2d(np.ascontiguousarray(Z, dtype=np.float32))
        M = Z.shape[0]
        if self._stored is None:
            self._stored = [Z.copy(), M]
        else:
            self._stored[0] = np.vstack([self._stored[0], Z])
            self._stored[1] += M
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            self._collection.add(
                ids=[str(i) for i in range(s, e)],
                embeddings=Z[s:e].tolist(),
            )

    # ------------------------------------------------------------------ #
    def query_batch(self, Z: np.ndarray, k_fetch: int,
                    batch_size: int = 512,
                    max_retries: int = 5,
                    retry_sleep: float = 0.05):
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

        def brute_force(s: int, e: int):
            """Exact kNN over the stored vectors (HNSW-safe fallback)."""
            stored, total = self._stored
            for r in range(s, e):
                d2 = np.sum((stored - Z[r]) ** 2, axis=1)
                j = np.argpartition(d2, k_fetch)[:k_fetch]
                j = j[np.argsort(d2[j])]
                ids_arr[r] = j.astype(np.int64)
                dists_arr[r] = d2[j]

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            # Chroma builds/refreshes its HNSW index in the background; a query
            # racing the build can raise RuntimeError (e.g. on fragmented graphs).
            # Retry, then fall back to exact brute-force kNN over stored vectors.
            result = None
            for attempt in range(max_retries):
                try:
                    result = self._collection.query(
                        n_results=k_fetch,
                        query_embeddings=Z[s:e].tolist(),
                        include=["distances"],
                    )
                    break
                except RuntimeError:
                    if attempt == max_retries - 1:
                        if self._stored is None:
                            raise
                        brute_force(s, e)
                        result = None
                        break
                    time.sleep(retry_sleep * (attempt + 1))
            if result is None:
                continue
            for r in range(e - s):
                row = s + r
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids) if n_ids is not None else 0
                if n > 0:
                    ids_arr[row, :n] = np.asarray(n_ids).astype(np.int64)
                    dists_arr[row, :n] = np.asarray(n_dists, dtype=np.float64)
        return ids_arr, dists_arr
