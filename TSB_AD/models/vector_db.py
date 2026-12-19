"""Chroma-backed vector database for raw time-series windows.

Provides index-based ID ingestion and batched kNN queries returning only
neighbour IDs and squared L2 distances.  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d2, 0) / W)``.

Both ``ingest`` and ``query_batch`` receive raw window vectors in the
same units, so no transform is applied here.
"""

from __future__ import annotations

import time

import numpy as np
import chromadb
from chromadb.config import Settings


class VectorDB:
    """Chroma-based vector store for raw time-series windows.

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

    # ------------------------------------------------------------------ #
    def set_collection(self, name: str = "rafa", search_ef: int = 4096):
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
    def ingest(self, Z: np.ndarray, ids: list[str] | None = None,
               batch_size: int = 2000):
        """Add raw windows to the collection.

        Parameters
        ----------
        Z : (M, W) float array
            Raw window vectors (no transform applied).
        ids : list of str, optional
            One ID per row. Defaults to ``str(i)`` (= the row index) when
            omitted; callers should pass globally unique IDs (e.g. the
            window's global start position) when the collection can hold
            more than one chunk.
        batch_size : int
            Rows per Chroma ``add`` call.

        Notes
        -----
        Every row is jittered with tiny zero-mean noise (std 1e-5).  This
        jitter is to give stability to the Chroma HNSW index: exact
        duplicates and repetitive patterns can make searches fail, and the
        noise breaks those ties without measurably affecting kNN results.
        """
        Z = np.atleast_2d(np.ascontiguousarray(Z, dtype=np.float32))
        rng = np.random.default_rng(0)
        Z = Z + rng.normal(0.0, 1e-5, size=Z.shape).astype(np.float32)
        M = Z.shape[0]
        if ids is None:
            ids = [str(i) for i in range(M)]
        elif len(ids) != M:
            raise ValueError(f"ids length {len(ids)} != number of rows {M}")
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            self._collection.add(
                ids=ids[s:e],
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
            Raw query vectors (same units as ingest).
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
        if count == 0:
            # Chroma raises on querying an empty collection; return the
            # documented "missing" shape instead.
            return (np.full((M, 1), -1, dtype=np.int64),
                    np.full((M, 1), np.nan, dtype=np.float64))
        k_fetch = max(1, min(k_fetch, count))

        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            # Chroma builds/refreshes its HNSW index in the background; a query
            # racing the build can raise RuntimeError (e.g. on fragmented
            # graphs). Retry the same Chroma query with backoff; if it still
            # fails, fail loudly with enough context to diagnose.
            result = None
            last_exc = None
            for attempt in range(max_retries):
                try:
                    result = self._collection.query(
                        n_results=k_fetch,
                        query_embeddings=Z[s:e].tolist(),
                        include=["distances"],
                    )
                    break
                except RuntimeError as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        time.sleep(retry_sleep * (attempt + 1))
            if result is None:
                # hnswlib can fail to fill k results on duplicate-heavy
                # collections ("Cannot return the results in a contigious
                # 2D array. Probably ef or M is too small").  Rather than
                # abort the series, fall back to an exact brute-force top-k
                # for this batch (numpy; at least as accurate as HNSW).
                print(
                    f"[vector_db] HNSW query failed for batch rows {s}:{e} "
                    f"of {M} (collection size {count}, k={k_fetch}); "
                    "falling back to exact top-k.",
                    flush=True,
                )
                got = self._collection.get(include=["embeddings"])
                eids = got["ids"]
                E = np.asarray(got["embeddings"], dtype=np.float64)
                Zb = Z[s:e]
                k_fb = max(1, min(k_fetch, E.shape[0]))
                a = (Zb ** 2).sum(axis=1)
                b = (E ** 2).sum(axis=1)
                D = a[:, None] + b[None, :] - 2.0 * (Zb @ E.T)
                np.maximum(D, 0.0, out=D)
                kth = max(k_fb - 1, 0)
                part = np.argpartition(D, kth=kth, axis=1)[:, :k_fb]
                rows = np.arange(D.shape[0])[:, None]
                sel = D[rows, part]
                order = np.argsort(sel, axis=1, kind="stable")
                sel = sel[rows, order]
                part = part[rows, order]
                result = {
                    "ids": [[str(eids[i]) for i in row] for row in part],
                    "distances": [list(map(float, row)) for row in sel],
                }
            for r in range(e - s):
                row = s + r
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids) if n_ids is not None else 0
                if n > 0:
                    ids_arr[row, :n] = np.asarray(n_ids).astype(np.int64)
                    dists_arr[row, :n] = np.asarray(n_dists, dtype=np.float64)
        return ids_arr, dists_arr
