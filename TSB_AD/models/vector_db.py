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

    def ingestTimeseries(self, context, metadata):
        """Z-score ``context`` and add it to the collection. Returns the new id."""
        context = (context - context.mean()) / (context.std() + 1e-6)
        cid = str(uuid.uuid4())
        self.__collection.add(
            ids=[cid],
            embeddings=[np.asarray(context, dtype=float).tolist()],
            metadatas=[metadata],
        )
        return cid

    def _zscore(self, arr):
        arr = np.asarray(arr, dtype=float)
        return (arr - arr.mean()) / (arr.std() + 1e-6)

    def _to_scores(self, distances):
        if self.__collection.metadata.get("hnsw:space") == "cosine":
            return [1 - d for d in distances]
        return list(distances)

    def getCollectionCount(self):
        """Number of stored samples in the active collection."""
        return self.__collection.count()

    def getIds(self):
        """All ids in the active collection."""
        return self.__collection.get(include=[])["ids"]

    def updateEntries(self, ids, embeddings, metadatas):
        """Update embeddings + metadata of existing entries (same ids)."""
        self.__collection.update(
            ids=list(ids),
            embeddings=[[float(v) for v in row] for row in embeddings],
            metadatas=list(metadatas),
        )

    def queryTimeseriesBatch(self, queries, k=1):
        """Query ``k`` nearest windows for each row of ``queries`` (z-scored).

        Returns per-query lists of embeddings, scores, metadata and ids.
        """
        queries = np.asarray(queries, dtype=float)
        queries = (queries - queries.mean(axis=1, keepdims=True)) / (
            queries.std(axis=1, keepdims=True) + 1e-6
        )
        queried = self.__collection.query(
            n_results=k,
            query_embeddings=queries.tolist(),
            include=["embeddings", "metadatas", "distances"],
        )
        return {
            "retrieved": np.array(queried["embeddings"]),
            "scores": [list(d) for d in queried["distances"]],
            "metadata": queried["metadatas"],
            "ids": queried["ids"],
        }

    def deleteRandomEntry(self, count=1):
        """Delete ``count`` random samples from the collection."""
        ids = self.__collection.get(include=[])["ids"]
        if len(ids) == 0:
            return
        count = min(count, len(ids))
        idsToDelete = np.random.choice(ids, count, replace=False).tolist()
        self.__collection.delete(ids=idsToDelete)

    def queryTimeseries(self, query, k=1):
        """Query ``k`` nearest windows (L2) and return vectors, scores, metadata."""
        query = np.asarray(query, dtype=float).ravel()
        query = (query - query.mean()) / (query.std() + 1e-6)
        queried = self.__collection.query(
            n_results=k,
            query_embeddings=[query.tolist()],
            include=["embeddings", "metadatas", "distances"],
        )
        embeddings = queried["embeddings"][0]
        metadatas = queried["metadatas"][0]
        distances = queried["distances"][0]
        if self.__collection.metadata.get("hnsw:space") == "cosine":
            scores = [1 - d for d in distances]
        else:
            scores = list(distances)
        return {
            "retrieved": np.array(embeddings),
            "scores": scores,
            "metadata": metadatas,
            "ids": queried["ids"][0],
        }