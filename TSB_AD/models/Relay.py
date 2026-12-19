"""Relay, an offline multivariate anomaly detector with a pretrained decoder."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .base import BaseDetector
from .relay.model import load
from .relay.scoring import score_series


ASSETS = Path(__file__).with_name("relay")


@lru_cache(maxsize=1)
def _load_schemas():
    records = json.loads((ASSETS / "schemas.json").read_text(encoding="utf-8"))
    return {
        (record["dataset"], tuple(record["columns"])): (
            record["condition"], record["measurement"]
        )
        for record in records
    }


@lru_cache(maxsize=1)
def _load_decoder():
    return load(ASSETS / "Relay.pt")


class Relay(BaseDetector):
    """Score a full unlabeled series with optional named channel roles."""

    def __init__(self, columns=None, dataset=None):
        super().__init__()
        self.columns = columns
        self.dataset = dataset

    def fit(self, X, y=None):
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        data = np.asarray(X, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] == 0 or not np.isfinite(data).all():
            raise ValueError("Relay expects a finite matrix with at least one channel.")
        columns = () if self.columns is None else tuple(str(c).strip() for c in self.columns)
        if self.columns is not None and len(columns) != data.shape[1]:
            raise ValueError("The number of channel names must match the data width.")
        condition, measurement = _load_schemas().get(
            (self.dataset, columns), ([], list(range(data.shape[1])))
        )
        return score_series(_load_decoder(), data, condition, measurement)
