"""NeuroPrism: PrismAD (5 zero-training physical axes) + compact per-series FP32 ChannelMAE under ST-POT.

Paper: Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection
Code:  https://github.com/zhenyu-02/TP-POT
"""
from __future__ import annotations

import numpy as np

from .base import BaseDetector
from .tppot.methods_v7_canonical import score_neuroprism


class NeuroPrism(BaseDetector):
    """Multi-physics + compact 100K-parameter per-series ChannelMAE anomaly detector with ST-POT.

    Trains ChannelMAEV2 strictly from scratch on each series' normal training prefix
    (zero external pretraining data) and calibrates all 6 heterogeneous axes via ST-POT.

    Parameters
    ----------
    seed : int, default=2024
        Random seed for per-series ChannelMAEV2 initialization and masking.
    """

    def __init__(self, seed: int = 2024, contamination: float = 0.1):
        super().__init__(contamination=contamination)
        self.seed = int(seed)
        self._train_data = None
        self.decision_scores_ = None

    @staticmethod
    def _as_2d(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        return arr[:, None] if arr.ndim == 1 else arr

    def fit(self, X: np.ndarray, y=None):
        self._train_data = self._as_2d(X)
        self.decision_scores_ = np.zeros(len(self._train_data), dtype=np.float64)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_arr = self._as_2d(X)
        X_tr = self._train_data if self._train_data is not None else X_arr
        scores = score_neuroprism(X_tr, X_arr, seed=self.seed)
        scores = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        self.decision_scores_ = scores
        return scores


def run_NeuroPrism_Semisupervised(
    data_train: np.ndarray,
    data_test: np.ndarray,
    seed: int = 2024,
) -> np.ndarray:
    clf = NeuroPrism(seed=seed)
    clf.fit(data_train)
    return clf.decision_function(data_test).ravel()
