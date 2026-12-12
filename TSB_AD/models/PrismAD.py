"""PrismAD: Zero-training multi-physics detector with Two-Point Upper-Tail Calibration (TP-POT / ST-POT).

Paper: Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection
Code:  https://github.com/zhenyu-02/TP-POT
"""
from __future__ import annotations

import numpy as np

from .base import BaseDetector
from .tppot.methods_v7_canonical import _extract_pruned_geo_axes, score_prism_ad
from .tppot.methods_v6_stpot import st_pot_calibrate_and_fuse


class PrismAD(BaseDetector):
    """Zero-training 5-axis physical anomaly detector with ST-POT / TP-POT calibration.

    Parameters
    ----------
    q_u : float, default=95.0
        Lower POT pinning percentile on the training prefix.
    q_hi : float, default=99.5
        Upper POT pinning percentile on the training prefix.
    drift_tau : float, default=2.0
        Stationarity trust decay scale tau.
    knee : float, default=6.0
        Smooth unbounded asinh compression knee kappa.
    w_max : float, default=0.50
        Consensus-peak fusion weight on pointwise maximum.
    causal_only : bool, default=False
        If True, disable offline batch bulk guard and stationarity trust (strictly causal TP-POT).
    """

    def __init__(
        self,
        q_u: float = 95.0,
        q_hi: float = 99.5,
        drift_tau: float = 2.0,
        knee: float = 6.0,
        w_max: float = 0.50,
        causal_only: bool = False,
        contamination: float = 0.1,
    ):
        super().__init__(contamination=contamination)
        self.q_u = float(q_u)
        self.q_hi = float(q_hi)
        self.drift_tau = float(drift_tau)
        self.knee = float(knee)
        self.w_max = float(w_max)
        self.causal_only = bool(causal_only)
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
        use_defaults = (
            self.q_u == 95.0
            and self.q_hi == 99.5
            and self.drift_tau == 2.0
            and self.knee == 6.0
            and self.w_max == 0.50
            and not self.causal_only
        )
        if use_defaults:
            scores = score_prism_ad(X_tr, X_arr)
        else:
            axes = _extract_pruned_geo_axes(X_tr, X_arr, include_lev=True)
            if self.causal_only:
                # Strictly causal TP-POT (zero test-set statistics)
                zs = []
                tr = max(2, min(len(X_tr), len(X_arr)))
                for raw in axes.values():
                    x = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
                    x_tr = x[:tr]
                    q25, q50, q75, u, qhi = np.percentile(x_tr, [25.0, 50.0, 75.0, self.q_u, self.q_hi])
                    iqr = max((q75 - q25) / 1.349, 0.2 * float(np.std(x_tr)), 1e-5)
                    span = max(u - q50, iqr)
                    sig = max(qhi - u, 0.005 * span, 1e-5)
                    z_body = np.clip((x - q50) / span, -0.5, 1.0)
                    z_pot = self.knee * np.arcsinh(np.maximum(0.0, x - u) / (self.knee * sig))
                    zs.append(z_body + z_pot)
                Z = np.stack(zs, axis=0)
                scores = (1.0 - self.w_max) * Z.mean(axis=0) + self.w_max * Z.max(axis=0)
            else:
                scores = st_pot_calibrate_and_fuse(
                    axes,
                    len(X_tr),
                    q_u=self.q_u,
                    q_hi=self.q_hi,
                    drift_tau=self.drift_tau,
                    knee=self.knee,
                    w_max=self.w_max,
                )
        scores = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
        self.decision_scores_ = scores
        return scores


def run_PrismAD_Semisupervised(
    data_train: np.ndarray,
    data_test: np.ndarray,
    q_u: float = 95.0,
    q_hi: float = 99.5,
    drift_tau: float = 2.0,
    knee: float = 6.0,
    w_max: float = 0.50,
    causal_only: bool = False,
) -> np.ndarray:
    clf = PrismAD(
        q_u=q_u,
        q_hi=q_hi,
        drift_tau=drift_tau,
        knee=knee,
        w_max=w_max,
        causal_only=causal_only,
    )
    clf.fit(data_train)
    return clf.decision_function(data_test).ravel()
