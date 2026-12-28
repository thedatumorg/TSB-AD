import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .base import BaseDetector
from .goia_ts_anomalies import DIGESTS
from .goia_ts_anomalies.inference import AnomalyDetector
from ..utils.slidingWindows import find_length_rank


MODEL_ID = 'gredio/goia-ts-anomalies-nano-v0'


@lru_cache(maxsize = 1)
def _load(directory, device):
    if directory:
        root = Path(directory).expanduser().resolve()

    else:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(repo_id = MODEL_ID, allow_patterns = list(DIGESTS)))

    for name, expected in DIGESTS.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'{name} differs from the evaluated detector')

    return AnomalyDetector.from_pretrained(str(root), device = device)


def _series(X):
    x = np.asarray(X, dtype = np.float64)

    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]

    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected one nonempty finite series')

    return x


class GoiaTSAnomalies(BaseDetector):
    def __init__(self):
        super().__init__()

    def fit(self, X, y = None):
        reference = _series(X)
        self.reference_ = reference.copy() if len(reference) >= 1024 else None
        self.decision_scores_ = None

        return self

    def decision_function(self, X):
        if not hasattr(self, 'reference_'):
            raise RuntimeError('Call fit on the supplied reference first')

        x = _series(X)
        prefix = 0 if self.reference_ is None else len(self.reference_)

        if prefix and not np.array_equal(x[:prefix], self.reference_):
            raise ValueError('The reference must match the beginning of the full series')

        period = int(find_length_rank(x[:, None], rank = 1))
        device = 'cuda' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'cpu'
        detector = _load(os.environ.get('GOIA_TS_MODEL'), device)
        scores = np.asarray(detector.predict(x, prefix = prefix, period = period), dtype = np.float64)

        if scores.shape != x.shape or not np.isfinite(scores).all():
            raise ValueError('Expected one finite score per timestamp')

        self.decision_scores_ = scores

        return scores
