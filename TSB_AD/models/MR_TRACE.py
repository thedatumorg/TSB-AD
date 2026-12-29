"""Frozen MR-TRACE(ZS) 19k for univariate and multivariate anomaly detection."""
from functools import lru_cache
import os

import numpy as np
import torch

from .base import BaseDetector
from ._mr_trace import build_model, normalize_windows
from ._mr_trace_support import RATES, calibrate, support_scores
from ._mr_trace_weights import load_weights


class _Reader:
    def __init__(self, device, checkpoint, univariate):
        self.device = torch.device(device)
        self.model = build_model(load_weights(checkpoint), univariate=univariate).to(self.device)
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.graph = None

    def _call(self, tensor):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            return self.model(tensor)

    def _predict(self, batch, capture):
        x = torch.from_numpy(batch)
        if not capture:
            return self._call(x.to(self.device)).float().cpu().numpy()
        # A single shape is retained. Replay only when its first output matches eager.
        with torch.cuda.device(self.device):
            if self.graph is None or self.input.shape != x.shape:
                self.graph = None
                self.input = x.to(self.device)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    reference = self._call(self.input)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.output = self._call(self.input)
                graph.replay()
                if not torch.equal(reference, self.output):
                    raise ArithmeticError("CUDA graph parity check failed")
                self.graph = graph
            else:
                self.input.copy_(x)
                self.graph.replay()
            return self.output.float().cpu().numpy().copy()

    def view(self, x):
        n, channels = x.shape
        size = min(n, 2048)
        starts = list(range(0, n - size + 1, 512))
        if starts[-1] != n - size:
            starts.append(n - size)
        batch = min(len(starts), 12, max(1, 88 // channels)) if self.bf16 else 1
        graph = self.bf16 and size == 2048 and len(starts) >= 4 * batch
        total = np.zeros(n, dtype=np.float64)
        count = np.zeros(n, dtype=np.int32)
        i = 0
        while i < len(starts):
            indices = starts[i:i+batch]
            windows = [x[j:j+size] for j in indices]
            pack = normalize_windows(np.stack(windows + [windows[-1]] * (batch - len(indices))))
            try:
                z = self._predict(pack, graph)
                if i == 0 and batch > 1:
                    single = self._predict(pack[:1], False)
                    if np.max(np.abs(single[0] - z[0])) > 1e-6:
                        batch //= 2
                        continue
            except (RuntimeError, ArithmeticError) as error:
                if graph:
                    self.graph = None
                    graph = False
                    continue
                if not isinstance(error, torch.cuda.OutOfMemoryError) or batch == 1:
                    raise
                batch //= 2
                continue
            for start, values in zip(indices, z):
                total[start:start+size] += values
                count[start:start+size] += 1
            i += len(indices)
        return total / count

    @torch.inference_mode()
    def score(self, x):
        raw = []
        for d in RATES:
            if d == 1:
                pooled = x
            else:
                starts = np.arange(0, len(x), d)
                ends = np.minimum(starts + d, len(x))
                sums = np.add.reduceat(x, starts, axis=0, dtype=np.float64)
                pooled = (sums / (ends - starts)[:, None]).astype(np.float32)
            raw.append(self.view(pooled))
        result = support_scores(x, calibrate(raw), device=self.device)
        if not np.isfinite(result).all():
            raise FloatingPointError("MR-TRACE(ZS) returned nonfinite scores")
        return result


@lru_cache(maxsize=1)
def _load(device, checkpoint, univariate):
    return _Reader(device, checkpoint, univariate)


def load_reader(device, checkpoint, univariate):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return _load(device, checkpoint or os.environ.get("MR_TRACE_WEIGHTS"), univariate)


def score(x, *, device="auto", checkpoint=None):
    """Score a finite [T] or [T, C] array and return float64 scores of shape [T]."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty, finite [time, channels] array")
    return load_reader(device, checkpoint, x.shape[1] == 1).score(x)


class MR_TRACE(BaseDetector):
    """Frozen MR-TRACE(ZS). One continuous anomaly score per input timestamp."""
    def __init__(self, device="auto", checkpoint=None):
        super().__init__()
        self.device = device
        self.checkpoint = checkpoint

    def decision_function(self, X):
        return score(X, device=self.device, checkpoint=self.checkpoint)

    def fit(self, X, y=None):
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self
