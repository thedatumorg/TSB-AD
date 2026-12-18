"""MR-TRACE for the multivariate TSB-AD benchmark."""
from functools import lru_cache

import numpy as np
import torch

from .base import BaseDetector
from ._mr_trace import build_model, normalize_windows
from ._mr_trace_weights import load_weights


def _restore(logits, centers, length, d):
    """Activate on the native grid. Cover [c - 6d, c + 6d) for each block center c."""
    scores = np.logaddexp(0., logits)
    if d == 1:
        return scores
    # Integer samples with the same contributing blocks share one maximum.
    cuts = np.unique(np.clip(np.ceil(np.r_[0, centers - 6*d, centers + 6*d, length]),
                             0, length).astype(np.int64))
    left = np.searchsorted(centers, cuts[:-1] - 6*d, side="right")
    right = np.searchsorted(centers, cuts[:-1] + 6*d, side="right")
    out = scores[left]
    for offset in range(1, int((right - left).max())):
        idx = left + offset
        np.maximum(out, scores[np.minimum(idx, len(scores)-1)], out=out, where=idx < right)
    return np.repeat(out, np.diff(cuts))


class _Reader:
    def __init__(self, device, checkpoint):
        self.device = torch.device(device)
        self.model = build_model(load_weights(checkpoint)).to(self.device)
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
        n = len(x)
        result = np.zeros(n, dtype=np.float64)
        for d in (1, 2, 4, 8, 16, 32):
            starts = np.arange(0, n, d)
            ends = np.minimum(starts + d, n)
            centers = (starts + ends - 1) * 0.5
            if d == 1:
                pooled = x
            else:
                sums = np.add.reduceat(x, starts, axis=0, dtype=np.float64)
                pooled = (sums / (ends - starts)[:, None]).astype(np.float32)
            result += _restore(self.view(pooled), centers, n, d)
        if not np.isfinite(result).all():
            raise FloatingPointError("MR-TRACE returned nonfinite scores")
        return result / 6


@lru_cache(maxsize=1)
def _reader(device, checkpoint):
    return _Reader(device, checkpoint)


class MR_TRACE(BaseDetector):
    """Frozen MR-TRACE. One continuous anomaly score per input timestamp."""
    def __init__(self, device="auto", checkpoint=None):
        super().__init__()
        self.device = device
        self.checkpoint = checkpoint

    def decision_function(self, X):
        x = np.asarray(X, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or min(x.shape) < 1 or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty, finite [time, channels] array")
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return _reader(device, self.checkpoint).score(x)

    def fit(self, X, y=None):
        self.decision_scores_ = self.decision_function(X)
        self._process_decision_scores()
        return self
