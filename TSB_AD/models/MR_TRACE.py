"""MR-TRACE(ZS) for the multivariate TSB-AD benchmark."""
from functools import lru_cache

import numpy as np
import torch

from .base import BaseDetector
from ._mr_trace import build_model, normalize_windows
from ._mr_trace_weights import load_weights


SCALES = (1, 2, 4, 8, 16, 32)


def _restore(logits, centers, length, d):
    """Max-pool logits over [c - 6d, c + 6d) for each block center c."""
    if d == 1:
        return logits
    # Integer samples with the same contributing blocks share one maximum.
    cuts = np.unique(np.clip(np.ceil(np.r_[0, centers - 6*d, centers + 6*d, length]),
                             0, length).astype(np.int64))
    left = np.searchsorted(centers, cuts[:-1] - 6*d, side="right")
    right = np.searchsorted(centers, cuts[:-1] + 6*d, side="right")
    out = logits[left]
    for offset in range(1, int((right - left).max())):
        idx = left + offset
        np.maximum(out, logits[np.minimum(idx, len(logits)-1)], out=out, where=idx < right)
    return np.repeat(out, np.diff(cuts))


def _block_stats(x):
    """Peak and log moments of exp(x), shifted for extreme logits."""
    peak = x.max()
    offset = peak if abs(peak) >= 300 else 0.
    u = np.exp(x - offset)
    return peak, offset + np.log(u.mean()), 2 * offset + np.log((u * u).mean())


def _softplus(x):
    return np.log1p(np.exp(x)) if np.max(x) < 700 else np.logaddexp(0., x)


def _fuse(z):
    """Combine six aligned logit streams using only the input series."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] != len(SCALES) or not z.shape[1] or not np.isfinite(z).all():
        raise ValueError("Expected six finite, nonempty logit streams")

    # Require a full detector window per block on the original scale grid.
    blocks = 8
    scales = np.asarray(SCALES)
    valid = (z.shape[1] + scales - 1) // scales >= blocks * 2048
    stats = np.zeros((len(scales), 3))
    for i in np.flatnonzero(valid):
        parts = np.array_split(z[i], blocks)
        stats[i] = np.median([_block_stats(part) for part in parts], axis=0)

    log_mean = stats[valid, 1]
    if log_mean.size and (log_mean.max() > 700 or np.exp(log_mean).mean() > 1.):
        # Leave unsupported scales untouched and relax the penalty above the peak.
        peak = stats[:, 0, None]
        energy = (_softplus(stats[:, 2]) * valid)[:, None]
        discount = np.exp(-np.maximum(0., z - peak))
        adjusted = z - np.maximum(0., peak) - energy * discount
        return _softplus(adjusted).mean(axis=0)

    # Limit unusually wide streams, then half-weight the two extreme scores.
    sd = z.std(axis=1)
    scale = np.maximum(1., sd / max(float(np.median(sd)), 1e-10))
    scores = np.sort(_softplus(z / scale[:, None]), axis=0)
    return (scores[1:-1].sum(axis=0) + .5 * (scores[0] + scores[-1])) / 5.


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
        aligned = np.empty((len(SCALES), n), dtype=np.float64)
        for i, d in enumerate(SCALES):
            starts = np.arange(0, n, d)
            ends = np.minimum(starts + d, n)
            centers = (starts + ends - 1) * 0.5
            if d == 1:
                pooled = x
            else:
                sums = np.add.reduceat(x, starts, axis=0, dtype=np.float64)
                pooled = (sums / (ends - starts)[:, None]).astype(np.float32)
            aligned[i] = _restore(self.view(pooled), centers, n, d)
        result = _fuse(aligned)
        if not np.isfinite(result).all():
            raise FloatingPointError("MR-TRACE(ZS) returned nonfinite scores")
        return result


@lru_cache(maxsize=1)
def _reader(device, checkpoint):
    return _Reader(device, checkpoint)


class MR_TRACE(BaseDetector):
    """Frozen MR-TRACE(ZS). One continuous anomaly score per input timestamp."""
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
