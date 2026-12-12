"""Frozen SRSA-256 anomaly detector, pretrained on synthetic multivariate windows."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from .base import BaseDetector
from .srsa_inference.model import AnomalyModel


WEIGHTS_URL = (
    "https://huggingface.co/ayumurephael/SRSA-256-step16000/resolve/"
    "ae5837d89e66a0e1d1acc34e2209f7302ab606cf/srsa-256-step16000.pt"
)
WEIGHTS_SHA256 = "7349e86b9149233ec79e866035c85e32c636153a00181fe5634f934fb174f7aa"


def _digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _checkpoint(path):
    local = path or os.environ.get("TSB_AD_SRSA_WEIGHTS")
    if local is not None:
        target = Path(local).expanduser()
    else:
        directory = Path(torch.hub.get_dir()) / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / ("srsa-256-step16000-" + WEIGHTS_SHA256[:12] + ".pt")
        if not target.exists():
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                temp = Path(stream.name)
            try:
                torch.hub.download_url_to_file(WEIGHTS_URL, str(temp), hash_prefix=WEIGHTS_SHA256)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
    if _digest(target) != WEIGHTS_SHA256:
        raise ValueError(f"SRSA step-16000 checkpoint SHA-256 mismatch: {target}")
    return target


def _series(data):
    values = np.asarray(data, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("SRSA expects a nonempty [time, channels] array")
    return values


def _block_view(values, resolution):
    starts = np.arange(0, len(values), resolution)
    stops = np.minimum(starts + resolution, len(values))
    centers = (starts + stops - 1) / 2
    if resolution == 1:
        return values, centers
    finite = np.isfinite(values)
    sums = np.add.reduceat(np.where(finite, values, 0), starts, axis=0, dtype=np.float64)
    counts = np.add.reduceat(finite, starts, axis=0, dtype=np.int64)
    pooled = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    return pooled.astype(np.float32), centers


def _normalize_window(window):
    finite = np.isfinite(window)
    if finite.all():
        quartiles = np.quantile(window, [.25, .5, .75], axis=0)
    else:
        quartiles = np.zeros((3, window.shape[1]))
        for channel in np.flatnonzero(finite.any(axis=0)):
            quartiles[:, channel] = np.quantile(window[finite[:, channel], channel], [.25, .5, .75])
    center = quartiles[1].astype(np.float32)
    spread = quartiles[2] - quartiles[0]
    scale = np.where(spread >= 1e-3, np.maximum(1e-3, spread / 1.349), 1.).astype(np.float32)
    clean = np.where(finite, window, center)
    return np.clip((clean - center) / scale, -30., 30.), finite


def _starts(length, window_size, step_size):
    last = max(0, length - window_size)
    positions = list(range(0, last + 1, step_size))
    if positions[-1] != last:
        positions.append(last)
    return positions


class SRSA(BaseDetector):
    """Offline six-resolution Softplus readout of the frozen SRSA-256 anomaly head."""

    resolutions = (1, 2, 4, 8, 16, 32)

    def __init__(self, window_size=2048, step_size=512, device=None, checkpoint_path=None):
        super().__init__()
        if (type(window_size) is not int or type(step_size) is not int
                or not 0 < step_size <= window_size):
            raise ValueError("Expected integer 0 < step_size <= window_size")
        self.window_size = window_size
        self.step_size = step_size
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("SRSA supports CPU and CUDA inference")
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        state = torch.load(_checkpoint(checkpoint_path), map_location="cpu", weights_only=True)
        config = state["model_config"]
        if (state["step"] != 16000 or config["architecture_id"] != "dual-stream-srsa-v1"
                or config["system"] != "F" or config["stream_width"] != 256):
            raise ValueError("Expected the released SRSA-256 step-16000 model")
        net = AnomalyModel(SimpleNamespace(**config, final_width=2 * config["stream_width"]))
        # The release also contains the root and reconstruction heads.
        anomaly_weights = {
            key: tensor for key, tensor in state["model"].items()
            if not (key.startswith(("root_", "reconstructor.")) or key == "mask_embedding")
        }
        net.load_state_dict(anomaly_weights, strict=True)
        self.model = net.to(self.device).eval()
        self.model.requires_grad_(False)

    def fit(self, X, y=None):
        """Score one observation matrix with the released, frozen parameters."""
        self.decision_scores_ = self.decision_function(X)
        return self

    def _predict_batch(self, windows):
        values, masks = zip(*windows)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(values))).to(self.device)
        observed = torch.from_numpy(np.ascontiguousarray(np.stack(masks))).to(self.device)
        batch, width, channels = x.shape
        clock = torch.arange(width, device=self.device, dtype=torch.float64).expand(batch, -1)
        active = torch.ones((batch, channels), device=self.device, dtype=torch.bool)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            logits, valid = self.model(x, observed, clock, active)
        logits = logits.float().cpu().numpy()
        valid = valid.cpu().numpy()
        if not np.isfinite(logits[valid]).all():
            raise ValueError("SRSA produced a nonfinite anomaly logit")
        return logits, valid

    def _view_logits(self, view):
        width = min(self.window_size, len(view))
        starts = _starts(len(view), width, self.step_size)
        total = np.zeros(len(view), dtype=np.float64)
        count = np.zeros(len(view), dtype=np.int32)
        batch = min(12, max(1, 88 // view.shape[1]), len(starts)) if self.bf16 else 1
        offset = 0
        while offset < len(starts):
            positions = starts[offset:offset + batch]
            windows = [_normalize_window(view[t:t + width]) for t in positions]
            # Keep the same matrix shapes in the final, partially filled batch.
            windows.extend([windows[-1]] * (batch - len(windows)))
            try:
                logits, valid = self._predict_batch(windows)
                if offset == 0 and batch > 1:
                    single, _ = self._predict_batch(windows[:1])
                    if np.max(np.abs(single[0] - logits[0])) > 1e-6:
                        batch = max(1, batch // 2)
                        continue
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch // 2)
                continue
            for start, z, ok in zip(positions, logits, valid):
                total[start:start + width] += np.where(ok, z, 0.)
                count[start:start + width] += ok
            offset += len(positions)
        return np.divide(total, count, out=np.zeros_like(total), where=count > 0)

    @torch.inference_mode()
    def decision_function(self, X):
        values = _series(X)
        clock = np.arange(len(values))
        total = np.zeros(len(values), dtype=np.float64)
        for resolution in self.resolutions:
            view, centers = _block_view(values, resolution)
            aligned = np.interp(clock, centers, self._view_logits(view))
            total += np.logaddexp(0., aligned)
        scores = total / len(self.resolutions)
        return np.where(np.isfinite(values).any(axis=1), scores, 0.)
