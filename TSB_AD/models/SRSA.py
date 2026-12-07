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


def _normalizer(prefix):
    center = np.zeros(prefix.shape[1], dtype=np.float32)
    scale = np.ones_like(center)
    for index in range(len(center)):
        values = prefix[:, index]
        values = values[np.isfinite(values)]
        if values.size:
            low, center[index], high = np.quantile(values, [0.25, 0.5, 0.75])
            if high - low >= 1e-3:
                scale[index] = max(1e-3, (high - low) / 1.349)
    return center, scale


def _starts(length, window_size, step_size):
    last = max(0, length - window_size)
    positions = list(range(0, last + 1, step_size))
    if positions[-1] != last:
        positions.append(last)
    return positions


class SRSA(BaseDetector):
    """Calibrate robust scaling on the benchmark prefix and score the whole input.

    The 16,000-step network stays frozen. CUDA devices with compute capability
    8.0 or newer use BF16 matrix multiplications with FP32 residuals, as in
    the H100 evaluation. CPU and older CUDA devices use FP32.
    """

    def __init__(self, window_size=2048, step_size=512, device=None, checkpoint_path=None):
        super().__init__()
        if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 5):
            raise RuntimeError("SRSA requires PyTorch >= 2.5; install TSB_AD[srsa]")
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
        self.stats = None

    def fit(self, X, y=None):
        """Fit channel medians/IQRs only on the supplied filename-defined prefix."""
        self._fit_data = _series(X).copy()
        self.stats = _normalizer(self._fit_data)
        self._fit_scores = None
        return self

    @property
    def decision_scores_(self):
        """One score per calibration row, computed only when requested."""
        if self.stats is None:
            raise AttributeError("Call fit before reading decision_scores_")
        if self._fit_scores is None:
            self._fit_scores = self.decision_function(self._fit_data)
            self._fit_data = None
        return self._fit_scores

    @torch.inference_mode()
    def decision_function(self, X):
        if self.stats is None:
            raise RuntimeError("Call fit(data_train) on the calibration prefix first")
        values = _series(X)
        center, scale = self.stats
        length, channels = values.shape
        if channels != len(center):
            raise ValueError("Calibration and scoring channel dimensions differ")
        observed = np.isfinite(values)
        values = np.where(observed, np.clip((values - center) / scale, -30, 30), 0)
        width = min(length, self.window_size)
        clock = torch.arange(width, device=self.device, dtype=torch.float64).unsqueeze(0)
        active = torch.ones((1, channels), device=self.device, dtype=torch.bool)
        total = np.zeros(length, dtype=np.float64)
        count = np.zeros(length, dtype=np.int32)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            for start in _starts(length, self.window_size, self.step_size):
                region = slice(start, start + width)
                x = torch.from_numpy(np.ascontiguousarray(values[region])).unsqueeze(0).to(self.device)
                mask = torch.from_numpy(np.ascontiguousarray(observed[region])).unsqueeze(0).to(self.device)
                logits, valid = self.model(x, mask, clock, active)
                logits = logits[0].float().cpu().numpy()
                valid = valid[0].cpu().numpy()
                if not np.isfinite(logits[valid]).all():
                    raise ValueError("SRSA produced a nonfinite anomaly logit")
                total[region] += np.where(valid, logits, 0)
                count[region] += valid
        mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        return np.where(count > 0, 1 / (1 + np.exp(-np.clip(mean, -700, 700))), 0)
