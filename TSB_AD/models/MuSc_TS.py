"""
MuSc_TS: zero-shot hybrid of a CLIP vision detector and a raw-value discord channel.

Setting: unsupervised pool (it fits and scores the same series). It does not use the train prefix, the labels, the file name
or any training on time-series data; nothing is fitted on any data and there is no randomness. It uses frozen, pretrained
CLIP ViT-B/16 image weights (OpenAI, via open_clip), so it is a pretrained (zero-shot) detector, like MOMENT_ZS: the weights
were trained on natural images and text, never on time series. One global configuration (module constants below).

Method (three parts, all constants frozen):
1. Vision channel (v2-vision). The series is detrended and min-max scaled; sliding windows (step = window / 4) are drawn as
   line plots (224 x 224) and encoded by CLIP ViT-B/16 (final-layer patch tokens plus 3x3 and 2x2 pooled regions). Every
   window is scored by mutual scoring against time-separated windows of the same series (no-overlap exclusion zone plus
   margin, at most 64 evenly spaced references, global matching, mean of the lowest 30% of the cosine distances), per scale;
   the three scales are combined, upsampled, stitched over windows (mean of the top 25% per column) and aligned to the
   series. Series with fewer than 40 windows at window 240 are also scored at window 60 and the two scores are fused
   (robust-z, max). The score is then smoothed with widths 1, 8, 32 and 128, each robust-z scaled, and the pointwise max
   is taken.
2. Raw channel (R4). Exact stride-1 1-NN discord on the min-max scaled raw values: window w = min(max(p, 8), n) with p the
   period from find_length_rank; d(i) = Euclidean distance to the nearest window j with |i - j| >= w; the window scores are
   spread to the points they cover (mean over the covering windows) and min-max scaled.
3. Fusion (ATM99, asymmetric tail match): both channels are cleaned, centred on their median and scaled by the vision
   channel's 99th-percentile excess (the raw channel is never given more height than the vision channel's), clipped to
   [0, 3] and averaged with weights 2 : 1 (vision : raw).

Frozen configuration hashes: hybrid 7d6f5c604eb8, vision 88504be54dcb, raw 810bd079e912 (see `FROZEN`).

Portions adapted from VLM4TS (https://github.com/ZLHe0/VLM4TS, commit 8ab8c16414eb2c1a861dfc3e76f458180035a879), released under the MIT License per its README; Copyright (c) 2025 Zelin He, Sarah Alnegheimish, Matthew Reimherr.
Mutual scoring adapted from MuSc (https://github.com/xrli-U/MuSc), MIT License, Copyright (c) 2024 Xurui Li.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Requires `open_clip_torch` (imported lazily, together with torch) in addition to the repository requirements.
License of this file: Apache-2.0 for the parts written for this repository; the notices above apply to the adapted portions.
"""
import hashlib
import json
import logging
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np

from .base import BaseDetector

logger = logging.getLogger(__name__)

# Frozen configuration: hashes of the three components (the hybrid hash is recomputed by `hybrid_config_hash`, the raw-channel
# hash by `RawKnnConfig.config_hash`; the vision hash names the v2-vision configuration of the method description above).
FROZEN = {"hybrid": "7d6f5c604eb8", "vision": "88504be54dcb", "raw": "810bd079e912", "mode": "hyb_atm", "w_v": 2, "w_r": 1}

# ------------------------------------------------------------------ vision constants (frozen)
WINDOW_BASES = (240, 60)          # window sizes in points; the second only for short series
SHORT_WINDOWS = 40                # "short": fewer than this many windows at window 240
MAX_WINDOWS = 2000                # longer series use a larger window (nothing is truncated)
WINDOW_STEP_RATIO = 4.0
AGG_PERCENT = 0.25
IMAGE_SIZE = (224, 224)
PATCH_SIZE = 16
DPI = 100
BATCH_SIZE = 20
LARGE_REGION = 3                  # patches per side of the large pooled region
MID_REGION = 2                    # patches per side of the mid pooled region
GRID_W = IMAGE_SIZE[1] // PATCH_SIZE
MUTUAL = {"frac": 0.3, "margin": 1, "max_refs": 64, "min_refs": 10, "chunk": 16}   # band 'global', agg 'lowest', exclusion zone on
WIDTHS = (1, 8, 32, 128)
CLIP_MODEL = "ViT-B-16"
SPILL_BYTES = 6 * 1024 ** 3       # stored encodings beyond this stay on the CPU

# ------------------------------------------------------------------ raw channel (R4) constants (frozen)
EPS = 1e-12
FLR_SOURCE = "TSB-AD 3b0df93f TSB_AD/utils/slidingWindows.py::find_length_rank (new rule)"


# ====================================================================== R4 (raw discord channel)
def find_length_rank(data, rank=1):
    """determine sliding window (period) based on ACF (the new-rule function of TSB-AD, body unchanged)"""
    from scipy.signal import argrelextrema
    from statsmodels.tsa.stattools import acf
    data = data.squeeze()
    if len(data.shape) > 1:
        return 0
    if rank == 0:
        return 1
    data = data[:min(20000, len(data))]

    base = 3
    auto_corr = acf(data, nlags=400, fft=True)[base:]

    local_max = argrelextrema(auto_corr, np.greater)[0]

    try:
        sorted_local_max = np.argsort([auto_corr[lcm] for lcm in local_max])[::-1]    # Ascending order
        max_local_max = sorted_local_max[0]     # Default
        if rank == 1:
            max_local_max = sorted_local_max[0]
        if rank == 2:
            for i in sorted_local_max[1:]:
                if i > sorted_local_max[0]:
                    max_local_max = i
                    break
        if rank == 3:
            for i in sorted_local_max[1:]:
                if i > sorted_local_max[0]:
                    id_tmp = i
                    break
            for i in sorted_local_max[id_tmp:]:
                if i > sorted_local_max[id_tmp]:
                    max_local_max = i
                    break

        final_period = local_max[max_local_max] + base
        if final_period > 300:
            return 125
        return final_period
    except Exception:
        return 125


@dataclass(frozen=True)
class RawKnnConfig:
    k: int = 1
    excl: str = "w"
    min_window: int = 8
    rule: str = "new"
    recompute: int = 256

    def config_hash(self):
        d = {**asdict(self), "flr_source": FLR_SOURCE, "kernel": "numba exact stride-1 self-join v1", "norm": "minmax float64, eps 1e-12"}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def hybrid_config_hash(mode, r4, v2, w_v):
    """first 12 hex of the sha256 of the canonical JSON {mode, r4, v2, w_v}"""
    return hashlib.sha256(json.dumps({"mode": mode, "r4": r4, "v2": v2, "w_v": w_v}, sort_keys=True).encode()).hexdigest()[:12]


def minmax(p):
    return (p - p.min()) / (p.max() - p.min() + EPS)


def _fill_nan(s):
    top = np.nanmax(s) if np.isfinite(s).any() else 0.0
    return np.where(np.isnan(s), top, s)


def spread(starts, s, w, n):
    """mean of the window scores over the windows covering each point; an uncovered tail takes the nearest earlier covered value"""
    acc = np.zeros(n + 1)
    cnt = np.zeros(n + 1)
    np.add.at(acc, starts, s)
    np.add.at(acc, starts + w, -s)
    np.add.at(cnt, starts, 1.0)
    np.add.at(cnt, starts + w, -1.0)
    acc, cnt = np.cumsum(acc)[:n], np.rint(np.cumsum(cnt)[:n])
    cov = cnt > 0
    out = np.where(cov, acc / np.maximum(cnt, 1), np.nan)
    idx = np.where(cov, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    return out[idx]


_kern = None


def _kernel():
    global _kern
    if _kern is not None:
        return _kern
    from numba import njit        # numba arrives with stumpy (a repository requirement)

    @njit(cache=False)
    def nn_selfjoin(x, m, excl, recompute):
        """exact 1-NN squared distance and index per window; pairs with |i - j| < excl are never compared"""
        nw = x.shape[0] - m + 1
        Dk = np.full(nw, np.inf)
        Ik = np.full(nw, -1, np.int64)
        for g in range(excl, nw):
            L = nw - g
            for b0 in range(0, L, recompute):
                b1 = min(b0 + recompute, L)
                d = 0.0
                for t in range(m):                          # exact restart of the running sum every `recompute` steps
                    df = x[b0 + t] - x[b0 + g + t]
                    d += df * df
                for i in range(b0, b1):
                    if i > b0:
                        a = x[i - 1] - x[i - 1 + g]
                        c = x[i + m - 1] - x[i + m - 1 + g]
                        d += c * c - a * a
                    dv = d if d > 0.0 else 0.0
                    j = i + g
                    if dv < Dk[i]:
                        Dk[i] = dv
                        Ik[i] = j
                    if dv < Dk[j]:
                        Dk[j] = dv
                        Ik[j] = i
        return Dk, Ik

    _kern = nn_selfjoin
    return _kern


def window_length(values, cfg=RawKnnConfig()):
    x = np.asarray(values, float).ravel()
    p = int(find_length_rank(x.reshape(-1, 1), rank=1))
    return p, min(max(p, cfg.min_window), len(x))


def window_nn(x, w, recompute=256):
    """exact 1-NN distance (sqrt, inf where no window is admissible) and neighbour index for every stride-1 window of the min-maxed series x"""
    Dk, Ik = _kernel()(np.ascontiguousarray(x, dtype=np.float64), int(w), int(w), int(recompute))
    return np.sqrt(Dk), Ik


def raw_knn_scores(values, cfg=RawKnnConfig()):
    """R4 point scores (length n, in [0, 1]) and an info dict (w, p, n_windows, runtime_s, config_hash)."""
    X = np.asarray(values, float).ravel()
    if not np.isfinite(X).all():
        raise ValueError("R4 input has non-finite values")
    t0 = time.time()
    n = len(X)
    x = minmax(X)
    p, w = window_length(X, cfg)
    nw = n - w + 1
    d, _ = window_nn(x, w, cfg.recompute)
    s = _fill_nan(np.where(np.isfinite(d), d, np.nan))
    out = minmax(spread(np.arange(0, nw), s, w, n))
    return out, {"w": int(w), "p": int(p), "n_windows": int(nw), "runtime_s": time.time() - t0, "config_hash": cfg.config_hash()}


# ====================================================================== fusion (v2 scale/width fusion and ATM99)
def robust_z(x):
    x = np.nan_to_num(np.asarray(x, dtype=float))
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0:
        return np.zeros_like(x)
    return (x - med) / iqr


def fuse(parts, mode="max", weights=None):
    """parts: list of equal-length score vectors; each is robustly z-scored, then combined by 'max' or a weighted mean."""
    Z = np.stack([robust_z(p) for p in parts])
    if mode == "max":
        return Z.max(axis=0)
    w = np.asarray(weights if weights is not None else np.ones(len(parts)), dtype=float)
    return (Z * (w / w.sum())[:, None]).sum(axis=0)


def is_short(n_windows_240):
    return int(n_windows_240) < SHORT_WINDOWS


def fuse_scales(score_240, score_short):
    """each scale robustly z-scored, fused by max with the window-240 score"""
    return fuse([score_240, score_short], "max")


def smooth(x, width):
    """centred moving average of `width` points (edges: nearest value); width 1 returns the input unchanged"""
    x = np.asarray(x, dtype=float)
    if int(width) <= 1:
        return x.copy()
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(x, size=int(width), mode="nearest")


def multi_width(x, widths=WIDTHS):
    """the point score smoothed with each width, every smoothed score robustly z-scored, then the pointwise max"""
    return fuse([smooth(x, w) for w in widths], "max")


def v2_pipeline(g240, g60=None):
    """v2-vision: scale fusion on short series (g60 not None), then multi-width smoothing"""
    s = g240
    if g60 is not None:
        s = fuse_scales(g240, g60)
    return multi_width(s)


ATM_EPS = 1e-12
ATM_FALLBACK_Q = (0.99, 0.999, 1.0)
ATM_CAP_LO, ATM_CAP_HI = 0.0, 3.0


def _atm_clean(x):
    """NaN -> median of the finite values; +-inf -> finite max / min; no finite value -> zeros"""
    x = np.asarray(x, dtype=np.float64).ravel()
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    xf = x[fin]
    x = np.where(np.isnan(x), np.median(xf), x)
    return np.clip(x, xf.min(), xf.max())


def _tail_excess(x):
    """(median, D): D = Q_q(x) - median for the first q in (0.99, 0.999, 1.0) with D > 1e-12 (numpy 'linear' quantiles); D = 0 if x is constant"""
    med = float(np.median(x))
    for q in ATM_FALLBACK_Q:
        d = float(np.quantile(x, q)) - med
        if d > ATM_EPS:
            return med, d
    return med, 0.0


def _iqr(x):
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return float(q3 - q1)


def atm_normalise(v2, raw):
    """Asymmetric tail match: t_v, t_r in units of v2's 99th-percentile excess (the raw tail is never given more height than v2's), and the branch taken"""
    v, r = _atm_clean(v2), _atm_clean(raw)
    med_v, D_v = _tail_excess(v)
    med_r, D_r = _tail_excess(r)
    t_v = (v - med_v) / D_v if D_v > 0 else np.zeros_like(v)
    iqr_v, iqr_r = _iqr(v), _iqr(r)
    if D_v > 0 and iqr_v > ATM_EPS:
        rho_v = D_v / iqr_v
        denom = max(D_r, rho_v * iqr_r)
        branch = "matched" if D_r > rho_v * iqr_r else "robust_z"
    else:
        denom, branch = D_r, "v2_iqr0"
    t_r = (r - med_r) / denom if denom > ATM_EPS else np.zeros_like(r)
    return t_v, t_r, branch


def atm99(v2, raw, w_v, w_r=1):
    """F = (w_v a + w_r b) / (w_v + w_r) with a, b = the tail-matched channels clipped to [0, 3]. Returns (F, a, b, branch)."""
    t_v, t_r, branch = atm_normalise(v2, raw)
    a, b = np.clip(t_v, ATM_CAP_LO, ATM_CAP_HI), np.clip(t_r, ATM_CAP_LO, ATM_CAP_HI)
    return (w_v * a + w_r * b) / (w_v + w_r), a, b, branch


def hybrid_scores(g240, g60, raw, w_v=FROZEN["w_v"]):
    """v2-vision on the two vision scores fused with the raw channel (ATM99)"""
    return atm99(v2_pipeline(g240, g60), raw, w_v)[0]


# ====================================================================== vision channel
def n_windows_for(T, ws, ratio=WINDOW_STEP_RATIO):
    """number of windows (step = int(window / ratio))"""
    return int((T - ws) / int(ws / ratio)) + 1


def window_for_length(T, base, max_windows=MAX_WINDOWS):
    """smallest window >= base (step = int(window / 4)) with at most max_windows windows"""
    ws = max(int(base), int(np.ceil(4.0 * T / (max_windows + 3))))
    while n_windows_for(T, ws) > max_windows:
        ws += 1
    return int(ws)


def preprocess_time_series(time_series):
    """detrend and min-max standardise (constant series -> zeros)"""
    from scipy.signal import detrend
    ts = np.array(time_series, dtype=float)
    ts_detrended = detrend(ts)
    ts_min = np.min(ts_detrended)
    ts_max = np.max(ts_detrended)
    if ts_max - ts_min > 0:
        return (ts_detrended - ts_min) / (ts_max - ts_min)
    return np.zeros_like(ts_detrended)


def draw_image(time_series, time_points, image_size=IMAGE_SIZE, dpi=DPI):
    """line plot of one window as a float32 [3, H, W] array in [0, 1] (black line, y-axis (0, 1), no ticks, frame on)"""
    import matplotlib.pyplot as plt
    from io import BytesIO
    from PIL import Image
    time_series = np.array(time_series, dtype=float)
    time_points = np.array(time_points, dtype=float)
    plt.figure(figsize=(image_size[1] / dpi, image_size[0] / dpi), dpi=dpi)
    plt.plot(time_points, time_series, linestyle="-", linewidth=1, marker="*", markersize=0.1, color="black")
    plt.ylim((0, 1))
    plt.xticks([])
    plt.yticks([])
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    buf = BytesIO()
    plt.savefig(buf, format="png", pad_inches=0)
    plt.close()
    buf.seek(0)
    arr = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)).astype(np.float32) / np.float32(255.0)     # same arithmetic as torchvision ToTensor


def draw_windowed_images(time_series, window_size, step_size):
    """[num_windows, 3, H, W] float32, or None if the series is shorter than one window"""
    time_points = np.arange(len(time_series))
    imgs = []
    for start in range(0, len(time_series) - window_size + 1, step_size):
        end = start + window_size
        imgs.append(draw_image(time_series[start:end], time_points[start:end]))
    if len(imgs) == 0:
        warnings.warn("No windowed images were generated.")
        return None
    return np.stack(imgs)


def _patch_scale_mask(kernel_patches, patch_num_h, patch_num_w):
    """[L, G] member patch ids of every pooled region (stride one patch)"""
    import torch
    idx_board = torch.arange(0, patch_num_h * patch_num_w, dtype=torch.float32).reshape((1, 1, patch_num_h, patch_num_w))
    return torch.nn.functional.unfold(idx_board, kernel_size=kernel_patches, stride=1).squeeze(0)


def pool_tokens_vectorized(mask, tokens):
    idx = mask.long().to(tokens.device).T                       # [G, L]
    return tokens[:, idx].mean(dim=2)                           # [B, G, L, D] -> [B, G, D]


_CLIP = {}


def _load_clip(device):
    key = str(device)
    if key not in _CLIP:
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL, pretrained="openai", vision_cfg={"output_tokens": True})
        model = model.to(device)
        model.eval()
        _CLIP[key] = model
    return _CLIP[key]


def select_references(starts, w, window, step, cfg):
    """Reference window indices for window w and whether the fallback was needed. Deterministic. Eligible = |start_j - start_w| >= window + margin * step."""
    starts = np.asarray(starts)
    others = np.array([j for j in range(len(starts)) if j != w], dtype=int)
    if len(others) == 0:
        return others, False
    dist = np.abs(starts[others] - starts[w])
    elig = others[dist >= window + cfg["margin"] * step]
    if len(elig) > cfg["max_refs"]:                                                    # evenly spaced over time
        pick = np.unique(np.round(np.linspace(0, len(elig) - 1, cfg["max_refs"])).astype(int))
        elig = elig[pick]
    fallback = False
    if len(elig) < cfg["min_refs"]:
        fallback = True
        far = others[np.argsort(-dist, kind="stable")][: min(cfg["min_refs"], len(others))]   # farthest in time first
        elig = np.sort(np.union1d(elig, far))
    return elig, fallback


def _aggregate_lowest(D, frac):
    """D [R, P] distances with +inf for 'no eligible position'. -> [P]: mean of the lowest max(1, floor(frac * #valid)) values (0 where no valid reference)"""
    import torch
    valid = torch.isfinite(D)
    n_valid = valid.sum(dim=0)
    srt, _ = torch.sort(D, dim=0)                                           # ascending; inf last
    k = torch.clamp(torch.floor(frac * n_valid.float()).long(), min=1)
    take = torch.arange(D.shape[0], device=D.device).unsqueeze(1) < k.unsqueeze(0)
    s = (srt.masked_fill(~torch.isfinite(srt), 0.0) * take).sum(dim=0) / k
    return torch.where(n_valid > 0, s, torch.zeros_like(s))


def mutual_scores(feats, starts, window, step, cfg=MUTUAL):
    """Mutual scores [W, P] for every window and position (global band: any position of a reference window matches; cosine distance).
    feats: [W, P, D]; starts: window start positions (points)."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        W, P, _ = feats.shape
        dev = feats.device
        f = F.normalize(feats.float(), dim=-1)
        out = torch.zeros(W, P, device=dev)
        for w in range(W):
            refs, _fb = select_references(starts, w, window, step, cfg)
            if len(refs) == 0:
                continue
            q = f[w]                                                            # [P, D]
            Ds = []
            for s in range(0, len(refs), cfg["chunk"]):
                ri = torch.as_tensor(refs[s:s + cfg["chunk"]], device=dev)
                Fr = f[ri]                                                      # [r, Q, D]
                d = 1.0 - torch.einsum("pd,rqd->rpq", q, Fr)
                dm, _ = d.min(dim=2)
                Ds.append(dm)                                                   # [r, P]
            out[w] = _aggregate_lowest(torch.cat(Ds, dim=0), cfg["frac"])
        return out


def harmonic_aggregation(score_size, similarity, mask):
    """the score of patch idx is the harmonic mean of the scores of the regions that contain it (the original matches `idx + 1`
    against the 0-based region member ids; that off-by-one is preserved on purpose). Patches contained in no region give 0/0 = NaN."""
    import torch
    b, h, w = score_size
    hw = h * w
    similarity = similarity.double()
    members = mask.T.long().to(similarity.device)                         # [G, L]: member ids of each region
    G, L = members.shape
    patch = members - 1
    ok = (patch >= 0) & (patch < hw)
    M = torch.zeros(hw, G, dtype=torch.bool, device=similarity.device)
    gi = torch.arange(G, device=similarity.device).unsqueeze(1).expand(G, L)
    M[patch[ok], gi[ok]] = True                                           # [hw, G] membership of patch in region
    inv = (1.0 / similarity).unsqueeze(2)                                 # [b, G, 1]
    zero = torch.zeros((), dtype=inv.dtype, device=inv.device)
    sum_num = M.sum(dim=1).double().unsqueeze(0)                          # [1, hw]
    use = M.T.unsqueeze(0)                                                # [1, G, hw]
    harmonic_sum = torch.where(use, inv, zero).sum(dim=1)                 # [b, hw]
    score = sum_num / harmonic_sum
    return score.view(b, h, w)


def aggregate_anomaly_map(anomaly_map, top_percent):
    """a 2D anomaly map [H, W] -> a vector of length W: the mean of the top fraction of each column"""
    H, W = anomaly_map.shape
    vector = np.zeros(W, dtype=float)
    for j in range(W):
        col = anomaly_map[:, j]
        k = max(1, int(np.ceil(H * top_percent)))
        sorted_vals = np.sort(col)[::-1]
        vector[j] = np.mean(sorted_vals[:k])
    return vector


def stitch_anomaly_maps(anomaly_maps, window_step_ratio, agg_percent):
    """overlapping per-window anomaly maps -> one vector (columns aggregated, overlapping windows averaged)"""
    num_maps, H, W = anomaly_maps.shape
    window_width = W
    step_size = int(window_width / window_step_ratio)
    T_final = step_size * (num_maps - 1) + window_width
    window_vectors = np.array([aggregate_anomaly_map(anomaly_maps[i], agg_percent) for i in range(num_maps)])
    final_scores = np.zeros(T_final, dtype=float)
    count = np.zeros(T_final, dtype=int)
    for i in range(num_maps):
        start = i * step_size
        end = start + window_width
        final_scores[start:end] += window_vectors[i]
        count[start:end] += 1
    count[count == 0] = 1
    return final_scores / count


def align_anomaly_vector(final_vector, T_full, window_size, step_size, n_windows):
    """interpolate the stitched vector to the covered span of the windows, then extrapolate or truncate to exactly T_full"""
    covered_length = window_size + (n_windows - 1) * step_size
    L = len(final_vector)
    x_old = np.arange(L)
    x_new = np.linspace(0, L - 1, covered_length)
    interp = np.interp(x_new, x_old, final_vector)
    if covered_length < T_full:
        slope = interp[-1] - interp[-2] if covered_length > 1 else 0.0
        extra = T_full - covered_length
        extrap = interp[-1] + slope * np.arange(1, extra + 1)
        return np.concatenate([interp, extrap])
    return interp[:T_full]


def vision_scores(values, base, device, batch_size=BATCH_SIZE):
    """Aligned vision score (length T) of one series at window size `base` (enlarged above MAX_WINDOWS windows); zeros if the series is shorter than one window."""
    import torch
    import torch.nn.functional as F
    values = np.asarray(values, dtype=float)
    T = len(values)
    ws = window_for_length(T, base)
    step = int(ws / WINDOW_STEP_RATIO)
    n_windows = int((T - ws) / step) + 1
    values_proc = preprocess_time_series(values)
    imgs = draw_windowed_images(values_proc, ws, step)
    if imgs is None:
        warnings.warn("Failed to generate windowed images. Returning empty scores.")
        return np.zeros(T)
    model = _load_clip(device)
    grid = IMAGE_SIZE[0] // PATCH_SIZE
    large_mask = _patch_scale_mask(LARGE_REGION, grid, GRID_W)               # [9, 144]
    mid_mask = _patch_scale_mask(MID_REGION, grid, GRID_W)                   # [4, 169]
    # encode every batch once; the stored encodings are reused for scoring
    enc = {"large": [], "mid": [], "patch": []}
    stored_bytes, spill = 0, False
    with torch.no_grad():
        for s0 in range(0, len(imgs), batch_size):
            images = torch.from_numpy(imgs[s0:s0 + batch_size]).float().to(device)
            _, raw_patch_tokens = model.visual(images)          # (pooled, patch tokens); open_clip >= 4 pools in encode_image, `visual` returns both in every version
            large = pool_tokens_vectorized(large_mask, raw_patch_tokens)
            mid = pool_tokens_vectorized(mid_mask, raw_patch_tokens)
            patch = raw_patch_tokens
            stored_bytes += (large.numel() + mid.numel() + patch.numel()) * large.element_size()
            if stored_bytes > SPILL_BYTES:
                spill = True
            enc["large"].append(large)
            enc["mid"].append(mid)
            enc["patch"].append(patch)
        if spill:
            for k in enc:
                enc[k] = [e.cpu() for e in enc[k]]
    starts = np.arange(len(imgs)) * step
    with torch.no_grad():
        mutual = {k: mutual_scores(torch.cat([e.to(device) for e in enc[k]], 0), starts, ws, step) for k in ("large", "mid", "patch")}
        del enc
        maps, offset = [], 0
        h = w = IMAGE_SIZE[0]
        for s0 in range(0, len(imgs), batch_size):
            b = min(batch_size, len(imgs) - s0)
            m_l = harmonic_aggregation((b, h // PATCH_SIZE, w // PATCH_SIZE), mutual["large"][offset:offset + b], large_mask).to(device)
            m_m = harmonic_aggregation((b, h // PATCH_SIZE, w // PATCH_SIZE), mutual["mid"][offset:offset + b], mid_mask).to(device)
            m_p = mutual["patch"][offset:offset + b].reshape(b, h // PATCH_SIZE, w // PATCH_SIZE).to(device)
            offset += b
            combined = (m_l + m_m + m_p) / 3.0
            normal_vision_score = torch.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
            final_score = F.interpolate(normal_vision_score.unsqueeze(1), size=(h, w), mode="bilinear").squeeze(1)
            maps.append(final_score.detach().cpu())
        anomaly_maps = torch.cat(maps, dim=0).numpy()
    vec = stitch_anomaly_maps(anomaly_maps, WINDOW_STEP_RATIO, AGG_PERCENT)
    return align_anomaly_vector(vec, T, ws, step, n_windows)


# ====================================================================== detector
class MuSc_TS(BaseDetector):
    """Zero-shot MuSc-TS hybrid (CLIP vision channel + raw discord channel, ATM99 fusion); univariate, scores the series against itself
    (unsupervised pool; no train prefix, labels or training on time-series data; frozen pretrained CLIP ViT-B/16 image weights).

    Parameters
    ----------
    device : str or None
        'cuda', 'cpu' or None (CUDA if available, otherwise CPU with a warning; the CPU path is slow).
    batch_size : int
        Windows per CLIP batch (the scores do not depend on it beyond floating-point rounding).
    """

    def __init__(self, device=None, batch_size=BATCH_SIZE):
        self.device = device
        self.batch_size = batch_size

    def _device(self):
        import torch
        if self.device is not None:
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        logger.warning("MuSc_TS: CUDA is not available; the CLIP encoder runs on the CPU (much slower).")
        return torch.device("cpu")

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if X.ndim == 2 and X.shape[1] > 1:
            raise ValueError("MuSc_TS is a univariate detector.")
        x = X.ravel()
        device = self._device()
        T = len(x)
        t0 = time.time()
        raw, raw_info = raw_knn_scores(x)                                        # raises on non-finite input
        t_raw = time.time() - t0
        short = is_short(n_windows_for(T, WINDOW_BASES[0], WINDOW_STEP_RATIO))
        t1 = time.time()
        g240 = vision_scores(x, WINDOW_BASES[0], device, self.batch_size)
        g60 = vision_scores(x, WINDOW_BASES[1], device, self.batch_size) if short else None
        t_vis = time.time() - t1
        self.decision_scores_ = hybrid_scores(g240, g60, raw)
        self.channels_ = {"vision_240": g240, "vision_60": g60, "raw": raw}
        self.info_ = {"short": bool(short), "raw": raw_info, "t_raw_s": t_raw, "t_vision_s": t_vis, "device": str(device), "frozen": dict(FROZEN)}
        return self

    def decision_function(self, X):
        """Unsupervised: scores X against itself (nothing is carried over from fit)."""
        return MuSc_TS(self.device, self.batch_size).fit(X).decision_scores_
