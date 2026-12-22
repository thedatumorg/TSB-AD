from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.fft import rfft
from scipy.linalg import solve_toeplitz
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.special import expit

try:
    import torch
    from torch import nn
    from torch.nn import functional as F

except ModuleNotFoundError as e:
    if e.name != "torch":
        raise

    torch = None


__all__ = ["AnomalyDetector", "Config", "OrigenStream", "OrigenMonitor"]
MODEL_ID = "gredio/goia-ts-anomalies-nano-v0"


@dataclass(frozen = True)
class Config:
    window: int = 512
    patch: int = 8
    width: int = 128
    layers: int = 6
    heads: int = 4

    def __post_init__(self):
        if min(asdict(self).values()) < 1 or self.window % self.patch or self.width % self.heads:
            raise ValueError("window must be divisible by patch and width by heads, all positive")

        if self.window < 16:
            raise ValueError("need at least 16 values per window")


if torch is not None:
    class EncoderLayer(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            d = cfg.width
            self.heads = cfg.heads
            self.norm = nn.LayerNorm(d)
            self.qkv = nn.Linear(d, 3 * d)
            self.out = nn.Linear(d, d)
            self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d),
                                    nn.GELU(approximate = "tanh"), nn.Linear(4 * d, d))

        def forward(self, x):
            b, t, d = x.shape
            qkv = self.qkv(self.norm(x)).view(b, t, 3, self.heads, d // self.heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
            attn = F.scaled_dot_product_attention(q, k, v)
            x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
            return x + self.ff(x)

    def patch_views(x, width, stride):
        v = x.unfold(-1, width, stride)
        avg, sd = v.mean(-1), v.std(-1, correction = 0)
        d = v.diff(dim = -1)
        a = d.diff(dim = -1)
        stats = torch.stack([avg, sd, v.amin(-1), v.amax(-1),
                             d.mean(-1), d.std(-1, correction = 0), d.amin(-1), d.amax(-1),
                             d.abs().mean(-1), d.abs().amax(-1), a.abs().mean(-1), a.abs().amax(-1),
                             (v - avg.unsqueeze(-1)).abs().mean(-1), v[..., 0], v[..., -1],
                             (v[..., 0] + v[..., -1]) * 0.5 - avg], -1)
        raw = F.adaptive_avg_pool1d(v.flatten(0, 1).unsqueeze(1), 16).view(*avg.shape, 16)
        shape = (raw - avg.unsqueeze(-1)) / (sd.unsqueeze(-1) + 1e-5)
        fft = torch.fft.rfft((v - avg.unsqueeze(-1)) * torch.hann_window(width, device = x.device), n = max(32, width))
        spec = F.adaptive_avg_pool1d(fft[..., 1:].abs().flatten(0, 1).unsqueeze(1), 16).view_as(raw)
        spec = torch.log1p(spec / math.sqrt(width))
        return torch.stack([stats, raw, shape, spec], 1)

    def standardize(patches):
        center = patches.mean(-2, keepdim = True)
        spread = patches.std(-2, keepdim = True, correction = 0).clamp_min(1e-4)
        return ((patches - center) / spread).clamp(-12, 12)

    class PatchMemory(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Parameter(torch.eye(16).expand(4, -1, -1).clone())

        def embed(self, patches):
            weight = F.normalize(self.proj.flatten(1), dim = -1).view_as(self.proj)
            return patches @ weight

        @staticmethod
        def support(q, k, mask = None, temperature = 0.025):
            qq, kk = q.square().sum(-1, keepdim = True), k.square().sum(-1).unsqueeze(-2)
            logits = ((q @ k.transpose(-2, -1)) * 2 - qq - kk).clamp_max(0) / temperature
            log_size = math.log(k.size(-2))
            if mask is not None:
                logits.masked_fill_(mask, -torch.inf)
                log_size = (k.size(-2) - mask.sum(-1)).float().log()

            return (log_size - logits.logsumexp(-1)) * temperature

    class Origen(nn.Module):
        def __init__(self, cfg = Config()):
            super().__init__()
            self.cfg = cfg
            d, p = cfg.width, cfg.patch
            self.embed = nn.Linear(4 * p, d)
            self.role = nn.Parameter(torch.randn(2, 1, d) * 0.15)
            self.mask = nn.Parameter(torch.randn(1, 1, d) * 0.1)
            self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.layers))
            self.mixers = nn.ModuleList(
                nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d, bias = False))
                for _ in range((cfg.layers + 1) // 2)
            )
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * p))
            self.restore = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p))
            self.memory = PatchMemory()

        def features(self, x):
            x = x.float()
            ref = x[:, :1]
            scale = ref.std(-1, keepdim = True, correction = 0)
            fallback = x[:, 1:].std(-1, keepdim = True, correction = 0)
            scale = torch.where(scale > 0, scale, fallback).clamp_min(1e-12)
            level = torch.asinh((x - ref.mean(-1, keepdim = True)) / scale)
            delta = torch.diff(x, dim = -1, prepend = x[..., :1])
            noise = delta[:, :1].std(-1, keepdim = True, correction = 0)
            slope = torch.asinh(delta / noise.maximum(0.01 * scale))
            return torch.stack((level, slope, level.abs(), slope.abs()), -1)

        def forward_features(self, features):
            b = features.shape[0]
            n = self.cfg.window // self.cfg.patch
            z = self.embed(features.reshape(b, 2, n, -1))
            z = z + self.role.to(z.dtype)
            for i, block in enumerate(self.encoder):
                if i % 2 == 0:
                    h = 2 ** (i // 2)
                    left, center, right = z.split((self.cfg.width // 4, self.cfg.width // 2,
                                                   self.cfg.width // 4), dim = -1)
                    shifted = torch.cat((F.pad(left[:, :, :-h], (0, 0, h, 0)), center,
                                         F.pad(right[:, :, h:], (0, 0, 0, h))), dim = -1)
                    z = z + self.mixers[i // 2](shifted)

                z = block(z.flatten(1, 2)).reshape(b, 2, n, -1)

            return self.head(z[:, 1]).reshape(b, self.cfg.window, 2)

        def forward(self, pair):
            return self.forward_features(self.features(pair))

    def _relative(x):
        center = x.median(-1, keepdim = True).values
        delta = x - center
        scale = (1.4826 * delta.abs().median(-1, keepdim = True).values).maximum(
            0.12 * x.std(-1, keepdim = True, correction = 0))
        return (delta / scale.clamp_min(1e-5)).clamp(0, 30)

    @torch.inference_mode()
    def memory_views(memory, x, prefix, period, max_keys = 1536, block = 1024):
        if max_keys < 2 or block < 1:
            raise ValueError("the attention bank needs >= 2 keys and a positive block size")

        device = memory.proj.device
        x = torch.as_tensor(x, device = device, dtype = torch.float64)
        x = ((x - x.mean()) / x.std(correction = 0).clamp_min(1e-20)).float()
        n = len(x)
        sizes = sorted({8, 16, 32, 64, 128, 256, 512, int(period), 2*int(period)})
        for width in sizes:
            if width < 4 or 4*width > n:
                continue

            stride = max(1, width // 8, math.ceil(n / 32768))
            if stride > width:
                continue

            tail = (-(n-width)) % stride
            padded = torch.cat([x, x[-1:].expand(tail)])
            z = memory.embed(standardize(patch_views(padded[None], width, stride)))[0]
            n_patches = z.size(1)
            qi = torch.arange(n_patches, device = device)
            count = (prefix-width)//stride + 1
            use_prefix = count >= 12 and prefix >= 2*width
            keysets = [torch.linspace(0, size-1, min(size,max_keys), device = device).round().long()
                       for size in ([n_patches, count] if use_prefix else [n_patches])]
            banks = [z.index_select(1, ki) for ki in keysets]
            chunks = []
            for ix in qi.split(block):
                query = z[:, ix]
                mask = (ix[:, None] - keysets[0]).abs() * stride < width
                full = memory.support(query, banks[0], mask)
                if use_prefix:
                    base = memory.support(query, banks[1])
                    full = torch.cat([full, base])

                chunks.append(full)

            flag = _relative(torch.cat(chunks, -1).clamp_min(0).sqrt())
            starts = qi * stride
            diff = x.new_zeros(len(flag), n + tail + 1)
            diff.index_add_(1, starts, flag)
            diff.index_add_(1, starts + width, -flag)
            grid = torch.arange(n, device = device)
            coverage = ((grid // stride + 1).clamp_max(n_patches) -
                        ((grid - width) // stride + 1).clamp_min(0))
            yield width, (diff[:, :n].cumsum(-1) / coverage).clamp_min(0)

    def memory_gate(model, x, prefix, period, max_keys = 1536):
        total, count = 0, 0
        for _, view in memory_views(model.memory, np.ascontiguousarray(x), prefix, period, max_keys = max_keys):
            total = total + view.mean(0)
            count += 1

        return (total / count).cpu().numpy() if count else np.zeros(len(x))

    def _joint_excess(z, width, stride, max_keys = 4096, block = 1024):
        count = z.size(1)
        indices = torch.arange(count, device = z.device)
        keys = torch.linspace(0, count - 1, min(count, max_keys), device = z.device).round().long()
        bank = z[:, keys]
        squared = bank.square().sum(-1)[:, None]
        rows = []
        for ix in indices.split(block):
            query = z[:, ix]
            dist = (query.square().sum(-1, True) + squared - 2 * (query @ bank.transpose(-2, -1)))
            dist.clamp_min_(0)
            overlap = (ix[:, None] - keys).abs() * stride < 2 * width
            dist.masked_fill_(overlap, torch.inf)
            separate = dist.amin(-1).sum(0)
            joint = dist.sum(0).amin(-1)
            rows.append((joint - separate).clamp_min_(0))

        return torch.cat(rows)

    @torch.inference_mode()
    def transition_memory(memory, values, period):
        projection = memory.proj[1]
        x = torch.as_tensor(np.ascontiguousarray(values), device = projection.device, dtype = torch.float64)
        x = ((x - x.mean()) / x.std(correction = 0).clamp_min(1e-20)).float()
        weights = F.normalize(projection.flatten(), dim = 0).reshape_as(projection)
        length = len(x)
        maps = []
        for width in sorted({8, 16, 32, 64, 128, max(4, period // 2), period}):
            if width < 4 or 10 * width > length:
                continue

            interior = length - 2 * width
            step = max(1, math.ceil(interior / 32768), width // 16)
            pairs = x.unfold(0, 2 * width, step).reshape(-1, 2, width)
            desc = F.adaptive_avg_pool1d(pairs, 16).transpose(0, 1)
            z = standardize(desc) @ weights
            excess = _joint_excess(z, width, step)
            signal = _relative(excess.sqrt())
            grid = F.interpolate(signal[None, None], size = interior + 1, mode = "linear", align_corners = True)
            maps.append(F.pad(grid, (width, width - 1), mode = "replicate")[0, 0])

        if not maps:
            return np.zeros(length, dtype = np.float32)

        return torch.stack(maps).mean(0).cpu().numpy()

    def _torch_predictions(model, data, jobs, references, window, batch, amp):
        device = next(model.parameters()).device
        values = torch.from_numpy(data).to(device)
        indices = torch.from_numpy(jobs).to(device)
        offsets = torch.arange(window, device = device)
        group = max(1, batch // references) * references
        for indices_group in indices.split(group):
            chunks = []
            for chunk in indices_group.split(batch):
                pair = values[chunk[..., None] + offsets]
                with torch.autocast(device.type, dtype = torch.bfloat16, enabled = amp and device.type == "cuda"):
                    logits = model(pair)

                chunks.append(logits.float().sigmoid())

            pred = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
            yield from pred.view(-1, references, window, 2).cpu().numpy()


def estimate_period(x):
    z = np.asarray(x, dtype = np.float64)[:20_000]
    if len(z) < 6 or np.ptp(z) == 0:
        return 125

    z = z - z.mean()
    n = 1 << (2 * len(z) - 1).bit_length()
    f = np.fft.rfft(z, n)
    ac = np.fft.irfft(f * f.conj(), n)[:min(401, len(z))]
    peaks = np.flatnonzero((ac[4:-1] > ac[3:-2]) & (ac[4:-1] > ac[5:])) + 4
    if not len(peaks):
        return 125

    best = int(peaks[np.argmax(ac[peaks])])
    return best if best <= 300 else 125


def _vote(v, trusted):
    if trusted or len(v) == 1:
        return v.min(0)

    rank = (len(v) - 1) * 0.25
    i = int(rank)
    y = np.partition(v, (i, i+1), axis = 0)
    return y[i] * (1 - (rank - i)) + y[i+1] * (rank-i)


def _pools(x, k):
    if k == 1:
        yield x
        return

    n = len(x)
    bins = np.arange(0, n, k)
    mean = np.add.reduceat(x, bins) / np.minimum(k, n - bins)
    yield mean.astype(np.float32)
    background = uniform_filter1d(mean, 3, mode = "nearest")
    rows = np.pad(x, (0, (-n) % k), mode = "edge").reshape(-1, k)
    extreme = np.abs(rows - background[:, None]).argmax(1)
    yield rows[np.arange(len(mean)), extreme]


def _references(starts, n, w, limit, count, rng):
    limit = limit if limit >= 2*w else n
    hi = limit - w + 1
    gap = min(limit // 4, (limit - 3*w) // 2) if limit >= 4*w else 0
    left = np.clip(starts - w - gap + 1, 0, hi)
    right = np.minimum(starts + w + gap, hi)
    left = np.where(left + hi == right, right, left)
    u = (np.arange(count) + rng.random((len(starts), count))) / count
    u = np.take_along_axis(u, rng.random(u.shape).argsort(1), axis = 1)
    index = (u * (hi - right + left)[:, None]).astype(np.int64)
    return index + (index >= left[:, None]) * (right - left)[:, None]


def _starts(n, window):
    starts = np.arange(0, n-window+1, window//2)
    if starts[-1] != n-window:
        starts = np.append(starts, n-window)

    return starts


def _plan(x, window, prefix, scales, references, reverse, split, seed):
    if reverse:
        x = -x[::-1]

    if len(x) < window:
        x = np.pad(x, (0, window-len(x)), mode = "reflect")

    x = x - x.mean()
    x = (x / max(np.std(x), 1e-30)).astype(np.float32)
    rng = np.random.default_rng(seed)
    values, jobs, layouts = [], [], []
    offset = 0
    for k in scales:
        if len(x) < k * window:
            continue

        limit = prefix // k
        for view in _pools(x, k):
            n = len(view)
            if split and 2*window <= limit <= n-window:
                q = np.r_[_starts(limit, window), limit + _starts(n-limit, window)]

            else:
                q = _starts(n, window)

            r = _references(q, n, window, limit, references, rng)
            if reverse:
                q, r = n-window-q, n-window-r

            jobs.append(np.stack(np.broadcast_arrays(r, q[:, None]), -1).reshape(-1, 2) + offset)
            layouts.append((k, q, n))
            values.append(view)
            offset += n

    return np.concatenate(values), np.concatenate(jobs), layouts


def _run_views(model, length, data, jobs, layouts, references, batch, amp, taper = True):
    window = model.cfg.window
    if batch < 1:
        raise ValueError("batch must be positive")

    if not data.any():
        yield 1, np.zeros((references, length, 2), dtype = np.float32)
        return

    if isinstance(model, _OnnxModel):
        rows = model.predictions(data, jobs, references)

    else:
        rows = _torch_predictions(model, data, jobs, references, window, batch, amp)

    weight = np.minimum(np.arange(window)+1, window-np.arange(window)).astype(np.float32)
    weight = np.minimum(weight / (0.25 * window), 1.0)
    if not taper:
        weight.fill(1)

    for k, starts, n in layouts:
        acc = np.zeros((references, n, 2), dtype = np.float32)
        total = np.zeros(n, dtype = np.float32)
        for start in starts:
            row = next(rows)
            acc[:, start:start+window] += row * weight[:, None]
            total[start:start+window] += weight

        acc /= total[None, :, None]
        yield k, acc[:, :length]


def motif_views(model, x, *, prefix = 0, scales = (1, 2, 4, 8, 16, 32, 64, 128),
                references = 8, reverse = False, split = False, seed = 42, taper = False, batch = 512, amp = True):
    x = np.asarray(x, dtype = np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected a non-empty, finite 1D time series")

    if not isinstance(prefix, (int, np.integer)) or not 0 <= prefix <= len(x) or references < 1:
        raise ValueError("invalid prefix length or number of references")

    if not scales or scales[0] != 1 or any(k < 1 or not isinstance(k, int) for k in scales):
        raise ValueError("positive integer scales must start at native resolution (1)")

    plan = _plan(x, model.cfg.window, prefix, scales, references, reverse, split, seed)
    for k, view in _run_views(model, len(x), *plan, references, batch, amp, taper = taper):
        yield k, view[:, ::-1] if reverse else view


def local_evidence(model, x, *, prefix, bidirectional = True, references = 6, scales = (1, 2, 4, 8, 16, 32),
                   split = True, taper = False, **kwargs):
    w = model.cfg.window
    scores = np.zeros((len(x), 3), dtype = np.float64)
    total = 0.0
    for rev in ([False, True] if bidirectional else [False]):
        for k, view in motif_views(model, x, prefix = prefix, scales = scales, references = references,
                                   reverse = rev, seed = 42+rev, split = split, taper = taper, **kwargs):
            q = _vote(view, prefix//k >= 2*w)
            r = q[:, 1]
            positive = np.maximum(0, r - uniform_filter1d(r, 3*w//4))
            f = np.stack((r, positive, q[:, 0]), axis = -1)
            weight = 1.0 if k == 1 else 0.5
            values = np.repeat(f, k, axis = 0)
            scores += weight * (values[-len(x):] if rev else values[:len(x)])
            total += weight

    return scores / total


def envelope(score: np.ndarray, period: int) -> np.ndarray:
    x = np.asarray(score, dtype = np.float64)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("score must be a finite 1-D array")

    if not x.size:
        return x.copy()

    s = x - x.min()
    log_s = np.log(s, out = np.full_like(s, -np.inf), where = s > 0)
    t = np.arange(len(s), dtype = np.float64) / max(1.0, 0.35 * period)
    left = np.maximum.accumulate(log_s + t)
    right = np.maximum.accumulate((log_s - t)[::-1])[::-1]
    peaks = (left == log_s + t) & (right == log_s - t)
    spread = np.exp(np.maximum(left - t, right + t))
    spread[peaks] = s[peaks]
    return spread + 0.25 * s


def _adaptive_readout(source, attention, prefix, period):
    active = (source * np.sqrt(1 + attention))[prefix:]
    roughness = np.std(np.diff(active)) / (np.ptp(active) + 1e-8) if len(active) > 1 else 0.
    jump = np.clip(25 * roughness - 0.5, 0, 1)
    power = min(0.75, attention.max() / 25.)
    z = (source + source.mean()) * (1 + attention) ** power
    average = uniform_filter1d(z, period)
    persistence = average.max() / max(z.max(), 1e-8)
    h = z + 2 * (1 - jump) * average * persistence
    baseline = 0.25 * h.max() + uniform_filter1d(h, 4 * period)
    salience = h / np.maximum(baseline, 1e-12) ** jump
    result = envelope(salience, period) + 1.25 * jump * (salience - salience.min())
    if prefix:
        result[:prefix] = result.min()

    return result


def point_excess(local, period):
    interval, _, point = local.T
    width = max(3, period)
    overall = (uniform_filter1d(point, width) + .05) / (uniform_filter1d(interval, width) + .05)
    confidence = np.minimum(1., (point + .05) / (interval + .05))
    return np.maximum(0., confidence - overall)


def _intervals(base, local, prefix, period):
    scale = base.max() + 1e-8
    z = base / scale
    gap, density = np.zeros_like(z), np.zeros_like(z)
    for multiple in (1, 2, 4, 8, 16, 32, 64):
        w = min(max(3, (multiple * period) | 1), len(z) | 1)
        top = maximum_filter1d(uniform_filter1d(z, w), w)
        closed = minimum_filter1d(maximum_filter1d(z, w), w)
        support = np.minimum(top, closed)
        if multiple <= 8:
            density += support / 4

        if multiple == 8:
            isolated = np.clip(1 - support / np.maximum(.05, z), 0., 1.)

        gap = np.maximum(gap, support - z)

    peaks = z * (1 + 3 * point_excess(local, period) * isolated)
    result = (peaks + gap * np.clip(2 * density, 0, 1)) * scale
    if prefix:
        result[:prefix] = result.min()

    return result


def impulsiveness(x, residual):
    large = residual > 6.
    separate = large & ~np.roll(large, 1) & ~np.roll(large, -1)
    isolation = separate.sum() / max(1, large.sum())
    density = np.clip(large.mean() / .03, 0, 1)
    roughness = np.std(np.diff(x)) / max(np.std(x), 1e-12)
    return density * np.clip((roughness - .5) * 2, 0, 1) * np.clip(2 * isolation - .5, 0, 1)


def innovation(x, prefix, order = 16):
    if len(x) <= 2 * order or np.ptp(x) == 0:
        return np.zeros(len(x))

    history = x[:prefix] if prefix else x
    z = (x - history.mean()) / max(history.std(), x.std() * .01, 1e-12)
    train = z[:len(history)]
    c = np.array([np.sum(train[k:] * train[:len(train) - k]) for k in range(order + 1)])
    c[0] += .001 * len(train)
    kernel = np.r_[1., -solve_toeplitz(c[:-1], c[1:])]
    def error(values):
        err = np.abs(np.convolve(values, kernel, mode = "full")[:len(values)])
        err[:order] = np.inf
        return err

    residual = np.minimum(error(z), error(z[::-1])[::-1])
    center = np.median(residual)
    scale = max(1.4826 * np.median(np.abs(residual - center)), .15 * residual.std(), 1e-6)
    return np.clip((residual - center) / scale, 0, 40)


def quiet_evidence(x):
    from scipy.ndimage import uniform_filter1d
    motion = np.abs(np.diff(x, prepend = x[0]))
    typical = motion.mean()
    maps = []
    for w in (32, 128, 512):
        if len(x) < 4 * w:
            continue

        energy = uniform_filter1d(motion, w)
        logs = np.log(np.maximum(energy, .01 * typical) + 1e-16)
        delta = np.median(logs) - logs
        scale = max(1.4826 * np.median(np.abs(delta)), .25 * logs.std(), .15)
        maps.append(np.clip(delta / scale - 2, 0, 8))

    return np.mean(maps, axis = 0) if maps else np.zeros(len(x))


def stabilize(x, local, attention, transition, prefix, period, *, gain = 1.5, silence = 1.,
              spikes = 1., impulse = 3., exponent = 1.):
    raw = local[:, 0] + 2 * local[:, 1]
    strength = max(0., 1 - raw.max())
    source = raw ** (1 - .8 * strength) * (1 + transition) ** (1.5 * strength)
    weak = float(np.clip((10. - attention.max()) / 5., 0, 1))
    dense = 0.
    if weak:
        residual = innovation(x, prefix)
        dense = weak * impulsiveness(x, residual)
        ar = np.log1p(np.maximum(0., residual - 3.) / 3.)
        gaps = quiet_evidence(x)
        source = source * (1 + weak * (spikes * ar + silence * gaps))

    base = _adaptive_readout(source ** exponent, attention * gain, prefix, period)
    s = _intervals(base, local, prefix, period)
    if dense and impulse:
        s = s + impulse * dense * s.max() * residual / max(1., residual.max())
        if prefix:
            s[:prefix] = s.min()

    return s


def _memory_input(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype = np.float64)
    return ((x - x.mean()) / max(1e-20, x.std())).astype(np.float32)


def _memory_weights(projection: np.ndarray) -> np.ndarray:
    projection = np.asarray(projection, dtype = np.float32)
    square = np.square(projection).reshape(4, -1, 8).sum(axis = 1)
    norm = np.sqrt(np.add.accumulate(square, axis = 1)[:, -1])
    return projection / np.maximum(norm[:, None, None], 1e-12)


def _memory_keys(size: int, limit: int) -> np.ndarray:
    if size <= limit:
        return np.arange(size)

    step = np.float32((size - 1) / (limit - 1))
    i = np.arange(limit, dtype = np.float64)
    grid = np.where(i < limit // 2, i * step, (size - 1) - (limit - 1 - i) * step)
    return np.rint(grid.astype(np.float32)).astype(np.int64)


def _memory_pool(x: np.ndarray) -> np.ndarray:
    width = x.shape[-1]
    if width == 16:
        return x

    out = np.empty((*x.shape[:-1], 16), dtype = np.float32)
    for i in range(16):
        start = i * width // 16
        end = ((i + 1) * width + 15) // 16
        values = x[..., start:end]
        out[..., i] = np.add.accumulate(values, axis = -1)[..., -1] / (end - start)

    return out


def _memory_patch(x: np.ndarray, width: int, stride: int) -> np.ndarray:
    v = np.lib.stride_tricks.sliding_window_view(x, width)[::stride]
    avg = v.mean(axis = -1)
    sd = v.std(axis = -1, dtype = np.float64).astype(np.float32)
    d = np.diff(v)
    a = np.abs(np.diff(d))
    center = v - avg[:, None]
    stats = np.stack(
        [
            avg,
            sd,
            v.min(axis = -1),
            v.max(axis = -1),
            d.mean(axis = -1),
            d.std(axis = -1, dtype = np.float64).astype(np.float32),
            d.min(axis = -1),
            d.max(axis = -1),
            np.abs(d).mean(axis = -1),
            np.abs(d).max(axis = -1),
            a.mean(axis = -1),
            a.max(axis = -1),
            np.abs(center).mean(axis = -1),
            v[:, 0],
            v[:, -1],
            (v[:, 0] + v[:, -1]) * 0.5 - avg,
        ],
        axis = -1,
    )
    raw = _memory_pool(v)
    shape = (raw - avg[:, None]) / (sd[:, None] + 1e-5)
    window = 0.5 - 0.5 * np.cos(np.arange(width, dtype = np.float32) * (2 * math.pi / width))
    freq = rfft(center * window, n = max(32, width))
    spec = np.log1p(_memory_pool(np.abs(freq[:, 1:])) / math.sqrt(width))
    return np.stack([stats, raw, shape, spec])


def _memory_standardize(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis = -2, keepdims = True, dtype = np.float64).astype(np.float32)
    std = x.std(axis = -2, keepdims = True, dtype = np.float64).astype(np.float32)
    return np.clip((x - mean) / np.maximum(std, 1e-4), -12, 12)


def _memory_relative(x: np.ndarray) -> np.ndarray:
    mid = (x.shape[-1] - 1) // 2
    delta = x - np.partition(x, mid, axis = -1)[..., mid : mid + 1]
    mad = np.partition(np.abs(delta), mid, axis = -1)[..., mid : mid + 1]
    scale = np.maximum(1.4826 * mad, 0.12 * x.std(axis = -1, keepdims = True))
    return np.clip(delta / np.maximum(scale, 1e-5), 0, 30)


def _memory_norm(x: np.ndarray) -> np.ndarray:
    squared = np.square(x)
    return np.add.accumulate(squared[..., :8] + squared[..., 8:], axis = -1)[..., -1]


def _memory_support(q: np.ndarray, k: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    logits = q @ k.swapaxes(-2, -1)
    logits *= 2
    logits -= _memory_norm(q)[..., None]
    logits -= _memory_norm(k)[:, None, :]
    np.minimum(logits, 0, out = logits)
    logits /= 0.025
    log_size = math.log(k.shape[1])
    if mask is not None:
        logits[:, mask] = -np.inf
        log_size = np.log((k.shape[1] - mask.sum(axis = 1)).astype(np.float32))

    peak = logits.max(axis = -1)
    logits -= peak[..., None]
    np.exp(logits, out = logits)
    return (log_size - (peak + np.log(logits.sum(axis = -1)))) * 0.025


def _cpu_memory_gate(
    projection: np.ndarray, x: np.ndarray, prefix: int, period: int, max_keys: int = 1536
) -> np.ndarray:
    if max_keys < 2:
        raise ValueError("max_keys must be at least two")

    x = _memory_input(x)
    weights = _memory_weights(projection)
    length = len(x)
    total = np.zeros(length, dtype = np.float32)
    count = 0
    sizes = {8, 16, 32, 64, 128, 256, 512, period, 2 * period}
    for width in sorted(sizes):
        stride = max(1, width // 8, math.ceil(length / 32768))
        if width < 4 or 4 * width > length or stride > width:
            continue

        tail = (width - length) % stride
        padded = np.pad(x, (0, tail), mode = "edge")
        z = _memory_standardize(_memory_patch(padded, width, stride)) @ weights
        n = z.shape[1]
        keys = _memory_keys(n, max_keys)
        bank = np.ascontiguousarray(z[:, keys])
        history = (prefix - width) // stride + 1
        use_prefix = history >= 12 and prefix >= 2 * width
        if use_prefix:
            reference = np.ascontiguousarray(z[:, _memory_keys(history, max_keys)])

        flags = np.empty((8 if use_prefix else 4, n), dtype = np.float32)
        for start in range(0, n, 1024):
            end = min(start + 1024, n)
            query = z[:, start:end]
            overlap = np.abs(np.arange(start, end)[:, None] - keys) * stride < width
            flags[:4, start:end] = _memory_support(query, bank, overlap)
            if use_prefix:
                flags[4:, start:end] = _memory_support(query, reference)

        flags = _memory_relative(np.sqrt(np.maximum(flags, 0)))
        diff = np.zeros((len(flags), length + tail + 1), dtype = np.float32)
        diff[:, : n * stride : stride] = flags
        diff[:, width::stride] -= flags
        grid = np.arange(length)
        coverage = np.minimum(grid // stride + 1, n) - np.maximum((grid - width) // stride + 1, 0)
        view = diff[:, :length]
        np.cumsum(view, axis = -1, dtype = np.float64, out = view)
        view /= coverage.astype(np.float32)
        np.maximum(view, 0, out = view)
        total += view.mean(axis = 0)
        count += 1

    return total / max(1, count)


def _memory_joint(z: np.ndarray, width: int, stride: int) -> np.ndarray:
    n = z.shape[1]
    keys = _memory_keys(n, 4096)
    bank = np.ascontiguousarray(z[:, keys])
    squared = _memory_norm(bank)[:, None, :]
    excess = np.empty(n, dtype = np.float32)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        query = z[:, start:end]
        norms = _memory_norm(query)
        dist = norms[..., None] + squared - 2 * (query @ bank.swapaxes(-2, -1))
        np.maximum(dist, 0, out = dist)
        overlap = np.abs(np.arange(start, end)[:, None] - keys) * stride < 2 * width
        dist[:, overlap] = np.inf
        separate = dist.min(axis = -1).sum(axis = 0)
        joint = dist.sum(axis = 0).min(axis = -1)
        joint[joint <= 8 * np.finfo(np.float32).eps * norms.sum(axis = 0)] = 0
        excess[start:end] = np.maximum(0, joint - separate)

    return excess


def _cpu_transition_memory(projection: np.ndarray, x: np.ndarray, period: int) -> np.ndarray:
    x = _memory_input(x)
    weights = _memory_weights(projection)[1]
    length = len(x)
    total = np.zeros(length, dtype = np.float32)
    count = 0
    for width in sorted({8, 16, 32, 64, 128, max(4, period // 2), period}):
        if width < 4 or 10 * width > length:
            continue

        interior = length - 2 * width
        stride = max(1, math.ceil(interior / 32768), width // 16)
        windows = np.lib.stride_tricks.sliding_window_view(x, 2 * width)[::stride]
        pairs = windows.reshape(-1, 2, width)
        desc = _memory_pool(pairs).swapaxes(0, 1)
        z = _memory_standardize(desc) @ weights
        signal = _memory_relative(np.sqrt(_memory_joint(z, width, stride)))
        pos = np.arange(interior + 1, dtype = np.float32) * ((len(signal) - 1) / interior)
        grid = np.interp(pos, np.arange(len(signal)), signal).astype(np.float32)
        total += np.pad(grid, (width, width - 1), mode = "edge")
        count += 1

    return total / max(1, count)


class _OnnxModel:
    def __init__(self, path, cfg, threads):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.cfg = cfg
        self.projection = np.load(path / "onnx/memory.npy", allow_pickle = False)
        if self.projection.shape != (4, 16, 16) or self.projection.dtype != np.float32:
            raise ValueError("invalid patch projection")

        self.encoder = ort.InferenceSession(
            str(path / "onnx/encoder.onnx"), options, providers = ["CPUExecutionProvider"]
        )

    def probabilities(self, pairs):
        inputs = {"pairs": np.asarray(pairs, dtype = np.float32)}
        return expit(self.encoder.run(["logits"], inputs)[0])

    def predictions(self, data, jobs, references):
        offsets = np.arange(self.cfg.window)
        group = max(1, 96 // references) * references
        for start in range(0, len(jobs), group):
            pairs = data[jobs[start:start + group, ..., None] + offsets]
            yield from self.probabilities(pairs).reshape(-1, references, self.cfg.window, 2)


def _predict(model, x, prefix, period):
    x = np.asarray(x, dtype = np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("expected a non-empty, finite 1D time series")

    if not isinstance(prefix, (int, np.integer)) or not 0 <= prefix <= len(x):
        raise ValueError("invalid prefix length")

    prefix = int(prefix) if prefix >= 2 * model.cfg.window else 0
    if period is not None and (not np.isscalar(period) or not np.isfinite(period) or period <= 0):
        raise ValueError("period must be positive and finite")

    if x.min() == x.max() or prefix == len(x):
        return np.zeros_like(x)

    magnitude = np.abs(x).max()
    if magnitude < 1e-12 or magnitude > 1e12:
        x = x / magnitude

    p = estimate_period(x) if period is None else min(len(x), max(1, int(round(period))))
    local = local_evidence(model, x, prefix = prefix)
    weak = (local[:, 0] + 2 * local[:, 1]).max() < 1
    if isinstance(model, _OnnxModel):
        attention = _cpu_memory_gate(model.projection, x, prefix, p)
        transition = _cpu_transition_memory(model.projection, x, p) if weak else 0.

    else:
        attention = memory_gate(model, x, prefix, p)
        transition = transition_memory(model.memory, x, p) if weak else 0.

    return stabilize(x, local, attention, transition, prefix, p, silence = 2.)


class OrigenStream:
    def __init__(self, model, *, batch_size: int = 64):
        if (isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer))
                or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")

        self.model = model
        self.window = model.cfg.window
        self.batch_size = int(batch_size)
        self.reset()

    def reset(self):
        self._anchor = np.empty(0, dtype = np.float64)
        self._tail = np.empty(0, dtype = np.float64)

    @property
    def warmup_remaining(self) -> int:
        return self.window - len(self._anchor)

    @property
    def retained_samples(self) -> int:
        return len(self._anchor) + len(self._tail)

    def update(self, value: float) -> float:
        return float(self.extend([value])[0])

    def extend(self, values) -> np.ndarray:
        x = np.asarray(values, dtype = np.float64)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("expected finite observations in a 1D array")

        scores = np.zeros(len(x), dtype = np.float64)
        start = min(len(x), self.warmup_remaining)
        if start:
            self._anchor = np.concatenate((self._anchor, x[:start]))
            if not self.warmup_remaining:
                self._tail = self._anchor.copy()

        w = self.window
        for i in range(start, len(x), self.batch_size):
            chunk = x[i:i + self.batch_size]
            history = np.concatenate((self._tail, chunk))
            windows = np.lib.stride_tricks.sliding_window_view(history, w)
            q = np.arange(len(self._tail) - w + 1, len(windows))
            queries = windows[-len(chunk):]
            recent = windows[np.maximum(0, q - w)]
            scores[i:i + len(chunk)] = self._predict(queries, recent)
            self._tail = history[-(2 * w - 1):].copy()

        return scores

    def _predict(self, queries, recent):
        refs = np.stack((np.broadcast_to(self._anchor, recent.shape), recent), axis = 1)
        pairs = np.stack((refs, np.broadcast_to(queries[:, None], refs.shape)), axis = 2)
        pairs = pairs.reshape(-1, 2, self.window)
        scale = np.max(np.abs(pairs), axis = (1, 2), keepdims = True)
        pairs /= np.maximum(scale, np.finfo(np.float64).tiny)
        pairs -= pairs[:, :1, :1].copy()
        active = pairs.any(axis = (1, 2))
        scores = np.zeros(len(pairs))
        if active.any():
            if isinstance(self.model, _OnnxModel):
                prob = self.model.probabilities(pairs[active])
                scores[active] = prob[:, -1, :].mean(axis = -1)

            else:
                with torch.inference_mode():
                    device = next(self.model.parameters()).device
                    batch = torch.as_tensor(pairs[active], device = device, dtype = torch.float32)
                    logits = self.model(batch)[:, -1, :].float()
                    scores[active] = logits.sigmoid().mean(dim = -1).cpu().numpy()

        return scores.reshape(-1, 2).mean(axis = 1)


class OrigenMonitor:
    def __init__(self, stream, *, decay = 24.):
        if not math.isfinite(decay) or decay <= 0 or stream.window != 512:
            raise ValueError("expected a 512-sample Origen stream and positive decay")

        if stream.retained_samples:
            raise ValueError("use a fresh stream")

        self.stream = stream
        self.factor = math.exp(-1 / decay)
        self.reset()

    def reset(self):
        self.stream.reset()
        self._background = 0.
        self._envelope = 0.

    @property
    def warmup_remaining(self):
        return self.stream.warmup_remaining

    @property
    def retained_samples(self):
        return self.stream.retained_samples

    def update(self, value):
        return float(self.extend([value])[0])

    @staticmethod
    def _changes(windows):
        scale = np.maximum(np.max(np.abs(windows), axis = 1), np.finfo(np.float64).tiny)
        total = np.zeros(len(windows))
        for lag in (1, 8, 64):
            past = windows[:, 64:512:4] / scale[:, None]
            earlier = windows[:, 64-lag:512-lag:4] / scale[:, None]
            delta = past - earlier
            center = np.median(delta, axis = 1)
            deviation = np.abs(delta - center[:, None])
            typical = np.maximum(1.4826 * np.median(deviation, axis = 1),
                                 .25 * deviation.mean(axis = 1))
            now = windows[:, -1] / scale - windows[:, -1-lag] / scale
            error = np.abs(now - center) / np.maximum(typical, 1e-12)
            total += np.log1p(np.minimum(error, 1e4))

        return total / 3

    def extend(self, values):
        x = np.asarray(values, dtype = np.float64)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("expected finite observations in a 1D array")

        out = np.zeros(len(x))
        start = min(len(x), self.warmup_remaining)
        self.stream.extend(x[:start])
        for i in range(start, len(x), self.stream.batch_size):
            chunk = x[i:i+self.stream.batch_size]
            history = np.concatenate((self.stream._tail[-512:], chunk))
            windows = np.lib.stride_tricks.sliding_window_view(history, 513)
            changes = self._changes(windows)
            raw = self.stream.extend(chunk)
            for j, (prob, change) in enumerate(zip(raw, changes, strict = True)):
                salience = (prob + .05) / (.15 + self._background)
                evidence = math.sqrt(salience) * (prob + change * change)
                self._background += (prob - self._background) / 64
                self._envelope = max(evidence, self._envelope * self.factor)
                out[i+j] = self._envelope + .25 * evidence

        return out


class AnomalyDetector:
    def __init__(self, model_dir, device = None, backend = "torch", threads = 1):
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")

        path = Path(model_dir)
        self.cfg = Config(**json.loads((path / "config.json").read_text()))
        if self.cfg != Config():
            raise ValueError("expected the 128-wide Goia Origen configuration")

        self.backend = backend
        if backend == "onnx":
            if device not in (None, "cpu"):
                raise ValueError("the ONNX backend runs on CPU")

            self.device = "cpu"
            self.net = _OnnxModel(path, self.cfg, threads)
            return

        if backend != "torch":
            raise ValueError("backend must be 'torch' or 'onnx'")

        if torch is None:
            raise ImportError("install torch and safetensors or choose backend = 'onnx'")

        from safetensors.torch import load_file
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")

        if self.device.type == "cpu" and torch.get_num_threads() != threads:
            torch.set_num_threads(threads)

        net = Origen(self.cfg)
        net.load_state_dict(load_file(path / "model.safetensors"), strict = True)
        self.net = net.to(self.device).eval().requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        path_or_hub_id: str | Path = MODEL_ID,
        device: str | None = None,
        backend: str = "torch",
        threads: int = 1,
        revision: str | None = None,
    ) -> "AnomalyDetector":
        if backend not in ("torch", "onnx"):
            raise ValueError("backend must be 'torch' or 'onnx'")

        path = Path(path_or_hub_id)
        if not path.is_dir():
            if isinstance(path_or_hub_id, Path) or path.is_absolute():
                raise FileNotFoundError(path)

            from huggingface_hub import snapshot_download
            files = ["model.safetensors"] if backend == "torch" else ["onnx/encoder.onnx", "onnx/memory.npy"]
            path = Path(snapshot_download(
                repo_id = str(path_or_hub_id), revision = revision, allow_patterns = ["config.json", *files]
            ))

        return cls(path, device = device, backend = backend, threads = threads)

    @property
    def model(self):
        return self.net

    @property
    def n_params(self) -> int:
        if self.backend == "torch":
            return sum(p.numel() for p in self.net.parameters())

        d, p, layers = self.cfg.width, self.cfg.patch, self.cfg.layers
        embed = d * (4 * p + 4)
        encoder = layers * (12 * d * d + 13 * d)
        mixers = ((layers + 1) // 2) * (d * d + 2 * d)
        heads = 4 * d + 3 * p * (d + 1)
        return embed + encoder + mixers + heads + self.net.projection.size

    def predict(self, series, prefix: int = 0, period: int | None = None) -> np.ndarray:
        if self.backend == "onnx":
            return _predict(self.net, series, prefix, period)

        with torch.inference_mode():
            return _predict(self.net, series, prefix, period)

    def predict_batch(self, series, prefix: int = 0, period: int | None = None) -> list[np.ndarray]:
        return [self.predict(x, prefix = prefix, period = period) for x in series]

    def predict_df(self, series, prefix: int = 0, period: int | None = None):
        import pandas as pd
        index = series.index if isinstance(series, pd.Series) else None
        values = self.predict(series, prefix = prefix, period = period)
        return pd.DataFrame({"anomaly_score": values}, index = index)

    def stream(self, *, batch_size: int = 64, decay: float = 24., monitor: bool = True):
        raw = OrigenStream(self.net, batch_size = batch_size)
        return OrigenMonitor(raw, decay = decay) if monitor else raw
