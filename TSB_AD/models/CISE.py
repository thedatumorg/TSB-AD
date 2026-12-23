"""Constrained Initial State Estimation (CISE) for time-series anomaly detection.

CISE is a CPU-only, semi-supervised offline detector. Its numerical kernel
uses NumPy and SciPy. The estimator follows the TSB-AD BaseDetector API.

Given the designated training prefix ``data_train`` (raw ordered numeric values,
shape ``(N_train,)`` or ``(N_train, C)``), CISE learns:

1. **Sensor & clock coordinates** (training-only): identifies active/discrete
   channels, robust Huber coordinate scaling, rhythm/period estimation, and
   (for rich multivariate series) regularized covariance whitening plus a
   1-step micro-scale linear coupling law.
2. **Shared affine dynamics & weighted QR subspace (primary window)**: fits a
   shared linear transition ``F`` from historical delay blocks to the future
   block via a capped spectral encoder, rolls it out open-loop to construct a
   joint trajectory subspace, applies precision weighting via thin QR
   decomposition, and builds a local affine state atlas (``_Atlas``) with
   anchor-centered ridge inversion. Law (outside-subspace) and State
   (within-subspace manifold support) residuals are balanced by reference
   quantile scale weights.
3. **Multi-scale fine waveform trajectories**: when the fixed coordinate budget
   permits, extracts phase-space waveform windows at period-derived scales
   (relative, unit-variance relative, and drift-weighted absolute), fits a
   local tangent subspace augmented with replicated residual modes, and fuses
   reference-based and non-overlapping self-recurrence residuals with a
   centered local-prediction micro-score.
4. **Multi-resolution bidirectional innovation bank**: fits forward and
   reverse linear predictors at eligible scales ``b in {1, 4, 16, 64}``
   and horizons ``h in {1, 2, 4, 8}`` to capture burst contrasts,
   conditional prediction gain, and slow level shifts.

The detector fits its parameters and calibration scales strictly on
``data_train``. Offline full-series scoring uses symmetric/bidirectional
windows and non-overlapping self-recurrence over ``data_test`` (Online: False).
No filenames, dataset IDs, labels, or external sliding-window hints are used.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import rfft, irfft, next_fast_len
from scipy.linalg import helmert
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from .base import BaseDetector


# ---------------------------------------------------------------------------
# Basic numeric & signal-processing helpers
# ---------------------------------------------------------------------------

def _as_matrix(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim == 1:
        a = a[:, None]
    if (
        a.ndim != 2
        or a.dtype.kind not in "iuf"
        or a.shape[1] < 1
        or len(a) == 0
        or not np.isfinite(a).all()
    ):
        raise ValueError("Expected a nonempty finite numeric time-by-channel matrix.")
    return a.astype(np.float32, copy=False)


def _sq(x: np.ndarray) -> np.ndarray:
    return np.einsum("...i,...i->...", x, x)


def _rolling(x: np.ndarray, w: int) -> np.ndarray:
    """Right-aligned running mean including x[t], with no boundary reflection."""
    s = x.cumsum(axis=0, dtype=np.float64)
    s[w:] -= s[:-w]
    s /= np.minimum(np.arange(1, len(s) + 1), w).reshape((-1,) + (1,) * (x.ndim - 1))
    return s.astype(np.float32)


def _delay(x: np.ndarray, k: int) -> np.ndarray:
    return x[np.maximum(np.arange(len(x)) - k, 0)]


def _contract(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.sign(x) * (np.minimum(ax, 3.0) + np.log1p(np.maximum(ax - 3.0, 0.0)))


def _huber_coord(x: np.ndarray, c: float = 5.0, cap: float = 1e4) -> np.ndarray:
    ax = np.abs(x)
    over = np.maximum(ax - cap, 0.0)
    ax_g = np.where(ax <= cap, ax, cap + cap * np.log1p(over / cap))
    val = np.where(ax_g <= c, ax_g, np.sqrt(np.maximum(c * (2.0 * ax_g - c), 0.0)))
    return (np.sign(x) * val).astype(np.float32)


def _smooth(x: np.ndarray, width: int) -> np.ndarray:
    return uniform_filter1d(np.asarray(x, dtype=np.float64), max(1, int(width)), axis=0, mode="nearest")


def _flank(z: np.ndarray, w: int) -> np.ndarray:
    t = len(z)
    a = _smooth(z, 4 * w)
    out = np.zeros_like(a)
    out[6 * w:] = a[2 * w:-4 * w]
    out[:t - 6 * w + 1] += a[4 * w:t - 2 * w + 1]
    out[6 * w:t - 6 * w + 1] *= 0.5
    return out


def _cal_scale(s: np.ndarray, q_lo: float = 0.50, q_hi: float = 0.99) -> tuple[float, float]:
    s = s[np.isfinite(s)]
    if len(s) < 10:
        return 0.0, 1.0
    lo = float(np.quantile(s, q_lo))
    hi = float(np.quantile(s, q_hi))
    q95 = float(np.quantile(s, 0.95))
    iqr = float(np.quantile(s, 0.75) - np.quantile(s, 0.25))
    return lo, max(hi - lo, 1.5 * (q95 - lo), 2.5 * iqr, 1e-4)


def _inn_scale(u: np.ndarray, detail: float) -> tuple[np.ndarray, np.ndarray]:
    q1, q3, q50, q85, q95, q995 = np.quantile(u, [0.25, 0.75, 0.5, 0.85, 0.95, 0.995], axis=0)
    lo = q50 + detail * (q85 - q50)
    width = np.maximum.reduce([
        np.full_like(lo, 1e-6),
        q995 - lo,
        1.5 * (q95 - lo),
        2.5 * detail * (q3 - q1),
    ])
    return lo, width


def _excess(v: np.ndarray, cal: tuple) -> np.ndarray:
    return np.log1p(np.maximum(v - cal[0], 0.0) / cal[1])


def _blockavg(x: np.ndarray, b: int) -> np.ndarray:
    s = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0, dtype=np.float64)])
    return (s[b:] - s[:-b]) / b


def _past(v: np.ndarray, b: int, L: int, t: np.ndarray) -> np.ndarray:
    return v[t[:, None] - b * np.arange(L)[None, :]].reshape(len(t), -1)


def _channels(xs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    low = np.min([x.min(0) for x in xs], axis=0)
    high = np.max([x.max(0) for x in xs], axis=0)
    moving = sum((np.diff(x, axis=0) != 0).sum(0) for x in xs)
    rate = moving / max(sum(len(x) - 1 for x in xs), 1)
    continuous = np.any([((x != low) & (x != high)).any(0) for x in xs], axis=0)
    if not continuous.any():
        continuous = low == high
        if not continuous.any():
            continuous[:] = True
    return np.flatnonzero(continuous), rate[continuous]


def _rhythm(xs: list[np.ndarray], idx: np.ndarray, weights: np.ndarray) -> tuple[float, int]:
    length = min(512, max(len(x) for x in xs) // 3)
    if length < 4:
        return 0.0, 0
    ac = np.zeros(length + 1)
    for x in xs:
        z = _contract(x[:32768, idx]).astype(float)
        z = (z - z.mean(0)) * weights
        size = next_fast_len(len(z) + length)
        spectrum = np.abs(rfft(z, n=size, axis=0)) ** 2
        ac += irfft(spectrum.sum(1), n=size)[:length + 1]
    ac /= max(ac[0], 1e-12)
    peaks, _ = find_peaks(ac, height=0.2, prominence=0.2)
    peaks = peaks[peaks >= 24]
    return float(ac[1]), int(peaks[0]) if len(peaks) else 0


def _estimate_period_1d(x: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, dtype=np.float64).ravel()
    n = len(x)
    length = min(512, n // 3)
    if length < 8:
        return 0.0, 0
    z = x - x.mean()
    std = z.std()
    if std < 1e-8:
        return 0.0, 0
    z = z / std
    size = next_fast_len(n + length)
    spec = np.abs(rfft(z, n=size)) ** 2
    ac = irfft(spec, n=size)[:length + 1]
    ac /= max(ac[0], 1e-12)
    peaks, _ = find_peaks(ac, height=0.15, prominence=0.10, distance=6)
    peaks = peaks[peaks >= 10]
    if len(peaks) == 0:
        return float(ac[1]), 0
    best = peaks[np.argmax(ac[peaks])]
    for p in peaks:
        if p < best and ac[p] >= 0.85 * ac[best]:
            best = p
            break
    return float(ac[1]), int(best)


def _fps_bank(X: np.ndarray, cap: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Stratified farthest-point phase-space coverage."""
    n = len(X)
    if n <= cap:
        return np.ascontiguousarray(X, dtype=np.float32), np.arange(n)
    pool_idx = np.linspace(0, n - 1, min(n, 3 * cap)).astype(int)
    pool = X[pool_idx].astype(np.float32)
    if len(pool) <= cap:
        return np.ascontiguousarray(pool, dtype=np.float32), pool_idx
    m = len(pool)
    norms = np.einsum("ij,ij->i", pool, pool)
    chosen = np.empty(cap, dtype=int)
    chosen[0] = 0
    min_d = np.full(m, np.inf, dtype=np.float32)
    for i in range(cap):
        c = pool[chosen[i]]
        d = norms + norms[chosen[i]] - 2.0 * (pool @ c)
        np.minimum(min_d, d, out=min_d)
        if i + 1 < cap:
            chosen[i + 1] = int(np.argmax(min_d))
    return np.ascontiguousarray(pool[chosen], dtype=np.float32), pool_idx[chosen]


def _pool(sequences: list[np.ndarray], length: int, cap: int, stride: int = 1):
    sizes = np.array([max(0, (len(s) - length) // stride + 1) for s in sequences])
    ends = sizes.cumsum()
    if ends[-1] == 0:
        raise ValueError("No complete reference window.")
    chosen = np.linspace(0, ends[-1] - 1, min(cap, ends[-1]), dtype=int)
    offsets = np.cumsum([0] + [len(s) + length for s in sequences])
    for j, stop in enumerate(ends):
        pos = stop - sizes[j]
        idx = (chosen[(chosen >= pos) & (chosen < stop)] - pos) * stride
        if len(idx):
            yield j, idx, offsets[j] + idx


def _windows(z: np.ndarray, win: int, nodes: int, starts: np.ndarray):
    edges = np.linspace(0, win, nodes + 1).astype(int)
    total = np.vstack([np.zeros((1, z.shape[1])), z.cumsum(0, dtype=float)])
    a = total[starts[:, None] + edges[None, :]]
    u = np.diff(a, axis=1) / np.diff(edges)[None, :, None]
    return u[:, ::-1].copy(), edges


def _localize(cost: np.ndarray, block: np.ndarray, starts: np.ndarray, edges: np.ndarray, T: int) -> np.ndarray:
    centers = starts + edges[-1] // 2
    w = np.interp(np.arange(T), centers, cost)
    points = np.zeros(T + 1)
    count = np.zeros(T + 1)
    changes = np.diff(block, axis=1, prepend=0.0, append=0.0)
    for j in range(len(edges)):
        points[starts + edges[j]] += changes[:, j]
    count[starts] += 1
    count[starts + edges[-1]] -= 1
    p = np.maximum(points[:-1].cumsum(), 0.0) / np.maximum(1, count[:-1].cumsum())
    return np.column_stack([w, p])


# ---------------------------------------------------------------------------
# Coordinate anatomy & micro-scale coupling (training-only)
# ---------------------------------------------------------------------------

class _SensorCoordinates:
    """Training-only channel selection, scaling, whitening, and 1-step coupling."""

    def __init__(self, use_rs: bool = True, blocks: int = 6):
        self.coord_c = 5.0
        self.whiten_reg = 0.10
        self.use_rs = use_rs
        self.use_micro = True
        self.max_rich_step = 6
        self.blocks = blocks

    def fit_sources(self, xs: list[np.ndarray]) -> "_SensorCoordinates":
        low = np.min([x.min(0) for x in xs], axis=0)
        high = np.max([x.max(0) for x in xs], axis=0)
        self.low, self.high = low, high

        idx, rate = _channels(xs)
        self.discrete = not rate.any()
        if self.discrete:
            self.idx = np.arange(len(low))
            rate = np.ones(len(low), dtype=float)
        else:
            self.idx = idx

        d = len(self.idx)
        w_rhythm = (rate + 0.01) / (rate.max() + 0.01)
        self.ac, self.period = _rhythm(xs, self.idx, w_rhythm)
        self.slow = self.ac > 0.995
        self.rich = (not self.discrete) and (np.count_nonzero(rate > 0.25) >= 3)
        self.power, self.velocity = 1.0, 0.0

        if self.slow:
            self.step, self.power = 2, 2.0
        elif self.period and self.ac > 0.7 and (rate > 0.5).any():
            self.step = int(np.clip(round(self.period / 10), 6, 24))
            if self.rich and self.max_rich_step is not None:
                self.step = min(self.step, self.max_rich_step)
            self.velocity = 2.0 if not self.rich else 0.0
        else:
            self.step = 1 if (self.ac < 0.1 and rate.max() > 0.5) else 4
        self.step = min(self.step, max(1, min(map(len, xs)) // (self.blocks + 1)))
        self.window = self.blocks * self.step
        self.weight = (w_rhythm ** self.power).astype(np.float32)

        if self.use_rs and len(xs) > 1 and not self.discrete:
            means = np.array([x[:, self.idx].mean(0, dtype=float) for x in xs])
            self.rs_center = means.mean(0).astype(np.float32)
            between = means.var(0)
            within = np.mean([x[:, self.idx].var(0, dtype=float) for x in xs], axis=0)
            self.gain = (between / (between + within + 1e-6)).astype(np.float32)
            self.rs_limit = np.maximum(np.abs(means - self.rs_center).max(0), 0.25).astype(np.float32)
        else:
            self.rs_center = np.zeros(d, dtype=np.float32)
            self.gain = np.zeros(d, dtype=np.float32)
            self.rs_limit = np.ones(d, dtype=np.float32)

        self.whiten = None
        if self.rich and d <= 64:
            sample = np.vstack([
                _huber_coord(
                    self._prep_states(x)[::max(1, len(x) // max(1, 8000 // len(xs)))],
                    self.coord_c,
                ) * self.weight
                for x in xs
            ])
            centered = sample - sample.mean(0, dtype=float)
            cov = centered.T @ centered / max(len(centered), 1)
            lam, basis = np.linalg.eigh(cov)
            reg = self.whiten_reg * max(float(np.mean(np.maximum(lam, 0.0))), 1e-4)
            self.whiten = ((basis / np.sqrt(np.maximum(lam, 0.0) + reg)) @ basis.T).astype(np.float32)

        self.micro_A = None
        if self.use_micro and self.rich and d <= 64:
            cur_list, nxt_list = [], []
            for x in xs:
                s = self._prep_states(x)
                stride = max(1, (len(s) - 1) // max(1, 16000 // len(xs)))
                c0 = s[:-1:stride]
                c1 = s[1::stride][:len(c0)]
                cur_list.append(c0)
                nxt_list.append(c1)
            X0 = np.vstack(cur_list).astype(np.float64)
            X1 = np.vstack(nxt_list).astype(np.float64)
            self.micro_mu = X0.mean(0).astype(np.float32)
            X0c = X0 - self.micro_mu
            X1c = X1 - self.micro_mu
            gram = X0c.T @ X0c
            ridge = 1e-2 * max(float(np.trace(gram)) / d, 1e-4)
            self.micro_A = np.linalg.solve(gram + ridge * np.eye(d), X0c.T @ X1c).astype(np.float32)
            innov = X1c - X0c @ self.micro_A
            cov_in = (innov.T @ innov) / max(len(innov), 1)
            lam_i, vec_i = np.linalg.eigh(cov_in)
            reg_i = max(0.05 * float(np.mean(np.maximum(lam_i, 0.0))), 0.01)
            self.micro_W = ((vec_i / np.sqrt(np.maximum(lam_i, 0.0) + reg_i)) @ vec_i.T).astype(np.float32)
            cov_s = (X0c.T @ X0c) / max(len(X0c), 1)
            lam_s, vec_s = np.linalg.eigh(cov_s)
            reg_s = max(0.05 * float(np.mean(np.maximum(lam_s, 0.0))), 0.01)
            self.static_W = ((vec_s / np.sqrt(np.maximum(lam_s, 0.0) + reg_s)) @ vec_s.T).astype(np.float32)
            e_in = np.mean((innov.astype(np.float32) @ self.micro_W) ** 2, axis=1)
            e_st = np.mean((X0c.astype(np.float32) @ self.static_W) ** 2, axis=1)
            self.micro_cal = _cal_scale(e_in + e_st)
        return self

    def _baseline(self, x: np.ndarray) -> np.ndarray:
        y = x[:, self.idx] - self.rs_center
        if not self.gain.any():
            return np.zeros_like(y)
        prior = np.zeros_like(y)
        np.cumsum(np.clip(y[:-1], -self.rs_limit, self.rs_limit), axis=0, out=prior[1:])
        base = (prior * self.gain / (np.arange(len(y))[:, None] + 32.0)).astype(np.float32)
        if self.rich:
            base *= 4.0 / (1.0 + 3.0 * self.gain)
        return base

    def _prep_states(self, x: np.ndarray) -> np.ndarray:
        if self.discrete:
            return np.minimum(np.abs(x - self.low), np.abs(x - self.high)).astype(np.float32)
        if self.gain.any():
            return (x[:, self.idx] - self._baseline(x)).astype(np.float32)
        return x[:, self.idx].astype(np.float32)

    def micro(self, x: np.ndarray) -> np.ndarray:
        if self.micro_A is None:
            return np.zeros(len(x))
        xc = x - self.micro_mu
        e = np.zeros_like(xc)
        e[1:] = xc[1:] - xc[:-1] @ self.micro_A
        err = np.mean((e @ self.micro_W) ** 2 + (xc @ self.static_W) ** 2, axis=1)
        return np.maximum(err - self.micro_cal[0], 0.0) / self.micro_cal[1]


def _block_features(coord: _SensorCoordinates, s: np.ndarray) -> np.ndarray:
    if coord.discrete:
        z = s
    elif s.shape[1] > 64:
        a = np.abs(s)
        z = (np.sign(s) * (np.minimum(a, 3.0) + np.log1p(np.maximum(a - 3.0, 0.0)))).astype(np.float32) * coord.weight
    else:
        z = _huber_coord(s, coord.coord_c) * coord.weight
        if coord.whiten is not None:
            z = z @ coord.whiten
    return _rolling(z, coord.step) if coord.step > 1 else z


# ---------------------------------------------------------------------------
# Primary rollout subspace & local affine state atlas
# ---------------------------------------------------------------------------

class _Spectrum:
    """Row-space PCA via the smaller Gram matrix, discarding numerical null modes."""

    def __init__(self, a: np.ndarray):
        n, d = a.shape
        if d <= n:
            lam, V = np.linalg.eigh(a.T @ a / n)
        else:
            lam, Q = np.linalg.eigh(a @ a.T / n)
        i = np.flatnonzero(lam > max(1e-12, lam[-1] * 1e-12))[::-1]
        self.val = lam[i]
        self.cols = V[:, i] if d <= n else a.T @ Q[:, i] / np.sqrt(n * self.val)


def _invert_ridge(delta: np.ndarray, v: np.ndarray, rho: np.ndarray) -> np.ndarray:
    gram = v @ v.swapaxes(-2, -1)
    gram += np.asarray(rho)[..., None, None] * np.eye(v.shape[-2])
    rhs = v @ delta[..., None]
    return np.linalg.solve(gram, rhs)[..., 0]


class _Atlas:
    """Anchor-centered family of local affine neighborhoods in subspace coordinates."""

    def __init__(self, bank: np.ndarray, k: int = 5):
        self.bank = np.ascontiguousarray(bank, dtype=np.float64)
        self.k = k = min(k, len(self.bank))
        self.norm = _sq(self.bank)
        row = np.arange(len(self.bank))
        self.ids = np.empty((len(row), k), dtype=np.intp)
        self.ids[:, 0] = row
        for lo in range(0, len(row), 512):
            ix = row[lo:lo + 512]
            d = self.norm[ix, None] + self.norm[None, :] - 2.0 * (self.bank[ix] @ self.bank.T)
            d[np.arange(len(ix)), ix] = np.inf
            self.ids[ix, 1:] = np.argsort(d, axis=1, kind="stable")[:, :k - 1]
        near = self.bank[self.ids]
        dist = np.sqrt(_sq(near - self.bank[:, None]))
        self.radius = np.where(dist > 0, dist, np.inf).min(axis=1)
        self.radius[~np.isfinite(self.radius)] = 0.0
        centered = near - near.mean(1, keepdims=True)
        values, vectors = np.linalg.eigh(centered @ centered.swapaxes(-2, -1))
        keep = (values > 0) & (values >= 0.05 * values[:, -1:])
        project = (vectors * keep[:, None, :]) @ vectors.swapaxes(-2, -1)
        self.v = project @ centered
        self.energy = _sq(self.v).sum(1)

    def index(self, q: np.ndarray) -> np.ndarray:
        return (self.norm[None, :] - 2.0 * (q @ self.bank.T)).argmin(axis=1)


def _companion_rollout(windows: np.ndarray, d: int, history: int, relative: bool = False):
    """Fit one-block companion transition from capped history encoder and roll out."""
    n = len(windows)
    p = history * d
    x, y = windows[:, -p:], windows[:, :-p]
    mx, my = x.mean(0), y.mean(0)
    z = x - mx
    spec = _Spectrum(z)
    V = spec.cols[:, :64]
    r = len(spec.val[:64])
    code = z @ V
    reg = 0.001 * max(1e-6, spec.val[:r].sum() / max(r, 1))
    inv = V @ (code.T / (n * (spec.val[:r, None] + reg)))
    B_all = inv @ (y - my)
    B = B_all[:, -d:]
    F = np.zeros((p + 1, p + 1))
    F[:-1, :d] = B
    F[-1, :d] = my[-d:] - mx @ B
    F[:p - d, d:p] = np.eye(p - d)
    F[-1, -1] = 1.0
    seq = [F[:, :d]]
    for _ in range(y.shape[1] // d - 1):
        seq.append(F @ seq[-1])
    h = np.hstack(seq[::-1])
    if relative:
        u = h.reshape(len(h), -1, d)
        u -= (u.sum(1) + np.eye(p + 1, p).reshape(p + 1, history, d).sum(1))[:, None, :] / u.shape[1]
    H = np.column_stack((h, np.eye(p + 1, p)))
    return H, spec


class _NoiseMetric:
    """Precision weighting orthogonal to high-variance rollout directions."""

    def __init__(self, a: np.ndarray, rank: int, precise: bool):
        self.precise = precise
        if not precise:
            return
        spec = _Spectrum(a)
        self.V = spec.cols
        avg = max(spec.val.sum() / a.shape[1], 1e-6)
        self.g = np.sqrt(1.5 * avg / (spec.val + 0.04 * avg))
        self.g[:rank] = 1.0
        self.floor = np.sqrt(1.5 / 0.04)

    def __call__(self, z: np.ndarray) -> np.ndarray:
        if not self.precise:
            return z
        return self.floor * z + ((z @ self.V) * (self.g - self.floor)) @ self.V.T


class _Graph:
    """Local affine inverse over rolled-out trajectories of a low-rank initial state."""

    def __init__(self, starts: np.ndarray, decoder: np.ndarray, center: np.ndarray, metric: _NoiseMetric):
        self.center = center
        self.metric = metric
        self.proj, R = np.linalg.qr(metric(decoder).T, mode="reduced")
        self.bank = starts @ R.T
        self.atlas = _Atlas(self.bank)

    def inverse(self, w: np.ndarray, blocked: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        z = self.metric(w - self.center)
        q = z @ self.proj
        normal = z - q @ self.proj.T
        a = self.atlas
        if blocked is None:
            i = a.index(q)
        else:
            dist = a.norm[None, :] - 2.0 * (q @ a.bank.T)
            reject = blocked[:, a.ids].any(2)
            reject[reject.all(1)] = False
            dist[reject] = np.inf
            i = dist.argmin(1)
        diff = q - self.bank[i]
        V = a.v[i]
        r = a.radius[i]
        rel = np.divide(np.sqrt(_sq(diff)), r, out=np.zeros(len(q)), where=r > 0)
        rho = np.maximum(1e-4, a.energy[i] * np.maximum(0.05 / a.k, rel - 1.0))
        alpha = _invert_ridge(diff, V, rho)
        cost = rho * _sq(alpha)
        residual = diff - (alpha[:, None, :] @ V)[:, 0, :]
        return _sq(normal), _sq(residual) + cost


class _Dynamics:
    def __init__(self, m: _SensorCoordinates, rows: list[np.ndarray]):
        self.coord = m
        d = len(m.idx)
        B = m.blocks
        self.blocks = B
        self.d = d
        self.width = d * B
        p = B // 2
        precise = m.rich and d <= 64
        indices, offsets, windows, cal_rows = [], [], [], []
        t = 0
        for s in rows:
            f = _block_features(m, s)
            idx0 = np.linspace(m.window - 1, len(s) - 1, min(len(s) - m.window + 1, max(1, 1024 // len(rows))), dtype=int)
            windows.append(self.design(f, idx0, False))
            indices.extend(idx0 + t)
            pos = np.linspace(m.window - 1, len(s) - 1, min(len(s) - m.window + 1, max(1, 2048 // len(rows))), dtype=int)
            cal_rows.append(self.design(f, pos))
            offsets.extend(pos + t)
            t += len(s) + m.window
        blocked = abs(np.subtract.outer(offsets, indices)) < m.window
        w = np.vstack(windows)
        h, spec = _companion_rollout(w, d, p, relative=False)
        x = w[:, -p * d:]
        mu = x.mean(0)
        code = x - mu
        k = min(16 if m.rich else 32, len(spec.val))
        if m.rich:
            k = min(k, 1 + int(np.searchsorted(np.cumsum(spec.val), 0.92 * spec.val.sum())))
        encoder = spec.cols[:, :k]
        starts = code @ encoder

        def contrast(v: np.ndarray) -> np.ndarray:
            if not m.velocity:
                return v
            u = v.reshape(len(v), B, d)
            return (u + m.velocity * (u - u.mean(1, keepdims=True))).reshape(v.shape)

        decoder = contrast(encoder.T @ h[:-1])
        center = contrast((mu @ h[:-1] + h[-1])[None, :])[0]
        metric = _NoiseMetric(contrast(code @ h[:-1]), k, precise)
        self.chart = _Graph(starts, decoder, center, metric)

        w_cal = np.vstack(cal_rows)
        law, state = self.chart.inverse(w_cal, blocked)
        a_scale = _cal_scale(law / self.width)[1]
        b_scale = _cal_scale(state / self.width)[1]
        self.weights = np.sqrt((a_scale + b_scale) / np.array([a_scale, b_scale]))
        self.cal = _cal_scale(self.evaluate(w_cal, blocked))

    def design(self, f: np.ndarray, ends: np.ndarray, contrast: bool = True) -> np.ndarray:
        m = self.coord
        u = f[ends[:, None] - np.arange(m.blocks) * m.step].astype(float)
        if contrast and m.velocity:
            u += m.velocity * (u - u.mean(1, keepdims=True))
        return u.reshape(len(ends), -1)

    def evaluate(self, w: np.ndarray, blocked: np.ndarray | None = None) -> np.ndarray:
        law, state = self.chart.inverse(w, blocked)
        val = self.weights[0] * law + self.weights[1] * state
        if self.coord.slow:
            u = w.reshape(len(w), self.blocks, self.d)
            damp = np.where(((u[:, 0] - u[:, -1]) * u[:, 0]).sum(1) < 0, 0.1, 1.0)
        else:
            damp = 1.0
        return val * damp / self.width


# ---------------------------------------------------------------------------
# Fine-scale waveform trajectories & centered micro-score
# ---------------------------------------------------------------------------

def _response_basis(residual: np.ndarray, dim: int, centered: bool, order: np.ndarray) -> np.ndarray:
    k, m = residual.shape
    if centered:
        chart = np.kron(helmert(m // dim).T, np.eye(dim))
        Z = residual @ chart
    else:
        chart = None
        Z = residual
    s, V = np.linalg.eigh(Z.T @ Z / k)
    s = np.maximum(s, 0.0)
    cuts = np.array_split(np.argsort(order), 2)
    if k >= 8:
        blocks = [(Z[ix] @ V).var(0) for ix in cuts]
        supported = np.minimum(*blocks)
    else:
        supported = s
    rank_limit = max(0, len(s) - max(2, dim))
    floor = max(1e-12, 1e-10 * s[-1], float(np.quantile(s, 0.25)) * 1.25)
    allow = (supported > floor) & (s > floor)
    keep = np.flatnonzero(allow)[-rank_limit:] if rank_limit else np.zeros(0, dtype=int)
    return V[:, keep] if chart is None else chart @ V[:, keep]


class _Waveform:
    """Unified bin-trajectory local affine inversion around a phase origin."""

    def __init__(self, seqs: list[np.ndarray], length: int, nodes: int, relative: bool, unit: bool):
        self.w = length
        self.nodes = nodes
        self.relative = relative
        self.unit = unit
        self.stride = max(1, length // 8)
        self.models = self._train(seqs)
        splits = [3 * len(x) // 4 for x in seqs]
        tail = any(len(x) - n >= 4 * length for x, n in zip(seqs, splits))
        sub = self._train([x[:n] for x, n in zip(seqs, splits)]) if tail else self.models
        ref = []
        offset = 0
        for x, n in zip(seqs, splits):
            cuts = np.arange(0, len(x) - length + 1, self.stride)
            if tail:
                cuts = cuts[cuts >= n]
            if not len(cuts):
                offset += len(x) + length
                continue
            if not tail:
                cuts = cuts[np.linspace(0, len(cuts) - 1, min(len(cuts), 2048), dtype=int)]
            a, edges = self._design(x, cuts)
            p = self._evaluate(sub, a, cuts + offset, False, not tail)[0]
            aligned = _localize(p.mean(1), p, cuts, edges, len(x))
            aligned = aligned[cuts[0] + length // 2:cuts[-1] + length // 2 + 1]
            ref.append(aligned)
            offset += len(x) + length
        low, sd = _inn_scale(np.vstack(ref), 1.0)
        self.cal = low, np.maximum(sd, 1e-4)

    def _design(self, x: np.ndarray, cuts: np.ndarray):
        w, e = _windows(x, self.w, self.nodes, cuts)
        if self.relative:
            w -= w.mean(1, keepdims=True)
            if self.unit:
                w /= np.maximum(0.15, np.sqrt((w * w).mean(1, keepdims=True)))
        return w.reshape(len(cuts), -1), e

    def _train(self, seqs: list[np.ndarray]):
        rows, origins = [], []
        for j, i, t in _pool(seqs, self.w, 6144):
            rows.append(self._design(seqs[j], i)[0])
            origins.append(t)
        w = np.vstack(rows)
        _, ids = _fps_bank(w, 2048)
        ids = ids[np.sort(np.unique(w[ids], axis=0, return_index=True)[1])]
        d = seqs[0].shape[1]
        H, _ = _companion_rollout(w, d, (self.nodes + 1) // 2, self.relative)
        p = len(H) - 1
        residual = w[:, :-p] - w[:, -p:] @ H[:-1, :-p] - H[-1, :-p]
        V = _response_basis(residual, d, self.relative, np.arange(len(w)))
        tangent = np.vstack([H[:-1], np.pad(V.T, ((0, 0), (0, p)))])
        Q = np.linalg.qr(tangent.T, mode="reduced")[0]
        return w[ids], np.concatenate(origins)[ids], Q @ Q.T

    def _evaluate(self, models, a: np.ndarray, cuts: np.ndarray, rec: bool, exclude: bool) -> list[np.ndarray]:
        bank, origins, proj = models
        ix = np.linspace(0, len(a) - 1, min(2048, len(a)), dtype=int)
        refs = [(bank, False)]
        if rec and len(a) > 16:
            refs.append((a[ix], True))
        result = []
        for ref, test in refs:
            k = min(len(ref), 5)
            norm = _sq(ref).astype(np.float32)
            fast = np.ascontiguousarray(ref, dtype=np.float32)
            rows = np.empty((len(a), self.nodes))
            for i in range(0, len(a), 512):
                sl = slice(i, i + 512)
                z = a[sl]
                dist = norm[None, :] - 2.0 * (z.astype(np.float32) @ fast.T)
                if test:
                    dist[abs(cuts[sl, None] - cuts[ix][None, :]) < self.w] = np.inf
                elif exclude:
                    ok = abs(cuts[sl, None] - origins[None, :]) >= self.w
                    good = ok.sum(1) >= k
                    dist[good] = np.where(ok[good], dist[good], np.inf)
                ids = np.argpartition(dist, k - 1, axis=1)[:, :k]
                if test:
                    bad = ~np.isfinite(np.take_along_axis(dist, ids, axis=1)).all(1)
                near = ref[ids]
                mu = near.mean(1)
                u = z - mu
                D = (near - mu[:, None]) @ proj
                gram = D @ D.swapaxes(1, 2)
                rho = np.maximum(1e-4, 0.05 * gram.trace(axis1=1, axis2=2) / k)
                coef = np.linalg.solve(gram + rho[:, None, None] * np.eye(k), D @ u[:, :, None])
                e = u - (D.swapaxes(1, 2) @ coef)[..., 0]
                profile = (e.reshape(len(u), self.nodes, -1) ** 2).mean(2)[:, ::-1]
                if test:
                    profile[bad] = np.nan
                rows[sl] = profile
            if test:
                rows = np.where(np.isfinite(rows), rows, result[0])
            result.append(rows)
        return result

    def score(self, x: np.ndarray) -> np.ndarray | None:
        cuts = np.arange(0, len(x) - self.w + 1, self.stride)
        if not len(cuts):
            return None
        a, e = self._design(x, cuts)
        parts = self._evaluate(self.models, a, cuts, self.relative, False)
        p = parts[0]
        v = _localize(p.mean(1), p, cuts, e, len(x))
        if len(parts) > 1:
            z = parts[1]
            recurrence = _localize(z.mean(1), z, cuts, e, len(x))
            v = np.sqrt(np.maximum(v, 0.0) * np.maximum(recurrence, 0.0))
        q = _excess(v, self.cal)
        return q[:, 0] ** 2 + 0.36 * q[:, 1] ** 2


def _micro_data(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = sliding_window_view(s, 17)
    X = np.column_stack([w[:, :8], w[:, 9:]])
    m = X.mean(1)
    return X - m[:, None], w[:, 8] - m


def _micro_fit(seqs: list[np.ndarray]) -> list[tuple]:
    out = []
    for j in range(seqs[0].shape[1]):
        rows = [s[:, j] for s in seqs]
        u, v = zip(*(_micro_data(s) for s in rows))
        X, y = np.vstack(u), np.concatenate(v)
        G = X.T @ X
        B = np.linalg.solve(G + 0.001 * max(1e-4, G.trace() / len(G)) * np.eye(len(G)), X.T @ y)
        err = _inn_scale((y - X @ B) ** 2, 1.0)
        x0 = np.concatenate([x[:-1] for x in rows])
        x1 = np.concatenate([x[1:] for x in rows])
        curve = None
        if x0.std() > 0 and x1.std() > 0 and np.corrcoef(x0, x1)[0, 1] < 0.95:
            curve = _inn_scale(np.concatenate([np.diff(s, n=2) ** 2 for s in rows]), 1.0)
        out.append((B, err, curve))
    return out


def _micro_score(s: np.ndarray, params: list[tuple]) -> np.ndarray:
    total = np.zeros(len(s))
    for col, (b, cal, curve) in zip(s.T, params):
        if len(s) >= 17:
            X, y = _micro_data(col)
            total[8:8 + len(X)] += _excess((y - X @ b) ** 2, cal) ** 2
        if curve is not None and len(s) >= 3:
            total[1:len(s) - 1] += 0.25 * _excess(np.diff(col, n=2) ** 2, curve) ** 2
    return total / s.shape[1]


# ---------------------------------------------------------------------------
# Multi-resolution bidirectional innovation bank
# ---------------------------------------------------------------------------

def _inn_maps(v: np.ndarray, b: int, L: int, hs: list[int], lam: float) -> dict[int, np.ndarray]:
    size = (L - 1) * b
    t = np.linspace(size, len(v) - b - 1, min(16384, len(v) - b - size), dtype=int)
    x, y = _past(v, b, L, t), v[t + b]
    mx, my = x.mean(0), y.mean(0)
    x = x - mx
    gram = x.T @ x
    ridge = lam * max(1e-6, gram.trace() / len(gram))
    B = np.linalg.solve(gram + ridge * np.eye(len(gram)), x.T @ (y - my))
    p, d = B.shape
    T = np.eye(p + 1)
    T[:-1, :d] = B
    T[-1, :d] = my - mx @ B
    T[:-1, d:p] = np.eye(p, p - d)
    H = np.eye(p + 1, d)
    result = {}
    for j in range(1, max(hs) + 1):
        H = T @ H
        if j in hs:
            result[j] = H.copy()
    return result


def _inn_errors(v: np.ndarray, b: int, L: int, h: int, M: np.ndarray) -> np.ndarray:
    out = np.zeros_like(v)
    offset = (L + h - 1) * b
    for start in range(offset, len(v), 8192):
        t = np.arange(start, min(start + 8192, len(v)))
        out[t] = v[t] - (_past(v, b, L, t - h * b) @ M[:-1] + M[-1])
    return out


def _inn_pair(v: np.ndarray, b: int, L: int, h: int, F: np.ndarray, R: np.ndarray):
    f = _inn_errors(v, b, L, h, F)
    r = _inn_errors(v[::-1], b, L, h, R)[::-1]
    lag = (L + h - 1) * b
    left = np.arange(len(v)) >= lag
    right = np.arange(len(v)) < len(v) - lag
    den = np.maximum(1, left.astype(int) + right)
    law = ((f * f).mean(1) + (r * r).mean(1)) / den
    f[:lag] = r[:lag]
    r[-lag:] = f[-lag:]
    joint = np.sign(f + r) * np.sqrt(abs(f * r))
    return (
        np.pad(joint, ((b // 2, (b - 1) // 2), (0, 0)), mode="edge"),
        np.pad(law, (b // 2, (b - 1) // 2), mode="edge"),
    )


def _inn_moment(e: np.ndarray, w: int, center: float) -> tuple[np.ndarray, np.ndarray]:
    p = (e * e).mean(1)
    a, r = _smooth(p, w), _flank(p, w)
    if center > 0.0:
        a -= center * (_smooth(e, w) ** 2).mean(1)
        r -= center * (_flank(e, w) ** 2).mean(1)
    return np.sqrt(np.maximum(a, 0.0)), np.sqrt(np.maximum(r, 0.0))


def _inn_level(v: np.ndarray, mu: np.ndarray, b: int) -> np.ndarray:
    raw = ((v - mu) ** 2).mean(1)
    return np.pad(raw, (b // 2, (b - 1) // 2), mode="edge")


def _inn_denom(seq: list[np.ndarray]) -> float:
    arr = seq[0] if len(seq) == 1 else np.concatenate(seq)
    mid, high = np.quantile(arr, [0.5, 0.99])
    return float(max(high, 3.0 * mid, 1e-7))


@dataclass
class _Band:
    b: int
    L: int
    mu: np.ndarray
    F: dict
    R: dict
    levels: list
    horizons: dict


class _InnovationBank:
    """Offline multi-resolution bidirectional innovation bank."""

    def fit(self, x: np.ndarray, detail: float) -> "_InnovationBank":
        x = np.asarray(x, dtype=np.float64)
        self.detail = detail
        self.dim = x.shape[1]
        self.bands = []
        n = len(x)
        for b in (1, 4, 16, 64):
            if n < 8 * b:
                continue
            L = max(1, min(round(6 + 10 * detail), 192 // self.dim, n // b // 3))
            hs = [h for h in (1, 2, 4, 8) if (L + h + 2) * b <= n and (h <= 4 or detail > 0.25)]
            if not hs:
                continue
            ref = _blockavg(x, b)
            mu = ref.mean(0)
            reg = 0.005 - 0.004 * detail
            F = _inn_maps(ref, b, L, hs, reg)
            R = _inn_maps(ref[::-1], b, L, hs, reg)
            band = _Band(b, L, mu, F, R, [], {})
            level = _inn_level(ref, mu, b)
            for fac in (1, 3, 9, 27):
                w = min(b * fac, n // 12)
                band.levels.append((w, _inn_scale(_smooth(np.sqrt(level), w), 1.0)))
            for h in hs:
                if h not in (1, 4) and b * h <= 16 and detail < 0.25:
                    continue
                lag = (L + h - 1) * b
                use_gain = b * h > 16 and b >= 16 and h <= 4
                local = (2 * (L + h) + 1) * b <= n and not (h in (2, 8) and detail < 0.25)
                widths = [min(b * k, n // 12) for k in ((3, 12) if detail < 0.25 else (3, 9, 27))] if local else []
                if not use_gain and not widths:
                    continue
                if len(ref) >= 2 * lag:
                    e, energy = _inn_pair(ref, b, L, h, F[h], R[h])
                    gain = (_inn_denom([energy]), _inn_denom([level])) if use_gain else None
                    cal = []
                    if widths:
                        floor = 0.5 * np.median(np.linalg.norm(e, axis=1) / np.sqrt(self.dim)) + 1e-5
                        for w in widths:
                            if len(e) >= 12 * w:
                                near, far = _inn_moment(e, w, detail)
                                f = floor * detail + (1.0 - detail) * max(1e-5, 0.5 * np.median(near))
                                cal.append((w, f, _inn_scale(near / (far + f), detail)))
                    if gain or cal:
                        band.horizons[h] = (gain, cal)
            self.bands.append(band)
        if not self.bands:
            raise ValueError("Insufficient training length for innovation bank.")
        return self

    def score(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        total, base, absolute = np.zeros((3, len(x)))
        weight = ngain = count = 0
        for band in self.bands:
            b, L = band.b, band.L
            if len(x) < b:
                continue
            v = _blockavg(x, b)
            level = _inn_level(v, band.mu, b)
            for w, ref in band.levels:
                if len(x) >= w:
                    absolute += _excess(_smooth(np.sqrt(level), w), ref) ** 2
                    count += 1
            for h, (gain, cal) in band.horizons.items():
                if len(v) < 2 * (L + h - 1) * b:
                    continue
                e, energy = _inn_pair(v, b, L, h, band.F[h], band.R[h])
                if gain:
                    base += np.log1p(energy / gain[0]) - np.log1p(level / gain[1])
                    ngain += 1
                for w, f, ref in cal:
                    if len(x) >= 12 * w:
                        a, hist = _inn_moment(e, w, self.detail)
                        total += _excess(a / (hist + f), ref) ** 2
                        weight += 1
        return (
            np.sqrt(total / max(1, weight)),
            base / max(1, ngain),
            np.sqrt(absolute / max(1, count)),
        )


# ---------------------------------------------------------------------------
# Public CISE estimator
# ---------------------------------------------------------------------------

class CISE(BaseDetector, BaseEstimator):
    """Offline semi-supervised CISE. Higher scores indicate greater deviation.

    The default configuration is shared across U and M. Contamination only
    affects the optional BaseDetector prediction threshold. The benchmark
    evaluates the continuous output of decision_function on the full record.
    """

    def __init__(self, offset: bool = True, contamination: float = 0.1):
        super().__init__(contamination=contamination)
        self.offset = offset

    def fit(self, X: np.ndarray, y=None) -> "CISE":
        """Fit on the supplied prefix of at least 100 rows. Ignore y."""
        a = _as_matrix(X)
        if len(a) < 100:
            raise ValueError(f"CISE requires at least 100 training rows, got {len(a)}.")
        self.n = len(a)
        self.mu = a.mean(0, dtype=float).astype(np.float32)
        self.sigma = a.std(0, dtype=float).astype(np.float32)
        self.sigma[self.sigma < 1e-6] = 1.0
        unique = {a[:, i].tobytes() for i in range(a.shape[1]) if np.ptp(a[:, i]) > 0}
        self.detail = 1.0 / max(1, len(unique)) ** 2
        src = np.ascontiguousarray((a - self.mu) / self.sigma)
        del a, unique

        self.coord = m = _SensorCoordinates(use_rs=self.offset, blocks=6).fit_sources([src])
        rows = m._prep_states(src)
        self.model = _Dynamics(m, [rows])
        d = len(m.idx)
        self.window = m.window
        self.cal = self.model.cal
        self.rate = (rows[1:] != rows[:-1]).sum(0) / (self.n - 1)
        self.absolute_shape = bool(m.gain.any() and d <= 5)
        y = src[:, m.idx].astype(float) if self.absolute_shape else rows.astype(float)
        del src, rows

        means = np.vstack([v.mean(0) for v in np.array_split(y, 8)])
        drift = float(np.var(means, axis=0).mean())
        ac, period = m.ac, m.period
        budget = min(48, 64 // d)
        self.fine = []
        if budget >= 11:
            clocks = [_estimate_period_1d(col) for col in y.T]
            ac = float(np.mean([c[0] for c in clocks]))
            period = int(np.median([c[1] for c in clocks]))
            main = min(len(y) // 3, int(np.clip(period, 16, 256))) if period >= 16 else (32 if ac > 0.5 else 16)
            lengths = [main]
            if main >= 48:
                lengths.append(max(16, main // 3))
            cap = min(2 * period, 384, len(y) // 3)
            if period >= 16 and cap > main + 16:
                lengths.append(cap)
            for length in lengths:
                for rel, unit in [(True, False), (True, True)] + ([(False, False)] if length == main else []):
                    weight = 1.0 if rel else max(0.15, 1.0 - 1.5 * drift) ** 2
                    self.fine.append((weight, _Waveform([y], length, min(length, budget), rel, unit)))
            self.micros = _micro_fit([y])
        self.amp = 8.0 * np.sqrt(np.clip(drift, 0.0, 1.0)) * ac ** 2 / (1.0 + period / 50.0)
        self.innov = _InnovationBank().fit(self._features(y), self.detail)
        self.smoothing = 1 + round(159 * (1.0 - self.detail))
        if m.micro_A is not None and not m.slow:
            self.smoothing = min(self.smoothing, max(8, self.window))
        self._set_n_classes(None)
        self.decision_scores_ = self._score(X)
        self._process_decision_scores()
        return self

    def _features(self, y: np.ndarray) -> np.ndarray:
        if self.coord.discrete:
            return y
        a = np.abs(y)
        w = (self.rate + 0.01) / (self.rate.max() + 0.01)
        return (self.detail * y + (1.0 - self.detail) * np.sign(y) * (np.minimum(a, 5.0) + np.log1p(np.maximum(a - 5.0, 0.0)))) * w

    def _primary(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = self.coord
        f = _block_features(m, s)
        ends = np.arange(self.window - 1, len(s), max(1, m.step // 2))
        vals = np.zeros(len(ends))
        for i in range(0, len(ends), 1024):
            sl = slice(i, i + 1024)
            vals[sl] = self.model.evaluate(self.model.design(f, ends[sl]))
        return ends, vals

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Score one complete record without replacing the prefix scores."""
        check_is_fitted(self, ["decision_scores_"])
        return self._score(X)

    def _score(self, data_test: np.ndarray) -> np.ndarray:
        x = _as_matrix(data_test)
        if x.shape[1] != len(self.mu):
            raise ValueError(f"Expected {len(self.mu)} channels, got {x.shape[1]}.")
        z = np.ascontiguousarray((x - self.mu) / self.sigma)
        m = self.coord
        s = m._prep_states(z)
        y = z[:, m.idx].astype(float) if self.absolute_shape else s.astype(float)
        n = len(s)
        blank = np.zeros(n)
        sensor = m.micro(s).astype(float)
        ends, vals = self._primary(s)
        fine = blank.copy()
        for weight, view in self.fine:
            v = view.score(y)
            if v is not None:
                fine += weight * v
        temporal = _micro_score(y, self.micros) if self.fine else blank
        burst, gain, level = self.innov.score(self._features(y))

        low, width = self.cal
        orb = np.interp(np.arange(n), ends + 1 - self.window // 2, vals) if len(ends) else blank.copy()
        orb = np.maximum(orb - low, 0.0) / width
        a = self.detail
        primary = np.log1p(orb + 0.8 * sensor)
        shape = fine + temporal
        energy = ((1.0 - 0.5 * a) * primary) ** 2 / (1 + len(self.fine)) + shape / len(m.idx) ** 4 + (a * self.amp * level) ** 2
        evidence = np.sqrt(energy)
        auxiliary = 0.25 if m.micro_A is not None and not m.slow else 1.0
        evidence *= 1.0 + auxiliary * (1.0 - a) * np.tanh(gain)
        b = auxiliary * (1.0 + 2.0 * a) * burst
        score = np.sqrt(evidence ** 2 + b ** 2 + 2.0 * (1.0 - a) * evidence * b)
        out = _smooth(score, self.smoothing)
        if out.shape != (n,) or not np.isfinite(out).all():
            raise ArithmeticError("CISE produced non-finite anomaly scores.")
        return out


def run_CISE(data_train: np.ndarray, data_test: np.ndarray, offset: bool = True) -> np.ndarray:
    """Fit CISE strictly on ``data_train`` and return offline anomaly scores for ``data_test``."""
    detector = CISE(offset=offset)
    detector.fit(data_train)
    return detector.decision_function(data_test).ravel()
