"""PhaseSpan: retrospective multiscale novelty scoring.

Yihao WANG (individual contributor)

The normal prefix supplies comparison windows and a reference geometry.
Retrospective views use the complete observation array, including its prefix.
All routing decisions use measurements, never the file name or labels.

References
----------
The TSB-AD DualRefKNN and DR-kNN submissions motivated comparisons with
both a training set and the rest of a recording. This implementation combines
its own block descriptors, delayed linear residuals, phase-attached pulse
scores and turn-to-turn excursions. No pretrained model is used.
"""

import numpy as np
from scipy.ndimage import (
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
    uniform_filter1d,
)
from scipy.signal import find_peaks

from .base import BaseDetector


def cols(x):
    """Drop constants, rescale channels and distinguish switches from analog signals."""
    lo = x.min(0)
    hi = x.max(0)
    use = hi > lo
    if not np.any(use):
        return x[:, :1].astype(np.float32), np.zeros(1, dtype=bool)
    y = x[:, use].copy()
    analog = np.any((y > lo[use]) & (y < hi[use]), axis=0)
    sd = y.std(0)
    cen = y.mean(0)
    y = (y - cen) / np.maximum(sd, (hi[use] - lo[use]) * 0.008)
    return y.astype(np.float32), analog


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    return (v - v.mean(0)) / (v.std(0) + 1.0e-7)


def positive(v):
    return np.clip(normalize(v), -0.7, 16)


def scale(M):
    mid = M.mean(0)
    spread = np.maximum(M.std(0), 0.012 * np.ptp(M, axis=0))
    return np.asarray((M - mid) / np.maximum(spread, 1e-5), np.float32)


def match(features, pos, train, width, mode="both", k=3):
    """Distances to prefix examples and nonoverlapping full-record analogues."""
    n = len(features)
    q = scale(features)
    if q.shape[1] > 75:
        # Deterministic dense projection for large channel sets.
        rng = np.random.default_rng(37681)
        signs = rng.integers(2, size=(q.shape[1], 48), dtype=np.int8) * 2 - 1
        q = np.ascontiguousarray(q @ signs.astype(np.float32))
    outputs = []
    for full in [False, True] if mode == "both" else [False]:
        limit = (
            n if full else int(np.searchsorted(pos, train - width / 2, side="right"))
        )
        limit = max(1, limit)
        indices = (
            np.arange(limit)
            if limit <= 900
            else np.linspace(0, limit - 1, 900).astype(int)
        )
        ref = q[indices]
        dist = np.zeros(n)
        for start in range(0, n, 384):
            follow = min(n, start + 384)
            tile = q[start:follow]
            m = np.maximum(
                0,
                np.sum(tile**2, axis=1)[:, None]
                + np.sum(ref**2, axis=1)[None, :]
                - 2 * (tile @ ref.T),
            )
            if full:
                close = np.abs(pos[start:follow, None] - pos[indices][None, :]) < width
                m[close] = np.inf
            nbrs = min(k, len(indices))
            s = np.partition(m, nbrs - 1, axis=1)[:, :nbrs]
            s[~np.isfinite(s)] = 0
            dist[start:follow] = np.sqrt(s).mean(1)
        outputs.append(positive(dist))
    return outputs


def pool(x, step):
    m = len(x) // step
    core = x[: m * step].reshape(m, step, x.shape[1])
    dx = np.diff(x, axis=0, prepend=x[:1])
    dif = dx[: m * step].reshape(m, step, x.shape[1])
    return (
        core.mean(1),
        (core * core).mean(1),
        core.min(1),
        core.max(1),
        np.abs(dif).mean(1),
        (dif * dif).mean(1),
    )


def extract(x, T):
    """Score statistics at different time scales using sampled reference patches."""
    x, analog = cols(x)
    n, p = x.shape
    step = max(1, int(np.ceil(n / 6000)))
    M, S, lo, hi, A, B = pool(x, step)
    pos = step * (np.arange(len(M)) + 0.5) - 0.5
    distinct = int(analog.sum())
    sel = analog if distinct else np.ones(p, dtype=bool)
    single = 0 < distinct <= 4
    parts = []
    sizes = [12, 32, 80, 200, 500, 1250]
    sizes = sorted({max(3, round(min(k, T / 5) / step)) for k in sizes})
    for u in sizes:
        if u * 3 > len(M):
            continue
        w = u * step

        def avg(a, width=u):
            return uniform_filter1d(a, width, axis=0, mode="nearest")

        mean = avg(M)
        std = np.sqrt(np.maximum(0, avg(S) - mean**2))
        mini = minimum_filter1d(lo, u, axis=0, mode="nearest")
        maxi = maximum_filter1d(hi, u, axis=0, mode="nearest")
        ad = avg(A)
        rms = np.sqrt(np.maximum(0, avg(B)))
        q = np.arange(0, len(M), max(1, u // 10))
        points = pos[q]
        feats = np.concatenate([d[q] for d in [mean, std, mini, maxi, ad, rms]], axis=1)
        bank = match(feats, points, T, w)
        if single:
            moments = []
            shapes = []
            sm = uniform_filter1d(M[:, sel], max(1, u // 10), axis=0)
            ix = np.clip(
                q[:, None] + np.rint(np.linspace(-0.47, 0.47, 14) * u).astype(int),
                0,
                len(M) - 1,
            )
            v = sm[ix, :]
            v = (v - v.mean(1, keepdims=True)) / np.maximum(
                0.04, v.std(1, keepdims=True)
            )
            for t, j in enumerate(np.flatnonzero(sel)):
                part = np.column_stack(
                    [d[q, j] for d in [mean, std, mini, maxi, ad, rms]]
                )
                moments.append(match(part, points, T, w))
                shapes.append(match(v[:, :, t], points, T, w))
            bank += list(np.mean(moments, axis=0)) + list(np.mean(shapes, axis=0))
        else:
            # Contrast between recent process states and the observed channel envelopes.
            def envelope(block, q=q, points=points, w=w):
                view = block[q][:, sel]
                tr = view[points < T - w * 0.5]
                if not len(tr):
                    tr = view[:1]
                low, high = tr.min(0), tr.max(0)
                d = np.maximum(0, np.maximum(low - view, view - high)) / np.maximum(
                    0.03, view.std(0)
                )
                return np.column_stack([np.max(d, axis=1), np.mean(d, axis=1)])

            ev = sum(envelope(z) for z in [mean, std, mini, maxi, ad, rms])
            train = ev[:, 0]
            mid = ev[:, 1]
            global_z = np.maximum(abs(scale(mean[q])), abs(scale(std[q])))
            bank += [
                positive(train),
                positive(mid),
                positive(global_z.max(1)),
                positive(global_z.mean(1)),
            ]
        # Spread each window score over the region it describes.
        s = np.column_stack([np.interp(pos, points, f) for f in bank])
        parts.append(uniform_filter1d(s, max(1, round(0.74 * u)), axis=0))
    bank = np.stack(parts)
    score = np.column_stack((bank.max(0), bank.mean(0)))
    score = positive(score)
    return np.column_stack([np.interp(np.arange(n), pos, f) for f in score.T]), single


def excite(x, T):
    """Measure sensor excursions and regularized residuals at several lags."""
    x, analog = cols(x)
    n, c = x.shape
    step = max(1, (n + 15499) // 15500)
    M, _, lo, hi, A, _ = pool(x, step)
    pos = step * (np.arange(len(M)) + 0.5) - 0.5
    t = max(3, T // step)
    diff = np.diff(x[:T], axis=0)
    smooth = np.mean(np.abs(diff) > 0.0001, axis=0)
    attr = []
    a1 = M[:t].min(0)
    a2 = M[:t].max(0)
    z = np.maximum(np.maximum(lo[:t].min(0) - lo, hi - hi[:t].max(0)), 0)
    concentration = np.mean(z > 0.0001, 0)
    incr = np.maximum(0.06, hi.max(0) - lo.min(0))
    novelty = z / incr
    sustained = novelty * np.exp(-concentration * 12)
    rare = sustained.max(1)
    attr.append(rare)
    attr.append(sustained.mean(1))
    attr.append(np.maximum(0, np.abs(M) - 1).mean(1))
    # A slow measurement whose normal range is exceeded only in a short episode.
    quality = np.clip(1 - (A[:t].mean(0) / incr) / 0.05, 0, 1) * np.minimum(
        1, (a2 - a1) / (0.15 * incr)
    )
    quality[~analog] = 0
    slow = (sustained * quality).max(1)
    attr.append(slow)
    ss = uniform_filter1d(slow, max(1, round(150 / step)))
    attr.append(ss)
    # Capture joint, delayed and transient breakdowns of a channel relationship.
    use = M
    if c > 64:
        prng = np.random.default_rng(81)
        use = M @ (prng.standard_normal((c, 56)).astype(np.float32) / np.sqrt(c))
    errors = []
    loose = []
    for q in sorted(
        {max(1, int(np.ceil(u / step))) for u in [1, 20, 100, 400, 1600] if u < T // 3}
    ):
        past = use[np.maximum(0, np.arange(len(use)) - q)]
        vec = scale(np.column_stack([use, use - past]))
        tr = vec[q:t]
        ctr = tr.mean(0)
        tr = tr - ctr
        C = (tr.T @ tr) / len(tr)
        for regularizer, output in [(0.002, errors), (0.15, loose)]:
            precision = np.linalg.inv(
                C.astype(float) + regularizer * np.eye(C.shape[0])
            )
            z = vec - ctr
            residual = z @ precision.astype(np.float32)
            residual /= np.sqrt(np.maximum(np.diag(precision), 1e-6))
            sq = residual**2
            line = np.sqrt(sq.mean(1)) + 0.28 * np.max(abs(residual), axis=1)
            output.append(positive(uniform_filter1d(line, max(1, q // 4))))
    attr += [np.max(errors, 0), np.mean(errors, 0), np.mean(loose, 0)]
    norm = positive(np.column_stack(attr))
    imp = np.array(
        [np.max(ss), np.mean(smooth), np.mean(smooth < 0.08), float(c), analog.sum()]
    )
    return np.column_stack([np.interp(np.arange(n), pos, f) for f in norm.T]), imp


def pulse(x, T):
    """Compare the spacing and aligned shapes of regularly repeated impulses."""
    x, analog = cols(x)
    n = len(x)
    z = x[:, analog]
    if z.shape[1] == 0 or z.shape[1] > 4:
        return None, 0, 0
    h = z - uniform_filter1d(z, 25, axis=0)
    e = np.abs(h).mean(1)
    peaks = find_peaks(e, distance=45, prominence=np.quantile(e, 0.92))[0]
    peaks = peaks[(peaks > 20) & (peaks < n - 21)]
    if len(peaks) < 10:
        return None, 0, 0
    dT = np.diff(peaks)
    typ = float(np.median(dT))
    conf = float(np.mean(abs(dT - typ) < 0.25 * typ))
    if conf < 0.65 or np.sum(peaks < T) < 8:
        return None, conf, typ
    # Detect a distorted shape and/or a shift in arrival time.
    interval = np.r_[typ, dT]
    expected = median_filter(interval, size=13, mode="nearest")
    ratio = (expected - interval) / np.maximum(1, expected)
    late = np.r_[-ratio[1:], 0]
    timing = np.maximum(0, ratio) + 0.25 * np.maximum(0, late)
    rarity = np.maximum(np.abs(ratio), 0.5 * np.abs(late))
    bank = [timing, rarity]
    for half in [0.18, 0.41, 0.72]:
        ix = np.clip(
            peaks[:, None]
            + np.rint(np.linspace(-half * typ, half * typ, 33)).astype(int),
            0,
            n - 1,
        )
        vals = z[ix]
        centered = vals - vals.mean(1, keepdims=True)
        curves = centered / np.maximum(centered.std(1, keepdims=True), 0.05)
        for data in [centered, curves]:
            bank += match(data.reshape(len(peaks), -1), peaks, T, typ * 1.1, k=2)
    raw = positive(np.column_stack(bank))
    # Interpolate a local score over approximately one cycle.
    pred = np.column_stack([np.interp(np.arange(n), peaks, v) for v in raw.T])
    return pred, conf, typ


def ramp(x, T):
    """Score a smooth ramp when its turning point exceeds the training envelope."""
    x, analog = cols(x)
    n = len(x)
    out = np.zeros(n)
    h = x[:T]
    rate = np.mean(np.diff(h, axis=0) != 0, axis=0)
    osc = np.mean(abs(np.diff(h, axis=0)), axis=0) / np.maximum(0.02, np.ptp(h, axis=0))
    quality = 0
    for j in np.flatnonzero((rate > 0.55) & (osc < 0.004) & analog):
        a = x[:, j]
        p = a[:T]
        lo, hi = np.min(p), np.max(p)
        amp = np.ptp(a)
        if hi - lo < 0.3 * amp:
            continue
        dx = np.diff(a)
        turn = np.flatnonzero(np.sign(dx[1:]) != np.sign(dx[:-1])) + 1
        if len(turn) < 10 or len(turn) > 0.05 * n:
            continue
        q = np.r_[0, turn, n - 1]
        peaks = a[q]
        outlier = np.maximum(0, np.maximum(lo - peaks, peaks - hi)) / amp
        novelty = outlier * np.exp(-8 * np.mean((a > hi) | (a < lo)))
        right = novelty[1:]
        if right.max() < 0.08:
            continue
        width = np.diff(q)
        median = np.median(width)
        groups = np.repeat(right, width)
        bias = np.abs(a - (hi + lo) / 2) / amp
        score = uniform_filter1d(groups, max(1, int(min(160, median * 0.15))))
        out = np.maximum(out, np.r_[score, score[-1]] + bias * 0.012)
        quality = max(quality, float(right.max()))
    return out, quality


def fuse(f, h, hint, low_dim, z, r, v, q):
    _, activity, sparse_fraction, channels, _ = hint
    if low_dim:
        joint = 0.45 * (f[:, 0] + f[:, 1]) + 0.55 * (f[:, 6] + f[:, 7])
        shape = 0.3 * f[:, 4] + 0.10 * f[:, 5] + 0.5 * f[:, 10] + 0.1 * f[:, 11]
        stats = 0.28 * f[:, 2] + 0.16 * f[:, 3] + 0.38 * f[:, 8] + 0.18 * f[:, 9]
        s = 0.64 * stats + 0.19 * shape + 0.085 * joint
        # Widely separated trains of impulses merit a phase-aware comparison.
        if q > 0.72 and v is not None and v.shape[1] > 2:
            phase = 0.62 * v[:, 0] + 0.15 * v[:, 1]
            pulse = (v[:, 2] + v[:, 4] + v[:, 6] + v[:, 8] + v[:, 10] + v[:, 12]) / 6
            s = 0.47 * phase + 0.39 * pulse + 0.2 * s
        elif activity > 0.75:
            s = 0.28 * s + 0.72 * h[:, 2]
    else:
        # Aggregate support, short-term variation and excursion evidence.
        deviations = (f[:, 6] + f[:, 8] + f[:, 9]) / 3
        instantaneous = (h[:, 1] + h[:, 2] + h[:, 7]) / 3
        s = 0.50 * deviations + 0.32 * instantaneous + 0.18 * f[:, 11]
        if channels > 70:
            s = 0.6 * (h[:, 1] + h[:, 2]) * 0.5 + 0.24 * f[:, 11] + 0.16 * s
        if r > 0.10 and activity < 0.28:
            s = 0.91 * (z / (np.max(z) + 1e-6)) * 12 + 0.09 * s
        elif activity < 0.36 and sparse_fraction > 0.55:
            s = 0.54 * s + 0.28 * h[:, 4] + 0.18 * h[:, 1]
    return s


def score_all(data, prefix_length):
    """Score every timestamp with a common configuration across recordings."""
    x = np.asarray(data, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a finite non-empty 2D array")
    T = int(prefix_length)
    if not 1 <= T <= len(x):
        raise ValueError("Bad prefix length")
    if not np.ptp(x, axis=0).any():
        return np.zeros(len(x))
    if T < 64 or len(x) > 1200 * T:
        centered = x - x[:T].mean(0)
        return np.linalg.norm(centered / np.maximum(np.ptp(x, axis=0), 1e-7), axis=1)
    f, m = extract(x, T)
    h, hint = excite(x, T)
    v, q, _ = pulse(x, T) if m else (None, 0, 0)
    z, r = ramp(x, T) if not m and hint[1] < 0.28 else (None, 0)
    return np.asarray(fuse(f, h, hint, m, z, r, v, q), dtype=np.float64)


class PhaseSpan(BaseDetector):
    """Score a complete recording against its normal prefix, offline."""

    def __init__(self, contamination=0.1):
        super().__init__(contamination=contamination)

    @staticmethod
    def _check(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or min(X.shape) < 1 or not np.isfinite(X).all():
            raise ValueError("Expected a finite, non-empty, two-dimensional array")
        return X

    def fit(self, X, y=None):
        X = self._check(X)
        self.prefix_ = X.copy()
        self.n_features_in_ = X.shape[1]
        self.decision_scores_ = score_all(self.prefix_, len(X))
        self._process_decision_scores()
        return self

    def decision_function(self, X):
        if not hasattr(self, "prefix_"):
            raise ValueError("Fit PhaseSpan before scoring.")
        X = self._check(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Channel count differs from the training data.")
        T = len(self.prefix_)
        if len(X) >= T and np.array_equal(X[:T], self.prefix_):
            return score_all(X, T)
        return score_all(np.vstack([self.prefix_, X]), T)[T:]


def run_PhaseSpan_Semisupervised(data_train, data_test, **kwargs):
    """Run through the same prefix interface as other TSB-AD detectors."""
    return PhaseSpan(**kwargs).fit(data_train).decision_function(data_test)
