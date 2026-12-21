# -*- coding: utf-8 -*-
"""
MSGeomAD: Multi-Scale Geometric & Dynamical Time-Series Anomaly Detector.
Zero pretrained weights, zero external API calls, strictly CPU-based O(n) / O(n log n).

Channels (all fitted strictly on data_train = x[:train_len] and scored on x):
  1. ch_wsk_plus  : Enhanced multi-scale O(n) window statistics kNN
  2. ch_shape_knn : Fast O(n*d) PAA subsequence shape kNN (z-norm + raw + diff shape)
  3. ch_semi_pca  : Semi-supervised multi-scale subspace PCA (Shyu-2003 / reg-Mahalanobis)
  4. ch_dyn_res   : Multi-scale bidirectional + causal AR-Ridge residuals & DiffZ+
  5. ch_spec_knn  : Multi-scale STFT log-band spectral energy kNN
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import stft
from scipy.spatial import cKDTree

from .base import BaseDetector
from ..utils.slidingWindows import find_length_rank

EPS = 1e-8


def _clean_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x
    finite = np.isfinite(x)
    if finite.all():
        return x
    if not finite.any():
        return np.zeros_like(x, dtype=np.float64)
    idx = np.arange(x.size)
    return np.interp(idx, idx[finite], x[finite])


def robust_z(s: np.ndarray) -> np.ndarray:
    s = np.nan_to_num(np.asarray(s, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if s.size == 0:
        return s
    med = float(np.median(s))
    q75, q25 = np.percentile(s, [75.0, 25.0])
    iqr = float(q75 - q25)
    if iqr > 1e-12:
        return (s - med) / (iqr + EPS)
    mad = float(np.median(np.abs(s - med))) * 1.4826
    if mad > 1e-12:
        return (s - med) / (mad + EPS)
    sd = float(np.std(s))
    return (s - med) / (sd + EPS)


def stabilized_z(s: np.ndarray, tau: float = 4.0) -> np.ndarray:
    z = robust_z(s)
    if tau is None or tau <= 0:
        return z
    return tau * np.arcsinh(z / tau)


def _rolling_mean_std(x: np.ndarray, w: int):
    shift = float(np.mean(x))
    xc = x - shift
    c1 = np.empty(xc.size + 1, dtype=np.float64)
    c2 = np.empty(xc.size + 1, dtype=np.float64)
    c1[0] = 0.0
    c2[0] = 0.0
    np.cumsum(xc, out=c1[1:])
    np.cumsum(xc * xc, out=c2[1:])
    s1 = c1[w:] - c1[:-w]
    s2 = c2[w:] - c2[:-w]
    mean = s1 / w
    var = np.maximum(s2 / w - mean * mean, 0.0)
    return mean + shift, np.sqrt(var)


def _sliding_max(x: np.ndarray, w: int) -> np.ndarray:
    return maximum_filter1d(x, w, mode="nearest")[w // 2 : w // 2 + len(x) - w + 1]


def _windows_to_points_max(win_score: np.ndarray, w: int, n: int) -> np.ndarray:
    if len(win_score) == 0:
        return np.zeros(n, dtype=np.float64)
    padded = np.concatenate([np.full(w - 1, -np.inf), win_score, np.full(w - 1, -np.inf)])
    out = maximum_filter1d(padded, w)[w // 2 : w // 2 + n]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _windows_to_points_mean(win_score: np.ndarray, w: int, n: int) -> np.ndarray:
    m = len(win_score)
    if m == 0:
        return np.zeros(n, dtype=np.float64)
    cs = np.empty(m + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(win_score, out=cs[1:])
    t = np.arange(n)
    ws = np.clip(t - w + 1, 0, m)
    we = np.clip(t + 1, 0, m)
    cnt = np.maximum(we - ws, 1)
    return (cs[we] - cs[ws]) / cnt


def _windows_to_points(win_score: np.ndarray, w: int, n: int, agg: str = "max") -> np.ndarray:
    if agg == "max":
        return _windows_to_points_max(win_score, w, n)
    if agg == "mean":
        return _windows_to_points_mean(win_score, w, n)
    if agg == "mix":
        return 0.5 * _windows_to_points_max(win_score, w, n) + 0.5 * _windows_to_points_mean(win_score, w, n)
    raise ValueError(f"Unknown agg={agg}")


def _chunked_knn_euclid(query: np.ndarray, ref: np.ndarray, k: int, chunk_size: int = 2048) -> np.ndarray:
    """Exact kNN Euclidean distance using fast float32 BLAS sgemm."""
    q = np.ascontiguousarray(query, dtype=np.float32)
    r = np.ascontiguousarray(ref, dtype=np.float32)
    k_act = min(k, len(r))
    if k_act <= 0:
        return np.zeros(len(q), dtype=np.float64)
    r_sq = np.sum(r * r, axis=1)  # (Nr,)
    out = np.empty(len(q), dtype=np.float64)
    rT = r.T
    for s in range(0, len(q), chunk_size):
        qc = q[s : s + chunk_size]
        q_sq = np.sum(qc * qc, axis=1, keepdims=True)
        dist_sq = q_sq + r_sq[None, :] - np.float32(2.0) * (qc @ rT)
        np.maximum(dist_sq, np.float32(0.0), out=dist_sq)
        if k_act == 1:
            d = np.sqrt(np.min(dist_sq, axis=1))
        else:
            idx = np.argpartition(dist_sq, k_act - 1, axis=1)[:, :k_act]
            vals = np.take_along_axis(dist_sq, idx, axis=1)
            d = np.mean(np.sqrt(vals), axis=1)
        out[s : s + chunk_size] = d
    return out


def _paa_windows(x: np.ndarray, w: int, d: int, indices: np.ndarray = None, cs: np.ndarray = None) -> np.ndarray:
    """Compute (K, d) Piecewise Aggregate Approximation vectors in O(K * d) via cumsum."""
    n = len(x)
    m = n - w + 1
    if m <= 0:
        return np.zeros((0, d), dtype=np.float64)
    if cs is None:
        cs = np.empty(n + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(x, out=cs[1:])
    edges = np.linspace(0, w, d + 1).astype(int)
    starts = edges[:-1]
    ends = edges[1:]
    lengths = np.maximum(ends - starts, 1).astype(np.float64)
    base = (np.arange(m, dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64))[:, None]
    return (cs[base + ends[None, :]] - cs[base + starts[None, :]]) / lengths[None, :]


def _subsample_rows(arr: np.ndarray, max_rows: int) -> np.ndarray:
    if len(arr) <= max_rows:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_rows).astype(int)
    return arr[idx]


def _prefix_standardize(feats: np.ndarray, n_train: int, robust: bool = True) -> np.ndarray:
    tr = feats[:n_train]
    if robust:
        med = np.median(tr, axis=0)
        q75, q25 = np.percentile(tr, [75.0, 25.0], axis=0)
        scale = q75 - q25
        sd_fallback = np.std(tr, axis=0)
        scale = np.where(scale > 1e-9, scale, sd_fallback)
        return (feats - med) / (scale + EPS)
    mu = np.mean(tr, axis=0)
    sd = np.std(tr, axis=0)
    return (feats - mu) / (sd + EPS)


def _trim_contaminated_ref(tr: np.ndarray, trim_frac: float = 0.0, exclude_radius: int = 8) -> np.ndarray:
    """Remove top-q fraction of prefix windows furthest from other prefix windows (handles prefix anomalies)."""
    if trim_frac <= 0.0 or len(tr) < 40:
        return tr
    # Use coarse distance to 3 nearest neighbors within subsampled tr
    k_nb = min(4, len(tr))
    d_sq = np.sum(tr * tr, axis=1, keepdims=True) + np.sum(tr * tr, axis=1)[None, :] - 2.0 * (tr @ tr.T)
    np.maximum(d_sq, 0.0, out=d_sq)
    # Exclude diagonal band around self if dense enough
    if len(tr) > 2 * exclude_radius + 5:
        n = len(tr)
        for off in range(-min(exclude_radius, n // 10), min(exclude_radius, n // 10) + 1):
            idx = np.arange(max(0, -off), min(n, n - off))
            d_sq[idx, idx + off] = 1e18
    idx = np.argpartition(d_sq, k_nb - 1, axis=1)[:, :k_nb]
    score = np.mean(np.sqrt(np.take_along_axis(d_sq, idx, axis=1)), axis=1)
    keep_n = max(10, int(len(tr) * (1.0 - trim_frac)))
    keep_idx = np.argsort(score)[:keep_n]
    return tr[np.sort(keep_idx)]


def _knn_dist(query: np.ndarray, ref: np.ndarray, k: int) -> np.ndarray:
    k_act = min(k, len(ref))
    if k_act <= 0 or len(query) == 0:
        return np.zeros(len(query), dtype=np.float64)
    if query.shape[1] <= 8 and len(ref) >= 128 and len(query) >= 4000:
        d, _ = cKDTree(ref, leafsize=32).query(query, k=k_act, workers=1)
        return d if k_act == 1 else np.mean(d, axis=1)
    return _chunked_knn_euclid(query, ref, k=k_act, chunk_size=2048)


def _strided_knn_window_scores(
    feats: np.ndarray,
    n_train: int,
    w: int,
    n: int,
    k: int = 3,
    max_ref: int = 2048,
    agg: str = "max",
    trim_frac: float = 0.0,
) -> np.ndarray:
    m = len(feats)
    if m == 0:
        return np.zeros(n, dtype=np.float64)
    q_stride = 1 if m <= 40000 else max(1, min(max(1, w // 4), int(np.ceil(m / 40000))))
    tr = _subsample_rows(feats[:n_train], max_ref)
    if trim_frac > 0.0:
        tr = _trim_contaminated_ref(tr, trim_frac=trim_frac)
    if q_stride == 1:
        win_dist = _knn_dist(feats, tr, k=k)
    else:
        q_idx = np.arange(0, m, q_stride, dtype=np.int64)
        d_q = _knn_dist(feats[q_idx], tr, k=k)
        win_dist = np.interp(np.arange(m, dtype=np.float64), q_idx, d_q)
    return robust_z(_windows_to_points(win_dist, w, n, agg=agg))


# =====================================================================
# Channel 1: Enhanced Multi-Scale Window Statistics kNN
# =====================================================================
def ch_wsk_plus(
    x: np.ndarray,
    train_len: int,
    p: int,
    k: int = 3,
    max_train_windows: int = 2048,
    rich_feats: bool = True,
    robust_scale: bool = False,
    agg: str = "max",
    trim_frac: float = 0.0,
) -> np.ndarray:
    n = len(x)
    cap = max(8, train_len // 3)
    cands = {max(4, p // 4), max(8, p // 2), p, 2 * p, 16, 64, 256}
    scales = sorted(w for w in cands if 4 <= w <= cap)
    if not scales:
        scales = [max(4, min(16, train_len // 2))]

    d1 = np.diff(x, prepend=x[0])
    d2 = np.diff(d1, prepend=d1[0])
    d1_sq = d1 * d1
    d2_sq = d2 * d2

    per_scale = []
    for w in scales:
        mean, std = _rolling_mean_std(x, w)
        mx = _sliding_max(x, w)
        mn = -_sliding_max(-x, w)
        cols = [std, mx - mn, mx, mn, mean]
        if rich_feats:
            c_d1 = np.concatenate([[0.0], np.cumsum(d1_sq)])
            c_d2 = np.concatenate([[0.0], np.cumsum(d2_sq)])
            rms1 = np.sqrt(np.maximum((c_d1[w:] - c_d1[:-w]) / w, 0.0))
            rms2 = np.sqrt(np.maximum((c_d2[w:] - c_d2[:-w]) / w, 0.0))
            cols.extend([rms1, rms2])
        feats = np.stack(cols, axis=1)
        n_train = max(train_len - w + 1, 1)
        feats = _prefix_standardize(feats, n_train, robust=robust_scale)
        per_scale.append(
            _strided_knn_window_scores(
                feats, n_train, w, n, k=k, max_ref=max_train_windows, agg=agg, trim_frac=trim_frac
            )
        )
    return np.max(per_scale, axis=0)


# =====================================================================
# Channel 2: Fast Subsequence Shape kNN (Z-Norm + Raw PAA)
# =====================================================================
def ch_shape_knn(
    x: np.ndarray,
    train_len: int,
    p: int,
    k: int = 3,
    paa_dim: int = 24,
    max_ref: int = 1536,
    q_cap: int = 12000,
    mode: str = "both_diff",  # "znorm", "raw", "both", "both_diff"
    agg: str = "mean",
    pool: str = "max",
    trim_frac: float = 0.0,
) -> np.ndarray:
    n = len(x)
    cap = max(16, train_len // 2)
    cands = {max(12, p // 2), p, 2 * p}
    scales = sorted(w for w in cands if 8 <= w <= cap)
    if not scales:
        scales = [max(8, min(24, train_len // 2))]

    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x, out=cs[1:])

    per_scale = []
    for w in scales:
        d = min(w, paa_dim)
        m = n - w + 1
        n_train = max(train_len - w + 1, 1)
        if m <= 0:
            continue
        q_stride = 1 if m <= q_cap else max(1, min(max(2, w // 4), int(np.ceil(m / q_cap))))
        q_idx = None if q_stride == 1 else np.arange(0, m, q_stride, dtype=np.int64)
        Vq = _paa_windows(x, w, d, indices=q_idx, cs=cs)
        if n_train <= max_ref:
            tr_idx = np.arange(n_train, dtype=np.int64)
        else:
            tr_idx = np.linspace(0, n_train - 1, max_ref).astype(np.int64)
        Vtr = _paa_windows(x, w, d, indices=tr_idx, cs=cs) if q_idx is not None else Vq[tr_idx]

        def _finish(d_q: np.ndarray) -> np.ndarray:
            win_d = d_q if q_idx is None else np.interp(np.arange(m, dtype=np.float64), q_idx, d_q)
            return robust_z(_windows_to_points(win_d, w, n, agg=agg))

        scale_parts = []
        if mode in ("znorm", "both", "both_diff"):
            sd_tr = np.std(Vtr, axis=1, keepdims=True)
            sd_floor = max(float(np.median(sd_tr)) * 0.05, 1e-6)
            Vz_q = (Vq - np.mean(Vq, axis=1, keepdims=True)) / np.maximum(np.std(Vq, axis=1, keepdims=True), sd_floor)
            Vz_tr = (Vtr - np.mean(Vtr, axis=1, keepdims=True)) / np.maximum(sd_tr, sd_floor)
            if trim_frac > 0.0:
                Vz_tr = _trim_contaminated_ref(Vz_tr, trim_frac=trim_frac)
            scale_parts.append(_finish(_knn_dist(Vz_q, Vz_tr, k=k)))

        if mode in ("raw", "both", "both_diff"):
            mu_r = np.mean(Vtr, axis=0)
            sd_r = np.std(Vtr, axis=0) + EPS
            Vr_q = (Vq - mu_r) / sd_r
            Vr_tr = (Vtr - mu_r) / sd_r
            if trim_frac > 0.0:
                Vr_tr = _trim_contaminated_ref(Vr_tr, trim_frac=trim_frac)
            scale_parts.append(_finish(_knn_dist(Vr_q, Vr_tr, k=k)))

        if mode == "both_diff":
            Vd_q = np.diff(Vq, axis=1)
            Vd_tr = np.diff(Vtr, axis=1)
            if Vd_q.shape[1] >= 2:
                mu_d = np.mean(Vd_tr, axis=0)
                sd_d = np.std(Vd_tr, axis=0) + EPS
                scale_parts.append(_finish(_knn_dist((Vd_q - mu_d) / sd_d, (Vd_tr - mu_d) / sd_d, k=k)))

        if pool == "max":
            per_scale.append(np.max(scale_parts, axis=0))
        else:
            per_scale.append(np.mean(scale_parts, axis=0))

    if not per_scale:
        return np.zeros(n, dtype=np.float64)
    return np.max(per_scale, axis=0) if pool == "max" else np.mean(per_scale, axis=0)


# =====================================================================
# Channel 3: Semi-Supervised Multi-Scale Subspace PCA
# =====================================================================
def ch_semi_pca(
    x: np.ndarray,
    train_len: int,
    p: int,
    paa_dim: int = 32,
    max_train: int = 20000,
    score_mode: str = "weighted",  # "weighted" (Shyu/Mahal) or "minor" (reconstruction residual)
    agg: str = "mean",
    reg_alpha: float = 0.05,
) -> np.ndarray:
    n = len(x)
    cap = max(16, train_len // 2)
    cands = {max(12, p // 2), p, 2 * p}
    scales = sorted(w for w in cands if 8 <= w <= cap)
    if not scales:
        scales = [max(8, min(24, train_len // 2))]

    per_scale = []
    for w in scales:
        d = min(w, paa_dim)
        V = _paa_windows(x, w, d)
        n_train = max(train_len - w + 1, 1)
        if len(V) == 0 or n_train < 4:
            continue
        mu_vec = np.mean(V[:n_train], axis=0)
        sd_vec = np.std(V[:n_train], axis=0) + EPS
        Z = (V - mu_vec) / sd_vec
        Z_tr = _subsample_rows(Z[:n_train], max_train)

        cov = (Z_tr.T @ Z_tr) / max(len(Z_tr), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)  # ascending eigenvalues
        eigvals = np.maximum(eigvals, 0.0)
        proj = Z @ eigvecs  # (M, d)

        if score_mode == "minor":
            # Keep major components explaining >= 95% variance, score residual energy in minor subspace
            total_v = float(np.sum(eigvals)) + EPS
            desc_cum = np.cumsum(eigvals[::-1]) / total_v
            n_major = int(np.searchsorted(desc_cum, 0.95) + 1)
            n_minor = max(1, d - min(n_major, d - 1))
            w_scores = np.sum(proj[:, :n_minor] ** 2, axis=1)
        else:
            # Regularized eigenvalue-weighted distance (Shyu 2003 / regularized Mahalanobis)
            lam_scale = max(float(np.median(eigvals)), 1e-4)
            inv_lam = 1.0 / (eigvals + reg_alpha * lam_scale)
            w_scores = (proj * proj) @ inv_lam

        per_scale.append(robust_z(_windows_to_points(w_scores, w, n, agg=agg)))

    if not per_scale:
        return np.zeros(n, dtype=np.float64)
    return np.mean(per_scale, axis=0)


# =====================================================================
# Channel 4: Local Dynamics (Bidirectional/Causal AR-Ridge + DiffZ+)
# =====================================================================
def ch_dyn_res(
    x: np.ndarray,
    train_len: int,
    p: int,
    use_ar: bool = True,
    ar_bidir: bool = True,
    use_diff2: bool = True,
    use_seasonal_diff: bool = True,
    smooth_mode: str = "mix",  # "max", "sharp", "mix"
) -> np.ndarray:
    n = len(x)
    tr_x = x[:train_len]
    mu = float(np.mean(tr_x))
    sd = float(np.std(tr_x)) + EPS
    xs = (x - mu) / sd

    parts = []
    # 4a. Diff1 (+ optional Diff2 and seasonal Diff_p)
    d1 = np.abs(np.diff(xs, prepend=xs[0]))
    med1 = float(np.median(d1[:train_len]))
    mad1 = float(np.median(np.abs(d1[:train_len] - med1))) * 1.4826 + EPS
    z1 = np.maximum((d1 - med1) / mad1, 0.0)
    if smooth_mode == "max":
        parts.append(robust_z(maximum_filter1d(z1, max(p, 1))))
    elif smooth_mode == "sharp":
        parts.append(robust_z(z1))
    else:
        parts.append(0.65 * robust_z(maximum_filter1d(z1, max(p, 1))) + 0.35 * robust_z(uniform_filter1d(z1, max(3, p // 4))))

    if use_diff2 and n > 4:
        d2 = np.abs(np.diff(xs, n=2, prepend=[xs[0], xs[0]]))
        med2 = float(np.median(d2[:train_len]))
        mad2 = float(np.median(np.abs(d2[:train_len] - med2))) * 1.4826 + EPS
        z2 = np.maximum((d2 - med2) / mad2, 0.0)
        parts.append(robust_z(maximum_filter1d(z2, max(p // 2, 1))))

    if use_seasonal_diff and 4 <= p < train_len // 2:
        dp = np.zeros(n, dtype=np.float64)
        dp[p:] = np.abs(xs[p:] - xs[:-p])
        dp[:p] = dp[p : min(2 * p, n)].mean() if n > p else 0.0
        # Only boost if training prefix shows periodic similarity
        if float(np.median(dp[p:train_len])) < 1.0:
            medp = float(np.median(dp[p:train_len]))
            madp = float(np.median(np.abs(dp[p:train_len] - medp))) * 1.4826 + EPS
            zp = np.maximum((dp - medp) / madp, 0.0)
            parts.append(robust_z(uniform_filter1d(zp, max(3, p // 4))))

    # 4b. Multi-scale AR / local-interpolation Ridge predictor fit on train_len
    if use_ar and train_len >= 40:
        base_lags = [1, 2, 3, 4, 8, 16, max(5, p // 2), max(6, p)]
        lags = sorted({lg for lg in base_lags if 1 <= lg <= max(4, train_len // 4)})
        if lags:
            max_lg = max(lags)
            cols = []
            for lg in lags:
                c_prev = np.empty(n, dtype=np.float64)
                c_prev[:lg] = xs[0]
                c_prev[lg:] = xs[:-lg]
                cols.append(c_prev)
                if ar_bidir:
                    c_next = np.empty(n, dtype=np.float64)
                    c_next[:-lg] = xs[lg:]
                    c_next[-lg:] = xs[-1]
                    cols.append(c_next)
            Phi = np.stack(cols, axis=1)
            start_tr = min(max_lg, train_len // 4)
            end_tr = train_len - (max_lg if ar_bidir else 0)
            if end_tr - start_tr >= max(20, 2 * Phi.shape[1]):
                Phi_tr = _subsample_rows(Phi[start_tr:end_tr], 25000)
                y_tr = _subsample_rows(xs[start_tr:end_tr], 25000)
                alpha = 1e-2 * len(y_tr)
                A = Phi_tr.T @ Phi_tr + alpha * np.eye(Phi.shape[1])
                w_ar = np.linalg.solve(A, Phi_tr.T @ y_tr)
                res = np.abs(xs - Phi @ w_ar)
                # Guard edges from pad artifact
                if start_tr > 0:
                    res[:start_tr] = np.median(res[start_tr:end_tr])
                if ar_bidir and max_lg > 0:
                    res[-max_lg:] = np.median(res[start_tr:end_tr])
                med_r = float(np.median(res[start_tr:end_tr]))
                mad_r = float(np.median(np.abs(res[start_tr:end_tr] - med_r))) * 1.4826 + EPS
                zr = np.maximum((res - med_r) / mad_r, 0.0)
                parts.append(0.5 * robust_z(zr) + 0.5 * robust_z(maximum_filter1d(zr, max(3, p // 2))))

    return np.mean(parts, axis=0)


# =====================================================================
# Channel 5: Multi-Scale STFT Spectral Band Energy kNN
# =====================================================================
def ch_spec_knn(
    x: np.ndarray,
    train_len: int,
    p: int,
    k: int = 3,
    n_bands: int = 10,
    max_ref: int = 4096,
) -> np.ndarray:
    n = len(x)
    tr_x = x[:train_len]
    xs = (x - float(np.mean(tr_x))) / (float(np.std(tr_x)) + EPS)
    cap = max(16, train_len // 2)
    cands = {max(16, p), min(512, 2 * p), 64, 256}
    scales = sorted(w for w in cands if 16 <= w <= cap)
    if not scales:
        return np.zeros(n, dtype=np.float64)

    per_scale = []
    for w in scales:
        step = max(1, w // 4)
        noverlap = w - step
        _, t_centers, Zxx = stft(xs, nperseg=w, noverlap=noverlap, boundary="zeros", padded=True)
        mag = np.log1p(np.abs(Zxx))  # (freq, frames)
        n_f, n_frames = mag.shape
        if n_f < 3 or n_frames < 4:
            continue
        # Drop DC bin (index 0) or include in bands? Include DC+low-freq for level shifts too
        edges = np.unique(np.geomspace(1, n_f, num=min(n_bands, n_f) + 1).astype(int))
        if len(edges) < 3:
            edges = np.linspace(0, n_f, num=min(n_bands, n_f) + 1).astype(int)
        else:
            edges[0] = 0
            edges[-1] = n_f
        bands = []
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a:
                bands.append(np.mean(mag[a:b, :], axis=0))
        B = np.stack(bands, axis=1)  # (frames, n_b)
        n_tr_frames = int(np.searchsorted(t_centers, max(train_len - w // 2, 1), side="right"))
        n_tr_frames = max(min(n_tr_frames, n_frames - 1), 3)
        B = _prefix_standardize(B, n_tr_frames, robust=False)
        tr_b = _subsample_rows(B[:n_tr_frames], max_ref)
        d_f = _chunked_knn_euclid(B, tr_b, k=min(k, len(tr_b)))
        # Interpolate frame distances back to sample indices [0..n-1]
        pts = np.interp(np.arange(n, dtype=np.float64), t_centers, d_f)
        per_scale.append(robust_z(pts))

    if not per_scale:
        return np.zeros(n, dtype=np.float64)
    return np.max(per_scale, axis=0)


# =====================================================================
# Helper entrypoints and full MSGeomAD detector
# =====================================================================
def _prep(data_train, data_test):
    tr = np.asarray(data_train, dtype=np.float64)
    te = np.asarray(data_test, dtype=np.float64)
    train_len = len(tr)
    x = _clean_1d(te[:, 0] if te.ndim == 2 else te)
    p = int(find_length_rank(x.reshape(-1, 1), rank=1))
    return x, train_len, max(4, p)


def solo_wsk_plus(data_train, data_test):
    x, train_len, p = _prep(data_train, data_test)
    return robust_z(ch_wsk_plus(x, train_len, p))


def solo_shape_knn(data_train, data_test):
    x, train_len, p = _prep(data_train, data_test)
    return robust_z(ch_shape_knn(x, train_len, p))


def solo_semi_pca(data_train, data_test):
    x, train_len, p = _prep(data_train, data_test)
    return robust_z(ch_semi_pca(x, train_len, p))


def solo_dyn_res(data_train, data_test):
    x, train_len, p = _prep(data_train, data_test)
    return robust_z(ch_dyn_res(x, train_len, p))


def solo_spec_knn(data_train, data_test):
    x, train_len, p = _prep(data_train, data_test)
    return robust_z(ch_spec_knn(x, train_len, p))


def run_MSGeomAD_raw(
    data_train,
    data_test,
    weights=(2.0, 1.4, 0.6, 1.0, 0.5),
    clip_bounds=(-5.0, 20.0),
    top2_mix=0.25,
    wsk_agg="mix",
    shape_mode="both_diff",
    shape_agg="mean",
    pca_mode="weighted",
    pca_reg_alpha=0.02,
    dyn_smooth="mix",
    trim_frac=0.0,
):
    x, train_len, p = _prep(data_train, data_test)
    c1 = robust_z(ch_wsk_plus(x, train_len, p, agg=wsk_agg, trim_frac=trim_frac))
    c2 = robust_z(ch_shape_knn(x, train_len, p, mode=shape_mode, agg=shape_agg, trim_frac=trim_frac))
    c3 = robust_z(ch_semi_pca(x, train_len, p, score_mode=pca_mode, reg_alpha=pca_reg_alpha))
    c4 = robust_z(ch_dyn_res(x, train_len, p, smooth_mode=dyn_smooth))
    c5 = robust_z(ch_spec_knn(x, train_len, p, n_bands=10, max_ref=2048))

    arr = np.vstack([c1, c2, c3, c4, c5])
    if clip_bounds is not None:
        arr = np.clip(arr, clip_bounds[0], clip_bounds[1])
    w = np.asarray(weights, dtype=np.float64)
    lin = (w / np.sum(w)) @ arr
    if top2_mix and top2_mix > 0.0:
        top2 = np.mean(np.sort(arr, axis=0)[-2:, :], axis=0)
        lin = (1.0 - top2_mix) * lin + top2_mix * top2
    return np.nan_to_num(lin, nan=0.0, posinf=0.0, neginf=0.0)


class MSGeomAD(BaseDetector):
    """Multi-Scale Geometric & Dynamical Semi-Supervised Anomaly Detector."""

    def __init__(self, weights=(2.0, 1.4, 0.6, 1.0, 0.5), clip_bounds=(-5.0, 20.0), top2_mix=0.25, **kwargs):
        super().__init__()
        self.weights = weights
        self.clip_bounds = clip_bounds
        self.top2_mix = top2_mix
        self.kwargs = kwargs
        self.train_data_ = None

    def fit(self, X, y=None):
        self.train_data_ = np.asarray(X, dtype=np.float64)
        self.decision_scores_ = np.zeros(len(self.train_data_), dtype=np.float64)
        return self

    def decision_function(self, X):
        return run_MSGeomAD_raw(
            self.train_data_,
            X,
            weights=self.weights,
            clip_bounds=self.clip_bounds,
            top2_mix=self.top2_mix,
            **self.kwargs,
        )


def run_MSGeomAD(data_train, data_test, **kwargs):
    return run_MSGeomAD_raw(data_train, data_test, **kwargs).ravel()
