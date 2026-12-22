# -*- coding: utf-8 -*-
"""
MSGeomADv2: Unified Dual-Reference Multi-Scale Geometric & Dynamical Anomaly Detector.

Key components (pure NumPy/SciPy CPU, zero pretrained weights, zero external APIs,
zero PyTorch dependency; optional Numba acceleration with exact pure-NumPy fallback):
  1. Three multi-scale dual-reference views scored against both the training prefix (T,
     inductive, excl=0) and the full series (S, transductive, excl=|q - r| < w):
       - stats8  : [std, range, max, min, mean, std(d1), mean(|d1|), max(|d1|)]
       - shape32 : per-window z-normalized PAA-32 / sqrt(d) (shared T+S BLAS sgemm)
       - raw32   : prefix-standardized PAA-32 / sqrt(d) (shared T+S BLAS sgemm)
  2. Dual-Calibration Hybrid Fusion combining:
       - Hierarchical RMS across views of max-over-scales non-negative log1p robust-z
       - Sum across (view, ref) of standardized max-over-scales z-scores
  3. Inductive MSGeomAD geometric+dynamical+spectral anchor (`run_MSGeomAD_raw` from
     MSGeomAD, blended at fixed weight `v1_weight=0.35` after z-standardization).
  4. Zero-gated sparse extreme-point residual channel (`point_curve`: 2-pass robust
     bidirectional linear interpolation, two-sided spike, 7-point Hampel, gated via
     `exceed` threshold, added at weight `g_point=4.0`). The sparse extreme-point
     module and stats8 dual-reference framing are inspired by DualRefKNN
     (TheDatumOrg/TSB-AD, Apache-2.0).

License: Apache-2.0
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from .base import BaseDetector
from .MSGeomAD import run_MSGeomAD_raw
from ..utils.slidingWindows import find_length_rank

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

EPS = 1e-8


# --------------------------------------------------------------------- optional Numba kernels
if _HAS_NUMBA:
    @njit(cache=True)
    def _fused_topk_single_nb(d_mat, q_pos, r_pos, w, k, excl, out):
        n_q = d_mat.shape[0]
        n_r = d_mat.shape[1]
        inf = 1e30
        k_act = k if k < n_r else n_r
        buf = np.empty(k_act, dtype=np.float32)
        for i in range(n_q):
            for m in range(k_act):
                buf[m] = inf
            max_pos = 0
            max_val = inf
            qi = q_pos[i]
            for j in range(n_r):
                if excl and abs(qi - r_pos[j]) < w:
                    continue
                v = d_mat[i, j]
                if v < max_val:
                    buf[max_pos] = v
                    max_val = buf[0]
                    max_pos = 0
                    for m in range(1, k_act):
                        if buf[m] > max_val:
                            max_val = buf[m]
                            max_pos = m
            s = 0.0
            cnt = 0
            for m in range(k_act):
                if buf[m] < inf:
                    val = buf[m]
                    s += np.sqrt(val if val > 0.0 else 0.0)
                    cnt += 1
            out[i] = (s / cnt) if cnt > 0 else np.nan

    @njit(cache=True)
    def _fused_topk_dual_nb(d_mat, q_pos, r_pos, n_T, w, k_T, k_S, excl_T, want_T, want_S, out_T, out_S):
        n_q = d_mat.shape[0]
        n_r = d_mat.shape[1]
        inf = 1e30
        kt = k_T if k_T < n_T else n_T
        ks = k_S if k_S < n_r else n_r
        if kt < 1:
            kt = 1
        if ks < 1:
            ks = 1
        bt = np.empty(kt, dtype=np.float32)
        bs = np.empty(ks, dtype=np.float32)
        for i in range(n_q):
            qi = q_pos[i]
            if want_T and n_T > 0:
                for m in range(kt):
                    bt[m] = inf
                t_max_p = 0
                t_max_v = inf
            if want_S:
                for m in range(ks):
                    bs[m] = inf
                s_max_p = 0
                s_max_v = inf

            if want_T and n_T > 0:
                for j in range(n_T):
                    v = d_mat[i, j]
                    excluded = abs(qi - r_pos[j]) < w
                    if (not excl_T) or (not excluded):
                        if v < t_max_v:
                            bt[t_max_p] = v
                            t_max_v = bt[0]
                            t_max_p = 0
                            for m in range(1, kt):
                                if bt[m] > t_max_v:
                                    t_max_v = bt[m]
                                    t_max_p = m
                    if want_S and (not excluded):
                        if v < s_max_v:
                            bs[s_max_p] = v
                            s_max_v = bs[0]
                            s_max_p = 0
                            for m in range(1, ks):
                                if bs[m] > s_max_v:
                                    s_max_v = bs[m]
                                    s_max_p = m
                st = 0.0
                ct = 0
                for m in range(kt):
                    if bt[m] < inf:
                        val = bt[m]
                        st += np.sqrt(val if val > 0.0 else 0.0)
                        ct += 1
                out_T[i] = (st / ct) if ct > 0 else np.nan
                start_s = n_T
            else:
                start_s = 0

            if want_S:
                for j in range(start_s, n_r):
                    if abs(qi - r_pos[j]) < w:
                        continue
                    v = d_mat[i, j]
                    if v < s_max_v:
                        bs[s_max_p] = v
                        s_max_v = bs[0]
                        s_max_p = 0
                        for m in range(1, ks):
                            if bs[m] > s_max_v:
                                s_max_v = bs[m]
                                s_max_p = m
                ss = 0.0
                cs = 0
                for m in range(ks):
                    if bs[m] < inf:
                        val = bs[m]
                        ss += np.sqrt(val if val > 0.0 else 0.0)
                        cs += 1
                out_S[i] = (ss / cs) if cs > 0 else np.nan


def _topk_mean_sqrt_np(d_mat: np.ndarray, k: int) -> np.ndarray:
    n_rows, n_cols = d_mat.shape
    k_act = min(k, n_cols)
    if k_act <= 0 or n_rows == 0:
        return np.zeros(n_rows, dtype=np.float64)
    if k_act == 1:
        v = np.min(d_mat, axis=1)
        fin = np.isfinite(v)
        return np.where(fin, np.sqrt(np.maximum(v, 0.0)), np.nan)
    idx = np.argpartition(d_mat, k_act - 1, axis=1)[:, :k_act]
    vals = np.take_along_axis(d_mat, idx, axis=1)
    fin = np.isfinite(vals)
    cnt = np.sum(fin, axis=1)
    safe = np.where(fin, np.sqrt(np.maximum(vals, 0.0)), 0.0)
    return np.where(cnt > 0, np.sum(safe, axis=1) / np.maximum(cnt, 1), np.nan)


# --------------------------------------------------------------------- core primitives
def _clean_1d(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size == 0:
        return x
    fin = np.isfinite(x)
    if fin.all():
        return x
    if not fin.any():
        return np.zeros_like(x, dtype=np.float64)
    idx = np.arange(x.size)
    return np.interp(idx, idx[fin], x[fin])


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


def _windows_to_points_mean(win_score: np.ndarray, w: int, n: int) -> np.ndarray:
    m = len(win_score)
    if m == 0:
        return np.zeros(n, dtype=np.float64)
    cs = np.empty(m + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(win_score, out=cs[1:])
    t = np.arange(n, dtype=np.int64)
    ws = np.clip(t - w + 1, 0, m)
    we = np.clip(t + 1, 0, m)
    cnt = np.maximum(we - ws, 1)
    return (cs[we] - cs[ws]) / cnt


def _paa_windows(x: np.ndarray, w: int, d: int, indices: np.ndarray, cs: np.ndarray) -> np.ndarray:
    edges = np.linspace(0, w, d + 1).astype(int)
    starts = edges[:-1]
    ends = edges[1:]
    lengths = np.maximum(ends - starts, 1).astype(np.float64)
    base = np.asarray(indices, dtype=np.int64)[:, None]
    return (cs[base + ends[None, :]] - cs[base + starts[None, :]]) / lengths[None, :]


def _norm_z(s: np.ndarray) -> np.ndarray:
    s = np.nan_to_num(np.asarray(s, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if s.size == 0:
        return s
    return (s - float(np.mean(s))) / (float(np.std(s)) + 1e-9)


def _cal_log1p(s: np.ndarray) -> np.ndarray:
    s = np.nan_to_num(np.asarray(s, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if s.size == 0:
        return s
    med = float(np.median(s))
    mad = 1.4826 * float(np.median(np.abs(s - med)))
    q75, q25 = np.percentile(s, [75.0, 25.0])
    iqr_s = float(q75 - q25) / 1.349
    lo, hi = np.percentile(s, [1.0, 99.0])
    std_win = 0.1 * float(np.std(np.clip(s, lo, hi)))
    a = max(mad, iqr_s, std_win)
    if a <= 1e-12:
        sd = float(np.std(s))
        if sd <= 1e-12:
            return np.zeros_like(s, dtype=np.float64)
        a = sd
    return np.log1p(np.maximum(s - med, 0.0) / (a + EPS))


def _det_thin(arr: np.ndarray, max_n: int) -> np.ndarray:
    if len(arr) <= max_n:
        return arr
    return arr[np.linspace(0, len(arr) - 1, max_n).astype(np.int64)]


def _length_budget(m: int, w: int, qdiv: int = 16):
    q_stride = max(1, w // qdiv, int(np.ceil(m / 20000)))
    if m <= 100000:
        return q_stride, 2048, 2048, 4096
    return q_stride, 1536, 1536, 3072


def _fill_nan_median(arr: np.ndarray) -> np.ndarray:
    fin = np.isfinite(arr)
    if fin.all():
        return arr
    fill = float(np.median(arr[fin])) if fin.any() else 0.0
    return np.where(fin, arr, fill)


def _single_knn_blas(
    Q: np.ndarray,
    q_pos: np.ndarray,
    R: np.ndarray,
    r_pos: np.ndarray,
    w: int,
    k: int = 3,
    excl: bool = False,
    use_numba: bool = True,
    chunk_size: int = 1024,
) -> np.ndarray:
    q = np.ascontiguousarray(Q, dtype=np.float32)
    r = np.ascontiguousarray(R, dtype=np.float32)
    n_q = len(q)
    if n_q == 0 or len(r) == 0:
        return np.zeros(n_q, dtype=np.float64)
    r_sq = np.sum(r * r, axis=1)
    rT = np.ascontiguousarray(r.T)
    out = np.empty(n_q, dtype=np.float64)
    qp = np.ascontiguousarray(q_pos, dtype=np.int64)
    rp = np.ascontiguousarray(r_pos, dtype=np.int64)
    do_nb = _HAS_NUMBA and use_numba
    for s in range(0, n_q, chunk_size):
        e = min(n_q, s + chunk_size)
        qc = q[s:e]
        q_sq = np.sum(qc * qc, axis=1, keepdims=True)
        d = q_sq + r_sq[None, :] - np.float32(2.0) * (qc @ rT)
        if do_nb:
            _fused_topk_single_nb(d, qp[s:e], rp, int(w), int(k), bool(excl), out[s:e])
        else:
            np.maximum(d, np.float32(0.0), out=d)
            if excl:
                d[np.abs(qp[s:e, None] - rp[None, :]) < w] = np.float32(np.inf)
            out[s:e] = _topk_mean_sqrt_np(d, k)
    return _fill_nan_median(out)


def _dual_knn_shared(
    Q: np.ndarray,
    q_pos: np.ndarray,
    R_T: np.ndarray,
    rT_pos: np.ndarray,
    R_extra: np.ndarray,
    rE_pos: np.ndarray,
    w: int,
    k_T: int = 3,
    k_S: int = 3,
    excl_T: bool = False,
    want_T: bool = True,
    want_S: bool = True,
    use_numba: bool = True,
    chunk_size: int = 1024,
):
    n_q = len(Q)
    n_T = len(R_T) if want_T else 0
    if want_T and want_S and len(R_extra) > 0:
        R_all = np.ascontiguousarray(np.vstack([R_T, R_extra]), dtype=np.float32)
        r_all_pos = np.ascontiguousarray(np.concatenate([rT_pos, rE_pos]), dtype=np.int64)
    elif want_T and want_S:
        R_all = np.ascontiguousarray(R_T, dtype=np.float32)
        r_all_pos = np.ascontiguousarray(rT_pos, dtype=np.int64)
    elif want_S:
        if len(R_T) > 0 and len(R_extra) > 0:
            R_all = np.ascontiguousarray(np.vstack([R_T, R_extra]), dtype=np.float32)
            r_all_pos = np.ascontiguousarray(np.concatenate([rT_pos, rE_pos]), dtype=np.int64)
        elif len(R_extra) > 0:
            R_all = np.ascontiguousarray(R_extra, dtype=np.float32)
            r_all_pos = np.ascontiguousarray(rE_pos, dtype=np.int64)
        else:
            R_all = np.ascontiguousarray(R_T, dtype=np.float32)
            r_all_pos = np.ascontiguousarray(rT_pos, dtype=np.int64)
    else:
        R_all = np.ascontiguousarray(R_T, dtype=np.float32)
        r_all_pos = np.ascontiguousarray(rT_pos, dtype=np.int64)

    q = np.ascontiguousarray(Q, dtype=np.float32)
    qp = np.ascontiguousarray(q_pos, dtype=np.int64)
    r_sq = np.sum(R_all * R_all, axis=1)
    rT = np.ascontiguousarray(R_all.T)

    out_T = np.empty(n_q, dtype=np.float64) if want_T else np.empty(0, dtype=np.float64)
    out_S = np.empty(n_q, dtype=np.float64) if want_S else np.empty(0, dtype=np.float64)
    do_nb = _HAS_NUMBA and use_numba

    for s in range(0, n_q, chunk_size):
        e = min(n_q, s + chunk_size)
        qc = q[s:e]
        q_sq = np.sum(qc * qc, axis=1, keepdims=True)
        d = q_sq + r_sq[None, :] - np.float32(2.0) * (qc @ rT)
        if do_nb:
            _fused_topk_dual_nb(
                d, qp[s:e], r_all_pos, int(n_T), int(w), int(k_T), int(k_S),
                bool(excl_T), bool(want_T), bool(want_S),
                out_T[s:e] if want_T else out_T,
                out_S[s:e] if want_S else out_S,
            )
        else:
            np.maximum(d, np.float32(0.0), out=d)
            if want_T and n_T > 0:
                if excl_T:
                    dt = d[:, :n_T].copy()
                    dt[np.abs(qp[s:e, None] - r_all_pos[:n_T][None, :]) < w] = np.float32(np.inf)
                    out_T[s:e] = _topk_mean_sqrt_np(dt, k_T)
                else:
                    out_T[s:e] = _topk_mean_sqrt_np(d[:, :n_T], k_T)
            if want_S:
                d[np.abs(qp[s:e, None] - r_all_pos[None, :]) < w] = np.float32(np.inf)
                out_S[s:e] = _topk_mean_sqrt_np(d, k_S)

    return (_fill_nan_median(out_T) if want_T else None, _fill_nan_median(out_S) if want_S else None)


def _interp_to_points(d_q: np.ndarray, q_idx: np.ndarray, m: int, w: int, n: int) -> np.ndarray:
    win_d = d_q if len(q_idx) == m else np.interp(np.arange(m, dtype=np.float64), q_idx, d_q)
    return _windows_to_points_mean(win_d, w, n)


# --------------------------------------------------------------------- sparse extreme-point channel
# Inspired by DualRefKNN (TheDatumOrg/TSB-AD, Apache-2.0).
def _dev_hampel(x: np.ndarray, h: int = 3) -> np.ndarray:
    if len(x) == 0:
        return x
    xp = np.pad(x, h, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(xp, 2 * h + 1), axis=1)
    return x - med


def _dev_diff(x: np.ndarray) -> np.ndarray:
    if len(x) == 0:
        return x
    d = np.abs(np.diff(x, prepend=x[:1]))
    nxt = np.concatenate([d[1:], d[-1:]])
    return np.minimum(d, nxt)


def _dev_lin(x: np.ndarray, p: int, near: int = 3, passes: int = 2) -> np.ndarray:
    n = len(x)
    lags = list(range(1, near + 1))
    if p > near + 1 and 2 * (p + 1) < n // 4:
        lags += [p - 1, p, p + 1]
    L = max(lags)
    if n < 4 * L + 20:
        return np.zeros(n, dtype=np.float64)
    mu, sd = float(np.mean(x)), float(np.std(x)) + 1e-12
    z = (x - mu) / sd

    def feats(v):
        vp = np.pad(v, L, mode="reflect")
        cols = [vp[L - l : L - l + n] for l in lags] + [vp[L + l : L + l + n] for l in lags]
        return np.stack(cols + [np.ones(n, dtype=np.float64)], axis=1)

    zc = z.copy()
    keep = np.ones(n, dtype=bool)
    e = np.zeros(n, dtype=np.float64)
    for it in range(passes):
        F = feats(zc)
        rows = np.where(keep)[0]
        if len(rows) < F.shape[1] + 2:
            break
        if len(rows) > 200000:
            rows = rows[np.linspace(0, len(rows) - 1, 200000).astype(int)]
        A = F[rows]
        w = np.linalg.solve(A.T @ A + 1e-6 * len(rows) * np.eye(A.shape[1]), A.T @ z[rows])
        pred = F @ w
        e = z - pred
        if it + 1 < passes:
            s = 1.4826 * float(np.median(np.abs(e - np.median(e)))) + 1e-12
            bad = np.abs(e) > 5.0 * s
            if bad.mean() > 0.05:
                break
            keep = ~bad
            zc = np.where(bad, pred, z)
    return e * sd


def _exceed(e: np.ndarray, floor: float, tr: int, alpha: float = 0.01, cap: float = 10.0, pm: int = 5) -> np.ndarray:
    a = np.abs(np.asarray(e, dtype=np.float64))
    if a.size == 0:
        return a
    q = float(np.quantile(a, 1.0 - alpha))
    scale = float(np.std(a)) + 1e-300
    q = max(q, float(floor))
    if tr and pm and tr >= pm:
        tr_act = min(tr, a.size)
        if tr_act >= pm:
            q = max(q, float(np.partition(a[:tr_act], tr_act - pm)[tr_act - pm]))
    if q <= 1e-9 * scale or not np.isfinite(q):
        return np.zeros_like(a, dtype=np.float64)
    return np.clip(a / q - 1.0, 0.0, cap)


def _point_curve(x: np.ndarray, tr: int, p: int) -> np.ndarray:
    if len(x) < 4:
        return np.zeros(len(x), dtype=np.float64)
    lo, hi = np.quantile(x, [0.005, 0.995])
    fl = 0.1 * float(hi - lo)
    c_lin = _exceed(_dev_lin(x, p), fl, tr)
    c_spk = _exceed(_dev_diff(x), fl, tr)
    c_hmp = _exceed(_dev_hampel(x, 3), fl, tr)
    return np.maximum(np.maximum(c_lin, c_spk), c_hmp)


# --------------------------------------------------------------------- MSGeomADv2 scoring
def _pool_aggs(curves: list[np.ndarray], n: int):
    if not curves:
        z = np.zeros(n, dtype=np.float64)
        return z, z.copy()
    max_z = np.max(np.stack([_norm_z(c) for c in curves], axis=0), axis=0)
    max_log = np.max(np.stack([_cal_log1p(c) for c in curves], axis=0), axis=0)
    return max_z, max_log


def run_MSGeomADv2_raw(
    data_train: np.ndarray,
    data_test: np.ndarray,
    k: int = 3,
    g_point: float = 4.0,
    qdiv: int = 16,
    v1_weight: float = 0.35,
    shape_dim: int = 32,
    use_numba: bool = True,
) -> np.ndarray:
    tr = np.asarray(data_train, dtype=np.float64)
    te = np.asarray(data_test, dtype=np.float64)
    if te.size == 0:
        return np.zeros(0, dtype=np.float64)
    x = _clean_1d(te[:, 0] if te.ndim == 2 else te)
    n = len(x)
    train_len = min(len(tr), n)
    if n < 16 or float(np.std(x)) <= 1e-12:
        return np.zeros(n, dtype=np.float64)

    p = max(4, int(find_length_rank(x.reshape(-1, 1), rank=1)))

    mu_t = float(np.mean(x[:train_len]))
    sd_t = float(np.std(x[:train_len])) + EPS
    x_raw_std = (x - mu_t) / sd_t

    d1 = np.diff(x, prepend=x[0])
    d1_abs = np.abs(d1)
    cs_raw = np.empty(n + 1, dtype=np.float64)
    cs_raw[0] = 0.0
    np.cumsum(x, out=cs_raw[1:])
    cs_rstd = np.empty(n + 1, dtype=np.float64)
    cs_rstd[0] = 0.0
    np.cumsum(x_raw_std, out=cs_rstd[1:])

    views = ("stats8", "shape32", "raw32")
    per_vr = {(v, r): [] for v in views for r in ("T", "S")}

    # 1) stats8 (separate standardization for T and S)
    for w in sorted({int(s) for s in (8, 16, 32, 64, 128, 256, 512, p, 2 * p) if int(s) >= 4}):
        m = n - w + 1
        n_train = train_len - w + 1
        want_T = (n_train >= max(2 * k, 10)) and (train_len >= 2 * w)
        want_S = (n >= 4 * w) and (m >= max(2 * k, 16))
        if not (want_T or want_S):
            continue
        q_stride, max_T, _, max_S_tot = _length_budget(m, w, qdiv=qdiv)
        q_idx = np.arange(0, m, q_stride, dtype=np.int64)

        mean, std = _rolling_mean_std(x, w)
        mx = _sliding_max(x, w)
        mn = -_sliding_max(-x, w)
        _, d_std = _rolling_mean_std(d1, w)
        d_ma, _ = _rolling_mean_std(d1_abs, w)
        d_mx = _sliding_max(d1_abs, w)
        F = np.stack([std, mx - mn, mx, mn, mean, d_std, d_ma, d_mx], axis=1)

        if want_T:
            tr_f = F[:n_train]
            Ft = ((F - np.mean(tr_f, axis=0)) / (np.std(tr_f, axis=0) + EPS)).astype(np.float32)
            rT_idx = _det_thin(np.arange(n_train, dtype=np.int64), max_T)
            d_q = _single_knn_blas(Ft[q_idx], q_idx, Ft[rT_idx], rT_idx, w, k=k, excl=False, use_numba=use_numba)
            per_vr[("stats8", "T")].append(_interp_to_points(d_q, q_idx, m, w, n))

        if want_S:
            Fs = ((F - np.mean(F, axis=0)) / (np.std(F, axis=0) + EPS)).astype(np.float32)
            rS_idx = _det_thin(np.arange(m, dtype=np.int64), max_S_tot)
            d_q = _single_knn_blas(Fs[q_idx], q_idx, Fs[rS_idx], rS_idx, w, k=k, excl=True, use_numba=use_numba)
            per_vr[("stats8", "S")].append(_interp_to_points(d_q, q_idx, m, w, n))

    # 2) shape32 and 3) raw32 (shared single-pass T+S BLAS sgemm)
    for w in sorted({int(s) for s in (16, 32, 64, 128, 256, 512, p, 2 * p) if int(s) >= 4}):
        m = n - w + 1
        n_train = train_len - w + 1
        want_T = (n_train >= max(2 * k, 10)) and (train_len >= 2 * w)
        want_S = (n >= 4 * w) and (m >= max(2 * k, 16))
        if not (want_T or want_S):
            continue
        q_stride, max_T, max_E, max_S_tot = _length_budget(m, w, qdiv=qdiv)
        q_idx = np.arange(0, m, q_stride, dtype=np.int64)
        rT_idx = _det_thin(np.arange(n_train, dtype=np.int64), max_T) if want_T else np.zeros(0, dtype=np.int64)
        if want_S:
            if want_T and n_train < m:
                extra_cap = min(max_E, max(0, max_S_tot - len(rT_idx)))
                rE_idx = _det_thin(np.arange(n_train, m, dtype=np.int64), extra_cap) if extra_cap > 0 else np.zeros(0, dtype=np.int64)
            elif not want_T:
                rE_idx = _det_thin(np.arange(m, dtype=np.int64), max_S_tot)
            else:
                rE_idx = np.zeros(0, dtype=np.int64)
        else:
            rE_idx = np.zeros(0, dtype=np.int64)

        d_paa = min(shape_dim, w)
        inv_sd_d = 1.0 / np.sqrt(float(d_paa))

        def _znorm(idx_arr):
            if len(idx_arr) == 0:
                return np.zeros((0, d_paa), dtype=np.float32)
            V = _paa_windows(x, w, d_paa, idx_arr, cs_raw)
            Z = (V - np.mean(V, axis=1, keepdims=True)) / (np.std(V, axis=1, keepdims=True) + 1e-6)
            return (Z * inv_sd_d).astype(np.float32)

        dT, dS = _dual_knn_shared(
            _znorm(q_idx), q_idx, _znorm(rT_idx), rT_idx, _znorm(rE_idx), rE_idx,
            w, k_T=k, k_S=k, excl_T=False, want_T=want_T, want_S=want_S, use_numba=use_numba,
        )
        if want_T:
            per_vr[("shape32", "T")].append(_interp_to_points(dT, q_idx, m, w, n))
        if want_S:
            per_vr[("shape32", "S")].append(_interp_to_points(dS, q_idx, m, w, n))

        Rq = (_paa_windows(x_raw_std, w, d_paa, q_idx, cs_rstd) * inv_sd_d).astype(np.float32)
        Rrt = (_paa_windows(x_raw_std, w, d_paa, rT_idx, cs_rstd) * inv_sd_d).astype(np.float32) if len(rT_idx) else np.zeros((0, d_paa), dtype=np.float32)
        Rre = (_paa_windows(x_raw_std, w, d_paa, rE_idx, cs_rstd) * inv_sd_d).astype(np.float32) if len(rE_idx) else np.zeros((0, d_paa), dtype=np.float32)
        dT, dS = _dual_knn_shared(
            Rq, q_idx, Rrt, rT_idx, Rre, rE_idx,
            w, k_T=k, k_S=k, excl_T=False, want_T=want_T, want_S=want_S, use_numba=use_numba,
        )
        if want_T:
            per_vr[("raw32", "T")].append(_interp_to_points(dT, q_idx, m, w, n))
        if want_S:
            per_vr[("raw32", "S")].append(_interp_to_points(dS, q_idx, m, w, n))

    # Dual-Calibration Hybrid Fusion
    mz_sum = np.zeros(n, dtype=np.float64)
    log_sq = np.zeros(n, dtype=np.float64)
    for v in views:
        mz_t, lg_t = _pool_aggs(per_vr[(v, "T")], n)
        mz_s, lg_s = _pool_aggs(per_vr[(v, "S")], n)
        mz_sum += _norm_z(mz_t) + _norm_z(mz_s)
        bv = 0.5 * (lg_t + lg_s)
        log_sq += bv * bv

    r_log1p_max = np.sqrt(log_sq / len(views))
    win_score = 0.5 * _norm_z(r_log1p_max) + 0.5 * _norm_z(mz_sum)
    if v1_weight and v1_weight > 0.0:
        s_v1 = run_MSGeomAD_raw(x[:train_len], x)
        win_score = (1.0 - float(v1_weight)) * _norm_z(win_score) + float(v1_weight) * _norm_z(s_v1)
    if g_point and g_point > 0.0:
        win_score = win_score + float(g_point) * _point_curve(x, train_len, p)
    return np.nan_to_num(win_score, nan=0.0, posinf=0.0, neginf=0.0)


class MSGeomADv2(BaseDetector):
    """Unified Dual-Reference Multi-Scale Geometric & Dynamical Anomaly Detector (v2)."""

    def __init__(self, k: int = 3, g_point: float = 4.0, qdiv: int = 16, v1_weight: float = 0.35, shape_dim: int = 32, use_numba: bool = True):
        super().__init__()
        self.k = k
        self.g_point = g_point
        self.qdiv = qdiv
        self.v1_weight = v1_weight
        self.shape_dim = shape_dim
        self.use_numba = use_numba
        self.train_data_ = None

    def fit(self, X, y=None):
        self.train_data_ = np.asarray(X, dtype=np.float64)
        self.decision_scores_ = np.zeros(len(self.train_data_), dtype=np.float64)
        return self

    def decision_function(self, X):
        return run_MSGeomADv2_raw(
            self.train_data_,
            X,
            k=self.k,
            g_point=self.g_point,
            qdiv=self.qdiv,
            v1_weight=self.v1_weight,
            shape_dim=self.shape_dim,
            use_numba=self.use_numba,
        )


def run_MSGeomADv2(data_train, data_test, **kwargs):
    return run_MSGeomADv2_raw(data_train, data_test, **kwargs).ravel()
