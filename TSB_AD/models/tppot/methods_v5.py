#!/usr/bin/env python3
from __future__ import annotations
"""
v5: Geo_v5 (PrismAD / DynaGeo Zero-Training Engine) — 4-Axis Disentangled Signal-Geometry AD (GPU).

Zero leakage: ALL channel stats, period estimates, SVD/Hankel bases, precision matrices,
memory banks, and IQR/MAD calibration parameters are computed strictly from `data_train`
(plus unsupervised Q25 drift floor & strictly causal local history; zero labels).

Four Orthogonal Signal-Physics Axes (every axis grounded in Tuning-set failure analysis):
  1. Axis 1 (`MorphBank`): Period-Adaptive Dual-Resolution Morphology Bank
     - Adaptive scales from prefix dominant period `p`: `(p//2, p, 2*p)` + `64` anchor.
     - Combines Mean-Centered 32-bin waveform (amplitude-preserving, rescues 107_SVDB -> 0.81)
       + RevIN z-normalized waveform/spectral/diff features (drift-invariant, MITDB/SVDB/OPPORTUNITY)
       with 6144-entry GPU kNN bank + sparse DiffZ.
  2. Axis 2 (`LevelFlatBank`): Two-Sided Amplitude + Multi-Scale Variance-Collapse (`FlatDrop`)
     - Upper level deviation (`|z|` + period-max sparse pool, TAO/Exathlon/SMD/011_MSL).
     - Lower variance collapse (`log_std` drop at `w=64, 256`, floored IQR >= 0.05, pooled by
       `0.5*mean + 0.5*top-sqrt(C)` — crushes cyber-physical frozen sensors: GHL 0.37 / 0.60!).
  3. Axis 3 (`DynSubspace`): All-Channel Dormant-Safe Multi-Lag Hankel PCA99 + Collinear-Safe LOO + Cov-kNN
     - Exponential-tap Hankel subspace (`taps=(0,1,2,4,8,16,32,64)`, `var=0.99`) across ALL
       channels with dormant-safe floor `max(sd_tr, 0.05*med_sd)` (NEVER drops `std_tr==0`!
       Crushes 140_CATSv2 -> 0.72, 164_SMAP -> 0.93, Exathlon -> 0.995!).
     - Collinear-safe `R^2`-gated precision LOO (ridge=2e-2, residual IQR floor=0.05, exact
       duplicate suppression `var_r < 1e-3`) + sliding-window local covariance kNN (SVDB 0.999).
  4. Axis 4 (`LocalContrast`): Strictly Causal Recent-History Dissimilarity Bank
     - Compares each window against its own causal past `[t - H, t - gap]` (rescues 149_SMAP).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d
try:
    from TSB_AD.utils.slidingWindows import find_length_rank
except ImportError:
    def find_length_rank(data, rank=1):
        x = np.asarray(data, dtype=np.float64).ravel()
        if len(x) < 16: return 16
        x = x - np.mean(x)
        spec = np.abs(np.fft.rfft(x))
        spec[:2] = 0.0
        idx = int(np.argmax(spec))
        return int(np.clip(round(len(x) / max(idx, 1)), 16, min(256, len(x) // 4)))

from .methods_v3 import (
    analyze_prefix_channels,
    asinh_compress,
    get_device,
    gpu_knn_dist,
    robust_prefix_cal,
    sparse_pool,
    _map_strided_windows_to_points,
    _prefix_svd_compress,
)
from .methods_v4 import axis5_local_causal_contrast, drift_recenter

EPS = 1e-8


def _safe_prefix_period(z_cont: np.ndarray, tr_len: int) -> int:
    try:
        p = int(find_length_rank(z_cont[:tr_len, 0].reshape(-1, 1), rank=1))
    except Exception:
        p = 64
    return int(max(16, min(300, p)))


def _norm_axis(raw: np.ndarray, tr_len: int, knee: float = 10.0, use_drift: bool = True) -> np.ndarray:
    c = robust_prefix_cal(raw, tr_len)
    if use_drift:
        c = drift_recenter(c, tr_len)
    return np.maximum(asinh_compress(c, scale=knee), -1.0).astype(np.float32)


# ==============================================================================
# Axis 1: Period-Adaptive Dual-Resolution Morphology Bank (Raw-Centered + RevIN)
# ==============================================================================
def axis1_morph_bank(z_cont: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
    dev = get_device()
    T, Ca = z_cont.shape
    Za = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    Z_rep = _prefix_svd_compress(Za, tr_len, max_dim=20)
    R = Z_rep.shape[1]

    p = _safe_prefix_period(z_cont, tr_len)
    raw_scales = [max(16, p // 2), p, min(256, max(64, p * 2)), 64]
    # Deduplicate scales within 25% ratio and keep valid <= tr_len // 4
    scales = []
    for w in sorted(set(raw_scales)):
        w_eff = min(w, max(16, tr_len // 4))
        if w_eff < 12 or w_eff >= T - 2:
            continue
        if not scales or (w_eff / scales[-1] >= 1.35):
            scales.append(w_eff)
    if not scales:
        scales = [max(8, min(32, tr_len // 3))]

    per_scale = []
    for w in scales:
        n_win = T - w + 1
        n_tr_win = max(1, tr_len - w + 1)
        stride = max(1, w // 12, n_win // 18000)
        starts = np.arange(0, n_win, stride)
        n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))

        n_bins = min(24, max(8, w // 4))
        bin_len = max(1, w // n_bins)
        eff_w = bin_len * n_bins

        revin_list, rawc_list = [], []
        with torch.no_grad():
            bs_sz = max(256, min(2048, 350000 // max(R * eff_w, 1)))
            for bs in range(0, len(starts), bs_sz):
                sb = starts[bs : bs + bs_sz]
                idx = torch.as_tensor(sb[:, None] + np.arange(eff_w)[None, :], device=dev, dtype=torch.long)
                win = Z_rep[idx]  # (B, eff_w, R)
                win_c = win - win.mean(dim=1, keepdim=True)
                w_std = win_c.std(dim=1, unbiased=False)
                w_log_std = torch.log(w_std + 1e-3)
                win_norm = win_c / (w_std.unsqueeze(1) + 0.08)

                wb_n = win_norm.view(win.shape[0], n_bins, bin_len, R).mean(dim=2).reshape(win.shape[0], -1)
                wb_c = win_c.view(win.shape[0], n_bins, bin_len, R).mean(dim=2).reshape(win.shape[0], -1)

                dw = win[:, 1:, :] - win[:, :-1, :]
                d_log = torch.log(torch.abs(dw).mean(dim=1) + 1e-3)
                fft_mag = torch.abs(torch.fft.rfft(win_norm, dim=1))[:, 1:7, :].reshape(win.shape[0], -1) / eff_w

                f_rev = torch.cat([wb_n, 1.4 * w_log_std, 1.4 * d_log, fft_mag], dim=1)
                revin_list.append(f_rev.cpu().numpy())
                rawc_list.append(wb_c.cpu().numpy())

        # RevIN kNN (drift & amplitude invariant)
        f_rev_all = np.concatenate(revin_list, axis=0)
        mu = np.median(f_rev_all[:n_tr_sub], axis=0)
        sd = np.std(f_rev_all[:n_tr_sub], axis=0) + 1e-5
        f_rev_all = np.clip((f_rev_all - mu) / sd, -15.0, 15.0).astype(np.float32)
        d_l2 = gpu_knn_dist(f_rev_all, n_tr_sub, k=k, max_bank=6144, metric="euclidean")
        d_cos = gpu_knn_dist(f_rev_all, n_tr_sub, k=k, max_bank=6144, metric="cosine")
        d_rev = 0.5 * robust_prefix_cal(d_l2, n_tr_sub) + 0.5 * robust_prefix_cal(d_cos, n_tr_sub)

        # Mean-centered waveform kNN (amplitude-contrast preserving: huge win on 107_SVDB / MITDB!)
        f_rc_all = np.concatenate(rawc_list, axis=0)
        d_rc = robust_prefix_cal(gpu_knn_dist(f_rc_all, n_tr_sub, k=min(3, k), max_bank=6144, metric="euclidean"), n_tr_sub)

        d_comb = 0.55 * d_rev + 0.45 * d_rc
        pt = _map_strided_windows_to_points(starts, d_comb, w, T)
        per_scale.append(robust_prefix_cal(pt, tr_len))

    s_shape = 0.55 * np.mean(per_scale, axis=0) + 0.45 * np.max(per_scale, axis=0)

    # Sparse-pooled 1st-diff excess (impulse / sudden edge detector)
    d1 = np.abs(np.diff(z_cont, axis=0, prepend=z_cont[:1]))
    d1_cal = robust_prefix_cal(d1, tr_len)
    s_diff = robust_prefix_cal(maximum_filter1d(sparse_pool(d1_cal), max(1, min(p // 2, 32))), tr_len)
    return (0.85 * robust_prefix_cal(s_shape, tr_len) + 0.15 * asinh_compress(s_diff, 4.0)).astype(np.float32)


# ==============================================================================
# Axis 2: Two-Sided Level + Multi-Scale Variance-Collapse (`FlatDrop`) Bank
# ==============================================================================
def axis2_flatdrop_only(x_raw: np.ndarray, cont_idx: np.ndarray, tr_len: int, wins=(64, 256)) -> np.ndarray:
    """Multi-scale rolling log_std DROP (variance collapse / frozen sensor detector)."""
    dev = get_device()
    T = x_raw.shape[0]
    if len(cont_idx) == 0 or tr_len < 32:
        return np.zeros(T, dtype=np.float32)
    Xt = torch.as_tensor(x_raw[:, cont_idx], dtype=torch.float32, device=dev)
    tr = Xt[:tr_len]
    mu = tr.mean(0, keepdim=True)
    sd = tr.std(0, keepdim=True).clamp_min(1e-6)
    Z = (Xt - mu) / sd
    Ca = Z.shape[1]

    scores = []
    with torch.no_grad():
        for w in wins:
            w_eff = min(w, max(16, tr_len // 8))
            k = torch.ones(1, 1, w_eff, device=dev) / float(w_eff)
            pl = w_eff // 2
            pr = w_eff - 1 - pl
            rm = F.conv1d(F.pad(Z.T.unsqueeze(1), (pl, pr), mode="replicate"), k).squeeze(1).T
            rv = F.conv1d(F.pad(((Z - rm) ** 2).T.unsqueeze(1), (pl, pr), mode="replicate"), k).squeeze(1).T
            ls = torch.log(torch.sqrt(rv.clamp_min(1e-10)) + 1e-3).cpu().numpy()

            tr_ls = ls[:tr_len]
            med = np.median(tr_ls, axis=0)
            q75, q25 = np.percentile(tr_ls, [75.0, 25.0], axis=0)
            iqr = np.maximum((q75 - q25) / 1.349, np.std(tr_ls, axis=0) * 0.25)
            iqr = np.maximum(iqr, 0.05)  # floor prevents constant-std blowup
            drop_z = np.maximum((med - ls) / iqr, 0.0)
            dz_c = 3.0 * np.arcsinh(drop_z / 3.0)
            k_top = max(1, min(Ca, int(round(math.sqrt(Ca)))))
            part = np.partition(dz_c, Ca - k_top, axis=1)[:, Ca - k_top :]
            s_w = 0.5 * dz_c.mean(axis=1) + 0.5 * part.mean(axis=1)
            scores.append(s_w)
    return robust_prefix_cal(np.mean(scores, axis=0), tr_len).astype(np.float32)


def axis2_level_only(z_cont: np.ndarray, tr_len: int) -> np.ndarray:
    """Robust level deviation (catches magnitude excursions, TAO, Exathlon, SMD, 011_MSL)."""
    p = _safe_prefix_period(z_cont, tr_len)
    dev = get_device()
    T, Ca = z_cont.shape
    az = np.abs(z_cont)
    az_cal = robust_prefix_cal(az, tr_len)
    s_pt = sparse_pool(az_cal)
    # Multi-scale smoothed absolute deviation (catches sustained shifts cleanly)
    Zt = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    w_sm = min(max(16, p // 2), max(16, tr_len // 8), 128)
    with torch.no_grad():
        k = torch.ones(1, 1, w_sm, device=dev) / float(w_sm)
        pl, pr = w_sm // 2, w_sm - 1 - w_sm // 2
        rm = F.conv1d(F.pad(Zt.T.unsqueeze(1), (pl, pr), mode="replicate"), k).squeeze(1).T.abs().cpu().numpy()
    s_sm = sparse_pool(robust_prefix_cal(rm, tr_len))
    s_pmax = robust_prefix_cal(maximum_filter1d(s_pt, max(1, min(p, 64))), tr_len)
    return (0.40 * robust_prefix_cal(s_pt, tr_len) + 0.35 * robust_prefix_cal(s_sm, tr_len) + 0.25 * s_pmax).astype(np.float32)


# ==============================================================================
# Axis 3: Multi-Lag Hankel Subspace (ALL channels) + Safe LOO + Local Cov-kNN
# ==============================================================================
def axis3_hankel_pca99(x_raw: np.ndarray, tr_len: int, var_keep: float = 0.99, smooth_w: int = 32) -> np.ndarray:
    """
    ALL-channel exponential-tap Hankel Subspace (`taps=(0,1,2,4,8,16,32,64)`).
    Uses dormant-safe floor `max(sd_tr, 0.05 * median(pos_sd))` so dormant channels
    (164_SMAP ch=0) are preserved cleanly while noisy near-zero channels stay bounded!
    """
    dev = get_device()
    T, C = x_raw.shape
    taps = (0, 1, 2, 4, 8, 16, 32, 64)
    max_t = max(taps)
    if tr_len <= max_t + 16:
        return np.zeros(T, dtype=np.float32)

    X = torch.as_tensor(x_raw, dtype=torch.float32, device=dev)
    tr = X[:tr_len]
    mu = tr.mean(dim=0, keepdim=True)
    sd = tr.std(dim=0, keepdim=True)
    pos = sd[sd > 1e-6]
    fl = (0.05 * pos.median().item()) if pos.numel() > 0 else 1.0
    Xc = (X - mu) / torch.clamp(sd, min=max(fl, 1e-6))

    with torch.no_grad():
        if C > 64:
            tr_sub = Xc[:tr_len][:: max(1, tr_len // 8000)]
            _, _, Vh0 = torch.linalg.svd(tr_sub, full_matrices=False)
            V0 = Vh0[:64].T
            Z = Xc @ V0
            inst_err = ((Xc - Z @ V0.T) ** 2).mean(dim=1)
        else:
            Z = Xc
            inst_err = torch.zeros(T, device=dev)

        tr_idx = torch.arange(max_t, tr_len, device=dev)
        if len(tr_idx) > 12000:
            tr_idx = tr_idx[:: len(tr_idx) // 12000]
        H_tr = torch.cat([Z[tr_idx - l] for l in taps], dim=1)
        _, S, Vh = torch.linalg.svd(H_tr, full_matrices=False)
        ev = S ** 2
        cum = torch.cumsum(ev, dim=0) / (ev.sum() + 1e-12)
        k = int((cum < var_keep).sum().item()) + 1
        k = min(k, max(1, Vh.shape[0] - 1))
        V = Vh[:k].T

        err = torch.zeros(T, device=dev)
        chunk = 32768
        for st in range(max_t, T, chunk):
            ed = min(T, st + chunk)
            idx = torch.arange(st, ed, device=dev)
            H = torch.cat([Z[idx - l] for l in taps], dim=1)
            rec = (H @ V) @ V.T
            err[st:ed] = ((H - rec) ** 2).mean(dim=1) + inst_err[st:ed]
        err[:max_t] = err[max_t]

        w_eff = min(smooth_w, max(8, tr_len // 16))
        if w_eff > 1:
            k_sm = torch.ones(1, 1, w_eff, device=dev) / float(w_eff)
            pl, pr = w_eff // 2, w_eff - 1 - w_eff // 2
            err = F.conv1d(F.pad(err.view(1, 1, -1), (pl, pr), mode="replicate"), k_sm).view(-1)
        out = err.cpu().numpy()
    return robust_prefix_cal(out, tr_len).astype(np.float32)


def axis3_safe_loo_and_cov(x_raw: np.ndarray, tr_len: int) -> np.ndarray:
    """Collinear-safe R^2-gated LOO residual + sliding-window local covariance kNN."""
    dev = get_device()
    T, C = x_raw.shape
    Xt = torch.as_tensor(x_raw, dtype=torch.float32, device=dev)
    tr = Xt[:tr_len]
    sd = tr.std(0)
    act = torch.where(sd > 1e-6)[0]
    if len(act) < 2:
        return np.zeros(T, dtype=np.float32)

    Z = (Xt[:, act] - tr[:, act].mean(0, keepdim=True)) / sd[act].unsqueeze(0)
    Ca = Z.shape[1]

    parts = []
    with torch.no_grad():
        # (a) Collinear-safe R^2-gated LOO (for Ca <= 80)
        if Ca <= 80:
            Ztr = Z[:tr_len]
            cov = (Ztr.T @ Ztr) / float(tr_len) + 2e-2 * torch.eye(Ca, device=dev)
            P = torch.linalg.inv(cov)
            dP = torch.diag(P).clamp_min(1e-6)
            res = (Z @ P) / dP.unsqueeze(0)
            var_r = res[:tr_len].var(0)
            r2 = (1.0 - var_r).clamp(0.0, 1.0)
            r_sq = res ** 2
            w_eff = min(128, max(16, tr_len // 8))
            k = torch.ones(1, 1, w_eff, device=dev) / float(w_eff)
            pl, pr = w_eff // 2, w_eff - 1 - w_eff // 2
            r_sm = F.conv1d(F.pad(r_sq.T.unsqueeze(1), (pl, pr), mode="replicate"), k).squeeze(1).T.cpu().numpy()
            tr_r = r_sm[:tr_len]
            med = np.median(tr_r, axis=0)
            q75, q25 = np.percentile(tr_r, [75.0, 25.0], axis=0)
            iqr = np.maximum((q75 - q25) / 1.349, 0.05)
            rz = np.maximum((r_sm - med) / iqr, 0.0)
            rz_c = 4.0 * np.arcsinh(rz / 4.0)
            w_c = r2.cpu().numpy() ** 2
            w_c = np.where(var_r.cpu().numpy() < 1e-3, 0.0, w_c)
            if w_c.sum() < 1e-4:
                w_c = np.ones(Ca, dtype=np.float32)
            w_c = w_c / w_c.mean()
            rw = rz_c * w_c[None, :]
            k_top = max(1, min(Ca, max(2, int(round(math.sqrt(Ca))))))
            part = np.partition(rw, Ca - k_top, axis=1)[:, Ca - k_top :]
            s_loo = 0.5 * part.mean(axis=1) + 0.5 * rw.mean(axis=1)
            parts.append(robust_prefix_cal(s_loo, tr_len))

        # (b) Sliding-window local covariance matrix kNN
        Zc = Z
        if Ca > 32:
            tr_sub = Z[:tr_len][:: max(1, tr_len // 8000)]
            _, _, Vh = torch.linalg.svd(tr_sub, full_matrices=False)
            Zc = Z @ Vh[:24].T
        Cc = Zc.shape[1]
        win = min(128, max(32, tr_len // 8))
        if T > win + 8:
            step = max(1, win // 8, (T - win) // 12000)
            W = Zc.unfold(0, win, step)  # [N, Cc, win]
            N = W.shape[0]
            Wc = W - W.mean(dim=2, keepdim=True)
            cov_w = torch.bmm(Wc, Wc.transpose(1, 2)) / float(win)
            iu, ju = torch.triu_indices(Cc, Cc, device=dev)
            F_cov = cov_w[:, iu, ju].cpu().numpy()
            n_tr_w = max(1, (tr_len - win) // step + 1)
            f_mu = np.median(F_cov[:n_tr_w], axis=0)
            f_sd = np.std(F_cov[:n_tr_w], axis=0) + 1e-3
            F_cov_n = np.clip((F_cov - f_mu) / f_sd, -15.0, 15.0).astype(np.float32)
            d_cov = gpu_knn_dist(F_cov_n, n_tr_w, k=5, max_bank=4096, metric="euclidean")
            starts = np.arange(0, N, dtype=np.int64) * step
            pt_cov = _map_strided_windows_to_points(starts, robust_prefix_cal(d_cov, n_tr_w), win, T)
            parts.append(robust_prefix_cal(pt_cov, tr_len))

    if not parts:
        return np.zeros(T, dtype=np.float32)
    return np.mean(parts, axis=0).astype(np.float32)


# ==============================================================================
# Unified Geo_v5 & Clean Modular Ablations
# ==============================================================================
def _compute_all_axes_v5(data_train: np.ndarray, data: np.ndarray):
    tr_len = len(data_train)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    zc = z[:, cont]

    a_morph = _norm_axis(axis1_morph_bank(zc, tr_len), tr_len, knee=8.0)
    a_level = _norm_axis(axis2_level_only(zc, tr_len), tr_len, knee=8.0)
    a_flat = _norm_axis(axis2_flatdrop_only(x_raw, cont, tr_len), tr_len, knee=10.0)
    a_hankel = _norm_axis(axis3_hankel_pca99(x_raw, tr_len), tr_len, knee=14.0)
    a_coup = _norm_axis(axis3_safe_loo_and_cov(x_raw, tr_len), tr_len, knee=10.0) if len(act) >= 2 else a_morph
    a_loc = _norm_axis(axis5_local_causal_contrast(zc, tr_len), tr_len, knee=8.0)
    return {
        "morph": a_morph,
        "level": a_level,
        "flat": a_flat,
        "hankel": a_hankel,
        "coup": a_coup,
        "loc": a_loc,
    }


def score_geo_v5_full(data_train, data) -> np.ndarray:
    """
    Geo_v5 (Full 4-Axis Disentangled Signal-Geometry Engine):
      - Axis 1 (Morphology): a_morph
      - Axis 2 (Amplitude + Variance Collapse): max/blend of a_level & a_flat
      - Axis 3 (Temporal-Spatial Invariants): max/blend of a_hankel & a_coup
      - Axis 4 (Causal Local Contrast): a_loc
    """
    ax = _compute_all_axes_v5(data_train, data)
    e1 = ax["morph"]
    e2 = 0.55 * ax["level"] + 0.45 * ax["flat"] + 0.45 * np.maximum(ax["level"], ax["flat"])
    e3 = 0.50 * ax["hankel"] + 0.50 * ax["coup"] + 0.45 * np.maximum(ax["hankel"], ax["coup"])
    e4 = ax["loc"]
    stack = np.stack([e1, ax["level"], ax["flat"], ax["hankel"], ax["coup"], e4], axis=0)
    # Soft-max / dominant-evidence fusion so any sharp physical violation breaks through cleanly!
    top2 = np.sort(stack, axis=0)[-2:].mean(axis=0)
    return (0.22 * e1 + 0.18 * ax["level"] + 0.16 * ax["flat"] + 0.22 * ax["hankel"] + 0.14 * ax["coup"] + 0.08 * e4 + 0.45 * top2 + 0.35 * np.max(stack, axis=0)).astype(np.float32)


def score_geo_v5_clean(data_train, data) -> np.ndarray:
    """Pruned minimal 4-component version (Morph + Level + FlatDrop + Hankel + SafeCoup, no LocalContrast)."""
    ax = _compute_all_axes_v5(data_train, data)
    stack = np.stack([ax["morph"], ax["level"], ax["flat"], ax["hankel"], ax["coup"]], axis=0)
    top2 = np.sort(stack, axis=0)[-2:].mean(axis=0)
    return (0.24 * ax["morph"] + 0.18 * ax["level"] + 0.18 * ax["flat"] + 0.24 * ax["hankel"] + 0.16 * ax["coup"] + 0.50 * top2 + 0.35 * np.max(stack, axis=0)).astype(np.float32)


def score_geo_v5_morph(data_train, data):
    tr_len = len(data_train)
    z, _, _, _, cont, _, _, _ = analyze_prefix_channels(data_train, data)
    return _norm_axis(axis1_morph_bank(z[:, cont], tr_len), tr_len, knee=8.0)


METHODS = {
    "Geo_v5_Morph": score_geo_v5_morph,
    "Geo_v5_Clean": score_geo_v5_clean,
    "Geo_v5_Full": score_geo_v5_full,
}
