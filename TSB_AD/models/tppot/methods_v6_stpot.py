#!/usr/bin/env python3
from __future__ import annotations
"""
v6: PrismAD-STPOT & NeuroPrism-STPOT
    Stationarity-Trusted Peaks-Over-Threshold (ST-POT) Multi-Physics Time Series Anomaly Detection.

Zero leakage: ALL channel normalizers, SVD/Hankel bases, precision matrices, neural weights,
memory banks, and POT upper-tail scales are estimated strictly from `data_train` (plus
unsupervised test-bulk stationarity diagnostics & strictly causal local history; zero labels).

Core Contributions:
  1. Disentangled Multi-Physics Detector Bank (6 zero-training GPU axes + 1 fast FP32 neural axis):
     - A1 (`Morph`): Period-adaptive dual-resolution waveform morphology bank (standardized
       mean-centered + RevIN + spectral + DiffZ GPU kNN).
     - A2 (`Level`): Multi-scale level-sensitive joint + sparse per-channel stats bank.
     - A3 (`FlatDrop`): Multi-scale rolling `log_std` variance-collapse detector (frozen/quiet attacks).
     - A4 (`Hankel`): All-channel dormant-safe exponential-tap Hankel subspace L2 residual.
     - A5 (`Coupling`): R^2-gated all-active graphical precision LOO + local correlation bank.
     - A6 (`LocalContrast`): Strictly causal recent-history dissimilarity (drifting regimes).
     - A7 (`ChannelMAE-v3`, optional neural branch): Pure FP32 period-adaptive masked channel
       Transformer + latent PatchCore kNN (with single-channel C_eff==1 temporal-patch fix!).
  2. Stationarity-Trusted Peaks-Over-Threshold (`ST-POT`) Calibration & Fusion:
     - Replaces Gaussian body calibration (median/IQR) with prefix upper-tail POT exceedance
       above `u = Q95_train` scaled by `max(Q99.5_train - u, test_bulk_inflation)`.
     - Automatically downweights axes suffering benign non-stationary regime drift via
       unsupervised prefix-to-test bulk consistency `trust = exp(-drift_stat / tau)`.
"""
import math
import numpy as np
import torch
import torch.nn as nn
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
    axis2_level_and_flatline_bank,
    axis3_r2_gated_coupling,
    get_device,
    gpu_knn_dist,
    robust_prefix_cal,
    sparse_pool,
    _map_strided_windows_to_points,
    _prefix_svd_compress,
)
from .methods_v4 import (
    MultiScaleChannelEncoderV2,
    ChannelMAEV2,
    axis5_local_causal_contrast,
    drift_recenter,
)
from .methods_v5 import (
    axis2_flatdrop_only,
    axis3_hankel_pca99,
    _safe_prefix_period,
)


# ==============================================================================
# Axis 1 (Fixed): Standardized Dual-Resolution Period-Adaptive Morphology Bank
# ==============================================================================
def axis1_morph_bank_v6(z_cont: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
    """
    Fixes v5's unstandardized `rawc_list` bug (which hurt high-C OPPORTUNITY) by
    prefix-standardizing BOTH RevIN and mean-centered waveform descriptors!
    """
    dev = get_device()
    T, Ca = z_cont.shape
    Za = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    Z_rep = _prefix_svd_compress(Za, tr_len, max_dim=20)
    R = Z_rep.shape[1]

    p = _safe_prefix_period(z_cont, tr_len)
    raw_scales = [max(16, p // 2), p, min(256, max(64, p * 2)), 64]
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
                win = Z_rep[idx]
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

        f_rev_all = np.concatenate(revin_list, axis=0)
        mu = np.median(f_rev_all[:n_tr_sub], axis=0)
        sd = np.std(f_rev_all[:n_tr_sub], axis=0) + 1e-5
        f_rev_all = np.clip((f_rev_all - mu) / sd, -15.0, 15.0).astype(np.float32)
        d_l2 = gpu_knn_dist(f_rev_all, n_tr_sub, k=k, max_bank=6144, metric="euclidean")
        d_cos = gpu_knn_dist(f_rev_all, n_tr_sub, k=k, max_bank=6144, metric="cosine")
        d_rev = 0.5 * robust_prefix_cal(d_l2, n_tr_sub) + 0.5 * robust_prefix_cal(d_cos, n_tr_sub)

        # Prefix-standardized mean-centered waveform kNN (safe for high-C + preserves ECG beat contrast!)
        f_rc_all = np.concatenate(rawc_list, axis=0)
        mu_c = np.median(f_rc_all[:n_tr_sub], axis=0)
        sd_c = np.std(f_rc_all[:n_tr_sub], axis=0) + 1e-5
        f_rc_all = np.clip((f_rc_all - mu_c) / sd_c, -15.0, 15.0).astype(np.float32)
        d_rc = robust_prefix_cal(gpu_knn_dist(f_rc_all, n_tr_sub, k=min(3, k), max_bank=6144, metric="euclidean"), n_tr_sub)

        d_comb = 0.55 * d_rev + 0.45 * d_rc
        pt = _map_strided_windows_to_points(starts, d_comb, w, T)
        per_scale.append(robust_prefix_cal(pt, tr_len))

    s_shape = 0.55 * np.mean(per_scale, axis=0) + 0.45 * np.max(per_scale, axis=0)
    d1 = np.abs(np.diff(z_cont, axis=0, prepend=z_cont[:1]))
    d1_cal = robust_prefix_cal(d1, tr_len)
    s_diff = robust_prefix_cal(maximum_filter1d(sparse_pool(d1_cal), max(1, min(p // 2, 32))), tr_len)
    return (0.85 * robust_prefix_cal(s_shape, tr_len) + 0.15 * asinh_compress(s_diff, 4.0)).astype(np.float32)


# ==============================================================================
# Axis 7: Pure-FP32 Period-Adaptive Masked ChannelMAE-v3 (Fixes C_eff==1 & AMP!)
# ==============================================================================
def score_channel_mae_v3(data_train: np.ndarray, data: np.ndarray, epochs: int = 25, d_model: int = 64, seed: int = 2024) -> np.ndarray:
    """
    Pure FP32 Period-Adaptive ChannelMAE-v3:
      - Zero FP16 overflow (pure FP32 on T4 takes only ~2-4s/series!).
      - Fixes C_eff == 1 (e.g. 011_MSL with 1 continuous channel) by applying random temporal
        span masking during training and evaluating latent PatchCore kNN cleanly (no unmasked
        identity collapse!).
      - Uses prefix-only period estimation `find_length_rank(z[:tr_len, cont[0]])` (zero leakage!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = get_device()
    tr_len = len(data_train)
    T = len(data)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    if len(cont) == 0:
        return np.zeros(T, dtype=np.float32)

    Za = torch.as_tensor(z[:, cont], dtype=torch.float32, device=dev)
    if Za.shape[1] > 32:
        Za = _prefix_svd_compress(Za, tr_len, max_dim=31)
    C_eff = Za.shape[1]

    p = _safe_prefix_period(z[:, cont], tr_len)
    w = max(48, min(192, p))
    w = min(w, max(16, tr_len // 4))
    n_win = T - w + 1
    n_tr_win = max(1, tr_len - w + 1)
    if n_tr_win < 16:
        return np.zeros(T, dtype=np.float32)

    n_train_samples = min(n_tr_win, 4096)
    tr_starts = np.linspace(0, n_tr_win - 1, n_train_samples).round().astype(np.int64)
    idx_tr = torch.as_tensor(tr_starts[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
    X_tr = Za[idx_tr].permute(0, 2, 1).contiguous()  # (N_tr, C_eff, w)

    model = ChannelMAEV2(num_channels=C_eff, d_model=d_model, n_heads=4, n_layers=2, n_bins=16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mask_ratio = 0.35 if C_eff >= 3 else 0.50

    model.train()
    N_tr = X_tr.shape[0]
    bs = 128
    for _ in range(epochs):
        perm = torch.randperm(N_tr, device=dev)
        for s in range(0, N_tr, bs):
            xb = X_tr[perm[s : s + bs]]
            B = xb.shape[0]
            tgt = model.make_targets(xb)
            if C_eff >= 2:
                rnd = torch.rand((B, C_eff), device=dev)
                n_m = max(1, min(C_eff - 1, int(round(C_eff * mask_ratio))))
                _, top_i = torch.topk(rnd, k=n_m, dim=1)
                cmask = torch.zeros((B, C_eff), dtype=torch.bool, device=dev)
                cmask.scatter_(1, top_i, True)
                xb_in = xb
            else:
                # Single continuous channel: mask a random 30% temporal block so encoder learns real dynamics!
                cmask = None
                xb_in = xb.clone()
                span = max(4, int(round(0.30 * w)))
                st_m = torch.randint(0, w - span + 1, (B,), device=dev)
                t_grid = torch.arange(w, device=dev).view(1, w)
                tmask = (t_grid >= st_m.unsqueeze(1)) & (t_grid < (st_m + span).unsqueeze(1))
                xb_in = xb_in.masked_fill(tmask.unsqueeze(1), 0.0)

            opt.zero_grad(set_to_none=True)
            pred, _ = model(xb_in, ch_mask=cmask)
            if cmask is not None:
                err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
                m_f = cmask.float()
                loss = 0.80 * (err * m_f).sum() / m_f.sum().clamp_min(1.0) + 0.20 * (err * (1.0 - m_f)).sum() / (1.0 - m_f).sum().clamp_min(1.0)
            else:
                loss = F.smooth_l1_loss(pred, tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    stride = max(1, w // 10, n_win // 16000)
    starts = np.arange(0, n_win, stride)
    n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))

    n_parts = min(C_eff, 4) if C_eff >= 2 else 1
    part_masks = []
    if C_eff >= 2:
        for p_idx in range(n_parts):
            pm = torch.zeros((1, C_eff), dtype=torch.bool, device=dev)
            pm[0, p_idx::n_parts] = True
            part_masks.append(pm)

    model.eval()
    N_sub = len(starts)
    err_ch_all = np.zeros((N_sub, C_eff), dtype=np.float32)
    emb_all = np.empty((N_sub, d_model * 2), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, N_sub, 256):
            sb = starts[s : s + 256]
            idx = torch.as_tensor(sb[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
            xb = Za[idx].permute(0, 2, 1).contiguous()
            B = xb.shape[0]
            tgt = model.make_targets(xb)
            pred_u, emb = model(xb, ch_mask=None)
            emb_all[s : s + B] = emb.cpu().numpy()
            if C_eff >= 2:
                rec_err = torch.zeros((B, C_eff), device=dev, dtype=torch.float32)
                for pm in part_masks:
                    cm = pm.expand(B, -1)
                    pred_m, _ = model(xb, ch_mask=cm)
                    e_m = (pred_m - tgt).pow(2).mean(dim=-1)
                    rec_err = torch.where(cm, e_m, rec_err)
                err_ch_all[s : s + B] = rec_err.cpu().numpy()
            else:
                # Temporal-masked reconstruction for single continuous channel (center 30% masked)
                xb_m = xb.clone()
                m0, m1 = int(0.35 * w), int(0.65 * w)
                xb_m[:, :, m0:m1] = 0.0
                pred_m, _ = model(xb_m, ch_mask=None)
                err_ch_all[s : s + B] = (pred_m - tgt).pow(2).mean(dim=-1).cpu().numpy()

    with torch.no_grad():
        tgt_var_tr = model.make_targets(X_tr).var(dim=0, unbiased=False).mean(dim=-1).clamp_min(1e-5).cpu().numpy()
    r2_n = np.clip(1.0 - np.mean(err_ch_all[:n_tr_sub], axis=0) / tgt_var_tr, 0.0, 1.0)
    w_r2 = r2_n ** 2
    w_r2 = w_r2 / (np.mean(w_r2) + 1e-6) if float(np.max(r2_n)) > 0.20 else np.ones(C_eff, dtype=np.float32)

    err_cal = asinh_compress(robust_prefix_cal(err_ch_all, n_tr_sub), scale=3.0)
    err_w = err_cal * w_r2[None, :]
    k_top = max(1, min(C_eff, max(2, int(round(math.sqrt(C_eff))))))
    part = np.partition(err_w, C_eff - k_top, axis=1)[:, C_eff - k_top :]
    s_rec_win = 0.55 * np.mean(part, axis=1) + 0.45 * (np.sum(err_w, axis=1) / (np.sum(w_r2) + 1e-6))
    s_rec_pt = robust_prefix_cal(_map_strided_windows_to_points(starts, s_rec_win, w, T), tr_len)

    mu_e = np.median(emb_all[:n_tr_sub], axis=0)
    sd_e = np.std(emb_all[:n_tr_sub], axis=0) + 1e-5
    emb_n = np.clip((emb_all - mu_e) / sd_e, -15.0, 15.0).astype(np.float32)
    d_cos = gpu_knn_dist(emb_n, n_tr_sub, k=5, max_bank=4096, metric="cosine")
    d_l2 = gpu_knn_dist(emb_n, n_tr_sub, k=5, max_bank=4096, metric="euclidean")
    d_lat = 0.5 * robust_prefix_cal(d_cos, n_tr_sub) + 0.5 * robust_prefix_cal(d_l2, n_tr_sub)
    s_lat_pt = robust_prefix_cal(_map_strided_windows_to_points(starts, d_lat, w, T), tr_len)

    return (0.45 * s_rec_pt + 0.55 * s_lat_pt).astype(np.float32)


# ==============================================================================
# Core Theoretical Engine: Stationarity-Trusted Peaks-Over-Threshold (ST-POT)
# ==============================================================================
def st_pot_calibrate_and_fuse(
    axes_dict: dict,
    tr_len: int,
    q_u: float = 95.0,
    q_hi: float = 99.5,
    drift_tau: float = 2.0,
    knee: float = 6.0,
    w_max: float = 0.50,
) -> np.ndarray:
    """
    Stationarity-Trusted Peaks-Over-Threshold (ST-POT) Multi-Axis Fusion.
    100% unsupervised (zero labels), strictly anchored to prefix `[:tr_len]`.
    """
    z_list, w_list = [], []
    for _, raw in axes_dict.items():
        x = np.nan_to_num(np.asarray(raw, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).copy()
        x_tr = x[:tr_len]
        has_test = tr_len < len(x) - 10
        x_te = x[tr_len:] if has_test else x

        q25_tr, q50_tr, q75_tr, q80_tr, u_tr, qhi_tr = np.percentile(x_tr, [25.0, 50.0, 75.0, 80.0, q_u, q_hi])
        iqr_tr = max((q75_tr - q25_tr) / 1.349, float(np.std(x_tr)) * 0.2, 1e-5)
        span_tr = max(u_tr - q50_tr, iqr_tr)

        q25_te, q50_te = np.percentile(x_te, [25.0, 50.0])
        bulk_shift = max(0.0, q50_te - q50_tr) / span_tr
        q25_shift = max(0.0, q25_te - q25_tr) / span_tr
        drift_stat = 0.5 * bulk_shift + 0.5 * q25_shift
        trust = 0.15 + 0.85 * math.exp(-drift_stat / drift_tau)

        if has_test and (q25_te - q25_tr) > 0.3 * iqr_tr:
            x[tr_len:] -= (q25_te - q25_tr)
            x_te = x[tr_len:]

        sig_pot = max(qhi_tr - u_tr, 0.005 * span_tr, 1e-5)
        if has_test:
            q50_te2, q80_te = np.percentile(x_te, [50.0, 80.0])
            te_bulk = max(0.0, (q80_te - q50_te2) - (q80_tr - q50_tr))
            sig_pot = max(sig_pot, 0.5 * te_bulk)

        z_body = np.clip((x - q50_tr) / span_tr, -0.5, 1.0)
        z_pot = np.maximum(x - u_tr, 0.0) / sig_pot
        if knee is not None:
            z_pot = knee * np.arcsinh(z_pot / knee)
        z = (z_body + z_pot) * trust
        z_list.append(z)
        w_list.append(trust)

    Z = np.stack(z_list, axis=0)
    W = np.array(w_list, dtype=np.float64)
    W = W / (W.sum() + 1e-8)
    w_mean = (W[:, None] * Z).sum(axis=0)
    return ((1.0 - w_max) * w_mean + w_max * Z.max(axis=0)).astype(np.float32)


def _extract_geo_axes_v6(data_train: np.ndarray, data: np.ndarray) -> dict:
    tr_len = len(data_train)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    zc = z[:, cont]
    a_morph = axis1_morph_bank_v6(zc, tr_len)
    a_lev = axis2_level_and_flatline_bank(zc, tr_len)
    a_flat = axis2_flatdrop_only(x_raw, cont, tr_len)
    a_hkl_raw = axis3_hankel_pca99(x_raw, tr_len)
    a_hkl = (np.sign(a_hkl_raw) * np.sqrt(np.abs(a_hkl_raw))).astype(np.float32)
    a_coup = axis3_r2_gated_coupling(z_std, act, cont, tr_len) if len(act) >= 2 else a_morph
    a_loc = axis5_local_causal_contrast(zc, tr_len)
    return {
        "morph": a_morph,
        "lev": a_lev,
        "flat": a_flat,
        "hkl": a_hkl,
        "coup": a_coup,
        "loc": a_loc,
    }


def score_prism_stpot(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Pure Zero-Training PrismAD-STPOT (6 orthogonal physical axes + ST-POT calibration)."""
    axes = _extract_geo_axes_v6(data_train, data)
    return st_pot_calibrate_and_fuse(axes, len(data_train))


def score_neuroprism_stpot(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    """NeuroPrism-STPOT: 6 physical axes + Pure-FP32 Period-Adaptive ChannelMAE-v3 under ST-POT!"""
    axes = _extract_geo_axes_v6(data_train, data)
    axes["cmae"] = score_channel_mae_v3(data_train, data)
    return st_pot_calibrate_and_fuse(axes, len(data_train))


METHODS = {
    "ChannelMAE_v3": score_channel_mae_v3,
    "PrismAD_STPOT": score_prism_stpot,
    "NeuroPrism_STPOT": score_neuroprism_stpot,
}
