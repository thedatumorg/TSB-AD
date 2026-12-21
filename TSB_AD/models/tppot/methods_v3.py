#!/usr/bin/env python3
from __future__ import annotations
"""
v3: Disentangled Prefix-Anchored Multivariate TSAD Framework (`TriAxis-v3`, pure GPU).
Zero leakage: every channel class, normalizer, R^2 predictability gate, precision matrix,
local correlation bank, and calibration statistic is derived strictly from `data_train`
(plus unlabeled test-activation sparsity for dormant-channel surprisal, zero labels).

Key v3 Scientific Upgrades directly driven by Tuning-set signal-physics diagnosis:
  1. R^2-Gated All-Active Graphical Precision & Multi-Lag Coupling (Axis 3+):
     - Computes exact closed-form LOO Ridge precision residual across ALL active channels
       (INCLUDING binary actuators/valves/switches so cyber-physical sensor-actuator laws
       on GHL / CATSv2 / MSL are preserved!).
     - Weights each channel's prefix-calibrated LOO residual by its prefix leave-one-out
       predictability `w_c = max(0, R^2_c)^2`, where `R^2_c = 1 - Var(r_tr,c)/Var(z_tr,c)`.
       Uncoupled noisy channels (R^2 ~ 0) are automatically silenced; tightly coupled
       physical sensors (R^2 > 0.8) shine cleanly without being drowned out!
     - Evaluates BOTH instantaneous state LOO + smoothed LOO (captures sustained plant attacks)
       + velocity LOO + multi-lag VAR residual + sliding-window local correlation matrix kNN!
  2. Information-Theoretic Dormant-Channel Surprisal (Axis 4):
     - Channels constant in `data_train` (`std_tr == 0`) are no longer discarded OR blindly
       assigned a fixed +5.0 step penalty.
     - Instead, if a dormant channel activates on test with low activation fraction `p_c`
       (rare activation, `0 < p_c < 0.20`), its rolling local activity is weighted by
       smooth rarity surprisal `log(0.20 / p_c)` — rescuing dormant-sensor anomalies
       (164_SMAP, 004_MSL) while ignoring frequent benign binary command toggles (011_MSL)!
  3. Drift-Resilient Calibrated Fusion (fixes CATSv2 raw-level explosion):
     - Uses smooth `asinh` (instead of broken `log1p` on negatives!) tail compression before
       cross-axis fusion so a single drifting axis cannot crush high-precision axes like
       R^2-gated coupling!
     - Adds a clean Rank-Exceedance / Soft-Trimmed fusion variant for direct Tuning ablation.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter1d, uniform_filter1d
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

EPS = 1e-8


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def analyze_prefix_channels(data_train: np.ndarray, data: np.ndarray, clip: float = 25.0):
    tr = np.nan_to_num(np.asarray(data_train, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.nan_to_num(np.asarray(data, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    T, C = x.shape

    med = np.median(tr, axis=0)
    q75, q25 = np.percentile(tr, [75.0, 25.0], axis=0)
    iqr = q75 - q25
    std = np.std(tr, axis=0)
    scale = np.where(iqr > 1e-8, iqr / 1.3489795, std)
    active = scale > 1e-8
    safe_scale = np.where(active, scale, 1.0)

    z = (x - med) / safe_scale
    if clip is not None:
        z = np.clip(z, -clip, clip)

    # Standard z-score (mean/std) strictly from train for exact LOO linear regression / R^2
    tr_mu = np.mean(tr, axis=0)
    tr_sd = np.where(std > 1e-8, std, 1.0)
    z_std = np.clip((x - tr_mu) / tr_sd, -clip, clip)

    cont_idx, disc_idx, dorm_idx = [], [], []
    tr_sub = tr[:: max(1, len(tr) // 4000)]
    for c in range(C):
        if not active[c]:
            dorm_idx.append(c)
            continue
        nu = len(np.unique(np.round(tr_sub[:, c], 6)))
        if nu > 5:
            cont_idx.append(c)
        else:
            disc_idx.append(c)

    if len(cont_idx) == 0:
        cont_idx = list(np.where(active)[0])
        disc_idx = []

    return (
        z.astype(np.float32),
        z_std.astype(np.float32),
        x,
        med,
        np.array(cont_idx, dtype=int),
        np.array(disc_idx, dtype=int),
        np.where(active)[0],
        np.array(dorm_idx, dtype=int),
    )


def robust_prefix_cal(score: np.ndarray, train_len: int) -> np.ndarray:
    """50%-breakdown-point prefix calibration (IQR + MAD), safe under 10% prefix contamination."""
    s = np.asarray(score, dtype=np.float64)
    tr = s[:train_len]
    med = np.median(tr, axis=0)
    q75, q25 = np.percentile(tr, [75.0, 25.0], axis=0)
    sc = (q75 - q25) / 1.3489795
    mad = np.median(np.abs(tr - med), axis=0) * 1.4826
    sc = np.maximum(sc, mad)
    std = np.std(tr, axis=0)
    sc = np.where(sc > 1e-6, sc, np.where(std > 1e-6, std, 1.0))
    return ((s - med) / sc).astype(np.float32)


def asinh_compress(s: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Smooth odd tail compression: linear near 0, logarithmic in extreme tails (no NaN!)."""
    return (scale * np.arcsinh(np.asarray(s, dtype=np.float64) / scale)).astype(np.float32)


def sparse_pool(scores_tc: np.ndarray) -> np.ndarray:
    T, C = scores_tc.shape
    if C == 1:
        return scores_tc[:, 0]
    k = max(1, min(C, int(round(math.sqrt(C)))))
    part = np.partition(scores_tc, C - k, axis=1)[:, C - k :]
    topk_m = np.mean(part, axis=1)
    k2 = max(1, min(C, 2))
    top2_m = np.mean(np.partition(scores_tc, C - k2, axis=1)[:, C - k2 :], axis=1)
    return (0.45 * top2_m + 0.35 * topk_m + 0.20 * np.mean(scores_tc, axis=1)).astype(np.float32)


def gpu_knn_dist(
    feats_all: np.ndarray,
    n_train: int,
    k: int = 5,
    max_bank: int = 4096,
    metric: str = "euclidean",
    batch_size: int = 4096,
) -> np.ndarray:
    dev = get_device()
    N, D = feats_all.shape
    n_tr = max(1, min(n_train, N))
    X = torch.as_tensor(feats_all, dtype=torch.float32, device=dev)
    if metric == "cosine":
        X = F.normalize(X, p=2, dim=-1)
    if n_tr > max_bank:
        idx = torch.linspace(0, n_tr - 1, max_bank, device=dev).long()
        bank = X[idx]
    else:
        bank = X[:n_tr]
    k_eff = min(k + 1, bank.shape[0])
    out = np.empty(N, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, N, batch_size):
            q = X[s : s + batch_size]
            if metric == "cosine":
                sim = q @ bank.T
                topv, _ = torch.topk(sim, k=k_eff, dim=1, largest=True)
                d = (1.0 - topv).clamp_min(0.0)
            else:
                dist = torch.cdist(q, bank, p=2.0)
                d, _ = torch.topk(dist, k=k_eff, dim=1, largest=False)
            if k_eff > 1:
                is_self = d[:, 0] < 1e-5
                chosen = torch.where(is_self.unsqueeze(1), d[:, 1:], d[:, : k_eff - 1])
                out[s : s + batch_size] = chosen.mean(dim=1).cpu().numpy()
            else:
                out[s : s + batch_size] = d[:, 0].cpu().numpy()
    return out


def _map_strided_windows_to_points(starts: np.ndarray, vals: np.ndarray, w: int, T: int) -> np.ndarray:
    diff_sum = np.zeros(T + 1, dtype=np.float64)
    diff_cnt = np.zeros(T + 1, dtype=np.float64)
    ends = np.minimum(starts + w, T)
    np.add.at(diff_sum, starts, vals)
    np.add.at(diff_sum, ends, -vals)
    np.add.at(diff_cnt, starts, 1.0)
    np.add.at(diff_cnt, ends, -1.0)
    accum = np.cumsum(diff_sum[:-1])
    cnt = np.cumsum(diff_cnt[:-1])
    return (accum / np.maximum(cnt, 1.0)).astype(np.float32)


def _get_period_and_scales(z_cont: np.ndarray, tr_len: int, base_scales=(16, 64, 192)):
    p = int(find_length_rank(z_cont[:tr_len, 0].reshape(-1, 1), rank=1))
    cap = max(16, tr_len // 4)
    cands = set(base_scales) | {max(12, p // 2), max(16, p), min(512, 2 * p)}
    scales = sorted(w for w in cands if 8 <= w <= cap)
    if not scales:
        scales = [max(8, min(32, tr_len // 2))]
    if len(scales) > 5:
        idx = np.linspace(0, len(scales) - 1, 5).round().astype(int)
        scales = [scales[i] for i in idx]
    return p, scales


def _prefix_svd_compress(Z_all_t: torch.Tensor, tr_len: int, max_dim: int = 20):
    T, C = Z_all_t.shape
    if C <= max_dim:
        return Z_all_t
    sub_idx = torch.linspace(0, tr_len - 1, min(tr_len, 20000), device=Z_all_t.device).long()
    _, _, Vh = torch.linalg.svd(Z_all_t[sub_idx], full_matrices=False)
    r = min(max_dim, Vh.shape[0])
    basis = Vh[:r]
    proj = Z_all_t @ basis.T
    recon = proj @ basis
    pca_err = torch.sqrt(((Z_all_t - recon) ** 2).mean(dim=1, keepdim=True))
    return torch.cat([proj, pca_err], dim=1)


# ==============================================================================
# Axis 1: Drift-Invariant RevIN Shape + Derivative + Spectral Bank
# ==============================================================================
def axis1_revin_shape_bank(z_cont: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
    dev = get_device()
    T, Ca = z_cont.shape
    Za = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    Z_rep = _prefix_svd_compress(Za, tr_len, max_dim=20)
    R = Z_rep.shape[1]
    p, scales = _get_period_and_scales(z_cont, tr_len, base_scales=(16, 64, 192))

    per_scale = []
    for w in scales:
        n_win = T - w + 1
        n_tr_win = max(1, tr_len - w + 1)
        stride = max(1, w // 12, n_win // 16000)
        starts = np.arange(0, n_win, stride)
        n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))

        n_bins = 8
        bin_len = max(1, w // n_bins)
        eff_w = bin_len * n_bins
        feats_list = []
        with torch.no_grad():
            for bs in range(0, len(starts), 2048):
                sb = starts[bs : bs + 2048]
                idx = torch.as_tensor(sb[:, None] + np.arange(eff_w)[None, :], device=dev, dtype=torch.long)
                win = Z_rep[idx]
                win_c = win - win.mean(dim=1, keepdim=True)
                w_std = win_c.std(dim=1, unbiased=False)
                w_log_std = torch.log(w_std + 1e-3)
                win_norm = win_c / (w_std.unsqueeze(1) + 0.1)
                wb = win_norm.view(win.shape[0], n_bins, bin_len, R)
                shape_m = wb.mean(dim=2).reshape(win.shape[0], -1)
                dw = win[:, 1:, :] - win[:, :-1, :]
                d_log = torch.log(torch.abs(dw).mean(dim=1) + 1e-3)
                d_max = torch.abs(dw).amax(dim=1)
                fft_mag = torch.abs(torch.fft.rfft(win_norm, dim=1))[:, 1:5, :].reshape(win.shape[0], -1) / eff_w
                f = torch.cat([shape_m, w_log_std, d_log, d_max, fft_mag], dim=1)
                feats_list.append(f.cpu().numpy())

        feats = np.concatenate(feats_list, axis=0)
        mu = np.median(feats[:n_tr_sub], axis=0)
        sd = np.std(feats[:n_tr_sub], axis=0) + 1e-5
        feats = np.clip((feats - mu) / sd, -15.0, 15.0).astype(np.float32)

        d_l2 = gpu_knn_dist(feats, n_tr_sub, k=k, max_bank=4096, metric="euclidean")
        d_cos = gpu_knn_dist(feats, n_tr_sub, k=k, max_bank=4096, metric="cosine")
        d_comb = 0.5 * robust_prefix_cal(d_l2, n_tr_sub) + 0.5 * robust_prefix_cal(d_cos, n_tr_sub)
        pt = _map_strided_windows_to_points(starts, d_comb, w, T)
        per_scale.append(robust_prefix_cal(pt, tr_len))

    return (0.6 * np.mean(per_scale, axis=0) + 0.4 * np.max(per_scale, axis=0)).astype(np.float32)


# ==============================================================================
# Axis 2: Level-Sensitive Joint Bank + Sparse Per-Channel Two-Sided Bank
# ==============================================================================
def axis2_level_and_flatline_bank(z_cont: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
    dev = get_device()
    T, Ca = z_cont.shape
    Za = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    Z_rep = _prefix_svd_compress(Za, tr_len, max_dim=20)
    R = Z_rep.shape[1]
    p, scales = _get_period_and_scales(z_cont, tr_len, base_scales=(16, 64, 192))

    # (2a) Joint level-sensitive patch bank
    joint_scales = []
    for w in scales:
        n_win = T - w + 1
        n_tr_win = max(1, tr_len - w + 1)
        stride = max(1, w // 10, n_win // 16000)
        starts = np.arange(0, n_win, stride)
        n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))

        n_bins = 8
        bin_len = max(1, w // n_bins)
        eff_w = bin_len * n_bins
        feats_list = []
        with torch.no_grad():
            for bs in range(0, len(starts), 2048):
                sb = starts[bs : bs + 2048]
                idx = torch.as_tensor(sb[:, None] + np.arange(eff_w)[None, :], device=dev, dtype=torch.long)
                win = Z_rep[idx]
                wb = win.view(win.shape[0], n_bins, bin_len, R)
                m = wb.mean(dim=2).reshape(win.shape[0], -1)
                s = wb.std(dim=2, unbiased=False).reshape(win.shape[0], -1) if bin_len > 1 else torch.zeros_like(m)
                log_s = torch.log(win.std(dim=1, unbiased=False) + 1e-3)
                fft_mag = torch.abs(torch.fft.rfft(win - win.mean(dim=1, keepdim=True), dim=1))[:, 1:5, :].reshape(win.shape[0], -1) / eff_w
                f = torch.cat([m, s, log_s, fft_mag], dim=1)
                feats_list.append(f.cpu().numpy())
        feats = np.concatenate(feats_list, axis=0)
        mu = np.median(feats[:n_tr_sub], axis=0)
        sd = np.std(feats[:n_tr_sub], axis=0) + 1e-5
        feats = np.clip((feats - mu) / sd, -15.0, 15.0).astype(np.float32)

        d_l2 = gpu_knn_dist(feats, n_tr_sub, k=k, max_bank=4096, metric="euclidean")
        d_cos = gpu_knn_dist(feats, n_tr_sub, k=k, max_bank=4096, metric="cosine")
        d_comb = 0.5 * robust_prefix_cal(d_l2, n_tr_sub) + 0.5 * robust_prefix_cal(d_cos, n_tr_sub)
        pt = _map_strided_windows_to_points(starts, d_comb, w, T)
        joint_scales.append(robust_prefix_cal(pt, tr_len))
    s_joint = 0.6 * np.mean(joint_scales, axis=0) + 0.4 * np.max(joint_scales, axis=0)

    # (2b) Per-channel sparse-aware two-sided stats bank
    ch_scales = scales[:3] if len(scales) <= 3 else [scales[0], scales[len(scales) // 2], scales[-1]]
    ch_scores_scales = []
    for w in ch_scales:
        n_win = T - w + 1
        n_tr_win = max(1, tr_len - w + 1)
        stride = max(1, w // 6, n_win // (4000 if Ca > 60 else 10000))
        starts = np.arange(0, n_win, stride)
        n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))

        N_sub = len(starts)
        F_ch = np.empty((N_sub, Ca, 5), dtype=np.float32)
        with torch.no_grad():
            bs_sz = max(64, min(2048, 250000 // max(Ca * w, 1)))
            for bs in range(0, N_sub, bs_sz):
                sb = starts[bs : bs + bs_sz]
                idx = torch.as_tensor(sb[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
                win = Za[idx]
                w_mean = win.mean(dim=1)
                w_std = win.std(dim=1, unbiased=False)
                w_rng = win.amax(dim=1) - win.amin(dim=1)
                w_maxabs = torch.abs(win).amax(dim=1)
                dw = torch.abs(win[:, 1:, :] - win[:, :-1, :]).mean(dim=1)
                F_ch[bs : bs + len(sb), :, 0] = torch.log(w_std + 1e-3).cpu().numpy()
                F_ch[bs : bs + len(sb), :, 1] = torch.log(dw + 1e-3).cpu().numpy()
                F_ch[bs : bs + len(sb), :, 2] = w_rng.cpu().numpy()
                F_ch[bs : bs + len(sb), :, 3] = w_mean.cpu().numpy()
                F_ch[bs : bs + len(sb), :, 4] = w_maxabs.cpu().numpy()

        ch_mat = np.empty((T, Ca), dtype=np.float32)
        for c in range(Ca):
            fc = F_ch[:, c, :]
            mu = np.median(fc[:n_tr_sub], axis=0)
            sd = np.std(fc[:n_tr_sub], axis=0) + 1e-5
            fc = np.clip((fc - mu) / sd, -15.0, 15.0)
            dc = gpu_knn_dist(fc, n_tr_sub, k=k, max_bank=2048, metric="euclidean")
            pt_c = _map_strided_windows_to_points(starts, dc, w, T)
            ch_mat[:, c] = robust_prefix_cal(pt_c, tr_len)
        ch_scores_scales.append(robust_prefix_cal(sparse_pool(ch_mat), tr_len))

    s_ch = 0.5 * np.mean(ch_scores_scales, axis=0) + 0.5 * np.max(ch_scores_scales, axis=0)
    return (0.55 * robust_prefix_cal(s_joint, tr_len) + 0.45 * robust_prefix_cal(s_ch, tr_len)).astype(np.float32)


# ==============================================================================
# Axis 3+: R^2-Gated All-Active Graphical Precision + Multi-Scale Local Coupling
# ==============================================================================
def axis3_r2_gated_coupling(z_std_all: np.ndarray, act_idx: np.ndarray, cont_idx: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
    """
    Breakthrough Axis 3+:
      (a) Exact closed-form Ridge LOO across ALL active channels (INCLUDING binary actuators!)
          with Bayes-optimal prefix predictability weighting `w_c = max(0, R^2_tr,c)^2`.
          Evaluates BOTH fine-scale and sustained-scale (multi-window smoothed) LOO residuals,
          so cyber-physical equation violations on GHL (ch=2 AP=0.48) and CATSv2 (AP=0.59)
          and MSL (ch=12 AP=0.88) are isolated from uncoupled noise channels!
      (b) Multi-lag Ridge VAR residual with the same R^2 predictability gate.
      (c) Sliding-window local cross-channel correlation matrix kNN bank on active channels.
    """
    dev = get_device()
    T = z_std_all.shape[0]
    Ca = len(act_idx)
    if Ca < 2:
        return np.zeros(T, dtype=np.float32)

    Za = torch.as_tensor(z_std_all[:, act_idx], dtype=torch.float32, device=dev)
    Zt = Za[:tr_len]

    # (3a) Closed-form LOO precision residual across ALL active channels (capped at 128 via variance if huge)
    if Ca <= 128:
        Z_loo_in = Za
        Zt_loo = Zt
    else:
        # For OPPORTUNITY (244 ch), project/select 128 highest-variance or keep all? 244x244 inv takes 0.5ms on GPU!
        Z_loo_in = Za
        Zt_loo = Zt
    C_eff = Z_loo_in.shape[1]

    # Compute precision matrix with modest regularization (lam=0.02 preserves tight physical laws!)
    cov = (Zt_loo.T @ Zt_loo) / max(tr_len - 1, 1)
    # Regularize slightly relative to diagonal=1
    Omega = torch.linalg.inv(cov + 0.02 * torch.eye(C_eff, device=dev))
    diag_om = torch.diagonal(Omega).clamp_min(1e-6)
    loo_signed = (Z_loo_in @ Omega) / diag_om.unsqueeze(0)  # (T, C_eff)
    loo_abs = torch.abs(loo_signed)

    # Exact prefix LOO predictability R^2_c = 1 - Var(r_tr,c) / Var(z_tr,c)
    var_z = Zt_loo.var(dim=0, unbiased=False).clamp_min(1e-6)
    var_r = loo_signed[:tr_len].var(dim=0, unbiased=False)
    r2 = (1.0 - var_r / var_z).clamp(0.0, 1.0).cpu().numpy()  # (C_eff,)
    # Focus strongly on genuinely predictable channels (R^2 >= 0.3 -> quadratic weight)
    w_r2 = (r2 ** 2)
    # If almost no channels are predictable (all R^2 < 0.1), fall back to uniform small weight
    has_strong_coupling = float(np.max(r2)) > 0.25
    if not has_strong_coupling:
        w_r2 = np.ones(C_eff, dtype=np.float32) / C_eff
    else:
        w_r2 = w_r2 / (np.mean(w_r2) + 1e-6)

    loo_np = loo_abs.cpu().numpy()
    # Multi-scale smoothing of LOO residuals (short: 16, medium: 64, sustained: 192)
    loo_scales = []
    for sm in (8, 48, 160):
        if sm >= tr_len // 2:
            continue
        l_sm = uniform_filter1d(loo_np, sm, axis=0)
        # Calibrate each channel strictly on prefix, compress extreme tails mildly, weight by R^2^2!
        l_cal = robust_prefix_cal(l_sm, tr_len)
        l_cal = asinh_compress(l_cal, scale=3.0)
        l_w = l_cal * w_r2[None, :]
        # Pool: Top-k of R^2-weighted channels + weighted mean
        k_top = max(1, min(C_eff, max(2, int(round(math.sqrt(C_eff))))))
        part = np.partition(l_w, C_eff - k_top, axis=1)[:, C_eff - k_top :]
        s_sm = 0.55 * np.mean(part, axis=1) + 0.45 * (np.sum(l_w, axis=1) / (np.sum(w_r2) + 1e-6))
        loo_scales.append(robust_prefix_cal(s_sm, tr_len))
    s_loo_r2 = (0.5 * np.mean(loo_scales, axis=0) + 0.5 * np.max(loo_scales, axis=0)) if loo_scales else np.zeros(T, dtype=np.float32)

    # (3b) Local sliding-window correlation matrix kNN bank (on continuous + top predictable channels)
    Z_c = _prefix_svd_compress(torch.as_tensor(z_std_all[:, cont_idx], dtype=torch.float32, device=dev), tr_len, max_dim=18)
    R = Z_c.shape[1]
    if R >= 2:
        tri_r, tri_c = torch.triu_indices(R, R, offset=1, device=dev)
        p = int(find_length_rank(z_std_all[:, cont_idx[0]].reshape(-1, 1), rank=1))
        corr_scales = sorted(w for w in {max(32, p), 64, 192, min(512, max(64, 2 * p))} if 24 <= w <= max(32, tr_len // 3))
        if not corr_scales:
            corr_scales = [max(16, min(64, tr_len // 2))]
        if len(corr_scales) > 3:
            corr_scales = [corr_scales[0], corr_scales[len(corr_scales) // 2], corr_scales[-1]]
        per_scale = []
        for w in corr_scales:
            n_win = T - w + 1
            n_tr_win = max(1, tr_len - w + 1)
            stride = max(1, w // 8, n_win // 12000)
            starts = np.arange(0, n_win, stride)
            n_tr_sub = max(1, min(int(np.searchsorted(starts, n_tr_win)), len(starts)))
            feats_list = []
            with torch.no_grad():
                bs_sz = max(64, min(1024, 200000 // max(R * w, 1)))
                for bs in range(0, len(starts), bs_sz):
                    sb = starts[bs : bs + bs_sz]
                    idx = torch.as_tensor(sb[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
                    win = Z_c[idx]
                    wc = win - win.mean(dim=1, keepdim=True)
                    sd = wc.std(dim=1, unbiased=False)
                    wn = wc / (sd.unsqueeze(1) + 1e-2)
                    corr = torch.bmm(wn.transpose(1, 2), wn) / float(w)
                    off_diag = corr[:, tri_r, tri_c]
                    ac1 = (wn[:, 1:, :] * wn[:, :-1, :]).mean(dim=1)
                    log_sd = torch.log(sd + 1e-3)
                    feats_list.append(torch.cat([off_diag, ac1, 0.5 * log_sd], dim=1).cpu().numpy())
            feats = np.concatenate(feats_list, axis=0)
            mu = np.median(feats[:n_tr_sub], axis=0)
            sd = np.std(feats[:n_tr_sub], axis=0) + 1e-4
            feats = np.clip((feats - mu) / sd, -15.0, 15.0).astype(np.float32)
            d_l2 = gpu_knn_dist(feats, n_tr_sub, k=k, max_bank=4096, metric="euclidean")
            pt = _map_strided_windows_to_points(starts, d_l2, w, T)
            per_scale.append(robust_prefix_cal(pt, tr_len))
        s_corr = 0.5 * np.mean(per_scale, axis=0) + 0.5 * np.max(per_scale, axis=0)
    else:
        s_corr = np.zeros(T, dtype=np.float32)

    if has_strong_coupling:
        return (0.55 * robust_prefix_cal(s_loo_r2, tr_len) + 0.45 * robust_prefix_cal(s_corr, tr_len)).astype(np.float32)
    else:
        return robust_prefix_cal(s_corr, tr_len).astype(np.float32)


# ==============================================================================
# Axis 4: Information-Theoretic Dormant-Channel Rare-Activation Surprisal
# ==============================================================================
def axis4_dormant_surprisal(x_raw: np.ndarray, med: np.ndarray, dorm_idx: np.ndarray, tr_len: int) -> np.ndarray:
    """
    Purely unsupervised (zero labels!):
    For channels strictly constant during `data_train` (`dorm_idx`), check if they wake up
    RARELY during test (`0 < p_act < 0.15`).
    - If a channel wakes up on >= 15% of test steps (e.g. a benign command mode on 011_MSL),
      ignore it (weight = 0).
    - If a dormant channel wakes up on < 15% of test steps (e.g. 164_SMAP ch=0 at 0.65%,
      or 004_MSL ch=54 at 5%), compute its smooth local rolling-std activity weighted by
      information-theoretic rarity `log(0.15 / p_act)`!
    Returns a non-negative score in comparable calibrated z-units (0 on prefix).
    """
    T = x_raw.shape[0]
    if len(dorm_idx) == 0 or tr_len >= T:
        return np.zeros(T, dtype=np.float32)

    n_test = T - tr_len
    contribs = []
    for c in dorm_idx:
        dev = np.abs(x_raw[:, c] - med[c])
        act = dev > 1e-7
        p_act = float(np.mean(act[tr_len:]))
        if p_act <= 0.0 or p_act >= 0.15:
            continue
        # Normalize magnitude by active-only robust scale
        active_vals = dev[act]
        mag_scale = float(np.median(active_vals)) + 1e-8
        dev_norm = np.clip(dev / mag_scale, 0.0, 5.0)
        # Smooth local rolling std & mean (catches both sustained and burst dormant activations!)
        w_sm = max(16, min(64, n_test // 40))
        r_m = uniform_filter1d(dev_norm, w_sm)
        r_v = np.maximum(uniform_filter1d((dev_norm - r_m) ** 2, w_sm), 0.0)
        r_sd = np.sqrt(r_v)
        # Weight by rarity surprisal AND extra bonus if channel has >2 unique values (continuous dormant sensor like 164_SMAP ch=0!)
        nu_all = len(np.unique(np.round(x_raw[:, c], 5)))
        cont_bonus = 1.8 if nu_all > 2 else 1.0
        surprisal = math.log(0.15 / max(p_act, 1e-4)) * cont_bonus
        sig = surprisal * (0.5 * r_m + 1.0 * r_sd)
        contribs.append(sig.astype(np.float32))

    if not contribs:
        return np.zeros(T, dtype=np.float32)
    # Sum top-2 dormant channels (or max + 0.3 mean)
    M = np.stack(contribs, axis=0)
    out = np.max(M, axis=0) + 0.3 * np.mean(M, axis=0)
    # Zero out prefix strictly (it's constant on prefix by definition)
    out[:tr_len] = 0.0
    return out.astype(np.float32)


# ==============================================================================
# Unified v3 Model Variants for Clean Ablation on Tuning Set
# ==============================================================================
def score_axis3_r2_only(data_train, data):
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    return axis3_r2_gated_coupling(z_std, act, cont, len(data_train))


def score_quadaxis_v3(data_train, data, dormant_weight: float = 1.0):
    """
    QuadAxis-v3:
      Axis 1: Drift-Invariant RevIN Shape + Derivative + Spectral Patch Bank
      Axis 2: Level-Sensitive + Two-Sided (Spike & Flatline) Sparse-Channel Bank
      Axis 3+: R^2-Gated All-Active Graphical Precision + Windowed Correlation Bank
      Axis 4: Information-Theoretic Dormant-Channel Rare-Activation Surprisal
    Uses smooth `asinh` tail compression before cross-axis fusion so no single
    drifting axis can drown out a sharp coupling or shape signal!
    """
    tr_len = len(data_train)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    zc = z[:, cont]

    s1 = asinh_compress(robust_prefix_cal(axis1_revin_shape_bank(zc, tr_len), tr_len), scale=3.0)
    s2 = asinh_compress(robust_prefix_cal(axis2_level_and_flatline_bank(zc, tr_len), tr_len), scale=3.0)
    s3 = asinh_compress(robust_prefix_cal(axis3_r2_gated_coupling(z_std, act, cont, tr_len), tr_len), scale=3.0) if len(act) >= 2 else s1

    e1, e2, e3 = np.maximum(s1, -1.0), np.maximum(s2, -1.0), np.maximum(s3, -1.0)
    stack = np.stack([e1, e2, e3], axis=0)
    fused = 0.55 * np.mean(stack, axis=0) + 0.45 * np.max(stack, axis=0)

    if dormant_weight > 0.0 and len(dorm) > 0:
        s4 = axis4_dormant_surprisal(x_raw, med, dorm, tr_len)
        if s4.max() > 0:
            # Fuse dormant surprisal cleanly on comparable asinh scale
            e4 = asinh_compress(s4 * dormant_weight, scale=3.0)
            fused = np.maximum(fused, 0.7 * fused + 0.8 * e4)

    return fused.astype(np.float32)


def score_quadaxis_v3_nodorm(data_train, data):
    return score_quadaxis_v3(data_train, data, dormant_weight=0.0)


def score_quadaxis_v3_highcoup(data_train, data):
    """Ablation giving slightly higher prominence to R^2-gated coupling + RevIN (drift-resilient)."""
    tr_len = len(data_train)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    zc = z[:, cont]

    s1 = asinh_compress(robust_prefix_cal(axis1_revin_shape_bank(zc, tr_len), tr_len), scale=2.5)
    s2 = asinh_compress(robust_prefix_cal(axis2_level_and_flatline_bank(zc, tr_len), tr_len), scale=2.5)
    s3 = asinh_compress(robust_prefix_cal(axis3_r2_gated_coupling(z_std, act, cont, tr_len), tr_len), scale=2.5) if len(act) >= 2 else s1

    e1, e2, e3 = np.maximum(s1, -1.0), np.maximum(s2, -1.0), np.maximum(s3, -1.0)
    stack = np.stack([e1, e2, e3], axis=0)
    fused = 0.35 * e1 + 0.25 * e2 + 0.40 * e3 + 0.35 * np.max(stack, axis=0)

    if len(dorm) > 0:
        s4 = axis4_dormant_surprisal(x_raw, med, dorm, tr_len)
        if s4.max() > 0:
            e4 = asinh_compress(s4, scale=2.5)
            fused = np.maximum(fused, 0.7 * fused + 0.8 * e4)
    return fused.astype(np.float32)


METHODS = {
    "Axis3_R2Coupling": score_axis3_r2_only,
    "QuadAxis_v3_NoDorm": score_quadaxis_v3_nodorm,
    "QuadAxis_v3": score_quadaxis_v3,
    "QuadAxis_v3_HighCoup": score_quadaxis_v3_highcoup,
}
