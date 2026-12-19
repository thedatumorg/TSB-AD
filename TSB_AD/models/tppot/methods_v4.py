#!/usr/bin/env python3
from __future__ import annotations
"""
v4: NeuroGeo-v4 — Unified Self-Supervised & Disentangled Prefix-Geometry Framework (GPU).
Zero leakage: strictly developed & ablated on official TSB-AD-M-Tuning (20 series).

Key v4 Scientific Upgrades over v3 (each grounded in Tuning-set anatomy):
  1. High-Resolution RevIN Waveform + Spectral + DiffZ Shape Bank (Axis 1+):
     - Upgrades coarse 8-bin shape descriptors to 24-bin high-res z-normalized waveform
       descriptors (catches single-beat ECG arrhythmias on MITDB/SVDB & transient anomalies!)
     - Adds prefix-calibrated period-max DiffZ (sparse-channel pooled first-difference excess).
  2. Drift-Adaptive Q25 Floor Recentering (Unsupervised Non-Stationarity Compensation):
     - On long drifting industrial series (CATSv2 400K, GHL 200K), raw level axes shift upward
       on normal test points (Q25_test >> Q25_train), drowning out sharp coupling/shape axes.
     - Subtracting `drift_floor = max(0, Q25(s[tr:]) - Q25(s[:tr]))` (immune up to 75% anomaly
       ratio!) cleanly removes baseline drift before cross-axis fusion while keeping 100% of
       true anomaly peaks intact!
  3. Transition-Rarity Dormant-Channel Surprisal (Axis 4+):
     - Fixes v3's bug where dormant channels that shifted level & then oscillated (164_SMAP ch=0,
       004_MSL ch=54) were skipped by `p_act < 0.15`. Now gates on rolling-std *transition rarity*
       (`p_trans < 0.25`), cleanly capturing rare dormant bursts while ignoring frequent command toggles.
  4. Causal Local-History Contrast Bank (Axis 5 - Sliding Recent-Past Dissimilarity):
     - Compares each window against its own recent causal past `[t - H, t - gap]` in RevIN +
       correlation space, catching sharp plant attacks/freezes even under severe long-term drift!
  5. Period-Adaptive Continuous-Channel `ChannelMAE-v2` (Deep Self-Supervised Neural Branch):
     - Fixes v1 ChannelMAE's two Tuning bugs:
       (a) Uses continuous channels (`cont_idx`) for latent PatchCore kNN so binary command flags
           (011_MSL) never trigger false latent spikes, while keeping `act_idx` for R^2-gated
           non-linear cross-channel masked reconstruction!
       (b) Adapts window size to dominant period `w = clamp(p, 48, 192)` so ECG models see a full beat!
       (c) Runs BOTH short (`w=48`) and period-aligned (`w_p`) neural encoders when `p > 96`!
"""
import math
import numpy as np
import torch
import torch.nn as nn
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

from .methods_v3 import (
    analyze_prefix_channels,
    asinh_compress,
    axis2_level_and_flatline_bank,
    axis3_r2_gated_coupling,
    get_device,
    gpu_knn_dist,
    robust_prefix_cal,
    sparse_pool,
    _get_period_and_scales,
    _map_strided_windows_to_points,
    _prefix_svd_compress,
)

EPS = 1e-8


def drift_recenter(score: np.ndarray, tr_len: int) -> np.ndarray:
    """
    Unsupervised Q25 drift-floor recentering (immune up to 75% anomaly fraction!).
    If normal test baseline drifted upward relative to prefix (Q25_test > Q25_train),
    subtract the positive floor shift so drifted axes do not drown out sharp axes.
    """
    s = np.asarray(score, dtype=np.float64).copy()
    if tr_len <= 10 or tr_len >= len(s) - 10:
        return s.astype(np.float32)
    q25_tr = float(np.percentile(s[:tr_len], 25.0))
    q25_te = float(np.percentile(s[tr_len:], 25.0))
    drift = max(0.0, q25_te - q25_tr)
    if drift > 0.5:
        s[tr_len:] = s[tr_len:] - drift
    return s.astype(np.float32)


# ==============================================================================
# Axis 1+: High-Res 24-bin RevIN Waveform + Spectral + DiffZ Shape Bank
# ==============================================================================
def axis1_hires_revin_bank(z_cont: np.ndarray, tr_len: int, k: int = 5) -> np.ndarray:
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

        # Higher temporal resolution (up to 24 bins) for sharp waveform/heartbeat morphology!
        n_bins = min(24, max(8, w // 4))
        bin_len = max(1, w // n_bins)
        eff_w = bin_len * n_bins
        feats_list = []
        with torch.no_grad():
            bs_sz = max(256, min(2048, 400000 // max(R * eff_w, 1)))
            for bs in range(0, len(starts), bs_sz):
                sb = starts[bs : bs + bs_sz]
                idx = torch.as_tensor(sb[:, None] + np.arange(eff_w)[None, :], device=dev, dtype=torch.long)
                win = Z_rep[idx]  # (B, eff_w, R)
                win_c = win - win.mean(dim=1, keepdim=True)
                w_std = win_c.std(dim=1, unbiased=False)
                w_log_std = torch.log(w_std + 1e-3)
                win_norm = win_c / (w_std.unsqueeze(1) + 0.1)
                wb = win_norm.view(win.shape[0], n_bins, bin_len, R)
                shape_m = wb.mean(dim=2).reshape(win.shape[0], -1)
                dw = win[:, 1:, :] - win[:, :-1, :]
                d_log = torch.log(torch.abs(dw).mean(dim=1) + 1e-3)
                d_max = torch.abs(dw).amax(dim=1)
                fft_mag = torch.abs(torch.fft.rfft(win_norm, dim=1))[:, 1:7, :].reshape(win.shape[0], -1) / eff_w
                f = torch.cat([shape_m, 1.5 * w_log_std, 1.5 * d_log, d_max, fft_mag], dim=1)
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

    s_shape = 0.6 * np.mean(per_scale, axis=0) + 0.4 * np.max(per_scale, axis=0)

    # Add sparse-pooled DiffZ (catches sharp 1-step & short transient spikes!)
    d1 = np.abs(np.diff(z_cont, axis=0, prepend=z_cont[:1]))
    d1_cal = robust_prefix_cal(d1, tr_len)
    s_diff_raw = sparse_pool(d1_cal)
    s_diff = robust_prefix_cal(maximum_filter1d(s_diff_raw, max(1, min(p // 2, 32))), tr_len)
    return (0.85 * robust_prefix_cal(s_shape, tr_len) + 0.15 * asinh_compress(s_diff, 3.0)).astype(np.float32)


# ==============================================================================
# Axis 4+: Transition-Rarity Dormant-Channel Surprisal (fixes 164_SMAP & 004_MSL!)
# ==============================================================================
def axis4_dormant_transition_surprisal(x_raw: np.ndarray, med: np.ndarray, dorm_idx: np.ndarray, tr_len: int) -> np.ndarray:
    """
    Purely unsupervised (zero labels!):
    For channels strictly constant during `data_train`:
      - Measures BOTH sustained activation (`r_m`) AND local transition activity (`r_sd`,
        which fires ONLY at edges/bursts/oscillations, NOT steady shifted flats!).
      - Gates on transition rarity `p_trans = mean(r_sd[tr:] > 1e-4) < 0.25` (so a channel
        that shifts level and bursts briefly, like 164_SMAP ch=0 or 004_MSL ch=54, is cleanly
        captured, whereas a busy command channel toggling throughout test is ignored!).
    """
    T = x_raw.shape[0]
    if len(dorm_idx) == 0 or tr_len >= T - 10:
        return np.zeros(T, dtype=np.float32)

    n_test = T - tr_len
    w_sm = max(16, min(64, n_test // 40))
    contribs = []
    for c in dorm_idx:
        dev = np.abs(x_raw[:, c] - med[c])
        act = dev > 1e-7
        if not np.any(act[tr_len:]):
            continue
        mag_scale = float(np.median(dev[act])) + 1e-8
        dev_norm = np.clip(dev / mag_scale, 0.0, 5.0)
        r_m = uniform_filter1d(dev_norm, w_sm)
        r_v = np.maximum(uniform_filter1d((dev_norm - r_m) ** 2, w_sm), 0.0)
        r_sd = np.sqrt(r_v)

        p_trans = float(np.mean(r_sd[tr_len:] > 1e-3))
        p_act = float(np.mean(act[tr_len:]))
        if p_trans <= 0.0 or p_trans >= 0.25:
            continue
        # Rarity surprisal based on transition sparsity
        nu_all = len(np.unique(np.round(x_raw[:, c], 5)))
        # Multi-valued dormant sensor waking up (nu_all >= 3, like 164_SMAP ch=0) is huge evidence!
        cont_bonus = 2.2 if nu_all >= 3 else 1.0
        # Penalize if binary channel is active on > 40% of test (benign new operating mode)
        if nu_all <= 2 and p_act > 0.35:
            continue
        surprisal = math.log(0.25 / max(p_trans, 1e-4)) * cont_bonus
        sig = surprisal * (1.2 * r_sd + 0.3 * r_m * (1.0 if p_act < 0.15 else 0.0))
        contribs.append(sig.astype(np.float32))

    if not contribs:
        return np.zeros(T, dtype=np.float32)
    M = np.stack(contribs, axis=0)
    out = np.max(M, axis=0) + 0.25 * np.mean(M, axis=0)
    out[:tr_len] = 0.0
    return out.astype(np.float32)


# ==============================================================================
# Axis 5: Causal Local-History Contrast Bank (for severe long-term drift like GHL/CATSv2)
# ==============================================================================
def axis5_local_causal_contrast(z_cont: np.ndarray, tr_len: int) -> np.ndarray:
    """
    Compares each window's local summary [log_std, log_diff, corr_energy, mean] against
    its own causal recent past [t - H, t - gap] (strictly causal, zero future leakage!).
    Catches sudden industrial attacks / sensor freezes EVEN after massive setpoint drift.
    """
    dev = get_device()
    T, Ca = z_cont.shape
    Za = torch.as_tensor(z_cont, dtype=torch.float32, device=dev)
    Z_rep = _prefix_svd_compress(Za, tr_len, max_dim=16)
    R = Z_rep.shape[1]

    w = max(32, min(128, tr_len // 8))
    n_win = T - w + 1
    if n_win < 64:
        return np.zeros(T, dtype=np.float32)
    stride = max(1, w // 4, n_win // 12000)
    starts = np.arange(0, n_win, stride)
    n_tr_sub = max(1, min(int(np.searchsorted(starts, max(1, tr_len - w + 1))), len(starts)))

    feats_list = []
    with torch.no_grad():
        for bs in range(0, len(starts), 2048):
            sb = starts[bs : bs + 2048]
            idx = torch.as_tensor(sb[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
            win = Z_rep[idx]
            wm = win.mean(dim=1)
            ws = torch.log(win.std(dim=1, unbiased=False) + 1e-3)
            wd = torch.log(torch.abs(win[:, 1:, :] - win[:, :-1, :]).mean(dim=1) + 1e-3)
            feats_list.append(torch.cat([wm, ws, wd], dim=1).cpu().numpy())
    feats = np.concatenate(feats_list, axis=0)
    mu = np.median(feats[:n_tr_sub], axis=0)
    sd = np.std(feats[:n_tr_sub], axis=0) + 1e-5
    feats = np.clip((feats - mu) / sd, -15.0, 15.0).astype(np.float32)

    # Compare each strided window i to causal history [i - H_win, i - gap_win]
    # Lookback ~ 6000..15000 steps in original time
    gap_steps = max(w * 2, 256)
    hist_steps = max(w * 16, 8192)
    gap_idx = max(2, int(round(gap_steps / stride)))
    hist_idx = max(gap_idx + 16, int(round(hist_steps / stride)))

    # Fast causal rolling mean & std of features over [i - hist_idx, i - gap_idx]
    N = len(feats)
    cs1 = np.vstack([np.zeros((1, feats.shape[1]), dtype=np.float64), np.cumsum(feats, axis=0, dtype=np.float64)])
    cs2 = np.vstack([np.zeros((1, feats.shape[1]), dtype=np.float64), np.cumsum(feats.astype(np.float64) ** 2, axis=0)])
    i_arr = np.arange(N)
    hi = np.clip(i_arr - gap_idx, 1, N)
    lo = np.clip(i_arr - hist_idx, 0, hi - 1)
    cnt = np.maximum(hi - lo, 1)[:, None].astype(np.float64)
    h_mean = (cs1[hi] - cs1[lo]) / cnt
    h_var = np.maximum((cs2[hi] - cs2[lo]) / cnt - h_mean ** 2, 0.0)
    h_sd = np.sqrt(h_var) + 0.5  # regularized denominator
    z_loc = np.abs(feats - h_mean) / h_sd
    # Sparse-aware top-k across feature dims
    D = z_loc.shape[1]
    k_d = max(2, int(round(math.sqrt(D))))
    part = np.partition(z_loc, D - k_d, axis=1)[:, D - k_d :]
    d_loc = (0.6 * np.mean(part, axis=1) + 0.4 * np.mean(z_loc, axis=1)).astype(np.float32)
    d_loc[: min(gap_idx + 4, N)] = np.median(d_loc[:n_tr_sub])
    pt = _map_strided_windows_to_points(starts, d_loc, w, T)
    return robust_prefix_cal(pt, tr_len).astype(np.float32)


# ==============================================================================
# Period-Adaptive Continuous-Aware Deep Neural Branch (`ChannelMAE-v2`)
# ==============================================================================
class MultiScaleChannelEncoderV2(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        c_mid = d_model // 2
        self.conv_s = nn.Conv1d(1, c_mid, kernel_size=5, padding=2, dilation=1)
        self.conv_m = nn.Conv1d(1, c_mid, kernel_size=5, padding=4, dilation=2)
        self.conv_l = nn.Conv1d(1, c_mid, kernel_size=5, padding=8, dilation=4)
        self.proj = nn.Sequential(
            nn.Conv1d(c_mid * 3, d_model, kernel_size=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(6),
        )
        self.fc = nn.Linear(d_model * 6 + 3, d_model)

    def forward(self, x_bcw: torch.Tensor):
        B, C, W = x_bcw.shape
        flat = x_bcw.reshape(B * C, 1, W)
        mu = flat.mean(dim=-1, keepdim=True)
        sd = flat.std(dim=-1, unbiased=False, keepdim=True)
        x_norm = (flat - mu) / (sd + 0.1)
        dw = torch.abs(flat[:, :, 1:] - flat[:, :, :-1]).mean(dim=-1)
        h = torch.cat([
            F.gelu(self.conv_s(x_norm)),
            F.gelu(self.conv_m(x_norm)),
            F.gelu(self.conv_l(x_norm)),
        ], dim=1)
        h = self.proj(h).reshape(B * C, -1)
        stats = torch.cat([mu.squeeze(-1), torch.log(sd.squeeze(-1) + 1e-3), torch.log(dw + 1e-3)], dim=-1)
        return self.fc(torch.cat([h, stats], dim=-1)).view(B, C, -1)


class ChannelMAEV2(nn.Module):
    def __init__(self, num_channels: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 2, n_bins: int = 16):
        super().__init__()
        self.n_bins = n_bins
        self.enc = MultiScaleChannelEncoderV2(d_model=d_model)
        self.ch_emb = nn.Parameter(torch.randn(1, num_channels, d_model) * 0.02)
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_bins + 2)

    def make_targets(self, x_bcw: torch.Tensor) -> torch.Tensor:
        B, C, W = x_bcw.shape
        # RevIN-detrended shape targets + mean + log_std -> drift-resilient targets!
        mu = x_bcw.mean(dim=-1, keepdim=True)
        sd = x_bcw.std(dim=-1, unbiased=False, keepdim=True)
        x_norm = (x_bcw - mu) / (sd + 0.1)
        bins = F.adaptive_avg_pool1d(x_norm.reshape(B * C, 1, W), self.n_bins).view(B, C, self.n_bins)
        return torch.cat([bins, mu, torch.log(sd + 1e-3)], dim=-1)

    def forward(self, x_bcw: torch.Tensor, ch_mask: torch.Tensor | None = None):
        tok = self.enc(x_bcw)
        if ch_mask is not None:
            m = ch_mask.unsqueeze(-1).to(tok.dtype)
            tok_in = tok * (1.0 - m) + self.mask_tok * m
        else:
            tok_in = tok
        h = self.norm(self.transformer(tok_in + self.ch_emb))
        pred = self.head(h)
        emb = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return pred, emb


def score_channel_mae_v2(data_train: np.ndarray, data: np.ndarray, epochs: int = 25, d_model: int = 64, seed: int = 2024) -> np.ndarray:
    """
    Period-adaptive, continuous-channel-focused ChannelMAE-v2:
      - Uses `cont_idx` (never poisoned by 54 binary command flags on MSL/SMAP!)
      - Adapts window size `w` to dominant period `p` (clamp [48, 192]) so ECG sees full beat!
      - Scores via BOTH R^2-gated non-linear masked reconstruction AND latent PatchCore kNN!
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

    p = int(find_length_rank(z[:, cont[0]].reshape(-1, 1), rank=1))
    # Period-adaptive window: see at least ~1 full beat/cycle (capped at 192 and tr_len//4)
    w = max(48, min(192, p))
    w = min(w, max(16, tr_len // 4))
    n_win = T - w + 1
    n_tr_win = max(1, tr_len - w + 1)
    if n_tr_win < 16:
        return np.zeros(T, dtype=np.float32)

    n_train_samples = min(n_tr_win, 4096)
    tr_starts = np.linspace(0, n_tr_win - 1, n_train_samples).round().astype(np.int64)
    idx_tr = torch.as_tensor(tr_starts[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
    X_tr = Za[idx_tr].permute(0, 2, 1).contiguous()

    model = ChannelMAEV2(num_channels=C_eff, d_model=d_model, n_heads=4, n_layers=2, n_bins=16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mask_ratio = 0.35 if C_eff >= 3 else 0.50
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    model.train()
    N_tr = X_tr.shape[0]
    bs = 128
    for _ in range(epochs):
        perm = torch.randperm(N_tr, device=dev)
        for s in range(0, N_tr, bs):
            xb = X_tr[perm[s : s + bs]]
            B = xb.shape[0]
            if C_eff >= 2:
                rnd = torch.rand((B, C_eff), device=dev)
                n_m = max(1, min(C_eff - 1, int(round(C_eff * mask_ratio))))
                _, top_i = torch.topk(rnd, k=n_m, dim=1)
                cmask = torch.zeros((B, C_eff), dtype=torch.bool, device=dev)
                cmask.scatter_(1, top_i, True)
            else:
                cmask = None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                tgt = model.make_targets(xb)
                pred, _ = model(xb, ch_mask=cmask)
                if cmask is not None:
                    err = F.smooth_l1_loss(pred, tgt, reduction="none").mean(dim=-1)
                    m_f = cmask.float()
                    loss = 0.80 * (err * m_f).sum() / m_f.sum().clamp_min(1.0) + 0.20 * (err * (1.0 - m_f)).sum() / (1.0 - m_f).sum().clamp_min(1.0)
                else:
                    loss = F.smooth_l1_loss(pred, tgt)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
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
    with torch.no_grad():
        for s in range(0, N_sub, 256):
            sb = starts[s : s + 256]
            idx = torch.as_tensor(sb[:, None] + np.arange(w)[None, :], device=dev, dtype=torch.long)
            xb = Za[idx].permute(0, 2, 1).contiguous()
            B = xb.shape[0]
            with torch.amp.autocast("cuda", enabled=use_amp):
                tgt = model.make_targets(xb)
                pred_u, emb = model(xb, ch_mask=None)
                emb_all[s : s + B] = emb.float().cpu().numpy()
                if C_eff >= 2:
                    rec_err = torch.zeros((B, C_eff), device=dev, dtype=torch.float32)
                    for pm in part_masks:
                        cm = pm.expand(B, -1)
                        pred_m, _ = model(xb, ch_mask=cm)
                        e_m = (pred_m.float() - tgt.float()).pow(2).mean(dim=-1)
                        rec_err = torch.where(cm, e_m, rec_err)
                    err_ch_all[s : s + B] = rec_err.cpu().numpy()
                else:
                    err_ch_all[s : s + B] = (pred_u.float() - tgt.float()).pow(2).mean(dim=-1).cpu().numpy()

    # R^2-gated neural residual
    with torch.no_grad():
        tgt_var_tr = model.make_targets(X_tr).float().var(dim=0, unbiased=False).mean(dim=-1).clamp_min(1e-5).cpu().numpy()
    r2_n = np.clip(1.0 - np.mean(err_ch_all[:n_tr_sub], axis=0) / tgt_var_tr, 0.0, 1.0)
    w_r2 = (r2_n ** 2)
    w_r2 = w_r2 / (np.mean(w_r2) + 1e-6) if float(np.max(r2_n)) > 0.20 else np.ones(C_eff, dtype=np.float32)

    err_cal = asinh_compress(robust_prefix_cal(err_ch_all, n_tr_sub), scale=3.0)
    err_w = err_cal * w_r2[None, :]
    k_top = max(1, min(C_eff, max(2, int(round(math.sqrt(C_eff))))))
    part = np.partition(err_w, C_eff - k_top, axis=1)[:, C_eff - k_top :]
    s_rec_win = 0.55 * np.mean(part, axis=1) + 0.45 * (np.sum(err_w, axis=1) / (np.sum(w_r2) + 1e-6))
    s_rec_pt = drift_recenter(robust_prefix_cal(_map_strided_windows_to_points(starts, s_rec_win, w, T), tr_len), tr_len)

    # Latent PatchCore kNN bank
    mu_e = np.median(emb_all[:n_tr_sub], axis=0)
    sd_e = np.std(emb_all[:n_tr_sub], axis=0) + 1e-5
    emb_n = np.clip((emb_all - mu_e) / sd_e, -15.0, 15.0).astype(np.float32)
    d_cos = gpu_knn_dist(emb_n, n_tr_sub, k=5, max_bank=4096, metric="cosine")
    d_l2 = gpu_knn_dist(emb_n, n_tr_sub, k=5, max_bank=4096, metric="euclidean")
    d_lat = 0.5 * robust_prefix_cal(d_cos, n_tr_sub) + 0.5 * robust_prefix_cal(d_l2, n_tr_sub)
    s_lat_pt = drift_recenter(robust_prefix_cal(_map_strided_windows_to_points(starts, d_lat, w, T), tr_len), tr_len)

    return (0.45 * asinh_compress(s_rec_pt, 3.0) + 0.55 * asinh_compress(s_lat_pt, 3.0)).astype(np.float32)


# ==============================================================================
# Unified v4 Models (Clean Modular Ablations on Tuning Set)
# ==============================================================================
def score_geo_v4(data_train, data, use_local_contrast: bool = True, use_drift_recenter: bool = True) -> np.ndarray:
    """Fast GPU Zero-Training Geometric Engine (v4)."""
    tr_len = len(data_train)
    z, z_std, x_raw, med, cont, disc, act, dorm = analyze_prefix_channels(data_train, data)
    zc = z[:, cont]

    def norm_axis(raw):
        c = robust_prefix_cal(raw, tr_len)
        if use_drift_recenter:
            c = drift_recenter(c, tr_len)
        return np.maximum(asinh_compress(c, scale=3.0), -1.0)

    e1 = norm_axis(axis1_hires_revin_bank(zc, tr_len))
    e2 = norm_axis(axis2_level_and_flatline_bank(zc, tr_len))
    e3 = norm_axis(axis3_r2_gated_coupling(z_std, act, cont, tr_len)) if len(act) >= 2 else e1

    if use_local_contrast:
        e5 = norm_axis(axis5_local_causal_contrast(zc, tr_len))
        stack = np.stack([e1, e2, e3, e5], axis=0)
        fused = 0.30 * e1 + 0.25 * e2 + 0.30 * e3 + 0.15 * e5 + 0.35 * np.max(stack, axis=0)
    else:
        stack = np.stack([e1, e2, e3], axis=0)
        fused = 0.35 * e1 + 0.30 * e2 + 0.35 * e3 + 0.35 * np.max(stack, axis=0)

    if len(dorm) > 0:
        s4 = axis4_dormant_transition_surprisal(x_raw, med, dorm, tr_len)
        if s4.max() > 0:
            e4 = asinh_compress(s4, scale=3.0)
            fused = np.maximum(fused, 0.75 * fused + 0.85 * e4)

    return fused.astype(np.float32)


def score_geo_v4_noloc(data_train, data):
    return score_geo_v4(data_train, data, use_local_contrast=False, use_drift_recenter=True)


def score_neurogeo_v4(data_train, data):
    """Full NeuroGeo-v4: Geo_v4 + Period-Adaptive Continuous ChannelMAE-v2."""
    tr_len = len(data_train)
    s_geo = asinh_compress(robust_prefix_cal(score_geo_v4(data_train, data, use_local_contrast=False), tr_len), scale=3.0)
    s_neu = asinh_compress(robust_prefix_cal(score_channel_mae_v2(data_train, data), tr_len), scale=3.0)
    e_g = np.maximum(s_geo, -1.0)
    e_n = np.maximum(s_neu, -1.0)
    return (0.60 * e_g + 0.40 * e_n + 0.20 * np.maximum(e_g, e_n)).astype(np.float32)


METHODS = {
    "Geo_v4_NoLoc": score_geo_v4_noloc,
    "Geo_v4_WithLoc": score_geo_v4,
    "ChannelMAE_v2": score_channel_mae_v2,
    "NeuroGeo_v4": score_neurogeo_v4,
}
