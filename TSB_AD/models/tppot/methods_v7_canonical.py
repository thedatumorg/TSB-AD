#!/usr/bin/env python3
from __future__ import annotations
"""
v7 (Canonical Pruned): PrismAD & NeuroPrism with Stationarity-Trusted Peaks-Over-Threshold (ST-POT).

Directly implements the early-pruning findings from Leave-One-Axis-Out ablations on TSB-AD-M-Tuning:
  - PRUNED `axis3_r2_gated_coupling` (`coup`), which degraded NeuroPrism on TSB-AD-M-Tuning (-0.62 pp prefix-period / -0.84 pp orig)
    and slightly hurt blind Eval (-0.27 pp, p_wilc=0.0012, 111/180 favored 5-axis) because multi-lag Hankel-PCA99 (`hkl`) subsumes linear cross-channel invariants.
  - Supports BOTH Multivariate (`TSB-AD-M`, C >= 2) AND Univariate (`TSB-AD-U`, C == 1) seamlessly
    with zero dataset-specific branching.

Canonical Architecture (5 orthogonal physical axes + 1 optional pure-FP32 self-supervised neural axis):
  1. `morph` (`axis1_morph_bank_v6`): Period-adaptive dual-resolution waveform morphology GPU kNN bank.
  2. `lev`   (`axis2_level_and_flatline_bank`): Multi-scale level + sparse per-channel stats bank.
  3. `flat`  (`axis2_flatdrop_only`): Multi-scale rolling `log_std` variance-collapse detector.
  4. `hkl`   (`axis3_hankel_pca99`, L2 norm): All-channel dormant-safe exponential-tap Hankel subspace.
  5. `loc`   (`axis5_local_causal_contrast`): Strictly causal recent-history dissimilarity.
  6. `cmae`  (`score_channel_mae_v3`, NeuroPrism only): Pure-FP32 period-adaptive masked Transformer + latent kNN.

Fusion: Stationarity-Trusted Peaks-Over-Threshold (`ST-POT`), 100% unsupervised & prefix-anchored.
"""
import numpy as np

from .methods_v3 import analyze_prefix_channels, axis2_level_and_flatline_bank
from .methods_v4 import axis5_local_causal_contrast
from .methods_v5 import axis2_flatdrop_only, axis3_hankel_pca99
from .methods_v6_stpot import (
    axis1_morph_bank_v6,
    score_channel_mae_v3,
    st_pot_calibrate_and_fuse,
)


def _extract_pruned_geo_axes(data_train: np.ndarray, data: np.ndarray, include_lev: bool = True) -> dict:
    # Ensure 2D shape (T, C) for univariate compatibility
    if data_train.ndim == 1:
        data_train = data_train[:, None]
    if data.ndim == 1:
        data = data[:, None]
    tr_len = len(data_train)
    z, _, x_raw, _, cont, _, _, _ = analyze_prefix_channels(data_train, data)
    zc = z[:, cont] if len(cont) > 0 else z

    a_hkl_raw = axis3_hankel_pca99(x_raw, tr_len)
    a_hkl = (np.sign(a_hkl_raw) * np.sqrt(np.abs(a_hkl_raw))).astype(np.float32)

    axes = {
        "morph": axis1_morph_bank_v6(zc, tr_len),
        "flat": axis2_flatdrop_only(x_raw, cont if len(cont) > 0 else np.arange(x_raw.shape[1]), tr_len),
        "hkl": a_hkl,
        "loc": axis5_local_causal_contrast(zc, tr_len),
    }
    if include_lev:
        axes["lev"] = axis2_level_and_flatline_bank(zc, tr_len)
    return axes


def score_prism_ad(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Canonical Zero-Training PrismAD (5 pruned physical axes + ST-POT)."""
    axes = _extract_pruned_geo_axes(data_train, data, include_lev=True)
    return st_pot_calibrate_and_fuse(axes, len(data_train))


def score_neuroprism(data_train: np.ndarray, data: np.ndarray, seed: int = 2024) -> np.ndarray:
    """Canonical NeuroPrism (5 pruned physical axes + Pure-FP32 ChannelMAE-v3 + ST-POT)."""
    if data_train.ndim == 1:
        data_train = data_train[:, None]
    if data.ndim == 1:
        data = data[:, None]
    axes = _extract_pruned_geo_axes(data_train, data, include_lev=True)
    axes["cmae"] = score_channel_mae_v3(data_train, data, seed=seed)
    return st_pot_calibrate_and_fuse(axes, len(data_train))


def score_neuroprism_min5(data_train: np.ndarray, data: np.ndarray, seed: int = 2024) -> np.ndarray:
    """Ultra-Minimal NeuroPrism-5 (4 physical axes: morph, flat, hkl, loc + ChannelMAE-v3 + ST-POT)."""
    if data_train.ndim == 1:
        data_train = data_train[:, None]
    if data.ndim == 1:
        data = data[:, None]
    axes = _extract_pruned_geo_axes(data_train, data, include_lev=False)
    axes["cmae"] = score_channel_mae_v3(data_train, data, seed=seed)
    return st_pot_calibrate_and_fuse(axes, len(data_train))


def score_neuroprism_s42(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    return score_neuroprism(data_train, data, seed=42)


def score_neuroprism_s123(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    return score_neuroprism(data_train, data, seed=123)


def score_neuroprism_min5_s42(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    return score_neuroprism_min5(data_train, data, seed=42)


def score_neuroprism_min5_s123(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    return score_neuroprism_min5(data_train, data, seed=123)


METHODS = {
    "PrismAD": score_prism_ad,
    "NeuroPrism": score_neuroprism,
    "NeuroPrism_Min5": score_neuroprism_min5,
    "NeuroPrism_s42": score_neuroprism_s42,
    "NeuroPrism_s123": score_neuroprism_s123,
    "NeuroPrism_Min5_s42": score_neuroprism_min5_s42,
    "NeuroPrism_Min5_s123": score_neuroprism_min5_s123,
}
