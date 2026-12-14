"""Adapted from VETime: https://github.com/yyyangcoder/VETime
MAE source: https://github.com/facebookresearch/mae
Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
"""
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import random
from types import MethodType
from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import argrelextrema
from scipy.stats import rankdata
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseDetector


HF_REPO_ID = "yyyang0/VETime_tsb-ad"

UNI_CHECKPOINT = "VEtime_uni.pth"
MULTI_CHECKPOINT = "VEtime_multi.pth"


def ts2image_Test(x, patch_size, T_sqrt=False, img_size=224, make_RGB=True):
    if x.ndim == 1:
        x = x[:, np.newaxis]
    (L, C) = x.shape
    periods_per_channel = []
    for c in range(C):
        xc = x[:, c].copy()
        mean = xc.mean()
        std = xc.std() + 1e-08
        xc_norm = (xc - mean) / std
        period = find_period(xc_norm)
        periods_per_channel.append(period)
    global_period = int(np.max(periods_per_channel)) if periods_per_channel else 1
    global_period = max(1, global_period)
    lengths = x.shape[0]
    max_width = (lengths + patch_size - 1) // patch_size * patch_size
    (img, period, pad_values) = ts2image_1d(x, max_width, patch_size, h_size=1, make_RGB=make_RGB)
    return (img, period, pad_values)


def ts2image_1d(x, max_width, patch_size, h_size=1, make_RGB=True):
    if x.ndim == 1:
        x = x[:, np.newaxis]
    (L, C) = x.shape
    gamma_L = np.linspace(0.5, 1.5, C).tolist()
    np.random.shuffle(gamma_L)
    periods_per_channel = []
    for c in range(C):
        xc = x[:, c].copy()
        mean = xc.mean()
        std = xc.std() + 1e-08
        xc_norm = (xc - mean) / std
        period = find_period(xc_norm)
        periods_per_channel.append(period)
    global_period = int(np.max(periods_per_channel)) if periods_per_channel else 1
    global_period = max(1, global_period)
    pad_value_l = []
    images_per_channel = []
    for c in range(C):
        xc = x[:, c].copy()
        mean = xc.mean(axis=0, keepdims=True)
        std = xc.std(axis=0, keepdims=True) + 1e-08
        xc_norm = ((xc - mean) / std).reshape(-1, 1)
        period = global_period
        if make_RGB:
            (x_r, x_t) = moving_average_decompose(xc_norm, period)
            xc_norm = (xc_norm - xc_norm.min()) / (xc_norm.max() - xc_norm.min() + 1e-05)
            x_r = (x_r - x_r.min()) / (x_r.max() - x_r.min() + 1e-05)
            x_t = (x_t - x_t.min()) / (x_t.max() - x_t.min() + 1e-05)
            img_rgb = np.stack([xc_norm[..., 0], x_r[..., 0], x_t[..., 0]], axis=-1)
        else:
            xc_vis = (xc_norm - xc_norm.min()) / (xc_norm.max() - xc_norm.min() + 1e-05)
            img_rgb = np.repeat(xc_vis[:, np.newaxis], 3, axis=-1)
        if img_rgb.shape[0] < max_width:
            (img_rgb, pad_value) = adaptive_pad_heatmap(img_rgb, max_width=max_width, period=period)
        else:
            img_rgb = img_rgb[:max_width]
            tail_window = max(5, period)
            pad_value = np.mean(img_rgb[-tail_window:], axis=0)
        img_tile = np.repeat(img_rgb[np.newaxis, :, :], h_size, axis=0)
        img_tile = np.transpose(img_tile, (2, 0, 1))
        img_tile = np.power(img_tile, gamma_L[c])
        images_per_channel.append(img_tile)
        pad_value_l.append(pad_value)
    final_image = np.concatenate(images_per_channel, axis=1)
    final_image = (final_image * 255).clip(0, 255).astype(np.uint8)
    pad_values = (np.stack(pad_value_l) * 255).clip(0, 255).astype(np.uint8)
    return (final_image, period, pad_values)


def adaptive_pad_heatmap(img_rgb, max_width, period=0, noise_ratio=0.05):
    H = img_rgb.shape[0]
    pad_len = max_width - H
    if period > 5 and pad_len > 0:
        start_idx = max(0, H - period - pad_len)
        template = img_rgb[start_idx:H - pad_len]
        repeats = int(np.ceil(pad_len / period))
        extended = np.tile(template, (repeats, 1)) if img_rgb.ndim == 2 else np.tile(template, (repeats, 1, 1))
        padding_content = extended[:pad_len]
    else:
        tail_window = max(5, period)
        tail_mean = np.mean(img_rgb[-tail_window:], axis=0, keepdims=True)
        padding_content = np.tile(tail_mean, (pad_len, 1)) if img_rgb.ndim == 2 else np.tile(tail_mean, (pad_len, 1, 1))
    padded_img = np.concatenate([img_rgb, padding_content], axis=0)
    padding_value = np.mean(padding_content, axis=0)
    return (padded_img.astype(img_rgb.dtype), padding_value)


def find_period(data, top_k=1, max_lag_ratio=0.2):
    from statsmodels.tsa.stattools import acf
    if isinstance(data, torch.Tensor):
        data = data.detach().cpu().numpy()
    data = data.squeeze()
    data = data[:min(20000, len(data))]
    max_lag = int(min(20000, len(data)) * max_lag_ratio)
    if max_lag < 1:
        return 1
    auto_corr = acf(data - data.mean(), nlags=max_lag, fft=True)
    acf_vals = auto_corr[1:]
    lags = np.arange(1, max_lag + 1)
    local_max_indices = argrelextrema(acf_vals, np.greater)[0]
    if len(local_max_indices) == 0:
        return 1
    candidate_lags = lags[local_max_indices]
    candidate_values = acf_vals[local_max_indices]
    sorted_idx = np.argsort(candidate_values)[::-1]
    candidate_lags = candidate_lags[sorted_idx]
    valid_lags = candidate_lags[(candidate_lags >= 1) & (candidate_lags <= max_lag)]
    candidate_values = candidate_values[sorted_idx]
    if len(valid_lags) == 0 or candidate_values[0] < 0.5:
        return 1
    top_k = min(top_k, len(valid_lags))
    estimated_period = int(valid_lags[top_k - 1])
    return estimated_period


def moving_average_decompose(X, K=25):
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    (T, D) = X.shape
    if K == 1:
        kernel_size = 25
    else:
        kernel_size = K
    kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
    pad_len = (kernel_size - 1) // 2
    trend = np.zeros_like(X)
    if pad_len > 0:
        X_padded = np.pad(X, ((pad_len, pad_len), (0, 0)), mode='reflect')
    else:
        X_padded = X.copy()
    for i in range(D):
        col = X_padded[:, i]
        window = np.ones(kernel_size) / kernel_size
        conv_result = np.convolve(col, window, mode='valid')
        trend[:, i] = conv_result
    residual = X - trend
    return (trend, residual)


def get_mae_base_config():
    return dict(patch_size=16, embed_dim=768, depth=12, num_heads=12, decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0, norm_layer=partial(nn.LayerNorm, eps=1e-06))


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


class MaskedAutoencoderViT(nn.Module):

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=1024, depth=24, num_heads=16, decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16, mlp_ratio=4.0, norm_layer=partial(nn.LayerNorm, eps=1e-06), norm_pix_loss=False, quantile=False, quantile_head_num=9, **kwargs):
        from timm.models.vision_transformer import PatchEmbed, Block
        super().__init__()
        self.norm_pix_loss = norm_pix_loss
        self.quantile = quantile
        self.quantile_head_num = quantile_head_num
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer) for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList([Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer) for i in range(decoder_depth)])
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True)
        if self.quantile:
            self.decoder_pred_quantile_list = nn.ModuleList()
            for i in range(self.quantile_head_num - 1):
                self.decoder_pred_quantile_list.append(nn.Linear(decoder_embed_dim, patch_size ** 2 * in_chans, bias=True))
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches ** 0.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches ** 0.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        torch.nn.init.normal_(self.cls_token, std=0.02)
        torch.nn.init.normal_(self.mask_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def unpatchify(self, x, n_channels=3):
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, n_channels))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], n_channels, h * p, h * p))
        return imgs

    def random_masking(self, x, mask_ratio, noise=None):
        (N, L, D) = x.shape
        len_keep = int(round(L * (1 - mask_ratio)))
        if noise is None:
            noise = torch.rand(N, L, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return (x_masked, mask, ids_restore)

    def forward_encoder(self, x, mask_ratio, noise=None, use_multiscale=True):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        (x, mask, ids_restore) = self.random_masking(x, mask_ratio, noise)
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        total_depth = len(self.blocks)
        part_size = total_depth // 4
        intermediate_features = []
        for (i, blk) in enumerate(self.blocks):
            x = blk(x)
            if use_multiscale and (i + 1) % part_size == 0:
                intermediate_features.append(x)
        if use_multiscale:
            fused = torch.stack(intermediate_features, dim=0).sum(dim=0)
            fused = self.norm(fused)
            return (fused, mask, ids_restore)
        else:
            x = self.norm(x)
            return (x, mask, ids_restore)

    def forward_decoder(self, x, ids_restore):
        x = self.decoder_embed(x)
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)
        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        if not self.quantile:
            x = self.decoder_pred(x)
            x = x[:, 1:, :]
            return x
        else:
            x_mid = self.decoder_pred(x)[:, 1:, :]
            x_quantile_list = []
            for i in range(self.quantile_head_num - 1):
                x_quantile = self.decoder_pred_quantile_list[i](x)[:, 1:, :]
                x_quantile_list.append(x_quantile)
            return (x_mid, x_quantile_list)

    def forward(self, imgs, mask_ratio=0.0, noise=None):
        (latent, mask, ids_restore) = self.forward_encoder(imgs, mask_ratio, noise)
        pred = self.forward_decoder(latent, ids_restore)
        return (latent, pred, mask)


class MAETS_AD(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = get_mae_base_config()
        self.vision_model = MaskedAutoencoderViT(**self.config)
        self.hidden_size = self.config["embed_dim"]

    def forward(self, x):
        latent, pred, mask = self.vision_model(x, mask_ratio=0.0)
        return latent


class V_model(nn.Module):

    def __init__(self):
        super().__init__()
        self.encode_image = MAETS_AD()
        self.config = self.encode_image.config
        self.patch_size = self.config['patch_size']
        self.hidden_size = self.config['embed_dim']
        self.MAX_L = 5000

    def fold_image(self, images, P_L, p_values, img_size=224, T_sqrt=False):
        (B, C, Num, W) = images.shape
        results_2d = []
        results_size_out = []
        step_size = self.patch_size
        for b in range(B):
            P = int(P_L[b])
            image = images[b]
            p_value = p_values[b]
            T = W // step_size
            if T_sqrt:
                T_p = max(int(round(math.sqrt(T))), 1)
            else:
                T_p = P // step_size if P // step_size > 1 else max(int(round(math.sqrt(T))), 1)
            (init_h, init_w) = (T // T_p, T_p)
            pad_patch = 0
            if T % T_p != 0:
                pad_patch = T_p - T % T_p
                pad_pixels = pad_patch * step_size
                img_pad = F.pad(image.unsqueeze(0), (0, pad_pixels, 0, 0), 'constant', 0).squeeze(0)
                init_h += 1
                img_pad[:, :, W:] = p_value.T[:, :, None]
            else:
                img_pad = image
            img_2d_l = []
            for j in range(Num):
                img_pad_j = img_pad[:, j, :]
                parts = [img_pad_j[:, i * T_p * step_size:(i + 1) * T_p * step_size].unsqueeze(1) for i in range(init_h)]
                img_2d_j = torch.cat(parts, axis=1)
                img_2d_l.append(img_2d_j)
            img_2d = torch.cat(img_2d_l, axis=1)
            img_resized_y = F.interpolate(img_2d.unsqueeze(0), size=(img_size, img_2d.shape[2]), mode='nearest', align_corners=None)
            img_final = F.interpolate(img_resized_y, size=(img_size, img_size), mode='bilinear', align_corners=False)
            results_2d.append(img_final)
            img_size_out = [init_h, init_w, pad_patch, img_size, Num]
            results_size_out.append(img_size_out)
        img_2d_batch = torch.cat(results_2d, dim=0)
        return (img_2d_batch, results_size_out)

    def unfold_image(self, x0, size):
        (B, L, D) = x0.shape
        recovered_list = []
        for i in range(B):
            x = x0[i]
            (init_h, init_w, pad, h, Num) = map(int, size[i])
            w = h = h // self.patch_size
            assert h * w == L
            output = x.transpose(0, 1).view(D, h, w)
            output = F.adaptive_avg_pool2d(output.unsqueeze(0), (init_h * Num, w)).squeeze(0)
            output_up = F.interpolate(output.unsqueeze(0), size=(init_h * Num, init_w), mode='bilinear', align_corners=False).squeeze(0)
            patches = []
            for j in range(Num):
                patch = output_up[:, init_h * j:init_h * (j + 1), :].view(D, -1).contiguous()
                if pad > 0:
                    patch = patch[:, :-pad]
                patches.append(patch)
            unfold = torch.cat(patches, dim=-1).transpose(0, 1)
            recovered_list.append(unfold)
        recovered_list = torch.stack(recovered_list)
        return recovered_list

    def forward(self, hidden_states, *unused):
        hidden_states = self.encode_image(hidden_states)
        output_ts_patch = hidden_states[:, 1:, :]
        return (output_ts_patch, None)


@dataclass
class TimeSeriesConfig:
    d_model: int = 512
    d_proj: int = 256
    patch_size: int = 16
    num_layers: int = 8
    num_heads: int = 8
    d_ff_dropout: float = 0.1
    max_total_tokens: int = 8192
    num_query_tokens: int = 1
    use_rope: bool = True
    activation: str = 'gelu'
    num_features: int = 1


class RMSNorm(nn.Module):

    def __init__(self, size, dim=-1, eps=1e-05):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.dim = dim

    def forward(self, x):
        norm_x = x.to(torch.float32).pow(2).mean(dim=self.dim, keepdim=True)
        x_normed = x * torch.rsqrt(norm_x + self.eps)
        return (self.scale * x_normed).type_as(x)


class RotaryEmbedding(nn.Module):

    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / 10000 ** (torch.arange(0, dim, 2).float() / dim)
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, seq_len):
        t = torch.arange(seq_len, device=self.inv_freq.device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        return freqs


class TemporalBinaryAttentionBias(nn.Module):

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.emd = nn.Embedding(2, num_heads)

    def forward(self, query_id, kv_id):
        ind = torch.eq(query_id.unsqueeze(-1), kv_id.unsqueeze(-2))
        ind = ind.unsqueeze(1)
        weight = self.emd.weight.reshape(2, self.num_heads, 1, 1)
        bias = ~ind * weight[:1] + ind * weight[1:]
        return bias


class LlamaMLP(nn.Module):

    def __init__(self, d_model, dim_feedforward=2048):
        super().__init__()
        self.hidden_size = d_model
        self.intermediate_size = dim_feedforward
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = F.gelu

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class CustomTransformerEncoder(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward, dropout, activation, num_layers, num_features):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayerWithRoPE(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation=activation, num_features=num_features) for _ in range(num_layers)])

    def forward(self, src, freqs, src_id=None, attn_mask=None):
        output = src
        for layer in self.layers:
            output = layer(output, freqs, src_id, attn_mask=attn_mask)
        return output


class TransformerEncoderLayerWithRoPE(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation='relu', num_features=1):
        super().__init__()
        self.self_attn = MultiheadAttentionWithRoPE(d_model, nhead, num_features)
        self.dropout = nn.Dropout(dropout)
        self.input_norm = RMSNorm(d_model)
        self.output_norm = RMSNorm(d_model)
        self.mlp = LlamaMLP(d_model, dim_feedforward)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.gelu

    def forward(self, src, freqs, src_id=None, attn_mask=None):
        residual = src
        src = self.input_norm(src)
        src = self.self_attn(src, src, src, freqs, src_id, src_id, attn_mask=attn_mask)
        src = src + residual
        residual = src
        src = self.output_norm(src)
        src = self.mlp(src)
        src = residual + self.dropout2(src)
        return src


class MultiheadAttentionWithRoPE(nn.Module):

    def __init__(self, embed_dim, num_heads, num_features):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_features = num_features
        assert self.head_dim * num_heads == embed_dim, 'embed_dim must be divisible by num_heads'
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        if num_features > 1:
            self.binary_attention_bias = TemporalBinaryAttentionBias(num_heads)

    def apply_rope(self, x, freqs):
        (B, seq_len, embed_dim) = x.shape
        assert embed_dim == self.embed_dim, 'Embedding dimension mismatch'
        assert freqs.shape == (seq_len, embed_dim // 2), 'freqs shape mismatch'
        x_ = x.view(B, seq_len, embed_dim // 2, 2)
        cos = freqs.cos().unsqueeze(0)
        sin = freqs.sin().unsqueeze(0)
        x_rot = torch.stack([x_[..., 0] * cos - x_[..., 1] * sin, x_[..., 0] * sin + x_[..., 1] * cos], dim=-1)
        return x_rot.view(B, seq_len, embed_dim)

    def forward(self, query, key, value, freqs, query_id=None, kv_id=None, attn_mask=None):
        (B, T, C) = query.shape
        assert key.shape == (B, T, C) and value.shape == (B, T, C), 'query, key, value shapes must match'
        Q = self.q_proj(query)
        K = self.k_proj(key)
        V = self.v_proj(value)
        Q_rot = self.apply_rope(Q, freqs)
        K_rot = self.apply_rope(K, freqs)
        Q_rot = Q_rot.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K_rot = K_rot.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)
        else:
            attn_mask = None
        if query_id is not None and kv_id is not None:
            attn_bias = self.binary_attention_bias(query_id, kv_id)
            scores = torch.matmul(Q_rot, K_rot.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores += attn_bias
            if attn_mask is not None:
                scores = scores.masked_fill(~attn_mask, float('-inf'))
            attn_weights = F.softmax(scores, dim=-1)
            y = torch.matmul(attn_weights, V)
        else:
            y = F.scaled_dot_product_attention(Q_rot, K_rot, V, attn_mask=attn_mask, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.out_proj(y)
        return y


class TimeSeriesEncoder(nn.Module):

    def __init__(self, d_model=512, d_proj=256, patch_size=14, num_layers=8, num_heads=8, d_ff_dropout=0.1, max_total_tokens=8192, use_rope=True, num_features=1, activation='gelu', **kwargs):
        super().__init__()
        self.patch_size = patch_size
        self.d_model = d_model
        self.d_proj = d_proj
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.d_ff_dropout = d_ff_dropout
        self.max_total_tokens = max_total_tokens
        self.use_rope = use_rope
        self.num_features = num_features
        self.activation = activation
        self.embedding_layer = nn.Linear(patch_size, d_model)
        if use_rope:
            self.rope_embedder = RotaryEmbedding(d_model)
            self.transformer_encoder = CustomTransformerEncoder(d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4, dropout=d_ff_dropout, activation=activation, num_layers=num_layers, num_features=num_features)
        else:
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 4, dropout=d_ff_dropout, batch_first=True, activation=activation)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.projection_layer = nn.Linear(d_model, patch_size * d_proj)
        self._init_parameters()

    def _init_parameters(self):
        for (name, param) in self.named_parameters():
            if 'weight' in name and 'linear' in name:
                if self.activation == 'relu':
                    nn.init.kaiming_uniform_(param, nonlinearity='relu')
                elif self.activation == 'gelu':
                    nn.init.kaiming_uniform_(param, nonlinearity='gelu')
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    def forward(self, time_series, mask):
        if time_series.dim() == 2:
            time_series = time_series.unsqueeze(-1)
        device = time_series.device
        (B, seq_len, num_features) = time_series.size()
        assert num_features == self.num_features, f'Number of features mismatch with data: {num_features} vs param: {self.num_features}'
        assert mask.size() == (B, seq_len), f'Mask shape mismatch: {mask.size()} vs {(B, seq_len)}'
        padded_length = math.ceil(seq_len / self.patch_size) * self.patch_size
        if padded_length > seq_len:
            pad_amount = padded_length - seq_len
            time_series = F.pad(time_series, (0, 0, 0, pad_amount), value=0)
            mask = F.pad(mask, (0, pad_amount), value=0)
        num_patches = padded_length // self.patch_size
        total_length = num_patches * num_features
        patches = time_series.view(B, num_patches, self.patch_size, num_features)
        patches = patches.permute(0, 3, 1, 2).contiguous()
        patches = patches.view(B, num_features * num_patches, self.patch_size)
        feature_id = torch.arange(num_features, device=device).repeat_interleave(num_patches)
        feature_id = feature_id.unsqueeze(0).expand(B, -1)
        embedded_patches = self.embedding_layer(patches)
        mask = mask.view(B, num_patches, self.patch_size)
        patch_mask = mask.sum(dim=-1) > 0
        full_mask = patch_mask.unsqueeze(1).expand(-1, num_features, -1)
        full_mask = full_mask.reshape(B, num_features * num_patches)
        if self.use_rope:
            freqs = self.rope_embedder(total_length).to(device)
        else:
            freqs = None
        if num_features > 1:
            output = self.transformer_encoder(embedded_patches, freqs=freqs, src_id=feature_id, attn_mask=full_mask)
        else:
            output = self.transformer_encoder(embedded_patches, freqs=freqs, attn_mask=full_mask)
        patch_embeddings = output
        patch_proj = self.projection_layer(patch_embeddings)
        local_embeddings = patch_proj.view(B, num_features, num_patches, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4)
        local_embeddings = local_embeddings.view(B, -1, num_features, self.d_proj)[:, :seq_len, :, :]
        return (patch_embeddings, local_embeddings, full_mask)


class TS_Model(nn.Module):

    def __init__(self, config_t, **kwargs):
        super().__init__()
        self.config = config_t
        ts_config = self.config
        self.ts_encoder = TimeSeriesEncoder(d_model=ts_config.d_model, d_proj=ts_config.d_proj, patch_size=ts_config.patch_size, num_layers=ts_config.num_layers, num_heads=ts_config.num_heads, d_ff_dropout=ts_config.d_ff_dropout, use_rope=ts_config.use_rope, num_features=ts_config.num_features, activation=ts_config.activation)
        self.d_proj = ts_config.d_proj
        self.patch_size = ts_config.patch_size
        self.token_hidden_size = 512
        self.MAX_L = 5000
        self.reconstruction_head = nn.Sequential(nn.Linear(self.d_proj, self.d_proj * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(self.d_proj * 4, self.d_proj * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(self.d_proj * 4, 1))
        self.anomaly_head = nn.Sequential(nn.Linear(self.d_proj, self.d_proj // 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(self.d_proj // 2, 2))

    def forward(self, time_series, mask=None):
        (patch_embeddings, local_embeddings, full_mask) = self.ts_encoder(time_series, mask)
        return (patch_embeddings, local_embeddings, full_mask)


class win_ContrastiveLoss_init(nn.Module):

    def __init__(self, dim=512, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.mlp1 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim // 2))
        self.mlp2 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim // 2))


class win_Contrastive_Loss(win_ContrastiveLoss_init):

    def __init__(self, dim=512, temperature=0.1):
        super().__init__()
        self.temperature = temperature
        self.mlp1 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim // 2))
        self.mlp2 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim // 2))


class V_Attention_mv(nn.Module):

    def __init__(self, dim_I, num_heads=8, dropout=0.1, ffn_ratio=4.0):
        super(V_Attention_mv, self).__init__()
        self.dim_I = dim_I
        self.num_heads = num_heads
        self.head_dim = dim_I // num_heads
        assert self.head_dim * num_heads == dim_I, 'dim_I must be divisible by num_heads'
        self.q_proj = nn.Linear(dim_I, dim_I, bias=False)
        self.k_proj = nn.Linear(dim_I, dim_I, bias=False)
        self.v_proj = nn.Linear(dim_I, dim_I, bias=False)
        self.out_proj = nn.Linear(dim_I, dim_I, bias=False)
        self.binary_attention_bias = VisualBinaryAttentionBias(num_heads)
        self.dropout = nn.Dropout(dropout)
        self.ffn_i = nn.Sequential(nn.Linear(dim_I, int(dim_I * ffn_ratio)), nn.GELU(), nn.Dropout(dropout), nn.Linear(int(dim_I * ffn_ratio), dim_I))
        self.norm1 = nn.LayerNorm(dim_I)
        self.norm2 = nn.LayerNorm(dim_I)

    def forward(self, feat_I, mask=None, feat_id=None):
        (B, N, C) = feat_I.shape
        Q = self.q_proj(feat_I)
        K = self.k_proj(feat_I)
        V = self.v_proj(feat_I)
        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        scale = math.sqrt(self.head_dim)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn_bias = self.binary_attention_bias(feat_id, feat_id)
        attn_scores = attn_scores + attn_bias
        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(~attn_mask, float('-inf'))
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        out = torch.matmul(attn_weights, V)
        out = out.transpose(1, 2).contiguous().view(B, N, C)
        out = self.out_proj(out)
        out = feat_I + out
        out = self.norm1(out)
        ffn_out = self.ffn_i(out)
        out = out + ffn_out
        out = self.norm2(out)
        return out


class V_Attention(nn.Module):

    def __init__(self, dim_I, num_heads=8, dropout=0.1, ffn_ratio=4.0):
        super(V_Attention, self).__init__()
        self.dim_I = dim_I
        self.num_heads = num_heads
        self.dropout = nn.Dropout(dropout)
        self.cross_attn_a_to_b = nn.MultiheadAttention(embed_dim=dim_I, num_heads=num_heads, kdim=dim_I, vdim=dim_I, dropout=dropout, batch_first=True)
        self.ffn_i = nn.Sequential(nn.Linear(dim_I, dim_I * 4), nn.GELU(), nn.Dropout(0.1), nn.Linear(dim_I * 4, dim_I), nn.LayerNorm(dim_I))
        self.norm1_a = nn.LayerNorm(dim_I)

    def forward(self, feat_I, mask=None):
        (B, N_a, _) = feat_I.shape
        (out_a, attn_a) = self.cross_attn_a_to_b(query=feat_I, key=feat_I, value=feat_I, key_padding_mask=~mask, need_weights=True)
        out_a = feat_I + self.dropout(self.ffn_i(out_a))
        out_I = self.norm1_a(out_a)
        return out_I


class VTS_Alignment(nn.Module):

    def __init__(self, v_dim, TS_dim, embedding_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.TS_dim = TS_dim
        self.embedding_dim = embedding_dim
        t_dim2 = int(2 * self.TS_dim)
        self.mlp_i = nn.Sequential(nn.Linear(TS_dim, t_dim2), nn.GELU(), nn.Linear(t_dim2, TS_dim), nn.LayerNorm(TS_dim))
        self.mlp_t = nn.Sequential(nn.Linear(TS_dim, t_dim2), nn.GELU(), nn.Linear(t_dim2, TS_dim), nn.LayerNorm(TS_dim))
        self.cross_attn_a_to_b = nn.MultiheadAttention(embed_dim=TS_dim, num_heads=num_heads, kdim=TS_dim, vdim=TS_dim, dropout=dropout, batch_first=True)
        self.cross_attn_b_to_a = nn.MultiheadAttention(embed_dim=TS_dim, num_heads=num_heads, kdim=TS_dim, vdim=TS_dim, dropout=dropout, batch_first=True)
        self.ffn_a = nn.Sequential(nn.Linear(TS_dim, t_dim2), nn.GELU(), nn.Dropout(dropout), nn.Linear(t_dim2, TS_dim))
        self.ffn_b = nn.Sequential(nn.Linear(TS_dim, t_dim2), nn.GELU(), nn.Dropout(dropout), nn.Linear(t_dim2, TS_dim))
        self.norm1_a = nn.LayerNorm(TS_dim)
        self.norm2_a = nn.LayerNorm(TS_dim)
        self.norm1_b = nn.LayerNorm(TS_dim)
        self.norm2_b = nn.LayerNorm(TS_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feat_I, feat_TS, mask=None):
        feat_I = self.mlp_i(feat_I)
        feat_TS = self.mlp_t(feat_TS)
        (out_a, _) = self.cross_attn_a_to_b(query=feat_I, key=feat_TS, value=feat_TS, key_padding_mask=~mask, need_weights=True)
        out_a = feat_I + self.dropout(out_a)
        out_a = self.norm1_a(out_a)
        out_a = out_a + self.dropout(self.ffn_a(out_a))
        x_I = self.norm2_a(out_a)
        (out_b, attn_b) = self.cross_attn_b_to_a(query=feat_TS, key=feat_I, value=feat_I, key_padding_mask=~mask, need_weights=True)
        out_b = feat_TS + self.dropout(out_b)
        out_b = self.norm1_b(out_b)
        out_b = out_b + self.dropout(self.ffn_b(out_b))
        x_TS = self.norm2_b(out_b)
        return (x_I, x_TS)


class router(nn.Module):

    def __init__(self, dim, channel_num, num_tasks=2, topk=2, task_model='complex'):
        super().__init__()
        embed_dim = int(dim // 8)
        self.task_model = task_model
        self.l1 = nn.Linear(dim, embed_dim)
        self.l2 = nn.Linear(embed_dim, channel_num)
        self.topk = topk
        self.task_embedding = nn.Embedding(num_tasks, embed_dim)

    def forward(self, x, task_id=None):
        original_shape = x.shape
        x = x.view(-1, x.size(-1))
        x = F.gelu(self.l1(x))
        if task_id is not None:
            task_id = int(task_id)
            task_id = torch.tensor(task_id, device=x.device, dtype=torch.long)
            task_bias = self.task_embedding(task_id)
            task_emb = task_bias.unsqueeze(0).expand(x.size(0), -1)
            x = x + task_emb
        logits = self.l2(x)
        (topk_vals, topk_idx) = torch.topk(logits, self.topk, dim=-1)
        topk_probs = torch.softmax(topk_vals, dim=-1).to(logits.dtype)
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, topk_idx, topk_probs)
        probs = probs.view(*original_shape[:-1], -1)
        return probs


class M_moe(nn.Module):

    def __init__(self, dst_feature_dims):
        super(M_moe, self).__init__()
        self.dims = dst_feature_dims
        self.Router = router(self.dims * 2, 3)
        self.mlp_m = nn.Sequential(nn.Linear(self.dims * 2, self.dims * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(self.dims * 2, self.dims))

    def forward(self, F_M, F_T, F_I, router_input, mask=None):
        (B, T, _) = F_T.shape
        F_M = self.mlp_m(F_M)
        if mask is not None:
            m_w_r = self.Router(router_input, 0)
            c_fusion = F_T * m_w_r[:, :, 0:1] + F_M * m_w_r[:, :, 1:2] + F_I * m_w_r[:, :, 2:3]
            return (c_fusion, m_w_r)
        else:
            m_w_c = self.Router(router_input, 1)
            c_fusion = F_T * m_w_c[:, :, 0:1] + F_M * m_w_c[:, :, 1:2] + F_I * m_w_c[:, :, 2:3]
            return (c_fusion, m_w_c)


class VisualBinaryAttentionBias(nn.Module):

    def __init__(self, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.emd = nn.Embedding(2, num_heads)

    def forward(self, query_id, kv_id):
        ind = torch.eq(query_id.unsqueeze(-1), kv_id.unsqueeze(-2))
        ind = ind.unsqueeze(1)
        weight = self.emd.weight.reshape(2, self.num_heads, 1, 1)
        bias = ~ind * weight[0] + ind * weight[1]
        return bias


class VETIME(TS_Model):

    def __init__(self, config_v, vision_model, config_t, ts_model, model_name=None, **kwargs):
        super().__init__(config_t, **kwargs)
        self.vit_encoder = vision_model
        v_dim = vision_model.hidden_size
        t_dim = config_t.d_model
        self.name = model_name
        self.MAX_L = vision_model.MAX_L
        t_dim2 = int(t_dim * 2)
        self.mlp_i = nn.Sequential(nn.Linear(v_dim, t_dim2), nn.GELU(), nn.Linear(t_dim2, t_dim), nn.LayerNorm(t_dim))
        self.pos_emb_v = nn.Parameter(torch.zeros(1, self.MAX_L, v_dim))
        nn.init.normal_(self.pos_emb_v, std=0.02)
        self.I_att = V_Attention(t_dim)
        self.ts_encoder = ts_model
        self.patch_size = self.ts_encoder.patch_size
        self.projection_layer = self.ts_encoder.ts_encoder.projection_layer
        self.reconstruction_head = ts_model.reconstruction_head
        self.anomaly_head = ts_model.anomaly_head
        self.d_proj = ts_model.d_proj
        self.fusion = VTS_Alignment(v_dim, t_dim)
        self.mm_w = M_moe(t_dim)
        self.cl_loss = win_Contrastive_Loss(t_dim, temperature=0.1)

    def forward(self, hidden_states, time_series, att_mask=None, init_img_size=None, labels=None):
        (TS_embeddings0, local_embeddings0, patch_mask) = self.ts_encoder(time_series, att_mask)
        (B, seq_len, num_features) = time_series.size()
        (image_features, _) = self.vit_encoder(hidden_states)
        I_embeddings = self.vit_encoder.unfold_image(image_features, init_img_size)
        I_embeddings = self.mlp_i(I_embeddings + self.pos_emb_v[:, :I_embeddings.size(1), :])
        I_embeddings0 = self.I_att(I_embeddings, patch_mask)
        (I_embeddings, TS_embeddings) = self.fusion(I_embeddings0, TS_embeddings0, patch_mask)
        loss_sc = self.compute_cl(I_embeddings, TS_embeddings, labels)
        mix_out0 = torch.cat([TS_embeddings, I_embeddings], dim=-1)
        (mix_out, m_w1) = self.mm_w(mix_out0, TS_embeddings0, I_embeddings0, mix_out0)
        (mix_out2, m_w2) = self.mm_w(mix_out0, TS_embeddings0, I_embeddings0, mix_out0, mix_out0)
        m_w1 = m_w1 + m_w2
        patch_proj = self.projection_layer(mix_out)
        local_embeddings = patch_proj.view(B, num_features, seq_len // self.patch_size, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4).contiguous()
        local_embeddings1 = local_embeddings.view(B, -1, num_features, self.d_proj)[:, :seq_len, :, :]
        patch_proj2 = self.projection_layer(mix_out2)
        local_embeddings = patch_proj2.view(B, num_features, seq_len // self.patch_size, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4).contiguous()
        local_embeddings2 = local_embeddings.view(B, -1, num_features, self.d_proj)[:, :seq_len, :, :]
        return (local_embeddings1, m_w1, loss_sc, local_embeddings2)

    def compute_cl(self, I_emb, TS_emb, labels, num_features=1):
        if self.training:
            raise RuntimeError('VETime submission supports frozen inference only')
        return 0.0


class VETIME_mv(VETIME):

    def __init__(self, config_v, vision_model, config_t, ts_model, model_name=None, **kwargs):
        super().__init__(config_v, vision_model, config_t, ts_model, model_name=None, **kwargs)
        self.vit_encoder = vision_model
        v_dim = vision_model.hidden_size
        t_dim = config_t.d_model
        self.name = model_name
        self.MAX_L = vision_model.MAX_L
        t_dim2 = int(t_dim * 2)
        self.mlp_i = nn.Sequential(nn.Linear(v_dim, t_dim2), nn.GELU(), nn.Linear(t_dim2, t_dim), nn.LayerNorm(t_dim))
        self.pos_emb_v = nn.Parameter(torch.zeros(1, self.MAX_L, v_dim))
        nn.init.normal_(self.pos_emb_v, std=0.02)
        self.I_att_mv = V_Attention_mv(t_dim)
        self.ts_encoder = ts_model

    def forward(self, hidden_states, time_series, att_mask=None, init_img_size=None, pos=None, mask=None, labels=None):
        (TS_embeddings0, local_embeddings0, patch_mask) = self.ts_encoder(time_series, att_mask)
        (B, seq_len, num_features) = time_series.size()
        (image_features, _) = self.vit_encoder(hidden_states, None, True)
        I_embeddings = self.vit_encoder.unfold_image(image_features, init_img_size)
        pos_emb_v = torch.repeat_interleave(self.pos_emb_v[:, :I_embeddings.size(1) // num_features, :], repeats=num_features, dim=1)
        I_embeddings = self.mlp_i(I_embeddings + pos_emb_v)
        feature_id = torch.arange(num_features, device=I_embeddings.device).repeat_interleave(seq_len // self.patch_size)
        feature_id = feature_id.unsqueeze(0).expand(B, -1)
        I_embeddings0 = self.I_att_mv(I_embeddings, patch_mask, feature_id)
        (I_embeddings, TS_embeddings) = self.fusion(I_embeddings0, TS_embeddings0, patch_mask)
        loss_sc = self.compute_cl(I_embeddings, TS_embeddings, labels, num_features)
        mix_out0 = torch.cat([TS_embeddings, I_embeddings], dim=-1)
        (mix_out, m_w1) = self.mm_w(mix_out0, TS_embeddings0, I_embeddings0, mix_out0)
        (mix_out2, m_w2) = self.mm_w(mix_out0, TS_embeddings0, I_embeddings0, mix_out0, mix_out0)
        m_w1 = m_w1 + m_w2
        patch_proj = self.projection_layer(mix_out)
        local_embeddings = patch_proj.view(B, num_features, seq_len // self.patch_size, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4).contiguous()
        local_embeddings1 = local_embeddings.view(B, -1, num_features, self.d_proj)[:, :seq_len, :, :]
        patch_proj2 = self.projection_layer(mix_out2)
        local_embeddings = patch_proj2.view(B, num_features, seq_len // self.patch_size, self.patch_size, self.d_proj)
        local_embeddings = local_embeddings.permute(0, 2, 3, 1, 4).contiguous()
        local_embeddings2 = local_embeddings.view(B, -1, num_features, self.d_proj)[:, :seq_len, :, :]
        return (local_embeddings1, m_w1, loss_sc, local_embeddings2)


@contextmanager
def _image_seed(seed):
    (numpy_state, python_state) = (np.random.get_state(), random.getstate())
    try:
        np.random.seed(seed)
        random.seed(seed)
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


@contextmanager
def _model_seed(seed, device):
    devices = [] if device.type != 'cuda' else [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        yield


def _local_attention(module, query, key, value, freqs, query_id=None, kv_id=None, attn_mask=None, *, radius):
    if radius not in (0, 1, 2, 3, 4, 6, 8) or module.num_features != 1 or query_id is not None or (kv_id is not None):
        raise ValueError('Unsupported univariate local attention')
    if query.ndim != 3 or key.shape != query.shape or value.shape != query.shape:
        raise ValueError('Expected matching self-attention tensors')
    (batch, count, width) = query.shape
    if width != module.embed_dim or freqs.shape != (count, width // 2):
        raise ValueError('Attention projection or RoPE coverage differs')
    valid = torch.ones((batch, count), dtype=torch.bool, device=query.device) if attn_mask is None else attn_mask
    if valid.dtype != torch.bool or valid.shape != (batch, count) or (not valid.any(dim=1).all()):
        raise ValueError('Invalid attention validity mask')
    first = module.apply_rope(module.q_proj(query), freqs)
    second = module.apply_rope(module.k_proj(key), freqs)
    third = module.v_proj(value)
    (first, second, third) = [tensor.view(batch, count, module.num_heads, module.head_dim).transpose(1, 2) for tensor in (first, second, third)]
    positions = torch.arange(count, device=query.device)
    offset = positions[:, None] - positions[None, :]
    allowed = (offset.abs() <= radius)[None, None] & valid[:, None, None, :]
    result = F.scaled_dot_product_attention(first, second, third, attn_mask=allowed, is_causal=False)
    result = module.out_proj(result.transpose(1, 2).contiguous().view(batch, count, width))
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite local attention output')
    return result


@contextmanager
def _attention_policy(model, radii):
    layers = model.ts_encoder.ts_encoder.transformer_encoder.layers
    if len(layers) != 8 or len(radii) != 8:
        raise ValueError('Expected eight original temporal layers')
    (missing, saved) = (object(), [])
    try:
        for (layer, radius) in zip(layers, radii):
            attention = layer.self_attn
            saved.append((attention, attention.__dict__.get('forward', missing)))
            attention.forward = MethodType(partial(_local_attention, radius=radius), attention)
        yield
    finally:
        for (attention, previous) in reversed(saved):
            if previous is missing:
                attention.__dict__.pop('forward', None)
            else:
                attention.forward = previous


def _u_chunks(length, window, capacity):
    count = math.ceil(length / 16)
    if length <= window and count <= capacity:
        return [(0, count * 16)]
    limit = min(window // 16, capacity)
    if limit < 1:
        raise ValueError('Invalid model context capacity')
    parts = math.ceil(count / limit)
    (quotient, remainder) = divmod(count, parts)
    (ranges, start) = ([], 0)
    for index in range(parts):
        end = start + (quotient + (index < remainder)) * 16
        ranges.append((start, end))
        start = end
    return ranges


def _u_prepare(data, seed):
    (length, channels) = data.shape
    normalized = (data - data.mean(axis=0, keepdims=True)) / (data.std(axis=0, keepdims=True) + 1e-08)
    with _image_seed(seed):
        (image, period, pad) = ts2image_Test(normalized, 16, img_size=224, T_sqrt=False)
    padded = math.ceil(length / 16) * 16
    (image, pad) = (np.asarray(image), np.asarray(pad))
    if image.shape != (3, channels, padded) or pad.shape != (channels, 3):
        raise ValueError('Unexpected original image conversion shape')
    if not np.isfinite(image).all() or not np.isfinite(pad).all() or (not np.isfinite(period)):
        raise ValueError('Nonfinite image conversion')
    series = F.pad(torch.tensor(normalized, dtype=torch.float32).unsqueeze(0), (0, 0, 0, padded - length), value=0.0)
    mask = torch.arange(padded)[None, :] < length
    return (series, mask, torch.tensor(image, dtype=torch.float32).unsqueeze(0), np.asarray([period], dtype=np.float32), torch.tensor(pad, dtype=torch.float32).unsqueeze(0))


def _u_nearest(features, fraction):
    if features.ndim != 3 or features.shape[0] != 1 or features.shape[1] < 2 or (not torch.isfinite(features).all()):
        raise ValueError('Expected finite full-model patch features')
    (count, dimension) = features.shape[1:]
    norms = features.square().sum(dim=-1, keepdim=True)
    distances = ((norms + norms.transpose(1, 2) - 2 * features @ features.transpose(1, 2)) / dimension).clamp_min(0)
    steps = torch.arange(count, device=features.device)
    radius = min(max(1, math.ceil(count * fraction)), (count - 2) // 2)
    result = distances.masked_fill(((steps[:, None] - steps[None, :]).abs() <= radius)[None], float('inf')).amin(dim=-1)
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite nearest-neighbor scores')
    return result


def _u_phase(model, data, recipe, seed, device):
    (series, mask, image, period, pad) = _u_prepare(data, seed)
    ranges = _u_chunks(len(data), recipe['window'], int(model.pos_emb_v.shape[1]))
    (pieces, calls) = ([], [0])

    def collect(module, args, output):
        if calls[0] % 2 == 1:
            values = _u_nearest(output[0], recipe['exclusions'][0])
            pieces.append(values.repeat_interleave(16, dim=1)[0].float().cpu().numpy())
        calls[0] += 1
    hook = model.mm_w.register_forward_hook(collect)
    try:
        with _model_seed(seed, device):
            for (start, end) in ranges:
                (folded, size) = model.vit_encoder.fold_image(image[..., start:end].to(device), period, pad.to(device), img_size=224, T_sqrt=False)
                model(folded, series[:, start:end].to(device), mask[:, start:end].to(device), size)
    finally:
        hook.remove()
    if len(pieces) != len(ranges) or calls[0] != 2 * len(ranges) or sum(map(len, pieces)) != series.shape[1]:
        raise ValueError('Incomplete full-model coverage')
    return np.concatenate(pieces)[:len(data)]


@torch.inference_mode()
def _predict_u(model, data, config):
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] != 1 or len(data) < 2 or (not np.isfinite(data).all()):
        raise ValueError('Expected finite univariate [T,1] input with T >= 2')
    recipe, seed = config, config['seed']
    if model.patch_size != 16 or model.vit_encoder.patch_size != 16:
        raise ValueError('Expected matching 16-point patches')
    device = next(model.parameters()).device
    phases = []
    with _attention_policy(model, recipe['layer_radii']):
        for offset in recipe['phases']:
            shifted = np.pad(data, ((offset, 0), (0, 0)), mode='reflect') if offset else data
            values = _u_phase(model, shifted, recipe, seed, device)[offset:offset + len(data)]
            phases.append((rankdata(values, method='average') - 0.5) / len(data))
    scores = np.median(np.stack(phases, axis=-1), axis=-1)
    if scores.shape != (len(data),) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid complete point scores')
    return scores


def as_series(data):
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or min(x.shape) < 1 or (not np.isfinite(x).all()):
        raise ValueError('Expected nonempty finite [T,C] data')
    return x


def plan_chunks(T, patch_size, max_length, channels, capacity=None, max_tokens=None):
    if min(T, patch_size, max_length, channels) < 1 or max_length < patch_size:
        raise ValueError('Invalid chunk configuration')
    n = math.ceil(T / patch_size)
    cap = min([v for v in (capacity, max_tokens) if v is not None], default=None)
    cap_patches = None if cap is None else cap // channels
    if cap_patches is not None and cap_patches < 1:
        raise ValueError(f'Token capacity {cap} cannot fit {channels} channels')
    if T <= max_length and (cap_patches is None or n <= cap_patches):
        return [(0, n * patch_size)]
    max_patches = max_length // patch_size
    if cap_patches is not None:
        max_patches = min(max_patches, cap_patches)
    parts = math.ceil(n / max_patches)
    (q, r) = divmod(n, parts)
    (start, ranges) = (0, [])
    for i in range(parts):
        end = start + (q + (i < r)) * patch_size
        ranges.append((start, end))
        start = end
    if start != n * patch_size:
        raise RuntimeError('Internal chunk coverage error')
    return ranges


def _m_prepare(data, P, opts, image_converter=None):
    if image_converter is None:
        image_converter = ts2image_Test
    x = as_series(data)
    (T, C) = x.shape
    if T < 2:
        raise ValueError('Upstream period finder squeezes length-1 inputs; resolve explicitly before formal evaluation')
    norm = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1e-08)
    with _image_seed(opts.seed):
        (image, period, pad) = image_converter(norm, P, img_size=opts.img_size, T_sqrt=opts.T_sqrt)
    T_pad = math.ceil(T / P) * P
    image = np.asarray(image)
    pad = np.asarray(pad)
    if image.shape != (3, C, T_pad) or pad.shape != (C, 3):
        raise ValueError(f'Unexpected upstream image/padding shapes: {image.shape}, {pad.shape}; expected {(3, C, T_pad)}, {(C, 3)}. Inspect pre_image.py; do not truncate or synthesize scores.')
    if not np.isfinite(image).all() or not np.isfinite(pad).all() or (not np.isfinite(period)):
        raise ValueError('Nonfinite upstream preprocessing result')
    ts = F.pad(torch.tensor(norm, dtype=torch.float32).unsqueeze(0), (0, 0, 0, T_pad - T), value=0.0)
    mask = torch.arange(T_pad)[None, :] < T
    return (ts, mask, torch.tensor(image, dtype=torch.float32).unsqueeze(0), np.asarray([period], dtype=np.float32), torch.tensor(pad, dtype=torch.float32).unsqueeze(0))


@dataclass(frozen=True)
class InferenceOptions:
    seed: int = 2024
    img_size: int = 224
    T_sqrt: bool = False
    max_tokens: Optional[int] = None

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2 ** 32:
            raise ValueError('seed must be a uint32-compatible integer')
        if type(self.img_size) is not int or self.img_size < 1:
            raise ValueError('invalid img_size')
        if type(self.T_sqrt) is not bool:
            raise ValueError('T_sqrt must be boolean')
        if self.max_tokens is not None and (type(self.max_tokens) is not int or self.max_tokens < 1):
            raise ValueError('max_tokens must be a positive integer or null')


RADII = (0.02, 0.05, 0.1)
FRACTIONS = (0.0, 0.01, 0.05)
COLUMNS = tuple((radius, fraction) for radius in RADII for fraction in FRACTIONS)


def density_context(features, device='cuda:0'):
    features = np.asarray(features)
    if features.ndim != 3 or min(features.shape) < 1 or features.shape[1] < 2 or (not np.isfinite(features).all()):
        raise ValueError('Expected finite [C,N,D] with at least two patches')
    (channels, count, dimension) = features.shape
    references = torch.linspace(0, count - 1, min(count, 1024), device=device).round().long()
    numbers = [1 if fraction == 0 else math.ceil(len(references) * fraction) for fraction in FRACTIONS]
    response = np.empty((channels, count, len(COLUMNS)), dtype=np.float32)
    for start in range(0, channels, 4):
        current = torch.as_tensor(features[start:start + 4], device=device)
        current = (current.double() - current.double().mean(dim=1, keepdim=True)).float()
        values = F.avg_pool1d(F.pad(current.transpose(1, 2), (4, 4), mode='replicate'), 9, 1).transpose(1, 2)
        bank = values[:, references]
        bank_norm = bank.square().sum(dim=-1)[:, None]
        for begin in range(0, count, 256):
            query = values[:, begin:begin + 256]
            distances = (query.square().sum(dim=-1, keepdim=True) + bank_norm - 2 * query @ bank.transpose(1, 2)).clamp_min(0) / dimension
            indices = torch.arange(begin, begin + query.shape[1], device=device)
            separation = (indices[:, None] - references[None]).abs()
            for (number, fraction) in enumerate(RADII):
                radius = min(max(1, math.ceil(count * fraction)), (count - 2) // 2)
                neighbors = distances.masked_fill((separation <= radius)[None], float('inf')).topk(max(numbers), dim=-1, largest=False, sorted=True).values
                if not torch.isfinite(neighbors).all():
                    raise ValueError('Insufficient distant references')
                for (column, nearest) in enumerate(numbers):
                    response[start:start + len(current), begin:begin + len(indices), number * 3 + column] = neighbors[..., :nearest].mean(dim=-1).cpu().numpy()
    return response.mean(axis=0)


def compose_scores(base, distances, config):
    (base, distances) = (np.asarray(base), np.asarray(distances))
    if base.ndim != 1 or len(base) < 1 or distances.shape != (len(base), 9) or (not np.isfinite(base).all()) or (not np.isfinite(distances).all()) or np.any((base < 0) | (base > 1)) or np.any(distances < 0):
        raise ValueError('Invalid original full-model classification/distance outputs')
    (width, weight) = (config['smooth_width'], config['class_weight'])
    classification = uniform_filter1d(base, size=width, mode='nearest')
    novelty = uniform_filter1d(distances[:, 5], size=width, mode='nearest')
    classification = (rankdata(classification, method='average') - 0.5) / len(base)
    novelty = (rankdata(novelty, method='average') - 0.5) / len(base)
    return weight * classification + (1 - weight) * novelty


BRANCHES = ('vit_encoder', 'ts_encoder', 'fusion', 'mm_w', 'anomaly_head')


@torch.inference_mode()
def _predict_m(model, data, config, return_details=False):
    x = as_series(data)
    (length, channels) = x.shape
    device = next(model.parameters()).device
    if model.patch_size != config['patch_size']:
        raise ValueError('Checkpoint patch size differs from frozen inference')
    model.config.num_features = channels
    model.ts_encoder.ts_encoder.num_features = channels
    ranges = plan_chunks(length, model.patch_size, config['window'], channels, model.pos_emb_v.shape[1] * channels, config['max_tokens'])
    (series, mask, image, period, padding) = _m_prepare(x, model.patch_size, InferenceOptions(seed=config['seed'], img_size=config['img_size'], T_sqrt=config['T_sqrt']))
    calls = {name: 0 for name in BRANCHES}
    (pieces, rows, handles) = ([], [], [])
    counter = 0

    def capture(module, args, output):
        nonlocal counter
        if counter % 2 == 0:
            tokens = output[0]
            if tokens.ndim != 3 or tokens.shape[0] != 1 or tokens.shape[1] % channels:
                raise ValueError('Invalid original multivariate expert layout')
            pieces.append(tokens.reshape(channels, -1, tokens.shape[-1]).cpu().numpy())
        counter += 1
    try:
        handles.append(model.mm_w.register_forward_hook(capture))
        for name in BRANCHES:

            def record(module, args, output, name=name):
                calls[name] += 1
            handles.append(getattr(model, name).register_forward_hook(record))
        with _model_seed(config['seed'], device):
            for (start, end) in ranges:
                (folded, size) = model.vit_encoder.fold_image(image[..., start:end].to(device), period, padding.to(device), img_size=config['img_size'], T_sqrt=config['T_sqrt'])
                (first, _, _, _) = model(folded * 1.0, series[:, start:end].to(device), mask[:, start:end].to(device), size)
                rows.append(model.anomaly_head(first).mean(dim=-2).softmax(dim=-1)[0, :, 1].cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    if counter != calls['mm_w'] or counter != 2 * len(pieces) or min(calls.values()) < 1:
        raise ValueError('Incomplete original full-model inference')
    features = np.concatenate(pieces, axis=1)
    if features.shape[1] != math.ceil(length / model.patch_size):
        raise ValueError('Incomplete original fused feature coverage')
    base = np.concatenate(rows)[:length]
    distances = np.repeat(density_context(features, device), model.patch_size, axis=0)[:length]
    scores = compose_scores(base, distances, config)
    if return_details:
        return (scores, dict(base=base, distances=distances, branch_calls=calls, chunks=[list(value) for value in ranges]))
    return scores


def _resolve_checkpoint(variant, checkpoint=None, model_id=HF_REPO_ID, cache_dir=None):
    checkpoint_name = MULTI_CHECKPOINT if variant == "M" else UNI_CHECKPOINT
    if checkpoint is not None:
        path = os.path.expanduser(str(checkpoint))
        if os.path.isdir(path):
            path = os.path.join(path, os.path.basename(checkpoint_name))
        if not os.path.exists(path):
            raise FileNotFoundError(f"VETime checkpoint not found: {path}")
        return path
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("VETime requires huggingface_hub to download checkpoints automatically.") from exc
    try:
        return hf_hub_download(repo_id=model_id, filename=checkpoint_name, cache_dir=cache_dir)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download VETime checkpoint '{checkpoint_name}' from '{model_id}'. "
            "Please check network access or pass a local checkpoint path."
        ) from exc


def _load_model(variant, input_c, checkpoint, device):
    target = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("state_dict", payload.get("model_state_dict", payload))
    state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}

    config = TimeSeriesConfig(num_features=1 if variant == "U" else 2)
    vision = V_model()
    native = VETIME if variant == "U" else VETIME_mv
    model = native(vision.config, vision, config, TS_Model(config), f"VETime_{variant}").float()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError("Failed to load VETime checkpoint. Check the U/M variant and model architecture.") from exc
    if variant == "M":
        model.config.num_features = input_c
        model.ts_encoder.ts_encoder.num_features = input_c
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return model.to(target).eval().requires_grad_(False)


class VETime(BaseDetector):
    def __init__(self, variant, input_c=1, device=None, checkpoint=None,
                 model_id=HF_REPO_ID, cache_dir=None,
                 win_size=None, max_tokens=2048,
                 contamination=0.1):
        super().__init__(contamination=contamination)
        if variant not in ("U", "M"):
            raise ValueError("variant must be U or M")
        if int(input_c) < 1 or (variant == "U" and int(input_c) != 1):
            raise ValueError(f"Invalid channel count for VETime-{variant}: {input_c}")
        win_size = (15008 if variant == "U" else 5000) if win_size is None else win_size
        if not isinstance(win_size, int) or isinstance(win_size, bool) or win_size < 16:
            raise ValueError("win_size must be an integer >= 16")

        self._config = {"seed": 2024, "window": win_size}
        if variant == "U":
            self._config.update(layer_radii=(8, 6, 6, 4, 3, 2, 1, 0),
                                phases=(0, 4, 8, 12), exclusions=(0.1,))
        else:
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens < int(input_c)):
                raise ValueError("max_tokens must be an integer >= input_c or None")
            self._config.update(img_size=224, T_sqrt=False, patch_size=16,
                                max_tokens=max_tokens, smooth_width=64, class_weight=0.25)
        self.model_name = "VETime"
        self.variant = variant
        self.input_c = int(input_c)
        self.device = device
        self.model_id = model_id or HF_REPO_ID
        self.cache_dir = cache_dir
        self.checkpoint = _resolve_checkpoint(variant, checkpoint, self.model_id, cache_dir)
        self.model = _load_model(variant, self.input_c, self.checkpoint, device)

    def decision_function(self, X):
        data = np.asarray(X)
        if data.ndim == 1:
            data = data[:, None]
        if (data.ndim != 2 or len(data) < 2 or data.shape[1] != self.input_c
                or not np.issubdtype(data.dtype, np.number) or not np.isrealobj(data)
                or not np.isfinite(data).all()):
            raise ValueError(f"Expected finite [T,{self.input_c}] input with T >= 2")
        self.model.eval()
        with torch.inference_mode():
            predict = _predict_u if self.variant == "U" else _predict_m
            score = predict(self.model, data.copy(), self._config)
        score = np.asarray(score)
        if score.shape != (len(data),) or not np.issubdtype(score.dtype, np.floating) or not np.isfinite(score).all():
            raise ValueError("Expected one finite continuous anomaly score per input time point")
        return score

    def zero_shot(self, X):

        self.decision_scores_ = self.decision_function(X)
        return self.decision_scores_

    def fit(self, X, y=None):
        self.zero_shot(X)
        return self
