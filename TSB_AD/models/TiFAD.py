"""
TiFAD: Time series and Features for Anomaly Detection.

An 8M-parameter patch Transformer pretrained on synthetic series with injected anomalies only. Each univariate
channel is robustly normalized (median / IQR, then asinh) and enriched with pre-computed features (first and second
differences, local deviation and log-std, nearest-neighbour distances); the model outputs one anomaly probability per
timestamp. Multivariate series are scored channel by channel.

* TiFAD_ZS (zero-shot): the per-timestamp probabilities (mean over channels). No training on the target series.
* TiFAD (semi-supervised): the robust-z model logits are combined with two scores calibrated on the anomaly-free
  training prefix, WSK (multiscale window-statistics kNN) and DiffZ (robust z-score of absolute first differences),
  adapted from Syntropic (TSB-AD PR #82) and the statistical component of CHARM_kNN (TSB-AD PR #74).
  Univariate: 2 * model + 1 * WSK + 0.5 * DiffZ. Multivariate: calibrated top-channel logits + 2 * joint WSK.

The weights and the training checkpoint were selected on the
tuning splits only. The pretrained weights are downloaded from Hugging Face at a pinned revision.

Author: Samy-Melwan Vilhes (samy-melwan.vilhes@insa-rouen.fr), LITIS, INSA Rouen Normandie
License: Apache-2.0
"""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from scipy.ndimage import maximum_filter1d
from scipy.signal import argrelextrema
from statsmodels.tsa.stattools import acf

from .base import BaseDetector

HF_REPO = "vilhess/patch-anomaly-detector"
HF_REVISION = "720dc5bbbde2451456d02a12f63de15b4d869e2f"
HF_FILE = "model.pt"


@dataclass
class ModelConfig:
    patch_len: int = 16
    d_model: int = 256
    n_heads: int = 8
    n_layers_encoder: int = 8
    input_diffs: int = 2
    local_stats: tuple = (9, 33)
    nn_dist: tuple = (32, 128)
    revin_asinh: bool = True
    head_skip: bool = True
    local_std_eps: float = 1e-2
    nn_dist_eps: float = 1e-2
    max_infer_len: int = 10_192

    def __post_init__(self):
        self.local_stats = tuple(int(w) for w in self.local_stats)
        self.nn_dist = tuple(int(L) for L in self.nn_dist)

    @property
    def n_channels(self):
        return 1 + self.input_diffs + 2 * len(self.local_stats) + len(self.nn_dist) + 1


class _RotaryEmbedding(nn.Module):
    # rotary position embedding on the first `dim` features of each head (same as rotary_embedding_torch 0.8.x with
    # default arguments); `freqs` is kept as a parameter so that checkpoints trained with that library load as is
    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    @staticmethod
    def _rotate_half(x):
        x = rearrange(x, "... (d r) -> ... d r", r=2)
        x1, x2 = x.unbind(dim=-1)
        return rearrange(torch.stack((-x2, x1), dim=-1), "... d r -> ... (d r)")

    def rotate_queries_or_keys(self, t):
        pos = torch.arange(t.shape[-2], device=t.device, dtype=t.dtype)
        freqs = torch.einsum("..., f -> ... f", pos.type(self.freqs.dtype), self.freqs).repeat_interleave(2, dim=-1)
        rot = freqs.shape[-1]
        mid = t[..., :rot]
        out = torch.cat((mid * freqs.cos() + self._rotate_half(mid) * freqs.sin(), t[..., rot:]), dim=-1)
        return out.type(t.dtype)


class RevIN(nn.Module):
    def __init__(self, use_asinh=True, eps=1e-5, min_std_ratio=0.1):
        super().__init__()
        self.use_asinh = use_asinh
        self.eps = eps
        self.min_std_ratio = min_std_ratio

    def get_statistics(self, x, mask=None):
        assert x.dim() == 3, "Input tensor must be (batch, signal_len, n_variate)"
        x = x.float()
        if mask is not None:
            x = x.masked_fill(~mask[..., None], float("nan"))
        centre = torch.nanmedian(x, dim=1, keepdim=True).values
        quartiles = torch.nanquantile(x, torch.tensor([0.25, 0.75], device=x.device), dim=1, keepdim=True)
        iqr = quartiles[1] - quartiles[0]
        mean = torch.nanmean(x, dim=1, keepdim=True)
        std = torch.sqrt(torch.nanmean((x - mean) ** 2, dim=1, keepdim=True))
        scale = torch.maximum(iqr / 1.349, self.min_std_ratio * std).clamp_min(self.eps)
        return centre, scale

    def normalize(self, x, stats):
        centre, scale = stats
        out = (x.float() - centre) / scale
        if self.use_asinh:
            out = torch.asinh(out)
        return out

    def forward(self, x, mode="norm", mask=None):
        if mode != "norm":
            raise NotImplementedError(f"Mode '{mode}' not implemented.")
        return self.normalize(x, self.get_statistics(x, mask))


class ResidualBlock(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim):
        super().__init__()
        self.hidden_layer = nn.Linear(in_dim, hid_dim)
        self.output_layer = nn.Linear(hid_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)
        self.act = nn.SiLU()

    def forward(self, x):
        hid = self.act(self.hidden_layer(x))
        out = self.output_layer(hid)
        res = self.residual_layer(x)
        return out + res


class PerDimScale(nn.Module):
    def __init__(self, num_dims: int):
        super().__init__()
        self.num_dims = num_dims
        self.per_dim_scale = nn.Parameter(torch.zeros(num_dims))
        self._RECIPROCAL_OF_SOFTPLUS_0 = 1.442695041

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x
            * self._RECIPROCAL_OF_SOFTPLUS_0
            / math.sqrt(self.num_dims)
            * torch.nn.functional.softplus(self.per_dim_scale)
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert (
            d_model % n_heads == 0
        ), f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.WQ = nn.Linear(d_model, d_model, bias=False)
        self.WK = nn.Linear(d_model, d_model, bias=False)
        self.WV = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Linear(d_model, d_model, bias=False)

        self.out_proj = nn.Linear(d_model, d_model)

        self.head_dim = d_model // n_heads
        self.n_heads = n_heads

        self.rope = _RotaryEmbedding(dim=self.head_dim // 2)

        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.per_dim_scale = PerDimScale(self.head_dim)

    def forward(self, q, key_padding_mask=None):
        bs, batch_dim, context, dim = q.size()

        k = q
        v = q

        gated = self.gate(q)

        q = self.WQ(q).reshape(bs, batch_dim, -1, self.n_heads, self.head_dim).transpose(2, 3)
        k = self.WK(k).reshape(bs, batch_dim, -1, self.n_heads, self.head_dim).transpose(2, 3)
        v = self.WV(v).reshape(bs, batch_dim, -1, self.n_heads, self.head_dim).transpose(2, 3)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        q = self.per_dim_scale(q)

        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = key_padding_mask[:, None, None, None, :]

        values = nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=False, scale=1.0
        )

        values = values.transpose(2, 3).reshape(bs, batch_dim, -1, dim)
        values = gated.sigmoid() * values
        return self.out_proj(values)


class FeedForward(nn.Module):
    def __init__(self, d_model, multiple_of=256):
        super().__init__()

        hidden_dim = d_model * 4
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)

        self.act = nn.SiLU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)) * self.w3(x))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model=d_model, n_heads=n_heads)
        self.ln2 = nn.RMSNorm(d_model)
        self.ff = FeedForward(d_model=d_model)

    def forward(self, x, key_padding_mask=None):
        x = x + self.attn(self.ln1(x), key_padding_mask=key_padding_mask)
        return x + self.ff(self.ln2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, d_model, n_heads, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.norm = nn.RMSNorm(d_model)

    def forward(self, x, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return self.norm(x)


class Model(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        self.cfg = cfg

        self.patch_len = cfg.patch_len
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_layers_encoder = cfg.n_layers_encoder
        self.head_skip = cfg.head_skip
        self.input_diffs = cfg.input_diffs
        self.local_stats = cfg.local_stats
        self.nn_dist = cfg.nn_dist
        self.patch_in_dim = cfg.n_channels * cfg.patch_len

        self.revin = RevIN(use_asinh=cfg.revin_asinh)
        self.proj_embedding = ResidualBlock(
            in_dim=self.patch_in_dim, hid_dim=2 * self.d_model, out_dim=self.d_model
        )
        self.transformer_encoder = TransformerEncoder(d_model=self.d_model, n_heads=self.n_heads, n_layers=self.n_layers_encoder)
        ano_in = self.d_model + (self.patch_in_dim if self.head_skip else 0)
        self.ano_proj = ResidualBlock(in_dim=ano_in, hid_dim=2 * self.d_model, out_dim=self.patch_len)
        self.reco_proj = ResidualBlock(in_dim=self.d_model, hid_dim=2 * self.d_model, out_dim=self.patch_len)

        self.mask_token = nn.Parameter(torch.zeros(self.d_model))

    @staticmethod
    def local_statistics(x, visible, w, eps):
        # return x_t - mean(x_{t-w/2:t+w/2} \ x_t) and log(std(x_{t-w/2:t+w/2}))
        B, T, V = x.shape
        m = visible.float()
        xv = x.float() * m
        ones = torch.ones(1, 1, w, device=x.device)

        def window_sum(z):
            z = rearrange(z, "b t v -> (b v) 1 t")
            return rearrange(F.conv1d(z, ones, padding=w // 2), "(b v) 1 t -> b t v", b=B, v=V)

        n, s1, s2 = window_sum(m), window_sum(xv), window_sum(xv * xv)
        n_loo = n - m
        mean_loo = (s1 - xv) / n_loo.clamp_min(1.0)
        residual = torch.where(visible & (n_loo >= 1), x.float() - mean_loo, torch.zeros_like(mean_loo))
        mean = s1 / n.clamp_min(1.0)
        var = (s2 / n.clamp_min(1.0) - mean ** 2).clamp_min(0.0)
        log_std = torch.where(visible & (n >= 2), torch.log(var.sqrt() + eps), torch.zeros_like(var))
        return residual.to(x.dtype), log_std.to(x.dtype)

    @staticmethod
    @torch.no_grad()
    def nearest_neighbour_distance(x, visible, L, eps, max_block=2 ** 25):
        # return the distance to the nearest neighbour for each point spaced at least L apart.
        B, T, V = x.shape
        n = B * V
        feat = torch.zeros(n, T, device=x.device)
        if T < 2 * L + 1:
            return rearrange(feat, "(b v) t -> b t v", b=B, v=V).to(x.dtype)
        m = rearrange(visible, "b t v -> (b v) t")
        z = rearrange(x.float(), "b t v -> (b v) t").masked_fill(~m, 0.0)
        left = L // 2
        S = T - L + 1
        sub = z.unfold(-1, L, 1)
        ok = m.float().unfold(-1, L, 1).sum(-1) >= L - 0.5
        norms = (sub * sub).sum(-1)
        bias = norms.masked_fill(~ok, float("inf"))[:, None, :]
        sub_t = sub.transpose(1, 2).contiguous()
        idx = torch.arange(S, device=x.device)
        best = torch.empty(n, S, device=x.device)
        rows = max(1, max_block // max(1, n * S))
        for r0 in range(0, S, rows):
            r1 = min(S, r0 + rows)
            d = torch.baddbmm(bias, sub[:, r0:r1], sub_t, alpha=-2.0)
            trivial = (idx[r0:r1, None] - idx[None, :]).abs() < L
            d += torch.zeros(trivial.shape, device=x.device).masked_fill_(trivial, float("inf"))[None]
            best[:, r0:r1] = d.min(dim=-1).values
        d2 = (best + norms).clamp_min(0.0) / L
        valid = ok & torch.isfinite(best)
        log_d = torch.log(d2.sqrt() + eps).masked_fill(~valid, float("nan"))
        log_d = log_d - torch.nanmedian(log_d, dim=1, keepdim=True).values
        feat[:, left:left + S] = torch.nan_to_num(log_d, nan=0.0)
        return rearrange(feat, "(b v) t -> b t v", b=B, v=V).to(x.dtype)

    def preprocess(self, x, mask=None, hidden=None):
        B, T, V = x.size()
        if mask is None:
            mask = torch.ones(B, T, dtype=torch.bool, device=x.device)
        mask = mask.bool()

        stats = self.revin.get_statistics(x, mask)
        x_norm = self.revin.normalize(x, stats).masked_fill(~mask[..., None], 0.0)

        visible = mask[..., None].expand(B, T, V)
        if hidden is not None:
            visible = visible & ~hidden.bool()
            x_norm = x_norm.masked_fill(hidden.bool(), 0.0)

        channels = [x_norm]
        prev, prev_mask = x_norm, visible
        for _ in range(self.input_diffs):
            diff = prev - F.pad(prev, (0, 0, 1, 0))[:, :-1]
            diff_mask = prev_mask & F.pad(prev_mask, (0, 0, 1, 0))[:, :-1]
            diff = diff.masked_fill(~diff_mask, 0.0)
            channels.append(diff)
            prev, prev_mask = diff, diff_mask
        for w in self.local_stats:
            channels.extend(self.local_statistics(x_norm, visible, w, self.cfg.local_std_eps))
        for L in self.nn_dist:
            channels.append(self.nearest_neighbour_distance(x_norm, visible, L, self.cfg.nn_dist_eps))

        pad = (-T) % self.patch_len
        if pad:
            channels = [F.pad(c, (0, 0, 0, pad)) for c in channels]
            mask = F.pad(mask, (0, pad), value=False)

        patched = [rearrange(c, "b (pn pl) v -> b v pn pl", pl=self.patch_len) for c in channels]
        observed = rearrange(mask, "b (pn pl) -> b pn pl", pl=self.patch_len)
        observed_v = observed[:, None].expand(-1, V, -1, -1).to(patched[0].dtype)

        patch_input = torch.cat(patched + [observed_v], dim=-1)
        tokens = self.proj_embedding(patch_input)
        patch_valid = observed.any(dim=-1)
        return tokens, patch_valid, stats, patch_input

    def _unpatch(self, out, T):
        return rearrange(out, "b v pn pl -> b (pn pl) v")[:, :T]

    def forward(self, x, mask=None, patch_mask=None):
        B, T, V = x.size()
        hidden = None
        if patch_mask is not None:
            hidden = patch_mask.repeat_interleave(self.patch_len, dim=-1)[..., :T].transpose(1, 2)
        tokens, patch_valid, stats, patch_input = self.preprocess(x, mask, hidden=hidden)
        if patch_mask is not None:
            tokens = torch.where(patch_mask[..., None], self.mask_token.to(tokens.dtype), tokens)

        hidden = self.transformer_encoder(tokens, key_padding_mask=patch_valid)

        ano_in = hidden
        if self.head_skip:
            if patch_mask is not None:
                patch_input = patch_input.masked_fill(patch_mask[..., None], 0.0)
            ano_in = torch.cat([hidden, patch_input.to(hidden.dtype)], dim=-1)
        ano_variate = self._unpatch(self.ano_proj(ano_in), T)
        reco = self._unpatch(self.reco_proj(hidden), T)
        ano_logits = torch.logsumexp(ano_variate.float(), dim=-1) - math.log(V)
        return {
            "ano_logits": ano_logits,
            "reco": reco,
            "stats": stats,
            "patch_valid": patch_valid,
        }

    @torch.no_grad()
    def _predict_full(self, x, mask=None):
        out = self.forward(x, mask)
        x_norm = self.revin.normalize(x, out["stats"])
        reco_error = ((out["reco"].float() - x_norm) ** 2).mean(dim=-1)
        return out["ano_logits"].float(), reco_error

    @torch.no_grad()
    def _predict_windows(self, x, max_len, stride, windows_per_batch):
        T = x.shape[0]
        starts = list(range(0, T - max_len + 1, stride))
        if starts[-1] != T - max_len:
            starts.append(T - max_len)
        pos = torch.arange(max_len, device=x.device, dtype=torch.float32)
        weight = torch.minimum(pos + 1, max_len - pos)
        logit_sum = torch.zeros(T, device=x.device)
        reco_sum = torch.zeros(T, device=x.device)
        weight_sum = torch.zeros(T, device=x.device)
        for i in range(0, len(starts), windows_per_batch):
            chunk = starts[i:i + windows_per_batch]
            windows = torch.stack([x[s:s + max_len] for s in chunk])
            logits, reco_error = self._predict_full(windows)
            for k, s in enumerate(chunk):
                logit_sum[s:s + max_len] += weight * logits[k]
                reco_sum[s:s + max_len] += weight * reco_error[k]
                weight_sum[s:s + max_len] += weight
        return logit_sum / weight_sum, reco_sum / weight_sum

    @torch.no_grad()
    def predict(self, x, mask=None, max_len=..., stride=None, windows_per_batch=8):
        # score windows of length max_len with stride if needed, then merge the scores with a weighted average (triangular weights for the overlapping regions: anomalies in the middle of a window are more likely to be detected than anomalies at the edges)
        was_training = self.training
        if max_len is ...:
            max_len = self.cfg.max_infer_len
        self.eval()
        B, T, V = x.size()
        if max_len is None or T <= max_len:
            logits, reco_error = self._predict_full(x, mask)
        else:
            stride = stride or max(1, max_len // 2)
            assert 1 <= stride <= max_len, "stride must be in [1, max_len]"
            lengths = mask.bool().sum(dim=1).tolist() if mask is not None else [T] * B
            logits = torch.zeros(B, T, device=x.device)
            reco_error = torch.zeros(B, T, device=x.device)
            for b, length in enumerate(lengths):
                if length <= max_len:
                    lg, re = self._predict_full(x[b:b + 1, :length])
                    lg, re = lg[0], re[0]
                else:
                    lg, re = self._predict_windows(x[b, :length], max_len, stride, windows_per_batch)
                logits[b, :length], reco_error[b, :length] = lg, re
        self.train(was_training)
        return {"scores": torch.sigmoid(logits), "reco_error": reco_error}




def find_period(x):
    x = np.asarray(x, dtype=float).squeeze()[:20000]
    base = 3
    auto_corr = acf(x, nlags=400, fft=True)[base:]
    local_max = argrelextrema(auto_corr, np.greater)[0]
    try:
        best = np.argsort([auto_corr[i] for i in local_max])[::-1][0]
        period = local_max[best] + base
        return 125 if period > 300 else int(period)
    except Exception:
        return 125


def robust_z(s, eps=1e-8):
    s = np.nan_to_num(np.asarray(s, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    med = np.median(s)
    iqr = np.subtract(*np.percentile(s, [75, 25]))
    return (s - med) / (iqr + eps)


def _rolling_mean_std(x, w):
    shift = x.mean()
    x = x - shift
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    mean = (c1[w:] - c1[:-w]) / w
    var = np.maximum((c2[w:] - c2[:-w]) / w - mean ** 2, 0.0)
    return mean + shift, np.sqrt(var)


def _sliding_max(x, w):
    return maximum_filter1d(x, w, mode="nearest")[w // 2: w // 2 + len(x) - w + 1]


def window_stats(x, w):
    mean, std = _rolling_mean_std(x, w)
    mx, mn = _sliding_max(x, w), -_sliding_max(-x, w)
    return np.stack([std, mx - mn, mx, mn, mean], axis=1)


def _windows_to_points(win_score, w, n):
    padded = np.concatenate([np.full(w - 1, -np.inf), win_score, np.full(w - 1, -np.inf)])
    return maximum_filter1d(padded, w)[w // 2: w // 2 + n]


def _knn_mean_dist(q, ref, k, dtype=torch.float64, chunk=8192):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    r = torch.as_tensor(ref, dtype=dtype, device=device)
    out = []
    for i in range(0, len(q), chunk):
        d = torch.cdist(torch.as_tensor(q[i:i + chunk], dtype=dtype, device=device), r)
        out.append(d.topk(k, dim=1, largest=False).values.mean(1).cpu().numpy())
    return np.concatenate(out)


def _scales(period, train_len, n):
    cands = {max(8, period // 2), period, 2 * period, 16, 64, 256}
    return sorted(c for c in cands if 4 <= c <= min(max(8, train_len // 4), n))


def window_knn(x, train_len, period, k=3, max_ref=20000, clip=None, dtype=torch.float64, eps=1e-8):
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    n = len(x)
    per_scale = []
    for w in _scales(period, train_len, n):
        feats = np.concatenate([window_stats(x[:, v], w) for v in range(x.shape[1])], axis=1)
        n_ref = max(train_len - w + 1, 1)
        mu, sd = feats[:n_ref].mean(0), feats[:n_ref].std(0) + eps
        feats = (feats - mu) / sd
        if clip is not None:
            feats = np.clip(feats, -clip, clip).astype(np.float32)
        ref = feats[:n_ref]
        if len(ref) > max_ref:
            ref = ref[np.linspace(0, len(ref) - 1, max_ref).astype(int)]
        dist = _knn_mean_dist(feats, ref, min(k, len(ref)), dtype=dtype)
        per_scale.append(robust_z(_windows_to_points(dist, w, n)))
    return np.max(per_scale, axis=0) if per_scale else np.zeros(n)


def diff_z(x, train_len, period, eps=1e-8):
    d = np.abs(np.diff(x, prepend=x[0]))
    ref = d[:max(train_len, 2)]
    med = np.median(ref)
    mad = np.median(np.abs(ref - med)) * 1.4826
    return maximum_filter1d((d - med) / (mad + eps), max(period, 1))


def calibrated_top(ch, train_len, frac=0.1, k_min=3, floor=1.0):
    n = max(64, min(train_len, ch.shape[1]))
    q50 = np.median(ch[:, :n], axis=1, keepdims=True)
    q99 = np.quantile(ch[:, :n], 0.99, axis=1, keepdims=True)
    z = (ch - q50) / np.maximum(q99 - q50, floor)
    k = max(k_min, math.ceil(frac * len(ch)))
    return np.sort(z, axis=0)[-min(k, len(z)):].mean(0)


_MODELS = {}


def _load_model(device):
    if device not in _MODELS:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
        state = torch.load(path, map_location=device, weights_only=True)
        known = ModelConfig.__dataclass_fields__
        model = Model(ModelConfig(**{k: v for k, v in state["config"].items() if k in known})).to(device).eval()
        model.load_state_dict(state["state_dict"])
        _MODELS[device] = model
    return _MODELS[device]


class TiFAD(BaseDetector):
    def __init__(self, mode="semi", max_len=10_192, points_per_batch=2 ** 17, min_prefix=32,
                 uni_weights=(2.0, 1.0, 0.5), multi_joint_weight=2.0, multi_clip=20.0, device=None):
        super().__init__()
        assert mode in ("semi", "zero-shot"), mode
        self.mode = mode
        self.max_len = max_len
        self.points_per_batch = points_per_batch
        self.min_prefix = min_prefix
        self.uni_weights = uni_weights
        self.multi_joint_weight = multi_joint_weight
        self.multi_clip = multi_clip
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.train_len_ = None

    def fit(self, X, y=None):
        self.train_len_ = None if self.mode == "zero-shot" else len(X)
        return self

    @torch.no_grad()
    def channel_scores(self, x):
        model = _load_model(self.device)
        x = torch.from_numpy(np.asarray(x, dtype=np.float32).reshape(len(x), -1)).to(self.device)
        T, V = x.shape
        per_batch = max(1, self.points_per_batch // min(T, self.max_len or T))
        out = [model.predict(x[:, v:v + per_batch].T[:, :, None], max_len=self.max_len)["scores"].float()
               for v in range(0, V, per_batch)]
        return torch.cat(out).cpu().numpy()

    def decision_function(self, X):
        x = np.asarray(X, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        T, V = x.shape
        probs = self.channel_scores(x)
        train_len = self.train_len_
        if not train_len or train_len < self.min_prefix:
            self.decision_scores_ = probs[0] if V == 1 else probs.mean(0)
            return self.decision_scores_
        train_len = int(min(train_len, T))
        p = np.clip(probs.astype(np.float64), 1e-6, 1 - 1e-6)
        pfm = np.stack([robust_z(c) for c in np.log(p) - np.log1p(-p)])
        if V == 1:
            period = find_period(x[:, 0])
            w = self.uni_weights
            score = w[0] * pfm[0] + w[1] * robust_z(window_knn(x[:, 0], train_len, period)) \
                + w[2] * robust_z(diff_z(x[:, 0], train_len, period))
        else:
            joint = window_knn(x, train_len, find_period(x[:, 0]), clip=self.multi_clip, dtype=torch.float32)
            score = robust_z(calibrated_top(pfm, train_len)) + self.multi_joint_weight * joint
        self.decision_scores_ = score
        return score
