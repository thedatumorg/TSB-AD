# SPDX-License-Identifier: Apache-2.0
# Adapted for TSB-AD inference from ayumurephael/SRSA, commit
# a972ea314620b104a7f767b6911d28d908308c49. Source and modification notes are in __init__.py.
import math

import torch
from torch import nn
import torch.nn.functional as F

from .attention import MultiHeadAttention, StateLinear, masked_rows
from .routing import SoftRoutedChannelAttention


class CorrectedProjection(nn.Module):
    """An affine map plus an initially zero learned nonlinear correction."""
    def __init__(self, in_features, out_features, linear_only=False):
        super().__init__()
        self.skip = StateLinear(in_features, out_features)
        self.hidden = None if linear_only else StateLinear(in_features, out_features)
        self.correction = None if linear_only else StateLinear(out_features, out_features)

    def forward(self, x):
        base = self.skip(x)
        if self.correction is None:
            return base
        return base + self.correction(F.gelu(self.hidden(x)))


def feed_forward(dim, bias=True):
    return nn.Sequential(StateLinear(dim, dim * 4, bias=bias), nn.GELU(),
                         StateLinear(dim * 4, dim, bias=bias))


def patch_positions(time, row_valid, patch_width, dim):
    # FP64 subtraction before reduction prevents loss of precision at large epochs.
    clock = time.double()
    delta = clock[:, 1:] - clock[:, :-1]
    good = row_valid[:, 1:] & row_valid[:, :-1] & (delta > 0)
    if clock.shape[1] == 1:
        step = torch.ones_like(clock[:, 0])
    else:
        ordered = torch.sort(torch.where(good, delta, torch.inf), dim=-1).values
        count = good.sum(dim=-1, keepdim=True)
        lo = ordered.gather(1, ((count - 1).clamp_min(0) // 2))
        hi = ordered.gather(1, (count // 2))
        step = torch.where(count > 0, (lo + hi) / 2, 1.0).squeeze(1)
    relative = torch.where(row_valid, clock - clock[:, :1], 0.0)
    patch_time = relative.unflatten(-1, (-1, patch_width)).sum(dim=-1)
    n = row_valid.unflatten(-1, (-1, patch_width)).sum(dim=-1).clamp_min(1)
    pos = patch_time / (n * patch_width * step[:, None])
    k = torch.arange(0, dim, 2, device=time.device, dtype=torch.float64)
    phase = pos[:, :, None] * torch.exp(k * (-math.log(10000.0) / dim))
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)


class DualStreamBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        s = cfg.stream_width
        self.time_norm = nn.LayerNorm(s)
        self.time_attention = MultiHeadAttention(s, cfg.temporal_heads)
        self.channel_norm = nn.LayerNorm(s)
        self.channel_attention = SoftRoutedChannelAttention(cfg)
        self.t_ff_norm = nn.LayerNorm(s)
        self.c_ff_norm = nn.LayerNorm(s, bias=False)
        self.t_ff = feed_forward(s)
        self.c_ff = feed_forward(s, bias=False)

    def forward(self, temporal, relational, query_valid, source_visible):
        time_input = self.time_norm(temporal).flatten(0, 1)
        query = query_valid.flatten(0, 1)
        source = source_visible.flatten(0, 1)
        context = self.time_attention(time_input, time_input, source, query)
        a = masked_rows(temporal + context.reshape_as(temporal), query_valid)
        args = (self.channel_norm(a), relational, query_valid, source_visible)
        evidence = self.channel_attention(*args)
        b = masked_rows(relational + evidence, query_valid)
        temporal = masked_rows(a + self.t_ff(self.t_ff_norm(a)), query_valid)
        relational = masked_rows(b + self.c_ff(self.c_ff_norm(b)), query_valid)
        return temporal, relational


class SeedPool(nn.Module):
    """Shared learned seeds; the whole residual path vanishes on empty sets."""
    def __init__(self, dim, heads, seeds, source_chunk=None):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(seeds, dim))
        nn.init.normal_(self.seeds, std=0.02)
        self.q_norm = nn.LayerNorm(dim)
        self.kv_norm = nn.LayerNorm(dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.attention = MultiHeadAttention(dim, heads)
        self.ff = feed_forward(dim)
        self.source_chunk = source_chunk

    def forward(self, memory, valid):
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        # Match residual dtype to the surrounding features under mixed precision.
        seed = seed.to(memory.dtype)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid,
                                  query_ok, self.source_chunk)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


class AnomalyModel(nn.Module):
    """The pretrained SRSA encoder and point head; tensors keep their original names."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        w, s, d = config.patch_width, config.stream_width, config.final_width
        self.tokenizer = CorrectedProjection(3*w, s)
        self.blocks = nn.ModuleList(DualStreamBlock(config) for _ in range(config.blocks))
        self.t_final = nn.LayerNorm(s)
        self.c_final = nn.LayerNorm(s, bias=False)
        self.unpatch = StateLinear(d, w*d)
        self.point_pool = SeedPool(d, config.readout_heads, config.point_seeds, config.source_chunk_size)
        self.point_compress = CorrectedProjection(config.point_seeds*d, d)
        self.point_score = nn.Sequential(nn.LayerNorm(d), StateLinear(d, 1))

    def forward(self, values, observed, time, channel_valid):
        temporal, valid, obs, _ = self._tokenize_with_positions(values, observed, time, channel_valid, None)
        relational = torch.zeros_like(temporal)
        for block in self.blocks:
            temporal, relational = block(temporal, relational, valid, valid)
        encoded = masked_rows(torch.cat((self.t_final(temporal), self.c_final(relational)), dim=-1), valid)
        w = self.config.patch_width
        chunk = self.config.patch_chunk_size
        scores = []
        for start in range(0, encoded.shape[2], chunk):
            stop = min(start + chunk, encoded.shape[2])
            scores.append(self._point_chunk(encoded[:, :, start:stop], obs[:, :, start*w:stop*w]))
        length = values.size(1)
        return torch.cat(scores, dim=-1)[:, :length], obs.any(dim=1)[:, :length]

    def _tokenize_with_positions(self, values, observed, time, channel_valid, row_valid):
        if values.ndim != 3 or min(values.shape) < 1 or observed.shape != values.shape:
            raise ValueError("Expected nonempty values and observed tensors [batch,time,channel].")
        b, t, c = values.shape
        if time.shape != (b,t) or channel_valid.shape != (b,c):
            raise ValueError("Time and channel masks must match observation axes.")
        if row_valid is None:
            row_valid = torch.ones((b, t), dtype=torch.bool, device=values.device)
        if row_valid.shape != (b,t):
            raise ValueError("row_valid must have shape [batch,time].")
        w = self.config.patch_width
        pad = (-t) % w
        rows = F.pad(row_valid.bool(), (0,pad))
        obs = observed.bool() & channel_valid.bool()[:, None, :] & row_valid.bool()[:, :, None]
        clean = torch.where(obs, values, 0.0)
        x_patch = F.pad(clean.transpose(1, 2), (0,pad)).unflatten(-1, (-1,w))
        observed_padded = F.pad(obs.transpose(1, 2), (0,pad))
        obs_patch = observed_padded.unflatten(-1, (-1,w))
        valid = obs_patch.any(dim=-1)
        row_patch = rows.unflatten(-1, (-1,w))[:,None].expand_as(obs_patch)
        patch_input = torch.cat((x_patch, obs_patch.to(clean.dtype), row_patch.to(clean.dtype)), dim=-1)
        z = self.tokenizer(patch_input)
        pos = patch_positions(F.pad(time, (0,pad)), rows, w, z.shape[-1])
        return masked_rows(z + pos[:, None].to(z.dtype), valid), valid, observed_padded, pos

    def _point_chunk(self, encoded, observed):
        b,c,p,d = encoded.shape
        w = self.config.patch_width
        projected = self.unpatch(encoded)
        points = projected.reshape(b,c,p,w,d)
        features = points.reshape(b,c,p*w,d).transpose(1,2).reshape(b*p*w,c,d)
        valid = observed.transpose(1,2).reshape(b*p*w,c)
        pooled = self.point_pool(features, valid)
        summarised = self.point_compress(pooled.flatten(1))
        logits = self.point_score(summarised).reshape(b,p*w)
        return torch.where(valid.any(-1).reshape(b,p*w), logits, 0.0)
