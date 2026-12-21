# SPDX-License-Identifier: Apache-2.0
# Adapted for TSB-AD inference from ayumurephael/SRSA, commit
# a972ea314620b104a7f767b6911d28d908308c49. Source and modification notes are in __init__.py.
import torch
from torch import nn
import torch.nn.functional as F

from .attention import StateLinear, accumulation_dtype, bf16_autocast, masked_rows


def _slices(length, size):
    for start in range(0, length, size):
        yield slice(start, min(start + size, length))


def _origin_and_exp(x, valid, dim):
    """Return detached max, unnormalised weights, and zero mass for empty rows."""
    x = x.masked_fill(~valid, -torch.inf)
    maximum = x.detach().amax(dim=dim, keepdim=True)
    origin = torch.where(torch.isfinite(maximum), maximum, 0.0)
    return maximum, (x - origin).exp()


def _merge(max_a, den_a, num_a, max_b, den_b, num_b):
    maximum = torch.maximum(max_a, max_b)
    origin = torch.where(torch.isfinite(maximum), maximum, 0.0)
    a, b = (max_a - origin).exp(), (max_b - origin).exp()
    return maximum, den_a * a + den_b * b, num_a * a + num_b * b


def _route_lme(rq, rk, target, source, different, tau, time_tile):
    acc = accumulation_dtype(rq)
    p = rq.size(3)
    temperature = tau[None, :, :, None, None, None]
    dscale = rq.size(-1) ** -0.5
    maximum = total = count = None
    for tile in _slices(p, time_tile):
        pair = target[:, tile, :, None] & source[:, tile, None, :] & different
        c = (rq[:, :, :, tile] @ rk[:, :, :, tile].transpose(-1, -2)).to(acc) * dscale
        chunk_max, exp = _origin_and_exp(c * temperature, pair[:, None, None], 3)
        den = exp.sum(dim=3, keepdim=True)
        num = pair.sum(dim=1)
        if maximum is None:
            maximum, total, count = chunk_max, den, num
        else:
            new_max = torch.maximum(maximum, chunk_max)
            origin = torch.where(torch.isfinite(new_max), new_max, 0.0)
            total = total * (maximum-origin).exp() + den * (chunk_max-origin).exp()
            maximum, count = new_max, count + num
    valid = count > 0
    logsum = torch.where(valid[:, None, None, None], maximum, 0.0) + total.clamp_min(1).log()
    score = ((logsum.squeeze(3) - count.clamp_min(1).to(acc).log()[:, None, None])
             / tau[None, :, :, None, None])
    return score, valid


def _mix_tile(score, pair, visible, kv):
    """One donor tile reduced to max, mass and mixed [key;value] numerator.

    score [B,H,K,I,J]; visible [B,T,J]; kv [B,H,T,J,2e].
    Fuse K and I into the matmul's row axis to reuse KV across slots.
    """
    b,h,k,i,j = score.shape
    live = pair[:, None] & visible[:, :, None, :]
    logits = score.unsqueeze(2)
    maxlog, w = _origin_and_exp(logits, live[:, None, :, None], -1)
    den = w.sum(-1, keepdim=True)
    # w is now [B,H,T,K,I,J].
    weighted = (w.flatten(3, 4) @ kv.to(w.dtype)).unflatten(3, (k,i))
    return maxlog, den, weighted


def _attention_tile(q, kv, bias, allowed):
    """One tile of the JOINT slot/time attention, in [B,H,I,query,key] layout."""
    e = q.shape[-1]
    key, value = kv.split(e, dim=-1)
    logits = (q @ key.to(q.dtype).transpose(-1, -2)).to(accumulation_dtype(q)) * e**-0.5
    maxlog, w = _origin_and_exp(logits + bias[None, :, None], allowed[:, None, :, None, :], -1)
    return maxlog, w.sum(-1, keepdim=True), w @ value.to(w.dtype)


class SoftRoutedChannelAttention(nn.Module):
    """One independent SRSA layer. Public inputs/outputs use [B,N,P,s]."""
    def __init__(self, config):
        super().__init__()
        s, h, k = config.stream_width, config.relation_heads, config.route_slots
        self.heads, self.slots, self.head_dim = h, k, s // h
        self.route_dim, self.radius, self.tau_min = config.route_dim, config.lag_radius, config.tau_min
        self.channel_tile = config.channel_chunk_size
        self.source_tile = config.source_chunk_size
        self.time_tile = config.time_chunk_size
        if min(s,h,k,self.route_dim,self.channel_tile,self.source_tile,self.time_tile) < 1 or s % h:
            raise ValueError("SRSA requires positive dimensions/tiles and s divisible by relation_heads.")
        if k == 1 and self.route_dim != self.head_dim:
            raise ValueError("With one shared route slot, route_dim must equal stream_width/relation_heads.")
        if self.radius < 0 or not 0 < self.tau_min < 0.1:
            raise ValueError("lag_radius must be nonnegative and tau_min below the initial minimum 0.1.")
        self.q_proj = StateLinear(s,s,bias=False)
        self.k_proj = StateLinear(s,s,bias=False)
        self.v_proj = StateLinear(2*s,s,bias=False)
        self.out_proj = StateLinear(s,s,bias=False)
        self.gate_proj = StateLinear(s,s,bias=False)
        self.value_norm = nn.LayerNorm(s,bias=False)
        if k > 1:
            self.route_q = StateLinear(s,h*k*self.route_dim,bias=False)
            self.route_k = StateLinear(s,h*k*self.route_dim,bias=False)
        else:
            self.route_q = self.route_k = None
        tau0 = torch.linspace(0.1,5.0,h*k).reshape(h,k)
        self.theta = nn.Parameter(torch.expm1(tau0 - self.tau_min).log())
        self.lag_bias = nn.Parameter(torch.zeros(h,2*self.radius+1))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def _heads(self, x, dtype):
        return x.unflatten(-1,(self.heads,self.head_dim)).permute(0,3,2,1,4).to(dtype).contiguous()

    def _route_inputs(self, z, q, key, dtype):
        if self.route_q is None:
            return q.unsqueeze(2), key.unsqueeze(2)
        def pack(x):
            shape = (self.heads,self.slots,self.route_dim)
            return x.unflatten(-1,shape).permute(0,3,4,2,1,5).to(dtype).contiguous()
        return pack(self.route_q(z)), pack(self.route_k(z))

    def _route_rows(self, i, ids, rq, rk, source, tau):
        scores, supports = [], []
        for j in _slices(ids.numel(),self.source_tile):
            different = ids[i,None] != ids[None,j]
            route, common = _route_lme(rq[:,:,:,:,i],rk[:,:,:,:,j],
                                            source[:,:,i],source[:,:,j],different,tau,self.time_tile)
            scores.append(route)
            supports.append(common)
        return torch.cat(scores,-1),torch.cat(supports,-1)

    def _trajectories(self, score, pair, source, kv):
        # Return [B,H,I,K,P,2e] plus [B,I,P]. Iterate time and donor channels
        # independently: the local normalisation cannot drop an underflowed donor.
        time_pieces, live_pieces = [], []
        for t in _slices(source.size(1), self.time_tile):
            state = None
            for j in _slices(source.size(2), self.source_tile):
                part = _mix_tile(score[...,j], pair[...,j],
                                       source[:,t,j], kv[:,:,t,j,:])
                state = part if state is None else _merge(*state,*part)
            _, mass, num = state
            mixed = num / torch.where(mass > 0, mass, 1.0)
            time_pieces.append(mixed)
            live_pieces.append(mass[:,0,:,0,:,0] > 0)
        mixed = torch.cat(time_pieces,2).permute(0,1,4,3,2,5)
        live = torch.cat(live_pieces,1).transpose(1,2)
        return mixed, live

    def _read(self, q, kv, live):
        # Relative bias is indexed only in a tile; clip changes the bias index,
        # never the key eligibility. All slots compete in the same denominator.
        b,h,i,k,p,_ = kv.shape
        times = torch.arange(p,device=q.device)
        source_times = times.repeat(k)
        flat = kv.flatten(3,4)
        visible = live.repeat(1,1,k)
        parts = []
        for t in _slices(p, self.time_tile):
            state = None
            for j in _slices(k*p, self.source_tile):
                offset = (times[t,None] - source_times[None,j]).clamp(-self.radius,self.radius) + self.radius
                bias = self.lag_bias[:,offset]
                part = _attention_tile(q[:,:,:,t],flat[:,:,:,j],
                                       bias, visible[...,j])
                state = part if state is None else _merge(*state,*part)
            _, mass, num = state
            parts.append(num / torch.where(mass > 0, mass, 1.0))
        return torch.cat(parts,dim=3)

    def forward(self, z, c_prev, query_valid, source_visible):
        b,n,p,s = z.shape
        if c_prev.shape != z.shape or query_valid.shape != z.shape[:3] or source_visible.shape != query_valid.shape:
            raise ValueError("Expected [B,N,P,s] streams and [B,N,P] query/source masks.")
        if query_valid.dtype != torch.bool or source_visible.dtype != torch.bool:
            raise ValueError("SRSA masks must be bool; True denotes a valid query or visible source.")
        source = source_visible.transpose(1,2)
        # Projections retain the model's BF16 matmul/FP32-state convention.
        if n == 1:
            # There are no legal cross-channel donors. Connect all trainable
            # tensors with an empty reduction so DDP still receives zero grads.
            zero = z.reshape(-1)[:0].sum() + c_prev.reshape(-1)[:0].sum()
            for weight in self.parameters():
                zero = zero + weight.reshape(-1)[:0].sum()
            return torch.zeros_like(z) + zero
        dtype = torch.bfloat16 if bf16_autocast(z) else z.dtype
        q, key = self._heads(self.q_proj(z),dtype), self._heads(self.k_proj(z),dtype)
        value = self._heads(self.v_proj(torch.cat((z,self.value_norm(c_prev)),dim=-1)),dtype)
        kv = torch.cat((key,value),dim=-1)
        rq, rk = self._route_inputs(z,q,key,dtype)
        ids = torch.arange(n,device=z.device)
        output = []
        with torch.autocast(device_type=z.device.type, enabled=False):
            tau = F.softplus(self.theta.to(accumulation_dtype(z))) + self.tau_min
            for i in _slices(n,self.channel_tile):
                scores,pair = self._route_rows(i,ids,rq,rk,source,tau)
                trajectories, live = self._trajectories(scores,pair,source,kv)
                y = self._read(q[:,:,:,i].transpose(2,3), trajectories, live)
                output.append(y.permute(0,2,3,1,4).flatten(-2))
        result = torch.cat(output,dim=1) * self.gate_proj(z).sigmoid()
        return masked_rows(self.out_proj(result),query_valid)
