# SPDX-License-Identifier: Apache-2.0
# Adapted from ayumurephael/Multi-resolution-TRACE (revision 3cff460).
# Modified for standalone detection with frozen parameters and regular clocks.
"""MR-TRACE point detector. Inputs are windows in [batch, time, channel] order.

Run under torch.inference_mode(). CPU inference uses float32. On supported
CUDA devices use bfloat16 autocast for the projections and disable TF32.
The optimized reductions are optional. The PyTorch reference path requires
no additional packages.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def normalize_windows(windows):
    """Return finite float32 windows centered and scaled per window and channel."""
    windows = np.asarray(windows, dtype=np.float32)
    if windows.ndim != 3 or not windows.size or not np.isfinite(windows).all():
        raise ValueError("MR-TRACE requires finite, nonempty [B, T, C] inputs")
    low, median, high = np.quantile(windows, [.25, .5, .75], axis=1, keepdims=True)
    span = high - low
    center = median.astype(np.float32)
    scale = np.where(span >= 1e-3, np.maximum(1e-3, span / 1.349), 1.).astype(np.float32)
    return np.ascontiguousarray(np.clip((windows - center) / scale, -30., 30.))


def masked_rows(x, valid):
    return torch.where(valid.unsqueeze(-1), x, 0.0)


def bf16_autocast(x):
    device = x.device.type
    return torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.bfloat16


class StateLinear(nn.Linear):
    """Keep the BF16 matrix product, then add bias and carry residual states in FP32."""
    def forward(self, x):
        if bf16_autocast(x):
            y = F.linear(x, self.weight, None).float()
            return y if self.bias is None else y + self.bias.float()
        return super().forward(x)

class MultiHeadAttention(nn.Module):
    """Eight heads for either the temporal stream or point-wise seed pooling."""
    def __init__(self, dim, temporal=False, *, key_bias=True):
        super().__init__()
        self.temporal = temporal
        self.q_proj = StateLinear(dim, dim)
        self.k_proj = StateLinear(dim, dim, bias=key_bias)
        self.v_proj = StateLinear(dim, dim)
        self.out_proj = StateLinear(dim, dim)

    @staticmethod
    def _split(x):
        return x.unflatten(-1, (8, -1)).transpose(1, 2)

    @staticmethod
    def _pool_large(q, k, v, mask, tile):
        # Preserve the original online reduction order for wide channel sets.
        maximum = torch.full(q.shape[:-1] + (1,), -torch.inf, device=q.device)
        den = torch.zeros_like(maximum)
        num = torch.zeros_like(q, dtype=torch.float32)
        for j in _slices(k.shape[-2], tile):
            logits = (q @ k[..., j, :].transpose(-1, -2)).float() * (q.shape[-1] ** -0.5)
            logits = logits.masked_fill(~mask[..., j], -torch.inf)
            peak = torch.maximum(maximum, logits.amax(dim=-1, keepdim=True))
            origin = torch.where(torch.isfinite(peak), peak, 0.)
            old = (maximum - origin).exp()
            w = (logits - origin).exp()
            with torch.autocast(q.device.type, enabled=False):
                num = num * old + w @ v[..., j, :].float()
            den = den * old + w.sum(-1, keepdim=True)
            maximum = peak
        return (num / torch.where(den > 0, den, 1.)).to(q.dtype)

    def forward(self, query, memory, valid, query_valid):
        q = self._split(self.q_proj(query))
        # The shared temporal key bias cancels from the softmax.
        k = self._split(F.linear(memory, self.k_proj.weight).float()
                        if self.temporal else self.k_proj(memory))
        v = self._split(self.v_proj(memory))
        if bf16_autocast(q):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        mask = valid[:, None, None, :]
        if not self.temporal and k.shape[-2] > SOURCE_TILE:
            y = self._pool_large(q, k, v, mask, SOURCE_TILE)
        else:
            present = mask.any(dim=-1, keepdim=True)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask | ~present)
            y = torch.where(present, y, 0.)
        context = y.float().transpose(1, 2).flatten(-2).contiguous()
        return masked_rows(self.out_proj(context), query_valid & valid.any(-1, keepdim=True))


class CorrectedProjection(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.skip = StateLinear(dim_in, dim_out)
        self.hidden = StateLinear(dim_in, dim_out)
        self.correction = StateLinear(dim_out, dim_out)

    def forward(self, x):
        return self.skip(x) + self.correction(F.gelu(self.hidden(x)))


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

# Frozen checkpoint execution geometry. Keep tile boundaries for parity.
SOURCE_TILE = 128
TIME_TILE = 64
CHANNEL_TILE = 16
PATCH_TILE = 8
LME_TILES = (16, 32, 64)


if triton is not None:
    @triton.jit
    def _project(R,B,G,X,PI,NU, rows, I, HK, N:tl.constexpr, W:tl.constexpr, M:tl.constexpr):
        row = tl.program_id(0)*M + tl.arange(0,M)
        col = tl.arange(0,W)
        idx = row[:,None]*N + col[None,:]
        ok = (row[:,None] < rows) & (col[None,:] < N)
        r = tl.load(R+idx,ok,0.)
        b = tl.load(B+idx,ok,0.)
        g = tl.load(G+(row//I)%HK).to(tl.float64)
        pos = tl.where((r>0.) & (b>0.), r, 0.)
        bits = pos.to(tl.int32,bitcast=True).to(tl.int64)
        packed = (bits << 8) | col[None,:].to(tl.int64)
        ordered = tl.sort(packed,dim=1,descending=True)
        perm = (ordered & 255).to(tl.int32)
        vals = (ordered >> 8).to(tl.int32).to(tl.float32,bitcast=True).to(tl.float64)
        sb = tl.gather(b,perm,axis=1).to(tl.float64)
        # Transform by the row maximum to retain small binding budgets.
        center = tl.max(pos,1).to(tl.float64)
        delta = vals - center[:,None]
        prefix = tl.cumsum(sb,axis=1)
        weighted = tl.cumsum(sb * delta,axis=1)
        pick = (vals>0.) & (delta*prefix > weighted-g[:,None])
        coeff = tl.where(pick,sb,0.)
        total = tl.sum(coeff,1)
        mu0 = (tl.sum(coeff*delta,1)-g)/tl.where(total>0.,total,1.)
        mass = tl.sum(b.to(tl.float64)*pos.to(tl.float64),1)
        binding = mass > g
        x = tl.where(binding[:,None],(pos.to(tl.float64)-center[:,None])-mu0[:,None],
                     pos.to(tl.float64))
        x = tl.where(pos>0.,tl.maximum(x,0.),0.)
        p = b.to(tl.float64)*x/g[:,None]
        tl.store(X+idx,x,ok)
        tl.store(PI+idx,p,ok)
        tl.store(NU+row,tl.where(binding,0.,tl.maximum(1.-mass/g,0.)),row<rows)

    @triton.jit
    def _reduce_lme(COS, QOK, KOK, DIFF, A, MAX_LSE, DEN_S, COUNT,
                    F, HK, P, I, J, START, LENGTH,
                    T: tl.constexpr, C: tl.constexpr, TIME_MAJOR: tl.constexpr,
                    FIRST: tl.constexpr, LAST: tl.constexpr):
        # Each program owns C adjacent receiver/source pairs within one (b,h,k).
        idx = tl.program_id(0)
        f = tl.program_id(1)
        pair = idx * C + tl.arange(0, C)
        t = tl.arange(0, T)
        in_range = pair < I * J
        real = (t[:, None] < LENGTH) & in_range[None, :]
        q_pos = ((f * P + START + t) * I)[:, None] + (pair // J)[None, :]
        k_pos = ((f * P + START + t) * J)[:, None] + (pair % J)[None, :]
        q_valid = tl.load(QOK + q_pos, real, other=0).to(tl.int1)
        k_valid = tl.load(KOK + k_pos, real, other=0).to(tl.int1)
        diff = tl.load(DIFF + pair, in_range, other=0).to(tl.int1)
        valid = q_valid & k_valid & diff[None, :]
        if TIME_MAJOR:
            row = t * F + f
        else:
            row = f * P + t
        pos = (row * (I * J))[:, None] + pair[None, :]
        cos = tl.load(COS + pos, real, other=0.0)
        a = tl.load(A + f % HK)
        out = f * I * J + pair
        z = tl.where(valid, cos * a, -float("inf"))
        peak = tl.max(z, axis=0)
        n = tl.sum(valid.to(tl.int32), axis=0)
        if not FIRST:
            old_peak = tl.load(MAX_LSE + out, in_range, other=-float("inf"))
            old_den = tl.load(DEN_S + out, in_range, other=0.0)
            peak = tl.maximum(old_peak, peak)
            n += tl.load(COUNT + out, in_range, other=0)
        origin = tl.where(n > 0, peak, 0.)
        den = tl.sum(tl.exp(z - origin[None, :]), axis=0)
        if not FIRST:
            den += old_den * tl.exp(old_peak - origin)
        if LAST:
            lse = origin + tl.log(tl.maximum(den, 1.0))
            s = (lse - tl.log(tl.maximum(n, 1).to(tl.float32))) / a
            tl.store(MAX_LSE + out, lse, in_range)
            tl.store(DEN_S + out, s, in_range)
        else:
            tl.store(MAX_LSE + out, peak, in_range)
            tl.store(DEN_S + out, den, in_range)
        tl.store(COUNT + out, n, in_range)

def _cuda_project(r, b, g):
    n = r.size(-1)
    w = triton.next_power_of_2(n)
    m = 256 // w
    rows = r.numel() // n
    x, pi = torch.empty_like(r), torch.empty_like(r)
    null = r.new_empty(r.shape[:-1])
    _project[(triton.cdiv(rows, m),)](r.contiguous(), b.contiguous(), g.contiguous(),
                                      x, pi, null, rows, r.size(3), r.size(1) * r.size(2),
                                      n, w, m, num_warps=4)
    return x, pi, null


def _cuda_lme(q, k, qo, ko, ids, a, tile):
    b, h, slots, p, i, d = q.shape
    j = k.size(-2)
    f = b * h * slots
    tm = p > tile
    def pack(x):
        if tm:
            x = x.movedim(3, 0)
        return x.contiguous().view(f * p, x.size(-2), d)

    qo, ko, ids, a = (x.contiguous() for x in (qo, ko, ids, a))
    left, right = pack(q), pack(k)
    t = triton.next_power_of_2(min(p, tile))
    c = 32 if t >= 32 else 64
    grid = (triton.cdiv(i * j, c), f)
    s = q.new_empty((b, h, slots, i, j))
    lse = torch.empty_like(s)
    count = torch.empty_like(s, dtype=torch.int32)
    for start in range(0, p, tile):
        length = min(p - start, tile)
        span = slice(start * f, (start + length) * f)
        pairwise = torch.bmm(left[span], right[span].transpose(-1, -2))
        _reduce_lme[grid](pairwise, qo, ko, ids, a, lse, s, count,
                          f, h * slots, p, i, j, start, length,
                          t, c, tm, start == 0, start + length == p,
                          num_warps=4, enable_fp_fusion=False)
    return s, count


def _accelerated(x):
    return triton is not None and x.is_cuda and not torch.are_deterministic_algorithms_enabled()


def project(r, beta, gamma):
    """Project a nonnegative donor allocation onto its row budget in float64."""
    work = r.double()
    b = beta.double()
    g = gamma.double()
    with torch.no_grad():
        active = beta > 0
        pos = work.clamp_min(0).masked_fill(~active, 0.)
        binding = (pos*b).sum(-1,keepdim=True) > g
        sorted_r, order = pos.sort(dim=-1,descending=True)
        weights = b.gather(-1,order)
        shift = sorted_r[..., :1]
        delta = sorted_r - shift
        cumul = weights.cumsum(-1)
        keep = (sorted_r>0) & (delta*cumul > (weights*delta).cumsum(-1)-g)
        support = torch.zeros_like(keep).scatter(-1,order,keep)
        support = torch.where(binding,support,pos>0)
    chosen = torch.where(support,b,0.)
    den = chosen.sum(-1,keepdim=True)
    delta = work - shift
    mu = ((chosen*delta).sum(-1,keepdim=True)-g)/torch.where(den>0,den,1.)
    x = torch.where(support,torch.where(binding,delta-mu,work).relu(),0.)
    pi = b*x/g
    null = torch.where(binding,0.,(1.-pi.sum(-1,keepdim=True)).clamp_min(0.))
    return x.to(r.dtype),pi.to(r.dtype),null.to(r.dtype).squeeze(-1)

def solve_mm(u, gram, gamma):
    """Three majorization-minimization updates per receiver, head and slot."""
    fn = project
    if _accelerated(u) and 2 <= u.size(-1) <= 128 and hasattr(tl, "gather"):
        fn = _cuda_project
    beta = u / ((u @ gram) + 1e-6)
    x, pi, null = fn(u, beta, gamma)
    for _ in range(2):
        r = (x + u) - gamma * (pi @ gram)
        x, pi, null = fn(r, beta, gamma)
    return pi, null


def _unit(x, visible, floor):
    norm = torch.linalg.vector_norm(x,dim=-1)
    valid = visible & (norm >= floor)
    unit = x/torch.where(valid,norm,1.).unsqueeze(-1)
    return masked_rows(unit,valid),valid

def _lme(q,k,qok,kok,ids,a,tile):
    scale = a[None,:,:,None,None,None]
    maximum = None
    for t in _slices(q.size(3),tile):
        legal = qok[:,:,:,t,:,None] & kok[:,:,:,t,None,:] & ids
        score = q[:,:,:,t] @ k[:,:,:,t].transpose(-1,-2)
        peak, ex = _origin_and_exp(score*scale,legal,3)
        part = ex.sum(3,keepdim=True)
        num = legal.sum(dim=3,dtype=torch.int32)
        if maximum is None:
            maximum,total,count = peak,part,num
        else:
            new = torch.maximum(maximum,peak)
            origin = torch.where(torch.isfinite(new),new,0.)
            total = total*(maximum-origin).exp()+part*(peak-origin).exp()
            maximum,count = new,count+num
    lse = torch.where(count>0,maximum.squeeze(3),0.)+total.squeeze(3).clamp_min(1.).log()
    s = (lse-count.clamp_min(1).to(q.dtype).log())/a[None,:,:,None,None]
    return s, count


def _join(parts,dim):
    return parts[0] if len(parts)==1 else torch.cat(parts,dim)


def affinities(rq,rk,visible,a,floor,tiles):
    """Stream LME along time; a single zero-padded key Gram per window/head/slot."""
    i_tile,j_tile,p_tile = tiles
    ids=torch.arange(visible.shape[1],device=visible.device)
    vis=visible.transpose(1,2)[:,None,None]
    q,qo=_unit(rq,vis,floor)
    k,ko=_unit(rk,vis,floor)
    trajectory=k.transpose(3,4).flatten(-2)
    norm=ko.sum(3,dtype=k.dtype).clamp_min(1.).rsqrt()
    # Apply normalization after the dot product to avoid a second large copy of K.
    c=(trajectory @ trajectory.transpose(-1,-2))*(norm.unsqueeze(-1)*norm.unsqueeze(-2))
    gram=(.5*(c+c.transpose(-1,-2))).square()
    reduce = _lme
    if (_accelerated(q) and q.size(3) >= 16 and q.size(4) >= 16
            and torch.cuda.get_device_capability(q.device)[0] >= 9):
        reduce = _cuda_lme
    s_rows, n_rows = [], []
    for i in _slices(len(ids),i_tile):
        scores,counts=[],[]
        for j in _slices(len(ids),j_tile):
            s,n=reduce(q[:,:,:,:,i],k[:,:,:,:,j],qo[:,:,:,:,i],ko[:,:,:,:,j],
                               ids[i,None]!=ids[None,j],a,p_tile)
            scores.append(s)
            counts.append(n)
        s_rows.append(_join(scores,-1))
        n_rows.append(_join(counts,-1))
    return _join(s_rows,-2),gram,_join(n_rows,-2)

def _trajectories(pi, null, vis, kv):
    # Layout the matrix rows in i,k order so that slot/time can be flattened
    # without a large transpose or a [B,H,K,I,N,P] time-dependent edge tensor.
    b, h, k, i, _ = pi.shape
    p = vis.size(-1)
    w = pi.transpose(2, 3).flatten(2, 3)
    mask = vis[:, None]
    mass = w @ mask.to(w.dtype)
    num = w @ torch.where(mask[..., None], kv, 0.).flatten(-2)
    den = mass + null.transpose(2, 3).reshape(b, h, i*k, 1) + 1.e-6
    live = mass > 0
    scale = torch.where(live, den.reciprocal(), 0.)
    mix = num.unflatten(-1, (p, kv.size(-1))) * scale[..., None]
    logg = torch.where(live, mass, 1.).log() - den.log()
    # Apply the mask once, before broadcasting into individual logit tiles.
    prior = logg.masked_fill(~live, -torch.inf)
    return mix.view(b, h, i, k*p, kv.size(-1)), prior.view(b, h, i, k*p)


def _logits(q, mixed, lag, prior):
    key, value = mixed.chunk(2, dim=-1)
    score = q @ key.transpose(-2, -1)
    score = torch.add(lag[None, :, None], score, alpha=q.shape[-1] ** -.5)
    return score + prior[..., None, :], value


def _one(q, mixed, lag, prior):
    logits, value = _logits(q, mixed, lag, prior)
    # One global tile. Set the all-empty logit row to zero before softmax.
    present = torch.isfinite(prior).any(-1)[..., None, None]
    prob = torch.where(present, logits, 0.).softmax(-1)
    return torch.where(present, prob @ value, 0.)


def _piece(q, mixed, lag, prior):
    logits, value = _logits(q, mixed, lag, prior)
    peak = logits.detach().amax(-1, keepdim=True)
    exp = (logits - torch.where(torch.isfinite(peak), peak, 0.)).exp()
    return peak, exp.sum(-1, keepdim=True), exp @ value

def _read(q, mixed, prior, bias):
    """One normalization over all slots and source positions for each query."""
    p = q.size(-2)
    r = bias.size(-1) // 2
    positions = torch.arange(p, device=q.device)
    key_pos = positions.repeat(mixed.size(-2) // p)
    single = key_pos.numel() <= SOURCE_TILE
    parts = []
    for t in _slices(p, TIME_TILE):
        state = None
        for j in _slices(key_pos.numel(), SOURCE_TILE):
            ids = (positions[t, None] - key_pos[None, j]).clamp_(-r, r).add_(r)
            fn = _one if single else _piece
            part = fn(q[..., t, :], mixed[..., j, :], bias[:, ids], prior[..., j])
            state = part if state is None else _merge(*state, *part)
        if single:
            parts.append(state)
        else:
            _, mass, weighted = state
            parts.append(weighted / torch.where(mass > 0, mass, 1.))
    return _join(parts, 3)


class RoutedAttention(nn.Module):
    """Two donor slots per head, with a Gram penalty for redundant trajectories."""
    def __init__(self):
        super().__init__()
        self.q_proj = StateLinear(256, 256, bias=False)
        self.k_proj = StateLinear(256, 256, bias=False)
        self.v_proj = StateLinear(512, 256, bias=False)
        self.out_proj = StateLinear(256, 256, bias=False)
        self.gate_proj = StateLinear(256, 256, bias=False)
        self.value_norm = nn.LayerNorm(256, bias=False)
        self.route_q = StateLinear(256, 512, bias=False)
        self.route_k = StateLinear(256, 512, bias=False)
        self.theta = nn.Parameter(torch.empty(8, 2))
        self.eta = nn.Parameter(torch.empty(8, 2))
        self.xi = nn.Parameter(torch.empty(8, 2))
        self.lag_bias = nn.Parameter(torch.empty(8, 17))

    def _routes(self, z, visible):
        def pack(x):
            return x.unflatten(-1, (8, 2, 32)).permute(0, 3, 4, 2, 1, 5).contiguous()
        rq, rk = pack(self.route_q(z)), pack(self.route_k(z))
        with torch.autocast(z.device.type, enabled=False):
            tau = .05 + F.softplus(self.theta)
            gamma = 1e-4 + F.softplus(self.xi)
            # Reductions in S and G are sensitive to batch geometry. Keep
            # those reductions at B=1 while sharing projections, MM and readout.
            if rq.shape[0] == 1:
                score, gram, count = affinities(rq, rk, visible, tau, 1e-6, LME_TILES)
            else:
                groups = [affinities(rq[b:b+1], rk[b:b+1], visible[b:b+1], tau, 1e-6, LME_TILES)
                          for b in range(rq.shape[0])]
                score, gram, count = (torch.cat(parts, dim=0) for parts in zip(*groups))
                del groups
            threshold = self.eta.tanh()[None, :, :, None, None]
            gain = F.relu(score - threshold).masked_fill(count == 0, 0.)
            return solve_mm(gain, gram, gamma[None, :, :, None, None])

    def forward(self, z, prev, visible):
        if z.size(1) == 1:
            return torch.zeros_like(z)
        if z.is_cuda and torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("Disable TF32 matrix multiplication for MR-TRACE routing.")
        pi, null = self._routes(z, visible)

        def heads(x):
            return x.unflatten(-1, (8, 32)).permute(0, 3, 1, 2, 4)
        q = heads(self.q_proj(z))
        key = heads(self.k_proj(z))
        val = heads(self.v_proj(torch.cat((z, self.value_norm(prev)), dim=-1)))
        kv = torch.cat((key, val), dim=-1)
        result = []
        with torch.autocast(z.device.type, enabled=False):
            for i in _slices(z.size(1), CHANNEL_TILE):
                mixed, prior = _trajectories(pi[:, :, :, i], null[:, :, :, i], visible, kv)
                out = _read(q[:, :, i], mixed, prior, self.lag_bias)
                result.append(out.permute(0, 2, 3, 1, 4).flatten(-2))
        gated = _join(result, 1) * self.gate_proj(z).sigmoid()
        return masked_rows(self.out_proj(gated), visible)


class DualStreamBlock(nn.Module):
    def __init__(self, univariate=False):
        super().__init__()
        self.time_norm = nn.LayerNorm(256)
        self.time_attention = MultiHeadAttention(256, temporal=True, key_bias=not univariate)
        self.t_ff_norm = nn.LayerNorm(256)
        self.t_ff = feed_forward(256)
        self.channel_attention = None
        if not univariate:
            self.channel_norm = nn.LayerNorm(256)
            self.channel_attention = RoutedAttention()
            self.c_ff_norm = nn.LayerNorm(256, bias=False)
            self.c_ff = feed_forward(256, bias=False)

    def forward(self, temporal, relational, valid):
        time_input = self.time_norm(temporal).flatten(0, 1)
        ok = valid.flatten(0, 1)
        context = self.time_attention(time_input, time_input, ok, ok)
        a = masked_rows(temporal + context.reshape_as(temporal), valid)
        if self.channel_attention is None:
            # There is no legal donor. The zero-initialized relation stream
            # stays zero because its normalization and FFN have no bias.
            return masked_rows(a + self.t_ff(self.t_ff_norm(a)), valid), None
        evidence = self.channel_attention(self.channel_norm(a), relational, valid)
        b = masked_rows(relational + evidence, valid)
        temporal = masked_rows(a + self.t_ff(self.t_ff_norm(a)), valid)
        relational = masked_rows(b + self.c_ff(self.c_ff_norm(b)), valid)
        return temporal, relational


class SingleValue(nn.Module):
    """Only one valid key. Both seeds receive the same value before their residuals."""
    def __init__(self):
        super().__init__()
        self.v_proj = StateLinear(512, 512)
        self.out_proj = StateLinear(512, 512)

    def forward(self, memory, valid):
        v = self.v_proj(memory)
        if bf16_autocast(memory):
            # Match the original attention's rounding after the value bias.
            v = v.bfloat16().float()
        return masked_rows(self.out_proj(v), valid)


class SeedPool(nn.Module):
    """Two learned queries pool the valid channels independently at each point."""
    def __init__(self, univariate=False):
        super().__init__()
        self.seeds = nn.Parameter(torch.empty(2, 512))
        self.q_norm = None if univariate else nn.LayerNorm(512)
        self.kv_norm = nn.LayerNorm(512)
        self.ff_norm = nn.LayerNorm(512)
        self.attention = SingleValue() if univariate else MultiHeadAttention(512)
        self.ff = feed_forward(512)

    def forward(self, memory, valid):
        if self.q_norm is None:
            a = self.seeds[None] + self.attention(self.kv_norm(memory), valid)
            return masked_rows(a + self.ff(self.ff_norm(a)), valid)
        seed = self.seeds.unsqueeze(0).expand(memory.shape[0], -1, -1)
        query_ok = valid.any(dim=-1, keepdim=True).expand(-1, seed.shape[1])
        a = seed + self.attention(self.q_norm(seed), self.kv_norm(memory), valid, query_ok)
        return masked_rows(a + self.ff(self.ff_norm(a)), query_ok)


SCALES = (1, 8, 32)


def _groups(x, k, fill=0):
    return F.pad(x, (0, (-x.shape[-1]) % k), value=fill).unflatten(-1, (-1, k))


def statistics(x, seen, width):
    """Statistics of native, window-normalized rows [B,N,T], never pooled values."""
    v = _groups(torch.where(seen, x, 0.), width)
    mask = _groups(seen, width)
    count = mask.sum(-1)
    n = count.clamp_min(1).to(v.dtype)
    mean = v.sum(-1) / n
    var = (v - mean[..., None]).square().masked_fill(~mask, 0.).sum(-1) / n
    # Avoid a singular square-root derivative at constants for differentiable inputs.
    std = torch.where(var > 0, torch.where(var > 0, var, 1.).sqrt(), 0.)
    delta = v[..., 1:] - v[..., :-1]
    ok = mask[..., 1:] & mask[..., :-1]
    d1 = delta.abs().masked_fill(~ok, 0.).sum(-1) / ok.sum(-1).clamp_min(1)
    ok2 = ok[..., 1:] & ok[..., :-1]
    d2 = (delta[..., 1:] - delta[..., :-1]).abs().masked_fill(~ok2, 0.).sum(-1) / ok2.sum(-1).clamp_min(1)
    # One sort, five order statistics. Integer quarter coordinates avoid CPU transfers.
    sorted_x = v.masked_fill(~mask, torch.inf).sort(-1).values
    sorted_x = torch.where((count > 0)[..., None], sorted_x, 0.)
    last = (count - 1).clamp_min(0)
    idx4 = torch.stack([last, last * 2, last * 3], -1)
    lower = sorted_x.gather(-1, idx4 // 4)
    upper = sorted_x.gather(-1, (idx4 + 3) // 4)
    q1, med, q3 = (lower + (upper - lower) * ((idx4 % 4).to(v.dtype) * .25)).unbind(-1)
    maximum = sorted_x.gather(-1, last[..., None]).squeeze(-1)
    return torch.stack((mean, std, sorted_x[..., 0], maximum, d1, d2, med, q3-q1), -1)


def centers(clock, rows, width):
    time = _groups(torch.where(rows, clock, 0.), width)
    count = _groups(rows, width).sum(-1)
    return time.sum(-1) / count.clamp_min(1), count > 0


def safe_weights(z, ok, dim):
    z = z.masked_fill(~ok, -torch.inf)
    z = torch.where(ok.any(dim, keepdim=True), z, 0.)
    return z.softmax(dim).masked_fill(~ok, 0.)


def down(x, ok, kernel):
    """Masked depthwise stride=k correlation. [B,N,L,D], [B,N,L], [k,D or 1]."""
    k = kernel.shape[0]
    m = _groups(ok, k)
    val = F.pad(x.masked_fill(~ok[..., None], 0.), (0,0,0,(-x.size(-2)) % k))
    val = val.unflatten(-2, (-1,k))
    weights = safe_weights(kernel, m[..., None], -2)
    return (weights * val).sum(-2), m.any(-1)


def brackets(src, rows, dst):
    """One plan per batch, independent of sensors. Ignore padded grid centers."""
    last = (rows.sum(1, keepdim=True) - 1).clamp_min(0)
    hi = torch.searchsorted(src.masked_fill(~rows, torch.inf).contiguous(), dst.contiguous()).minimum(last)
    end = src.gather(1, hi)
    lo = torch.where(end <= dst, hi, (hi - 1).clamp_min(0))
    start = src.gather(1, lo)
    frac = (dst - start) / torch.where(lo == hi, 1., end - start)
    return lo, hi, torch.where(lo == hi, 0., frac.clamp(0., 1.))


def up(x, ok, plan):
    """Only geometrically adjacent centers with positive interpolation mass contribute."""
    lo, hi, frac = plan
    # Explicit gather keeps sensor and batch axes separate, even for B > 1.
    left = lo[:,None].expand(-1, x.shape[1], -1)
    right = hi[:,None].expand_as(left)
    a = (1. - frac[:,None]) * ok.gather(2, left)
    b = frac[:,None] * ok.gather(2, right)
    valid = (a+b) > 0
    den = torch.where(valid, a+b, 1.)
    lval = x.gather(2, left[...,None].expand(-1,-1,-1,x.shape[-1]))
    rval = x.gather(2, right[...,None].expand(-1,-1,-1,x.shape[-1]))
    return (lval * (a/den).to(x.dtype)[...,None] + rval * (b/den).to(x.dtype)[...,None]), valid

class StreamGate(nn.Module):
    def __init__(self, scales, target, width):
        super().__init__()
        self.scales, self.target = scales, target
        self.proj = nn.ModuleDict()
        self.kernels = nn.ParameterDict()
        for s in scales:
            if s == target:
                continue
            self.proj[str(s)] = nn.Linear(width,width,bias=False)
            if s < target:
                self.kernels[str(s)] = nn.Parameter(torch.zeros(target//s,width))
        m = len(scales)
        self.gate = nn.Sequential(nn.Linear(m*width,64),nn.GELU(),nn.Linear(64,m))

    def forward(self, sources, masks, plans):
        vals, available = [], []
        d = self.target
        for s,x in zip(self.scales,sources):
            ok = masks[s]
            if s < d:
                x, ok = down(x,ok,self.kernels[str(s)])
            elif s > d:
                x, ok = up(x,ok,plans[s,d])
            if s != d:
                x = self.proj[str(s)](x)
            ok = ok & masks[d]
            vals.append(x.masked_fill(~ok[...,None],0.))
            available.append(ok)
        logits = self.gate(torch.cat(vals,-1))
        return vals, torch.stack(available,-1), logits

class Fusion(nn.Module):
    """Update the fine and middle streams together, then fuse all three into fine."""
    def __init__(self, univariate=False):
        super().__init__()
        streams = 1 if univariate else 2
        self.raw = nn.ParameterDict({str(d): nn.Parameter(torch.zeros(d, 1)) for d in SCALES[1:]})
        self.layers = nn.ModuleList()
        for stage, ds in enumerate((SCALES[:2], SCALES)):
            targets = ds if stage == 0 else (1,)
            self.layers.append(nn.ModuleDict({
                str(d): nn.ModuleList(StreamGate(ds, d, 256) for _ in range(streams)) for d in targets
            }))

    def forward(self, features, masks, clocks, rows):
        plans = {(s, 1): brackets(clocks[s], rows[s], clocks[1]) for s in (8, 32)}
        for layer in self.layers:
            updated = {}
            for key, gates in layer.items():
                streams = [features[s].chunk(len(gates), -1) for s in gates[0].scales]
                result = []
                for b, gate in enumerate(gates):
                    vals, ok, g = gate([x[b] for x in streams], masks, plans)
                    alpha = safe_weights(g.float(), ok, -1)
                    result.append(sum(v * a[..., None] for v, a in zip(vals, alpha.unbind(-1))))
                updated[int(key)] = _join(result, -1)
            features.update(updated)
        return features[1]


class MRTrace(nn.Module):
    """MR-TRACE detection path for normalized, finite, regularly spaced windows."""
    def __init__(self, univariate=False):
        super().__init__()
        self.univariate = univariate
        self.tokenizer = CorrectedProjection(32, 256)
        self.blocks = nn.ModuleList(DualStreamBlock(univariate) for _ in range(8))
        self.t_final = nn.LayerNorm(256)
        self.c_final = None if univariate else nn.LayerNorm(256, bias=False)
        self.unpatch = StateLinear(256 if univariate else 512, 8 * 512)
        self.point_pool = SeedPool(univariate)
        self.point_compress = CorrectedProjection(1024, 512)
        self.point_score = nn.Sequential(nn.LayerNorm(512), StateLinear(512, 1))
        self.atf = Fusion(univariate)

    def _encode(self, x, seen, clock, rows, d):
        if d == 1:
            v, m, t, rm = x, seen, clock, rows
        else:
            pooled, m = down(x[..., None], seen, self.atf.raw[str(d)])
            v = pooled.squeeze(-1)
            t, rm = centers(clock, rows, d)
        pad = (-v.shape[-1]) % 8
        obs = F.pad(m, (0, pad))
        flags = obs.unflatten(-1, (-1, 8))
        valid = flags.any(-1)
        rp = F.pad(rm, (0, pad))
        row_bits = rp.unflatten(-1, (-1, 8))[:, None].expand_as(flags)
        stats = statistics(x, seen, 8 * d)
        u = torch.cat((_groups(v, 8), flags.float(), row_bits.float(), stats), -1)
        feats = self.tokenizer(u)
        pos = patch_positions(F.pad(t, (0, pad)), rp, 8, feats.shape[-1])
        temporal = (feats + pos[:, None].float()).masked_fill(~valid[..., None], 0.)
        relational = None if self.univariate else torch.zeros_like(temporal)
        for block in self.blocks:
            temporal, relational = block(temporal, relational, valid)
        h = self.t_final(temporal)
        if self.c_final is not None:
            h = torch.cat((h, self.c_final(relational)), dim=-1)
        return masked_rows(h, valid), valid, obs

    def _decode(self, h, observed):
        b, n, p, _ = h.shape
        d = 512  # The point decoder's output width is unchanged for a single sensor.
        features = self.unpatch(h).reshape(b, n, p * 8, d).transpose(1, 2).reshape(-1, n, d)
        visible = observed.transpose(1, 2).reshape(-1, n)
        seeds = self.point_pool(features, visible)
        summary = self.point_compress(seeds.flatten(1))
        ok = visible.any(-1).reshape(b, p, 8)
        points = masked_rows(self.point_score[0](summary).reshape(b, p, 8, d), ok)
        return torch.where(ok, self.point_score[1](points).squeeze(-1), 0.).flatten(1)

    def forward(self, values):
        b, t, n = values.shape
        if self.univariate and n != 1:
            raise ValueError("Univariate MR-TRACE requires exactly one channel")
        x = values.transpose(1, 2)
        seen = torch.ones_like(x, dtype=torch.bool)
        clock = torch.arange(t, dtype=torch.float64, device=x.device).expand(b, -1)
        rows = torch.ones_like(clock, dtype=torch.bool)
        features, masks, clocks, valid_clocks, observations = {}, {}, {}, {}, {}
        for d in SCALES:
            features[d], masks[d], observations[d] = self._encode(x, seen, clock, rows, d)
            clocks[d], valid_clocks[d] = centers(clock, rows, 8 * d)
        h = self.atf(features, masks, clocks, valid_clocks)
        step = min(PATCH_TILE, max(1, 8192 // (b * n * 8)))
        scores = [self._decode(h[:, :, a:a+step], observations[1][:, :, a*8:(a+step)*8])
                  for a in range(0, h.shape[2], step)]
        return torch.cat(scores, dim=1)[:, :t]


def build_model(state_dict, univariate=False):
    """Build the frozen full or single-sensor detector from the same 19k checkpoint."""
    omitted = ("mask_embedding", "reconstructor.", "evidence_compress.", "root_score.",
               "gru_norm.", "gru_cell.", "acer_")
    weights = {k: v for k, v in state_dict.items() if not k.startswith(omitted)}
    with torch.random.fork_rng(devices=[]):
        model = MRTrace(univariate)
    if univariate:
        # Take only the physically present temporal, pooling and score tensors.
        # load_state_dict copies the slice into compact storage, releasing the
        # original 512-column storage once the caller drops its state dictionary.
        keep = model.state_dict()
        weights = {k: v for k, v in weights.items() if k in keep}
        if "unpatch.weight" in weights and weights["unpatch.weight"].shape == (4096, 512):
            weights["unpatch.weight"] = weights["unpatch.weight"][:, :256]
    model.load_state_dict(weights, strict=True)
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def window_logits(model, x):
    """Normalize raw [B,T,C] float32 windows and return [B,T] logits."""
    z = normalize_windows(x.detach().cpu().numpy())
    return model(torch.from_numpy(z).to(x.device))
