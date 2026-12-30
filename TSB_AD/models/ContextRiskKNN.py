"""ContextRiskKNN: offline univariate detection with a prefix and a full-series reference bank.

The frozen ICAD comparator supplies a per-time risk signal. For each query,
integrate the smallest interval risk among admissible matches as the distance
threshold increases, up to the RMS distance on the original reference grid.
A repeated listing of the same match cannot change that minimum.

The neural module and comparison schedule adapt knoveleng/icad
(85deb060ecc154d2f28245da20b91805075d7504, tsad/train.py and
tsad/detectors/icad.py). The weights are the four original ICAD checkpoints.
Window features, prefix scores and point terms follow TSB-AD's DualRefKNN.
"""

# MIT License
#
# Copyright (c) 2026 Quy-Anh Dang and Chris Ngo
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import hashlib
import os
from functools import lru_cache
from math import ceil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import DualRefKNN as rw
from .base import BaseDetector


REVISION = "e9cfd055ac3deddb50c654a223cd9327a60c5d7b"
WEIGHT_HASHES = {
    "p12a": "eee7c2765adc741d0ee27f3f5d6263ae0685575ae242396e7c6f82b5b8aa6c57",
    "p9c": "91cb83afa001ff503c1bac9d3bc018c50f2c6dd59d65951af8a746714f6c0e2d",
    "p9c_s1": "cd5153cd00ee8a142429bedba016b8ccad6ad96868467857094046b84666a289",
    "p9c_s2": "ac5964effc4fca3c12947efdc7a761c3fbc11e7389cc1ad8b45e1a049ff78929",
}
MEMBERS = ("p9c", "p9c_s1", "p9c_s2", "p12a")
SCALES = (1, 2, 4, 8, 16, 32)


class InContextDetector(nn.Module):
    def __init__(
        self,
        patch: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        max_tokens: int,
        use_reference: bool = True,
        self_view: bool = False,
    ):
        super().__init__()
        self.patch, self.use_reference = patch, use_reference
        self.embed = nn.Linear(2 * patch, d_model)  # patch values and their first differences
        self.embed_self = (
            nn.Linear(2 * patch, d_model) if self_view else None
        )  # the query in its own units
        self.segment = nn.Embedding(2, d_model)  # 0 = reference, 1 = query
        self.position = nn.Embedding(max_tokens, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, patch)

    def _patches(self, x: torch.Tensor) -> torch.Tensor:
        diff = torch.diff(x, dim=1, prepend=x[:, :1])
        return torch.cat(
            [x.unfold(1, self.patch, self.patch), diff.unfold(1, self.patch, self.patch)], dim=-1
        )

    def _tokens(self, x: torch.Tensor, segment_id: int) -> torch.Tensor:
        patches = self._patches(x)
        pos = torch.arange(patches.shape[1], device=x.device)
        return self.embed(patches) + self.position(pos) + self.segment.weight[segment_id]

    def forward(self, ref: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """ref: (B, R) or (B, K, R) for K reference windows; query: (B, L); R and L multiples of the patch length.
        Returns logits (B, L)."""
        if ref.dim() == 2:
            ref = ref[:, None]
        if self.use_reference:
            mean, std = ref.mean(dim=(1, 2))[:, None], ref.flatten(1).std(dim=1, keepdim=True)
        else:  # ablation: the query is normalised by itself and the reference is never seen
            mean, std = query.mean(dim=1, keepdim=True), query.std(dim=1, keepdim=True)
        norm = lambda x: torch.asinh((x - mean) / (std + 1e-5))
        q = self._tokens(norm(query), 1)
        if self.embed_self is not None:
            centre = query.median(dim=1, keepdim=True).values
            spread = (query - centre).abs().mean(dim=1, keepdim=True)
            q = q + self.embed_self(self._patches(torch.asinh((query - centre) / (spread + 1e-5))))
        if (
            self.use_reference
        ):  # every reference window is tokenised with the same positions: they are a set
            r = self._tokens(norm(ref.flatten(1)).view(-1, ref.shape[2]), 0).view(
                len(ref), -1, q.shape[2]
            )
            tokens = torch.cat([r, q], dim=1)
        else:
            tokens = q
        out = self.encoder(tokens)[:, -q.shape[1] :]
        return self.head(out).flatten(1)


def _checkpoint(name, directory):
    """Use an explicit offline directory, or fetch the pinned public model once."""
    expected = WEIGHT_HASHES[name]
    home = (
        Path(directory) if directory else Path(torch.hub.get_dir()) / "checkpoints" / "icad" / REVISION
    )
    path = home / (name + ".pt")
    if not path.is_file():
        if directory:
            raise FileNotFoundError(f"Expected {path} in ICAD_WEIGHTS")
        home.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/knoveleng/ICAD/resolve/{REVISION}/{name}/ckpt.pt"
        torch.hub.download_url_to_file(url, str(path), hash_prefix=expected, progress=False)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"ICAD checksum mismatch for {name}")
    return path


def _read_model(name, directory, device):
    d = torch.load(_checkpoint(name, directory), map_location=device, weights_only=True)
    m, p = d["config"]["model"], d["config"]["prior"]
    if p.get("n_refs", 1) != 1 or p["ref_len"] != p["query_len"]:
        raise ValueError("Expected an ICAD model with a single equal-length reference.")
    model = (
        InContextDetector(
            m["patch"],
            m["d_model"],
            m["n_layers"],
            m["n_heads"],
            m["d_ff"],
            m["dropout"],
            max_tokens=max(p["ref_len"], p["query_len"]) // m["patch"],
            use_reference=m["use_reference"],
            self_view=m.get("self_view", False),
        )
        .to(device)
        .eval()
    )
    model.load_state_dict(d["model"], strict=True)
    return model, p["ref_len"]


@lru_cache(maxsize=1)
def _models(directory, device):
    # The benchmark constructs a new detector for each record. Cache only
    # immutable weights. No reference samples or scores persist across records.
    return tuple(_read_model(name, directory, device) for name in MEMBERS)


def prep(x, k, ext):
    """Compute the block mean or the farthest point from its local mean."""
    if k == 1:
        return x
    a = x[: len(x) // k * k].reshape(-1, k, 1)
    means = a.mean(axis=1)
    if not ext:
        return means[:, 0]
    z = np.pad(means, ((1, 1), (0, 0)), mode="edge")
    centre = (z[:-2] + z[1:-1] + z[2:]) / 3.0
    j = np.abs(a - centre[:, None]).argmax(axis=1)
    return np.take_along_axis(a, j[:, None], axis=1)[:, 0, 0]


def draw(n, b, L, starts, rng):
    if min(n, b) >= 2 * L:
        return rng.randint(0, min(b, n) - L + 1, size=(len(starts),))
    ix = lambda size: rng.randint(0, n - L + 1, size=size)
    a = ix((len(starts),))
    if n >= 4 * L:
        for _ in range(20):
            overlap = (a > starts - L) & (a < starts + L)
            if not overlap.any():
                break
            a[overlap] = ix(int(overlap.sum()))
    return a


def drawset(n, b, L, rng, draws=16):
    """Sample references in a fixed order. Exclude calibration queries when possible."""
    starts = np.unique(np.append(np.arange(0, n - L + 1, 256), n - L))
    r = np.stack([draw(n, b, L, starts, rng) for _ in range(draws)])
    limit = min(b, n)
    cal = 0
    if limit >= 4 * L:
        valid = starts + L <= limit
        gap = min(limit // 4, (limit - 3 * L) // 2)
        lo = np.maximum(0, starts - gap - L + 1)
        offset = starts + L + gap
        hi = np.maximum(0, limit - L - offset + 1)
        for row in r:
            u = np.floor(rng.rand(len(starts)) * (lo + hi)).astype(int)
            row[valid] = np.where(u < lo, u, offset + u - lo)[valid]
        cal = limit - L
    return starts, r, cal


def raw(model, x, L, starts, r, batch=256):
    s = torch.as_tensor(starts, device=x.device)
    j = torch.as_tensor(r, device=x.device)
    q = x.unfold(0, L, 1)
    draws, nb = r.shape
    ref = j.flatten()
    qry = s.repeat(draws)
    out = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(qry), batch):
            sl = slice(i, i + batch)
            out.append(torch.sigmoid(model(q[ref[sl]], q[qry[sl]]).float()))
    response = torch.cat(out).view(draws, nb, L)
    return s, response


def fold(resp, s, n, L):
    idx = (s[:, None] + torch.arange(L, device=s.device)).flatten()
    counts = resp.new_zeros(n).index_add_(0, idx, resp.new_ones(len(idx)))
    return resp.new_zeros((len(resp), n)).index_add_(1, idx, resp.flatten(1)) / counts


def one_scale(model, L, a, b, rng):
    N = len(a)
    n = max(N, L)
    x = torch.as_tensor(np.pad(a, (0, n - N), mode="edge"), device="cuda", dtype=torch.float32)
    st, r, cal = drawset(n, b, L, rng)
    s, cost = raw(model, x, L, st, r)

    # Choose the least anomalous comparison per query before folding
    # overlapping predictions back onto the timeline.
    return fold(cost.min(0).values[None], s, n, L)[0, :N].double(), min(cal, N)


def one_model(model, L, x, b, rng):
    T = len(x)
    tracks = []
    for k in SCALES:
        if k > 1 and T // k < L:
            continue
        views = []
        for ext in [False, True] if k > 1 else [False]:
            curve, cal = one_scale(model, L, prep(x, k, ext), b // k, rng)
            views.append(curve)
        v = torch.stack(views).mean(0)
        if cal >= 64:
            v = (v - v[:cal].quantile(0.95)).clamp_min(0.0)
        v = v.repeat_interleave(k)
        if len(v) < T:
            v = torch.cat((v, v[-1:].expand(T - len(v))))
        tracks.append(v)
    result = torch.stack(tracks).mean(0)
    if 2 * L <= b < T:
        result[:b] = result.amin()
    return result


def pilot(models, x, b):
    """Reset the draw schedule per sequence for order-independent inference."""
    rng = np.random.RandomState(2024)
    return torch.stack([one_model(model, L, x, b, rng) for model, L in models]).mean(0).clamp(0.0, 1.0)


# Point residuals from the DualRefKNN univariate score, evaluated on CUDA.


def linear_error(x, p):
    n = len(x)
    lags = [1, 2, 3] + ([p - 1, p, p + 1] if p > 4 and 2 * (p + 1) < n // 4 else [])
    L = max(lags)
    if n < 4 * L + 20:
        return torch.zeros_like(x)
    sd = x.std(unbiased=False) + 1.0e-12
    z = (x - x.mean()) / sd
    rows = torch.arange(n, device=x.device)
    v = z
    for it in range(2):
        vp = F.pad(v[None, None], (L, L), mode="reflect")[0, 0]
        X = torch.stack(
            [vp[L + d : L + d + n] for d in [-u for u in lags] + lags] + [torch.ones_like(v)], 1
        )
        if len(rows) > 200000:
            rows = rows[
                torch.linspace(0, len(rows) - 1, 200000, dtype=torch.float64, device=x.device).long()
            ]
        A = X[rows]
        ridge = 1.0e-6 * len(A) * torch.eye(A.shape[1], device=x.device, dtype=x.dtype)
        beta = torch.linalg.solve(A.T @ A + ridge, A.T @ z[rows])
        yhat = X @ beta
        e = z - yhat
        if it == 0:
            s = 1.4826 * torch.quantile((e - e.quantile(0.5)).abs(), 0.5) + 1e-12
            bad = e.abs() > 5 * s
            if bad.sum() > 0.05 * n:
                break
            rows = rows[~bad] if len(rows) == n else torch.where(~bad)[0]
            v = torch.where(bad, yhat, z)
    return e * sd


def points(x, b, p):
    d = torch.diff(x, prepend=x[:1]).abs()
    spike = torch.minimum(d, torch.cat([d[1:], d[-1:]]))
    ham = x - F.pad(x[None, None], (3, 3), mode="replicate")[0, 0].unfold(0, 7, 1).median(1).values
    a = torch.stack((linear_error(x, p), spike, ham)).abs()
    low, high = x.quantile(x.new_tensor([0.005, 0.995]))
    q = torch.maximum(a.quantile(0.99, dim=1), 0.10 * (high - low))
    if b >= 5:
        q = torch.maximum(q, torch.topk(a[:, :b], 5, dim=1).values[:, -1])
    valid = (q > 1e-9 * (a.std(1, unbiased=False) + 1e-300)) & q.isfinite()
    c = torch.where(valid[:, None], (a / q[:, None] - 1.0).clamp(0.0, 10.0), 0.0)
    return c.max(0).values


def z(x):
    x = x.double()
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1.0e-10)


def reduce_curves(v, t, w, n):
    # v: query by channel. Uniform vote of windows containing time t.
    ix = torch.arange(n, device=t.device)
    start = torch.searchsorted(t, ix - w + 1)
    stop = torch.searchsorted(t, ix, right=True)
    cs = F.pad(v.double().cumsum(0), (0, 0, 1, 0))
    p = (cs[stop] - cs[start]) / (stop - start).clamp_min(1)[:, None]
    return ((p - p.mean(0)) / (p.std(0) + 1.0e-9)).T.float()


def positions(n, w, dev):
    step = max(1, w // 8)
    t = torch.arange(0, n - w + 1, step, device=dev)
    if (n - w) % step != 0:
        t = torch.cat((t, t.new_tensor([n - w])))
    return t


def exposure(p, w):
    """Maximal probability that [a,a+w) is hit under the least-switch path model."""
    p = p.double()
    lift = torch.cat([p.new_zeros(1), p.diff().clamp_min(0)]).cumsum(0)
    r = p[: len(p) - w + 1] + lift[w - 1 :] - lift[: len(p) - w + 1]
    return r.clamp(0, 1)


def abstain(d, eligible):
    """RMS fallback over the physical, non-overlapping reference grid."""
    n = eligible.sum(dim=1)
    return (d.masked_fill(~eligible, 0.0).square().sum(1) / n.clamp_min(1)).clamp_min(0.0).sqrt()


def sorted_risks(c):
    risks, order = c.sort()
    delta = (torch.cat([risks, risks.new_ones(1)])).diff()
    return order, risks[0], delta


def integral(d, C, prepared):
    # Sort once on reference capacity, independently of the queries. Equal-risk
    # entries are included simultaneously. Running minima ignore excluded entries.
    order, low, step = prepared
    valid = torch.index_select(d, 1, order).cummin(dim=1).values
    best = torch.minimum(valid, C[:, None])
    return low * C + (best * step[None, :]).sum(1)


def geometry(v, period, p):
    """Combine multiscale statistics and shape retrieval without a top-k cutoff."""
    n = len(v)
    views = [[], []]
    for w in rw.fit_scales(rw.scale_list(period), n, n, 3):
        step = max(1, ceil((n - w + 1) / 3072))
        if n < 3 * w + 2 * step:
            continue
        t = positions(n, w, v.device)
        risk = exposure(p, w)[::step].float()
        addr = torch.arange(len(risk), device=v.device) * step
        prepared = sorted_risks(risk)
        for j in range(2):
            if j == 1 and w < 8:
                continue
            if j == 0:
                f = rw.feat_stats8(v, w)
                f = (f - f.mean(0)) / (f.std(0) + 1.0e-8)
            else:
                f = rw.feat_shape(v, w, 32)
            f = f.float()
            bank = f[::step].contiguous()
            costs = []
            # The risk ordering is common to all queries of this width.
            for q in t.split(2048):
                d = torch.cdist(f[q], bank)
                eligible = (q[:, None] - addr[None, :]).abs() >= w
                cap = abstain(d, eligible)
                d.masked_fill_(~eligible, torch.inf)
                costs.append(integral(d, cap, prepared))
            curve = reduce_curves(torch.cat(costs)[:, None], t, w, n)[0]
            views[j].append(curve)
    if not all(views):
        raise ValueError("Series too short for non-overlapping reference windows.")
    return sum(torch.stack(view).amax(0) for view in views)


@torch.inference_mode()
def _score(x, prefix, directory):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("ContextRiskKNN requires a CUDA device with bfloat16 support.")
    device = torch.device("cuda", torch.cuda.current_device())
    models = _models(directory, device)
    p = pilot(models, x, prefix)
    v = torch.as_tensor(x, device=device, dtype=torch.float64)
    period = rw.period(x)
    ref = sum(
        rw.block_curve(v, prefix, kind, False, period, 3, 10000, 32) for kind in ("stats8", "shape")
    )
    local = 4.0 * points(v, prefix, period)
    bank = geometry(v, period, p)
    return (z(ref + bank + local) + z(p)).float().cpu().numpy()


def _signal(X):
    x = np.asarray(X, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite univariate array (N,) or (N, 1).")
    return np.ascontiguousarray(x)


class ContextRiskKNN(BaseDetector):
    """Offline, univariate prefix-conditioned detector. No weight fitting.

    The input to decision_function includes the training prefix. Set
    ICAD_WEIGHTS to a local directory containing p9c.pt, p9c_s1.pt,
    p9c_s2.pt and p12a.pt for offline use. Otherwise the four public
    checkpoints are downloaded into the PyTorch cache on first use.
    """

    def __init__(self):
        super().__init__()

    def fit(self, X, y=None):
        """Record only the prefix length. Labels are not used."""
        self.n_train_ = len(_signal(X))
        return self

    def decision_function(self, X):
        """Return one finite score per timestamp, in input order."""
        if not hasattr(self, "n_train_"):
            raise RuntimeError("Call fit on the prefix before decision_function.")
        signal = _signal(X)
        if self.n_train_ >= len(signal):
            raise ValueError("Expected the complete sequence including a nonempty suffix.")
        scores = _score(signal, self.n_train_, os.environ.get("ICAD_WEIGHTS"))
        if scores.shape != signal.shape or not np.isfinite(scores).all():
            raise FloatingPointError("Invalid ContextRiskKNN scores.")
        self.decision_scores_ = scores
        return scores


def run_ContextRiskKNN_Semisupervised(data_train, data_test):
    return ContextRiskKNN().fit(data_train).decision_function(data_test)
