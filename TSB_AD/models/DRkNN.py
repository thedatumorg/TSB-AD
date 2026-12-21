"""DR-kNN: dual-reference multi-view kNN anomaly detector.

Author: Julien Audibert

Every sliding window is described under several views (window statistics, z-normalised shape, raw values,
amplitude spectrum) at several scales, and compared by nearest neighbour to two reference sets:
  T  (inductive)    a sample of the windows of the anomaly-free train prefix, 1st neighbour;
  S  (transductive) a sample of the windows of the whole series, time-exclusion zone of one window, 3rd neighbour.
An autoregressive residual fitted on the train prefix adds a point-level view.
Each distance profile is calibrated by a robust z-score computed on the whole series (median / MAD), clipped at 0,
and all profiles are averaged. No label is used; the only fitted parts are ridge regressions on the train prefix.
The score of a point uses the whole series (batch setting, not causal).

data: (n, C) array, the first `ntr` rows are the train prefix. Returns one score per row.
"""
import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view

DEF = dict(
    views=("stat", "shape", "raw", "spec"),
    refs=("T", "S"),
    scales=(4, 8, 16, 32, 64, 128, 256, 512),
    use_period=True,
    ar=True, ar_smooth=(1, 8, 32),
    train_separate=False,                        # True: data_train is its own series and `data` is the test series only
    rel=True, rel_lags=(0, 1, 2, 4, 8),          # multivariate only: cross-channel regression residual
    drop_binary=True,                            # multivariate only: two-valued channels are context, not signals
    n_ref_T=6000, n_ref_S=8000, k_T=1, k_S=3,
    dim=48, nspec=24, qdiv=8, max_queries=400000,
    seed=0, threads=1, device="cpu",
)
_DEV = "cpu"


# ---------------------------------------------------------------- helpers
def period_acf(x):
    """dominant period by the highest local maximum of the ACF (lags 3..400), 0 if none in [3, 300]"""
    from statsmodels.tsa.stattools import acf
    from scipy.signal import argrelextrema
    x = x[: min(20000, len(x))]
    try:
        ac = acf(x, nlags=400, fft=True)[3:]
        lm = argrelextrema(ac, np.greater)[0]
        if len(lm) == 0:
            return 0
        best = lm[np.argmax(ac[lm])]
        return 0 if (best < 3 or best > 300) else int(best + 3)
    except Exception:
        return 0


def robust_z(d):
    med = np.median(d)
    mad = 1.4826 * np.median(np.abs(d - med))
    return (d - med) / max(mad, 0.1 * d.std() + 1e-9, 1e-9)


def _pool(W, dim):
    """average-pool the time axis of (m, w, C) windows down to at most `dim` steps"""
    w = W.shape[1]
    if w <= dim:
        return W
    idx = np.linspace(0, w, dim + 1).astype(int)
    return np.add.reduceat(W, idx[:-1], axis=1) / np.diff(idx)[None, :, None]


def features(W, view, P, C):
    """W: (m, w, C) windows -> (m, D) float32"""
    m = W.shape[0]
    if view == "stat":
        mx, mn = W.max(1), W.min(1)
        F = np.concatenate([W.std(1), mx - mn, mx, mn, W.mean(1)], 1)          # (m, 5C), channel-blocked
        if C == 1:
            F = np.stack([F[:, 0], F[:, 1], F[:, 2], F[:, 3], F[:, 4]], 1)
        return F.astype(np.float32)
    dim = P["dim"] if C == 1 else int(min(P["dim"], max(8, 256 // C)))
    if view == "shape":
        Z = _pool(W, dim)
        Z = (Z - Z.mean(1, keepdims=True)) / (Z.std(1, keepdims=True) + 1e-3)
        return (Z.reshape(m, -1) / np.sqrt(Z.shape[1] * C)).astype(np.float32)
    if view == "raw":
        Z = _pool(W, dim)
        return (Z.reshape(m, -1) / np.sqrt(Z.shape[1] * C)).astype(np.float32)
    if view == "spec":
        ns = P["nspec"] if C == 1 else int(min(P["nspec"], max(4, 128 // C)))
        Z = (W - W.mean(1, keepdims=True)) / (W.std(1, keepdims=True) + 1e-3)
        F = np.abs(np.fft.rfft(Z, axis=1))[:, 1:ns + 1] / W.shape[1]
        return F.reshape(m, -1).astype(np.float32)
    raise ValueError(view)


def knn_dist(Q, R, k, qs=None, rs=None, w=0, chunk=10000):
    """k-th nearest Euclidean distance from rows of Q to rows of R; pairs closer than w in time excluded"""
    Rt = torch.from_numpy(R).to(_DEV); r2 = (Rt * Rt).sum(1)
    out = np.empty(len(Q), dtype=np.float32)
    rst = None if rs is None else torch.from_numpy(rs).to(_DEV)
    for a in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[a:a + chunk]).to(_DEV)
        d = (q * q).sum(1)[:, None] + r2[None, :] - 2.0 * q @ Rt.T
        if qs is not None:
            d[(torch.from_numpy(qs[a:a + chunk]).to(_DEV)[:, None] - rst[None, :]).abs() < w] = float("inf")
        v = torch.topk(d.clamp_(min=0), min(k, d.shape[1]), dim=1, largest=False).values[:, -1]
        out[a:a + chunk] = torch.sqrt(v).cpu().numpy()
    return out


def spread(d, starts, w, n):
    """window scores -> point scores: mean over the windows covering each point"""
    acc = np.zeros(n + 1); cnt = np.zeros(n + 1)
    np.add.at(acc, starts, d); np.add.at(acc, starts + w, -d)
    np.add.at(cnt, starts, 1); np.add.at(cnt, starts + w, -1)
    c = np.cumsum(cnt)[:n]; out = np.cumsum(acc)[:n] / np.maximum(c, 1)
    if c[-1] == 0:
        last = np.where(c > 0)[0][-1]; out[last + 1:] = out[last]
    return out


def ar_residual(x, ntr, p):
    """|residual| of a ridge AR (lags 1..L plus seasonal lags) fitted on the train prefix of one channel"""
    L = int(min(64, max(8, ntr // 20)))
    lags = list(range(1, L + 1)) + ([q for q in (p - 1, p, p + 1) if q > L] if p else [])
    m = max(lags)
    if ntr < m + 50:
        return None
    X = np.stack([np.roll(x, l) for l in lags], 1); X[:m] = 0
    rows = np.arange(m, ntr)
    if len(rows) > 50000:
        rows = rows[np.linspace(0, len(rows) - 1, 50000).astype(int)]
    A = X[rows]; b = x[rows]
    G = A.T @ A + 1e-2 * len(rows) * np.eye(len(lags)) * max(A.var(), 1e-6)
    try:
        coef = np.linalg.solve(G, A.T @ b)
    except np.linalg.LinAlgError:
        coef = np.linalg.lstsq(G, A.T @ b, rcond=None)[0]
    e = np.abs(x - X @ coef); e[:m] = np.median(e[m:ntr])
    return e


def rel_residual(Xall, Xc, ntr, lags):
    """mean over signal channels of |residual| of a ridge regression of the channel on all OTHER channels
    (current and lagged values), fitted on the train prefix; residuals scaled by their train median"""
    n, C = Xall.shape
    rows = np.arange(max(lags), ntr)
    if len(rows) < 50:
        return None
    if len(rows) > 20000:
        rows = rows[np.linspace(0, len(rows) - 1, 20000).astype(int)]
    out = np.zeros(n); k = 0
    for c in range(Xc.shape[1]):
        y = Xc[:, c]
        same = [j for j in range(C) if np.array_equal(Xall[:200, j], y[:200]) and np.array_equal(Xall[-200:, j], y[-200:])]
        oth = [j for j in range(C) if j not in same]
        if not oth:
            continue
        A = np.concatenate([np.roll(Xall[:, oth], l, axis=0) for l in lags] + [np.ones((n, 1))], 1)
        At = A[rows]
        G = At.T @ At + 1e-3 * len(rows) * np.eye(A.shape[1])
        try:
            w = np.linalg.solve(G, At.T @ y[rows])
        except np.linalg.LinAlgError:
            continue
        e = np.abs(y - A @ w)
        out += e / (np.median(e[:ntr]) + 1e-3); k += 1
    return out / k if k else None


# ---------------------------------------------------------------- detector
def profile(X, ntr, w, view, ref, P, rng, Xtr=None):
    """distance profile (one value per time point) of one (view, scale, reference) component, or None.
    Xtr: train series given as a separate array (then X is the test series only and ntr = len(Xtr))"""
    n, C = X.shape
    if n < w + 1:
        return None
    s = max(1, w // P["qdiv"])
    if n / s > P["max_queries"]:
        s = max(1, w // 4)
    Wall = sliding_window_view(X, w, axis=0)                 # (n-w+1, C, w), lazy
    take = lambda idx: np.ascontiguousarray(np.swapaxes(Wall[idx], 1, 2))
    starts = np.arange(0, n - w + 1, s)
    if ref == "T":
        if ntr - w + 1 < 16 or ntr < 3 * w:
            return None
        rs = np.arange(0, ntr - w + 1); nref, k, excl = P["n_ref_T"], P["k_T"], False
        if Xtr is not None:
            Wtr = sliding_window_view(Xtr, w, axis=0)
    else:
        if n < 8 * w:
            return None
        rs = np.arange(0, n - w + 1); nref, k, excl = P["n_ref_S"], P["k_S"], True
    if len(rs) > nref:
        rs = np.sort(rng.choice(rs, nref, replace=False))
    chunk = int(np.clip(2e7 // (w * C), 256, 10000))
    rtake = take if (Xtr is None or ref != "T") else (lambda idx: np.ascontiguousarray(np.swapaxes(Wtr[idx], 1, 2)))
    R = np.concatenate([features(rtake(rs[a:a + chunk]), view, P, C) for a in range(0, len(rs), chunk)])
    sd = (R.std(0) + 1e-3) if view in ("stat", "spec") else 1.0
    R = np.ascontiguousarray((R / sd).astype(np.float32))
    d = np.empty(len(starts), dtype=np.float32)
    for a in range(0, len(starts), chunk):
        st = starts[a:a + chunk]
        F = np.ascontiguousarray((features(take(st), view, P, C) / sd).astype(np.float32))
        d[a:a + chunk] = knn_dist(F, R, k, st.astype(np.int64), rs.astype(np.int64), w) if excl else knn_dist(F, R, k)
    fin = np.isfinite(d)
    if not fin.all():
        d[~fin] = np.median(d[fin]) if fin.any() else 0.0
    return spread(d, starts, w, n)


def drknn_score(data_train, data, return_components=False, **kw):
    P = dict(DEF); P.update(kw)
    torch.set_num_threads(P["threads"])
    global _DEV
    _DEV = P["device"] if (P["device"] == "cpu" or torch.cuda.is_available()) else "cpu"
    X = np.asarray(data, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    sep = bool(P.get("train_separate", False))      # train given as its own series: `data` is the test series only
    if sep:
        Xt0 = np.asarray(data_train, dtype=np.float64)
        Xt0 = Xt0[:, None] if Xt0.ndim == 1 else Xt0
        X = np.concatenate([Xt0, X])
    n, C = X.shape; ntr = len(data_train)
    mu = X[:ntr].mean(0); sd = X[:ntr].std(0)
    X = (X - mu) / np.where(sd > 0, sd, 1.0) if C > 1 else (X - mu) / (sd + 1e-8)
    Xall = X
    if C > 1 and P["drop_binary"]:
        cont = np.array([len(np.unique(X[:ntr, c])) > 2 for c in range(C)])
        if cont.any() and not cont.all():
            X = np.ascontiguousarray(X[:, cont]); C = X.shape[1]
    p = period_acf(X[:ntr, 0] if sep else X[:, 0]) if P["use_period"] else 0
    Xcat, Xallcat, Xtr = X, Xall, None
    if sep:                                           # profiles and calibration on the test series only
        Xtr, X = X[:ntr], np.ascontiguousarray(X[ntr:]); n = len(X)

    def cut(e):                                       # residual computed on train+test: keep test, neutralise the junction
        if not sep:
            return e
        e = e[ntr:].copy(); e[:max(72, p + 2)] = np.median(e); return e
    scales = sorted(set(P["scales"]) | ({p, 2 * p} if p else set()))
    rng = np.random.default_rng(P["seed"])
    total = np.zeros(n); m = 0; comps = {}

    def add(name, prof):
        nonlocal total, m
        z = np.maximum(robust_z(prof), 0); total += z; m += 1
        if return_components:
            comps[name] = prof.astype(np.float32)

    for ref in P["refs"]:
        for view in P["views"]:
            for w in scales:
                if w > n // 4 or (view != "stat" and w < 8):
                    continue
                pr = profile(X, ntr, w, view, ref, P, rng, Xtr)
                if pr is not None:
                    add(f"{view}.{ref}|{w}", pr)
    if P["ar"]:
        es = []
        for c in range(C):
            e = ar_residual(Xcat[:, c], ntr, p)
            if e is not None:
                es.append(cut(e / (np.median(e[:ntr]) + 1e-6) if C > 1 else e))
        if es:
            e = np.mean(es, 0); cs = np.concatenate([[0.0], np.cumsum(e)]); i = np.arange(n)
            for w in P["ar_smooth"]:
                a = np.maximum(i - w // 2, 0); b = np.minimum(i + w - w // 2, n)
                add(f"ar|{w}", (cs[b] - cs[a]) / (b - a))
    if P["rel"] and Xall.shape[1] > 1:
        e = rel_residual(Xallcat, Xcat, ntr, P["rel_lags"] if Xall.shape[1] <= 40 else (0,))
        if e is not None:
            e = cut(e)
            cs = np.concatenate([[0.0], np.cumsum(e)]); i = np.arange(n)
            for w in P["ar_smooth"]:
                a = np.maximum(i - w // 2, 0); b = np.minimum(i + w - w // 2, n)
                add(f"rel|{w}", (cs[b] - cs[a]) / (b - a))
    score = total / max(m, 1)
    return (score, comps) if return_components else score


def run_DRkNN_Semisupervised(data_train, data_test, **HP):
    return drknn_score(data_train, data_test, **HP).ravel()
