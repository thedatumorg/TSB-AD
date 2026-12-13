"""
Syntropic_MP: Syntropic (TSB-AD PR, Spiro El Khoury & John Kane, Syntropic Labs) plus a
training-referenced matrix-profile score.

Four robust-z-normalised anomaly scores, combined as a weighted mean (WSK : DiffZ : Time-RCD : MP = 2 : 1 : 0.5 : 1):

1-3. WSK, DiffZ and Time-RCD zero-shot, computed exactly as in TSB_AD/models/Syntropic.py
     (same functions, same arguments, same pinned Time-RCD revision).
4.   MP: for every length-p subsequence (p = find_length_rank of the series), the z-normalised Euclidean
     distance to its nearest subsequence of the training prefix, excluding prefix subsequences whose start
     is within e = ceil(p/4) of its own start (stumpy's default exclusion zone). Subsequences inside the
     prefix use the prefix self-join; later subsequences use an AB-join against the prefix, with the same
     exclusion applied to the first e of them. The point score is the max over
     the subsequences that cover the point. If p < 16 the MP score is set to zero (short z-normalised
     windows are mostly noise).

The detector uses only the series and the training-prefix length; it never sees the filename or the labels.
One global configuration. The candidate was chosen on TSB-AD-U-Tuning; the choice among a few
pre-specified candidates was checked on the univariate series that are in TSB-AD-U-Eva-Full but in
neither TSB-AD-U-Eva nor TSB-AD-U-Tuning. TSB-AD-U-Eva was not used to choose anything.

License: Apache-2.0 (same as Syntropic.py and TSB-AD).
"""
import numpy as np

from ..utils.slidingWindows import find_length_rank
from . import Syntropic as S

MIN_MP_WINDOW = 16


def _windows_to_points(win_score, w, n):
    from scipy.ndimage import maximum_filter1d
    padded = np.concatenate([np.full(w - 1, -np.inf), win_score, np.full(w - 1, -np.inf)])
    return maximum_filter1d(padded, w)[w // 2: w // 2 + n]


def mp_ab(x, train_len, m):
    """Training-referenced matrix profile, mapped to points (see module docstring).

    For every subsequence start s, the distance to the nearest training-prefix subsequence whose start j
    satisfies |s - j| > e, with e = ceil(m / 4) (stumpy's default exclusion zone)."""
    import math
    import stumpy
    x = np.asarray(x, dtype=float).ravel()
    n = len(x)
    m = int(max(m, 4))
    if train_len < 2 * m + 2 or n < 2 * m or n <= train_len:
        return np.zeros(n)
    ref = x[:train_len]
    last = train_len - m
    p_train = stumpy.stump(ref, m)[:, 0].astype(float)
    p_after = stumpy.stump(x[last + 1:], m, T_B=ref, ignore_trivial=False)[:, 0].astype(float)
    # the first e subsequences after the prefix overlap the last prefix subsequences: apply the same exclusion zone
    e = math.ceil(m / 4)
    for k in range(min(e, len(p_after))):
        s = last + 1 + k
        d = np.asarray(stumpy.mass(x[s:s + m], ref), dtype=float)
        j = np.arange(len(d))
        d[np.abs(s - j) <= e] = np.inf
        p_after[k] = float(d.min()) if np.isfinite(d).any() else np.inf
    prof = np.concatenate([p_train, p_after])
    if len(prof) != n - m + 1:
        raise ValueError(f"matrix profile length {len(prof)} != {n - m + 1}")
    fin = np.isfinite(prof)
    if not fin.any():
        return np.zeros(n)
    prof = np.where(fin, prof, prof[fin].max())
    return _windows_to_points(prof, m, n)


def time_rcd(data, win_size=15000, batch_size=64, device="cpu", checkpoint=None):
    """Same as Syntropic.time_rcd, except that huggingface_hub is imported only when no local checkpoint is given."""
    from .Time_RCD import Time_RCD
    if checkpoint is None:
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download(S.TIME_RCD_REPO, S.TIME_RCD_FILE, revision=S.TIME_RCD_REVISION)
    clf = Time_RCD(win_size=win_size, input_c=data.shape[1], batch_size=batch_size,
                   device=device, checkpoint=checkpoint, model_id=S.TIME_RCD_REPO)
    clf.zero_shot(data)
    return np.asarray(clf.decision_scores_).ravel()


def run_Syntropic_MP_Semisupervised(data_train, data_test, weights=(2.0, 1.0, 0.5, 1.0), k=3,
                                    max_train_windows=20000, time_rcd_win_size=15000,
                                    time_rcd_batch_size=64, device="cpu", time_rcd_checkpoint=None):
    """data_train is the official training prefix and data_test the whole series."""
    data_test = np.asarray(data_test, dtype=float)
    x = data_test.ravel()
    train_len = len(data_train)
    p = find_length_rank(x.reshape(-1, 1), rank=1)
    mp = mp_ab(x, train_len, p) if p >= MIN_MP_WINDOW else np.zeros(len(x))
    parts = [
        S.wsk(x, train_len, k=k, max_train_windows=max_train_windows),
        S.diffz(x, train_len),
        time_rcd(data_test.reshape(len(x), -1), win_size=time_rcd_win_size,
                 batch_size=time_rcd_batch_size, device=device, checkpoint=time_rcd_checkpoint),
        mp,
    ]
    return np.average([S._normalise(q) for q in parts], axis=0, weights=np.asarray(weights, dtype=float))
