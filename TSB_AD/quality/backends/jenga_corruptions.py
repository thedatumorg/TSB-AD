"""Time-series corruptions as JENGA `TabularCorruption`s, for the errors neither Icewafl nor JENGA ships.

JENGA has only tabular corruptions, so these use its extension API: JENGA's `(column, fraction, ...)` constructor and
`transform(df) -> corrupted copy`, with randomness from the global `np.random` like JENGA's own corruptions. All
target the whole series. After `transform`, `report` holds what was actually done (bursts, blocks, swaps or
segments), which `TSB_AD.quality.report` compares with what was asked for.
"""

import numpy as np
from jenga.basis import TabularCorruption


def _zscores(values):
    return (values - np.nanmean(values)) / (np.nanstd(values) + 1e-10)


def count_inversions(perm) -> int:
    """Number of inverted pairs (p < q with perm[p] > perm[q]) of a permutation of 0..n-1.

    Bottom-up merge counting, vectorized: at block width 2w, every element of a right half adds the number of
    elements of its left half that are larger. Each level is one sort, so O(n log^2 n) without a Python loop over
    the elements (a fraction of a second at n = 300,000)."""
    v = np.asarray(perm, dtype=np.int64)
    n = len(v)
    index = np.arange(n, dtype=np.int64)
    total, w = 0, 1
    while w < n:
        block = index // (2 * w)
        is_left = (index % (2 * w)) < w
        order = np.argsort(block * n + v, kind="stable")  # by block, then by value
        left_sorted, block_sorted = is_left[order], block[order]
        left_per_block = np.bincount(block, weights=is_left).astype(np.int64)
        left_in_earlier_blocks = np.concatenate([[0], np.cumsum(left_per_block)])[block_sorted]
        smaller_left = np.cumsum(left_sorted) - left_sorted - left_in_earlier_blocks  # left values below, same block
        right = ~left_sorted
        total += int((left_per_block[block_sorted[right]] - smaller_left[right]).sum())
        w *= 2
    return total


def disorder(perm) -> dict:
    """The common disorder statistics of an ordering error, from `perm` (perm[p] = original index of the value now
    at position p); the permutation itself is not kept.

    `fraction_moved`: share of positions whose value changed position. `mean_displacement_samples` /
    `max_displacement_samples`: |perm[p] - p| over the moved positions (None if none moved). `inversions`: inverted
    pairs N_inv. `normalized_inversions`: 2 * N_inv / (n * (n - 1)), 0 for the identity and 1 for the reversal."""
    perm = np.asarray(perm, dtype=np.int64)
    n = len(perm)
    displacement = np.abs(perm - np.arange(n))
    moved = displacement > 0
    inversions = count_inversions(perm) if moved.any() else 0
    return {"fraction_moved": float(moved.mean()) if n else 0.0,
            "mean_displacement_samples": float(displacement[moved].mean()) if moved.any() else None,
            "max_displacement_samples": int(displacement.max()) if moved.any() else None,
            "inversions": int(inversions),
            "normalized_inversions": 2 * inversions / (n * (n - 1)) if n > 1 else 0.0}


class BurstMissingValues(TabularCorruption):
    """`num_bursts` runs of `max(1, int(n * fraction) // num_bursts)` consecutive missing values.
    Burst starts are uniform ('MCAR') or weighted by the mean |z| ('MNAR_extreme') / mean
    max(z, 0) + 0.01 ('MNAR_high') over the burst window."""

    def __init__(self, column, fraction, num_bursts, mechanism="MCAR"):
        super().__init__(column, fraction, sampling=mechanism)
        self.num_bursts = num_bursts
        self.mechanism = mechanism

    def transform(self, data):
        df = data.copy(deep=True)
        n = len(df)
        length = max(1, int(n * self.fraction) // self.num_bursts)
        starts = np.arange(0, n - length + 1)
        count = min(self.num_bursts, len(starts))
        if count == 0:
            return df
        p = None
        if self.mechanism != "MCAR":
            z = _zscores(df[self.column].to_numpy(dtype=float))
            score = np.nan_to_num(np.abs(z) if self.mechanism == "MNAR_extreme" else np.maximum(z, 0))
            cum = np.concatenate([[0.0], np.cumsum(score)])
            p = (cum[starts + length] - cum[starts]) / length
            if self.mechanism == "MNAR_high":
                p = p + 0.01
            if p.sum() > 0:
                p = p / p.sum()
                count = min(count, int((p > 0).sum()))  # choice(replace=False) needs enough non-zero weights
            else:  # no value stands out (e.g. a constant series): every start is equally likely
                p = None
        chosen = np.random.choice(starts, size=count, replace=False, p=p)
        self.report = {"bursts": int(len(chosen)), "burst_length": int(length)}
        rows = np.unique(np.concatenate([np.arange(s, s + length) for s in chosen]))
        df.iloc[rows, df.columns.get_loc(self.column)] = np.nan
        return df


class StuckValues(TabularCorruption):
    """`stuck_blocks` runs of `max(1, int(n * fraction) // stuck_blocks)` points frozen to the
    value at the start of the run (a frozen sensor)."""

    def __init__(self, column, fraction, stuck_blocks):
        super().__init__(column, fraction)
        self.stuck_blocks = stuck_blocks

    def transform(self, data):
        df = data.copy(deep=True)
        values = np.array(df[self.column], dtype=float)
        length = max(1, int(len(df) * self.fraction) // self.stuck_blocks)
        starts = np.random.choice(len(df), size=min(self.stuck_blocks, len(df)), replace=False)
        for s in starts:
            values[s : s + length] = values[s]
        self.report = {"blocks": int(len(starts)), "block_length": int(length)}
        df[self.column] = values
        return df


class SwappedPoints(TabularCorruption):
    """Swaps pairs of points (point mode) or of equal-length segments (segment mode) of the series.

    Point mode (`num_swaps` and `segment_length` None): `max(1, int(fraction * n / 2))` pairs of points.
    `max_lag=d` (samples) pairs every point with a free point at most `d` positions away, visiting the
    positions in random order (`np.random.permutation`) and drawing each partner uniformly among the unused
    positions of `[i - d, i + d]`; a position without a free partner is skipped, so fewer swaps may be made.
    Every point moves at most once, so no value moves more than `d`. `max_lag=None` pairs points anywhere.

    Segment mode, `num_swaps` set (and `segment_length` None): `num_swaps` pairs of segments of
    `max(1, int(fraction * n / (2 * num_swaps)))` points, partners anywhere; one attempt per swap.

    Segment mode, `segment_length=L`: `max(1, int(fraction * n / (2 * L)))` pairs of segments of `L` points
    (`num_swaps` is ignored). Each attempt draws a free segment start `i`, then a free partner start `j` with
    `L <= |j - i|`, and `|j - i| <= max_segment_lag * L` when `max_segment_lag` is set (1: adjacent segments);
    attempts stop at the requested swaps or after `20 * swaps` attempts, so fewer swaps may be made.

    In both segment modes segments move as intact blocks and never overlap each other or an earlier swap.
    With `applicability` other than global, distances count the applicable points only (`pollute` swaps
    within them).

    `report`, point mode: `swaps` (made), `requested_swaps`, `max_lag`, `mean_distance` / `max_distance`
    (|i - j|; None without swaps), `segment_length` (1). Segment mode: `swaps`, `requested_swaps`,
    `segment_length`, `max_segment_lag`, `mean_distance` / `max_distance` (|j - i| of the segment starts,
    in samples) and `mean_distance_segments` (the mean divided by the segment length). Every mode also has the
    common disorder statistics of `disorder` (fraction_moved, mean/max_displacement_samples, inversions,
    normalized_inversions)."""

    def __init__(self, column, fraction, num_swaps=None, max_lag=None, segment_length=None, max_segment_lag=None):
        super().__init__(column, fraction)
        for name, value in (("max_lag", max_lag), ("segment_length", segment_length),
                            ("max_segment_lag", max_segment_lag)):
            if value is not None and (int(value) != value or value < 1):
                raise ValueError(f"{name} must be an integer >= 1 or None, got {value!r}")
        if max_lag is not None and (num_swaps is not None or segment_length is not None):
            raise ValueError("max_lag applies to point swaps only (num_swaps and segment_length None)")
        if max_segment_lag is not None and segment_length is None:
            raise ValueError("max_segment_lag needs segment_length")
        self.num_swaps = num_swaps
        self.max_lag = None if max_lag is None else int(max_lag)
        self.segment_length = None if segment_length is None else int(segment_length)
        self.max_segment_lag = None if max_segment_lag is None else int(max_segment_lag)

    def transform(self, data):
        df = data.copy(deep=True)
        n = len(df)
        values = np.array(df[self.column], dtype=float)
        perm = np.arange(n)  # perm[p]: original index of the value at position p; swapped along with `values`
        if self.segment_length is not None:
            length = self.segment_length
            swaps = max(1, int(self.fraction * n / (2 * length)))
            made, distances = self._swap_segments_within_lag(values, perm, length, swaps)
        else:
            if self.num_swaps is None:
                length, swaps = 1, max(1, int(self.fraction * n / 2))
            else:
                length, swaps = max(1, int(self.fraction * n / (2 * self.num_swaps))), self.num_swaps
            made, distances = self._swap(values, perm, length, swaps)

        mean = float(np.mean(distances)) if distances else None
        longest = int(max(distances)) if distances else None
        if self.num_swaps is None and self.segment_length is None:  # point mode
            self.report = {"swaps": int(made), "requested_swaps": int(swaps), "max_lag": self.max_lag,
                           "mean_distance": mean, "max_distance": longest, "segment_length": int(length)}
        else:
            self.report = {"swaps": int(made), "requested_swaps": int(swaps), "segment_length": int(length),
                           "max_segment_lag": self.max_segment_lag, "mean_distance": mean, "max_distance": longest,
                           "mean_distance_segments": None if mean is None else mean / length}
        self.report.update(disorder(perm))
        df[self.column] = values
        return df

    def _swap_segments_within_lag(self, values, perm, length, swaps):
        """Segment mode with `segment_length`, in place on `values` and `perm`; returns (swaps made, |j - i| per
        swap)."""
        n = len(values)
        used = np.zeros(n, dtype=bool)
        farthest = np.inf if self.max_segment_lag is None else self.max_segment_lag * length
        distances = []
        made = attempts = 0
        while made < swaps and attempts < 20 * swaps:
            attempts += 1
            # a start is free when its whole segment [s, s + length) is unused
            taken = np.concatenate([[0], np.cumsum(used)])
            starts = np.flatnonzero(taken[length:] - taken[:-length] == 0)
            if len(starts) < 2:
                break
            i = np.random.choice(starts)
            gaps = np.abs(starts - i)
            partners = starts[(gaps >= length) & (gaps <= farthest)]
            if len(partners) == 0:
                continue
            j = np.random.choice(partners)
            values[i : i + length], values[j : j + length] = values[j : j + length].copy(), values[i : i + length].copy()
            perm[i : i + length], perm[j : j + length] = perm[j : j + length].copy(), perm[i : i + length].copy()
            used[i : i + length] = used[j : j + length] = True
            distances.append(abs(int(i) - int(j)))
            made += 1
        return made, distances

    def _swap(self, values, perm, length, swaps):
        """Point mode and segment mode with `num_swaps`, in place on `values` and `perm`; returns (swaps made,
        |i - j| per swap)."""
        n = len(values)
        distances = []
        if length == 1 and self.max_lag is not None:
            used = np.zeros(n, dtype=bool)
            made = 0
            for i in np.random.permutation(n):
                if made >= swaps:
                    break
                if used[i]:
                    continue
                lo = max(0, i - self.max_lag)
                free = lo + np.flatnonzero(~used[lo : i + self.max_lag + 1])
                free = free[free != i]
                if len(free) == 0:
                    continue
                j = np.random.choice(free)
                values[i], values[j] = values[j], values[i]
                perm[i], perm[j] = perm[j], perm[i]
                used[i] = used[j] = True
                distances.append(abs(int(i) - int(j)))
                made += 1
        elif length == 1:
            # random pairing of distinct points: a uniform random matching, without a loop over the series
            chosen = np.random.choice(n, size=2 * min(swaps, n // 2), replace=False)
            first, second = chosen[0::2], chosen[1::2]
            values[first], values[second] = values[second].copy(), values[first].copy()
            perm[first], perm[second] = perm[second].copy(), perm[first].copy()
            made = len(first)
            distances = np.abs(first - second).tolist()
        else:
            used = np.zeros(n, dtype=bool)
            made = 0
            for _ in range(swaps):
                # a start is free when its whole segment [s, s + length) is unused
                taken = np.concatenate([[0], np.cumsum(used)])
                starts = np.flatnonzero(taken[length:] - taken[:-length] == 0)
                if len(starts) < 2:
                    break
                i = np.random.choice(starts)
                others = starts[np.abs(starts - i) >= length]
                if len(others) == 0:
                    continue
                j = np.random.choice(others)
                values[i : i + length], values[j : j + length] = (
                    values[j : j + length].copy(),
                    values[i : i + length].copy(),
                )
                perm[i : i + length], perm[j : j + length] = perm[j : j + length].copy(), perm[i : i + length].copy()
                used[i : i + length] = used[j : j + length] = True
                distances.append(abs(int(i) - int(j)))
                made += 1
        return made, distances


class PermutedSegments(TabularCorruption):
    """Reorders segments of the series; only the values of `column` move (timestamps and labels stay).

    Permutation mode (`num_permutations`, no `segment_length`): cuts the series into `num_permutations` near-equal
    segments and reorders them with a derangement (no segment keeps its place).

    Delayed-batch mode (`segment_length=L`, needs `fraction`): cuts the series into `n_b = n // L` batches of `L`
    points; the last `n % L` points stay in place. Exactly `min(n_b - 1, max(1, round(fraction * n_b)))` batches
    (half up) are delayed, drawn without replacement among all batches but the last (a delayed last batch would
    arrive last anyway). A delayed batch `i` is delayed by `k` batches, `k` uniform in {1, ..., min(max_delay,
    n_b - 1 - i)} (`max_delay=None`: no limit), so no delay runs past the end of the series. Batches are reordered by
    the arrival key `index + k + 0.5` (`index` when not delayed) with a stable sort, so a delayed batch is overtaken by
    the next `k` batches (unless some of them are delayed too); no batch moves more than `max_delay` positions, every
    batch keeps its internal order, and at least one batch always moves (the batch after the last delayed one is not
    delayed and overtakes it). With fewer than 2 batches, or fewer than `min_batches`, the series is left unchanged
    and `report["skipped"]` says why.

    Point-level delays (`segment_length=1`): every batch is one reading, so exactly `round(fraction * n)` readings
    (half up) are delayed by 1..`max_delay` positions and the readings are ordered by arrival.

    `report`: `segments` (permutation mode: segments reordered, 0 if none), `num_batches`, `segment_length`,
    `max_delay`, `mean_delay` (mean `k` of the delayed batches, in batches; None in permutation mode or when
    skipped), `delayed_batches` and `effective_fraction` (`delayed_batches / num_batches`; None in permutation
    mode, 0 when skipped), `mean_displacement` / `max_displacement`
    (|new position - old position|, in segments or batches), `skipped` (None, or the reason), and the common
    disorder statistics of `disorder`, in samples (fraction_moved, mean/max_displacement_samples, inversions,
    normalized_inversions; those of an unchanged series when skipped)."""

    def __init__(self, column, num_permutations=None, segment_length=None, max_delay=None, fraction=None,
                 min_batches=None):
        for name, value in (("num_permutations", num_permutations), ("segment_length", segment_length),
                            ("max_delay", max_delay), ("min_batches", min_batches)):
            if value is not None and (int(value) != value or value < 1):
                raise ValueError(f"{name} must be an integer >= 1 or None, got {value!r}")
        if segment_length is None:
            for name, value in (("max_delay", max_delay), ("fraction", fraction), ("min_batches", min_batches)):
                if value is not None:
                    raise ValueError(f"{name} requires segment_length")
            if num_permutations is None:
                raise ValueError("PermutedSegments needs num_permutations or segment_length")
        elif fraction is None:
            raise ValueError("segment_length requires fraction (the share of batches that are delayed)")
        elif not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
        super().__init__(column, fraction=1.0 if fraction is None else fraction)
        self.num_permutations = num_permutations
        self.segment_length = None if segment_length is None else int(segment_length)
        self.max_delay = None if max_delay is None else int(max_delay)
        self.min_batches = None if min_batches is None else int(min_batches)

    def transform(self, data):
        df = data.copy(deep=True)
        if self.segment_length is not None:
            return self._delay_batches(df)
        n, k = len(df), self.num_permutations
        self.report = {"segments": 0, "num_batches": int(k), "segment_length": None, "max_delay": None,
                       "mean_delay": None, "delayed_batches": None, "effective_fraction": None, "mean_displacement": None,
                       "max_displacement": None, "skipped": None, **disorder(np.arange(n))}
        if k < 2 or n < 2 * k:
            self.report["skipped"] = f"needs at least 2 segments of 2 points (n={n}, num_permutations={k})"
            return df
        segments = np.array_split(np.arange(n), k)
        while True:
            perm = np.random.permutation(k)
            if not np.any(perm == np.arange(k)):
                break
        order = np.concatenate([segments[i] for i in perm])
        df[self.column] = df[self.column].to_numpy()[order]
        displacement = np.abs(np.arange(k) - perm)  # segment perm[j] lands at position j
        self.report.update(segments=int(k), mean_displacement=float(displacement.mean()),
                           max_displacement=int(displacement.max()), **disorder(order))
        return df

    def _delay_batches(self, df):
        n, length = len(df), self.segment_length
        n_b = n // length
        self.report = {"segments": 0, "num_batches": int(n_b), "segment_length": length, "max_delay": self.max_delay,
                       "mean_delay": None, "delayed_batches": 0, "effective_fraction": 0.0 if n_b else None, "mean_displacement": None,
                       "max_displacement": None, "skipped": None, **disorder(np.arange(n))}
        if n_b < 2:
            self.report["skipped"] = f"fewer than 2 batches (n={n}, segment_length={length})"
            return df
        if self.min_batches is not None and n_b < self.min_batches:
            self.report["skipped"] = f"{n_b} batches < min_batches={self.min_batches}"
            return df
        delayed_count = min(n_b - 1, max(1, int(self.fraction * n_b + 0.5)))
        max_delay = n_b - 1 if self.max_delay is None else self.max_delay
        delayed = np.random.choice(n_b - 1, size=delayed_count, replace=False)  # never the last batch
        delays = np.random.randint(1, np.minimum(max_delay, n_b - 1 - delayed) + 1)  # never past the end
        key = np.arange(n_b, dtype=float)
        key[delayed] += delays + 0.5
        arrival = np.argsort(key, kind="stable")  # batch arrival[j] lands at position j
        values = df[self.column].to_numpy()
        perm = np.concatenate([np.arange(n_b * length).reshape(n_b, length)[arrival].ravel(), np.arange(n_b * length, n)])
        df[self.column] = values[perm]
        position = np.empty(n_b, dtype=int)
        position[arrival] = np.arange(n_b)
        displacement = np.abs(position - np.arange(n_b))
        self.report.update(delayed_batches=int(delayed_count), effective_fraction=delayed_count / n_b,
                           mean_delay=float(delays.mean()),
                           mean_displacement=float(displacement.mean()), max_displacement=int(displacement.max()),
                           **disorder(perm))
        return df
