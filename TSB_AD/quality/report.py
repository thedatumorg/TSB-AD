"""What a pollution was asked to do (`desired`) versus what it did (`actual`).

    polluted, report = pollute(series, "point_swap", fraction=0.1, return_report=True)
    report["desired"]   # {"affected": 402, "swaps": 201}
    report["actual"]    # {"affected": 402, "swaps": 201}

Both have the same keys. `affected` is the number of points changed (made missing, shifted, frozen or moved); the
other keys depend on the type:

    point_missing    fraction
    burst_missing    bursts, burst_length, longest_burst, fraction
    gilbert_elliott  fraction, runs, mean_run_length
    white_noise      snr_db
    spikes           multiplier
    stuck            blocks, block_length
    point_swap       swaps, max_lag; `actual` also has requested_swaps, mean_distance and max_distance (|i - j|)
    segment_swap     swaps, segment_length, max_segment_lag; `actual` also has requested_swaps, mean_distance,
                     max_distance (|j - i| of the segment starts) and mean_distance_segments
    permutation_swap segments (num_permutations) or num_batches, segment_length, max_delay, delayed_batches,
                     effective_fraction (segment_length); `actual` also has mean_delay, mean/max_displacement (in segments or
                     batches) and skipped (the reason when the series was left unchanged)
    late_arrival     late, batches / delay

The ordering errors (point_swap, segment_swap, permutation_swap) also have in `actual` the common disorder
statistics of `ORDERING_FIELDS` (see `jenga_corruptions.disorder`): fraction_moved, mean/max_displacement_samples
(over the moved positions), inversions and normalized_inversions = 2 * inversions / (n * (n - 1)).

`desired` is what a perfect run gives (for example `int(n * fraction / 2)` swaps); the Icewafl-based types decide
each point independently, so their `actual` varies around it. `actual` is measured on the polluted series; the
JENGA-based types also report the exact bursts, blocks, swaps or segments they made.
"""

from __future__ import annotations

import numpy as np

ORDERING_FIELDS = ("fraction_moved", "mean_displacement_samples", "max_displacement_samples", "inversions",
                   "normalized_inversions")
ORDERING_KINDS = ("point_swap", "segment_swap", "permutation_swap")


def _runs(mask) -> list[int]:
    """Lengths of the runs of consecutive True values."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.view(np.int8), [0]])))
    return (edges[1::2] - edges[0::2]).tolist()


def _round(value, digits=4):
    return round(float(value), digits)


def describe(kind: str, params: dict, original, polluted, extra: dict | None = None) -> dict:
    """`{"desired": {...}, "actual": {...}}` for one pollution of the applicable points (`original`); `extra` is the
    backend's own report."""
    extra = extra or {}
    x = np.asarray(original, dtype=float)
    y = np.asarray(polluted, dtype=float)
    n = len(x)
    changed = ~((x == y) | (np.isnan(x) & np.isnan(y)))
    new_missing = np.isnan(y) & ~np.isnan(x)
    n_changed = int(changed.sum())
    n_new_missing = int(new_missing.sum())
    desired: dict = {}
    actual: dict = {"affected": n_changed}

    if kind == "point_missing":
        desired = {"affected": int(n * params["fraction"]), "fraction": params["fraction"]}
        actual = {"affected": n_new_missing, "fraction": _round(n_new_missing / n)}

    elif kind in ("burst_missing", "gilbert_elliott"):
        runs = _runs(new_missing)
        if kind == "burst_missing":
            length = max(1, int(n * params["fraction"]) // params["num_bursts"])
            desired = {"affected": params["num_bursts"] * length, "bursts": params["num_bursts"],
                       "burst_length": length, "fraction": _round(params["num_bursts"] * length / n)}
            actual = {"affected": n_new_missing, "bursts": len(runs),
                      "burst_length": _round(np.mean(runs)) if runs else 0,
                      "longest_burst": max(runs, default=0), "fraction": _round(n_new_missing / n)}
        else:
            rate = params["a"] / (params["a"] + params["b"])
            desired = {"affected": int(round(n * rate)), "fraction": _round(rate), "mean_run_length": _round(1 / params["b"])}
            actual = {"affected": n_new_missing, "fraction": _round(n_new_missing / n), "runs": len(runs),
                      "mean_run_length": _round(np.mean(runs)) if runs else 0}

    elif kind == "white_noise":
        both = ~np.isnan(x) & ~np.isnan(y)
        noise_power = float(np.mean((y[both] - x[both]) ** 2)) if both.any() else 0.0
        signal_power = float(np.mean(x[both] ** 2)) if both.any() else 0.0
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 and signal_power > 0 else None
        desired = {"affected": int((~np.isnan(x)).sum()), "snr_db": params["snr_db"]}
        actual = {"affected": n_changed, "snr_db": None if snr is None else _round(snr, 3)}

    elif kind == "spikes":
        std = np.nanstd(x, ddof=1) if n > 1 else 0.0
        std = 1.0 if std == 0 or np.isnan(std) else std
        # a point hit by both a +k*std and a -k*std spike ends up equal to the original up to rounding
        spiked = np.abs(y - x) > 1e-9 * std
        desired = {"affected": int(n * params["fraction"]), "multiplier": params["multiplier"]}
        actual = {"affected": int(spiked.sum()),
                  "multiplier": _round(np.mean(np.abs(y[spiked] - x[spiked])) / std) if spiked.any() else 0}

    elif kind == "stuck":
        length = max(1, int(n * params["fraction"]) // params["stuck_blocks"])
        desired = {"affected": params["stuck_blocks"] * length, "blocks": params["stuck_blocks"], "block_length": length}
        actual = {"affected": n_changed, "blocks": extra.get("blocks", len(_runs(changed))),
                  "block_length": extra.get("block_length", length)}

    elif kind == "point_swap":
        swaps = max(1, int(params["fraction"] * n / 2))
        max_lag = params.get("max_lag")
        desired = {"affected": 2 * swaps, "swaps": swaps, "max_lag": max_lag}
        actual = {"affected": n_changed, "swaps": extra.get("swaps", n_changed // 2), "max_lag": max_lag,
                  "requested_swaps": extra.get("requested_swaps"), "mean_distance": extra.get("mean_distance"),
                  "max_distance": extra.get("max_distance")}

    elif kind == "segment_swap":
        if params.get("segment_length") is not None:
            length = int(params["segment_length"])
            swaps = max(1, int(params["fraction"] * n / (2 * length)))
        else:
            length = max(1, int(params["fraction"] * n / (2 * params["num_swaps"])))
            swaps = params["num_swaps"]
        max_segment_lag = params.get("max_segment_lag")
        desired = {"affected": 2 * swaps * length, "swaps": swaps, "segment_length": length,
                   "max_segment_lag": max_segment_lag}
        actual = {"affected": n_changed, "swaps": extra.get("swaps", n_changed // (2 * length)),
                  "segment_length": extra.get("segment_length", length), "max_segment_lag": max_segment_lag,
                  "requested_swaps": extra.get("requested_swaps"), "mean_distance": extra.get("mean_distance"),
                  "max_distance": extra.get("max_distance"),
                  "mean_distance_segments": extra.get("mean_distance_segments")}

    elif kind == "late_arrival":
        batches = round(n * params["fraction"] / params["batch_size"])
        desired = {"late": batches * params["batch_size"], "batches": batches, "delay": params["delay"]}
        actual = {"affected": n_changed, "late": extra.get("late"), "delay": extra.get("max_delay")}

    elif kind == "permutation_swap":
        moved = {k: extra.get(k) for k in ("mean_displacement", "max_displacement", "skipped")}
        if params.get("segment_length") is None:
            desired = {"affected": n, "segments": params["num_permutations"]}
            actual = {"affected": n_changed, "segments": extra.get("segments", params["num_permutations"]), **moved}
        else:
            length = int(params["segment_length"])
            n_b = n // length
            runs = n_b >= max(2, params.get("min_batches") or 2)
            delayed = min(n_b - 1, max(1, int(params["fraction"] * n_b + 0.5))) if runs else 0
            desired = {"num_batches": n_b, "segment_length": length, "max_delay": params.get("max_delay"),
                       "delayed_batches": delayed, "effective_fraction": delayed / n_b if n_b else None}
            actual = {"affected": n_changed, "num_batches": extra.get("num_batches", n_b),
                      "segment_length": extra.get("segment_length", length), "max_delay": params.get("max_delay"),
                      "delayed_batches": extra.get("delayed_batches"), "mean_delay": extra.get("mean_delay"),
                      "effective_fraction": extra.get("effective_fraction"), **moved}

    if kind in ORDERING_KINDS:
        actual.update({k: extra.get(k) for k in ORDERING_FIELDS})
    return {"desired": desired, "actual": actual}
