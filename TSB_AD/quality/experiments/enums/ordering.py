"""The ordering-error (out-of-order) configurations of the experiments, added to the run by `settings()`.

Every configuration has an id and metadata (family, mechanism, granularity) for the analysis. The id is not stored
with the results: `config_id` finds it from a result row's (pollution, params), so no two configurations may share
(pollution, params) (checked at import, with the parameters).

    point_swap        max_lag: each value moves at most this many positions (None: anywhere in the series)
    segment_swap      segment_length points per segment; max_segment_lag: partners at most this many segments apart
                      (None: anywhere)
    permutation_swap  delayed batches of segment_length points (1: single readings; 100: IoTDB-Benchmark's batch
                      size), exactly round(fraction * n_batches) of them delayed by 1..max_delay batches (None: no
                      limit); min_batches leaves series with fewer batches unchanged (`actual["skipped"]`)
"""

from __future__ import annotations

import json
from itertools import product

ORDERING_POLLUTIONS = ("point_swap", "segment_swap", "permutation_swap")


def _config(id_, mechanism, granularity, pollution, params, enabled=True, legacy=False):
    return {"id": id_, "family": "ordering", "mechanism": mechanism, "granularity": granularity,
            "pollution": pollution, "params": params, "enabled": enabled, "legacy": legacy}


ORDERING_CONFIGS: list[dict] = [
    # point swaps: distance sweep P1-P2-P3, intensity sweep P2-P4-P5
    _config("P1", "swap", "point", "point_swap", {"fraction": 0.05, "max_lag": 4}),
    _config("P2", "swap", "point", "point_swap", {"fraction": 0.05, "max_lag": 32}),
    _config("P3", "swap", "point", "point_swap", {"fraction": 0.05, "max_lag": None}),
    _config("P4", "swap", "point", "point_swap", {"fraction": 0.10, "max_lag": 32}),
    _config("P5", "swap", "point", "point_swap", {"fraction": 0.20, "max_lag": 32}),
    # point delays: mechanism comparison with P2
    _config("D1", "delay", "point", "permutation_swap", {"segment_length": 1, "max_delay": 32, "fraction": 0.05}),
    # segment swaps: distance sweep S1-S2-S3, intensity sweep S1-S4-S5, length sweep S1-S7-S6. The lengths 10, 25 and 50
    # span the detectors' windows (find_length_rank on the 340 evaluation series: median 81, quartiles 24 and 125).
    # 100 is left out: an adjacent swap of two segments of 100 is the same event as a batch of 100 delayed by one (B1),
    # so it would mostly repeat B1 (not exactly: segments are not aligned to batches, and at 5% it makes half as many).
    _config("S1", "swap", "segment", "segment_swap", {"fraction": 0.05, "segment_length": 10, "max_segment_lag": 1}),
    _config("S2", "swap", "segment", "segment_swap", {"fraction": 0.05, "segment_length": 10, "max_segment_lag": 4}),
    _config("S3", "swap", "segment", "segment_swap", {"fraction": 0.05, "segment_length": 10, "max_segment_lag": None}),
    _config("S4", "swap", "segment", "segment_swap", {"fraction": 0.10, "segment_length": 10, "max_segment_lag": 1}),
    _config("S5", "swap", "segment", "segment_swap", {"fraction": 0.20, "segment_length": 10, "max_segment_lag": 1}),
    _config("S7", "swap", "segment", "segment_swap", {"fraction": 0.05, "segment_length": 25, "max_segment_lag": 1}),
    _config("S6", "swap", "segment", "segment_swap", {"fraction": 0.05, "segment_length": 50, "max_segment_lag": 1}),
    # delayed batches: distance sweep B1-B2-B3, intensity sweep B2-B7-B8. No min_batches: at segment_length 100 it
    # would skip none of the 340 evaluation series (the shortest has 1,000 points, 10 batches)
    _config("B1", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": 1, "fraction": 0.05}),
    _config("B2", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": 4, "fraction": 0.05}),
    _config("B3", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": None, "fraction": 0.05}),
    _config("B7", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": 4, "fraction": 0.10}),
    _config("B8", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": 4, "fraction": 0.20}),
    # optional
    _config("D2", "delay", "point", "permutation_swap", {"segment_length": 1, "max_delay": 4, "fraction": 0.05},
            enabled=False),
    _config("P6", "swap", "point", "point_swap", {"fraction": 0.05, "max_lag": 1}, enabled=False),
    _config("B4", "delay", "batch", "permutation_swap", {"segment_length": 10, "max_delay": 1, "fraction": 0.05},
            enabled=False),
    _config("B5", "delay", "batch", "permutation_swap", {"segment_length": 100, "max_delay": 1, "fraction": 0.10},
            enabled=False),
    # skips the series with fewer than 10 batches (n < 10,000): 131 of the 340 evaluation series
    _config("B6", "delay", "batch", "permutation_swap",
            {"segment_length": 1000, "max_delay": 1, "fraction": 0.05, "min_batches": 10}, enabled=False),
    # legacy: the first swap grids (commented out in settings.py), kept so that results stored with them keep an id
    *[_config(f"LP{i}", "swap", "point", "point_swap", {"fraction": f}, enabled=False, legacy=True)
      for i, f in enumerate([0.01, 0.1, 0.4], 1)],
    *[_config(f"LS{i}", "swap", "segment", "segment_swap", {"fraction": f, "num_swaps": k}, enabled=False, legacy=True)
      for i, (f, k) in enumerate(product([0.05, 0.1, 0.2], [1, 5, 20]), 1)],
    # derangement of num_permutations near-equal segments
    *[_config(f"LD{i}", "swap", "segment", "permutation_swap", {"num_permutations": k}, enabled=False, legacy=True)
      for i, k in enumerate([2, 8, 24], 1)],
]


def params_key(pollution: str, params) -> tuple[str, str]:
    """(pollution, params as sorted JSON) with whole floats as ints (10.0 -> 10), as the results' run key stores
    them; `params` may be a dict or its JSON text (SQLite)."""
    if isinstance(params, str):
        params = json.loads(params)
    params = {k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in params.items()
              if k != "applicability"}
    return pollution, json.dumps(params, sort_keys=True)


def _check(configs) -> dict[tuple[str, str], dict]:
    """{params_key: config}; raises on a duplicate id, a duplicate (pollution, params) or invalid parameters."""
    from TSB_AD.quality import _check_params

    by_key, ids = {}, set()
    for config in configs:
        if config["id"] in ids:
            raise ValueError(f"duplicate ordering config id {config['id']!r}")
        ids.add(config["id"])
        if config["pollution"] not in ORDERING_POLLUTIONS:
            raise ValueError(f"{config['id']}: {config['pollution']!r} is not an ordering error")
        _check_params(config["pollution"], dict(config["params"]))
        key = params_key(config["pollution"], config["params"])
        if key in by_key:
            raise ValueError(f"ordering configs {by_key[key]['id']} and {config['id']} share (pollution, params) {key}")
        by_key[key] = config
    return by_key


_BY_KEY = _check(ORDERING_CONFIGS)


def config_id(pollution: str, params) -> str | None:
    """The ORDERING_CONFIGS id of a result row's (pollution, params), or None (another pollution, the clean
    baseline, or parameters that are in no configuration)."""
    config = _BY_KEY.get(params_key(pollution, params)) if pollution in ORDERING_POLLUTIONS else None
    return config and config["id"]


def ordering_config(id_: str) -> dict:
    """The configuration with this id."""
    for config in ORDERING_CONFIGS:
        if config["id"] == id_:
            return config
    raise KeyError(f"no ordering config {id_!r}")


def ordering_pollutions() -> dict[str, list[dict]]:
    """{pollution: [params, ...]} of the enabled configurations, in their order."""
    out: dict[str, list[dict]] = {}
    for config in ORDERING_CONFIGS:
        if config["enabled"]:
            out.setdefault(config["pollution"], []).append(dict(config["params"]))
    return out
