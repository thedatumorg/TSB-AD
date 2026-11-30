"""Compound pollution: several pollutions applied one after the other to the same series.

    from TSB_AD.quality.compound import pollute_steps

    polluted = pollute_steps(series, [{"kind": "white_noise", "params": {"snr_db": 10}},
                                      {"kind": "point_missing", "params": {"fraction": 0.1, "mechanism": "MCAR"}}],
                             labels=labels, seed=0)

Each step is one `pollute` call on the output of the previous step, with that step's parameters (`applicability`
among them, if given). The first step uses `seed`, so it is the same pollution as `pollute(series, kind, seed=seed)`
alone; step i uses `seed + STEP_SEED_OFFSET * i`. Different seeds keep the steps independent: two pollutions drawn
with the same seed can pick the same points (spikes followed by point_missing with one seed removed 2.4 times more
of the spikes than chance would).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from TSB_AD.quality.enums import POLLUTION_TYPES, VALUE_COL

STEP_SEED_OFFSET = 100_000  # step i is seeded with seed + STEP_SEED_OFFSET * i


def _values(series) -> np.ndarray:
    if isinstance(series, pd.DataFrame):
        return series[VALUE_COL].to_numpy(dtype=float)
    return np.asarray(series, dtype=float).ravel()


def pollute_steps(series, steps, *, labels=None, seed: int = 42, return_report: bool = False):
    """Pollutes `series` with `steps`, a list of `{"kind": <pollution name>, "params": {...}}`, in order.

    Same input and output types as `pollute`. `return_report=True` also returns `{"desired": {"steps": [...]},
    "actual": {"steps": [...], "affected": ..., "missing": ...}}`: the report of every step (as `pollute` gives it,
    with its `kind`), plus the points that differ from `series` after all steps and the missing points at the end.
    """
    from TSB_AD.quality import pollute

    if not isinstance(steps, (list, tuple)) or not steps:
        raise ValueError("steps must be a non-empty list of {'kind': ..., 'params': {...}}")
    for step in steps:
        if not isinstance(step, dict) or set(step) - {"kind", "params"} or step.get("kind") not in POLLUTION_TYPES:
            raise ValueError(f"invalid step {step!r}; expected {{'kind': one of {list(POLLUTION_TYPES)}, 'params': {{...}}}}")

    out, desired, actual = series, [], []
    for i, step in enumerate(steps):
        params = dict(step.get("params") or {})
        applicability = params.pop("applicability", None)
        out, report = pollute(out, step["kind"], labels=labels, applicability=applicability,
                              seed=seed + STEP_SEED_OFFSET * i, return_report=True, **params)
        desired.append({"kind": step["kind"], **report["desired"]})
        actual.append({"kind": step["kind"], **report["actual"]})
    if not return_report:
        return out
    before, after = _values(series), _values(out)
    changed = ~((before == after) | (np.isnan(before) & np.isnan(after)))
    return out, {"desired": {"steps": desired},
                 "actual": {"steps": actual, "affected": int(changed.sum()), "missing": int(np.isnan(after).sum())}}
