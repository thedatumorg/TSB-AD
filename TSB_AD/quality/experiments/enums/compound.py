"""The compound experiments: two pollutions applied one after the other (`TSB_AD.quality.pollute_steps`), added to
the run by `settings()`.

Three pairs, each a 2x2 grid of a low and a high setting of each step:

    NM  white_noise -> point_missing (MCAR)       a noisy sensor that also loses readings
    SM  spikes      -> point_missing (MCAR)       outliers and missing readings in the same series
    OM  delayed batches -> gilbert_elliott        an unstable network: late packets and bursty loss

Sensor errors come first, then the transmission errors; the missing points are then imputed as for the single
pollutions (every imputer of IMPUTATIONS). Every step is also a single setting of the experiments (`compound_settings`
warns otherwise), so the effect of each step alone is stored too, and the interaction of a pair is
Delta(A+B) - Delta(A) - Delta(B). The first step uses the run's seed, so it is the same pollution as the single run;
the second one uses another seed (`pollute_steps`).

A result row of a compound run has `pollution = "compound"`, `params = {"steps": [...]}` and
`applicability = "per_step"` (each step keeps its own `applicability` in its params). The id (NM1, ...) is not
stored: `config_id(pollution, params)` finds it. Numbers in the steps are ints or non-whole floats, so the run key
is the same before and after the database (store.py normalizes only top-level params).
"""

from __future__ import annotations

import json

from TSB_AD.quality.experiments.enums.ordering import ordering_config

COMPOUND = "compound"  # the `pollution` of a compound run
APPLICABILITY = "per_step"  # its `applicability` column


def _step(kind, **params):
    return {"kind": kind, "params": params}


def _config(id_, pair, cell, first, second):
    return {"id": id_, "pair": pair, "cell": cell, "steps": [first, second], "enabled": True}


_LEVELS = ("low", "high")
NOISE = [_step("white_noise", snr_db=20, applicability="global"), _step("white_noise", snr_db=0, applicability="global")]
SPIKES = [_step("spikes", multiplier=5, fraction=0.01, applicability="normal_only"),
          _step("spikes", multiplier=5, fraction=0.2, applicability="normal_only")]
MISSING = [_step("point_missing", fraction=0.05, mechanism="MCAR"), _step("point_missing", fraction=0.2, mechanism="MCAR")]
DELAYS = [_step(ordering_config(i)["pollution"], **ordering_config(i)["params"]) for i in ("B1", "B3")]
LOSS = [_step("gilbert_elliott", a=0.01, b=0.5), _step("gilbert_elliott", a=0.1, b=0.25)]  # ~2% and ~29% lost


def _pair(name, firsts, seconds):
    return [_config(f"{name}{2 * i + j + 1}", name, (_LEVELS[i], _LEVELS[j]), first, second)
            for i, first in enumerate(firsts) for j, second in enumerate(seconds)]


COMPOUND_CONFIGS: list[dict] = [*_pair("NM", NOISE, MISSING), *_pair("SM", SPIKES, MISSING), *_pair("OM", DELAYS, LOSS)]


def steps_key(params) -> str:
    """The steps of a result row's params (a dict or its JSON text) as sorted JSON."""
    if isinstance(params, str):
        params = json.loads(params)
    return json.dumps(params.get("steps"), sort_keys=True)


def _whole_floats(value) -> list:
    if isinstance(value, dict):
        return [w for v in value.values() for w in _whole_floats(v)]
    if isinstance(value, (list, tuple)):
        return [w for v in value for w in _whole_floats(v)]
    return [value] if isinstance(value, float) and value.is_integer() else []


def _check(configs) -> dict[str, dict]:
    """{steps_key: config}; raises on a duplicate id or steps, an invalid step or a whole float in the steps."""
    from TSB_AD.quality import _check_params
    from TSB_AD.quality.enums import POLLUTION_TYPES, Applicability

    by_key, ids = {}, set()
    for config in configs:
        if config["id"] in ids:
            raise ValueError(f"duplicate compound config id {config['id']!r}")
        ids.add(config["id"])
        for step in config["steps"]:
            if step["kind"] not in POLLUTION_TYPES:
                raise ValueError(f"{config['id']}: unknown pollution {step['kind']!r}")
            params = dict(step["params"])
            applicability = params.pop("applicability", None)
            if applicability is not None:
                Applicability(applicability)
            _check_params(step["kind"], params)
        if _whole_floats(config["steps"]):
            raise ValueError(f"{config['id']}: write whole numbers as ints in the steps (the run key needs it)")
        key = steps_key({"steps": config["steps"]})
        if key in by_key:
            raise ValueError(f"compound configs {by_key[key]['id']} and {config['id']} have the same steps")
        by_key[key] = config
    return by_key


_BY_KEY = _check(COMPOUND_CONFIGS)


def config_id(pollution: str, params) -> str | None:
    """The COMPOUND_CONFIGS id of a result row's (pollution, params), or None."""
    config = _BY_KEY.get(steps_key(params)) if pollution == COMPOUND else None
    return config and config["id"]


def compound_config(id_: str) -> dict:
    """The configuration with this id."""
    for config in COMPOUND_CONFIGS:
        if config["id"] == id_:
            return config
    raise KeyError(f"no compound config {id_!r}")


def compound_settings() -> list[list[dict]]:
    """The steps of every enabled configuration, in order (`settings()["compound"]`). Warns about a step that is not
    a single setting of the experiments (`missing_singles`): its effect alone would not be measured."""
    import warnings

    from TSB_AD.quality import POLLUTION_TYPES
    from TSB_AD.quality.experiments.enums.ordering import ordering_pollutions
    from TSB_AD.quality.experiments.settings import CORRUPTION_SETTINGS, sweep

    singles = {**{kind: sweep(CORRUPTION_SETTINGS[type_]) for kind, type_ in POLLUTION_TYPES.items()
                  if type_ in CORRUPTION_SETTINGS}, **ordering_pollutions()}  # settings()["pollutions"]
    missing = missing_singles(singles)
    if missing:
        warnings.warn(f"compound steps that are not single settings (their effect alone is not measured): {missing}")
    return [json.loads(json.dumps(config["steps"])) for config in COMPOUND_CONFIGS if config["enabled"]]


def missing_singles(pollutions: dict) -> list[dict]:
    """The steps of the enabled configurations that are not a single setting of `pollutions` (`{type: [params,
    ...]}`, as `settings()["pollutions"]`). A missing `applicability` is the type's default on both sides."""
    from TSB_AD.quality.enums import APPLICABILITY, POLLUTION_TYPES

    def norm(kind, params):
        params = {**params, "applicability": str(params.get("applicability") or APPLICABILITY[POLLUTION_TYPES[kind]])}
        return json.dumps([kind, {k: int(v) if isinstance(v, float) and v.is_integer() else v
                                  for k, v in params.items()}], sort_keys=True, default=str)

    singles = {norm(kind, params) for kind, grid in pollutions.items() for params in grid}
    return [step for config in COMPOUND_CONFIGS if config["enabled"] for step in config["steps"]
            if norm(step["kind"], step["params"]) not in singles]
