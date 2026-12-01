"""Load sim/params.yaml and expose plain values. Overrides are applied by dotted key."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml  # PyYAML: the config format is fixed by the study plan (params.yaml); already installed

PARAMS_PATH = Path(__file__).with_name("params.yaml")


def load_raw(path: Path = PARAMS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def values(raw: dict) -> dict:
    """Strip value/source wrappers: {'cell': {'R_ext_ohm': 1000, ...}, ...}."""
    return {sec: {k: v["value"] for k, v in entries.items()} for sec, entries in raw.items()}


def load(overrides: dict | None = None) -> dict:
    p = values(load_raw())
    for key, val in (overrides or {}).items():
        sec, name = key.split(".")
        if name not in p[sec]:
            raise KeyError(key)
        p[sec][name] = val
    return copy.deepcopy(p)
