"""Config loading (YAML -> plain dict with defaults from configs/paper.yaml)."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "paper.yaml"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None) -> dict:
    with open(DEFAULT_CONFIG) as f:
        base = yaml.safe_load(f)
    if path is None or Path(path).resolve() == DEFAULT_CONFIG:
        return base
    with open(path) as f:
        return _merge(base, yaml.safe_load(f))
