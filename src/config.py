"""Config loading: YAML file + optional dotted CLI overrides, resolved to a plain dict.

Usage:
    from src.config import load_config
    cfg = load_config("configs/haf_arab.yaml", overrides=["train.lr=1e-4", "data.window_seconds=4"])
"""
from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any, Iterable

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _coerce(value: str) -> Any:
    """Turn a CLI string into a python scalar (int/float/bool/None/list) when possible."""
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _apply_override(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    # Resolve `_base_` inheritance (single level, relative to this file).
    base_name = cfg.pop("_base_", None)
    if base_name:
        base_cfg = load_config(path.parent / base_name)
        cfg = _deep_merge(base_cfg, cfg)

    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got: {ov!r}")
        key, raw = ov.split("=", 1)
        _apply_override(cfg, key.strip(), _coerce(raw.strip()))

    cfg["_config_path"] = str(path)
    return cfg


def dump_config(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return yaml.safe_dump(clean, sort_keys=False, allow_unicode=True)
