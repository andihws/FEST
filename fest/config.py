"""YAML config loading: defaults, `base:` chains, CLI overrides."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from fest.constants import CONFIG_DIR, REPO_DIR

DEFAULTS = CONFIG_DIR / "defaults.yaml"
PATH_KEYS = (
    "dataset_pth", "subformula_dir", "candidates_pth", "experiment_root",
    "frag_db_path", "checkpoint_pth",
)


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    return data


def _chain(path: Path, seen: tuple = ()) -> dict:
    """Merge `base:` parents first, then this file."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config base cycle at {path}")
    data = _read(path)
    base = data.pop("base", None)
    merged = {}
    if base:
        merged.update(_chain((path.parent / base), seen + (path,)))
    merged.update(data)
    return merged


def parse_override(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise ValueError(f"override must be key=value, got {text!r}")
    key, value = text.split("=", 1)
    return key.strip(), yaml.safe_load(value)


def load_config(path: str | Path | None, overrides: list[str] | None = None) -> dict:
    """Defaults < config chain < overrides; unknown keys are errors."""
    params = _read(DEFAULTS)
    if path:
        user = _chain(Path(path))
        unknown = sorted(set(user) - set(params))
        if unknown:
            raise KeyError(f"Unknown config keys (typo?): {unknown}")
        params.update(user)
    for text in overrides or []:
        key, value = parse_override(text)
        if key not in params:
            raise KeyError(f"Unknown override key: {key}")
        params[key] = value
    for key in PATH_KEYS:
        val = params.get(key)
        if isinstance(val, str) and val:
            p = Path(val).expanduser()
            params[key] = str(p if p.is_absolute() else (REPO_DIR / p).resolve())
    return params


def experiment_dir(params: dict) -> Path:
    return Path(params["experiment_root"]) / params["run_name"]
