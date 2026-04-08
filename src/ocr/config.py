"""Configuration loader with project-root-relative path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


_CONFIG: dict[str, Any] | None = None


def _resolve_project_root() -> Path:
    """Walk up from this file until config.yaml is found."""
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        if (parent / "config.yaml").exists():
            return parent
    raise FileNotFoundError("config.yaml not found in any parent directory")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and return the merged configuration dict.

    If *path* is None, the module-level singleton is returned (cached on
    first call).  Relative paths in the config are resolved against the
    project root so that the config can be loaded from anywhere.
    """
    global _CONFIG
    if _CONFIG is not None and path is None:
        return _CONFIG

    cfg_path = Path(path) if path else _resolve_project_root() / "config.yaml"
    with open(cfg_path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    project_root = cfg_path.parent.resolve()
    _resolve_paths(raw, project_root)

    if path is None:
        _CONFIG = raw
    return raw


def _resolve_paths(obj: Any, root: Path) -> None:
    """Recursively resolve relative paths in a dict against *root*."""
    if not isinstance(obj, dict):
        return
    for key, val in list(obj.items()):
        if isinstance(val, dict):
            _resolve_paths(val, root)
        elif isinstance(val, str) and (key.endswith("_dir") or key.endswith("_path")):
            p = Path(val)
            if not p.is_absolute():
                obj[key] = str(root / p)


# ---------------------------------------------------------------------------
# Convenience accessors
# ---------------------------------------------------------------------------

def renderer_cfg() -> dict[str, Any]:
    return load_config()["renderer"]


def dataset_cfg() -> dict[str, Any]:
    return load_config()["dataset"]


def augmentation_cfg() -> dict[str, Any]:
    return load_config()["augmentation"]
