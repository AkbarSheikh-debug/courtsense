"""Configuration loading: court/rules (configs/padel.yaml) + pipeline settings (configs/pipeline.yaml)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
MODELS_DIR = ROOT / "models"


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


class Config(dict):
    """dict with attribute access and dotted get: cfg.get_path('ball.detector.backend')."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        cur: Any = self
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return default
            cur = cur[part]
        return cur


def load_config(sport: str = "padel", overrides: dict | None = None, pipeline_file: str | Path | None = None) -> Config:
    court = yaml.safe_load(open(CONFIG_DIR / f"{sport}.yaml", encoding="utf-8"))
    pipe = yaml.safe_load(open(pipeline_file or CONFIG_DIR / "pipeline.yaml", encoding="utf-8"))
    cfg = copy.deepcopy(court)
    cfg["pipeline"] = pipe
    _deep_update(cfg, overrides or {})
    return Config(cfg)


def resolve_model_path(p: str | None) -> Path | None:
    """Resolve 'models/x.pt' / absolute paths; None if missing."""
    if not p:
        return None
    q = Path(p)
    if not q.is_absolute():
        q = ROOT / q
    return q if q.exists() else None
