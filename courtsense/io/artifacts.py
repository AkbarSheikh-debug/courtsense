"""Per-match artifact store: artifacts/<match>/<stage>.{parquet,json,npz} + manifest with input hashes.

Each stage records a hash of (its config section, model files, upstream stage hashes); a stage is
re-run only when that hash changes -> resumable and cache-friendly, like the orchestrator services.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def _clean(o):
    """Replace NaN/inf floats by None recursively (valid JSON for the browser)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def dumps(o) -> str:
    return json.dumps(_clean(json.loads(json.dumps(o, default=_json_default))), separators=(",", ":"))


def file_hash(p: str | Path | None) -> str:
    if not p or not Path(p).exists():
        return "none"
    st = Path(p).stat()
    return f"{st.st_size}-{int(st.st_mtime)}"


class Artifacts:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text()) if self.manifest_path.exists() else {"stages": {}}

    # ---------------------------------------------------------- manifest
    def stage_hash(self, stage: str, inputs: Any) -> str:
        return hashlib.sha1(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def is_fresh(self, stage: str, h: str) -> bool:
        return self.manifest["stages"].get(stage, {}).get("hash") == h

    def mark(self, stage: str, h: str, info: dict | None = None):
        self.manifest["stages"][stage] = {"hash": h, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {})}
        self.save_manifest()

    def save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2, default=_json_default))

    def set_meta(self, **kw):
        self.manifest.setdefault("meta", {}).update(kw)
        self.save_manifest()

    @property
    def meta(self) -> dict:
        return self.manifest.get("meta", {})

    # ---------------------------------------------------------- io
    def path(self, name: str) -> Path:
        return self.root / name

    def exists(self, name: str) -> bool:
        return (self.root / name).exists()

    def write_df(self, name: str, df: pd.DataFrame):
        df.to_parquet(self.root / f"{name}.parquet", index=False)

    def read_df(self, name: str) -> pd.DataFrame:
        p = self.root / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    def write_json(self, name: str, obj: Any):
        (self.root / f"{name}.json").write_text(dumps(obj))

    def read_json(self, name: str, default=None):
        p = self.root / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else default

    def write_npz(self, name: str, **arrays):
        np.savez_compressed(self.root / f"{name}.npz", **arrays)

    def read_npz(self, name: str) -> dict:
        p = self.root / f"{name}.npz"
        if not p.exists():
            return {}
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
