"""Web bundle: match.json (summary, events, shots, rallies, analytics, court, camera) + chunks/<k>.json with
per-frame overlay + 3D data for 30-second windows (loaded on demand by the player)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..camera import Camera
from ..court import PadelCourt
from ..io.artifacts import Artifacts

CHUNK = 900


def _r(v, n=2):
    return None if v is None or not np.isfinite(v) else round(float(v), n)


def build_bundle(art: Artifacts, court: PadelCourt, cam: Camera, fps: float):
    meta = art.meta
    pt, sm = art.read_df("players_tracks"), art.read_df("players_smooth")
    b2, b3 = art.read_df("ball2d"), art.read_df("ball3d")
    from ..ball3d.fit import physics_fill
    b2 = physics_fill(b2, b3, cam)
    pose = art.read_df("pose3d")
    masks = art.read_df("players_masks") if art.path("players_masks.parquet").exists() else pd.DataFrame()
    ev, shots = art.read_df("events"), art.read_df("shots")
    keep_ev = ["frame", "type", "conf", "player", "x", "y", "z", "frame_sub", "speed_in", "speed_out", "u", "v",
               "resolved_by_fit"]
    evj = [] if ev.empty else ev[[c for c in keep_ev if c in ev]].replace({np.nan: None}).to_dict("records")
    shj = [] if shots.empty else shots[[c for c in shots.columns if not c.startswith("f_")]].replace({np.nan: None}).to_dict("records")
    match = {
        "meta": meta, "fps": fps, "camera": cam.to_dict(), "calibration": art.read_json("calibration", {}),
        "court": {**court.to_json(), "wireframe": [[a.tolist(), b.tolist()] for a, b in court.wireframe()]},
        "events": evj, "shots": shj, "rallies": art.read_json("rallies", []), "score": art.read_json("score", []),
        "analytics": art.read_json("analytics", {}), "chunk": CHUNK,
        "stages": art.manifest.get("stages", {}),
        "players": sorted(sm.pid.unique().tolist()) if len(sm) else [],
    }
    art.write_json("match", match)
    chunks_dir = art.path("chunks")
    chunks_dir.mkdir(exist_ok=True)
    f0, f1 = int(meta.get("start_frame", 0)), int(meta.get("end_frame", 0))
    pt_by = {f: g for f, g in pt[pt.pid != ""].groupby("frame")} if len(pt) else {}
    sm_by = {f: g for f, g in sm.groupby("frame")} if len(sm) else {}
    pose_by = {f: g for f, g in pose.groupby("frame")} if len(pose) else {}
    mask_by = {f: g for f, g in masks.groupby("frame")} if len(masks) else {}
    b2i = b2.set_index("frame") if len(b2) else None
    b3i = b3.set_index("frame") if len(b3) else None
    for c0 in range((f0 // CHUNK) * CHUNK, f1, CHUNK):
        frames = {}
        for f in range(max(c0, f0), min(c0 + CHUNK, f1)):
            d = {}
            g = pt_by.get(f)
            if g is not None:
                d["p"] = {r.pid: [int(r.x1), int(r.y1), int(r.x2), int(r.y2),
                                  [int(v) if i % 3 != 2 else round(float(v), 1) for i, v in enumerate(r.kps)]]
                          for _, r in g.iterrows()}
            g = sm_by.get(f)
            if g is not None:
                d["w"] = {r.pid: [_r(r.x), _r(r.y), _r(r.speed * 3.6, 1), _r(r.dist, 1)] for _, r in g.iterrows()}
            if b2i is not None and f in b2i.index and b2i.at[f, "state"] != "none":
                d["b"] = [_r(b2i.at[f, "u"], 1), _r(b2i.at[f, "v"], 1), b2i.at[f, "state"][0]]
            if b3i is not None and f in b3i.index and np.isfinite(b3i.at[f, "z"]):
                d["b3"] = [_r(b3i.at[f, "x"]), _r(b3i.at[f, "y"]), _r(b3i.at[f, "z"]), _r(b3i.at[f, "std_z"]),
                           _r(b3i.at[f, "speed"] * 3.6, 1)]
            g = mask_by.get(f)
            if g is not None:
                d["m"] = {r.pid: [int(v) for v in r.poly] for r in g.itertuples()}
            g = pose_by.get(f)
            if g is not None:
                d["j"] = {r.pid: [None if not np.isfinite(v) else round(float(v), 2) for v in r.joints] for _, r in g.iterrows()}
            if d:
                frames[str(f)] = d
        art.write_json(f"chunks/{c0 // CHUNK}", frames)
