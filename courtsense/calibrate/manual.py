"""Calibration from clicked points: court.json = {"points": {keypoint_name: [u, v]}, "width": W, "height": H}.

Written by the web calibration page (or by hand). Any subset of PadelCourt.keypoints works as long as
there are >= 4 floor points (or >= 6 points in general). Height points (net posts, glass tops) make
the focal length and ball height far better constrained.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..camera import Camera, solve_camera
from ..court import PadelCourt


def calibrate_from_points(points: dict[str, list], width: int, height: int, court: PadelCourt) -> tuple[Camera, dict]:
    names = [n for n in points if n in court.keypoints and points[n] is not None]
    unknown = [n for n in points if n not in court.keypoints]
    if len(names) < 4:
        raise ValueError(f"need at least 4 known keypoints, got {len(names)}")
    P3 = np.array([court.keypoints[n] for n in names])
    P2 = np.array([points[n] for n in names], float)
    n_floor = int((P3[:, 2] == 0).sum())
    cam, st = solve_camera(P3, P2, width, height, fit_k1=len(names) >= 8, fit_k2=False)
    cam.meta.update({"source": "manual", "points": names})
    st.update({"names": names, "unknown_names": unknown, "n_floor": n_floor, "n_height": len(names) - n_floor})
    return cam, st


def load_court_json(path: str | Path, court: PadelCourt) -> tuple[Camera, dict]:
    d = json.loads(Path(path).read_text())
    return calibrate_from_points(d["points"], int(d["width"]), int(d["height"]), court)
