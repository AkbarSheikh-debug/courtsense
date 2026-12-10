"""3D player skeletons in court coordinates.

Backend 'lift' (built in, no extra service): each 2D joint's viewing ray is intersected with the vertical
plane through the player's smoothed ground position, facing the camera ("billboard" lift). Exact for
the ground point and body height; depth offsets of limbs (racket arm reaching forward) are lost.
Good enough for the 3D replay, contact height and wrist-above-head cues.

Backend 'sam3d' (your Fast SAM 3D Body gRPC service, services/sam3d): full 3D body from boxes+masks;
the camera-space joints are world-anchored with the calibrated rotation and the smoothed ground point
(see sam3d_client.anchor_to_court).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..camera import Camera


def lift_billboard(ptracks: pd.DataFrame, smooth: pd.DataFrame, cam: Camera, min_conf: float = 0.3) -> pd.DataFrame:
    if ptracks.empty or smooth.empty:
        return pd.DataFrame(columns=["pid", "frame", "joints"])
    sm = smooth.set_index(["pid", "frame"])[["x", "y"]]
    rows = []
    C = cam.center
    for pid, g in ptracks[ptracks.pid != ""].groupby("pid"):
        g = g.sort_values("frame")
        J = np.full((len(g), 17, 3), np.nan)
        for k, (_, r) in enumerate(g.iterrows()):
            key = (pid, int(r.frame))
            if key not in sm.index:
                continue
            gx, gy = sm.loc[key]
            kps = np.asarray(r.kps, float).reshape(17, 3)
            good = kps[:, 2] >= min_conf
            if good.sum() < 5:
                continue
            n = np.array([C[0] - gx, C[1] - gy, 0.0])
            n /= np.linalg.norm(n) + 1e-9
            P = cam.pixel_to_plane(kps[good, :2], (gx, gy, 0.0), n)
            # clamp to a plausible body volume around the ground point
            P[:, 2] = np.clip(P[:, 2], 0.0, 2.9)
            J[k, good] = P
        # temporal smoothing per joint where enough samples
        if len(g) >= 7:
            for j in range(17):
                for d in range(3):
                    col = J[:, j, d]
                    m = np.isfinite(col)
                    if m.sum() >= 7:
                        idx = np.flatnonzero(m)
                        filled = np.interp(np.arange(len(col)), idx, col[idx])
                        sm_ = savgol_filter(filled, 7, 2)
                        col[m] = sm_[m]
        for (_, r), jj in zip(g.iterrows(), J):
            if np.isfinite(jj).any():
                rows.append({"pid": pid, "frame": int(r.frame), "joints": np.round(jj, 3).reshape(-1).tolist()})
    return pd.DataFrame(rows)
