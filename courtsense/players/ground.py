"""World-space smoothing of player ground tracks with anisotropic, per-measurement noise.

R_k = J_k diag(sigma_px^2) J_k^T, where J_k = d(court xy)/d(pixel) at the measured foot pixel. On the far
side depth noise is ~10x the lateral noise; the Kalman filter + RTS smoother weights each
measurement accordingly. Speed/distance come from the smoothed track and are accumulated only above
a noise floor, which avoids the distance inflation of the naive per-frame method.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..camera import Camera

SIGMA_PX = {"ankles": 2.5, "ankle": 4.0, "bbox": 6.0}


def _kf_rts(t: np.ndarray, z: np.ndarray, R: np.ndarray, valid: np.ndarray, q: float = 6.0):
    """Constant-velocity KF + RTS smoother. t (N,), z (N,2), R (N,2,2), valid (N,) -> x (N,4), P (N,4,4)."""
    n = len(t)
    xs = np.zeros((n, 4))
    Ps = np.zeros((n, 4, 4))
    xp = np.zeros((n, 4))
    Pp = np.zeros((n, 4, 4))
    Fs = np.zeros((n, 4, 4))
    H = np.zeros((2, 4))
    H[0, 0] = H[1, 1] = 1
    first = int(np.argmax(valid))
    x = np.array([z[first, 0], z[first, 1], 0, 0.0])
    P = np.diag([R[first, 0, 0], R[first, 1, 1], 4.0, 4.0])
    for k in range(n):
        dt = t[k] - t[k - 1] if k > 0 else 0.0
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        x = F @ x
        P = F @ P @ F.T + q * G @ G.T
        Fs[k], xp[k], Pp[k] = F, x, P
        if valid[k]:
            S = H @ P @ H.T + R[k]
            K = P @ H.T @ np.linalg.inv(S)
            innov = z[k] - H @ x
            # robust: inflate R for outliers (bad ankle keypoints, partial occlusion)
            m2 = innov @ np.linalg.solve(S, innov)
            if m2 > 16:
                S = H @ P @ H.T + R[k] * (m2 / 16)
                K = P @ H.T @ np.linalg.inv(S)
            x = x + K @ innov
            P = (np.eye(4) - K @ H) @ P
        xs[k], Ps[k] = x, P
    for k in range(n - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pp[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp[k + 1])
        Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
    return xs, Ps


def smooth_tracks(tracks: pd.DataFrame, cam: Camera, fps: float, max_gap_s: float = 1.5,
                  min_speed: float = 0.3) -> pd.DataFrame:
    """tracks: detections with pid. Returns per (pid, frame) smoothed rows over each player's span:
    x, y, vx, vy, speed (m/s), dist (cumulative m), std_x, std_y, observed."""
    out = []
    for pid, g in tracks[tracks.pid != ""].groupby("pid"):
        g = g.sort_values("frame")
        f0, f1 = int(g.frame.min()), int(g.frame.max())
        frames = np.arange(f0, f1 + 1)
        t = frames / fps
        z = np.full((len(frames), 2), np.nan)
        R = np.tile(np.eye(2), (len(frames), 1, 1))
        valid = np.zeros(len(frames), bool)
        uv = g[["gu", "gv"]].to_numpy()
        J = cam.ground_jacobian(uv)
        for (_, r), Jk in zip(g.iterrows(), J):
            k = int(r.frame) - f0
            s = SIGMA_PX.get(r.gsrc, 5.0)
            Rk = Jk @ (np.eye(2) * s * s) @ Jk.T + np.eye(2) * 0.02 ** 2
            if not np.isfinite(Rk).all():
                continue
            z[k] = (r.gx, r.gy)
            R[k] = Rk
            valid[k] = True
        if valid.sum() < 2:
            continue
        xs, Ps = _kf_rts(t, np.nan_to_num(z), R, valid)
        # gap mask: frames further than max_gap from any observation are not reported
        obs_idx = np.flatnonzero(valid)
        o = frames[obs_idx]
        pos = np.searchsorted(o, frames)
        nearest = np.minimum(np.abs(frames - o[np.clip(pos - 1, 0, len(o) - 1)]),
                             np.abs(frames - o[np.clip(pos, 0, len(o) - 1)]))
        keep = nearest <= max_gap_s * fps
        speed = np.hypot(xs[:, 2], xs[:, 3])
        step = np.r_[0, np.hypot(np.diff(xs[:, 0]), np.diff(xs[:, 1]))]
        step[(speed < min_speed) | ~keep] = 0
        dist = np.cumsum(step)
        df = pd.DataFrame({"pid": pid, "frame": frames, "t": t, "x": xs[:, 0], "y": xs[:, 1],
                           "vx": xs[:, 2], "vy": xs[:, 3], "speed": speed, "dist": dist,
                           "std_x": np.sqrt(Ps[:, 0, 0]), "std_y": np.sqrt(Ps[:, 1, 1]), "observed": valid})
        out.append(df[keep])
    if not out:
        return pd.DataFrame(columns=["pid", "frame", "t", "x", "y", "vx", "vy", "speed", "dist", "std_x", "std_y",
                                     "observed"])
    return pd.concat(out, ignore_index=True)
