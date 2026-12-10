"""Forehand / backhand from the hitter's 2D pose over the swing.

One broadcast view only shows the swing as 2D keypoints, but the side is visible in how the racket arm moves around the
body: on a forehand the racket wrist stays on the player's own racket side through the backswing and contact, on a
backhand it crosses the body and the other hand goes with it. A single frame at contact gets ~73 %; the sequence over
the swing (SIDE_WIN frames around contact) is what the side model reads.

The same function turns keypoints into features in training (training/build_stroke_side.py, around labelled strokes)
and in the pipeline (around detected hits), so the model sees identical inputs in both.
"""
from __future__ import annotations

import numpy as np

SIDE_WIN = (-15, 5)  # frames relative to contact, inclusive
T = SIDE_WIN[1] - SIDE_WIN[0] + 1
# COCO: 5/6 shoulders, 7/8 elbows, 9/10 wrists, 11/12 hips
JOINTS = (7, 8, 9, 10, 11, 12)
N_SEQ = 2 * len(JOINTS) + 2 + 1  # joint x/y, ball x/y, visibility
SUMMARY = ["rw_pre", "rw_contact", "lw_early", "lw_contact", "re_pre", "ball_pre", "rw_min", "rw_max", "rw_y_pre",
           "cover"]


def _norm_frame(k: np.ndarray, ball, mir: float):
    """One frame -> joint coords relative to the shoulder centre in shoulder widths, x mirrored so + = racket side."""
    if k is None or k[5, 2] < 0.3 or k[6, 2] < 0.3:
        return None
    cx, cy = (k[5, 0] + k[6, 0]) / 2, (k[5, 1] + k[6, 1]) / 2
    sw = max(abs(k[5, 0] - k[6, 0]), 0.25 * abs(((k[11, 1] + k[12, 1]) / 2) - cy), 4.0)
    out = np.full(N_SEQ, np.nan, np.float32)
    for j, ji in enumerate(JOINTS):
        if k[ji, 2] >= 0.3:
            out[2 * j] = np.clip((k[ji, 0] - cx) / sw * mir, -6, 6)
            out[2 * j + 1] = np.clip((k[ji, 1] - cy) / sw, -6, 6)
    if ball is not None and np.isfinite(ball[0]):
        out[-3] = np.clip((ball[0] - cx) / sw * mir, -8, 8)
        out[-2] = np.clip((ball[1] - cy) / sw, -8, 8)
    out[-1] = 1.0
    return out


def side_inputs(kps: dict[int, np.ndarray], ball: dict[int, tuple], near_half: bool, handed: str = "right"):
    """kps / ball: {offset from contact: (17,3) keypoints / (u, v)} in image pixels.
    near_half: the player faces away from the camera (their right is image right).
    Returns (sequence (T, N_SEQ) with NaN for missing, summary dict). Left-handers are mirrored, and the joints are
    swapped so 'right' always means the racket arm."""
    mir = (1.0 if near_half else -1.0) * (1.0 if handed == "right" else -1.0)
    seq = np.full((T, N_SEQ), np.nan, np.float32)
    seq[:, -1] = 0.0
    for i, o in enumerate(range(SIDE_WIN[0], SIDE_WIN[1] + 1)):
        k = kps.get(o)
        if k is not None and handed != "right":
            k = k[[0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
        r = _norm_frame(k, ball.get(o), mir)
        if r is not None:
            seq[i] = r
    o0 = -SIDE_WIN[0]
    rw, lw, re, bx, rwy = seq[:, 6], seq[:, 4], seq[:, 2], seq[:, -3], seq[:, 7]

    def m(a, lo, hi):
        v = a[o0 + lo:o0 + hi + 1]
        return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan

    with np.errstate(all="ignore"):
        summ = {"rw_pre": m(rw, -6, 0), "rw_contact": m(rw, -1, 1), "lw_early": m(lw, -15, -9),
                "lw_contact": m(lw, -3, 0), "re_pre": m(re, -6, 0), "ball_pre": m(bx, -6, 0),
                "rw_min": float(np.nanmin(rw)) if np.isfinite(rw).any() else np.nan,
                "rw_max": float(np.nanmax(rw)) if np.isfinite(rw).any() else np.nan,
                "rw_y_pre": m(rwy, -6, 0), "cover": float(seq[:, -1].mean())}
    return seq, summ


class SideModel:
    """P(forehand) from side_inputs (models/side.pt, training/train_side.py)."""

    def __init__(self, path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.kind = ck["kind"]
        self.mu, self.sd = np.array(ck["mu"], np.float32), np.array(ck["sd"], np.float32)
        self.net = build_side_net(self.kind)
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.torch = torch

    def __call__(self, seq: np.ndarray, summ: dict) -> float:
        x = side_vector(self.kind, seq, summ, self.mu, self.sd)
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.net(self.torch.tensor(x[None]))).item())


def side_raw(kind: str, seq: np.ndarray, summ: dict) -> np.ndarray:
    """Model input values before standardising ('summary' = SUMMARY features; 'seq' = flattened sequence + summary)."""
    v = np.array([summ.get(k, np.nan) for k in SUMMARY], np.float32)
    if kind == "seq":
        v = np.concatenate([seq.reshape(-1), v])
    return v


def side_vector(kind: str, seq: np.ndarray, summ: dict, mu=None, sd=None) -> np.ndarray:
    """Standardised values with NaN -> 0, plus a missing flag per value."""
    v = side_raw(kind, seq, summ)
    if mu is not None:
        v = (v - mu) / sd
    miss = ~np.isfinite(v)
    return np.concatenate([np.where(miss, 0, v), miss.astype(np.float32)]).astype(np.float32)


def side_dim(kind: str) -> int:
    n = len(SUMMARY) + (T * N_SEQ if kind == "seq" else 0)
    return 2 * n


def build_side_net(kind: str):
    import torch.nn as nn
    n = side_dim(kind)
    h = 32 if kind == "seq" else 16
    return nn.Sequential(nn.Linear(n, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, 1), nn.Flatten(0))
