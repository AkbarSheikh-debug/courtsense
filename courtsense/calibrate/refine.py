"""Painted-line refinement: snap the projected court lines to white-line ridges in the image, then re-solve
the camera with point + line residuals. Lines must be straight after undistortion -> also fits k1."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import Camera, solve_camera
from ..court import PadelCourt

PAINTED = ("service_near", "service_far", "centre")


def ridge_response(img: np.ndarray) -> np.ndarray:
    """White thin-line response: morphological top-hat on luminance, light blur."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k).astype(np.float32)
    return cv2.GaussianBlur(th, (3, 3), 0)


def line_pixels(resp: np.ndarray, cam: Camera, a: np.ndarray, b: np.ndarray, search: float = 10.0,
                n: int = 80, min_resp: float = 12.0, occl: np.ndarray | None = None) -> np.ndarray:
    pts = a[None] + (b - a)[None] * np.linspace(0.04, 0.96, n)[:, None]
    uv = cam.project(pts)
    h, w = resp.shape
    ok = np.isfinite(uv).all(1) & (uv[:, 0] > 2) & (uv[:, 0] < w - 3) & (uv[:, 1] > 2) & (uv[:, 1] < h - 3)
    uv = uv[ok]
    if len(uv) < 4:
        return np.zeros((0, 2))
    tang = np.gradient(uv, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)
    offs = np.arange(-search, search + 0.5, 0.5)
    samp = uv[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    mx = samp[..., 0].astype(np.float32)
    my = samp[..., 1].astype(np.float32)
    prof = cv2.remap(resp, mx, my, cv2.INTER_LINEAR, borderValue=0)
    best = prof.argmax(1)
    peak = prof[np.arange(len(prof)), best]
    med = np.median(prof, 1)
    good = (peak > min_resp) & (peak > 2.0 * med + 4) & (best > 1) & (best < len(offs) - 2)
    out = samp[np.arange(len(samp)), best][good]
    if occl is not None and len(out):
        keep = occl[out[:, 1].astype(int).clip(0, h - 1), out[:, 0].astype(int).clip(0, w - 1)] == 0
        out = out[keep]
    return out


def refine_with_lines(frames: list[np.ndarray], cam: Camera, court: PadelCourt, P3: np.ndarray, P2: np.ndarray,
                      wts: np.ndarray, iters: int = 3) -> tuple[Camera | None, dict]:
    # a median frame removes moving players from the lines
    stack = np.stack(frames[: min(15, len(frames))]).astype(np.float32)
    med = np.median(stack, 0).astype(np.uint8)
    resp = ridge_response(med)
    best_cam, stats = cam, {}
    for it, search in enumerate((14.0, 8.0, 5.0)[:iters]):
        obs = []
        for name in PAINTED:
            a, b = court.lines[name]
            px = line_pixels(resp, best_cam, a, b, search)
            if len(px) >= 8:
                obs.append((a, b, px))
        if len(obs) < 2:
            break
        new_cam, st = solve_camera(P3, P2, cam.width, cam.height, init=best_cam, line_obs=obs,
                                   fit_k1=True, point_weights=wts)
        from ..camera import _line_poly, _point_to_polyline
        lres = np.concatenate([_point_to_polyline(px, _line_poly(new_cam, a, b)) for a, b, px in obs])
        if st["rmse_px"] > 3 * max(1.0, cam.meta.get("rmse_px", 1.0)) + 4:
            break  # line snapping went wrong; keep the point solution
        best_cam = new_cam
        stats = {"rmse_px": st["rmse_px"], "line_rmse_px": float(np.sqrt(np.mean(lres ** 2))),
                 "n_line_px": int(sum(len(o[2]) for o in obs))}
    if not stats:
        return None, {}
    best_cam.meta["method"] = best_cam.meta.get("method", "") + "+lines"
    return best_cam, stats
