"""Pinhole camera with radial distortion, plus solvers.

A full 3x4 camera (not just a floor homography) is required to lift the ball and bodies into 3D.
Solve chain: floor homography -> closed-form focal length + pose (principal point at the image centre,
square pixels) -> Levenberg-Marquardt over points (incl. non-coplanar wall/net points) and lines.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray            # k1, k2, p1, p2, k3 (we fit k1, optionally k2)
    rvec: np.ndarray
    tvec: np.ndarray
    width: int
    height: int
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ basics
    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(np.asarray(self.rvec, float).reshape(3))[0]

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ np.asarray(self.tvec, float).reshape(3)

    @property
    def f(self) -> float:
        return float(self.K[0, 0])

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return X @ self.R.T + np.asarray(self.tvec, float).reshape(1, 3)

    def project(self, X: np.ndarray) -> np.ndarray:
        """World (N,3) -> pixels (N,2). Points behind the camera get NaN."""
        Xc = self.to_cam(X)
        z = Xc[:, 2:3]
        with np.errstate(divide="ignore", invalid="ignore"):
            xn = Xc[:, :2] / z
        k1, k2 = float(self.dist[0]), float(self.dist[1])
        r2 = (xn ** 2).sum(1, keepdims=True)
        xd = xn * (1 + k1 * r2 + k2 * r2 * r2)
        uv = xd * np.array([self.K[0, 0], self.K[1, 1]]) + np.array([self.K[0, 2], self.K[1, 2]])
        uv[(z[:, 0] <= 1e-6)] = np.nan
        return uv

    def undistort_norm(self, uv: np.ndarray) -> np.ndarray:
        """Pixels -> normalized undistorted camera coords (N,2)."""
        uv = np.atleast_2d(np.asarray(uv, float)).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, np.asarray(self.dist, float)).reshape(-1, 2)

    def rays(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixels -> (origin (3,), unit directions (N,3)) in world."""
        xn = self.undistort_norm(uv)
        d_cam = np.concatenate([xn, np.ones((len(xn), 1))], 1)
        d = d_cam @ self.R  # R^T d for each row
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.center, d

    def pixel_to_plane(self, uv: np.ndarray, point=(0, 0, 0), normal=(0, 0, 1)) -> np.ndarray:
        o, d = self.rays(uv)
        n = np.asarray(normal, float)
        p0 = np.asarray(point, float)
        denom = d @ n
        with np.errstate(divide="ignore", invalid="ignore"):
            s = ((p0 - o) @ n) / denom
        X = o[None] + d * s[:, None]
        X[(s <= 0) | ~np.isfinite(s)] = np.nan
        return X

    def pixel_to_ground(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        return self.pixel_to_plane(uv, (0, 0, z), (0, 0, 1))[:, :2]

    def ground_jacobian(self, uv: np.ndarray, eps: float = 1.0) -> np.ndarray:
        """d(world xy)/d(pixel uv) at each pixel -> (N,2,2). Used for anisotropic measurement noise."""
        uv = np.atleast_2d(np.asarray(uv, float))
        J = np.zeros((len(uv), 2, 2))
        for k in range(2):
            du = np.zeros(2)
            du[k] = eps
            J[:, :, k] = (self.pixel_to_ground(uv + du) - self.pixel_to_ground(uv - du)) / (2 * eps)
        return J

    def pixels_per_metre(self, X: np.ndarray) -> np.ndarray:
        """Approx. image scale (px per metre) at world points, for size gating."""
        X = np.atleast_2d(X)
        a = self.project(X)
        b = self.project(X + np.array([0, 0, 1.0]))
        return np.linalg.norm(b - a, axis=1)

    # ------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return {"K": np.asarray(self.K).tolist(), "dist": np.asarray(self.dist).tolist(),
                "rvec": np.asarray(self.rvec).reshape(3).tolist(), "tvec": np.asarray(self.tvec).reshape(3).tolist(),
                "width": int(self.width), "height": int(self.height), "meta": self.meta,
                "center": self.center.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(np.array(d["K"], float), np.array(d["dist"], float), np.array(d["rvec"], float),
                   np.array(d["tvec"], float), int(d["width"]), int(d["height"]), d.get("meta", {}))

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Camera":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def scaled(self, s: float) -> "Camera":
        K = self.K.copy()
        K[:2] *= s
        return Camera(K, self.dist.copy(), self.rvec.copy(), self.tvec.copy(),
                      int(round(self.width * s)), int(round(self.height * s)), dict(self.meta))


# ======================================================================= solvers
def homography_to_camera(H: np.ndarray, width: int, height: int) -> Camera:
    """Closed-form focal length + pose from a floor homography (world xy -> pixels).

    Assumes square pixels, zero skew, principal point at the image centre, no distortion.
    Constraints: columns of K^-1 H are orthogonal and of equal norm (Zhang)."""
    cx, cy = width / 2.0, height / 2.0
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    Hc = np.linalg.inv(T) @ H
    a1, b1, c1 = Hc[:, 0]
    a2, b2, c2 = Hc[:, 1]
    A = np.array([[a1 * a2 + b1 * b2], [a1 ** 2 + b1 ** 2 - a2 ** 2 - b2 ** 2]])
    b = np.array([-c1 * c2, -(c1 ** 2 - c2 ** 2)])
    w = float(np.linalg.lstsq(A, b, rcond=None)[0][0])
    f = 1.0 / np.sqrt(w) if w > 0 else 1.2 * max(width, height)
    f = float(np.clip(f, 0.3 * max(width, height), 20 * max(width, height)))
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    M = np.linalg.inv(K) @ H
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    if t[2] < 0:
        r1, r2, t = -r1, -r2, -t
    R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    rvec = cv2.Rodrigues(R)[0].reshape(3)
    return Camera(K, np.zeros(5), rvec, t.reshape(3), width, height, {"method": "homography"})


def _line_poly(cam: Camera, a: np.ndarray, b: np.ndarray, n: int = 120) -> np.ndarray:
    pts = a[None] + (b - a)[None] * np.linspace(0, 1, n)[:, None]
    return cam.project(pts)


def _point_to_polyline(px: np.ndarray, poly: np.ndarray) -> np.ndarray:
    poly = poly[np.isfinite(poly).all(1)]
    if len(poly) < 2:
        return np.full(len(px), 50.0)
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L2 = (ab ** 2).sum(1) + 1e-9
    ap = px[:, None, :] - a[None]
    t = np.clip((ap * ab[None]).sum(2) / L2[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    return np.sqrt(((px[:, None, :] - proj) ** 2).sum(2)).min(1)


def solve_camera(points3d: np.ndarray, points2d: np.ndarray, width: int, height: int,
                 init: Camera | None = None, line_obs: list | None = None,
                 fit_k1: bool = True, fit_k2: bool = False, fit_pp: bool = False,
                 point_weights: np.ndarray | None = None) -> tuple[Camera, dict]:
    """Full camera from 3D<->2D points (+ optional line observations [(A3, B3, pixels(M,2)), ...]).

    Returns (camera, stats) with stats['rmse_px'] over the point correspondences."""
    P3 = np.asarray(points3d, float).reshape(-1, 3)
    P2 = np.asarray(points2d, float).reshape(-1, 2)
    wts = np.ones(len(P3)) if point_weights is None else np.asarray(point_weights, float)

    if init is None:
        floor = np.abs(P3[:, 2]) < 1e-6
        if floor.sum() >= 4:
            H, _ = cv2.findHomography(P3[floor, :2], P2[floor], 0)
            init = homography_to_camera(H, width, height)
        elif len(P3) >= 6:
            f0 = 1.2 * max(width, height)
            K0 = np.array([[f0, 0, width / 2], [0, f0, height / 2], [0, 0, 1.0]])
            ok, rv, tv = cv2.solvePnP(P3, P2, K0, None, flags=cv2.SOLVEPNP_SQPNP)
            init = Camera(K0, np.zeros(5), rv.reshape(3), tv.reshape(3), width, height, {"method": "pnp"})
        else:
            raise ValueError("need >=4 floor points or >=6 general points")
        # pose-only polish before releasing intrinsics (stabilises LM)
        ok, rv, tv = cv2.solvePnP(P3, P2, init.K, None, init.rvec.reshape(3, 1).copy(),
                                  init.tvec.reshape(3, 1).copy(), useExtrinsicGuess=True,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
        if ok:
            init.rvec, init.tvec = rv.reshape(3), tv.reshape(3)

    cx0, cy0 = init.K[0, 2], init.K[1, 2]
    x0 = [np.log(init.f), *init.rvec.reshape(3), *init.tvec.reshape(3)]
    names = ["logf", "r0", "r1", "r2", "t0", "t1", "t2"]
    if fit_k1:
        x0.append(float(init.dist[0])); names.append("k1")
    if fit_k2:
        x0.append(float(init.dist[1])); names.append("k2")
    if fit_pp:
        x0 += [cx0, cy0]; names += ["cx", "cy"]
    x0 = np.array(x0, float)

    def build(x) -> Camera:
        p = dict(zip(names, x))
        f = np.exp(p["logf"])
        cx, cy = p.get("cx", cx0), p.get("cy", cy0)
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        dist = np.zeros(5)
        dist[0] = p.get("k1", 0.0)
        dist[1] = p.get("k2", 0.0)
        return Camera(K, dist, np.array([p["r0"], p["r1"], p["r2"]]), np.array([p["t0"], p["t1"], p["t2"]]),
                      width, height, dict(init.meta))

    diag = np.hypot(width, height)

    def resid(x):
        cam = build(x)
        uv = cam.project(P3)
        r = ((uv - P2) * wts[:, None]).ravel()
        r = np.nan_to_num(r, nan=diag)
        parts = [r]
        if line_obs:
            for a, b, px in line_obs:
                if len(px) == 0:
                    continue
                parts.append(0.5 * _point_to_polyline(np.asarray(px, float), _line_poly(cam, a, b)))
        # weak priors keep distortion sane
        p = dict(zip(names, x))
        parts.append(np.array([p.get("k1", 0.0) * 20, p.get("k2", 0.0) * 20]))
        return np.concatenate(parts)

    res = least_squares(resid, x0, loss="huber", f_scale=2.0, max_nfev=400)
    cam = build(res.x)
    err = np.linalg.norm(cam.project(P3) - P2, axis=1)
    cam.meta.update({"method": cam.meta.get("method", "") + "+lm", "rmse_px": float(np.sqrt(np.nanmean(err ** 2))),
                     "n_points": int(len(P3)), "n_lines": int(len(line_obs or []))})
    stats = {"rmse_px": cam.meta["rmse_px"], "per_point_px": err.tolist(), "cost": float(res.cost),
             "camera_height_m": float(cam.center[2])}
    return cam, stats
