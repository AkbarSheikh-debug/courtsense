"""Automatic court calibration.

1. Roboflow court model segments the 4 service boxes + 2 back zones on several frames.
2. Each mask -> sub-pixel quadrilateral (side lines fitted to the contour, corners = line intersections).
3. Quads are assigned to world boxes by their image layout (robust to the model's class names).
4. Per world point: median over frames (players occlude lines differently in each frame).
5. Homography (RANSAC) -> closed-form camera -> LM, then painted-line refinement (refine.py).
Optional non-coplanar constraint: net box from the object model gives the post tops (0.92 m).
"""
from __future__ import annotations

import logging
from collections import defaultdict

import cv2
import numpy as np

from ..camera import Camera, solve_camera
from ..court import PadelCourt

log = logging.getLogger(__name__)


def _fit_quad(mask: np.ndarray) -> np.ndarray | None:
    """Binary mask -> 4 corners ordered [bottom-left, bottom-right, top-right, top-left] (image), sub-pixel."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 200:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    approx = None
    for eps in np.linspace(0.01, 0.12, 24):
        a = cv2.approxPolyDP(hull, eps * peri, True)
        if len(a) == 4:
            approx = a.reshape(4, 2).astype(np.float64)
            break
    if approx is None:
        return None
    # refine each side: fit a line to contour points close to the side, intersect neighbours
    pts = c.reshape(-1, 2).astype(np.float64)
    lines = []
    for i in range(4):
        a, b = approx[i], approx[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        if L < 5:
            return None
        n = np.array([-ab[1], ab[0]]) / L
        t = ((pts - a) @ ab) / (L * L)
        d = np.abs((pts - a) @ n)
        sel = pts[(t > 0.1) & (t < 0.9) & (d < max(3.0, 0.02 * L))]
        if len(sel) < 5:
            lines.append((a, ab / L))
            continue
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], float), np.array([vx, vy], float)))
    corners = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[i - 1], lines[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            corners.append(approx[i])
            continue
        s = np.linalg.solve(A, p2 - p1)
        corners.append(p1 + s[0] * d1)
    q = np.array(corners)
    # order: bottom two (largest y) first, left->right; then top right->left
    idx = np.argsort(q[:, 1])
    top, bot = q[idx[:2]], q[idx[2:]]
    bot = bot[np.argsort(bot[:, 0])]
    top = top[np.argsort(top[:, 0])[::-1]]
    return np.array([bot[0], bot[1], top[0], top[1]])


def _world_quads(court: PadelCourt) -> dict[str, np.ndarray]:
    hw, hl, s = court.hw, court.hl, court.svc
    Q = lambda *p: np.array(p, float)  # noqa: E731  order BL, BR, TR, TL
    return {
        "near_l": Q((-hw, -s), (0, -s), (0, 0), (-hw, 0)),
        "near_r": Q((0, -s), (hw, -s), (hw, 0), (0, 0)),
        "far_l": Q((-hw, 0), (0, 0), (0, s), (-hw, s)),
        "far_r": Q((0, 0), (hw, 0), (hw, s), (0, s)),
        "back_near": Q((-hw, -hl), (hw, -hl), (hw, -s), (-hw, -s)),
        "back_far": Q((-hw, s), (hw, s), (hw, hl), (-hw, hl)),
    }


def frame_correspondences(img: np.ndarray, model, court: PadelCourt, conf: float = 0.4) -> dict:
    """Run the court model on one frame -> {world (x,y) tuple: image (u,v)} for confident corners."""
    h, w = img.shape[:2]
    det = model.detect(img, conf=conf)
    if not len(det) or det.masks is None:
        return {}
    boxes, backs = [], []
    for (mk, x0, y0), c, sc in zip(det.masks, det.cls, det.score):
        full = np.zeros((h, w), np.uint8)
        full[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] = mk
        q = _fit_quad(full)
        if q is None:
            continue
        name = model.names[c] if c < len(model.names) else str(c)
        (backs if name == "ext" else boxes).append((q, float(sc)))
    wq = _world_quads(court)
    assigned = {}
    if len(boxes) >= 2:
        boxes = sorted(boxes, key=lambda t: -t[1])[:4]
        cen = np.array([q.mean(0) for q, _ in boxes])
        ymid = np.median(cen[:, 1])
        if len(boxes) == 4:
            order = np.argsort(cen[:, 1])
            far, near = order[:2], order[2:]
            for grp, pref in ((near, "near"), (far, "far")):
                l, r = sorted(grp, key=lambda i: cen[i, 0])
                assigned[f"{pref}_l"], assigned[f"{pref}_r"] = boxes[l][0], boxes[r][0]
        else:  # partial: use shared-edge layout heuristics via x/y medians
            xmid = np.median(cen[:, 0])
            for (q, _), c in zip(boxes, cen):
                key = ("near" if c[1] > ymid else "far") + ("_l" if c[0] < xmid else "_r")
                assigned.setdefault(key, q)
    if backs:
        backs = sorted(backs, key=lambda t: -t[1])[:2]
        cen = [q.mean(0)[1] for q, _ in backs]
        if len(backs) == 2:
            i_far = int(np.argmin(cen))
            assigned["back_far"], assigned["back_near"] = backs[i_far][0], backs[1 - i_far][0]
        elif "near_l" in assigned or "far_l" in assigned:
            ref = np.mean([q.mean(0)[1] for k, q in assigned.items() if k.startswith(("near", "far"))])
            assigned["back_near" if cen[0] > ref else "back_far"] = backs[0][0]
    corr = defaultdict(list)
    for k, q in assigned.items():
        for wpt, ipt in zip(wq[k], q):
            # corners on the image border are clipped mask corners, not court corners
            if 3 < ipt[0] < w - 3 and 3 < ipt[1] < h - 3:
                corr[(round(wpt[0], 3), round(wpt[1], 3))].append(ipt)
    return {k: np.mean(v, 0) for k, v in corr.items()}


KP_NAMES = ["floor_far_l", "floor_far_r", "floor_svc_far_l", "floor_svc_far_c", "floor_svc_far_r",
            "floor_svc_near_l", "floor_svc_near_c", "floor_svc_near_r", "floor_near_l", "floor_near_r"]


def kp_correspondences(img: np.ndarray, kp_model, court: PadelCourt, conf: float = 0.5) -> dict:
    """Own YOLO-pose court keypoint model (training/train_court_kp.py) -> {world (x,y): (u,v)}."""
    d = kp_model.detect(img, conf=0.3)
    if not len(d) or d.keypoints is None:
        return {}
    k = d.keypoints[int(np.argmax(d.score))]
    out = {}
    h, w = img.shape[:2]
    for name, (u, v, c) in zip(KP_NAMES, k):
        if c >= conf and 2 < u < w - 2 and 2 < v < h - 2:
            p = court.keypoints[name]
            out[(round(p[0], 3), round(p[1], 3))] = np.array([u, v], float)
    return out


def net_post_tops(img: np.ndarray, obj_model) -> np.ndarray | None:
    """Net bbox from the object model -> image points of left/right post tops [(u,v),(u,v)] or None."""
    try:
        cid = obj_model.names.index("net")
    except ValueError:
        return None
    d = obj_model.detect(img, conf=0.4)
    m = d.cls == cid
    if not m.any():
        return None
    b = d.xyxy[m][np.argmax(d.score[m])]
    return np.array([[b[0], b[1]], [b[2], b[1]]], float)


def calibrate_from_frames(frames: list[np.ndarray], court_model, court: PadelCourt,
                          obj_model=None, refine_lines: bool = True, kp_model=None) -> tuple[Camera | None, dict]:
    h, w = frames[0].shape[:2]
    per_pt = defaultdict(list)
    for img in frames:
        if court_model is not None:
            for k, uv in frame_correspondences(img, court_model, court).items():
                per_pt[k].append(uv)
        if kp_model is not None:
            for k, uv in kp_correspondences(img, kp_model, court).items():
                per_pt[k].append(uv)
    if not per_pt:
        return None, {"ok": False, "reason": "court model found no court"}
    n_need = max(1, len(frames) // 4)
    keys = [k for k, v in per_pt.items() if len(v) >= n_need]
    W = np.array([[k[0], k[1]] for k in keys], float)
    U = np.array([np.median(np.array(per_pt[k]), 0) for k in keys], float)
    spread = np.array([np.median(np.linalg.norm(np.array(per_pt[k]) - u, axis=1)) for k, u in zip(keys, U)])
    if len(W) < 4:
        return None, {"ok": False, "reason": f"only {len(W)} court corners found"}
    H, inl = cv2.findHomography(W, U, cv2.RANSAC, 6.0)
    if H is None:
        return None, {"ok": False, "reason": "homography failed"}
    inl = inl.ravel().astype(bool)
    P3 = np.concatenate([W[inl], np.zeros((inl.sum(), 1))], 1)
    P2 = U[inl]
    wts = list(np.ones(len(P3)))
    if obj_model is not None:
        posts = [net_post_tops(f, obj_model) for f in frames[: min(6, len(frames))]]
        posts = [p for p in posts if p is not None]
        if len(posts) >= 2:
            pm = np.median(np.array(posts), 0)
            P3 = np.concatenate([P3, [[-court.hw, 0, court.net_p], [court.hw, 0, court.net_p]]])
            P2 = np.concatenate([P2, pm])
            wts += [0.3, 0.3]
    cam, st = solve_camera(P3, P2, w, h, fit_k1=len(P3) >= 8, point_weights=np.array(wts))
    info = {"ok": True, "n_corners": int(inl.sum()), "corner_spread_px": float(np.median(spread)),
            "rmse_px": st["rmse_px"], "camera_height_m": st["camera_height_m"]}
    if refine_lines:
        from .refine import refine_with_lines
        cam2, st2 = refine_with_lines(frames, cam, court, P3, P2, np.array(wts))
        if cam2 is not None:
            cam, info["line_rmse_px"], info["n_line_px"] = cam2, st2["line_rmse_px"], st2["n_line_px"]
            info["rmse_px"] = st2["rmse_px"]
    cam.meta.update({"source": "auto", **{k: v for k, v in info.items() if k != "ok"}})
    info["sanity"] = sanity(cam, court)
    return cam, info


def sanity(cam: Camera, court: PadelCourt) -> dict:
    """Physical plausibility: camera above the floor, behind/above the court, sensible focal length."""
    c = cam.center
    issues = []
    if c[2] < 0.5:
        issues.append(f"camera height {c[2]:.2f} m is implausible")
    if c[2] > 40:
        issues.append(f"camera height {c[2]:.1f} m is implausible")
    fov = 2 * np.degrees(np.arctan(cam.width / (2 * cam.f)))
    if not 20 < fov < 140:
        issues.append(f"horizontal FOV {fov:.0f} deg is implausible")
    return {"ok": not issues, "issues": issues, "camera_xyz": c.tolist(), "hfov_deg": float(fov)}


def view_consistency(img: np.ndarray, cam: Camera, court_model, court: PadelCourt) -> float:
    """Fraction-of-agreement between the court model's quads on this frame and the calibrated projection.
    ~1 = main camera view; low = replay / close-up / different camera."""
    corr = frame_correspondences(img, court_model, court)
    if len(corr) < 3:
        return 0.0
    W = np.array([[k[0], k[1], 0.0] for k in corr])
    U = np.array(list(corr.values()))
    err = np.linalg.norm(cam.project(W) - U, axis=1)
    scale = 0.01 * np.hypot(cam.width, cam.height)
    return float(np.mean(err < 2.5 * scale))
