"""Ball candidate detection. Several backends, one output: per frame up to N candidates (u, v, score, src).

Order of preference (configs/pipeline.yaml ball.backends): own YOLO (models/ball_yolo.pt) ->
own TrackNet (models/ball_tracknet.pt) -> Roboflow ONNX (models/roboflow/wpt_objects) ->
classical motion fallback. With ball.ensemble=true candidates of all available backends are merged
(the tracker resolves them).
"""
from __future__ import annotations

import logging
from collections import deque

import cv2
import numpy as np
import pandas as pd

from ..camera import Camera
from ..config import resolve_model_path
from ..court import PadelCourt

log = logging.getLogger(__name__)


def court_roi(cam: Camera, court: PadelCourt, pad_px: int = 40, top_z: float = 7.0) -> tuple[int, int, int, int]:
    """Image bbox of the enclosure volume (+ lob height) -> where a live ball can be."""
    hw, hl = court.hw + 0.5, court.hl + 0.5
    pts = np.array([[x, y, z] for x in (-hw, hw) for y in (-hl, hl) for z in (0, top_z)], float)
    uv = cam.project(pts)
    uv = uv[np.isfinite(uv).all(1)]
    if not len(uv):
        return 0, 0, cam.width, cam.height
    x0, y0 = uv.min(0) - pad_px
    x1, y1 = uv.max(0) + pad_px
    return (int(max(0, x0)), int(max(0, y0)), int(min(cam.width, x1)), int(min(cam.height, y1)))


class MotionBall:
    """Classical fallback: 3-frame difference, small bright blobs. No learning, modest precision."""
    name = "motion"

    def __init__(self):
        self.buf = deque(maxlen=3)

    def candidates(self, img: np.ndarray, roi) -> list[tuple]:
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        self.buf.append(g)
        if len(self.buf) < 3:
            return []
        a, b, c = self.buf
        d = cv2.min(cv2.absdiff(b, a), cv2.absdiff(b, c))  # b differs from both neighbours -> moving at t
        x0, y0, x1, y1 = roi
        m = np.zeros_like(d)
        m[y0:y1, x0:x1] = (d[y0:y1, x0:x1] > 18).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
        out = []
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
            if not (3 <= area <= 400) or max(w, h) > 30 or max(w, h) / max(1, min(w, h)) > 4:
                continue
            u, v = cen[i]
            # padel balls are yellow-green & bright: colour prior
            px = img[int(v), int(u)].astype(int)
            yellowish = px[1] > 120 and px[2] > 100 and px[0] < px[1]
            out.append((float(u), float(v), 0.25 + 0.25 * yellowish))
        # the motion detector fires on limbs too; keep the most ball-like few
        out.sort(key=lambda p: -p[2])
        return out[:6]


class YoloBall:
    def __init__(self, det, tile: int, overlap: int, conf: float, cls: int | None, name: str, scale: float = 1.0):
        self.det, self.tile, self.overlap, self.conf, self.cls, self.name = det, tile, overlap, conf, cls, name
        self.scale = scale

    def candidates(self, img: np.ndarray, roi) -> list[tuple]:
        if self.scale != 1.0:
            small = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            r = tuple(int(v * self.scale) for v in roi)
            d = self.det.detect_tiled(small, self.tile, self.overlap, self.conf, r,
                                      [self.cls] if self.cls is not None else None)
            d.xyxy = d.xyxy / self.scale
        else:
            d = self.det.detect_tiled(img, self.tile, self.overlap, self.conf, roi,
                                      [self.cls] if self.cls is not None else None)
        out = []
        for b, s in zip(d.xyxy, d.score):
            w, h = b[2] - b[0], b[3] - b[1]
            if max(w, h) > 60:  # not a ball at broadcast/club distances
                continue
            out.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, float(s)))
        return out


class TrackNetBall:
    name = "tracknet"

    def __init__(self, path, device="cuda", thr=0.5):
        import torch
        from .tracknet import load_tracknet
        self.torch = torch
        self.model, meta = load_tracknet(path, device)
        self.hw = tuple(meta.get("input_hw", [384, 640]))
        self.device = device
        self.thr = thr
        self.buf = deque(maxlen=3)

    def candidates(self, img, roi) -> list[tuple]:
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        H, W = self.hw
        x = cv2.resize(crop, (W, H))[:, :, ::-1].astype(np.float32) / 255.0
        self.buf.append(x)
        if len(self.buf) < 3:
            return []
        inp = np.concatenate(list(self.buf), 2).transpose(2, 0, 1)[None]
        with self.torch.no_grad():
            hm = self.torch.sigmoid(self.model(self.torch.from_numpy(inp).to(self.device)))[0, 1].cpu().numpy()
        from .tracknet import heatmap_peaks
        sx, sy = (x1 - x0) / W, (y1 - y0) / H
        # note: centre-frame heatmap -> candidates belong to the previous frame (1-frame latency)
        return [(x0 + u * sx, y0 + v * sy, s) for u, v, s in heatmap_peaks(hm, self.thr)]

    latency = 1


def active_ball_models(cfg) -> list:
    """Model paths of the backends build_ball_backends would use (first available one, or all when ensembling).
    Cache keys hash only these, so e.g. retraining an unused TrackNet does not invalidate ball results."""
    bc = cfg["pipeline"]["ball"]
    out = []
    for name in bc.get("backends", ["yolo", "roboflow"]):
        p = resolve_model_path(bc.get(f"{name}_model"))
        if p:
            out.append((name, str(p)))
            if not bc.get("ensemble", False):
                break
    return out


def build_ball_backends(cfg, device="cuda") -> list:
    bc = cfg["pipeline"]["ball"]
    out = []
    for name in bc.get("backends", ["yolo", "roboflow"]):
        try:
            if name == "yolo" and resolve_model_path(bc.get("yolo_model")):
                from ..models.detectors import UltraYolo
                det = UltraYolo(resolve_model_path(bc["yolo_model"]), device, imgsz=bc.get("tile", 640))
                out.append(YoloBall(det, bc.get("tile", 640), bc.get("tile_overlap", 96), bc.get("conf", 0.15), None,
                                    "yolo"))
            elif name == "tracknet" and resolve_model_path(bc.get("tracknet_model")):
                out.append(TrackNetBall(resolve_model_path(bc["tracknet_model"]), device))
            elif name == "roboflow" and resolve_model_path(bc.get("roboflow_model")):
                from ..models.detectors import OnnxYolo
                det = OnnxYolo(resolve_model_path(bc["roboflow_model"]), device)
                cls = det.names.index(bc.get("roboflow_class", "ball")) if bc.get("roboflow_class", "ball") in det.names else None
                out.append(YoloBall(det, bc.get("tile", 640), bc.get("tile_overlap", 96), bc.get("conf", 0.15), cls,
                                    "roboflow", scale=bc.get("roboflow_scale", 0.75)))
        except Exception as e:  # a broken model must not stop the pipeline
            log.warning("ball backend %s unavailable: %s", name, e)
        if out and not bc.get("ensemble", False):
            break
    if not out and bc.get("use_motion_fallback", True):
        out.append(MotionBall())
    log.info("ball backends: %s", [b.name for b in out])
    return out


def detect_ball(frames_iter, cam: Camera, court: PadelCourt, cfg, device="cuda", progress=None) -> pd.DataFrame:
    backends = build_ball_backends(cfg, device)
    roi = court_roi(cam, court)
    max_n = cfg["pipeline"]["ball"].get("max_candidates", 8)
    rows = []
    for idx, t, img in frames_iter:
        cands = []
        for b in backends:
            lat = getattr(b, "latency", 0)
            for u, v, s in b.candidates(img, roi):
                cands.append((idx - lat, u, v, s, b.name))
        cands.sort(key=lambda c: -c[3])
        for f, u, v, s, src in cands[:max_n]:
            rows.append({"frame": f, "u": u, "v": v, "score": s, "src": src})
        if progress and idx % 25 == 0:
            progress(idx)
    df = pd.DataFrame(rows, columns=["frame", "u", "v", "score", "src"])
    return df, [b.name for b in backends], roi
