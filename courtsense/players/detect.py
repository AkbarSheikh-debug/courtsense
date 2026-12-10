"""Person detection + 2D pose (COCO-17) on full frames, with crop re-pose for small (far) players,
ground point from the ankles and a torso colour descriptor for re-identification."""
from __future__ import annotations

import logging

import cv2
import numpy as np
import pandas as pd

from ..camera import Camera
from ..court import PadelCourt
from ..models.detectors import Detections, UltraYolo

log = logging.getLogger(__name__)

KP_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
            "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]
ANKLE_Z = 0.08  # ankle joint height above the floor (m)


def torso_descriptor(img: np.ndarray, box: np.ndarray, kps: np.ndarray | None) -> np.ndarray:
    """HSV hue/sat histogram (16x4) of the shirt region + value histogram (8) of the shorts region."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    if kps is not None and kps[[5, 6, 11, 12], 2].min() > 0.3:
        sx = kps[[5, 6, 11, 12], 0]
        sy = kps[[5, 6, 11, 12], 1]
        tx0, tx1 = sx.min(), sx.max()
        ty0, ty1 = sy[:2].mean(), sy[2:].mean()
    else:
        bw, bh = x1 - x0, y1 - y0
        tx0, tx1, ty0, ty1 = x0 + 0.25 * bw, x1 - 0.25 * bw, y0 + 0.2 * bh, y0 + 0.5 * bh
    bh = max(4.0, ty1 - ty0)
    regions = [(tx0, ty0, tx1, ty1), (tx0, ty1, tx1, ty1 + 0.5 * bh)]
    feats = []
    for i, (a, b, c, d) in enumerate(regions):
        a, b = int(np.clip(a, 0, w - 1)), int(np.clip(b, 0, h - 1))
        c, d = int(np.clip(c, a + 1, w)), int(np.clip(d, b + 1, h))
        crop = img[b:d, a:c]
        if crop.size == 0:
            feats.append(np.zeros(64 if i == 0 else 8, np.float32))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        if i == 0:
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 4], [0, 180, 0, 256]).ravel()
        else:
            hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
        feats.append(hist / (hist.sum() + 1e-6))
    return np.concatenate(feats).astype(np.float32)


def ground_pixel(box: np.ndarray, kps: np.ndarray | None) -> tuple[np.ndarray, float, str]:
    """(uv, z_of_point, source). Ankle midpoint (z=8 cm) when visible, else bbox bottom centre (z=0)."""
    if kps is not None:
        a = kps[[15, 16]]
        good = a[:, 2] > 0.35
        if good.all():
            return a[:, :2].mean(0), ANKLE_Z, "ankles"
        if good.any():
            return a[good][0, :2], ANKLE_Z, "ankle"
    return np.array([(box[0] + box[2]) / 2, box[3]]), 0.0, "bbox"


class PlayerDetector:
    def __init__(self, cfg, device="cuda"):
        pc = cfg["pipeline"]["players"]
        self.model = UltraYolo(pc.get("detector", "yolo11x-pose.pt"), device, imgsz=pc.get("imgsz", 1280))
        self.conf = pc.get("conf", 0.25)
        self.crop_below = pc.get("crop_pose_below_px", 180)
        self.margin = pc.get("enclosure_margin_m", 1.2)

    def _crop_repose(self, jobs: list):
        """jobs: [(img, detections, indices)] for a whole frame batch -> one batched pose call."""
        crops, meta = [], []
        for img, d, idxs in jobs:
            self._add_crops(img, d, idxs, crops, meta)
        if not crops:
            return
        res = self.model.detect_batch(crops, conf=0.2, classes=[0], imgsz=384)
        for r, (d, i, a, b, sx, sy) in zip(res, meta):
            if not len(r) or r.keypoints is None:
                continue
            ctr = np.array([192, 192])
            j = int(np.argmin(np.linalg.norm((r.xyxy[:, :2] + r.xyxy[:, 2:]) / 2 - ctr, axis=1)))
            kp = r.keypoints[j].copy()
            kp[:, 0] = kp[:, 0] * sx + a
            kp[:, 1] = kp[:, 1] * sy + b
            # keep the better-confidence keypoint per joint
            old = d.keypoints[i]
            better = kp[:, 2] > old[:, 2]
            old[better] = kp[better]

    @staticmethod
    def _add_crops(img, d, idxs, crops, meta):
        h, w = img.shape[:2]
        for i in idxs:
            x0, y0, x1, y1 = d.xyxy[i]
            bw, bh = x1 - x0, y1 - y0
            s = max(bw, bh) * 1.4
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
            c, e = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
            if c - a < 8 or e - b < 8:
                continue
            crop = cv2.resize(img[b:e, a:c], (384, 384), interpolation=cv2.INTER_CUBIC)
            crops.append(crop)
            meta.append((d, i, a, b, (c - a) / 384, (e - b) / 384))

    def run(self, frames_iter, cam: Camera, court: PadelCourt, batch: int = 8, progress=None) -> tuple[pd.DataFrame, np.ndarray]:
        """frames_iter yields (idx, t, img). Returns (detections df, appearance array aligned to df rows)."""
        rows, feats = [], []
        buf = []

        def flush():
            imgs = [b[2] for b in buf]
            res = self.model.detect_batch(imgs, conf=self.conf, classes=[0])
            insides, jobs = [], []
            for (idx, t, img), d in zip(buf, res):
                if not len(d):
                    insides.append(None)
                    continue
                if d.keypoints is None:
                    d.keypoints = np.zeros((len(d), 17, 3), np.float32)
                small = [i for i in range(len(d)) if (d.xyxy[i, 3] - d.xyxy[i, 1]) < self.crop_below]
                # only re-pose candidates whose foot is in the enclosure (cheap pre-filter)
                gp = np.array([ground_pixel(d.xyxy[i], d.keypoints[i])[0] for i in range(len(d))])
                gw = cam.pixel_to_ground(gp)
                inside = court.inside_enclosure(np.nan_to_num(gw, nan=1e3), self.margin)
                insides.append(inside)
                small = [i for i in small if inside[i]]
                if small:
                    jobs.append((img, d, small))
            if jobs:
                self._crop_repose(jobs)
            for (idx, t, img), d, inside in zip(buf, res, insides):
                if inside is None:
                    continue
                for i in range(len(d)):
                    if not inside[i]:
                        continue
                    uv, z, src = ground_pixel(d.xyxy[i], d.keypoints[i])
                    g = cam.pixel_to_plane(uv[None], (0, 0, z))[0]
                    if not np.isfinite(g).all():
                        continue
                    rows.append({"frame": idx, "t": t, "x1": d.xyxy[i, 0], "y1": d.xyxy[i, 1], "x2": d.xyxy[i, 2],
                                 "y2": d.xyxy[i, 3], "score": float(d.score[i]), "gu": uv[0], "gv": uv[1],
                                 "gx": g[0], "gy": g[1], "gsrc": src,
                                 "kps": d.keypoints[i].reshape(-1).astype(np.float32).tolist()})
                    feats.append(torso_descriptor(img, d.xyxy[i], d.keypoints[i]))
            buf.clear()

        for item in frames_iter:
            buf.append(item)
            if len(buf) >= batch:
                flush()
                if progress:
                    progress(item[0])
        if buf:
            flush()
        df = pd.DataFrame(rows)
        return df, (np.stack(feats) if feats else np.zeros((0, 72), np.float32))
