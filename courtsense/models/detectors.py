"""Detector backends with one interface: detect(img) -> Detections (xyxy px, score, cls[, masks]).

* OnnxYolo   - Roboflow Universe ONNX exports (YOLOv8/YOLO11 detect + seg, YOLO-NAS), run on GPU via
               onnxruntime. Downloaded by tools/rf_fetch_models.py.
* UltraYolo  - any ultralytics .pt (own fine-tuned models, COCO pose).
Both support tiling of large frames (tiny balls need native resolution).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_ORT_READY = False


def _ort():
    global _ORT_READY
    import torch  # noqa: F401  (loads CUDA/cuDNN DLLs that onnxruntime reuses)
    import onnxruntime as ort
    if not _ORT_READY:
        ort.set_default_logger_severity(3)
        _ORT_READY = True
    return ort


@dataclass
class Detections:
    xyxy: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))
    score: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    cls: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int32))
    masks: list | None = None          # per detection: (mask uint8 crop, x0, y0) or None
    keypoints: np.ndarray | None = None  # (N, K, 3) for pose models

    def __len__(self):
        return len(self.score)

    def select(self, m) -> "Detections":
        m = np.asarray(m)
        idx = np.flatnonzero(m) if m.dtype == bool else m.astype(int)
        return Detections(self.xyxy[idx], self.score[idx], self.cls[idx],
                          [self.masks[i] for i in idx] if self.masks is not None else None,
                          self.keypoints[idx] if self.keypoints is not None else None)

    @staticmethod
    def concat(ds: list["Detections"]) -> "Detections":
        ds = [d for d in ds if len(d)]
        if not ds:
            return Detections()
        kp = None
        if all(d.keypoints is not None for d in ds):
            kp = np.concatenate([d.keypoints for d in ds])
        masks = None
        if all(d.masks is not None for d in ds):
            masks = sum((d.masks for d in ds), [])
        return Detections(np.concatenate([d.xyxy for d in ds]), np.concatenate([d.score for d in ds]),
                          np.concatenate([d.cls for d in ds]), masks, kp)


def nms(xyxy: np.ndarray, score: np.ndarray, iou: float = 0.5) -> np.ndarray:
    if len(score) == 0:
        return np.zeros(0, int)
    boxes = [[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in xyxy]
    keep = cv2.dnn.NMSBoxes(boxes, score.astype(float).tolist(), 0.0, iou)
    return np.array(keep, int).reshape(-1)


def tiles_for(w: int, h: int, tile: int, overlap: int, roi: tuple | None = None) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = roi if roi else (0, 0, w, h)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(w, int(x1)), min(h, int(y1))
    out = []
    step = tile - overlap
    ys = list(range(y0, max(y0 + 1, y1 - tile + 1), step)) or [y0]
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), step)) or [x0]
    if ys[-1] + tile < y1:
        ys.append(max(y0, y1 - tile))
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    for y in ys:
        for x in xs:
            out.append((x, y, min(w, x + tile), min(h, y + tile)))
    return out


class BaseDetector:
    names: list[str] = []

    def detect(self, img: np.ndarray, conf: float = 0.25) -> Detections:
        raise NotImplementedError

    def detect_tiled(self, img: np.ndarray, tile: int = 640, overlap: int = 96, conf: float = 0.25,
                     roi: tuple | None = None, classes: list[int] | None = None, iou: float = 0.4) -> Detections:
        h, w = img.shape[:2]
        outs = []
        boxes = tiles_for(w, h, tile, overlap, roi)
        crops = []
        for (x0, y0, x1, y1) in boxes:
            crop = img[y0:y1, x0:x1]
            if crop.shape[0] < tile or crop.shape[1] < tile:  # pad, never stretch tiles
                pad = np.zeros((tile, tile, 3), img.dtype)
                pad[:crop.shape[0], :crop.shape[1]] = crop
                crop = pad
            crops.append(crop)
        # one batched call when the backend supports it (all tiles share one shape)
        dets = self.detect_batch(crops, conf) if hasattr(self, "detect_batch") else [self.detect(c, conf) for c in crops]
        for (x0, y0, x1, y1), d in zip(boxes, dets):
            if classes is not None and len(d):
                d = d.select(np.isin(d.cls, classes))
            if len(d):
                d.xyxy = d.xyxy + np.array([x0, y0, x0, y0], np.float32)
                d.masks = None
                outs.append(d)
        d = Detections.concat(outs)
        if len(d):
            keep = []
            for c in np.unique(d.cls):
                idx = np.flatnonzero(d.cls == c)
                keep += idx[nms(d.xyxy[idx], d.score[idx], iou)].tolist()
            d = d.select(np.array(sorted(keep), int))
        return d


class OnnxYolo(BaseDetector):
    def __init__(self, model_dir: str | Path, device: str = "cuda"):
        model_dir = Path(model_dir)
        ort = _ort()
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(model_dir / "weights.onnx"), so, providers=prov)
        meta = json.loads((model_dir / "meta.json").read_text()) if (model_dir / "meta.json").exists() else {}
        self.names = meta.get("classes") or []
        self.model_type = (meta.get("modelType") or "").lower()
        self.task = meta.get("type", "object-detection")
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])
        self.outs = [o.name for o in self.sess.get_outputs()]
        self.nas = "nas" in self.model_type

    def class_id(self, name: str) -> int:
        return self.names.index(name)

    def _pre(self, img):
        x = cv2.resize(img, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR)
        x = x[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x)

    def detect(self, img: np.ndarray, conf: float = 0.25, iou: float = 0.5) -> Detections:
        h, w = img.shape[:2]
        sx, sy = w / self.in_w, h / self.in_h
        out = self.sess.run(self.outs, {self.in_name: self._pre(img)})
        protos = None
        if self.nas:
            boxes = out[0][0]
            scores_all = out[1][0]
            xyxy = boxes
            mask_coef = None
        else:
            p = out[0][0].T  # (N, 4+nc[+32])
            nc = len(self.names) if self.names else p.shape[1] - 4
            xywh = p[:, :4]
            scores_all = p[:, 4:4 + nc]
            mask_coef = p[:, 4 + nc:] if p.shape[1] > 4 + nc else None
            xyxy = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], 1)
            if len(out) > 1 and mask_coef is not None and mask_coef.shape[1]:
                protos = out[1][0]
        cls = scores_all.argmax(1)
        score = scores_all[np.arange(len(cls)), cls]
        m = score >= conf
        xyxy, score, cls = xyxy[m], score[m], cls[m]
        mc = mask_coef[m] if mask_coef is not None else None
        keep = []
        for c in np.unique(cls):
            idx = np.flatnonzero(cls == c)
            keep += idx[nms(xyxy[idx], score[idx], iou)].tolist()
        keep = np.array(sorted(keep), int)
        xyxy, score, cls = xyxy[keep], score[keep], cls[keep]
        masks = None
        if protos is not None and len(keep):
            masks = self._masks(mc[keep], protos, xyxy, w, h, sx, sy)
        xyxy = xyxy * np.array([sx, sy, sx, sy], np.float32)
        return Detections(xyxy.astype(np.float32), score.astype(np.float32), cls.astype(np.int32), masks)

    def _masks(self, coef, protos, xyxy_in, w, h, sx, sy):
        c, mh, mw = protos.shape
        m = 1 / (1 + np.exp(-(coef @ protos.reshape(c, -1))))
        m = m.reshape(-1, mh, mw)
        out = []
        for i, b in enumerate(xyxy_in):
            full = cv2.resize(m[i], (w, h), interpolation=cv2.INTER_LINEAR)
            x0, y0 = int(max(0, b[0] * sx)), int(max(0, b[1] * sy))
            x1, y1 = int(min(w, b[2] * sx + 1)), int(min(h, b[3] * sy + 1))
            out.append(((full[y0:y1, x0:x1] > 0.5).astype(np.uint8), x0, y0))
        return out


class UltraYolo(BaseDetector):
    """ultralytics model (.pt / .engine). Pose models also fill .keypoints (COCO-17)."""

    def __init__(self, weights: str | Path, device: str = "cuda", imgsz: int = 640):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.device = 0 if device == "cuda" else "cpu"
        self.imgsz = imgsz
        self.names = [self.model.names[i] for i in sorted(self.model.names)]

    def detect(self, img: np.ndarray, conf: float = 0.25, classes=None, imgsz: int | None = None) -> Detections:
        r = self.model.predict(img, conf=conf, imgsz=imgsz or self.imgsz, device=self.device, verbose=False,
                               classes=classes, quantize=16 if self.device == 0 else None)[0]
        b = r.boxes
        d = Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                       b.cls.cpu().numpy().astype(np.int32))
        if r.keypoints is not None and r.keypoints.data is not None and len(d):
            d.keypoints = r.keypoints.data.cpu().numpy().astype(np.float32)
        if getattr(r, "masks", None) is not None and len(d):
            d.masks = self._masks(r.masks.xy, d.xyxy, img.shape[0], img.shape[1])
        return d

    @staticmethod
    def _masks(polys, xyxy, h, w):
        """Segmentation polygons -> [(binary mask cropped to its box, x0, y0)], the OnnxYolo mask format."""
        out = []
        for poly, b in zip(polys, xyxy):
            x0, y0 = int(max(0, b[0])), int(max(0, b[1]))
            x1, y1 = int(min(w, b[2] + 1)), int(min(h, b[3] + 1))
            m = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
            if len(poly) >= 3:
                cv2.fillPoly(m, [np.round(poly - [x0, y0]).astype(np.int32)], 1)
            out.append((m, x0, y0))
        return out

    def detect_batch(self, imgs: list[np.ndarray], conf: float = 0.25, classes=None, imgsz=None) -> list[Detections]:
        rs = self.model.predict(imgs, conf=conf, imgsz=imgsz or self.imgsz, device=self.device, verbose=False,
                                classes=classes, quantize=16 if self.device == 0 else None)
        out = []
        for r in rs:
            b = r.boxes
            d = Detections(b.xyxy.cpu().numpy().astype(np.float32), b.conf.cpu().numpy().astype(np.float32),
                           b.cls.cpu().numpy().astype(np.int32))
            if r.keypoints is not None and r.keypoints.data is not None and len(d):
                d.keypoints = r.keypoints.data.cpu().numpy().astype(np.float32)
            out.append(d)
        return out
