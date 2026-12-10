"""Player silhouettes for the broadcast overlay: instance segmentation (YOLO-seg, COCO person) matched to the tracked
players by box overlap, stored as simplified outlines (image pixels) per frame and player.

Purely visual: nothing downstream depends on it, and the web view falls back to the pose skeleton without it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def segment_players(frames_iter, ptracks: pd.DataFrame, weights, imgsz=1920, batch=8, device="cuda",
                    max_pts=64, progress=None) -> pd.DataFrame:
    """frames_iter yields (idx, t, img). Returns rows (frame, pid, poly) with poly = flat [x0, y0, x1, y1, ...] ints."""
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    dev = 0 if device == "cuda" else "cpu"
    tracks = {f: g for f, g in ptracks[ptracks.pid != ""].groupby("frame")} if len(ptracks) else {}
    rows, buf = [], []

    def flush():
        res = model.predict([b[1] for b in buf], conf=0.2, imgsz=imgsz, device=dev, classes=[0], verbose=False,
                            retina_masks=False)
        for (f, _), r in zip(buf, res):
            g = tracks.get(f)
            if g is None or r.masks is None or not len(r.boxes):
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            polys = r.masks.xy
            used = set()
            for t in g.itertuples():
                tb = (t.x1, t.y1, t.x2, t.y2)
                ious = [(_iou(tb, b), j) for j, b in enumerate(boxes) if j not in used]
                if not ious:
                    continue
                best, j = max(ious)
                if best < 0.5 or len(polys[j]) < 3:
                    continue
                used.add(j)
                c = polys[j].astype(np.float32).reshape(-1, 1, 2)
                eps = 1.0
                while True:
                    s = cv2.approxPolyDP(c, eps, True)
                    if len(s) <= max_pts:
                        break
                    eps *= 1.5
                rows.append({"frame": int(f), "pid": t.pid, "poly": s.reshape(-1).round().astype(int).tolist()})

    for item in frames_iter:
        buf.append((item[0], item[2]))
        if len(buf) >= batch:
            flush()
            if progress:
                progress(item[0])
            buf = []
    if buf:
        flush()
    return pd.DataFrame(rows, columns=["frame", "pid", "poly"])
