"""Roboflow `general-pmycw/padel_court_keypoints` (10 points stored as tiny boxes) -> YOLO-pose dataset.

  python training/build_court_kp.py   -> data/datasets/court_kp/{images,labels}/{train,val}, data.yaml

Point mapping (verified visually): p1/p2 far corners, p3-p5 far service line (l, c, r),
p6-p8 near service line (l, c, r), p9/p10 near corners. Order of KP_NAMES = model keypoint order.
"""
import os
import shutil
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/roboflow/general-pmycw__padel_court_keypoints"
OUT = ROOT / "data/datasets/court_kp"
P_TO_KP = {"p1": "floor_far_l", "p2": "floor_far_r", "p3": "floor_svc_far_l", "p4": "floor_svc_far_c",
           "p5": "floor_svc_far_r", "p6": "floor_svc_near_l", "p7": "floor_svc_near_c", "p8": "floor_svc_near_r",
           "p9": "floor_near_l", "p10": "floor_near_r"}
KP_NAMES = list(P_TO_KP.values())
FLIP = [1, 0, 4, 3, 2, 7, 6, 5, 9, 8]  # left<->right


def main():
    names = yaml.safe_load(open(SRC / "data.yaml"))["names"]
    if OUT.exists():
        shutil.rmtree(OUT)
    n = 0
    for split, dst in (("train", "train"), ("valid", "val"), ("test", "val")):
        (OUT / "images" / dst).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / dst).mkdir(parents=True, exist_ok=True)
        for lab in (SRC / split / "labels").glob("*.txt"):
            img = next((SRC / split / "images" / (lab.stem + e) for e in (".jpg", ".png", ".jpeg")
                        if (SRC / split / "images" / (lab.stem + e)).exists()), None)
            if img is None:
                continue
            kp = np.zeros((10, 3))
            for ln in lab.read_text().splitlines():
                p = ln.split()
                if len(p) < 5:
                    continue
                nm = names[int(p[0])]
                if nm in P_TO_KP:
                    k = KP_NAMES.index(P_TO_KP[nm])
                    kp[k] = (float(p[1]), float(p[2]), 2)
            vis = kp[:, 2] > 0
            if vis.sum() < 4:
                continue
            x0, y0 = kp[vis, :2].min(0)
            x1, y1 = kp[vis, :2].max(0)
            pad = 0.03
            x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(1, x1 + pad), min(1, y1 + pad)
            row = [0, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0] + kp.ravel().tolist()
            try:
                os.link(img, OUT / "images" / dst / img.name)
            except OSError:
                shutil.copy2(img, OUT / "images" / dst / img.name)
            (OUT / "labels" / dst / (img.stem + ".txt")).write_text(" ".join(f"{v:.6g}" for v in row))
            n += 1
    (OUT / "data.yaml").write_text(yaml.safe_dump({"path": str(OUT), "train": "images/train", "val": "images/val",
                                                   "names": {0: "court"}, "kpt_shape": [10, 3], "flip_idx": FLIP,
                                                   "kpt_names": KP_NAMES}))
    print("images:", n)


if __name__ == "__main__":
    main()
