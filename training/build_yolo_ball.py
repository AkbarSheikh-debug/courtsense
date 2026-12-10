"""Merge every Roboflow padel ball label into one single-class YOLO dataset, leak-free.

  python training/build_yolo_ball.py            -> data/datasets/ball_yolo/{images,labels}/{train,val}, data.yaml

* Ball classes from all downloaded sets are mapped to class 0 "ball"; everything else is dropped
  (images with no ball are kept as negatives, capped at 15 %).
* Roboflow augmentation copies share a source stem (`<stem>_jpg.rf.<hash>`); dedup groups are built from
  that stem AND a 64-bit dHash of the pixels, so the same frame can't sit in train and val.
* `awecesar` class "InactiveBall" (a ball lying on court) is dropped: we want only live balls; the
  tracker handles static balls by physics.
Images are hard-linked (no copy) when possible.
"""
import hashlib
import os
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/roboflow"
OUT = ROOT / "data/datasets/ball_yolo"
BALL_NAMES = {"ball", "sports ball", "padelball", "Ball", "padel-detection - v1 2025-02-08 5-47pm"}
SKIP_SETS = {"general-pmycw__padel_court_keypoints", "plaimaker__padel-specific-key-point",
             "luffy-ivkp7__padel_court-k0xne", "janiek__padel-yxkac"}
RF_RE = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$", re.I)


def dhash(path, size=8):
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    im = cv2.resize(im, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (im[:, 1:] > im[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main(val_frac=0.08, neg_cap=0.15, seed=0):
    items = []  # (set, split, img, labels[list of str], has_ball)
    for ds in sorted(RAW.iterdir()):
        if not ds.is_dir() or ds.name in SKIP_SETS or not (ds / "data.yaml").exists():
            continue
        names = yaml.safe_load(open(ds / "data.yaml"))["names"]
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        ball_ids = {i for i, n in enumerate(names) if n in BALL_NAMES}
        if not ball_ids:
            continue
        for split in ("train", "valid", "test"):
            idir = ds / split / "images"
            if not idir.exists():
                continue
            for img in idir.iterdir():
                lab = ds / split / "labels" / (img.stem + ".txt")
                rows = []
                if lab.exists():
                    for ln in lab.read_text().splitlines():
                        p = ln.split()
                        if len(p) == 5 and int(p[0]) in ball_ids:
                            rows.append("0 " + " ".join(p[1:]))
                        elif len(p) > 5 and int(p[0]) in ball_ids:  # polygon -> bbox
                            xy = np.array(p[1:], float).reshape(-1, 2)
                            (x0, y0), (x1, y1) = xy.min(0), xy.max(0)
                            rows.append(f"0 {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}")
                items.append((ds.name, split, img, rows))
    print("candidate images:", len(items))

    # dedup groups: source stem + pixel hash
    uf = UF()
    by_hash = defaultdict(list)
    for i, (ds, split, img, rows) in enumerate(items):
        stem = RF_RE.sub("", img.stem)
        uf.union(("i", i), ("s", stem))
        h = dhash(img)
        if h is not None:
            uf.union(("i", i), ("h", h))
        if i % 5000 == 0:
            print("  hashed", i)
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(("i", i))].append(i)
    print("dedup groups (unique frames):", len(groups))

    rnd = random.Random(seed)
    gkeys = sorted(groups, key=lambda g: hashlib.md5(str(g).encode()).hexdigest())
    rnd.shuffle(gkeys)
    n_val = int(len(gkeys) * val_frac)
    val_groups = set(gkeys[:n_val])

    if OUT.exists():
        shutil.rmtree(OUT)
    for s in ("train", "val"):
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)

    stats = defaultdict(int)
    for g, idxs in groups.items():
        split = "val" if g in val_groups else "train"
        # val: one representative per frame (no augmented duplicates); train: keep all copies
        if split == "val":
            idxs = [max(idxs, key=lambda i: len(items[i][3]))]
        for i in idxs:
            ds, _, img, rows = items[i]
            if not rows:
                if rnd.random() > neg_cap:
                    continue
                stats[split + "_neg"] += 1
            name = f"{ds[:24]}__{i}{img.suffix.lower()}"
            link(img, OUT / "images" / split / name)
            (OUT / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(rows))
            stats[split] += 1
            stats[split + "_boxes"] += len(rows)
    (OUT / "data.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": "images/train", "val": "images/val", "names": {0: "ball"}}))
    print(dict(stats))


if __name__ == "__main__":
    main()
