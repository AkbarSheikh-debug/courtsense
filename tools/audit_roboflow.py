"""Audit downloaded Roboflow datasets: real image/label counts per split, classes, image sizes, label shape."""
import sys, yaml, collections
from pathlib import Path
import cv2
ROOT = Path(__file__).resolve().parents[1] / "data/raw/roboflow"
rows = []
for d in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    y = d / "data.yaml"
    names = None
    if y.exists():
        names = yaml.safe_load(y.read_text()).get("names")
    splits = {}
    for s in ("train", "valid", "test"):
        im = list((d / s / "images").glob("*")) if (d / s / "images").exists() else []
        lb = list((d / s / "labels").glob("*.txt")) if (d / s / "labels").exists() else []
        if s == "train" and not im and (d / "train").exists():  # classification 'folder' format
            im = [p for p in (d / "train").rglob("*") if p.suffix.lower() in (".jpg", ".png", ".jpeg")]
        splits[s] = (len(im), len(lb))
    # sample sizes + label token counts (5 = bbox, >5 odd = polygon/keypoints)
    sizes, toks, aug = collections.Counter(), collections.Counter(), 0
    ims = list((d / "train" / "images").glob("*"))[:40] if (d / "train" / "images").exists() else []
    for p in ims:
        im = cv2.imread(str(p))
        if im is not None: sizes[f"{im.shape[1]}x{im.shape[0]}"] += 1
        if ".rf." in p.name: pass
    for p in list((d / "train" / "labels").glob("*.txt"))[:200] if (d / "train" / "labels").exists() else []:
        for line in p.read_text().splitlines()[:3]:
            toks[len(line.split())] += 1
    n_aug = sum(1 for p in (d / "train" / "images").glob("*")) if (d / "train" / "images").exists() else 0
    print(f"{d.name[:62]:62s} train/valid/test imgs={splits['train'][0]}/{splits['valid'][0]}/{splits['test'][0]} "
          f"sizes={dict(sizes.most_common(2))} label_tokens={dict(toks.most_common(3))}")
    print(f"{'':62s} classes={names if not isinstance(names,list) or len(names)<=12 else names[:12]}")
