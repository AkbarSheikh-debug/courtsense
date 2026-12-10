"""Train the own TrackNet-style ball heatmap model on labelled video (PadelTracker100 + own footage).

  python training/prep_padeltracker.py            # -> data/datasets/pt100/<match>/{ball.csv, ...}
  python training/train_tracknet.py --epochs 30   # -> models/ball_tracknet.pt

Input: frames t-1, t, t+1 of the court ROI resized to 640x384 (keeps the far ball >= ~3 px; the classic
512x288 input loses it). Target: Gaussian heatmaps (sigma 2.5 px at input scale) for the 3 frames.
Frames with ball vis == unknown are skipped; 'occluded'/'out' frames are negatives.
Data is decoded on the fly with random access through a frame cache (no frame dump to disk needed).
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtsense.ball.tracknet import TrackNet, heatmap_peaks  # noqa: E402

H_IN, W_IN = 384, 640


class Clips(Dataset):
    """Samples windows of 3 consecutive frames. Pre-extracts the needed frames sequentially into a uint8
    memmap per match (fast random access afterwards)."""

    def __init__(self, matches: list[Path], split: str, val_frac=0.1, stride=2, cache_dir=None, sigma=2.5,
                 exclude: dict | None = None):
        self.items, self.sigma = [], sigma
        self.mm, self.mm_spec = {}, {}
        for m in matches:
            ball = pd.read_csv(m / "ball.csv")
            meta = pd.read_json(m / "meta.json", typ="series")
            roi = tuple(int(v) for v in meta["roi"])
            n = int(ball.frame.max()) + 2
            cut = int(n * (1 - val_frac))
            frames = ball.frame.to_numpy()
            sel = frames[(frames < cut) if split == "train" else (frames >= cut)]
            sel = sel[::stride] if split == "train" else sel[::6]
            for a, b in (exclude or {}).get(m.name, []):  # held-out evaluation ranges never seen
                sel = sel[(sel < a - 2) | (sel > b + 2)]
            mm_path = Path(cache_dir or m) / f"frames_{W_IN}x{H_IN}.u8"
            self.mm[m.name] = self._cache(Path(meta["video"]), roi, n, mm_path)
            self.mm_spec[m.name] = (str(mm_path), self.mm[m.name].shape)
            lab = {int(f): (x, y, v) for f, x, y, v in zip(ball.frame, ball.x, ball.y, ball.vis)}
            for f in sel:
                f = int(f)
                if f < 1 or f + 1 >= n:
                    continue
                trip = [lab.get(f + d) for d in (-1, 0, 1)]
                if any(t is None or t[2] == "unknown" for t in trip):
                    continue
                self.items.append((m.name, f, trip, roi))
        print(split, len(self.items), "windows")

    @staticmethod
    def _cache(video: Path, roi, n, path: Path):
        shape = (n, H_IN, W_IN, 3)
        if path.exists() and path.stat().st_size == np.prod(shape):
            return np.memmap(path, np.uint8, "r", shape=shape)
        print("caching frames of", video.name, "->", path)
        mm = np.memmap(path, np.uint8, "w+", shape=shape)
        from courtsense.io.video import VideoReader
        x0, y0, x1, y1 = roi
        for i, _, img in VideoReader(video).frames(0, n):
            mm[i] = cv2.resize(img[y0:y1, x0:x1], (W_IN, H_IN), interpolation=cv2.INTER_AREA)
            if i % 2000 == 0:
                print("  ", i, "/", n)
        mm.flush()
        return np.memmap(path, np.uint8, "r", shape=shape)

    def __getstate__(self):
        # DataLoader workers on Windows are spawned and get the dataset pickled: a pickled memmap is a full copy of
        # the frame cache (GBs). Send only the paths; each worker re-opens the memmaps.
        st = dict(self.__dict__)
        st["mm"] = {}
        return st

    def _mm(self, name):
        if name not in self.mm:
            path, shape = self.mm_spec[name]
            self.mm[name] = np.memmap(path, np.uint8, "r", shape=shape)
        return self.mm[name]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        name, f, trip, roi = self.items[k]
        mm = self._mm(name)
        x = np.concatenate([mm[f + d][:, :, ::-1] for d in (-1, 0, 1)], 2).astype(np.float32) / 255.0
        x0, y0, x1, y1 = roi
        sx, sy = W_IN / (x1 - x0), H_IN / (y1 - y0)
        yy, xx = np.mgrid[0:H_IN, 0:W_IN]
        hm = np.zeros((3, H_IN, W_IN), np.float32)
        for i, (bx, by, v) in enumerate(trip):
            if v == "visible" and np.isfinite(bx):
                cx, cy = (bx - x0) * sx, (by - y0) * sy
                hm[i] = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * self.sigma ** 2))
        if random.random() < 0.5:  # horizontal flip augmentation
            x = x[:, ::-1].copy()
            hm = hm[:, :, ::-1].copy()
        return torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(hm)


def focal_bce(logits, target, alpha=0.75, gamma=2.0):
    p = torch.sigmoid(logits)
    w = torch.where(target > 0.5, alpha * (1 - p) ** gamma, (1 - alpha) * p ** gamma)
    return (w * F.binary_cross_entropy_with_logits(logits, target, reduction="none")).mean() * 100


def evaluate(model, dl, device, tol=4.0):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for x, y in dl:
            p = torch.sigmoid(model(x.to(device)))[:, 1].cpu().numpy()
            t = y[:, 1].numpy()
            for pi, ti in zip(p, t):
                pk = heatmap_peaks(pi, 0.5, 1)
                has_gt = ti.max() > 0.5
                if has_gt:
                    gy, gx = np.unravel_index(ti.argmax(), ti.shape)
                if pk and has_gt and np.hypot(pk[0][0] - gx, pk[0][1] - gy) <= tol:
                    tp += 1
                else:
                    fp += int(bool(pk))
                    fn += int(has_gt)
    model.train()
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return {"precision": P, "recall": R, "f1": 2 * P * R / max(1e-9, P + R)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/datasets/pt100"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--exclude", nargs="*", default=["2022_BCN_FinalM_1:0:5400"],
                    help="MATCH:START:END frame ranges kept out of training (default: the dev_M1 evaluation clip)")
    a = ap.parse_args()
    matches = sorted(p for p in Path(a.data).iterdir() if (p / "ball.csv").exists())
    excl = {}
    for e in a.exclude:
        name, lo, hi = e.rsplit(":", 2)
        excl.setdefault(name, []).append((int(lo), int(hi)))
    tr, va = Clips(matches, "train", exclude=excl), Clips(matches, "val", exclude=excl)
    dl = DataLoader(tr, a.batch, shuffle=True, num_workers=a.workers, pin_memory=True, drop_last=True,
                    persistent_workers=a.workers > 0)
    dv = DataLoader(va, a.batch, shuffle=False, num_workers=2)
    dev = "cuda"
    model = TrackNet(3, a.base).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(dl))
    scaler = torch.amp.GradScaler()
    best = -1
    out = ROOT / "runs/tracknet"
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        tot = 0
        for i, (x, y) in enumerate(dl):
            x, y = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = focal_bce(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
            if i % 200 == 0:
                print(f"ep {ep} it {i}/{len(dl)} loss {tot / (i + 1):.4f}", flush=True)
        m = evaluate(model, dv, dev)
        print(f"epoch {ep}: val {m}", flush=True)
        ck = {"model": model.state_dict(), "in_frames": 3, "base": a.base, "meta": {"input_hw": [H_IN, W_IN]}, "val": m,
              "epoch": ep}
        torch.save(ck, out / "last.pt")
        if m["f1"] > best:
            best = m["f1"]
            torch.save(ck, out / "best.pt")
            shutil.copy2(out / "best.pt", ROOT / "models/ball_tracknet.pt")
            print("  -> installed models/ball_tracknet.pt", flush=True)


if __name__ == "__main__":
    main()
