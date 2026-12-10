"""Forehand/backhand training set from PadelTracker100 stroke labels: the hitter's pose over the swing.

  python training/build_stroke_side.py                      # both matches, FinalM_1 frames 0-5400 held out
  python training/build_stroke_side.py --exclude ""         # no hold-out

For every labelled forehand / backhand / smash stroke it runs the pose detector on the SIDE_WIN frames around the
labelled contact, picks the hitter as the person nearest the labelled ball at contact, follows that person through the
window by box overlap, and stores the raw keypoints + ball pixels + court half. Features are computed later by
courtsense.shots.side.side_inputs, the same function the pipeline uses on its own hits.
Writes data/datasets/stroke_side/<match>.npz.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtsense.camera import Camera  # noqa: E402
from courtsense.config import load_config  # noqa: E402
from courtsense.io.video import VideoReader  # noqa: E402
from courtsense.players.detect import PlayerDetector, ground_pixel  # noqa: E402
from courtsense.shots.side import SIDE_WIN  # noqa: E402

LABELS = {"forehand": "forehand", "backhand": "backhand", "smash": "overhead"}


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def build(match: Path, out: Path, excl: list[tuple[int, int]], cfg, batch=8):
    meta = pd.read_json(match / "meta.json", typ="series")
    shots = pd.read_csv(match / "shots.csv")
    shots["lab"] = shots.shot.str.lower().map(LABELS)
    shots = shots.dropna(subset=["lab"])
    for a, b in excl:
        shots = shots[(shots.frame < a - 30) | (shots.frame > b + 30)]
    ball = pd.read_csv(match / "ball.csv").set_index("frame")
    cam = Camera.load(match / "camera.json")
    det = PlayerDetector(cfg)
    need = sorted({int(f) + o for f in shots.frame for o in range(SIDE_WIN[0], SIDE_WIN[1] + 1)})
    # contiguous ranges -> one decode pass each
    ranges, s0, prev = [], need[0], need[0]
    for f in need[1:]:
        if f > prev + 30:
            ranges.append((s0, prev + 1))
            s0 = f
        prev = f
    ranges.append((s0, prev + 1))
    need_set = set(need)
    vr = VideoReader(meta["video"])
    persons = {}  # frame -> [(box, kps)]
    done = 0

    def flush(buf):
        res = det.model.detect_batch([b[1] for b in buf], conf=det.conf, classes=[0])
        jobs = []
        for (f, img), d in zip(buf, res):
            if not len(d):
                continue
            if d.keypoints is None:
                d.keypoints = np.zeros((len(d), 17, 3), np.float32)
            small = [i for i in range(len(d)) if (d.xyxy[i, 3] - d.xyxy[i, 1]) < det.crop_below]
            if small:
                jobs.append((img, d, small))
        if jobs:
            det._crop_repose(jobs)
        for (f, img), d in zip(buf, res):
            persons[f] = [(d.xyxy[i].copy(), d.keypoints[i].copy()) for i in range(len(d))] if len(d) else []

    for a, b in ranges:
        buf = []
        for f, _, img in vr.frames(a, b):
            if f not in need_set:
                continue
            buf.append((f, img))
            if len(buf) >= batch:
                flush(buf)
                done += len(buf)
                buf = []
        if buf:
            flush(buf)
            done += len(buf)
        print(f"  {match.name}: {done}/{len(need)} frames", flush=True)

    def ball_at(f):
        if f in ball.index and isinstance(ball.at[f, "x"], (float, np.floating)) and np.isfinite(ball.at[f, "x"]):
            return float(ball.at[f, "x"]), float(ball.at[f, "y"])
        return None

    T = SIDE_WIN[1] - SIDE_WIN[0] + 1
    K, BL, HALF, LAB, FR = [], [], [], [], []
    for _, s in shots.iterrows():
        f = int(s.frame)
        bc = next((ball_at(f + d) for d in (0, -1, 1, -2, 2, -3, 3) if ball_at(f + d)), None)
        if bc is None or not persons.get(f):
            continue
        # hitter = person whose (slightly enlarged) box is nearest the ball at contact
        def dist(p):
            x0, y0, x1, y1 = p[0]
            w, h = x1 - x0, y1 - y0
            dx = max(x0 - 0.3 * w - bc[0], 0, bc[0] - x1 - 0.3 * w)
            dy = max(y0 - 0.3 * h - bc[1], 0, bc[1] - y1)
            return np.hypot(dx, dy) / max(h, 1)
        cand = sorted(persons[f], key=dist)
        if dist(cand[0]) > 1.0:
            continue
        box0 = cand[0][0]
        uv, z, _ = ground_pixel(box0, cand[0][1])
        g = cam.pixel_to_plane(uv[None], (0, 0, z))[0]
        if not np.isfinite(g).all():
            continue
        kseq = np.full((T, 17, 3), np.nan, np.float32)
        bseq = np.full((T, 2), np.nan, np.float32)
        # follow the hitter outwards from contact by box overlap
        for direction in (-1, 1):
            box = box0
            o = 0
            while SIDE_WIN[0] <= o <= SIDE_WIN[1]:
                ps = persons.get(f + o, [])
                if ps:
                    j = int(np.argmax([_iou(box, p[0]) for p in ps]))
                    if _iou(box, ps[j][0]) > 0.3:
                        box = ps[j][0]
                        kseq[o - SIDE_WIN[0]] = ps[j][1]
                bb = ball_at(f + o)
                if bb:
                    bseq[o - SIDE_WIN[0]] = bb
                o += direction
        K.append(kseq)
        BL.append(bseq)
        HALF.append(float(g[1] < 0))  # same convention as the pipeline: y < 0 half faces +y (away from camera)
        LAB.append(s.lab)
        FR.append(f)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{match.name}.npz", kps=np.array(K), ball=np.array(BL), near_half=np.array(HALF),
                        label=np.array(LAB), frame=np.array(FR))
    print(f"{match.name}: {len(LAB)} strokes ->", out / f"{match.name}.npz", pd.Series(LAB).value_counts().to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/datasets/pt100"))
    ap.add_argument("--out", default=str(ROOT / "data/datasets/stroke_side"))
    ap.add_argument("--matches", nargs="*", default=["2022_BCN_FinalF_1", "2022_BCN_FinalM_1"])
    ap.add_argument("--exclude", nargs="*", default=["2022_BCN_FinalM_1:0:5400"],
                    help="match:start:end ranges kept out (evaluation clips)")
    a = ap.parse_args()
    excl = {}
    for e in a.exclude or []:
        if e:
            n, s, t = e.split(":")
            excl.setdefault(n, []).append((int(s), int(t)))
    cfg = load_config()
    for m in a.matches:
        build(Path(a.data) / m, Path(a.out), excl.get(m, []), cfg)


if __name__ == "__main__":
    main()
