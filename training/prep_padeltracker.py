"""PadelTracker100 (Zenodo 14653706, CC BY 4.0) -> our gold/training format.

  python training/prep_padeltracker.py   -> data/datasets/pt100/<match>/
      ball.csv     frame,x,y,vis   (vis: visible | unknown; unlabelled frames are NOT 'absent')
      shots.csv    frame,start,end,shot   (one row per labelled stroke run; frame = run centre)
      players.parquet  frame,gid,x1,y1,x2,y2,kps   (from the pose json, if present)
      meta.json    video path, size, fps, court ROI (auto calibration), shot-label range
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data/raw/padeltracker100"
OUT = ROOT / "data/datasets/pt100"
MATCHES = ["2022_BCN_FinalF_1", "2022_BCN_FinalM_1"]


def extract():
    z = RAW / "padel-data-labels.zip"
    with zipfile.ZipFile(z) as zz:
        for n in zz.namelist():
            dst = RAW / n
            if n.endswith("/") or (dst.exists() and dst.stat().st_size == zz.getinfo(n).file_size):
                continue
            print("extracting", n)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zz.open(n) as src, open(dst, "wb") as f:
                while chunk := src.read(1 << 24):
                    f.write(chunk)


def frame_of(fn: str) -> int:
    return int(fn.split("_")[1].split(".")[0])


def ball_csv(match: str, n_frames: int) -> pd.DataFrame:
    j = json.load(open(RAW / "labels" / f"{match}_ball.json"))
    img = {i["id"]: frame_of(i["file_name"]) for i in j["images"]}
    rows = {}
    for a in j["annotations"]:
        if a["category_id"] != 1:
            continue
        x, y, w, h = a["bbox"]
        rows[img[a["image_id"]]] = (x + w / 2, y + h / 2)
    df = pd.DataFrame({"frame": np.arange(n_frames)})
    df["x"] = df.frame.map(lambda f: rows.get(f, (np.nan, np.nan))[0])
    df["y"] = df.frame.map(lambda f: rows.get(f, (np.nan, np.nan))[1])
    df["vis"] = np.where(df.x.notna(), "visible", "unknown")
    return df


def shots_csv(match: str) -> tuple[pd.DataFrame, tuple[int, int]]:
    s = pd.read_csv(RAW / "labels" / f"{match}_shots.csv", sep=";")
    s["f"] = s.file_name.map(frame_of)
    rng = (int(s.f.min()), int(s.f.max()))
    x = s[s.has_shot == 1].sort_values("f")
    runs = ((x.f.diff() != 1) | (x.category != x.category.shift())).cumsum()
    r = x.groupby(runs).agg(start=("f", "min"), end=("f", "max"), shot=("category", "first")).reset_index(drop=True)
    r["frame"] = ((r.start + r.end) / 2).round().astype(int)
    r["shot"] = r.shot.str.lower()
    return r[["frame", "start", "end", "shot"]], rng


def players(match: str) -> pd.DataFrame:
    p = RAW / "labels" / f"{match}_pose.json"
    if not p.exists():
        return pd.DataFrame()
    j = json.load(open(p))
    img = {i["id"]: frame_of(i["file_name"]) for i in j["images"]}
    cats = {c["id"]: c["name"] for c in j["categories"]}
    rows = []
    for a in j["annotations"]:
        x, y, w, h = a["bbox"]
        gid = a.get("track_id") or a.get("attributes", {}).get("track_id") or a.get("attributes", {}).get("player") \
            or cats.get(a["category_id"], str(a["category_id"]))
        rows.append({"frame": img[a["image_id"]], "gid": str(gid), "x1": x, "y1": y, "x2": x + w, "y2": y + h,
                     "kps": a.get("keypoints", [])})
    return pd.DataFrame(rows)


def main():
    extract()
    from courtsense.ball.detect import court_roi
    from courtsense.calibrate.auto import calibrate_from_frames
    from courtsense.config import load_config, resolve_model_path
    from courtsense.court import PadelCourt
    from courtsense.io.video import VideoReader
    from courtsense.models.detectors import OnnxYolo
    cfg = load_config()
    court = PadelCourt(cfg)
    cm = OnnxYolo(resolve_model_path(cfg["pipeline"]["calibration"]["auto_model"]))
    for m in MATCHES:
        vid = RAW / f"{m}.mp4"
        if not vid.exists():
            print("missing video", vid)
            continue
        out = OUT / m
        out.mkdir(parents=True, exist_ok=True)
        vr = VideoReader(vid)
        b = ball_csv(m, vr.n_frames)
        b.to_csv(out / "ball.csv", index=False)
        sh, rng = shots_csv(m)
        sh.to_csv(out / "shots.csv", index=False)
        pl = players(m)
        if len(pl):
            pl.to_parquet(out / "players.parquet", index=False)
        frames = [img for _, img in vr.sample(15)]
        cam, info = calibrate_from_frames(frames, cm, court, None, True)
        roi = court_roi(cam, court) if cam is not None else (0, 0, vr.width, vr.height)
        if cam is not None:
            cam.save(out / "camera.json")
        meta = {"video": str(vid), "width": vr.width, "height": vr.height, "fps": vr.fps, "n_frames": vr.n_frames,
                "roi": list(roi), "shot_label_range": list(rng), "calibration": info,
                "ball_labelled_frames": int((b.vis == "visible").sum()), "shots": int(len(sh)),
                "players_rows": int(len(pl))}
        (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        print(m, {k: v for k, v in meta.items() if k != "calibration"}, "rmse", info.get("rmse_px"))


if __name__ == "__main__":
    main()
