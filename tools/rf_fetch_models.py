"""Download trained Roboflow Universe padel models as ONNX for local GPU inference.

Usage: python tools/rf_fetch_models.py [--only name ...]
Writes models/roboflow/<name>/{weights.onnx, environment.json, meta.json}.
All source projects are CC BY 4.0 (see data/raw/roboflow/LICENSES.md) - credit the authors.
Reads ROBOFLOW_API_KEY from .env (never printed or stored next to the weights).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# name -> (workspace/project, version, role)
MODELS = {
    "wpt_objects":   ("yolo-data-labeling/padel-wpt-10videos", 11, "player/ball/racket/net/serve-line detector (mAP50 89.9)"),
    "insights_objects": ("perso-ayjgj/paddle-insights", 2, "player/ball/racket/net/serve-line detector (mAP50 85.5)"),
    "court_corners": ("luffy-ivkp7/padel_court-k0xne", 1, "court corner segmentation LL/LR/UL/UR (mAP50 99.5)"),
    "rocktail_ball": ("rocktail/padel-bx8vs", 1, "single-class padel detector (mAP50 99.3)"),
    "ball_nhn":      ("nicolai-hoirup-nielsen/padel-qkqun", 1, "ball detector (mAP50 75.8)"),
    "ball_awecesar": ("awecesar/padel-ball-detection-i1vvv", 3, "ball detector (mAP50 59.8)"),
    "players_gp":    ("giuseppe-paolini-xj6ip/padel-players-detection-on-yolov4-tiny", 1, "ball/player detector (mAP50 67.5)"),
}


def fetch(name, slug, version, role, key, dst_root):
    proj = slug.split("/")[1]
    r = requests.get(f"https://api.roboflow.com/ort/{proj}/{version}",
                     params={"api_key": key, "nocache": "true", "device": "courtsense", "dynamic": "true"},
                     timeout=60)
    if r.status_code != 200:
        print(f"[{name}] HTTP {r.status_code}")
        return False
    ort = r.json().get("ort", {})
    if not ort.get("model"):
        print(f"[{name}] no ONNX weights offered")
        return False
    d = dst_root / name
    d.mkdir(parents=True, exist_ok=True)
    for fn, url in (("weights.onnx", ort["model"]), ("environment.json", ort.get("environment"))):
        if not url:
            continue
        with requests.get(url, stream=True, timeout=300) as resp:
            resp.raise_for_status()
            with open(d / fn, "wb") as f:
                for chunk in resp.iter_content(1 << 20):
                    f.write(chunk)
    meta = {k: ort.get(k) for k in ("name", "type", "modelType", "classes", "colors")}
    meta.update({"source": f"https://universe.roboflow.com/{slug}/model/{version}", "version": version,
                 "role": role, "license": "CC BY 4.0"})
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{name}] ok  {meta['modelType']}  classes={meta['classes']}  "
          f"{(d / 'weights.onnx').stat().st_size / 1e6:.1f} MB")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        sys.exit("ROBOFLOW_API_KEY missing in .env")
    dst = ROOT / "models" / "roboflow"
    for name, (slug, ver, role) in MODELS.items():
        if a.only and name not in a.only:
            continue
        try:
            fetch(name, slug, ver, role, key, dst)
        except Exception as e:  # keep going on one failure
            print(f"[{name}] failed: {e}")


if __name__ == "__main__":
    main()
