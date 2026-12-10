"""Inspect Roboflow Universe projects via the API (metadata only, no downloads).

Usage: python tools/rf_inspect.py            -> writes data/raw/roboflow/inspect.json
Reads ROBOFLOW_API_KEY from .env (never printed).
"""
import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
KEY = os.environ.get("ROBOFLOW_API_KEY")
if not KEY:
    sys.exit("ROBOFLOW_API_KEY missing in .env")

# workspace/project slugs taken from the Universe URLs found in search
PROJECTS = [
    "awecesar/padel-ball-detection-i1vvv",
    "sqqa/padel-ball-hit-2lmfn",
    "padel-ll7pp/padel-dataset",
    "padel1/padel-tennis-ball-detection-1hz4l",
    "padel-analyzer/padel-balls-6lp8r",
    "tennisballs/padel-balls",
    "nicolai-hoirup-nielsen/padel-qkqun",
    "kayenga-campos/padel-tracking-objects",
    "giuseppe-paolini-xj6ip/padel-players-detection-on-yolov4-tiny",
    "padel-msqfg/players-thays",
    "rocktail/padel-bx8vs",
    "general-pmycw/padel_court_keypoints",
    "plaimaker/padel-specific-key-point",
    "luffy-ivkp7/padel_court-k0xne",
    "perso-ayjgj/paddle-insights",
    "padel-py9ll/padel-pose-estimation",
    "yolo-data-labeling/padel-wpt-10videos",
    "janiek/padel-yxkac",
    "padelytixs-workspace/padel-tracking",
    "padel-rbqpp/padel-detection-5",
]

out = {}
for slug in PROJECTS:
    ws, proj = slug.split("/")
    url = f"https://api.roboflow.com/{ws}/{proj}"
    try:
        r = requests.get(url, params={"api_key": KEY}, timeout=30)
    except Exception as e:  # network
        out[slug] = {"error": str(e)}
        print(f"{slug:70s} ERROR {e}")
        continue
    if r.status_code != 200:
        out[slug] = {"error": f"HTTP {r.status_code}", "body": r.text[:200]}
        print(f"{slug:70s} HTTP {r.status_code}")
        continue
    j = r.json()
    p = j.get("project", {})
    versions = j.get("versions", [])
    info = {
        "type": p.get("type"),
        "images": p.get("images"),
        "unannotated": p.get("unannotated"),
        "classes": p.get("classes"),
        "license": p.get("license"),
        "n_versions": len(versions),
        "versions": [
            {"id": v.get("id"), "images": v.get("images"),
             "splits": v.get("splits")} for v in versions[:6]
        ],
    }
    out[slug] = info
    cls = list((p.get("classes") or {}).keys())
    print(f"{slug:70s} {p.get('type'):18s} imgs={p.get('images')} "
          f"lic={p.get('license')} classes={cls[:8]} versions={len(versions)}")

dest = ROOT / "data/raw/roboflow/inspect.json"
dest.write_text(json.dumps(out, indent=2))
print("saved", dest)
