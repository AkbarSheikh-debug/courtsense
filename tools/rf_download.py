"""Download the selected Roboflow Universe padel datasets (latest version, YOLO format).

Usage: python tools/rf_download.py [slug ...]   (default: all in SELECTED)
Skips projects with no exportable version and ones already downloaded.
Writes data/raw/roboflow/<workspace>__<project>/ and a LICENSES.md for attribution (CC BY 4.0).
"""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from roboflow import Roboflow

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
OUT = ROOT / "data/raw/roboflow"
info = json.loads((OUT / "inspect.json").read_text())

# role -> slugs
SELECTED = {
    "ball": ["awecesar/padel-ball-detection-i1vvv", "padel-ll7pp/padel-dataset",
             "padel-rbqpp/padel-detection-5", "padel1/padel-tennis-ball-detection-1hz4l",
             "tennisballs/padel-balls", "nicolai-hoirup-nielsen/padel-qkqun",
             "padel-analyzer/padel-balls-6lp8r"],
    "players_objects": ["yolo-data-labeling/padel-wpt-10videos", "perso-ayjgj/paddle-insights",
                        "kayenga-campos/padel-tracking-objects",
                        "giuseppe-paolini-xj6ip/padel-players-detection-on-yolov4-tiny"],
    "court": ["general-pmycw/padel_court_keypoints", "plaimaker/padel-specific-key-point",
              "luffy-ivkp7/padel_court-k0xne"],
    "shots": ["sqqa/padel-ball-hit-2lmfn", "janiek/padel-yxkac"],
}

slugs = sys.argv[1:] or [s for v in SELECTED.values() for s in v]
role_of = {s: r for r, v in SELECTED.items() for s in v}
log = []
for slug in slugs:
    ws, proj = slug.split("/")
    d = info.get(slug, {})
    vers = d.get("versions") or []
    dest = OUT / f"{ws}__{proj}"
    if (dest / "data.yaml").exists() or (dest / "_DONE").exists():
        print("skip (done)", slug); continue
    if not vers:
        print("NO EXPORTABLE VERSION", slug); log.append((slug, "no-version")); continue
    # latest version number = last path segment of the version id
    vnum = max(int(v["id"].split("/")[-1]) for v in vers)
    fmt = "folder" if d.get("type") == "classification" else "yolov8"
    print(f"downloading {slug} v{vnum} ({fmt}) ...", flush=True)
    try:
        ver = rf.workspace(ws).project(proj).version(vnum)
        ver.download(fmt, location=str(dest), overwrite=False)
        (dest / "_DONE").write_text("ok")
        log.append((slug, f"ok v{vnum}"))
    except Exception as e:
        print("FAILED", slug, repr(e)[:200]); log.append((slug, f"failed: {e!r}"[:160]))

with open(OUT / "LICENSES.md", "w", encoding="utf-8") as f:
    f.write("# Roboflow Universe datasets used (all CC BY 4.0 per API; credit the authors)\n\n")
    for s in sum(SELECTED.values(), []):
        d = info.get(s, {})
        f.write(f"- [{role_of[s]}] https://universe.roboflow.com/{s} — {d.get('license')}, "
                f"{d.get('images')} imgs, classes {list((d.get('classes') or {}).keys())[:10]}\n")
print("\nSUMMARY"); [print(" ", s, "->", r) for s, r in log]
