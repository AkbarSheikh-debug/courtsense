"""Find which Roboflow Universe padel projects have a *trained* model version (hosted inference).

Usage: python tools/rf_models.py   -> writes data/raw/roboflow/models.json
Also tries to fetch downloadable weights (only possible for some versions; most Universe
models are hosted-inference only).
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

sys.path.insert(0, str(Path(__file__).parent))
from rf_inspect import PROJECTS  # noqa: E402  (same slug list)

EXTRA = [
    "padel-court-detection/padel-court-keypoints",
    "padel-ai/padel-court",
    "padelvision/padel-ball",
]


def main():
    out = {}
    for slug in list(dict.fromkeys(PROJECTS + EXTRA)):
        ws, proj = slug.split("/")
        try:
            r = requests.get(f"https://api.roboflow.com/{ws}/{proj}", params={"api_key": KEY}, timeout=30)
        except Exception as e:
            print(slug, "ERR", e)
            continue
        if r.status_code != 200:
            print(slug, "HTTP", r.status_code)
            continue
        j = r.json()
        ptype = j.get("project", {}).get("type")
        trained = []
        for v in j.get("versions", []):
            m = v.get("model")
            if m:
                trained.append({
                    "version": v["id"].split("/")[-1],
                    "id": v["id"],
                    "type": ptype,
                    "map": m.get("map"), "precision": m.get("precision"), "recall": m.get("recall"),
                    "model_type": m.get("modelType") or m.get("type"),
                    "endpoint": m.get("endpoint"),
                    "classes": list((v.get("classes") or {}).keys()),
                })
        out[slug] = trained
        print(f"{slug:70s} type={ptype} trained={[(t['version'], t['map'], t['model_type']) for t in trained]}")
    dst = ROOT / "data/raw/roboflow/models.json"
    dst.write_text(json.dumps(out, indent=2))
    print("wrote", dst)


if __name__ == "__main__":
    main()
