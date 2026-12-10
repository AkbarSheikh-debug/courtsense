"""CLI.

  python -m courtsense run VIDEO [--out DIR] [--start S] [--end S] [--render] [--stages a,b] [--force a,b]
                                 [--court-json court.json] [--rig RIG_ID] [--set key=value ...]
  python -m courtsense serve [--port 8000]
  python -m courtsense calibrate VIDEO --court-json court.json      (solve + print the camera)
"""
from __future__ import annotations

import argparse
import logging
import sys

import yaml


def _overrides(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        cur = out
        parts = k.split(".")
        for q in parts[:-1]:
            cur = cur.setdefault(q, {})
        cur[parts[-1]] = yaml.safe_load(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="courtsense")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("video")
    r.add_argument("--out")
    r.add_argument("--start", type=float, default=0.0)
    r.add_argument("--end", type=float)
    r.add_argument("--render", action="store_true")
    r.add_argument("--stages")
    r.add_argument("--force")
    r.add_argument("--court-json")
    r.add_argument("--rig")
    r.add_argument("--set", nargs="*", help="config overrides, e.g. pipeline.ball.backends=[roboflow]")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    c = sub.add_parser("calibrate")
    c.add_argument("video")
    c.add_argument("--court-json", required=True)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)

    if a.cmd == "run":
        from .config import load_config
        from .pipeline import Pipeline
        cfg = load_config(overrides=_overrides(a.set))
        p = Pipeline(a.video, a.out, cfg, a.start, a.end, court_json=a.court_json, rig=a.rig)
        out = p.run(a.stages.split(",") if a.stages else None, a.force.split(",") if a.force else None, a.render)
        print("artifacts:", out)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("web.server:app", host=a.host, port=a.port, log_level="info")
    elif a.cmd == "calibrate":
        from .calibrate.manual import load_court_json
        from .config import load_config
        from .court import PadelCourt
        cam, st = load_court_json(a.court_json, PadelCourt(load_config()))
        print(cam.to_dict())
        print("rmse px:", st["rmse_px"])


if __name__ == "__main__":
    main()
