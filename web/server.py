"""CourtSense web backend (FastAPI).

  python -m courtsense serve      -> http://127.0.0.1:8000

Jobs run one at a time on a worker thread (one GPU); progress is streamed with Server-Sent Events.
Matches are the folders in artifacts/. Corrections (rally winner, shot type) are stored in
artifacts/<match>/overrides.json and only the downstream stages are recomputed.
"""
from __future__ import annotations

import asyncio
import json
import logging
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from courtsense.config import ROOT, load_config
from courtsense.court import PadelCourt
from courtsense.io.video import VideoReader

log = logging.getLogger("courtsense.web")
ART = ROOT / "artifacts"
UPLOADS = ROOT / "data" / "uploads"
STATIC = Path(__file__).parent / "static"
ART.mkdir(exist_ok=True)
UPLOADS.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="CourtSense")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

JOBS: dict[str, dict] = {}
JOB_Q: "queue.Queue[str]" = queue.Queue()


# ----------------------------------------------------------------------------- worker
def _worker():
    while True:
        jid = JOB_Q.get()
        job = JOBS[jid]
        job["status"] = "running"
        job["started"] = time.time()

        def prog(stage, frac, msg):
            job.update(stage=stage, frac=frac, msg=msg)
            job["log"].append({"t": round(time.time() - job["started"], 1), "stage": stage, "frac": round(frac, 3),
                               "msg": msg})
            job["log"] = job["log"][-200:]

        try:
            if job.get("clip"):
                _render_clip(job)
            else:
                from courtsense.pipeline import Pipeline
                cfg = load_config(overrides=job.get("overrides"))
                p = Pipeline(job["video"], ART / job["match"], cfg, job.get("start", 0.0), job.get("end"),
                             progress=prog, rig=job.get("rig"))
                p.run(job.get("stages"), job.get("force"), job.get("render", False))
            job["status"] = "done"
        except Exception as e:
            job["status"] = "error"
            job["error"] = f"{e}"
            job["trace"] = traceback.format_exc()
            log.exception("job %s failed", jid)
        finally:
            job["finished"] = time.time()


threading.Thread(target=_worker, daemon=True).start()


def submit(match: str, video: str, **kw) -> str:
    jid = uuid.uuid4().hex[:10]
    JOBS[jid] = {"id": jid, "match": match, "video": video, "status": "queued", "stage": "", "frac": 0.0, "msg": "",
                 "log": [], "created": time.time(), **kw}
    JOB_Q.put(jid)
    return jid


# ----------------------------------------------------------------------------- helpers
def _match_dir(mid: str) -> Path:
    d = (ART / mid).resolve()
    if ART.resolve() not in d.parents or not d.exists():
        raise HTTPException(404, "match not found")
    return d


def _manifest(d: Path) -> dict:
    p = d / "manifest.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _video_of(d: Path) -> str:
    v = _manifest(d).get("meta", {}).get("video")
    if not v or not Path(v).exists():
        raise HTTPException(404, "video missing")
    return v


# ----------------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- matches
@app.get("/api/matches")
def list_matches():
    out = []
    for d in sorted(ART.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        m = _manifest(d)
        meta = m.get("meta", {})
        jobs = [j for j in JOBS.values() if j["match"] == d.name and j["status"] in ("queued", "running")]
        summ = {}
        if (d / "analytics.json").exists():
            try:
                an = json.loads((d / "analytics.json").read_text())
                summ = {"rallies": (an.get("rallies") or {}).get("count"),
                        "shots": sum((p or {}).get("shots_total") or 0 for p in (an.get("players") or {}).values()),
                        "fastest_kmh": (an.get("ball") or {}).get("fastest_shot_kmh")}
            except Exception:  # noqa: BLE001 - a half-written file must not break the list
                summ = {}
        fps = meta.get("fps") or 30
        out.append({"id": d.name, "name": meta.get("name", d.name), "duration_s": meta.get("duration_s"),
                    "start_frame": meta.get("start_frame", 0), "end_frame": meta.get("end_frame"), "fps": fps,
                    "analysed_s": ((meta.get("end_frame") or 0) - (meta.get("start_frame") or 0)) / fps if meta.get("end_frame") else None,
                    "summary": summ,
                    "created": meta.get("created"), "ready": (d / "match.json").exists(),
                    "stages": list(m.get("stages", {}).keys()), "job": jobs[0]["id"] if jobs else None,
                    "has_overlay": (d / "overlay.mp4").exists()})
    return out


@app.post("/api/matches")
async def create_match(file: UploadFile = File(...), start: float = Form(0.0), end: float | None = Form(None),
                       render: bool = Form(False), rig: str | None = Form(None)):
    stem = Path(file.filename or "match.mp4").stem.replace(" ", "_")[:60]
    mid = f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    dst = UPLOADS / f"{mid}{Path(file.filename or '.mp4').suffix or '.mp4'}"
    with open(dst, "wb") as f:
        while chunk := await file.read(1 << 22):
            f.write(chunk)
    (ART / mid).mkdir(parents=True, exist_ok=True)
    jid = submit(mid, str(dst), start=start, end=end, render=render, rig=rig or None)
    return {"id": mid, "job": jid}


@app.post("/api/matches/from_path")
async def create_from_path(req: Request):
    """Analyse a video already on this machine (no upload): {"path": ..., "start": s, "end": s}."""
    b = await req.json()
    p = Path(b["path"])
    if not p.exists():
        raise HTTPException(400, "path not found")
    mid = b.get("id") or f"{p.stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    (ART / mid).mkdir(parents=True, exist_ok=True)
    jid = submit(mid, str(p), start=b.get("start", 0.0), end=b.get("end"), render=b.get("render", False), rig=b.get("rig"))
    return {"id": mid, "job": jid}


@app.delete("/api/matches/{mid}")
def delete_match(mid: str):
    d = _match_dir(mid)
    shutil.rmtree(d)
    return {"ok": True}


@app.get("/api/matches/{mid}/match.json")
def match_json(mid: str):
    d = _match_dir(mid)
    p = d / "match.json"
    if not p.exists():
        raise HTTPException(404, "not processed yet")
    return FileResponse(p, media_type="application/json")


@app.get("/api/matches/{mid}/chunks/{k}.json")
def chunk(mid: str, k: int):
    p = _match_dir(mid) / "chunks" / f"{k}.json"
    if not p.exists():
        return JSONResponse({})
    return FileResponse(p, media_type="application/json")


@app.get("/api/matches/{mid}/video")
def video(mid: str):
    return FileResponse(_video_of(_match_dir(mid)), media_type="video/mp4")


@app.get("/api/matches/{mid}/overlay.mp4")
def overlay(mid: str):
    p = _match_dir(mid) / "overlay.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/matches/{mid}/frame/{n}.jpg")
def frame(mid: str, n: int):
    img = VideoReader(_video_of(_match_dir(mid))).read(n)
    if img is None:
        raise HTTPException(404)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.get("/api/matches/{mid}/export/{name}")
def export(mid: str, name: str):
    d = _match_dir(mid)
    allowed = {"analytics.json", "events.parquet", "shots.parquet", "players_smooth.parquet", "ball3d.parquet",
               "ball2d.parquet", "rallies.json", "camera.json", "match.json", "pose3d.parquet"}
    if name.endswith(".csv") and name[:-4] + ".parquet" in allowed and (d / (name[:-4] + ".parquet")).exists():
        # spreadsheet-friendly copy of a table (list columns such as keypoints are stringified)
        df = pd.read_parquet(d / (name[:-4] + ".parquet"))
        for c in df.columns:
            if df[c].dtype == object and len(df) and isinstance(df[c].iat[0], (list, np.ndarray)):
                df[c] = df[c].map(lambda v: " ".join(f"{x:.2f}" for x in v))
        return Response(df.to_csv(index=False), media_type="text/csv",
                        headers={"content-disposition": f'attachment; filename="{mid}_{name}"'})
    if name not in allowed or not (d / name).exists():
        raise HTTPException(404)
    return FileResponse(d / name, filename=f"{mid}_{name}")


# ----------------------------------------------------------------------------- jobs
@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)
    return {k: v for k, v in JOBS[jid].items() if k != "trace"}


@app.get("/api/jobs/{jid}/stream")
async def job_stream(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)

    async def gen():
        last = None
        while True:
            j = JOBS[jid]
            snap = json.dumps({k: j.get(k) for k in ("status", "stage", "frac", "msg", "error", "match")})
            if snap != last:
                yield f"data: {snap}\n\n"
                last = snap
            if j["status"] in ("done", "error"):
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ----------------------------------------------------------------------------- calibration
@app.get("/api/court")
def court_model():
    c = PadelCourt(load_config())
    return {**c.to_json(), "wireframe": [[a.tolist(), b.tolist()] for a, b in c.wireframe()]}


@app.post("/api/matches/{mid}/calibration")
async def set_calibration(mid: str, req: Request):
    """Body: {"points": {keypoint: [u, v]}, "width": W, "height": H, "rerun": true}"""
    d = _match_dir(mid)
    b = await req.json()
    from courtsense.calibrate.manual import calibrate_from_points
    try:
        cam, st = calibrate_from_points(b["points"], int(b["width"]), int(b["height"]), PadelCourt(load_config()))
    except Exception as e:
        raise HTTPException(400, str(e))
    (d / "court.json").write_text(json.dumps({"points": b["points"], "width": b["width"], "height": b["height"]}))
    out = {"rmse_px": st["rmse_px"], "per_point_px": dict(zip(st["names"], st["per_point_px"])),
           "camera": cam.to_dict()}
    if b.get("rerun", True):
        meta = _manifest(d).get("meta", {})
        out["job"] = submit(mid, _video_of(d), start=meta.get("start_frame", 0) / max(1, meta.get("fps", 30)),
                            end=(meta.get("end_frame") or 0) / max(1, meta.get("fps", 30)) or None)
    return out


@app.post("/api/matches/{mid}/calibration/preview")
async def preview_calibration(mid: str, req: Request):
    """Solve without saving: returns the projected wireframe so the UI can show the fit live."""
    b = await req.json()
    from courtsense.calibrate.manual import calibrate_from_points
    court = PadelCourt(load_config())
    try:
        cam, st = calibrate_from_points(b["points"], int(b["width"]), int(b["height"]), court)
    except Exception as e:
        raise HTTPException(400, str(e))
    segs = []
    import numpy as np
    for a, c in court.wireframe():
        pts = a[None] + (c - a)[None] * np.linspace(0, 1, 20)[:, None]
        uv = cam.project(pts)
        segs.append([[None if not np.isfinite(v) else round(float(v), 1) for v in p] for p in uv])
    return {"rmse_px": st["rmse_px"], "per_point_px": dict(zip(st["names"], st["per_point_px"])), "segments": segs,
            "camera_height_m": st["camera_height_m"]}


# ----------------------------------------------------------------------------- display names
_NAME_KEYS = {"players": ("A1", "A2", "B1", "B2"), "teams": ("A", "B")}


@app.get("/api/matches/{mid}/names")
def get_names(mid: str):
    p = _match_dir(mid) / "names.json"
    return json.loads(p.read_text()) if p.exists() else {"players": {}, "teams": {}}


@app.post("/api/matches/{mid}/names")
async def set_names(mid: str, req: Request):
    """Body: {"players": {"A1": "Lebrón", ...}, "teams": {"A": "LEB / GAL"}} - display only, nothing is recomputed."""
    b = await req.json()
    out = {g: {k: str(v).strip()[:28] for k, v in (b.get(g) or {}).items() if k in keys and str(v).strip()}
           for g, keys in _NAME_KEYS.items()}
    (_match_dir(mid) / "names.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


# ----------------------------------------------------------------------------- corrections
@app.post("/api/matches/{mid}/corrections")
async def corrections(mid: str, req: Request):
    """Body: {"rallies": {id: {"winner": "A"|"B", "reason": ...}}, "shots": {frame: "bandeja"}}"""
    d = _match_dir(mid)
    b = await req.json()
    p = d / "overrides.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    for k in ("rallies", "shots"):
        cur.setdefault(k, {}).update({str(kk): vv for kk, vv in (b.get(k) or {}).items()})
    p.write_text(json.dumps(cur, indent=2))
    meta = _manifest(d).get("meta", {})
    fps = max(1, meta.get("fps", 30))
    jid = submit(mid, _video_of(d), start=meta.get("start_frame", 0) / fps,
                 end=(meta.get("end_frame") or 0) / fps or None, stages=["ingest", "rallies", "analytics", "bundle"])
    return {"ok": True, "job": jid}


# ----------------------------------------------------------------------------- clips
@app.get("/api/matches/{mid}/clips")
def clips(mid: str, player: str | None = None, shot: str | None = None, team: str | None = None,
          min_speed: float | None = None, pad_before: float = 2.0, pad_after: float = 2.0):
    d = _match_dir(mid)
    m = json.loads((d / "match.json").read_text())
    fps = m["fps"]
    out = []
    for s in m["shots"]:
        if player and s.get("player") != player:
            continue
        if team and s.get("team") != team:
            continue
        if shot and s.get("shot") != shot and shot not in (s.get("modifiers") or ""):
            continue
        if min_speed and (s.get("speed_kmh") or 0) < min_speed:
            continue
        f = s["frame"]
        out.append({"frame": f, "t0": max(0, f / fps - pad_before), "t1": f / fps + pad_after, "player": s.get("player"),
                    "shot": s.get("shot"), "speed_kmh": s.get("speed_kmh"), "rally": s.get("rally")})
    return out


@app.post("/api/matches/{mid}/clips/export")
async def export_clips(mid: str, req: Request):
    """Body: {"clips": [{"t0":..,"t1":..}], "overlay": true} -> job rendering one MP4 reel."""
    d = _match_dir(mid)
    b = await req.json()
    jid = submit(mid, _video_of(d), stages=[], clip={"clips": b["clips"], "overlay": b.get("overlay", True),
                                                     "out": f"reel_{int(time.time())}.mp4"})
    return {"job": jid, "file": JOBS[jid]["clip"]["out"]}


@app.get("/api/matches/{mid}/reels/{name}")
def reel(mid: str, name: str):
    p = _match_dir(mid) / "reels" / name
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


def _render_clip(job):
    from courtsense.io.video import VideoReader as VR
    from courtsense.io.video import VideoWriter
    d = ART / job["match"]
    (d / "reels").mkdir(exist_ok=True)
    src = d / "overlay.mp4" if job["clip"].get("overlay") and (d / "overlay.mp4").exists() else Path(job["video"])
    vr = VR(src)
    meta = _manifest(d).get("meta", {})
    off = meta.get("start_frame", 0) if src.name == "overlay.mp4" else 0
    with VideoWriter(d / "reels" / job["clip"]["out"], vr.fps, vr.width, vr.height) as vw:
        for k, c in enumerate(job["clip"]["clips"]):
            a, b = int(c["t0"] * vr.fps) - off, int(c["t1"] * vr.fps) - off
            for _, _, img in vr.frames(max(0, a), max(0, b)):
                vw.write(img)
            job.update(stage="clips", frac=(k + 1) / len(job["clip"]["clips"]), msg=f"clip {k + 1}")
