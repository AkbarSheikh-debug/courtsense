"""CourtSense pipeline: video -> calibrated camera -> players -> ball 2D -> events -> ball 3D -> 3D bodies
-> rallies & score -> shots -> analytics -> (overlay MP4) -> web bundle.

Every stage writes artifacts/<match>/<stage>.* and records an input hash in manifest.json, so a
re-run only recomputes what changed (e.g. a corrected calibration re-runs everything downstream,
a corrected rally winner only re-runs rallies/shots/analytics).
"""
from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .camera import Camera
from .config import ROOT, load_config, resolve_model_path
from .court import PadelCourt
from .io.artifacts import Artifacts, file_hash
from .io.video import VideoReader

log = logging.getLogger("courtsense")
STAGES = ["ingest", "calibrate", "players", "ball", "events", "ball3d", "pose3d", "masks", "rallies", "analytics",
          "bundle", "render"]


class Pipeline:
    def __init__(self, video: str | Path, out_dir: str | Path | None = None, cfg=None, start_s: float = 0.0,
                 end_s: float | None = None, progress: Callable | None = None, court_json: str | None = None,
                 rig: str | None = None):
        self.video = str(Path(video).resolve())
        self.cfg = cfg or load_config()
        name = Path(video).stem
        self.art = Artifacts(out_dir or ROOT / "artifacts" / name)
        self.court = PadelCourt(self.cfg)
        self.vr = VideoReader(self.video)
        self.fps = self.vr.fps
        self.f0 = int(start_s * self.fps)
        self.f1 = int(end_s * self.fps) if end_s else self.vr.n_frames
        self.f1 = min(self.f1, self.vr.n_frames)
        self._progress = progress
        self.court_json = court_json
        self.rig = rig
        import torch
        self.device = "cuda" if (self.cfg["pipeline"].get("device", "cuda") == "cuda" and torch.cuda.is_available()) else "cpu"
        self.cam: Camera | None = None
        self.hashes: dict[str, str] = {}
        self.outs: dict[str, str] = {}

    # ------------------------------------------------------------------ helpers
    def progress(self, stage: str, frac: float, msg: str = ""):
        if self._progress:
            self._progress(stage, float(np.clip(frac, 0, 1)), msg)
        if msg:
            log.info("[%s] %3.0f%% %s", stage, 100 * frac, msg)

    def frames(self, step: int = 1):
        valid = self.valid_mask()
        for idx, t, img in self.vr.frames(self.f0, self.f1, step=step, max_side=self.cfg["pipeline"]["ingest"].get("max_side", 0)):
            if valid is not None and not valid[idx]:
                continue
            yield idx, t, img

    def valid_mask(self):
        mv = self.art.read_json("main_view")
        if not mv:
            return None
        m = np.ones(self.vr.n_frames, bool)
        for a, b in mv.get("invalid", []):
            m[a:b] = False
        return m

    def _stage(self, name: str, deps: list[str], extra) -> tuple[bool, str]:
        inputs = {"deps": {d: self.outs.get(d) for d in deps}, "extra": extra, "range": [self.f0, self.f1],
                  "video": file_hash(self.video), "v": 3}
        h = self.art.stage_hash(name, inputs)
        self.hashes[name] = h
        fresh = self.art.is_fresh(name, h)
        # output id: changes whenever the stage actually re-runs, so dependents re-run too
        self.outs[name] = self.art.manifest["stages"].get(name, {}).get("out", h) if fresh else h
        return fresh, h

    # ------------------------------------------------------------------ stages
    def run(self, stages: list[str] | None = None, force: list[str] | None = None, render: bool = False):
        todo = stages or [s for s in STAGES if s != "render" or render]
        force = set(force or [])
        t_all = time.time()
        for s in STAGES:
            if s not in todo and s != "ingest":
                # still compute the hash chain so downstream freshness checks work
                self._stage(s, *self._deps(s))
                if s == "calibrate" and self.cam is None and self.art.exists("camera.json"):
                    self.cam = Camera.load(self.art.path("camera.json"))
                continue
            fresh, h = self._stage(s, *self._deps(s))
            if s == "calibrate" and fresh and self.art.exists("camera.json") and s not in force:
                self.cam = Camera.load(self.art.path("camera.json"))
            if fresh and s not in force and s != "ingest":
                self.progress(s, 1.0, "cached")
                continue
            t = time.time()
            self.progress(s, 0.0, "start")
            info = getattr(self, f"stage_{s}")() or {}
            info["seconds"] = round(time.time() - t, 1)
            info["out"] = h if s == "ingest" else self.art.stage_hash(s, [h, time.time()])
            self.outs[s] = info["out"]
            self.art.mark(s, h, info)
            self.progress(s, 1.0, f"done in {info['seconds']} s")
        self.art.set_meta(total_seconds=round(time.time() - t_all, 1))
        return self.art.root

    def _ball_model_hashes(self):
        from .ball.detect import active_ball_models
        return [[n, file_hash(p)] for n, p in active_ball_models(self.cfg)]

    @staticmethod
    def _cal_key(cal):
        # the own court-seg model only runs when the Roboflow court model is absent: keep it out of the key otherwise
        if resolve_model_path(cal.get("auto_model")) is not None:
            return {k: v for k, v in cal.items() if k != "seg_model"}
        return {**cal, "seg_hash": file_hash(resolve_model_path(cal.get("seg_model")))}

    def _deps(self, s):
        pc = self.cfg["pipeline"]
        mh = lambda k: file_hash(resolve_model_path(k))  # noqa: E731
        return {
            "ingest": ([], {}),
            "calibrate": (["ingest"], {"cal": self._cal_key(pc["calibration"]), "court_json": file_hash(self.court_json) if self.court_json
                                       else file_hash(self.art.path("court.json")), "rig": self.rig}),
            "players": (["calibrate"], {"p": {k: v for k, v in pc["players"].items() if not k.startswith("seg_")}}),  # seg_* only feed masks
            "ball": (["calibrate"], {"b": pc["ball"], "m": self._ball_model_hashes(),
                                     "t": pc["tracking_ball"]}),
            "events": (["ball", "players"], {"e": pc["events"]}),
            "ball3d": (["events"], {"ball": self.cfg.get("ball"), "b3": pc.get("ball3d"), "mh": (pc.get("events") or {}).get("merge_hits_s")}),
            "pose3d": (["players"], {"p": pc["pose3d"]}),
            "masks": (["players"], {"m": mh(pc["players"].get("seg_model")), "sz": pc["players"].get("seg_imgsz")}),
            "rallies": (["ball3d", "pose3d"], {"s": pc["shots"], "scoring": self.cfg.get("scoring"),
                                               "sm": [mh(pc["shots"].get(k)) for k in ("model", "side_model", "overhead_model")],
                                               "ov": file_hash(self.art.path("overrides.json"))}),
            "analytics": (["rallies"], {}),
            "bundle": (["analytics", "masks"], {}),
            "render": (["analytics"], {"r": pc.get("render")}),
        }[s]

    def stage_ingest(self):
        self.art.set_meta(video=self.video, fps=self.fps, n_frames=self.vr.n_frames, width=self.vr.width,
                          height=self.vr.height, duration_s=self.vr.duration, start_frame=self.f0, end_frame=self.f1,
                          name=Path(self.video).stem, created=time.strftime("%Y-%m-%d %H:%M:%S"))
        return {"frames": self.f1 - self.f0}

    def stage_calibrate(self):
        from .calibrate.auto import calibrate_from_frames, sanity, view_consistency
        from .calibrate.manual import load_court_json
        pc = self.cfg["pipeline"]["calibration"]
        src = None
        cj = Path(self.court_json) if self.court_json else self.art.path("court.json")
        rig_file = ROOT / "configs" / "rigs" / f"{self.rig}.json" if self.rig else None
        info = {}
        if cj.exists():
            if cj != self.art.path("court.json"):
                shutil.copy2(cj, self.art.path("court.json"))
            self.cam, st = load_court_json(cj, self.court)
            src, info = "manual", {"rmse_px": st["rmse_px"], "points": st["names"]}
        elif rig_file and rig_file.exists():
            self.cam = Camera.load(rig_file)
            src = "rig"
        else:
            court_model = resolve_model_path(pc.get("auto_model"))
            seg_path = resolve_model_path(pc.get("seg_model"))
            kp_path = resolve_model_path(pc.get("keypoint_model"))
            if court_model is None and seg_path is None and kp_path is None:
                raise RuntimeError("no court.json and no court model: run tools/fetch_weights.py or calibrate "
                                   "in the web app")
            from .models.detectors import OnnxYolo, UltraYolo
            # Roboflow ONNX court-box model if installed, else the own court-box segmentation model
            cm = OnnxYolo(court_model, self.device) if court_model else (
                UltraYolo(seg_path, self.device, imgsz=640) if seg_path else None)
            kpm = UltraYolo(kp_path, self.device, imgsz=960) if kp_path else None
            om_path = resolve_model_path("models/roboflow/wpt_objects")
            om = OnnxYolo(om_path, self.device) if om_path else None
            samples = [img for _, img in self.vr.sample(pc.get("sample_frames", 15), self.f0, self.f1)]
            self.progress("calibrate", 0.3, f"auto calibration on {len(samples)} frames")
            cam, info = calibrate_from_frames(samples, cm, self.court, om, pc.get("refine_lines", True), kpm)
            if cam is None:
                raise RuntimeError(f"auto calibration failed: {info.get('reason')} - calibrate in the web app")
            self.cam, src = cam, "auto"
            # main-view check: frames whose court layout disagrees (replays, close-ups) are excluded
            step = max(1, int(self.fps * 2))
            idxs = list(range(self.f0, self.f1, step))
            bad = []
            for k, (i, img) in enumerate(self.vr.sample(len(idxs), self.f0, self.f1)):
                if cm is not None and view_consistency(img, cam, cm, self.court) < 0.5:
                    bad.append(i)
                if k % 20 == 0:
                    self.progress("calibrate", 0.4 + 0.6 * k / max(1, len(idxs)), "main-view check")
            inv = []
            for i in bad:
                a, b = max(self.f0, i - step // 2), min(self.f1, i + step // 2)
                if inv and a <= inv[-1][1]:
                    inv[-1][1] = b
                else:
                    inv.append([a, b])
            self.art.write_json("main_view", {"invalid": inv, "checked_every": step})
            info["invalid_view_s"] = round(sum(b - a for a, b in inv) / self.fps, 1)
        info["sanity"] = sanity(self.cam, self.court)
        info["source"] = src
        thr = pc.get("max_reproj_px", 6.0)
        info["low_confidence"] = bool(info.get("rmse_px", 0) > thr or not info["sanity"]["ok"])
        self.cam.save(self.art.path("camera.json"))
        self.art.write_json("calibration", info)
        if self.rig and rig_file and not rig_file.exists():
            rig_file.parent.mkdir(parents=True, exist_ok=True)
            self.cam.save(rig_file)
        return {"source": src, "rmse_px": info.get("rmse_px"), "low_confidence": info["low_confidence"]}

    def _det_cache(self, name: str, key: dict) -> tuple[str, bool]:
        """Raw detections are the expensive part of a stage: keep them keyed by detector settings,
        model weights, calibration and frame range, so tracking-only changes re-use them."""
        key = {**key, "cam": file_hash(self.art.path("camera.json")), "range": [int(self.f0), int(self.f1)]}
        h = self.art.stage_hash(name, key)
        fresh = self.art.read_json(f"{name}_key", {}).get("hash") == h and self.art.exists(f"{name}.parquet")
        return h, fresh

    def stage_players(self):
        from .players.detect import PlayerDetector
        from .players.ground import smooth_tracks
        from .players.track import track_players
        pc = self.cfg["pipeline"]["players"]
        key = {k: v for k, v in pc.items() if k not in ("appearance_weight", "gate_m")}
        key["model"] = file_hash(resolve_model_path(pc.get("detector")))
        h, fresh = self._det_cache("players_dets", key)
        if fresh:
            df = self.art.read_df("players_dets")
            feats = self.art.read_npz("players_feats")["feats"]
            self.progress("players", 0.85, f"re-using {len(df)} cached detections")
        else:
            det = PlayerDetector(self.cfg, self.device)
            n = self.f1 - self.f0
            df, feats = det.run(self.frames(pc.get("step", 1)), self.cam, self.court,
                                progress=lambda i: self.progress("players", 0.85 * (i - self.f0) / max(1, n), f"frame {i}"))
            self.art.write_df("players_dets", df)
            self.art.write_npz("players_feats", feats=feats)
            self.art.write_json("players_dets_key", {"hash": h})
        self.progress("players", 0.87, f"{len(df)} detections -> tracking")
        tr = track_players(df, feats, self.fps, pc.get("appearance_weight", 0.35), cam=self.cam)
        sm = smooth_tracks(tr, self.cam, self.fps)
        self.art.write_df("players_tracks", tr)
        self.art.write_df("players_smooth", sm)
        return {"detections": int(len(df)), "assigned": int((tr.pid != "").sum()) if len(tr) else 0,
                "players": sorted(sm.pid.unique().tolist()) if len(sm) else []}

    def stage_ball(self):
        from .ball.detect import detect_ball
        from .ball.track import track_ball
        bc = self.cfg["pipeline"]["ball"]
        key = {"b": bc, "m": self._ball_model_hashes()}
        h, fresh = self._det_cache("ball_candidates", key)
        if fresh:
            cands = self.art.read_df("ball_candidates")
            info = self.art.read_json("ball_candidates_key", {})
            backends, roi = info.get("backends", []), info.get("roi", [])
            self.progress("ball", 0.9, f"re-using {len(cands)} cached candidates")
        else:
            n = self.f1 - self.f0
            cands, backends, roi = detect_ball(self.frames(), self.cam, self.court, self.cfg, self.device,
                                               progress=lambda i: self.progress("ball", 0.9 * (i - self.f0) / max(1, n), f"frame {i}"))
            self.art.write_df("ball_candidates", cands)
            self.art.write_json("ball_candidates_key", {"hash": h, "backends": list(backends),
                                                        "roi": [int(v) for v in roi] if roi is not None else None})
        tr = track_ball(cands, self.vr.n_frames, self.fps, self.vr.width, self.cfg)
        tr = tr[(tr.frame >= self.f0) & (tr.frame < self.f1)].reset_index(drop=True)
        self.art.write_df("ball2d", tr)
        cov = float(tr.state.isin(["det", "interp"]).mean()) if len(tr) else 0.0
        return {"backends": backends, "candidates": int(len(cands)), "coverage": round(cov, 3), "roi": list(roi) if roi is not None else None}

    def _ball2d_full(self):
        tr = self.art.read_df("ball2d")
        full = pd.DataFrame({"frame": np.arange(self.vr.n_frames)})
        return full.merge(tr, on="frame", how="left").assign(
            state=lambda d: d.state.fillna("none"), seg=lambda d: d.seg.fillna(-1).astype(int),
            score=lambda d: d.score.fillna(0.0))

    def stage_events(self):
        from .events.detect import detect_events
        ev = detect_events(self._ball2d_full(), self.art.read_df("players_tracks"), self.cam, self.court, self.fps, self.cfg)
        self.art.write_df("events_raw", ev)
        return {"events": int(len(ev)), "by_type": ev.type.value_counts().to_dict() if len(ev) else {}}

    def stage_ball3d(self):
        from .ball3d.fit import fit_ball3d
        from .events.detect import merge_close_hits
        b3, ev = fit_ball3d(self._ball2d_full(), self.art.read_df("events_raw"), self.art.read_df("players_smooth"),
                            self.cam, self.court, self.fps, self.cfg,
                            progress=lambda i, n: self.progress("ball3d", i / max(1, n), f"chunk {i}/{n}") if i % 10 == 0 else None)
        b3 = b3[(b3.frame >= self.f0) & (b3.frame < self.f1)].reset_index(drop=True)
        self.art.write_df("ball3d", b3)
        ev = merge_close_hits(ev, self.fps, self.cfg["pipeline"].get("events", {}).get("merge_hits_s", 0.4))
        self.art.write_df("events", ev)
        return {"frames_3d": int(b3.z.notna().sum()), "median_std_z": float(np.nanmedian(b3.std_z)) if b3.std_z.notna().any() else None}

    def stage_masks(self):
        """Player silhouettes for the overlay (optional: needs players.seg_model, e.g. models/yolo11x-seg.pt)."""
        pc = self.cfg["pipeline"]["players"]
        w = resolve_model_path(pc.get("seg_model"))
        if w is None:
            self.art.write_df("players_masks", pd.DataFrame(columns=["frame", "pid", "poly"]))
            return {"skipped": "no players.seg_model"}
        from .players.masks import segment_players
        n = max(1, self.f1 - self.f0)
        df = segment_players(self.frames(), self.art.read_df("players_tracks"), w, imgsz=pc.get("seg_imgsz", 1920),
                             progress=lambda f: self.progress("masks", (f - self.f0) / n, f"frame {f}")
                             if (f - self.f0) % 200 < 8 else None)
        self.art.write_df("players_masks", df)
        return {"outlines": int(len(df))}

    def stage_pose3d(self):
        pc = self.cfg["pipeline"]["pose3d"]
        pt, sm = self.art.read_df("players_tracks"), self.art.read_df("players_smooth")
        out = pd.DataFrame()
        if pc.get("backend") == "sam3d":
            from .pose3d.sam3d_client import run_sam3d, select_frames
            ev = self.art.read_df("events_raw")
            hits = ev[ev.type == "hit"].frame.astype(int).tolist() if len(ev) else []
            frames = [f for f in select_frames(self.vr.n_frames, self.fps, hits, pc.get("baseline_fps", 10),
                                               pc.get("dense_window_s", 0.6)) if self.f0 <= f < self.f1]
            out = run_sam3d(pc.get("video_url") or Path(self.video).as_uri(), pt, sm, self.cam, frames,
                            pc.get("sam3d_addr", "localhost:50052"))
        backend = "sam3d" if len(out) else "lift"
        if out.empty:
            from .pose3d.lift import lift_billboard
            out = lift_billboard(pt, sm, self.cam)
        self.art.write_df("pose3d", out)
        return {"backend": backend, "rows": int(len(out))}

    def stage_rallies(self):
        from .rallies.engine import build_rallies
        from .shots.classify import ShotModel, classify_shots
        ev, sm, pt = self.art.read_df("events"), self.art.read_df("players_smooth"), self.art.read_df("players_tracks")
        overrides = self.art.read_json("overrides", {}) or {}
        b3 = self.art.read_df("ball3d") if self.art.exists("ball3d.parquet") else None
        rallies, timeline = build_rallies(ev, sm, self.court, self.fps, self.cfg, overrides.get("rallies"), ball=b3)
        mp = resolve_model_path(self.cfg["pipeline"]["shots"].get("model"))
        model = ShotModel.load(mp) if mp else None
        sp = resolve_model_path(self.cfg["pipeline"]["shots"].get("side_model"))
        from .shots.side import SideModel
        side_model = SideModel(sp) if sp else None
        op = resolve_model_path(self.cfg["pipeline"]["shots"].get("overhead_model"))
        overhead_model = SideModel(op) if op else None
        shots = classify_shots(ev, rallies, sm, pt, self.court, self.cfg, model, ball2d=self._ball2d_full(),
                               side_model=side_model, overhead_model=overhead_model)
        for k, v in (overrides.get("shots") or {}).items():
            m = shots.frame == int(k)
            if m.any():
                shots.loc[m, "shot"] = v
                shots.loc[m, "conf"] = 1.0
        self.art.write_json("rallies", rallies)
        self.art.write_json("score", timeline)
        self.art.write_df("shots", shots)
        return {"rallies": len(rallies), "shots": int(len(shots)), "shot_model": bool(model)}

    def stage_analytics(self):
        from .analytics.stats import compute_analytics
        a = compute_analytics(self.art.read_df("players_smooth"), self.art.read_df("shots"), self.art.read_json("rallies", []),
                              self.art.read_df("events"), self.art.read_df("ball3d"), self.court, self.fps,
                              self.art.read_json("score", []))
        self.art.write_json("analytics", a)
        return {"players": list(a.get("players", {}).keys())}

    def stage_bundle(self):
        from .viz.bundle import build_bundle
        build_bundle(self.art, self.court, self.cam, self.fps)
        return {}

    def stage_render(self):
        from .ball3d.fit import physics_fill
        from .viz.overlay import render_overlay
        n = self.f1 - self.f0
        render_overlay(self.video, str(self.art.path("overlay.mp4")), self.cam, self.court,
                       self.art.read_df("players_tracks"), self.art.read_df("players_smooth"),
                       physics_fill(self._ball2d_full(), self.art.read_df("ball3d"), self.cam),
                       self.art.read_df("ball3d"), self.art.read_df("events"), self.art.read_df("shots"),
                       self.art.read_json("rallies", []), self.f0, self.f1,
                       self.cfg["pipeline"]["render"].get("trail_frames", 20),
                       progress=lambda i: self.progress("render", (i - self.f0) / max(1, n), f"frame {i}"))
        return {"file": "overlay.mp4"}
