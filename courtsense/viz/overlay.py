"""Annotated MP4 renderer (shareable output; the web app draws the same layers client-side)."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from ..camera import Camera
from ..court import PadelCourt
from ..io.video import VideoReader, VideoWriter

TEAM_COL = {"A": (255, 170, 40), "B": (60, 90, 255), "": (200, 200, 200)}  # BGR: A amber-blue, B red
BALL_COL = (60, 255, 230)
SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
SHOT_LABEL = {"serve": "SERVE", "forehand": "FOREHAND", "backhand": "BACKHAND", "forehand_volley": "FH VOLLEY",
              "backhand_volley": "BH VOLLEY", "bandeja": "BANDEJA", "vibora": "VIBORA", "smash": "SMASH",
              "smash_por3": "SMASH x3", "smash_por4": "SMASH x4", "lob": "LOB", "drop_shot": "DROP",
              "chiquita": "CHIQUITA", "return": "RETURN"}


def _text(img, s, org, scale=0.6, col=(255, 255, 255), bg=(20, 20, 20), th=1):
    (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + b + 2), bg, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


class Minimap:
    def __init__(self, court: PadelCourt, h: int = 300):
        self.court, self.h = court, h
        self.s = (h - 20) / court.L
        self.w = int(court.W * self.s + 20)
        base = np.full((h, self.w, 3), (40, 70, 40), np.uint8)
        for a, b in court.lines.values():
            if a[2] == 0 and b[2] == 0:
                cv2.line(base, self.pt(a), self.pt(b), (235, 235, 235), 1, cv2.LINE_AA)
        cv2.line(base, self.pt((-court.hw, 0)), self.pt((court.hw, 0)), (255, 255, 255), 2)
        self.base = base

    def pt(self, p):
        return int(10 + (p[0] + self.court.hw) * self.s), int(10 + (self.court.hl - p[1]) * self.s)

    def draw(self, players: list[tuple], ball: tuple | None, bounces: list[tuple]):
        m = self.base.copy()
        for x, y in bounces:
            cv2.drawMarker(m, self.pt((x, y)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
        for pid, x, y in players:
            cv2.circle(m, self.pt((x, y)), 6, TEAM_COL.get(pid[:1], (200, 200, 200)), -1, cv2.LINE_AA)
            cv2.putText(m, pid, (self.pt((x, y))[0] + 7, self.pt((x, y))[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1)
        if ball is not None:
            x, y, z = ball
            cv2.circle(m, self.pt((x, y)), 4, BALL_COL, -1, cv2.LINE_AA)
            if np.isfinite(z):
                cv2.putText(m, f"{z:.1f}m", (self.pt((x, y))[0] + 5, self.pt((x, y))[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, BALL_COL, 1)
        return m


def render_overlay(video: str, out_path: str, cam: Camera, court: PadelCourt, ptracks: pd.DataFrame,
                   smooth: pd.DataFrame, ball: pd.DataFrame, ball3d: pd.DataFrame, events: pd.DataFrame,
                   shots: pd.DataFrame, rallies: list[dict], start: int = 0, end: int | None = None,
                   trail: int = 20, progress=None):
    vr = VideoReader(video)
    end = end or vr.n_frames
    pt_by_f = {f: g for f, g in ptracks[ptracks.pid != ""].groupby("frame")} if not ptracks.empty else {}
    sm_by_f = {f: g for f, g in smooth.groupby("frame")} if not smooth.empty else {}
    bu, bv = ball.u.to_numpy(), ball.v.to_numpy()
    b3 = ball3d.set_index("frame") if not ball3d.empty else None
    shot_at = {} if shots.empty else {int(f): (p, s) for f, p, s in zip(shots.frame, shots.player, shots.shot)}
    bounces = [] if events.empty or "x" not in events else events[events.type == "floor_bounce"][["frame", "x", "y"]].dropna().values.tolist()
    rally_at = []
    for r in rallies:
        rally_at.append((r["start_frame"], r["end_frame"], r))
    mm = Minimap(court, h=min(320, vr.height // 3))
    # floor ring template (0.45 m radius circle on the floor)
    ang = np.linspace(0, 2 * np.pi, 36)
    active_labels = []  # (frame_until, pid, text)
    with VideoWriter(out_path, vr.fps, vr.width, vr.height) as vw:
        for f, t, img in vr.frames(start, end):
            g = pt_by_f.get(f)
            if g is not None:
                for _, r in g.iterrows():
                    col = TEAM_COL.get(r.pid[:1], (200, 200, 200))
                    k = np.asarray(r.kps, float).reshape(17, 3)
                    for a, b in SKEL:
                        if k[a, 2] > 0.3 and k[b, 2] > 0.3:
                            cv2.line(img, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), col, 2, cv2.LINE_AA)
            sm = sm_by_f.get(f)
            if sm is not None:
                for _, r in sm.iterrows():
                    ring = np.stack([r.x + 0.45 * np.cos(ang), r.y + 0.45 * np.sin(ang), np.zeros_like(ang)], 1)
                    uv = cam.project(ring)
                    if np.isfinite(uv).all():
                        col = TEAM_COL.get(r.pid[:1], (200, 200, 200))
                        cv2.polylines(img, [uv.astype(np.int32)], True, col, 2, cv2.LINE_AA)
                        top = uv[np.argmin(uv[:, 1])]
                        _text(img, f"{r.pid} {r.speed * 3.6:4.1f}km/h", (top[0] - 40, top[1] - 120 * (1 if r.y < 0 else 0.5)),
                              0.5, col)
            # ball trail + 3D shadow/height
            lo = max(start, f - trail)
            pts = [(int(bu[i]), int(bv[i])) for i in range(lo, f + 1) if i < len(bu) and np.isfinite(bu[i])]
            for i in range(1, len(pts)):
                cv2.line(img, pts[i - 1], pts[i], BALL_COL, max(1, int(3 * i / len(pts))), cv2.LINE_AA)
            ball_w = None
            if f < len(bu) and np.isfinite(bu[f]):
                cv2.circle(img, (int(bu[f]), int(bv[f])), 7, BALL_COL, 2, cv2.LINE_AA)
                if b3 is not None and f in b3.index and np.isfinite(b3.at[f, "z"]):
                    x, y, z = b3.at[f, "x"], b3.at[f, "y"], b3.at[f, "z"]
                    sh = cam.project(np.array([[x, y, 0.0]]))[0]
                    if np.isfinite(sh).all():
                        cv2.ellipse(img, (int(sh[0]), int(sh[1])), (7, 3), 0, 0, 360, (30, 30, 30), -1, cv2.LINE_AA)
                        cv2.line(img, (int(sh[0]), int(sh[1])), (int(bu[f]), int(bv[f])), (90, 90, 90), 1, cv2.LINE_AA)
                    _text(img, f"{z:.1f} m", (bu[f] + 10, bv[f] - 10), 0.45, BALL_COL)
                    ball_w = (x, y, z)
            if f in shot_at:
                p, s = shot_at[f]
                active_labels = [a for a in active_labels if a[1] != p] + [(f + int(vr.fps), p, SHOT_LABEL.get(s, s.upper()))]
            active_labels = [a for a in active_labels if a[0] >= f]
            if g is not None:
                for until, p, txt in active_labels:
                    rr = g[g.pid == p]
                    if len(rr):
                        r = rr.iloc[0]
                        _text(img, txt, ((r.x1 + r.x2) / 2 - 40, r.y1 - 12), 0.7, (0, 0, 0),
                              TEAM_COL.get(p[:1], (200, 200, 200)), 2)
            # rally banner
            cur = next((r for a, b, r in rally_at if a <= f <= b), None)
            if cur is not None:
                el = (f - cur["serve_frame"]) / vr.fps
                txt = f"RALLY {cur['id'] + 1}  IN PLAY  {max(0, el):05.1f}s"
                if f >= cur["end_frame"] - int(0.6 * vr.fps) and cur.get("winner"):
                    txt = f"RALLY END  {cur['n_shots']} SHOTS  TEAM {cur['winner']} ({cur['reason']})"
                _text(img, txt, (20, 40), 0.8, (255, 255, 255), (30, 30, 30), 2)
                _text(img, cur.get("score_before", ""), (20, 80), 0.6)
            players = [] if sm is None else [(r.pid, r.x, r.y) for _, r in sm.iterrows()]
            bb = [(x, y) for fr, x, y in bounces if f - 3 * vr.fps <= fr <= f]
            m = mm.draw(players, ball_w, bb)
            h, w = m.shape[:2]
            img[img.shape[0] - h - 10: img.shape[0] - 10, img.shape[1] - w - 10: img.shape[1] - 10] = m
            vw.write(img)
            if progress and f % 50 == 0:
                progress(f)
