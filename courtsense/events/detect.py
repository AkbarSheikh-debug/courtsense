"""Ball events from the 2D track + players + calibrated camera.

Stage A - kinks: frames where one quadratic over [k-w, k+w] explains the image track much worse than
two separate quadratics (a velocity discontinuity), plus tracklet starts after long gaps.
Stage B - labels: hypothesis scores for hit / floor_bounce / back_glass / side_glass / net from
  * proximity of the ball to each player's wrists (normalised by player height in pixels),
  * where the viewing ray meets each court plane (inside the plane's physical extent?),
  * the image-velocity reversal pattern.
A learned model (models/events_gru.pt) replaces the hand-set scores when present.
Ambiguous labels (low margin) are resolved later by the rally-level 3D physics fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ..camera import Camera
from ..court import PadelCourt

BALL_R = 0.033
EVENT_TYPES = ["hit", "floor_bounce", "back_glass", "side_glass", "net"]
CAND_FEATURES = ["kink", "hit_score", "hit_dist", "s_floor_bounce", "s_back_glass", "s_side_glass", "s_net",
                 "vin_u", "vin_v", "vout_u", "vout_v", "v_img", "is_start",
                 # context a human uses to spot a racket contact
                 "cos_turn", "speed_ratio", "speed_in", "has_hitter", "ball_rel_v", "ball_rel_u", "hitter_far",
                 "u_img", "is_end"]


class HitModel:
    def __init__(self, path):
        import torch
        import torch.nn as nn
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.mu, self.sd = np.array(ck["mu"]), np.array(ck["sd"])
        n = len(ck["features"])
        self.net = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.torch = torch

    def __call__(self, feats: dict) -> float:
        x = (np.nan_to_num(np.array([feats.get(k, 0.0) for k in CAND_FEATURES], float)) - self.mu) / self.sd
        with self.torch.no_grad():
            return float(self.torch.sigmoid(self.net(self.torch.tensor(x[None], dtype=self.torch.float32)))[0, 0])


def _qfit_res(t, y):
    if len(t) < 4:
        return np.nan
    A = np.stack([t * t, t, np.ones_like(t)], 1)
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef
    return float((r ** 2).sum())


def find_kinks(track: pd.DataFrame, fps: float, win: int | None = None, thr: float = 6.0) -> pd.DataFrame:
    win = win or max(4, int(round(5 * fps / 30)))
    ok = track.state.isin(["det", "interp"]).to_numpy()
    U, V = track.u.to_numpy(), track.v.to_numpy()
    n = len(track)
    score = np.zeros(n)
    for k in range(win, n - win):
        if not ok[k]:
            continue
        a, b = k - win, k + win + 1
        m = ok[a:b]
        if m.sum() < 2 * win - 1 or not ok[k - 2:k + 3].all():
            continue
        t = np.arange(a, b)[m].astype(float) - k
        y = np.stack([U[a:b][m], V[a:b][m]], 1)
        left, right = t <= 0, t >= 0
        both = sum(_qfit_res(t, y[:, j]) for j in range(2))
        sep = sum(_qfit_res(t[left], y[left, j]) + _qfit_res(t[right], y[right, j]) for j in range(2))
        noise = max(sep / max(1, m.sum() - 6), 0.5)
        score[k] = (both - sep) / noise
    score = np.nan_to_num(score)
    peaks, props = find_peaks(score, height=thr, distance=max(3, win - 1))
    rows = [{"frame": int(p), "kink": float(score[p]), "kind": "kink"} for p in peaks]
    # track starts after a long gap (the hit may be hidden behind the player) and track ends
    seg = track.seg.to_numpy()
    for k in range(1, n):
        if seg[k] >= 0 and seg[k - 1] < 0:
            rows.append({"frame": k, "kink": 0.0, "kind": "start"})
        if seg[k - 1] >= 0 and seg[k] < 0:
            rows.append({"frame": k - 1, "kink": 0.0, "kind": "end"})
    return pd.DataFrame(rows, columns=["frame", "kink", "kind"]).sort_values("frame").reset_index(drop=True)


def _vel(track, k, side, w=3):
    sl = slice(k - w, k + 1) if side < 0 else slice(k, k + w + 1)
    seg = track.iloc[sl]
    seg = seg[seg.state.isin(["det", "interp"])]
    if len(seg) < 2:
        return np.array([np.nan, np.nan])
    t = seg.frame.to_numpy(float)
    return np.array([np.polyfit(t, seg.u, 1)[0], np.polyfit(t, seg.v, 1)[0]])


def _ray_plane_hits(cam: Camera, court: PadelCourt, uv: np.ndarray) -> dict:
    hw, hl = court.hw, court.hl
    out = {}
    P = cam.pixel_to_plane(uv[None], (0, 0, BALL_R), (0, 0, 1))[0]
    out["floor_bounce"] = (P, np.isfinite(P).all() and abs(P[0]) <= hw + 0.1 and abs(P[1]) <= hl + 0.1)
    best = None
    for sy in (-1, 1):
        P = cam.pixel_to_plane(uv[None], (0, sy * (hl - BALL_R), 0), (0, 1, 0))[0]
        ok = np.isfinite(P).all() and abs(P[0]) <= hw and 0.05 < P[2] <= court.back_total
        if ok and (best is None or P[2] < best[0][2]):
            best = (P, True)
    out["back_glass"] = best or (np.full(3, np.nan), False)
    best = None
    for sx in (-1, 1):
        P = cam.pixel_to_plane(uv[None], (sx * (hw - BALL_R), 0, 0), (1, 0, 0))[0]
        ok = np.isfinite(P).all() and abs(P[1]) <= hl and 0.05 < P[2] <= court.side_mesh_top + 1.0
        if ok:
            best = (P, True) if best is None or abs(P[1]) > abs(best[0][1]) else best
    out["side_glass"] = best or (np.full(3, np.nan), False)
    P = cam.pixel_to_plane(uv[None], (0, 0, 0), (0, 1, 0))[0]
    out["net"] = (P, np.isfinite(P).all() and abs(P[0]) <= hw and 0 < P[2] <= court.net_p + 0.05)
    return out


def hit_evidence(players_f: pd.DataFrame, uv: np.ndarray) -> tuple[float, str, float]:
    """(score 0..1, player id, normalised distance) for the closest player to the ball at a frame."""
    best = (0.0, "", 9.0)
    for _, r in players_f.iterrows():
        h = max(20.0, r.y2 - r.y1)
        kps = np.asarray(r.kps, float).reshape(17, 3)
        wr = kps[[9, 10]]
        wr = wr[wr[:, 2] > 0.2]
        if len(wr):
            d = np.min(np.linalg.norm(wr[:, :2] - uv, axis=1)) / h
        else:
            cx, cy = (r.x1 + r.x2) / 2, r.y1 + 0.35 * h
            d = np.hypot(uv[0] - cx, uv[1] - cy) / h
        # overhead / wide reach: ball inside the bbox extended upward and sideways counts as close
        in_box = (r.x1 - 0.3 * h <= uv[0] <= r.x2 + 0.3 * h) and (r.y1 - 0.45 * h <= uv[1] <= r.y2 - 0.25 * h)
        s = float(np.exp(-((d / 0.45) ** 2))) * (1.0 if in_box else 0.6)
        if s > best[0]:
            best = (s, r.pid, float(d))
    return best


def _context_features(vin, vout, uv, hitter, players_f, track) -> dict:
    """Turn geometry + where the ball is relative to the nearest player's body (overhead vs low)."""
    si, so = float(np.linalg.norm(vin)), float(np.linalg.norm(vout))
    cos_turn = float(vin @ vout / (si * so)) if si > 0.5 and so > 0.5 else 1.0
    out = {"cos_turn": cos_turn, "speed_ratio": min(10.0, so / max(si, 0.5)), "speed_in": si,
           "has_hitter": 0.0, "ball_rel_v": 0.0, "ball_rel_u": 0.0, "hitter_far": 0.0,
           "u_img": float(uv[0]) / 1920.0, "is_end": 0.0}
    if hitter and players_f is not None:
        row = players_f[players_f.pid == hitter]
        if len(row):
            r = row.iloc[0]
            h = max(20.0, r.y2 - r.y1)
            out.update({"has_hitter": 1.0, "ball_rel_v": float((uv[1] - r.y1) / h),
                        "ball_rel_u": float((uv[0] - (r.x1 + r.x2) / 2) / h), "hitter_far": float(r.gy > 0)})
    return out


def detect_events(track: pd.DataFrame, ptracks: pd.DataFrame, cam: Camera, court: PadelCourt, fps: float,
                  cfg=None) -> pd.DataFrame:
    kinks = find_kinks(track, fps)
    hit_model = None
    mp = (cfg or {}).get("pipeline", {}).get("events", {}).get("model") if cfg else None
    if mp:
        from ..config import resolve_model_path
        q = resolve_model_path(mp)
        hit_model = HitModel(q) if q else None
    pt = ptracks[ptracks.pid != ""] if not ptracks.empty else ptracks
    by_f = {f: g for f, g in pt.groupby("frame")} if not pt.empty else {}
    rows = []
    for _, kr in kinks.iterrows():
        k = int(kr.frame)
        r = track.iloc[k]
        if not np.isfinite(r.u):
            continue
        uv = np.array([r.u, r.v])
        # hit evidence: best over +-2 frames (contact frame is often blurred/occluded)
        hs, hp, hd = 0.0, "", 9.0
        for dk in range(-2, 3):
            g = by_f.get(k + dk)
            if g is None or not (0 <= k + dk < len(track)) or not np.isfinite(track.u.iat[k + dk]):
                continue
            s, p, d = hit_evidence(g, np.array([track.u.iat[k + dk], track.v.iat[k + dk]]))
            if s > hs:
                hs, hp, hd = s, p, d
        vin, vout = _vel(track, k, -1), _vel(track, k, +1)
        planes = _ray_plane_hits(cam, court, uv)
        sc = {"hit": hs}
        vin_ = np.nan_to_num(vin)
        vout_ = np.nan_to_num(vout)
        cand = {"kink": kr.kink, "hit_score": hs, "hit_dist": min(hd, 9.0), "vin_u": vin_[0], "vin_v": vin_[1],
                "vout_u": vout_[0], "vout_v": vout_[1], "v_img": r.v, "is_start": float(kr.kind == "start"),
                **_context_features(vin_, vout_, uv, hp, by_f.get(k), track)}
        down_then_up = np.isfinite(vin).all() and np.isfinite(vout).all() and vin[1] > 0.5 and vout[1] < -0.3
        up_then_down = np.isfinite(vin).all() and np.isfinite(vout).all() and vin[1] < -0.3 and vout[1] > 0.5
        u_rev = np.isfinite(vin).all() and np.isfinite(vout).all() and vin[0] * vout[0] < 0 and abs(vin[0]) > 1 and abs(vout[0]) > 1
        P_f, ok_f = planes["floor_bounce"]
        sc["floor_bounce"] = (0.45 if ok_f else 0.0) + (0.4 if down_then_up else 0.0)
        P_b, ok_b = planes["back_glass"]
        far_wall = ok_b and P_b[1] > 0
        sc["back_glass"] = (0.35 if ok_b else 0.0) + (0.35 if (far_wall and up_then_down) or (ok_b and not far_wall and down_then_up) else 0.0)
        P_s, ok_s = planes["side_glass"]
        sc["side_glass"] = (0.35 if ok_s else 0.0) + (0.35 if u_rev else 0.0)
        P_n, ok_n = planes["net"]
        sc["net"] = 0.3 if ok_n and np.isfinite(vout).all() and np.linalg.norm(vout) < 0.4 * np.linalg.norm(np.nan_to_num(vin)) else 0.0
        cand["is_end"] = float(kr.kind == "end")
        cand.update({f"s_{t}": sc[t] for t in sc if t != "hit"})
        if hit_model is not None:
            sc["hit"] = hit_model(cand)
            hs = max(hs, sc["hit"])
        if sc["hit"] > 0.5:  # a confident racket contact suppresses the other labels at that frame
            for key in ("floor_bounce", "back_glass", "side_glass", "net"):
                sc[key] *= 0.5
        order = sorted(sc, key=lambda t: -sc[t])
        top, second = order[0], order[1]
        conf = sc[top]
        if conf < 0.3:
            top = "unknown"
        hyp = {"floor_bounce": P_f, "back_glass": P_b, "side_glass": P_s, "net": P_n}
        X = hyp.get(top, np.full(3, np.nan))
        rows.append({"frame": k, "t": k / fps, "type": top, "conf": float(min(1.0, conf)),
                     "margin": float(sc[top if top != "unknown" else order[0]] - sc[second]),
                     "alt": second, "player": hp if top == "hit" else "", "hit_score": hs, "hit_dist": hd,
                     "u": r.u, "v": r.v, "kind": kr.kind, "kink": kr.kink,
                     "hx": X[0], "hy": X[1], "hz": X[2],
                     **{f"s_{t}": sc[t] for t in EVENT_TYPES},
                     **{k: cand[k] for k in CAND_FEATURES if k not in ("kink", "hit_score", "hit_dist")
                        and not k.startswith("s_")}})
    ev = pd.DataFrame(rows)
    if ev.empty:
        return pd.DataFrame(columns=["frame", "t", "type", "conf", "margin", "alt", "player", "u", "v", "kind"])
    # merge duplicates within 2 frames (keep the higher-confidence one)
    ev = ev.sort_values(["frame", "conf"], ascending=[True, False])
    keep, last = [], -99
    for i, r in ev.iterrows():
        if r.frame - last <= 2 and keep:
            if r.conf > ev.loc[keep[-1], "conf"]:
                keep[-1] = i
            continue
        keep.append(i)
        last = r.frame
    ev = ev.loc[keep].reset_index(drop=True)
    # track starts/ends that are not explained are kept as 'unknown' boundaries for the 3D fit
    return ev


def merge_close_hits(events: pd.DataFrame, fps: float, win_s: float = 0.4) -> pd.DataFrame:
    """One contact often yields two hit events a few frames apart (two kinks, or the end of one 3D chunk and
    the start of the next). Nobody can hit twice within `win_s`, and the opponents can't reply that fast
    either, so hits closer than that are one contact: keep the most confident one of each cluster."""
    if events is None or events.empty or "type" not in events:
        return events
    hits = events[events.type == "hit"].sort_values("frame")
    if len(hits) < 2:
        return events
    fr, cf = hits.frame.to_numpy(float), hits.conf.fillna(0).to_numpy(float)
    win = win_s * fps
    drop, start = [], 0
    for i in range(1, len(hits) + 1):
        if i == len(hits) or fr[i] - fr[i - 1] > win:
            idx = np.arange(start, i)
            keep = idx[np.argmax(cf[idx])]
            drop += [hits.index[j] for j in idx if j != keep]
            start = i
    return events.drop(index=drop).reset_index(drop=True)
