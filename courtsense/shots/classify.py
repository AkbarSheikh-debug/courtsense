"""Shot classification for every hit: padel taxonomy + modifiers + per-shot quality metrics.

Features per hit (shared with training/train_shots.py):
  contact 3D height / lateral offset vs body (handedness-aware) / outgoing speed, elevation, apex /
  bounced since the opponent's last hit (volley) / wall before the hit (off-the-glass) / hitter zone /
  2D pose cues (wrist above head, racket-side) / rally position (serve, return).
A learned model (models/shots.pt, MLP over the same features) overrides the rules when present; the
rules remain as a fallback and as a sanity layer (e.g. 'serve' is decided by the rally engine).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ball3d.fit import V_MAX
from ..court import PadelCourt

FEATURES = ["contact_z", "lat_off", "speed_out", "elev_deg", "apex", "vz_out", "bounced", "wall_before",
            "zone_net", "zone_back", "wrist_above_head", "hit_idx_in_rally", "dist_to_net", "out_depth",
            "has3d", "near_half", "ball_lat_2d", "rwrist_lat", "lwrist_lat", "wrist_spread"]
OVERHEAD = {"bandeja", "vibora", "smash", "smash_por3", "smash_por4"}
FAMILIES = ("forehand", "backhand", "overhead", "serve")


def shot_family(shot: str, side: str = "forehand") -> str:
    """Stroke family (the level public datasets label at): serve / overhead / forehand side / backhand side.
    Volleys and side-agnostic shots (lob, drop shot, chiquita) take the racket side they were hit with."""
    if shot == "serve":
        return "serve"
    if shot in OVERHEAD:
        return "overhead"
    if shot.startswith("backhand"):
        return "backhand"
    if shot.startswith("forehand"):
        return "forehand"
    return side if side in ("forehand", "backhand") else "forehand"


def apply_family(shot: str, side: str, fam: str, ft: dict) -> tuple[str, str]:
    """Move a rule-based shot into the stroke family a learned model chose, keeping the rule's finer detail
    (volley / lob / drop shot) where it is compatible."""
    if fam == shot_family(shot, side) or fam not in FAMILIES or fam == "serve":
        return shot, side
    if fam == "overhead":
        spd = ft.get("speed_out", np.nan)
        return ("smash" if np.isfinite(spd) and spd > 22 else "bandeja"), side
    side = fam
    if shot.endswith("_volley"):
        return f"{side}_volley", side
    if shot in ("lob", "drop_shot", "chiquita"):
        return shot, side
    volley = not ft.get("bounced") and not ft.get("wall_before") and ft.get("hit_idx_in_rally", 0) >= 2
    return (f"{side}_volley" if volley else side), side


def _player_row(ptracks: pd.DataFrame, pid: str, frame: int):
    g = ptracks[(ptracks.pid == pid) & (ptracks.frame.between(frame - 2, frame + 2))]
    if g.empty:
        return None
    return g.iloc[(g.frame - frame).abs().argmin()]


def hit_features(hit: dict, prev_events: list[dict], smooth: pd.DataFrame, ptracks: pd.DataFrame,
                 court: PadelCourt, idx_in_rally: int, handed: str = "right") -> dict:
    pid = hit.get("player", "")
    f = int(hit["frame"])
    ps = smooth[(smooth.pid == pid) & (smooth.frame == f)] if pid else pd.DataFrame()
    px, py = (float(ps.x.iat[0]), float(ps.y.iat[0])) if len(ps) else (np.nan, np.nan)
    if not np.isfinite(px) and np.isfinite(hit.get("x", np.nan)):
        px, py = hit["x"], hit["y"]
    facing = 1.0 if (np.isfinite(py) and py < 0) else -1.0          # near half faces +y
    has3d = np.isfinite(hit.get("z", np.nan)) and np.isfinite(hit.get("vx_out", np.nan))
    cz = float(hit.get("z", np.nan)) if has3d else np.nan
    lat = (float(hit["x"]) - px) * facing if has3d and np.isfinite(px) else np.nan
    if handed == "left" and np.isfinite(lat):
        lat = -lat
    v = np.array([hit.get("vx_out", np.nan), hit.get("vy_out", np.nan), hit.get("vz_out", np.nan)], float)
    spd = float(np.linalg.norm(v)) if has3d else np.nan
    elev = float(np.degrees(np.arctan2(v[2], np.hypot(v[0], v[1])))) if has3d else np.nan
    apex = float(cz + max(0.0, v[2]) ** 2 / (2 * 9.81)) if has3d else np.nan
    # bounce / wall since the previous hit (which was by the opponent in a legal rally)
    since = []
    for e in reversed(prev_events):
        if e["type"] == "hit":
            break
        since.append(e["type"])
    bounced = float("floor_bounce" in since)
    wall = float(any(t in ("back_glass", "side_glass") for t in since))
    # 2D pose: racket wrist above the head?
    wah = np.nan
    pr = _player_row(ptracks, pid, f) if pid else None
    if pr is not None:
        k = np.asarray(pr.kps, float).reshape(17, 3)
        if k[0, 2] > 0.3 and max(k[9, 2], k[10, 2]) > 0.3:
            wy = min(k[9, 1] if k[9, 2] > 0.3 else 1e9, k[10, 1] if k[10, 2] > 0.3 else 1e9)
            wah = float(wy < k[0, 1])
        if not np.isfinite(lat) and k[9, 2] > 0.3 and k[10, 2] > 0.3:
            # 2D fallback for the side: ball relative to the body centre in the image (mirrored far side)
            cx = (pr.x1 + pr.x2) / 2
            side = np.sign(hit.get("u", cx) - cx) * (1 if facing > 0 else -1)
            lat = 0.4 * side * (1 if handed == "right" else -1)
    # 2D pose geometry at contact, mirrored so + is the player's own right (near half faces away from the
    # camera, far half faces it), and mirrored again for left-handers: racket-side cues for forehand/backhand
    mir = (1.0 if facing > 0 else -1.0) * (1.0 if handed == "right" else -1.0)
    blat = rwl = lwl = spread = np.nan
    if pr is not None:
        k = np.asarray(pr.kps, float).reshape(17, 3)
        if k[5, 2] > 0.3 and k[6, 2] > 0.3:
            cx = (k[5, 0] + k[6, 0]) / 2
            sw = max(abs(k[5, 0] - k[6, 0]), 0.15 * (pr.x2 - pr.x1), 4.0)
            if np.isfinite(hit.get("u", np.nan)):
                blat = float(np.clip((hit["u"] - cx) / sw * mir, -6, 6))
            # the racket hand is the right wrist for a right-hander (COCO 10), mirrored above
            rw, lw = (10, 9) if handed == "right" else (9, 10)
            if k[rw, 2] > 0.3:
                rwl = float(np.clip((k[rw, 0] - cx) / sw * mir, -6, 6))
            if k[lw, 2] > 0.3:
                lwl = float(np.clip((k[lw, 0] - cx) / sw * mir, -6, 6))
            if np.isfinite(rwl) and np.isfinite(lwl):
                spread = rwl - lwl
    d_net = abs(py) if np.isfinite(py) else np.nan
    # where is the outgoing ball heading (depth on the opponent side), from the next bounce if known
    out_depth = np.nan
    return {"contact_z": cz, "lat_off": lat, "speed_out": spd, "elev_deg": elev, "apex": apex,
            "vz_out": v[2] if has3d else np.nan, "bounced": bounced, "wall_before": wall,
            "zone_net": float(d_net < 3.5) if np.isfinite(d_net) else np.nan,
            "zone_back": float(d_net > court.svc + 0.3) if np.isfinite(d_net) else np.nan,
            "wrist_above_head": wah, "hit_idx_in_rally": float(idx_in_rally), "dist_to_net": d_net,
            "out_depth": out_depth, "has3d": float(has3d), "near_half": float(facing > 0),
            "ball_lat_2d": blat, "rwrist_lat": rwl, "lwrist_lat": lwl, "wrist_spread": spread, "_since": since}


def rule_classify(ft: dict, next_events: list[dict], court: PadelCourt) -> tuple[str, float, list[str]]:
    mods = []
    if ft["wall_before"]:
        mods.append("off_back_glass" if "back_glass" in ft["_since"] else "off_side_glass")
    cz, spd, lat, apex = ft["contact_z"], ft["speed_out"], ft["lat_off"], ft["apex"]
    overhead = (np.isfinite(cz) and cz > 1.95) or (not np.isfinite(cz) and ft["wrist_above_head"] == 1.0)
    fh = (lat >= 0) if np.isfinite(lat) else True
    ft["_side"] = "forehand" if fh else "backhand"
    conf = 0.55 if not ft["has3d"] else 0.7
    if overhead:
        s = spd if np.isfinite(spd) else 15.0
        # where does the ball go after the next floor bounce: over the side wall (por 3) / back wall (por 4)
        exits = [e for e in next_events[:3] if e["type"] in ("left_court",)]
        if s > 22 or (np.isfinite(ft["vz_out"]) and ft["vz_out"] < -6):
            sub = "smash"
            if exits:
                sub = "smash_por3" if exits[0].get("side") == "side" else "smash_por4"
            return sub, conf, mods
        if s > 15 and np.isfinite(lat) and lat > 0.25:
            return "vibora", conf * 0.8, mods
        return "bandeja", conf * 0.85, mods
    if not ft["bounced"] and not ft["wall_before"] and ft["hit_idx_in_rally"] >= 2:
        return ("forehand_volley" if fh else "backhand_volley"), conf, mods
    if np.isfinite(apex) and apex > 4.0 and ft["elev_deg"] > 25:
        return "lob", conf, mods
    if np.isfinite(spd) and spd < 9 and ft["zone_net"] == 1.0:
        return "drop_shot", conf * 0.8, mods
    if np.isfinite(spd) and spd < 13 and ft["zone_back"] == 1.0 and np.isfinite(apex) and apex < 1.7:
        return "chiquita", conf * 0.7, mods
    return ("forehand" if fh else "backhand"), conf, mods


def classify_shots(events: pd.DataFrame, rallies: list[dict], smooth: pd.DataFrame, ptracks: pd.DataFrame,
                   court: PadelCourt, cfg=None, model=None, ball2d: pd.DataFrame | None = None,
                   side_model=None, overhead_model=None) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    from .side import SIDE_WIN, side_inputs
    kp_of = {}
    if (side_model is not None or overhead_model is not None) and len(ptracks) and "kps" in ptracks:
        for pid, g in ptracks[ptracks.pid != ""].groupby("pid"):
            kp_of[pid] = dict(zip(g.frame.astype(int), g.kps))
    ball_of = {}
    if ball2d is not None and len(ball2d):
        b = ball2d[np.isfinite(ball2d.u)]
        ball_of = dict(zip(b.frame.astype(int), zip(b.u, b.v)))
    hand = (cfg or {}).get("pipeline", {}).get("shots", {}).get("handedness", {}) if cfg else {}
    ev = events.sort_values("frame").to_dict("records")
    rally_of = {}
    for r in rallies:
        for k, f in enumerate(r.get("hit_frames", [])):
            rally_of[f] = (r["id"], k)
    rows = []
    for i, e in enumerate(ev):
        if e["type"] != "hit":
            continue
        if int(e["frame"]) not in rally_of:
            continue  # contacts outside a rally (pre-serve ball bouncing, warm-up) are not shots
        rid, k = rally_of[int(e["frame"])]
        ft = hit_features(e, ev[:i], smooth, ptracks, court, k, hand.get(e.get("player", ""), "right"))
        nxt = ev[i + 1:]
        side = "forehand"
        if k == 0:
            shot, conf, mods = "serve", 0.8, []
        else:
            shot, conf, mods = rule_classify(ft, nxt, court)
            side = ft.get("_side", side)
            if model is not None:
                fam_m, conf_m = model.predict(ft)
                if fam_m and conf_m > conf:
                    shot, side = apply_family(shot, side, model.family(fam_m), ft)
                    conf = conf_m
            # swing-pose specialists (models/overhead.pt, models/side.pt) read the hitter's arm over the swing:
            # first overhead vs ground stroke, then forehand vs backhand, when enough of the swing is visible
            pid = e.get("player", "")
            if (side_model is not None or overhead_model is not None) and pid in kp_of:
                f0 = int(e["frame"])
                kps = {o: np.asarray(kp_of[pid][f0 + o], float).reshape(17, 3)
                       for o in range(SIDE_WIN[0], SIDE_WIN[1] + 1) if f0 + o in kp_of[pid]}
                seq, summ = side_inputs(kps, {o: ball_of.get(f0 + o) for o in range(SIDE_WIN[0], SIDE_WIN[1] + 1)},
                                        bool(ft.get("near_half") == 1.0), hand.get(pid, "right"))
                if summ["cover"] >= 0.3:
                    if overhead_model is not None:
                        p_oh = overhead_model(seq, summ)
                        ft["p_overhead"] = p_oh
                        is_oh = shot_family(shot, side) == "overhead"
                        if p_oh >= 0.5 and not is_oh:
                            shot, side = apply_family(shot, side, "overhead", ft)
                        elif p_oh < 0.5 and is_oh:
                            shot, side = apply_family(shot, side, side if side in ("forehand", "backhand")
                                                      else "forehand", ft)
                    if side_model is not None and shot_family(shot, side) in ("forehand", "backhand"):
                        p_fh = side_model(seq, summ)
                        ft["p_forehand"] = p_fh
                        shot, side = apply_family(shot, side, "forehand" if p_fh >= 0.5 else "backhand", ft)
            if k == 1 and shot in ("forehand", "backhand"):
                mods = mods + ["return"]
        # outcome of the shot: where it lands next (first floor bounce after it)
        land = next((n for n in nxt if n["type"] in ("floor_bounce", "hit")), None)
        rows.append({"frame": int(e["frame"]), "t": float(e["t_sub"]) if np.isfinite(e.get("t_sub", np.nan)) else float(e.get("t", np.nan)), "player": e.get("player", ""),
                     "team": (e.get("player") or " ")[0], "rally": rid, "idx": k, "shot": shot,
                     "side": side, "family": shot_family(shot, side), "p_forehand": ft.get("p_forehand", np.nan),
                     "p_overhead": ft.get("p_overhead", np.nan),
                     "modifiers": ";".join(mods), "conf": conf,
                     # a launch pinned at the 3D fit's speed bound is depth-ambiguous: its true speed is unknown
                     "speed_kmh": ft["speed_out"] * 3.6 if np.isfinite(ft["speed_out"]) and ft["speed_out"] < 0.98 * V_MAX else np.nan,
                     "contact_z": ft["contact_z"], "x": e.get("x", np.nan), "y": e.get("y", np.nan),
                     "land_x": land.get("x", np.nan) if land and land["type"] == "floor_bounce" else np.nan,
                     "land_y": land.get("y", np.nan) if land and land["type"] == "floor_bounce" else np.nan,
                     **{f"f_{k_}": ft[k_] for k_ in FEATURES}})
    return pd.DataFrame(rows)


class ShotModel:
    """Small MLP over FEATURES (+ missing-value flags); trained by training/train_shots.py."""

    def __init__(self, path):
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = ck["classes"]
        self.mu, self.sd = np.array(ck["mu"]), np.array(ck["sd"])
        self.net = build_mlp(len(FEATURES) * 2, len(self.classes))
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.torch = torch

    @classmethod
    def load(cls, path):
        """None (rules only) when the checkpoint was trained on a different feature set."""
        import logging
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("features") != FEATURES:
            logging.getLogger(__name__).warning("shot model %s was trained on other features; retrain it "
                                                "(training/train_shots.py). Using rules.", path)
            return None
        return cls(path)

    def predict(self, ft: dict) -> tuple[str, float]:
        x = featurize(ft, self.mu, self.sd)
        with self.torch.no_grad():
            p = self.torch.softmax(self.net(self.torch.tensor(x[None], dtype=self.torch.float32)), 1)[0].numpy()
        i = int(p.argmax())
        return self.classes[i], float(p[i])

    @staticmethod
    def family(c: str) -> str:
        """Model classes may be fine shot names (older models) or families: map either to a family."""
        return c if c in FAMILIES else shot_family(c)


def featurize(ft: dict, mu=None, sd=None) -> np.ndarray:
    v = np.array([ft.get(k, np.nan) for k in FEATURES], float)
    miss = ~np.isfinite(v)
    if mu is not None:
        v = (v - mu) / sd
    v[miss] = 0
    return np.concatenate([v, miss.astype(float)])


def build_mlp(n_in, n_out):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, n_out))
