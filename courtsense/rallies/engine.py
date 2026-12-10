"""Rallies, point outcomes (padel rules) and the score.

Rally segmentation: hits closer than `max_gap_s` belong to one rally; a rally ends at its deciding event
(or when the ball is lost). Point outcome is decided by rules on the event sequence after the last hit:
  last hitter's team T, opponents O
  * ball's first contact after the hit is the floor on O's half  -> legal shot; then
      - second floor bounce on O's half (no O hit)              -> T wins  (double_bounce)
      - ball leaves the court (over the wall / through a door)  -> T wins  (out)
      - O hits it                                               -> rally continues (not last hit)
  * first contact is a wall/mesh on O's half before the floor  -> T loses (wall_before_floor)
  * first floor contact on T's own half / net                   -> T loses (net)
  * nothing observed                                            -> T wins, low confidence (unforced? unknown)
Every outcome carries a confidence and can be corrected in the web UI (overrides.json).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..court import PadelCourt


def _team(h: dict) -> str:
    t = (h.get("player") or " ")[0]
    return t if t in ("A", "B") else ""


def net_crossings(ball: pd.DataFrame | None, f0: int, f1: int, hyst: float = 0.5) -> tuple[int, float]:
    """How often the 3D ball crossed the net between frames f0..f1 (with +-hyst m hysteresis), and the
    fraction of those frames that have a 3D ball at all."""
    if ball is None or ball.empty:
        return 0, 0.0
    y = ball.loc[(ball.frame >= f0) & (ball.frame <= f1), "y"].dropna().to_numpy()
    n, side = 0, 0
    for v in y:
        t = 1 if v > hyst else (-1 if v < -hyst else 0)
        if t and side and t != side:
            n += 1
        if t:
            side = t
    return n, len(y) / max(1, f1 - f0 + 1)


def segment_rallies(events: pd.DataFrame, fps: float, max_gap_s: float = 3.5, min_hits: int = 2,
                    touch_s: float = 1.2, ball: pd.DataFrame | None = None, min_cover: float = 0.5) -> list[dict]:
    """Group hits into rallies using padel's alternation rule: the ball must cross the net between
    two hits, so consecutive rally hits belong to alternating teams.

    1. A quick run of same-team "hits" (< touch_s apart) is one real contact plus touches: before a
       serve it is the server bouncing the ball (keep the last = the serve); inside a rally it is a
       duplicate/partner false positive (keep the most confident).
    2. A rally ends at a long gap or when the same team would hit twice — unless the 3D ball (if given)
       visibly went over the net and came back in between: then the opponents' return was simply missed
       by the hit detector (it misses ~20% of contacts), and the rally goes on.
    Rallies with fewer than min_hits hits are dropped (pre-serve handling between points)."""
    if events.empty:
        return []
    ev = events.sort_values("frame").to_dict("records")
    hits = [e for e in ev if e["type"] == "hit"]
    coll: list[dict] = []
    for h in hits:
        if coll and _team(h) and _team(h) == _team(coll[-1]) and (h["frame"] - coll[-1]["frame"]) / fps < touch_s:
            mid_rally = (len(coll) >= 2 and _team(coll[-2]) and _team(coll[-2]) != _team(h)
                         and (coll[-1]["frame"] - coll[-2]["frame"]) / fps <= max_gap_s)
            if not mid_rally or h.get("conf", 0) > coll[-1].get("conf", 0):
                coll[-1] = h
            continue
        coll.append(h)
    groups, cur = [], []
    for h in coll:
        same = bool(_team(h)) and _team(h) == _team(cur[-1]) if cur else False
        if same:
            n, cover = net_crossings(ball, int(cur[-1]["frame"]), int(h["frame"]))
            same = not (n >= 2 and cover >= min_cover)
        if cur and ((h["frame"] - cur[-1]["frame"]) / fps > max_gap_s or same):
            groups.append(cur)
            cur = []
        cur.append(h)
    if cur:
        groups.append(cur)
    groups = [g for g in groups if len(g) >= min_hits]
    out = []
    for i, hs in enumerate(groups):
        f0 = hs[0]["frame"]
        f_last = hs[-1]["frame"]
        nxt = groups[i + 1][0]["frame"] - int(0.5 * fps) if i + 1 < len(groups) else np.inf
        tail = [e for e in ev if f_last < e["frame"] <= min(f_last + max_gap_s * fps, nxt) and e["type"] != "hit"]
        f_end = tail[-1]["frame"] if tail else f_last + int(0.8 * fps)
        f_end = int(min(f_end, nxt)) if np.isfinite(nxt) else int(f_end)
        out.append({"id": i, "start_frame": int(max(0, f0 - int(0.5 * fps))), "end_frame": int(f_end + int(0.3 * fps)),
                    "serve_frame": int(f0), "hit_frames": [int(h["frame"]) for h in hs],
                    "n_shots": len(hs), "server": hs[0].get("player", ""),
                    "duration_s": float((f_end - f0) / fps)})
    return out


def _half(y: float) -> str:
    return "near" if y < 0 else "far"


def decide_point(rally: dict, events: pd.DataFrame, team_side: dict, court: PadelCourt) -> dict:
    """team_side: {'A': 'near'|'far', 'B': ...} at the time of the rally."""
    ev = events[(events.frame > rally["hit_frames"][-1]) & (events.frame <= rally["end_frame"])].sort_values("frame")
    last = events[events.frame == rally["hit_frames"][-1]]
    hitter = (last.player.iat[0] if len(last) else "") or ""
    T = hitter[:1] if hitter else ""
    if T not in ("A", "B"):
        return {"winner": None, "reason": "unknown", "conf": 0.0}
    O = "B" if T == "A" else "A"
    o_half = team_side.get(O, "far")
    t_half = team_side.get(T, "near")
    seq = [e for e in ev.to_dict("records") if e["type"] in ("floor_bounce", "back_glass", "side_glass", "net",
                                                                 "left_court")]
    conf_events = np.mean([e.get("conf", 0.5) for e in seq]) if seq else 0.3
    if not seq:
        return {"winner": T, "reason": "unreturned", "conf": 0.35, "last_hitter": hitter}
    first = seq[0]
    fy = first.get("y", first.get("hy", np.nan))
    if first["type"] == "net":
        return {"winner": O, "reason": "net", "conf": 0.6 * conf_events, "last_hitter": hitter}
    if first["type"] == "floor_bounce":
        if np.isfinite(fy) and _half(fy) == t_half:
            return {"winner": O, "reason": "net", "conf": 0.7 * conf_events, "last_hitter": hitter}
        # legal bounce on O's half; what happened next?
        for e in seq[1:]:
            y = e.get("y", e.get("hy", np.nan))
            if e["type"] == "floor_bounce" and (not np.isfinite(y) or _half(y) == o_half):
                return {"winner": T, "reason": "double_bounce", "conf": 0.85 * conf_events, "last_hitter": hitter}
            if e["type"] == "left_court":
                return {"winner": T, "reason": "out", "conf": 0.7 * conf_events, "last_hitter": hitter}
        return {"winner": T, "reason": "unreturned", "conf": 0.6 * conf_events, "last_hitter": hitter}
    if first["type"] in ("back_glass", "side_glass"):
        wy = first.get("y", first.get("hy", np.nan))
        if np.isfinite(wy) and _half(wy) == o_half:
            return {"winner": O, "reason": "wall_before_floor", "conf": 0.75 * conf_events, "last_hitter": hitter}
        return {"winner": O, "reason": "own_wall", "conf": 0.4 * conf_events, "last_hitter": hitter}
    if first["type"] == "left_court":
        return {"winner": O, "reason": "out", "conf": 0.6 * conf_events, "last_hitter": hitter}
    return {"winner": None, "reason": "unknown", "conf": 0.0, "last_hitter": hitter}


class PadelScore:
    """Points -> games -> sets with golden point or advantage, tiebreak at 6-6, configurable sets."""
    PTS = ["0", "15", "30", "40"]

    def __init__(self, fmt: str = "golden_point", sets_to_win: int = 2, final_set: str = "tiebreak"):
        self.fmt, self.sets_to_win, self.final_set = fmt, sets_to_win, final_set
        self.sets = []          # list of (A games, B games)
        self.games = {"A": 0, "B": 0}
        self.points = {"A": 0, "B": 0}
        self.tiebreak = False
        self.done = False
        self.server = None

    def _game_won(self, t):
        self.games[t] += 1
        self.points = {"A": 0, "B": 0}
        self.tiebreak = False
        a, b = self.games["A"], self.games["B"]
        if (max(a, b) >= 6 and abs(a - b) >= 2) or max(a, b) == 7:
            self.sets.append((a, b))
            self.games = {"A": 0, "B": 0}
            won = sum(1 for x, y in self.sets if (x > y) == (t == "A"))
            if won >= self.sets_to_win:
                self.done = True
        elif a == 6 and b == 6:
            self.tiebreak = True
        if self.server:
            self.server = "B" if self.server == "A" else "A"

    def point(self, t: str):
        if self.done or t not in ("A", "B"):
            return
        o = "B" if t == "A" else "A"
        self.points[t] += 1
        p, q = self.points[t], self.points[o]
        if self.tiebreak:
            if p >= 7 and p - q >= 2:
                self._game_won(t)
            return
        if self.fmt == "golden_point":
            if p >= 4:
                self._game_won(t)
        else:
            if p >= 4 and p - q >= 2:
                self._game_won(t)

    def label(self) -> str:
        sets = " ".join(f"{a}-{b}" for a, b in self.sets)
        g = f"{self.games['A']}-{self.games['B']}"
        if self.tiebreak:
            pt = f"{self.points['A']}-{self.points['B']}"
        else:
            def name(t, o):
                p, q = self.points[t], self.points[o]
                if p >= 3 and q >= 3:
                    return "40" if p == q else ("AD" if p > q else "40")
                return self.PTS[min(p, 3)]
            pt = f"{name('A', 'B')}-{name('B', 'A')}"
        return (sets + " | " if sets else "") + g + " | " + pt

    def state(self) -> dict:
        return {"sets": self.sets, "games": dict(self.games), "points": dict(self.points),
                "tiebreak": self.tiebreak, "label": self.label(), "done": self.done}


def build_rallies(events: pd.DataFrame, smooth: pd.DataFrame, court: PadelCourt, fps: float, cfg=None,
                  overrides: dict | None = None, ball: pd.DataFrame | None = None) -> tuple[list[dict], list[dict]]:
    rallies = segment_rallies(events, fps, ball=ball)
    sc = (cfg or {}).get("scoring", {}) if cfg else {}
    score = PadelScore(sc.get("format", "golden_point"), sc.get("sets_to_win", 2), sc.get("final_set", "tiebreak"))
    timeline = []
    overrides = overrides or {}
    for r in rallies:
        # which half is each team on during this rally (median y of its players)
        seg = smooth[(smooth.frame >= r["start_frame"]) & (smooth.frame <= r["end_frame"])] if not smooth.empty else smooth
        side = {}
        for t in ("A", "B"):
            ys = seg[seg.pid.str.startswith(t)].y if not seg.empty else []
            side[t] = ("near" if np.median(ys) < 0 else "far") if len(ys) else ("near" if t == "A" else "far")
        out = decide_point(r, events, side, court)
        ov = overrides.get(str(r["id"]))
        if ov:
            out = {**out, **ov, "conf": 1.0, "corrected": True}
        r.update({"winner": out.get("winner"), "reason": out.get("reason"), "conf": float(out.get("conf", 0)),
                  "last_hitter": out.get("last_hitter", ""), "corrected": bool(out.get("corrected", False)),
                  "sides": side, "uncertain": float(out.get("conf", 0)) < 0.5})
        if score.server is None and r.get("server"):
            score.server = r["server"][:1]
        r["score_before"] = score.label()
        if r["winner"]:
            score.point(r["winner"])
        r["score_after"] = score.label()
        timeline.append({"frame": r["end_frame"], "rally": r["id"], **score.state()})
    return rallies, timeline
