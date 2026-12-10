"""Fixed-cardinality 4-player tracker in court coordinates.

Never spawns a 5th identity: 4 slots (A1, A2 = team A, B1, B2 = team B) are matched to the
detections inside the enclosure each frame by Hungarian assignment on
  world distance (gated, gate grows while a slot coasts) + torso appearance + team-side prior.
Teams are tied to a court half; change of ends (odd games) is detected when both teams are found
on the opposite half for a sustained period, and the side prior flips.
A second, backward pass is run and the pass with the lower total cost per frame window is kept
(cheap offline smoothing of identity decisions).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

SLOTS = ["A1", "A2", "B1", "B2"]
TEAM = {"A1": "A", "A2": "A", "B1": "B", "B2": "B"}


def _app_dist(a: np.ndarray, b: np.ndarray) -> float:
    # Hellinger distance between histograms (shirt part dominates)
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))) / 2.0)))


class _Slot:
    def __init__(self, name, xy, app, frame):
        self.name = name
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([0.3, 0.3, 1.0, 1.0])
        self.app = app.copy()
        self.last = frame
        self.hits = 1

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = 4.0  # accel noise (m/s^2)^2 -> players change direction quickly
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q

    def update(self, z, R, app, frame, alpha=0.05):
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.app = (1 - alpha) * self.app + alpha * app
        self.last = frame
        self.hits += 1


def _init_assignment(dets: pd.DataFrame, near_team: str) -> dict:
    far_team = "B" if near_team == "A" else "A"
    near = dets[dets.gy < 0].sort_values("score", ascending=False).head(2).sort_values("gx")
    far = dets[dets.gy >= 0].sort_values("score", ascending=False).head(2).sort_values("gx")
    out = {}
    for team, grp in ((near_team, near), (far_team, far)):
        for k, (i, _) in enumerate(grp.iterrows()):
            out[f"{team}{k + 1}"] = i
    return out


def track_players(dets: pd.DataFrame, feats: np.ndarray, fps: float, appearance_weight: float = 0.35,
                  gate_m: float = 1.6, pixel_sigma: float = 3.0, cam=None) -> pd.DataFrame:
    """dets: rows of PlayerDetector.run (must include frame, t, gx, gy, score). Returns dets with
    'pid' (A1..B2 or '' for non-players) and 'team'."""
    if dets.empty:
        return dets.assign(pid=pd.Series(dtype=str), team=pd.Series(dtype=str))
    dets = dets.reset_index(drop=True)
    fwd = _pass(dets, feats, fps, appearance_weight, gate_m, cam, reverse=False)
    bwd = _pass(dets, feats, fps, appearance_weight, gate_m, cam, reverse=True, seed=fwd)
    # agree: keep forward; where they disagree pick the assignment with better appearance agreement
    pid = _reconcile(dets, fwd["pid"], bwd["pid"], fps)
    # one detection per slot per frame (resolve rare duplicates by score)
    out = dets.copy()
    out["pid"] = pid.values
    dup = out[out.pid != ""].duplicated(["frame", "pid"], keep=False)
    if dup.any():
        idx = out[out.pid != ""][dup].sort_values("score", ascending=False).duplicated(["frame", "pid"]).pipe(
            lambda s: s[s].index)
        out.loc[idx, "pid"] = ""
    out["team"] = out["pid"].map(lambda p: TEAM.get(p, ""))
    return out


def _reconcile(dets: pd.DataFrame, fwd: pd.Series, bwd: pd.Series, fps: float,
               vmax: float = 7.0) -> pd.Series:
    """Merge the forward and backward identity passes.

    Teammates usually wear the same kit, so appearance cannot settle a disagreement between the
    passes. Instead each maximal run of frames where the passes disagree takes one pass's labelling
    *as a whole* (never mixing per detection, which can give two detections the same slot), choosing
    the pass whose trajectories join the agreed frames on either side with the smallest excess
    jumps beyond a plausible player speed. Detections the chosen pass left blank inherit the other
    pass's label when that slot is still free in the frame."""
    fwd = fwd.astype(str)
    bwd = bwd.astype(str)
    out = fwd.copy()
    if (fwd == bwd).all():
        return out
    frames = np.sort(dets.frame.unique())
    groups = {f: g.index.to_numpy() for f, g in dets.groupby("frame")}
    gx = dets.gx.to_numpy()
    gy = dets.gy.to_numpy()
    agree = np.array([(fwd.loc[groups[f]] == bwd.loc[groups[f]]).all() for f in frames])

    def positions(lab, f):
        return {lab.at[i]: (gx[i], gy[i]) for i in groups[f] if lab.at[i]}

    def walk_cost(lab, seq):
        last, cost = {}, 0.0
        for f, L in seq:
            for s, p in positions(L, f).items():
                if s in last:
                    (q, fq) = last[s]
                    d = float(np.hypot(p[0] - q[0], p[1] - q[1]))
                    dt = max(1, f - fq) / fps
                    cost += max(0.0, d - vmax * dt) + 0.02 * d
                last[s] = (p, f)
        return cost

    k = 0
    n = len(frames)
    while k < n:
        if agree[k]:
            k += 1
            continue
        a = k
        while k < n and not agree[k]:
            k += 1
        run = frames[a:k]
        ctx_prev = [(frames[a - 1], fwd)] if a > 0 else []
        ctx_next = [(frames[k], fwd)] if k < n else []
        cf = walk_cost(fwd, ctx_prev + [(f, fwd) for f in run] + ctx_next)
        cb = walk_cost(bwd, ctx_prev + [(f, bwd) for f in run] + ctx_next)
        chosen, other = (bwd, fwd) if cb < cf else (fwd, bwd)
        for f in run:
            idx = groups[f]
            used = {chosen.at[i] for i in idx if chosen.at[i]}
            for i in idx:
                lab = chosen.at[i]
                if not lab and other.at[i] and other.at[i] not in used:
                    lab = other.at[i]
                    used.add(lab)
                out.at[i] = lab
    return out


def _pass(dets, feats, fps, aw, gate_m, cam, reverse=False, seed=None) -> pd.DataFrame:
    frames = np.sort(dets.frame.unique())
    if reverse:
        frames = frames[::-1]
    by_frame = {f: g for f, g in dets.groupby("frame")}
    slots: dict[str, _Slot] = {}
    near_team = "A"
    side_votes = 0
    pid = pd.Series([""] * len(dets), index=dets.index)
    prev = None
    for f in frames:
        g = by_frame[f]
        dt = abs(f - prev) / fps if prev is not None else 1.0 / fps
        prev_f = prev if prev is not None else f
        prev = f
        if len(slots) < 4:
            # (re)initialise from the first frame with 2 people on each half (or the seed assignment)
            if seed is not None:
                sg = seed.loc[g.index]
                ids = {p: i for i, p in zip(sg.index, sg.pid) if p}
                if len(ids) == 4:
                    for p, i in ids.items():
                        slots[p] = _Slot(p, (g.at[i, "gx"], g.at[i, "gy"]), feats[i], f)
                        pid.at[i] = p
                    near_team = TEAM[min(ids, key=lambda p: g.at[ids[p], "gy"])]
                    continue
            if (g.gy < 0).sum() >= 2 and (g.gy >= 0).sum() >= 2:
                for p, i in _init_assignment(g, near_team).items():
                    slots[p] = _Slot(p, (g.at[i, "gx"], g.at[i, "gy"]), feats[i], f)
                    pid.at[i] = p
            continue
        names = list(slots)
        for s in slots.values():
            if s.last != prev_f:
                s.x[2:] *= 0.85 ** max(1, abs(f - prev_f))  # coasting: decay velocity, don't fly off
            s.predict(dt)
        idx = g.index.to_numpy()
        C = np.full((len(names), len(idx)), 1e3)
        for a, n in enumerate(names):
            s = slots[n]
            lost = abs(f - s.last) / fps
            gate = gate_m + 3.0 * lost
            if lost > 0.3:
                gate = max(gate, 14.0)  # only 4 players exist: a lost slot may re-acquire anywhere
            team_near = TEAM[n] == near_team
            for b, i in enumerate(idx):
                d = np.hypot(g.at[i, "gx"] - s.x[0], g.at[i, "gy"] - s.x[1])
                if d > gate:
                    continue
                y = g.at[i, "gy"]
                wrong_side = (y > 1.0) if team_near else (y < -1.0)
                c = d / gate + aw * _app_dist(feats[i], s.app) * 2 + (0.8 if wrong_side else 0.0)
                c += 0.15 * (1 - g.at[i, "score"])
                C[a, b] = c
        r, c = linear_sum_assignment(C)
        for a, b in zip(r, c):
            if C[a, b] >= 1e3:
                continue
            i = idx[b]
            n = names[a]
            R = np.eye(2) * (0.15 if abs(g.at[i, "gy"]) < 5 else 0.35) ** 2
            slots[n].update(np.array([g.at[i, "gx"], g.at[i, "gy"]]), R, feats[i], f)
            pid.at[i] = n
        # change of ends: both teams persistently on the "wrong" half
        ys = {TEAM[n]: [] for n in names}
        for n in names:
            if slots[n].last == f:
                ys[TEAM[n]].append(slots[n].x[1])
        if ys.get(near_team) and ys.get("B" if near_team == "A" else "A"):
            near_y = np.mean(ys[near_team])
            far_y = np.mean(ys["B" if near_team == "A" else "A"])
            side_votes = side_votes + 1 if (near_y > 2 and far_y < -2) else max(0, side_votes - 2)
            if side_votes > 2 * fps:
                near_team = "B" if near_team == "A" else "A"
                side_votes = 0
    return pd.DataFrame({"pid": pid})
