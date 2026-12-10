"""2D ball tracking from per-frame candidates.

1. Dead-ball suppression: a candidate that has a near-identical candidate in >=70 % of the frames of a
   +-static_seconds window is a ball lying on court / a fixed false positive (the reference demo's bug).
2. Tracklets: online constant-velocity linking with Hungarian assignment and a resolution-scaled gate.
3. Global selection: weighted interval scheduling picks the best set of time-disjoint tracklets.
4. Gap filling: short gaps bridged with a quadratic (ballistic-in-image) fit of both neighbours.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def suppress_static(c: pd.DataFrame, fps: float, static_s: float, static_px: float) -> pd.Series:
    if c.empty:
        return pd.Series(dtype=bool)
    W = max(3, int(static_s * fps))
    cell = max(2.0, 2 * static_px)
    key = list(zip((c.u // cell).astype(int), (c.v // cell).astype(int)))
    frames_by_cell = defaultdict(set)
    for k, f in zip(key, c.frame):
        frames_by_cell[k].add(int(f))
    arr = {k: np.array(sorted(v)) for k, v in frames_by_cell.items()}
    static = np.zeros(len(c), bool)
    fmin, fmax = int(c.frame.min()), int(c.frame.max())
    for i, ((cu, cv), f) in enumerate(zip(key, c.frame.astype(int))):
        fs = set()
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                a = arr.get((cu + du, cv + dv))
                if a is None:
                    continue
                lo, hi = np.searchsorted(a, f - W), np.searchsorted(a, f + W, side="right")
                fs.update(a[lo:hi].tolist())
        avail = min(fmax, f + W) - max(fmin, f - W) + 1   # window clipped at the clip boundaries
        static[i] = avail >= W and len(fs) >= 0.7 * avail
    return pd.Series(static, index=c.index)


def build_tracklets(c: pd.DataFrame, gate: float, max_skip: int = 3) -> list[dict]:
    by_f = {f: g for f, g in c.groupby("frame")}
    active, done = [], []
    for f in sorted(by_f):
        g = by_f[f]
        pts = g[["u", "v"]].to_numpy()
        sc = g.score.to_numpy()
        still = []
        for t in active:
            if f - t["frames"][-1] > max_skip:
                done.append(t)
            else:
                still.append(t)
        active = still
        C = np.full((len(active), len(pts)), 1e6)
        for a, t in enumerate(active):
            dtf = f - t["frames"][-1]
            last = np.array(t["pts"][-1])
            vel = (last - np.array(t["pts"][-2])) / (t["frames"][-1] - t["frames"][-2]) if len(t["pts"]) >= 2 else 0
            pred = last + vel * dtf
            d = np.linalg.norm(pts - pred, axis=1)
            g_ = gate * (0.6 if len(t["pts"]) >= 2 else 1.0) * dtf + 4
            ok = d < g_
            C[a, ok] = d[ok] / g_ - 0.3 * sc[ok]
        used = set()
        if len(active) and len(pts):
            r, cc = linear_sum_assignment(C)
            for a, b in zip(r, cc):
                if C[a, b] < 1e5:
                    active[a]["frames"].append(f)
                    active[a]["pts"].append(tuple(pts[b]))
                    active[a]["scores"].append(float(sc[b]))
                    used.add(b)
        for b in range(len(pts)):
            if b not in used:
                active.append({"frames": [f], "pts": [tuple(pts[b])], "scores": [float(sc[b])]})
    done += active
    return done


def select_tracklets(tr: list[dict], min_len: int = 3) -> list[dict]:
    cand = [t for t in tr if len(t["frames"]) >= min_len or max(t["scores"]) > 0.6]
    for t in cand:
        t["start"], t["end"] = t["frames"][0], t["frames"][-1]
        # tracklets that barely move (in image) are suspicious even if not long enough to be "static"
        p = np.array(t["pts"])
        motion = np.linalg.norm(p.max(0) - p.min(0))
        t["w"] = float(np.sum(t["scores"])) + 0.05 * len(t["frames"])
        if len(p) >= 4 and motion < 2.5:   # a live ball moves; a parked one doesn't
            t["w"] = -1.0
    cand = [t for t in cand if t["w"] > 0]
    cand.sort(key=lambda t: t["end"])
    ends = [t["end"] for t in cand]
    n = len(cand)
    best = [0.0] * (n + 1)
    choice = [False] * n
    prev = []
    for i, t in enumerate(cand):
        j = int(np.searchsorted(ends, t["start"], side="left"))  # tracklets ending strictly before start
        prev.append(j)
        take = t["w"] + best[j]
        if take > best[i]:
            best[i + 1] = take
            choice[i] = True
        else:
            best[i + 1] = best[i]
    sel = []
    i = n - 1
    while i >= 0:
        if choice[i] and cand[i]["w"] + best[prev[i]] >= best[i]:
            sel.append(cand[i])
            i = prev[i] - 1
        else:
            i -= 1
    return sorted(sel, key=lambda t: t["start"])


def _poly(t, y, deg):
    deg = min(deg, len(t) - 1)
    return np.polyfit(t, y, deg) if deg >= 0 else None


def fill_gap(tl, ul, vl, tr, ur, vr, tm, tol_px: float = 3.0, max_miss_px: float = 60.0):
    """Interpolate the ball over frames tm from the detections before (tl,ul,vl) and after (tr,ur,vr).

    1. If one quadratic explains both sides (max residual <= tol_px) the flight is smooth: use it.
    2. Otherwise an event (hit / bounce / wall) happened inside the gap: extrapolate the left flight
       forward and the right flight backward and switch where the two paths come closest, which
       preserves the direction on both sides and puts the turn at the estimated contact point.
    3. If the two paths never meet (closer than max_miss_px), nothing is filled: no fabricated ball.
    Returns (u, v) arrays for tm, or None."""
    t = np.r_[tl, tr].astype(float)
    u = np.r_[ul, ur]
    v = np.r_[vl, vr]
    if len(t) >= 4:
        fu, fv = _poly(t, u, 2), _poly(t, v, 2)
        res = np.hypot(np.polyval(fu, t) - u, np.polyval(fv, t) - v)
        if res.max() <= tol_px:
            return np.polyval(fu, tm), np.polyval(fv, tm)
    elif len(t) >= 2 and (len(tl) < 2 or len(tr) < 2):
        fu, fv = _poly(t, u, 1), _poly(t, v, 1)
        return np.polyval(fu, tm), np.polyval(fv, tm)
    if len(tl) < 2 or len(tr) < 2:
        return None
    # one side each: quadratic if 3+ points, else linear (keeps each side's direction)
    lu, lv = _poly(tl.astype(float), ul, 2 if len(tl) >= 3 else 1), _poly(tl.astype(float), vl, 2 if len(tl) >= 3 else 1)
    ru, rv = _poly(tr.astype(float), ur, 2 if len(tr) >= 3 else 1), _poly(tr.astype(float), vr, 2 if len(tr) >= 3 else 1)
    ts = np.linspace(tl[-1], tr[0], 4 * int(tr[0] - tl[-1]) + 1)
    d = np.hypot(np.polyval(lu, ts) - np.polyval(ru, ts), np.polyval(lv, ts) - np.polyval(rv, ts))
    k = int(np.argmin(d))
    if d[k] > max_miss_px:
        return None
    t_sw = ts[k]
    pu = np.where(tm <= t_sw, np.polyval(lu, tm), np.polyval(ru, tm))
    pv = np.where(tm <= t_sw, np.polyval(lv, tm), np.polyval(rv, tm))
    return pu, pv


def track_ball(cands: pd.DataFrame, n_frames: int, fps: float, width: int, cfg) -> pd.DataFrame:
    tc = cfg["pipeline"]["tracking_ball"]
    scale = width / 1920.0
    frames = np.arange(n_frames)
    out = pd.DataFrame({"frame": frames, "u": np.nan, "v": np.nan, "score": 0.0, "state": "none", "seg": -1})
    if cands.empty:
        return out
    c = cands.copy()
    c["static"] = suppress_static(c, fps, tc.get("static_seconds", 0.5), tc.get("static_px", 3.0) * scale)
    live = c[~c.static]
    gate = tc.get("gate_px", 120) * scale * (30.0 / fps)
    tr = select_tracklets(build_tracklets(live, gate))
    U = np.full(n_frames, np.nan)
    V = np.full(n_frames, np.nan)
    S = np.zeros(n_frames)
    seg = np.full(n_frames, -1)
    state = np.array(["none"] * n_frames, dtype=object)
    for k, t in enumerate(tr):
        for f, (u, v), s in zip(t["frames"], t["pts"], t["scores"]):
            if 0 <= f < n_frames:
                U[f], V[f], S[f], seg[f], state[f] = u, v, s, k, "det"
    # short gaps: event-aware, direction-preserving interpolation (see fill_gap)
    max_gap = int(tc.get("max_gap", 12) * fps / 30.0)
    det_idx = np.flatnonzero(state == "det")
    for a, b in zip(det_idx[:-1], det_idx[1:]):
        gap = b - a - 1
        if gap <= 0 or gap > max_gap:
            continue
        jump = np.hypot(U[b] - U[a], V[b] - V[a])
        if jump > gate * (gap + 1) * 0.8:
            continue
        i = np.searchsorted(det_idx, a)
        left = det_idx[max(0, i - 4): i + 1]
        left = left[left >= a - 8]
        right = det_idx[i + 1: i + 6]
        right = right[right <= b + 8]
        filled = fill_gap(left, U[left], V[left], right, U[right], V[right], np.arange(a + 1, b),
                          tol_px=3.0 * scale, max_miss_px=gate * 0.5)
        if filled is None:
            continue
        mid = np.arange(a + 1, b)
        U[mid], V[mid] = filled
        state[mid] = "interp"
        seg[mid] = seg[a]
    out["u"], out["v"], out["score"], out["state"], out["seg"] = U, V, S, state, seg
    return out
