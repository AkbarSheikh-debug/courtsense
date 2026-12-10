"""Monocular 3D ball trajectory by rally-level physics fitting.

Why one camera suffices: between events the ball is ballistic; known g and known frame times fix the
metric scale, so a calibrated camera + physics determines the 3D arc (cf. TT3D, "Where Is The Ball").

Per chunk (continuous stretch of 2D track), segments are split at events. Unknowns per segment:
p0, v0 at the segment start; per internal event a sub-frame time offset tau in [-0.5, 0.5] frames.
Flight model: gravity + linear-equivalent drag (k = k_quad * |v0|), closed form -> fast & smooth.
Residuals: Huber reprojection (px) | continuity at events | contact constraints
(floor z=r, wall planes, net plane, hitter reach) | enclosure soft bounds.
Ambiguous event labels are re-tested with their alternative and the lower-cost label kept.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from ..camera import Camera
from ..court import PadelCourt

log = logging.getLogger(__name__)
G = np.array([0.0, 0.0, -9.81])
BALL_R = 0.033
V_MAX = 45.0  # m/s: fastest padel smashes are ~160 km/h; faster launches are depth-ambiguity artefacts


def robust(r: np.ndarray, f: float = 1.5) -> np.ndarray:
    """Huber applied to reprojection residuals only (constraints stay quadratic = hard-ish)."""
    a = np.abs(r)
    out = r.copy()
    big = a > f
    out[big] = np.sign(r[big]) * np.sqrt(2 * f * a[big] - f * f)
    return out


def quad_drag_coef(cfg) -> float:
    b = cfg.get("ball", {}) if cfg else {}
    r = b.get("diameter_m", 0.0656) / 2
    return 0.5 * 1.2 * b.get("drag_cd", 0.55) * np.pi * r * r / b.get("mass_kg", 0.057)


def flight(p0: np.ndarray, v0: np.ndarray, dt: np.ndarray, kq: float, acc: np.ndarray | None = None):
    """Closed-form flight with linear-equivalent drag. p0,v0 (3,), dt (N,) -> pos (N,3), vel (N,3).
    acc: optional extra constant acceleration (spin / Magnus) added to gravity."""
    kl = max(1e-3, kq * float(np.linalg.norm(v0)))
    e = np.exp(-kl * dt)[:, None]
    gk = (G if acc is None else G + acc) / kl
    pos = p0[None] + gk[None] * dt[:, None] + (v0 - gk)[None] * (1 - e) / kl
    vel = gk[None] + (v0 - gk)[None] * e
    return pos, vel


class ChunkFit:
    def __init__(self, cam: Camera, court: PadelCourt, fps: float, kq: float, frames: np.ndarray, uv: np.ndarray,
                 sig: np.ndarray, events: list[dict], player_pos: dict, spin_sigma: float | None = None):
        self.cam, self.court, self.fps, self.kq = cam, court, fps, kq
        # optional per-segment constant extra acceleration (topspin/slice Magnus force), Gaussian prior
        self.spin_sigma = spin_sigma
        self.frames, self.uv, self.sig = frames, uv, sig
        self.events = events          # internal events (between segments), sorted by frame
        self.player_pos = player_pos  # (pid, frame) -> (x, y)
        self.nseg = len(events) + 1
        self.t = frames / fps
        bounds_f = [frames[0]] + [e["frame"] for e in events] + [frames[-1] + 1]
        self.seg_of = np.searchsorted(np.array([e["frame"] for e in events]), frames, side="right")
        # the event frame itself is a contact/blur frame: excluded from both neighbouring segments
        ev_frames = {e["frame"] for e in events}
        self.use = np.array([f not in ev_frames for f in frames])
        self.bounds_f = bounds_f

    # parameter vector: [p0(3) v0(3)] * nseg + tau * n_events [+ spin acc(3) * nseg]
    def unpack(self, x):
        ps = x[: 6 * self.nseg].reshape(self.nseg, 6)
        tau = x[6 * self.nseg: 6 * self.nseg + len(self.events)]
        return ps, tau

    def accs(self, x):
        if not self.spin_sigma:
            return [None] * self.nseg
        a0 = 6 * self.nseg + len(self.events)
        return list(x[a0: a0 + 3 * self.nseg].reshape(self.nseg, 3))

    def seg_start_time(self, tau, s):
        if s == 0:
            return self.t[0]
        return self.events[s - 1]["frame"] / self.fps + tau[s - 1] / self.fps

    def positions(self, x, frames_t=None, seg_idx=None):
        ps, tau = self.unpack(x)
        t = self.t if frames_t is None else frames_t
        si = self.seg_of if seg_idx is None else seg_idx
        P = np.zeros((len(t), 3))
        V = np.zeros((len(t), 3))
        acc = self.accs(x)
        for s in range(self.nseg):
            m = si == s
            if not m.any():
                continue
            t0 = self.seg_start_time(tau, s)
            P[m], V[m] = flight(ps[s, :3], ps[s, 3:], t[m] - t0, self.kq, acc[s])
        return P, V

    def constraint_res(self, x):
        ps, tau = self.unpack(x)
        acc = self.accs(x)
        out = []
        hw, hl = self.court.hw, self.court.hl
        for i, e in enumerate(self.events):
            s = i + 1
            T = self.seg_start_time(tau, s)
            prev = ps[s - 1]
            t0p = self.seg_start_time(tau, s - 1)
            pe, ve = flight(prev[:3], prev[3:], np.array([T - t0p]), self.kq, acc[s - 1])
            pe, ve = pe[0], ve[0]
            p0, v0 = ps[s, :3], ps[s, 3:]
            wc = 60.0  # 1 cm discontinuity ~ 0.6 px
            out.append(wc * (pe - p0))
            typ = e["type"]
            wb = 40.0
            if typ == "floor_bounce":
                out.append([wb * (p0[2] - BALL_R), 5.0 * max(0.0, ve[2]), 5.0 * max(0.0, -v0[2])])
            elif typ == "back_glass":
                sy = np.sign(p0[1]) if p0[1] != 0 else 1
                out.append([wb * (abs(p0[1]) - (hl - BALL_R)), 5.0 * max(0.0, -sy * ve[1]), 5.0 * max(0.0, sy * v0[1])])
            elif typ == "side_glass":
                sx = np.sign(p0[0]) if p0[0] != 0 else 1
                out.append([wb * (abs(p0[0]) - (hw - BALL_R)), 5.0 * max(0.0, -sx * ve[0]), 5.0 * max(0.0, sx * v0[0])])
            elif typ == "net":
                out.append([wb * p0[1], 0.0, 0.0])
            elif typ == "hit":
                pp = self.player_pos.get((e.get("player", ""), e["frame"]))
                if pp is not None:
                    d = np.hypot(p0[0] - pp[0], p0[1] - pp[1])
                    out.append([10.0 * max(0.0, d - 1.5), 10.0 * max(0.0, p0[2] - 3.3), 10.0 * max(0.0, 0.05 - p0[2])])
                else:
                    out.append([10.0 * max(0.0, p0[2] - 3.3), 10.0 * max(0.0, 0.05 - p0[2]), 0.0])
            else:
                out.append([0.0, 0.0, 0.0])
        return np.concatenate([np.ravel(o) for o in out]) if out else np.zeros(0)

    def residuals(self, x):
        P, _ = self.positions(x)
        uv = self.cam.project(P)
        r = (uv - self.uv) / self.sig[:, None]
        r[~self.use] = 0
        r = robust(np.nan_to_num(r, nan=100.0))
        # enclosure: ball can't be below the floor or far outside the walls (soft)
        hw, hl = self.court.hw, self.court.hl
        enc = np.concatenate([np.maximum(0, -P[:, 2]) * 30,
                              np.maximum(0, np.abs(P[:, 0]) - hw - 1.0) * 10,
                              np.maximum(0, np.abs(P[:, 1]) - hl - 0.5) * 10])
        ps, _ = self.unpack(x)
        vcap = np.maximum(0, np.linalg.norm(ps[:, 3:], axis=1) - V_MAX) * 5.0
        parts = [r.ravel(), self.constraint_res(x), enc, vcap]
        if self.spin_sigma:
            a0 = 6 * self.nseg + len(self.events)
            parts.append(x[a0: a0 + 3 * self.nseg] / self.spin_sigma)
        return np.concatenate(parts)

    def sparsity(self):
        n_obs = len(self.frames)
        n_ev = len(self.events)
        n_spin = 3 * self.nseg if self.spin_sigma else 0
        a0 = 6 * self.nseg + n_ev
        n_par = 6 * self.nseg + n_ev + n_spin
        n_res = 2 * n_obs + 6 * n_ev + 3 * n_obs + self.nseg + n_spin
        S = lil_matrix((n_res, n_par), dtype=int)
        if n_spin:
            base = 2 * n_obs + 6 * n_ev + 3 * n_obs + self.nseg
            for j in range(n_spin):
                S[base + j, a0 + j] = 1
        for s_ in range(self.nseg):
            for c in range(6 * s_, 6 * s_ + 6):
                S[2 * n_obs + 6 * n_ev + 3 * n_obs + s_, c] = 1
        for k, s in enumerate(self.seg_of):
            cols = list(range(6 * s, 6 * s + 6)) + ([6 * self.nseg + s - 1] if s > 0 else [])
            if n_spin:
                cols += list(range(a0 + 3 * s, a0 + 3 * s + 3))
            for c in cols:
                S[2 * k, c] = S[2 * k + 1, c] = 1
                for j in range(3):
                    S[2 * n_obs + 6 * n_ev + j * n_obs + k, c] = 1
        for i in range(n_ev):
            rows = range(2 * n_obs + 6 * i, 2 * n_obs + 6 * i + 6)
            cols = list(range(6 * i, 6 * i + 12)) + [6 * self.nseg + i] + ([6 * self.nseg + i - 1] if i > 0 else [])
            if n_spin:
                cols += list(range(a0 + 3 * i, a0 + 3 * i + 3))
            for r_ in rows:
                for c in cols:
                    S[r_, c] = 1
        return S

    def _naive(self, s):
        bnd = self.bounds_f
        f0, f1 = bnd[s], max(bnd[s] + 1, bnd[s + 1] - 1)
        p_start = self._anchor(s, start=True, frame=f0)
        p_end = self._anchor(s, start=False, frame=f1)
        T = max(1.0 / self.fps, (f1 - f0) / self.fps)
        return np.r_[p_start, (p_end - p_start - 0.5 * G * T * T) / T]

    def _seg_t0(self, s):
        return self.t[0] if s == 0 else self.events[s - 1]["frame"] / self.fps

    def _fit_segment(self, s, x0, tie=None):
        """Fit one segment's p0,v0 to its own observations; tie=(time, point) pins a boundary point."""
        m = (self.seg_of == s) & self.use
        t0 = self._seg_t0(s)
        ts, uv, sg = self.t[m] - t0, self.uv[m], self.sig[m]
        ev_start = self.events[s - 1] if s > 0 else None

        def r(x):
            P, V = flight(x[:3], x[3:], ts, self.kq)
            rr = [robust(np.nan_to_num(((self.cam.project(P) - uv) / sg[:, None]).ravel(), nan=100.0))]
            if tie is not None:
                Pt, _ = flight(x[:3], x[3:], np.array([tie[0] - t0]), self.kq)
                rr.append(60.0 * (Pt[0] - tie[1]))
            if ev_start is not None and ev_start["type"] == "floor_bounce":
                rr.append([40.0 * (x[2] - BALL_R)])
            rr.append(np.maximum(0, -P[:, 2]) * 30)
            rr.append([max(0.0, float(np.linalg.norm(x[3:])) - V_MAX) * 5.0])
            return np.concatenate([np.ravel(a) for a in rr])

        res = least_squares(r, x0, max_nfev=150)
        return res.x, res.cost, int(m.sum())

    def _multistart(self, s, guess):
        """Fit segment s alone from several starting depths along its first observation's ray
        (gravity fixes the metric scale, so the best reprojection picks the depth)."""
        m = np.flatnonzero((self.seg_of == s) & self.use)
        o, d = self.cam.rays(self.uv[m[0]][None])
        o1, d1 = self.cam.rays(self.uv[m[-1]][None])
        s_max = np.linalg.norm(o) * 1.6
        T = max(1.0 / self.fps, (self.t[m[-1]] - self.t[m[0]]))
        best = None
        for depth_frac in (0.35, 0.5, 0.65, 0.8, 0.95):
            P0 = o + d[0] * s_max * depth_frac
            if P0[2] < 0.05 or P0[2] > 8:
                continue
            for end_frac in (depth_frac, depth_frac - 0.12, depth_frac + 0.12):
                P1 = o1 + d1[0] * s_max * end_frac
                cand = guess.copy()
                cand[3:] = (P1 - P0 - 0.5 * G * T * T) / T
                dt0 = self.t[m[0]] - self._seg_t0(s)
                cand[:3] = P0 - cand[3:] * dt0
                xs, cost, _ = self._fit_segment(s, cand)
                if best is None or cost < best[1]:
                    best = (xs, cost)
        return best

    def initial(self) -> np.ndarray:
        """Independent multi-start fit of every well-observed segment (a bad segment can no longer
        corrupt its neighbours), then short segments are chained from the nearest fitted neighbour,
        tied to the shared event point."""
        n_obs = np.array([((self.seg_of == s) & self.use).sum() for s in range(self.nseg)])
        segp = [self._naive(s) for s in range(self.nseg)]
        fitted = np.zeros(self.nseg, bool)
        for s in range(self.nseg):
            if n_obs[s] >= 6:
                b = self._multistart(s, segp[s])
                if b is not None:
                    segp[s] = b[0]
                    fitted[s] = True
        if not fitted.any() and n_obs.max() >= 3:
            a = int(np.argmax(n_obs))
            b = self._multistart(a, segp[a])
            if b is not None:
                segp[a], fitted[a] = b[0], True
        # forward chaining into unfitted segments
        for s in range(1, self.nseg):
            if fitted[s] or not fitted[s - 1]:
                continue
            T = self._seg_t0(s)
            Pe, _ = flight(segp[s - 1][:3], segp[s - 1][3:], np.array([T - self._seg_t0(s - 1)]), self.kq)
            x0 = segp[s].copy()
            x0[:3] = Pe[0]
            if n_obs[s] >= 3:
                x0, _, _ = self._fit_segment(s, x0, tie=(T, Pe[0]))
            segp[s] = x0
            fitted[s] = True
        # backward chaining for leading unfitted segments
        for s in range(self.nseg - 2, -1, -1):
            if fitted[s] or not fitted[s + 1]:
                continue
            T = self._seg_t0(s + 1)
            Ps = segp[s + 1][:3]
            x0 = segp[s].copy()
            dtT = T - self._seg_t0(s)
            x0[:3] = Ps - x0[3:] * dtT - 0.5 * G * dtT * dtT
            if n_obs[s] >= 3:
                x0, _, _ = self._fit_segment(s, x0, tie=(T, Ps))
            segp[s] = x0
            fitted[s] = True
        return np.concatenate(segp + [np.zeros(len(self.events))] + ([np.zeros(3 * self.nseg)] if self.spin_sigma else []))

    def _anchor(self, s, start, frame):
        """3D guess for the start/end of segment s from its bounding event (plane / hitter) or a 1 m plane."""
        ev = None
        if start and s > 0:
            ev = self.events[s - 1]
        if not start and s < self.nseg - 1:
            ev = self.events[s]
        k = int(np.clip(np.searchsorted(self.frames, frame), 0, len(self.frames) - 1))
        uv = self.uv[k][None]
        if ev is not None and ev["type"] in ("floor_bounce",):
            P = self.cam.pixel_to_plane(uv, (0, 0, BALL_R), (0, 0, 1))[0]
        elif ev is not None and ev["type"] == "back_glass":
            sy = 1 if (ev.get("hy") or 1) > 0 else -1
            P = self.cam.pixel_to_plane(uv, (0, sy * (self.court.hl - BALL_R), 0), (0, 1, 0))[0]
        elif ev is not None and ev["type"] == "side_glass":
            sx = 1 if (ev.get("hx") or 1) > 0 else -1
            P = self.cam.pixel_to_plane(uv, (sx * (self.court.hw - BALL_R), 0, 0), (1, 0, 0))[0]
        elif ev is not None and ev["type"] == "hit" and (ev.get("player", ""), ev["frame"]) in self.player_pos:
            px, py = self.player_pos[(ev["player"], ev["frame"])]
            o, d = self.cam.rays(uv)
            # point on the ray closest to the player's vertical axis
            a = np.array([px, py, 0.0])
            dd = d[0]
            w = o - a
            dh = dd[:2]
            s_ = -(w[:2] @ dh) / max(1e-9, dh @ dh)
            P = o + s_ * dd
        else:
            P = self.cam.pixel_to_plane(uv, (0, 0, 1.0), (0, 0, 1))[0]
        if not np.isfinite(P).all():
            P = np.array([0.0, 0.0, 1.0])
        P[0] = np.clip(P[0], -self.court.hw, self.court.hw)
        P[1] = np.clip(P[1], -self.court.hl, self.court.hl)
        P[2] = np.clip(P[2], 0.03, 8.0)
        return P

    def solve(self, x0=None, max_nfev=200):
        x0 = self.initial() if x0 is None else x0
        n_ev = len(self.events)
        lb = np.full(len(x0), -np.inf)
        ub = np.full(len(x0), np.inf)
        if n_ev:
            lb[6 * self.nseg: 6 * self.nseg + n_ev] = -0.5
            ub[6 * self.nseg: 6 * self.nseg + n_ev] = 0.5
        if self.spin_sigma:
            if len(x0) == 6 * self.nseg + n_ev:  # warm start from a fit without spin
                x0 = np.r_[x0, np.zeros(3 * self.nseg)]
                lb, ub = np.r_[lb, np.full(3 * self.nseg, -np.inf)], np.r_[ub, np.full(3 * self.nseg, np.inf)]
            lb[6 * self.nseg + n_ev:] = -12.0  # m/s^2: well above any real Magnus acceleration
            ub[6 * self.nseg + n_ev:] = 12.0
        x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)
        res = least_squares(self.residuals, x0, jac_sparsity=self.sparsity(),
                            bounds=(lb, ub), method="trf", max_nfev=max_nfev, x_scale="jac")
        return res


def _reproj_ss(cf: ChunkFit, x) -> float:
    P, _ = cf.positions(x)
    r = (cf.cam.project(P) - cf.uv) / cf.sig[:, None]
    r[~cf.use] = 0
    return float(np.sum(robust(np.nan_to_num(r, nan=100.0)) ** 2))


def _flight_cost(cam, court, fps, kq, frames, uv, sig, x0=None):
    """Best single-flight fit over the given observations -> (robust SS in sigma units, params)."""
    cf = ChunkFit(cam, court, fps, kq, frames, uv, sig, [], {})
    r = cf.solve(None if x0 is None else x0, max_nfev=80 if x0 is None else 40)
    return _reproj_ss(cf, r.x), r.x


def select_kinks(inner: list[dict], frames, uv, sig, cam, court, fps, kq, lam: float = 25.0,
                 max_skip: int = 8, max_span_s: float = 3.0, min_obs: int = 4) -> list[dict]:
    """Choose which candidate kinks are real events by optimal partitioning of the chunk.

    Minimises  sum over flights of (single ballistic flight misfit)  +  lam * (number of events)
    by dynamic programming over the candidate boundaries. Gravity is known, so one flight is a
    strong model: a jitter kink adds a penalty without reducing misfit and is dropped, while a real
    bounce/hit/wall contact pays for itself many times over. Unlike greedy elimination, each event is
    judged with its true neighbours, not against spurious ones. Contact frames are excluded from
    both sides; flights longer than max_span_s are disallowed."""
    if not inner:
        return []
    # Depth reversals (glass rebounds, hits towards/away from the camera) are nearly invisible in 2D,
    # so confident wall contacts and confident player contacts are never charged the penalty.
    def penalty(e):
        if e.get("type") in ("back_glass", "side_glass") and e.get("conf", 0) >= 0.6:
            return 0.0
        if e.get("type") == "hit" and e.get("conf", 0) >= 0.8:
            return 0.0
        return lam
    obs = sig < 10  # interpolated frames are fabricated: they do not count as evidence
    B = [int(frames[0]) - 1] + [int(e["frame"]) for e in inner] + [int(frames[-1]) + 1]
    K = len(B)
    best = np.full(K, np.inf)
    prev = np.full(K, -1)
    best[0] = 0.0
    for i in range(K - 1):
        if not np.isfinite(best[i]):
            continue
        x = None
        n_prev = 0
        for j in range(i + 1, min(K, i + 1 + max_skip)):
            if (B[j] - B[i]) / fps > max_span_s and j > i + 1:
                break
            m = (frames > B[i]) & (frames < B[j]) & obs
            n = int(m.sum())
            if n < min_obs:
                c = 0.0
            else:
                try:
                    c, x = _flight_cost(cam, court, fps, kq, frames[m], uv[m], sig[m],
                                        x if (x is not None and n_prev >= 6) else None)
                except Exception:  # noqa: BLE001
                    c = 1e6
                n_prev = n
            val = best[i] + c + (penalty(inner[j - 1]) if j < K - 1 else 0.0)
            if val < best[j]:
                best[j], prev[j] = val, i
    keep = []
    j = K - 1
    while j > 0:
        i = prev[j]
        if i <= 0:
            break
        keep.append(i - 1)
        j = i
    return [inner[k] for k in sorted(keep)]


def _player_positions(smooth: pd.DataFrame) -> dict:
    if smooth.empty:
        return {}
    return {(p, int(f)): (x, y) for p, f, x, y in zip(smooth.pid, smooth.frame, smooth.x, smooth.y)}


def _label_from_3d(p, vin, vout, label_2d: str, court: PadelCourt) -> dict:
    """Event type from the fitted 3D contact state (used where the 2D label was not trusted)."""
    hw, hl = court.hw, court.hl
    if p[2] < 0.35 and vin[2] < 0 and vout[2] > 0:
        return {"type": "floor_bounce", "label_src": "3d"}
    sy = np.sign(p[1]) or 1.0
    if abs(p[1]) > hl - 0.5 and vin[1] * sy > 0 and vout[1] * sy < 0 and p[2] > 0.1:
        return {"type": "back_glass", "label_src": "3d"}
    sx = np.sign(p[0]) or 1.0
    if abs(p[0]) > hw - 0.5 and vin[0] * sx > 0 and vout[0] * sx < 0 and p[2] > 0.1:
        return {"type": "side_glass", "label_src": "3d"}
    return {"type": label_2d, "label_src": "2d"}


def _fit_chunk(job: dict):
    """Fit one chunk (a maximal run of tracked frames). Module-level so it can run in a worker process.
    Returns (a, b, P, V, std, seg_of, event rows, pruned frames) or None on failure."""
    a, b, ci = job["a"], job["b"], job["ci"]
    cam, court, fps, kq, ppos = job["cam"], job["court"], job["fps"], job["kq"], job["ppos"]
    frames = np.arange(a, b + 1)
    uv, sig, inner = job["uv"], job["sig"], job["inner"]
    try:
        n_in = len(inner)
        if job.get("prune", True) and inner:
            inner = select_kinks(inner, frames, uv, sig, cam, court, fps, kq, lam=job.get("lam", 25.0))
        kept = {e["frame"] for e in inner}
        pruned = [f for f in job["inner_frames"] if f not in kept] if len(inner) < n_in else []
        # a wrong contact label bends the whole fit: only confident labels become constraints,
        # the rest impose continuity only (their label is kept for reporting)
        min_c = job.get("min_label_conf", 0.6)
        for e in inner:
            if e.get("conf", 0) < min_c and e.get("type") not in ("unknown",):
                e["label_2d"] = e["type"]
                e["type"] = "unknown"
        spin = job.get("spin_sigma")
        cf = ChunkFit(cam, court, fps, kq, frames, uv, sig, inner, ppos, spin_sigma=spin)
        res = cf.solve()
        best_cost = res.cost
        # hypothesis tests on ambiguous labels
        tests = 0
        for e in inner:
            if tests >= job["max_hyp_tests"]:
                break
            if e.get("margin", 1.0) > 0.15 or e.get("alt") in (None, "", "unknown"):
                continue
            orig = e["type"]
            e["type"] = e["alt"]
            cf2 = ChunkFit(cam, court, fps, kq, frames, uv, sig, inner, ppos, spin_sigma=spin)
            r2 = cf2.solve(res.x.copy(), max_nfev=80)
            tests += 1
            if r2.cost < best_cost * 0.9:
                best_cost, res, cf = r2.cost, r2, cf2
                e["alt"] = orig
                e["resolved_by_fit"] = True
            else:
                e["type"] = orig
        P, V = cf.positions(res.x)
        # uncertainty: linearised covariance of the parameters -> position std per frame
        std = _position_std(cf, res)
        ps, tau = cf.unpack(res.x)
        rms = float(np.sqrt(np.mean(np.nan_to_num((cam.project(P) - uv)[cf.use]) ** 2)))
        rows = []
        for i, e in enumerate(inner):
            s = i + 1
            T = cf.seg_start_time(tau, s)
            pin, vin = flight(ps[s - 1, :3], ps[s - 1, 3:], np.array([T - cf.seg_start_time(tau, s - 1)]), kq,
                              cf.accs(res.x)[s - 1])
            if "label_2d" in e:
                e = {**e, **_label_from_3d(ps[s, :3], vin[0], ps[s, 3:], e["label_2d"], court)}
            rows.append({**e, "t_sub": float(T), "frame_sub": float(T * fps), "x": ps[s, 0], "y": ps[s, 1],
                         "z": ps[s, 2], "speed_in": float(np.linalg.norm(vin[0])),
                         "speed_out": float(np.linalg.norm(ps[s, 3:])), "vx_out": ps[s, 3], "vy_out": ps[s, 4],
                         "vz_out": ps[s, 5], "chunk": ci, "fit_rms_px": rms})
        return a, b, P, V, std, cf.seg_of + 1000 * ci, rows, pruned
    except Exception as ex:  # one bad chunk must not stop the match
        log.warning("ball3d chunk %d-%d failed: %s", a, b, ex)
        return None


def fit_ball3d(track: pd.DataFrame, events: pd.DataFrame, smooth: pd.DataFrame, cam: Camera, court: PadelCourt,
               fps: float, cfg=None, min_chunk: int = 8, max_hyp_tests: int = 6, progress=None,
               workers: int | None = None, prune: bool = True):
    """Returns (ball3d per-frame df, refined events df).

    Interior 2D kinks are first selected by optimal partitioning (select_kinks): a kink survives only if
    ballistic flights explain the track significantly better than one. Chunks are independent and are
    fitted in parallel worker processes."""
    import os
    from concurrent.futures import ProcessPoolExecutor

    kq = quad_drag_coef(cfg)
    bcfg = (cfg or {}).get("pipeline", {}).get("ball3d", {}) if cfg else {}
    ok = track.state.isin(["det", "interp"]).to_numpy()
    n = len(track)
    # chunks: maximal runs of tracked frames
    chunks = []
    k = 0
    while k < n:
        if not ok[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and ok[j + 1]:
            j += 1
        if j - k + 1 >= min_chunk:
            chunks.append((k, j))
        k = j + 1
    ppos = _player_positions(smooth)
    out = np.full((n, 9), np.nan)
    seg_id = np.full(n, -1)
    ev_rows, pruned = [], set()
    evs = events.to_dict("records") if not events.empty else []
    UV = track[["u", "v"]].to_numpy()
    ST = track.state.to_numpy()
    jobs = []
    for ci, (a, b) in enumerate(chunks):
        # every interior kink splits the flight (unknown ones only impose continuity)
        inner = [dict(e) for e in evs if a + 3 <= e["frame"] <= b - 3 and e.get("kind", "kink") == "kink"]
        inner = sorted({e["frame"]: e for e in inner}.values(), key=lambda e: e["frame"])
        all_frames = [e["frame"] for e in inner]
        # drop events too close together (<3 frames): keep the more confident
        filt = []
        for e in inner:
            if filt and e["frame"] - filt[-1]["frame"] < 3:
                if e["conf"] > filt[-1]["conf"]:
                    filt[-1] = e
                continue
            filt.append(e)
        pruned.update(f for f in all_frames if f not in {e["frame"] for e in filt})
        jobs.append({"a": a, "b": b, "ci": ci, "cam": cam, "court": court, "fps": fps, "kq": kq,
                     "ppos": {key: v for key, v in ppos.items() if a - 1 <= key[1] <= b + 1},
                     "uv": UV[a:b + 1], "sig": np.where(ST[a:b + 1] == "det", 2.0, 50.0),
                     "inner": filt, "inner_frames": [e["frame"] for e in filt], "max_hyp_tests": max_hyp_tests,
                     "prune": prune and bcfg.get("prune", True), "lam": bcfg.get("event_penalty", 50.0),
                     "min_label_conf": bcfg.get("min_label_conf", 0.6), "spin_sigma": bcfg.get("spin_sigma")})
    workers = workers if workers is not None else bcfg.get("workers", max(1, min(8, (os.cpu_count() or 2) - 2)))

    def collect(r):
        if r is None:
            return
        a, b, P, V, std, seg, rows, pr = r
        out[a:b + 1, :3], out[a:b + 1, 3:6], out[a:b + 1, 6:9] = P, V, std
        seg_id[a:b + 1] = seg
        ev_rows.extend(rows)
        pruned.update(pr)

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(_fit_chunk, jobs, chunksize=1)):
                collect(r)
                if progress:
                    progress(i, len(jobs))
    else:
        for i, job in enumerate(jobs):
            collect(_fit_chunk(job))
            if progress:
                progress(i, len(jobs))
    df = pd.DataFrame({"frame": np.arange(n), "x": out[:, 0], "y": out[:, 1], "z": out[:, 2], "vx": out[:, 3],
                       "vy": out[:, 4], "vz": out[:, 5], "std_x": out[:, 6], "std_y": out[:, 7], "std_z": out[:, 8],
                       "seg": seg_id})
    df["speed"] = np.sqrt(df.vx ** 2 + df.vy ** 2 + df.vz ** 2)
    ev = pd.DataFrame(ev_rows)
    # events outside any fitted chunk are kept (without 3D) so nothing is silently lost;
    # kinks rejected by the 3D test are dropped
    if not events.empty:
        have = set(ev.frame) if not ev.empty else set()
        rest = events[~events.frame.isin(have) & ~events.frame.isin(pruned)]
        ev = pd.concat([ev, rest], ignore_index=True) if not ev.empty else rest.copy()
        ev = ev.sort_values("frame").reset_index(drop=True)
    log.info("ball3d: %d chunks, %d kinks pruned, %d events kept", len(jobs), len(pruned), len(ev))
    return df, ev


def _position_std(cf: ChunkFit, res) -> np.ndarray:
    try:
        J = res.jac.toarray() if hasattr(res.jac, "toarray") else res.jac
        m, p = J.shape
        dof = max(1, m - p)
        s2 = max(1.0, 2 * res.cost / dof)
        cov = np.linalg.pinv(J.T @ J) * s2
        # finite-difference sensitivity of positions to params
        x = res.x
        P0, _ = cf.positions(x)
        eps = 1e-4
        D = np.zeros((len(P0), 3, len(x)))
        for j in range(len(x)):
            xe = x.copy()
            xe[j] += eps
            D[:, :, j] = (cf.positions(xe)[0] - P0) / eps
        var = np.einsum("nij,jk,nik->ni", D, cov, D)
        return np.sqrt(np.clip(var, 0, None))
    except Exception:
        return np.full((len(cf.frames), 3), np.nan)


def physics_fill(ball2d: pd.DataFrame, ball3d: pd.DataFrame, cam: Camera, max_std_z: float = 0.6) -> pd.DataFrame:
    """Display track: detections stay; frames the 2D tracker had to interpolate are replaced by the
    reprojection of the fitted 3D flight (gravity + drag + spin), which follows the ball's real path
    through hits and bounces better than any 2D curve (dev_M1: 6.9 px vs 9.4 px median on gold).
    Filled frames get state 'phys'. Frames with an uncertain 3D fit keep the 2D interpolation."""
    if ball2d.empty or ball3d.empty:
        return ball2d
    out = ball2d.copy()
    b3 = ball3d.set_index("frame").reindex(out.frame)
    P = b3[["x", "y", "z"]].to_numpy(float)
    ok = np.isfinite(P).all(1) & (b3.std_z.fillna(9.0).to_numpy() <= max_std_z)
    m = (out.state.to_numpy() == "interp") & ok
    if m.any():
        uv = cam.project(P[m])
        good = np.isfinite(uv).all(1)
        idx = np.flatnonzero(m)[good]
        out.loc[out.index[idx], "u"] = uv[good, 0]
        out.loc[out.index[idx], "v"] = uv[good, 1]
        out.loc[out.index[idx], "state"] = "phys"
    return out
