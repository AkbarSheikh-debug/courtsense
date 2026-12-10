"""Synthetic rally rendered through a realistic camera: the physics fit must recover 3D height."""
import numpy as np
import pandas as pd

from courtsense.ball3d.fit import fit_ball3d, flight, quad_drag_coef
from courtsense.events.detect import find_kinks


def _synthetic_rally(cam, fps=30.0, noise=1.0, seed=0):
    """Continuous-time rally: hit -> far floor bounce -> far back glass -> far player hit -> towards camera.
    Events happen at exact crossing times; frames are sampled uniformly (like a real camera)."""
    kq = quad_drag_coef({})
    rng = np.random.default_rng(seed)
    pieces = []  # (t_start, p0, v0)
    t, p, v = 0.0, np.array([1.0, -8.0, 1.0]), np.array([-0.5, 15.0, 4.0])
    events = []
    fine = np.arange(1, 60000) / 20000.0
    for kind in ["floor_bounce", "back_glass", "hit"]:
        pieces.append((t, p, v))
        P, V = flight(p, v, fine, kq)
        if kind == "floor_bounce":
            k = int(np.argmax(P[:, 2] <= 0.033))
        elif kind == "back_glass":
            k = int(np.argmax(P[:, 1] >= 10 - 0.033))
        else:
            k = int(np.argmax(fine >= 0.2))
        t, p, v = t + fine[k], P[k].copy(), V[k].copy()
        events.append({"frame": int(round(t * fps)), "type": kind})
        if kind == "floor_bounce":
            v[2] = -0.75 * v[2]
            v[:2] *= 0.85
        elif kind == "back_glass":
            v[1] = -0.7 * v[1]
        else:
            v = np.array([0.5, -14.0, 3.0])
    pieces.append((t, p, v))
    n = int((t + 0.55) * fps)
    X = np.zeros((n, 3))
    for i in range(n):
        ti = i / fps
        t0, p0, v0 = [pc for pc in pieces if pc[0] <= ti + 1e-12][-1]
        X[i] = flight(p0, v0, np.array([ti - t0]), kq)[0][0]
    uv = cam.project(X) + rng.normal(0, noise, (n, 2))
    track = pd.DataFrame({"frame": np.arange(n), "u": uv[:, 0], "v": uv[:, 1], "score": 0.9,
                          "state": "det", "seg": 0})
    ev = pd.DataFrame([{**e, "conf": 0.9, "margin": 1.0, "alt": "", "player": "",
                        "kind": "kink"} for e in events])
    return X, track, ev


def test_physics_fit_recovers_height(cam, court):
    X, track, ev = _synthetic_rally(cam)
    smooth = pd.DataFrame(columns=["pid", "frame", "x", "y"])
    b3, ev2 = fit_ball3d(track, ev, smooth, cam, court, 30.0)
    Z = b3.z.to_numpy()
    m = np.isfinite(Z)
    assert m.mean() > 0.95
    rmse_z = np.sqrt(np.mean((Z[m] - X[m, 2]) ** 2))
    rmse_xy = np.sqrt(np.mean(np.sum((b3[["x", "y"]].to_numpy()[m] - X[m, :2]) ** 2, 1)))
    assert rmse_z < 0.10, rmse_z
    assert rmse_xy < 0.35, rmse_xy  # far-side depth of a 6-frame segment is the weak spot
    b = ev2[ev2.type == "floor_bounce"].iloc[0]
    assert abs(b.z - 0.033) < 0.05


def test_kinks_found_at_events(cam):
    X, track, ev = _synthetic_rally(cam, noise=0.7)
    k = find_kinks(track, 30.0)
    kinks = k[k.kind == "kink"].frame.to_numpy()
    for f in ev.frame:
        assert np.min(np.abs(kinks - f)) <= 2, (f, kinks)
