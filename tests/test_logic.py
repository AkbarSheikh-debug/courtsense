import numpy as np
import pandas as pd

from courtsense.ball.track import track_ball
from courtsense.config import load_config
from courtsense.rallies.engine import PadelScore, decide_point, segment_rallies


def test_golden_point_and_tiebreak():
    s = PadelScore("golden_point")
    for _ in range(3):
        s.point("A"); s.point("B")
    assert s.label().endswith("40-40")
    s.point("B")                       # golden point decides
    assert s.games == {"A": 0, "B": 1}
    s = PadelScore("advantage")
    for _ in range(3):
        s.point("A"); s.point("B")
    s.point("A")
    assert s.label().endswith("AD-40")
    s.point("B")
    assert s.label().endswith("40-40")
    # 6-6 -> tiebreak -> set 7-6
    s = PadelScore()
    for g in range(6):
        for _ in range(4): s.point("A")
        for _ in range(4): s.point("B")
    assert s.tiebreak
    for _ in range(7): s.point("A")
    assert s.sets == [(7, 6)]


def _ev(rows):
    return pd.DataFrame(rows, columns=["frame", "type", "player", "conf", "x", "y"])


def test_point_rules():
    side = {"A": "near", "B": "far"}
    r = {"hit_frames": [100], "end_frame": 200}
    # A hits, ball bounces on far half, then bounces again -> A wins double bounce
    ev = _ev([[100, "hit", "A1", .9, 0, -8], [120, "floor_bounce", "", .9, 1, 6], [140, "floor_bounce", "", .9, 1, 8]])
    out = decide_point(r, ev, side, None)
    assert out["winner"] == "A" and out["reason"] == "double_bounce"
    # A hits straight into the far back glass -> A loses
    ev = _ev([[100, "hit", "A1", .9, 0, -8], [125, "back_glass", "", .9, 0, 10]])
    out = decide_point(r, ev, side, None)
    assert out["winner"] == "B" and out["reason"] == "wall_before_floor"
    # A's shot bounces on its own half -> net
    ev = _ev([[100, "hit", "A1", .9, 0, -8], [110, "floor_bounce", "", .9, 0, -2]])
    assert decide_point(r, ev, side, None)["winner"] == "B"


def test_rally_segmentation():
    # rally 1: pre-serve touches by A1 (6 frames apart) then the serve and an alternating exchange
    r1 = [[f, "hit", "A1", .9, 0, 0] for f in (0, 6, 12)] + [[40, "hit", "B2", .9, 0, 0], [70, "hit", "A2", .9, 0, 0]]
    # long pause, rally 2: B serves, A returns, then B hits twice in a row = the point is over
    r2 = [[400, "hit", "B1", .9, 0, 0], [430, "hit", "A1", .9, 0, 0], [460, "hit", "B2", .9, 0, 0],
          [520, "hit", "B2", .9, 0, 0], [550, "hit", "A1", .9, 0, 0]]
    rs = segment_rallies(_ev(r1 + r2), 30.0)
    assert [r["n_shots"] for r in rs] == [3, 3, 2]
    assert rs[0]["serve_frame"] == 12 and rs[0]["server"] == "A1"   # the last touch is the serve
    assert rs[1]["hit_frames"] == [400, 430, 460]


def test_static_ball_suppressed():
    cfg = load_config()
    n = 120
    rows = []
    for f in range(n):
        rows.append({"frame": f, "u": 500.0, "v": 600.0, "score": 0.9, "src": "t"})   # ball lying on court
        if 20 <= f < 80:
            rows.append({"frame": f, "u": 300 + 8.0 * f, "v": 400 - 6 * (f - 20) + 0.1 * (f - 20) ** 2, "score": 0.6, "src": "t"})
    tr = track_ball(pd.DataFrame(rows), n, 30.0, 1920, cfg)
    det = tr[tr.state == "det"]
    assert len(det) >= 55
    assert (np.hypot(det.u - 500, det.v - 600) > 5).all()   # the dead ball never becomes the track


def test_fill_gap_smooth_and_hidden_bounce():
    from courtsense.ball.track import fill_gap
    t = np.arange(0, 20, dtype=float)
    # smooth parabola: one curve explains both sides -> near-exact fill
    u, v = 100 + 12 * t, 300 - 20 * t + 0.9 * t * t
    left, right, mid = t[:6], t[10:15], t[6:10]
    fu, fv = fill_gap(left, u[:6], v[:6], right, u[10:15], v[10:15], mid)
    assert np.max(np.hypot(fu - u[6:10], fv - v[6:10])) < 1.0
    # bounce hidden in the gap at t=8: V shape in v; a single curve would cut the corner
    vb = np.where(t <= 8, 200 + 15 * t, 200 + 15 * 8 - 15 * (t - 8))
    fu, fv = fill_gap(left, u[:6], vb[:6], right, u[10:15], vb[10:15], mid)
    assert np.max(np.abs(fv - vb[6:10])) < 2.0
    # paths that never meet: nothing is invented
    assert fill_gap(left, u[:6], vb[:6], right, u[10:15] + 400, vb[10:15], mid, max_miss_px=60) is None


def test_event_selection_drops_jitter_keeps_contacts(cam, court):
    from courtsense.ball3d.fit import quad_drag_coef, select_kinks
    from tests.test_ball3d import _synthetic_rally
    X, track, ev = _synthetic_rally(cam, noise=1.0)
    real = ev.to_dict("records")
    # spurious kinks in the middle of free flights (low confidence, no player)
    fake = [{"frame": f, "type": "floor_bounce", "conf": 0.45, "kind": "kink"} for f in (12, 40)]
    inner = sorted([dict(e) for e in real] + fake, key=lambda e: e["frame"])
    fr = track.frame.to_numpy()
    kept = select_kinks(inner, fr, track[["u", "v"]].to_numpy(), np.full(len(fr), 2.0), cam, court, 30.0,
                        quad_drag_coef(load_config()), lam=50.0)
    kf = {e["frame"] for e in kept}
    assert {e["frame"] for e in real} <= kf
    assert not (kf & {12, 40})


def test_merge_close_hits_keeps_most_confident():
    import pandas as pd
    from courtsense.events.detect import merge_close_hits
    ev = pd.DataFrame({"frame": [100, 104, 108, 140, 150, 300], "type": ["hit", "hit", "floor_bounce", "hit", "hit", "hit"],
                       "conf": [0.6, 0.9, 0.8, 0.7, 0.95, 0.5]})
    out = merge_close_hits(ev, fps=30.0, win_s=0.4)
    assert out[out.type == "hit"].frame.tolist() == [104, 150, 300]
    assert 108 in out.frame.tolist()  # non-hit events untouched


def test_apply_family_keeps_subtype():
    from courtsense.shots.classify import apply_family, shot_family
    ft = {"bounced": False, "wall_before": False, "hit_idx_in_rally": 3, "speed_out": 10.0}
    assert apply_family("forehand_volley", "forehand", "backhand", ft) == ("backhand_volley", "backhand")
    assert apply_family("lob", "forehand", "backhand", ft) == ("lob", "backhand")
    assert apply_family("forehand", "forehand", "overhead", ft)[0] == "bandeja"
    assert apply_family("smash", "forehand", "overhead", ft)[0] == "smash"
    assert shot_family("vibora") == "overhead" and shot_family("drop_shot", "backhand") == "backhand"


def test_side_inputs_mirror_by_half_and_hand():
    import numpy as np
    from courtsense.shots.side import side_inputs
    k = np.zeros((17, 3))
    k[:, 2] = 1.0
    k[5, :2], k[6, :2] = (90, 100), (110, 100)      # shoulders, centre x = 100
    k[11, :2], k[12, :2] = (95, 160), (105, 160)
    k[10, :2], k[9, :2] = (140, 120), (95, 120)     # right wrist to image right
    kps = {o: k for o in range(-6, 1)}
    _, near = side_inputs(kps, {}, near_half=True)
    _, far = side_inputs(kps, {}, near_half=False)
    _, lefty = side_inputs(kps, {}, near_half=True, handed="left")
    assert near["rw_pre"] > 1.5 and far["rw_pre"] < -1.5   # facing away: image right = own right
    assert lefty["rw_pre"] > 0 and abs(lefty["rw_pre"]) < 0.5  # left-hander: racket arm = image-left wrist (x 95)


def test_active_ball_models_only_hashes_what_runs(tmp_path):
    from courtsense.ball.detect import active_ball_models
    y, t = tmp_path / "y.pt", tmp_path / "t.pt"
    y.write_bytes(b"y"); t.write_bytes(b"t")
    cfg = {"pipeline": {"ball": {"backends": ["yolo", "tracknet"], "ensemble": False,
                                 "yolo_model": str(y), "tracknet_model": str(t)}}}
    assert [n for n, _ in active_ball_models(cfg)] == ["yolo"]          # first available only
    cfg["pipeline"]["ball"]["ensemble"] = True
    assert [n for n, _ in active_ball_models(cfg)] == ["yolo", "tracknet"]
    cfg["pipeline"]["ball"].update(ensemble=False, yolo_model=str(tmp_path / "missing.pt"))
    assert [n for n, _ in active_ball_models(cfg)] == ["tracknet"]      # falls through to the next one


def test_missed_return_does_not_split_rally():
    # A hits, the opponents' return (frame ~45) is missed by the detector, A hits again at 90
    ev = _ev([[0, "hit", "A1", .9, 0, 0], [90, "hit", "A2", .9, 0, 0], [130, "hit", "B1", .9, 0, 0]])
    split = segment_rallies(ev, 30.0, min_hits=1)
    assert len(split) == 2                                # without ball evidence: same team twice -> new rally
    f = np.arange(0, 131)
    y = np.where(f < 45, -6 + 13 * f / 45, 7 - 13 * (f - 45) / 45)   # over the net to +7, back to -6
    y[f >= 90] = -6 + 13 * (f[f >= 90] - 90) / 40
    ball = pd.DataFrame({"frame": f, "y": y})
    kept = segment_rallies(ev, 30.0, min_hits=1, ball=ball)
    assert len(kept) == 1 and kept[0]["n_shots"] == 3
    still = segment_rallies(ev, 30.0, min_hits=1, ball=ball[ball.frame % 3 == 0])  # sparse track (<50 %) -> no evidence
    assert len(still) == 2
