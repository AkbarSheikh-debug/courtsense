"""Per player / team / rally / match analytics -> analytics.json (what the dashboard renders)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..court import PadelCourt

SHOT_DNA_AXES = ["serve", "forehand", "backhand", "forehand_volley", "backhand_volley", "bandeja", "vibora",
                 "smash", "lob", "drop_shot", "chiquita"]


def _heatmap(x, y, court: PadelCourt, bins=(20, 40)) -> list:
    if len(x) == 0:
        return np.zeros(bins).tolist()
    H, _, _ = np.histogram2d(x, y, bins=bins, range=[[-court.hw, court.hw], [-court.hl, court.hl]])
    from scipy.ndimage import gaussian_filter
    H = gaussian_filter(H, 1.0)
    s = H.sum()
    return (H / s if s > 0 else H).round(5).tolist()


def player_stats(pid: str, sm: pd.DataFrame, shots: pd.DataFrame, rallies: list[dict], court: PadelCourt,
                 fps: float) -> dict:
    g = sm[sm.pid == pid].sort_values("frame")
    if g.empty:
        return {"pid": pid, "present": False}
    sp = g.speed.to_numpy()
    moving = sp > 0.3
    dist = float(g.dist.iat[-1] - g.dist.iat[0])
    # sprints: >= 4 m/s (14.4 km/h) sustained >= 0.6 s
    sprints, run = 0, 0
    for s in sp:
        run = run + 1 if s >= 4.0 else 0
        if run == int(0.6 * fps):
            sprints += 1
    zones = g.y.abs().apply(court.zone).value_counts(normalize=True).to_dict()
    net_approaches = int(((g.y.abs() < 3.5).astype(int).diff() == 1).sum())
    sh = shots[shots.player == pid] if not shots.empty else pd.DataFrame(columns=["shot", "speed_kmh", "contact_z"])
    counts = sh.shot.value_counts().to_dict() if not sh.empty else {}
    # rally-only distance (in-play movement) vs total
    in_play = np.zeros(len(g), bool)
    fr = g.frame.to_numpy()
    for r in rallies:
        in_play |= (fr >= r["start_frame"]) & (fr <= r["end_frame"])
    step = np.r_[0, np.diff(g.dist.to_numpy())]
    return {
        "pid": pid, "team": pid[:1], "present": True,
        "distance_m": round(dist, 1), "distance_in_play_m": round(float(step[in_play].sum()), 1),
        "avg_speed_kmh": round(float(sp[moving].mean() * 3.6) if moving.any() else 0.0, 1),
        "max_speed_kmh": round(float(np.percentile(sp, 99.5) * 3.6), 1),
        "sprints": sprints, "zones": {k: round(v, 3) for k, v in zones.items()},
        "net_approaches": net_approaches,
        "shots_total": int(len(sh)), "shot_counts": {k: int(v) for k, v in counts.items()},
        "avg_shot_speed_kmh": round(float(sh.speed_kmh.mean()), 1) if len(sh) and sh.speed_kmh.notna().any() else None,
        "max_shot_speed_kmh": round(float(sh.speed_kmh.max()), 1) if len(sh) and sh.speed_kmh.notna().any() else None,
        "avg_contact_height_m": round(float(sh.contact_z.mean()), 2) if len(sh) and sh.contact_z.notna().any() else None,
        "heatmap": _heatmap(g.x.to_numpy(), g.y.to_numpy(), court),
        "pos_uncertainty_m": round(float(np.hypot(g.std_x, g.std_y).median()), 3),
    }


def team_stats(team: str, sm: pd.DataFrame, shots: pd.DataFrame, rallies: list[dict], court: PadelCourt,
               fps: float) -> dict:
    ids = sorted(p for p in sm.pid.unique() if p.startswith(team))
    out = {"team": team, "players": ids}
    if len(ids) == 2:
        a = sm[sm.pid == ids[0]].set_index("frame")
        b = sm[sm.pid == ids[1]].set_index("frame")
        j = a[["x", "y"]].join(b[["x", "y"]], lsuffix="_a", rsuffix="_b", how="inner")
        if len(j):
            spacing = np.hypot(j.x_a - j.x_b, j.y_a - j.y_b)
            za = j.y_a.abs().apply(court.zone)
            zb = j.y_b.abs().apply(court.zone)
            both_up = ((za == "net") & (zb == "net")).mean()
            both_back = ((za == "back") & (zb == "back")).mean()
            out.update({"partner_spacing_m": round(float(spacing.median()), 2),
                        "formation": {"both_up": round(float(both_up), 3), "both_back": round(float(both_back), 3),
                                      "split": round(float(1 - both_up - both_back), 3)}})
    sh = shots[shots.team == team] if not shots.empty else pd.DataFrame(columns=["shot"])
    dna = {k: int((sh.shot == k).sum()) if len(sh) else 0 for k in SHOT_DNA_AXES}
    dna["smash"] += int(sh.shot.isin(["smash_por3", "smash_por4"]).sum()) if len(sh) else 0
    won = [r for r in rallies if r.get("winner") == team]
    lost = [r for r in rallies if r.get("winner") and r.get("winner") != team]
    reasons_won = pd.Series([r["reason"] for r in won]).value_counts().to_dict() if won else {}
    reasons_lost = pd.Series([r["reason"] for r in lost]).value_counts().to_dict() if lost else {}
    out.update({"shot_dna": dna, "points_won": len(won), "points_lost": len(lost),
                "won_by": reasons_won, "lost_by": reasons_lost,
                "heatmap": _heatmap(sm[sm.pid.str.startswith(team)].x.to_numpy(),
                                    sm[sm.pid.str.startswith(team)].y.to_numpy(), court)})
    return out


def match_flow(sm: pd.DataFrame, shots: pd.DataFrame, fps: float, bin_s: float = 2.0) -> dict:
    if sm.empty:
        return {"t": [], "A": [], "B": [], "shots": []}
    t_max = sm.t.max()
    edges = np.arange(0, t_max + bin_s, bin_s)
    out = {"t": edges[:-1].round(2).tolist()}
    for team in ("A", "B"):
        g = sm[sm.pid.str.startswith(team)]
        idx = np.digitize(g.t, edges) - 1
        sp = pd.Series(g.speed.to_numpy() * 3.6).groupby(idx).mean()
        out[team] = [round(float(sp.get(i, np.nan)), 2) if i in sp.index else None for i in range(len(edges) - 1)]
    out["shots"] = [] if shots.empty else [
        {"t": round(float(f / fps), 2), "team": t, "shot": s} for f, t, s in zip(shots.frame, shots.team, shots.shot)]
    return out


def ball_stats(ball3d: pd.DataFrame, events: pd.DataFrame, shots: pd.DataFrame) -> dict:
    ev = events if not events.empty else pd.DataFrame(columns=["type"])
    bounces = ev[ev.type == "floor_bounce"]
    walls = ev[ev.type.isin(["back_glass", "side_glass"])]
    out = {"n_bounces": int(len(bounces)), "n_wall_hits": int(len(walls)),
           "bounce_points": [] if bounces.empty or "x" not in bounces else
           [{"x": float(x), "y": float(y), "frame": int(f)} for x, y, f in zip(bounces.x, bounces.y, bounces.frame)
            if np.isfinite(x) and np.isfinite(y)],
           "max_height_m": round(float(np.nanmax(ball3d.z)), 2) if len(ball3d) and ball3d.z.notna().any() else None,
           "median_height_std_m": round(float(np.nanmedian(ball3d.std_z)), 3) if len(ball3d) and ball3d.std_z.notna().any() else None}
    if not shots.empty and shots.speed_kmh.notna().any():
        out["fastest_shot_kmh"] = round(float(shots.speed_kmh.max()), 1)
    return out


def compute_analytics(sm: pd.DataFrame, shots: pd.DataFrame, rallies: list[dict], events: pd.DataFrame,
                      ball3d: pd.DataFrame, court: PadelCourt, fps: float, score_timeline: list[dict]) -> dict:
    players = {p: player_stats(p, sm, shots, rallies, court, fps) for p in sorted(sm.pid.unique())} if not sm.empty else {}
    teams = {t: team_stats(t, sm, shots, rallies, court, fps) for t in ("A", "B")} if not sm.empty else {}
    lengths = [r["n_shots"] for r in rallies]
    return {
        "players": players, "teams": teams,
        "rallies": {"count": len(rallies), "avg_shots": round(float(np.mean(lengths)), 2) if lengths else 0,
                    "max_shots": int(max(lengths)) if lengths else 0,
                    "length_hist": np.bincount(lengths).tolist() if lengths else [],
                    "uncertain_outcomes": int(sum(1 for r in rallies if r.get("uncertain")))},
        "ball": ball_stats(ball3d, events, shots),
        "flow": match_flow(sm, shots, fps),
        "score": score_timeline[-1] if score_timeline else None,
        "head_to_head": {
            t: {"distance_m": round(sum(players[p]["distance_m"] for p in teams[t]["players"] if players[p].get("present")), 1),
                "top_speed_kmh": max([players[p]["max_speed_kmh"] for p in teams[t]["players"] if players[p].get("present")] or [0]),
                "shots": sum(players[p]["shots_total"] for p in teams[t]["players"] if players[p].get("present")),
                "points": teams[t]["points_won"]} for t in teams},
    }
