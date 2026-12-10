"""Evaluate a processed match against gold labels (our format, e.g. data/datasets/pt100/<match>).

  python eval/run_eval.py --match artifacts/<match> --gold data/datasets/pt100/<match>

Reports: ball F1 @4px (all / near / far), player IDF1 + ID switches (if gold players exist),
hit detection F1 (pred hit inside a labelled stroke run +-3 frames), shot accuracy (fine & coarse),
3D-fit health (reprojection RMS, height uncertainty). Writes eval/reports/<match>.{json,md}.
Only frames inside the processed range (manifest start/end) are scored.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import ball_f1, idf1, shot_accuracy  # noqa: E402

PT_SHOTS = {"forehand": "forehand", "backhand": "backhand", "serve": "serve", "smash": "smash",
            "dropshot": "drop_shot", "other": "other"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--tol", type=float, default=4.0)
    a = ap.parse_args()
    M, G = Path(a.match), Path(a.gold)
    man = json.loads((M / "manifest.json").read_text())
    f0, f1 = man["meta"]["start_frame"], man["meta"]["end_frame"]
    rep = {"match": M.name, "frames": [f0, f1], "stages": {k: {kk: vv for kk, vv in v.items() if kk != "hash"}
                                                          for k, v in man["stages"].items()}}
    # ---- ball
    gt = pd.read_csv(G / "ball.csv")
    gt = gt[(gt.frame >= f0) & (gt.frame < f1)]
    pred = pd.read_parquet(M / "ball2d.parquet")
    cam = json.loads((M / "camera.json").read_text())
    from courtsense.camera import Camera
    c = Camera.from_dict(cam)
    net_v = float(c.project(np.array([[0, 0, 0.0]]))[0, 1])
    rep["ball"] = ball_f1(pred, gt, a.tol, split_v=net_v)
    rep["ball_det_only"] = ball_f1(pred[pred.state == "det"], gt, a.tol, split_v=net_v)
    # ---- players
    if (G / "players.parquet").exists() and (M / "players_tracks.parquet").exists():
        gp = pd.read_parquet(G / "players.parquet")
        gp = gp[(gp.frame >= f0) & (gp.frame < f1)]
        pp = pd.read_parquet(M / "players_tracks.parquet")
        pp = pp[pp.pid != ""]
        if len(gp) and 2 <= gp.gid.nunique() <= 8:
            rep["players"] = idf1(pp, gp)
        else:
            # no identities in the gold (PadelTracker100): per-frame box detection P/R at IoU 0.5
            from eval.metrics import _iou
            from scipy.optimize import linear_sum_assignment
            P = {f: g for f, g in pp.groupby("frame")}
            tp = n_pred = n_gt = 0
            frames = sorted(set(gp.frame))
            for f, gg in gp.groupby("frame"):
                q = P.get(f)
                n_gt += len(gg)
                if q is None:
                    continue
                n_pred += len(q)
                C = np.array([[1 - _iou(a, b) for b in q[["x1", "y1", "x2", "y2"]].to_numpy()]
                              for a in gg[["x1", "y1", "x2", "y2"]].to_numpy()])
                r, c_ = linear_sum_assignment(C)
                tp += int(((1 - C[r, c_]) >= 0.5).sum())
            Pp, Rr = tp / max(1, n_pred), tp / max(1, n_gt)
            rep["players"] = {"note": "gold has no player ids -> detection metrics", "precision": round(Pp, 4),
                              "recall": round(Rr, 4), "f1": round(2 * Pp * Rr / max(1e-9, Pp + Rr), 4),
                              "frames": len(frames)}
    # ---- hits & shots (PadelTracker100 labels strokes as frame runs)
    if (G / "shots.csv").exists() and (M / "events.parquet").exists():
        gs = pd.read_csv(G / "shots.csv")
        meta = json.loads((G / "meta.json").read_text()) if (G / "meta.json").exists() else {}
        lo, hi = meta.get("shot_label_range", [0, 10 ** 9])
        lo, hi = max(lo, f0), min(hi, f1)
        gs = gs[(gs.frame >= lo) & (gs.frame <= hi)]
        ev = pd.read_parquet(M / "events.parquet")
        hits = ev[(ev.type == "hit") & (ev.frame >= lo) & (ev.frame <= hi)].frame.to_numpy()
        used, tp = set(), 0
        for _, r in gs.iterrows():
            m = [h for h in hits if r.start - 3 <= h <= r.end + 3 and h not in used]
            if m:
                used.add(m[0])
                tp += 1
        P, R = tp / max(1, len(hits)), tp / max(1, len(gs))
        rep["hits"] = {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(1e-9, P + R), 4),
                       "n_pred": int(len(hits)), "n_gt": int(len(gs))}
        if (M / "shots.parquet").exists():
            sp = pd.read_parquet(M / "shots.parquet")
            sp = sp[(sp.frame >= lo) & (sp.frame <= hi)]
            g2 = gs.assign(shot=gs.shot.map(PT_SHOTS))
            g2 = g2[g2.shot != "other"]
            rep["shots"] = shot_accuracy(sp[["frame", "shot"] + (["family"] if "family" in sp else [])],
                                         g2[["frame", "shot"]], tol=12)
    # ---- 3D health
    if (M / "ball3d.parquet").exists():
        b3 = pd.read_parquet(M / "ball3d.parquet")
        rep["ball3d"] = {"frames_with_3d": int(b3.z.notna().sum()),
                         "median_std_z_m": float(np.nanmedian(b3.std_z)) if b3.std_z.notna().any() else None,
                         "below_floor_frac": float((b3.z < -0.05).mean()) if b3.z.notna().any() else None}
    out = ROOT / "eval/reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{M.name}.json").write_text(json.dumps(rep, indent=2, default=str))
    md = [f"# Evaluation — {M.name}", "", f"frames {f0}–{f1}", ""]
    b = rep["ball"]
    md += ["## Ball (2D, tol %.0f px)" % a.tol, "", "| split | P | R | F1 |", "|---|---|---|---|"]
    for k in ("all", "near", "far"):
        if k in b:
            md.append(f"| {k} | {b[k]['precision']:.3f} | {b[k]['recall']:.3f} | {b[k]['f1']:.3f} |")
    md += ["", f"median localisation error {b.get('median_err_px')} px (unlabelled frames excluded: precision = localisation precision)"]
    for k in ("players", "hits", "shots", "ball3d"):
        if k in rep:
            md += ["", f"## {k}", "", "```", json.dumps(rep[k], indent=1, default=str)[:2000], "```"]
    (out / f"{M.name}.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
