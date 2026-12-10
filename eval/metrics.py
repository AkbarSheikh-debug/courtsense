"""Evaluation metrics for every module (plan §8 exit gates). All functions take plain DataFrames."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

COARSE = {"serve": "serve", "forehand": "forehand", "backhand": "backhand", "forehand_volley": "volley",
          "backhand_volley": "volley", "bandeja": "overhead", "vibora": "overhead", "smash": "overhead",
          "smash_por3": "overhead", "smash_por4": "overhead", "lob": "forehand", "chiquita": "forehand",
          "drop_shot": "forehand", "other": "other"}


def ball_f1(pred: pd.DataFrame, gt: pd.DataFrame, tol_px: float = 4.0, split_v: float | None = None) -> dict:
    """pred: frame,u,v,state ; gt: frame,x,y,vis in {visible, occluded, out_of_frame, unknown}.
    Frames with vis=='unknown' are excluded (PadelTracker100: unlabelled != absent)."""
    g = gt[gt.vis != "unknown"].set_index("frame")
    p = pred[pred.state.isin(["det", "interp"])].set_index("frame")
    res = {"all": [0, 0, 0]}
    if split_v is not None:
        res["far"], res["near"] = [0, 0, 0], [0, 0, 0]
    errs = []
    for f, r in g.iterrows():
        vis = r.vis == "visible"
        has = f in p.index
        key = None if split_v is None else ("far" if r.y < split_v else "near")
        if vis and has:
            d = np.hypot(p.at[f, "u"] - r.x, p.at[f, "v"] - r.y)
            if d <= tol_px:
                t = (1, 0, 0)
                errs.append(d)
            else:
                t = (0, 1, 1)
        elif vis and not has:
            t = (0, 0, 1)
        elif not vis and has:
            t = (0, 1, 0)
        else:
            t = (0, 0, 0)
        for k in ["all"] + ([key] if key else []):
            res[k] = [a + b for a, b in zip(res[k], t)]
    out = {}
    for k, (tp, fp, fn) in res.items():
        P = tp / max(1, tp + fp)
        R = tp / max(1, tp + fn)
        out[k] = {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(1e-9, P + R), 4),
                  "tp": tp, "fp": fp, "fn": fn}
    out["median_err_px"] = round(float(np.median(errs)), 2) if errs else None
    return out


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def idf1(pred: pd.DataFrame, gt: pd.DataFrame, iou_thr: float = 0.5) -> dict:
    """pred: frame,pid,x1,y1,x2,y2 ; gt: frame,gid,x1,y1,x2,y2 -> IDF1, IDP, IDR, MOTA-style counts, ID switches."""
    P = {f: g for f, g in pred.groupby("frame")}
    pair = {}
    n_pred, n_gt, matches, switches = len(pred), len(gt), 0, 0
    last = {}
    for f, gg in gt.groupby("frame"):
        pp = P.get(f)
        if pp is None:
            continue
        C = np.array([[1 - _iou(a, b) for b in pp[["x1", "y1", "x2", "y2"]].to_numpy()] for a in gg[["x1", "y1", "x2", "y2"]].to_numpy()])
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            if 1 - C[i, j] >= iou_thr:
                g_id, p_id = gg.gid.iat[i], pp.pid.iat[j]
                pair[(g_id, p_id)] = pair.get((g_id, p_id), 0) + 1
                matches += 1
                if g_id in last and last[g_id] != p_id:
                    switches += 1
                last[g_id] = p_id
    gids = sorted({k[0] for k in pair})
    pids = sorted({k[1] for k in pair})
    if not gids:
        return {"idf1": 0.0, "idp": 0.0, "idr": 0.0, "id_switches": 0, "matched": 0}
    M = np.zeros((len(gids), len(pids)))
    for (g_, p_), v in pair.items():
        M[gids.index(g_), pids.index(p_)] = v
    r, c = linear_sum_assignment(-M)
    idtp = M[r, c].sum()
    return {"idf1": round(2 * idtp / max(1, n_pred + n_gt), 4), "idp": round(idtp / max(1, n_pred), 4),
            "idr": round(idtp / max(1, n_gt), 4), "id_switches": switches, "matched": matches,
            "mapping": {str(gids[i]): str(pids[j]) for i, j in zip(r, c)}}


def event_f1(pred_frames: list[int], gt_frames: list[int], tol: int = 2) -> dict:
    pf, gf = np.array(sorted(pred_frames)), np.array(sorted(gt_frames))
    if not len(gf) or not len(pf):
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0, "n_pred": int(len(pf)), "n_gt": int(len(gf))}
    C = np.abs(gf[:, None] - pf[None]).astype(float)
    C[C > tol] = 1e6
    r, c = linear_sum_assignment(C)
    tp = int((C[r, c] <= tol).sum())
    P, R = tp / len(pf), tp / len(gf)
    off = C[r, c][C[r, c] <= tol]
    return {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(1e-9, P + R), 4), "tp": tp,
            "n_pred": int(len(pf)), "n_gt": int(len(gf)), "mean_abs_offset": round(float(off.mean()), 2) if len(off) else None}


def shot_accuracy(pred: pd.DataFrame, gt: pd.DataFrame, tol: int = 3, gt_map: dict | None = None) -> dict:
    """pred: frame, shot ; gt: frame, shot (gt classes mapped with gt_map to ours/coarse)."""
    gt_map = gt_map or {}
    pf, gf = pred.frame.to_numpy(), gt.frame.to_numpy()
    if not len(pf) or not len(gf):
        return {"matched": 0}
    C = np.abs(gf[:, None] - pf[None]).astype(float)
    C[C > tol] = 1e6
    r, c = linear_sum_assignment(C)
    ok = C[r, c] <= tol
    from courtsense.shots.classify import shot_family
    PT_FAMILY = {"smash": "overhead", "dropshot": "forehand", "drop_shot": "forehand"}
    fine, coarse, fam, n = 0, 0, 0, 0
    conf, fconf = {}, {}
    for i, j in zip(r[ok], c[ok]):
        g = gt_map.get(gt.shot.iat[i], gt.shot.iat[i])
        p = pred.shot.iat[j]
        n += 1
        fine += int(g == p)
        coarse += int(COARSE.get(g, g) == COARSE.get(p, p))
        # stroke family (the level PadelTracker100 labels at: volleys are forehand/backhand there)
        gfam = PT_FAMILY.get(g, shot_family(g))
        pfam = pred.family.iat[j] if "family" in pred else shot_family(p)
        fam += int(gfam == pfam)
        fconf.setdefault(gfam, {}).setdefault(pfam, 0)
        fconf[gfam][pfam] += 1
        conf.setdefault(COARSE.get(g, g), {}).setdefault(COARSE.get(p, p), 0)
        conf[COARSE.get(g, g)][COARSE.get(p, p)] += 1
    return {"matched": n, "hit_recall": round(n / len(gf), 4), "fine_acc": round(fine / max(1, n), 4),
            "coarse_acc": round(coarse / max(1, n), 4), "family_acc": round(fam / max(1, n), 4),
            "confusion_family": fconf, "confusion_coarse": conf}


def rally_f1(pred: list[tuple[int, int]], gt: list[tuple[int, int]], iou_thr: float = 0.5) -> dict:
    def iou(a, b):
        inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
        return inter / max(1, (a[1] - a[0]) + (b[1] - b[0]) - inter)
    if not pred or not gt:
        return {"f1": 0.0, "n_pred": len(pred), "n_gt": len(gt)}
    C = np.array([[1 - iou(g, p) for p in pred] for g in gt])
    r, c = linear_sum_assignment(C)
    tp = int(((1 - C[r, c]) >= iou_thr).sum())
    P, R = tp / len(pred), tp / len(gt)
    return {"precision": round(P, 4), "recall": round(R, 4), "f1": round(2 * P * R / max(1e-9, P + R), 4),
            "n_pred": len(pred), "n_gt": len(gt)}
