"""Rally-boundary check: do predicted rally starts (serves) line up with the gold serves?

    python eval/rally_starts.py --match artifacts/dev_M1 --gold data/datasets/pt100/2022_BCN_FinalM_1

Compares segmentation with and without the 3D-ball "missed return" evidence (rallies/engine.py)."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from courtsense.rallies.engine import segment_rallies


def a_gap(fps, gap_s=2.5):
    return gap_s * fps


def score(pred, gold, tol):
    gold = list(gold)
    tp = 0
    for p in pred:
        m = [g for g in gold if abs(g - p) <= tol]
        if m:
            tp += 1
            gold.remove(min(m, key=lambda g: abs(g - p)))
    n_p, n_g = len(pred), tp + len(gold)
    P, R = tp / max(1, n_p), tp / max(1, n_g)
    return {"pred": n_p, "gold": n_g, "tp": tp, "P": round(P, 3), "R": round(R, 3), "F1": round(2 * P * R / max(1e-9, P + R), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--tol", type=int, default=20, help="frames")
    a = ap.parse_args()
    M, G = Path(a.match), Path(a.gold)
    meta = json.loads((M / "manifest.json").read_text())["meta"]
    fps, f0, f1 = meta["fps"], meta["start_frame"], meta["end_frame"]
    gs = pd.read_csv(G / "shots.csv")
    gs = gs[(gs.frame >= f0) & (gs.frame < f1)].sort_values("frame")
    # PadelTracker's "serve" label is not used consistently on every match, so a point start is also the
    # first labelled stroke after a pause in the labels (> gap_s); starts closer than 3 s are merged
    fr = gs.frame.tolist()
    cand = sorted(set(gs[gs.shot == "serve"].frame.tolist()
                      + fr[:1] + [b for a, b in zip(fr, fr[1:]) if b - a > a_gap(fps)]))
    gold = []
    for c in cand:
        if not gold or c - gold[-1] > 3 * fps:
            gold.append(c)
    ev, b3 = pd.read_parquet(M / "events.parquet"), pd.read_parquet(M / "ball3d.parquet")
    for name, ball in (("hits only", None), ("+ 3D missed-return", b3)):
        rs = segment_rallies(ev, fps, ball=ball)
        print(f"{name:20s}", score([r["serve_frame"] for r in rs], gold, a.tol))


if __name__ == "__main__":
    main()
