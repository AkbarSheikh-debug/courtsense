"""Train the learned hit detector over kink candidates (replaces the hand-set hit score when present).

  python training/train_events.py --match artifacts/2022_BCN_FinalF_1 --labels data/datasets/pt100/2022_BCN_FinalF_1/shots.csv

Positives: candidates within +-3 frames of a labelled hit (shot) frame; negatives: all other candidates.
Features: courtsense.events.detect.CAND_FEATURES. Writes models/events.pt (small MLP, sigmoid output).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtsense.events.detect import CAND_FEATURES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=400)
    a = ap.parse_args()
    X, Y, VA = [], [], []
    for m, l in zip(a.match, a.labels):
        ev = pd.read_parquet(Path(m) / "events_raw.parquet")
        gt = pd.read_csv(l).frame.to_numpy()
        hi = ev.frame.max()
        if len(gt) and gt.max() < hi:  # labels cover only part of the run: use the labelled range only
            ev = ev[ev.frame <= gt.max() + 15]
        if ev.empty:
            continue
        d = np.abs(ev.frame.to_numpy()[:, None] - gt[None]).min(1)
        X.append(ev[[c if c in ev.columns else "kink" for c in CAND_FEATURES]].to_numpy(float))
        Y.append((d <= 3).astype(np.float32))
        fr = ev.frame.to_numpy()
        VA.append(fr >= np.quantile(fr, 0.8))
        print(m, len(ev), "candidates,", int((d <= 3).sum()), "positives")
    X, Y = np.nan_to_num(np.concatenate(X)), np.concatenate(Y)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    # validation = the last 20 % of each match in time (neighbouring frames are near-duplicates,
    # so a random split would leak and overstate the score)
    va_mask = np.concatenate(VA)
    va, tr = np.flatnonzero(va_mask), np.flatnonzero(~va_mask)
    net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    pos_w = torch.tensor([(1 - Y[tr].mean()) / max(1e-3, Y[tr].mean())])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, Yt = torch.tensor(Xn, dtype=torch.float32), torch.tensor(Y)
    best, state = -1, None
    for ep in range(a.epochs):
        net.train()
        opt.zero_grad()
        lossf(net(Xt[tr]).squeeze(1), Yt[tr]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(Xt[va]).squeeze(1)).numpy() > 0.5
        y = Y[va] > 0.5
        tp = (p & y).sum()
        f1 = 2 * tp / max(1, p.sum() + y.sum())
        if f1 > best:
            best, state = f1, {k: v.clone() for k, v in net.state_dict().items()}
    print(f"val hit F1 (candidate level) {best:.3f}")
    torch.save({"model": state, "mu": mu.tolist(), "sd": sd.tolist(), "features": CAND_FEATURES, "val_f1": best},
               ROOT / "models/events.pt")
    print("installed models/events.pt")


if __name__ == "__main__":
    main()
