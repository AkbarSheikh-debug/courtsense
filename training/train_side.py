"""Train the swing-pose stroke models on the set from build_stroke_side.py.

  python training/build_stroke_side.py ; python training/train_side.py      # -> models/side.pt, models/overhead.pt

side: forehand vs backhand (ground strokes and volleys); overhead: overhead vs ground stroke.

Inputs: courtsense.shots.side.side_inputs (hitter's arm joints relative to the shoulders over SIDE_WIN, mirrored per
court half, + the ball). Two model kinds are compared by 5-fold cross-validation over contiguous time blocks of each
match ('summary' = 10 swing features, 'seq' = the whole sequence); the better one is trained on everything and
installed only if it beats the best single cue (racket-wrist side before contact).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtsense.shots.side import SIDE_WIN, build_side_net, side_inputs, side_raw, side_vector  # noqa: E402


TARGETS = {  # target -> (strokes used, positive label, installed file)
    "side": (("forehand", "backhand"), "forehand", "models/side.pt"),
    "overhead": (("forehand", "backhand", "overhead"), "overhead", "models/overhead.pt"),
}


def load(paths, target="side"):
    use, pos, _ = TARGETS[target]
    seqs, summs, ys, groups = [], [], [], []
    for gi, p in enumerate(paths):
        d = np.load(p, allow_pickle=True)
        order = np.argsort(d["frame"])
        for i in order:
            lab = str(d["label"][i])
            if lab not in use:
                continue
            kps = {o: d["kps"][i][o - SIDE_WIN[0]] for o in range(SIDE_WIN[0], SIDE_WIN[1] + 1)
                   if np.isfinite(d["kps"][i][o - SIDE_WIN[0]]).all()}
            ball = {o: d["ball"][i][o - SIDE_WIN[0]] for o in range(SIDE_WIN[0], SIDE_WIN[1] + 1)}
            seq, summ = side_inputs(kps, ball, bool(d["near_half"][i]))
            seqs.append(seq)
            summs.append(summ)
            ys.append(1.0 if lab == pos else 0.0)
            groups.append(gi)
        print(Path(p).name, int((np.array(groups) == gi).sum()), "strokes")
    return seqs, summs, np.array(ys, np.float32), np.array(groups)


def fit(kind, seqs, summs, y, tr, epochs, seed=0):
    torch.manual_seed(seed)
    vals = np.stack([side_raw(kind, s, m) for s, m in zip(seqs, summs)])
    with np.errstate(all="ignore"):
        mu = np.nan_to_num(np.nanmean(vals[tr], 0))
        sd = np.nan_to_num(np.nanstd(vals[tr], 0), nan=1.0) + 1e-3
    X = torch.tensor(np.stack([side_vector(kind, s, m, mu, sd) for s, m in zip(seqs, summs)]))
    Y = torch.tensor(y)
    net = build_side_net(kind)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=3e-2)
    lossf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        lossf(net(X[tr]), Y[tr]).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(X)).numpy()
    return net, mu, sd, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="*", default=sorted(str(p) for p in (ROOT / "data/datasets/stroke_side").glob("*.npz")))
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), choices=list(TARGETS))
    ap.add_argument("--epochs-grid", type=int, nargs="+", default=[100, 200, 400])
    a = ap.parse_args()
    for t in a.targets:
        train_target(t, a.data, a.epochs_grid)


def train_target(target, data, epochs_grid):
    print(f"== {target}")
    seqs, summs, y, groups = load(data, target)
    n = len(y)
    # 5 folds; each fold takes one contiguous time block from every match
    folds = [[] for _ in range(5)]
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        for k, blk in enumerate(np.array_split(idx, 5)):
            folds[k] += blk.tolist()
    folds = [np.array(f) for f in folds]
    if target == "side":
        cue = np.array([m["rw_pre"] for m in summs])
        base, what = float(np.mean((np.nan_to_num(cue) > 0) == (y > 0.5))), "racket wrist side before contact"
    else:
        base, what = float(max(y.mean(), 1 - y.mean())), "majority class"
    print(f"{n} strokes ({y.mean():.0%} positive); baseline ({what}): {base:.3f}")
    best = (None, None, -1.0)
    for kind in ("summary", "seq"):
        for ep in epochs_grid:
            accs = []
            for va in folds:
                tr = np.setdiff1d(np.arange(n), va)
                ps = np.mean([fit(kind, seqs, summs, y, tr, ep, s)[3][va] for s in range(3)], 0)
                accs.append(float(np.mean((ps > 0.5) == (y[va] > 0.5))))
            print(f"  {kind:7s} {ep:4d} epochs: CV accuracy {np.mean(accs):.3f}  folds {np.round(accs, 2).tolist()}")
            if np.mean(accs) > best[2]:
                best = (kind, ep, float(np.mean(accs)))
    kind, ep, acc = best
    out = ROOT / TARGETS[target][2]
    if acc <= base:
        print(f"no model beats the baseline: {out.name} not installed")
        return
    net, mu, sd, _ = fit(kind, seqs, summs, y, np.arange(n), ep)
    torch.save({"model": net.state_dict(), "kind": kind, "target": target, "mu": mu.tolist(), "sd": sd.tolist(),
                "cv_acc": acc, "baseline": base, "epochs": ep, "n": n}, out)
    print(f"installed {out.relative_to(ROOT)} ({kind}, {ep} epochs, CV {acc:.3f} vs baseline {base:.3f})")


if __name__ == "__main__":
    main()
