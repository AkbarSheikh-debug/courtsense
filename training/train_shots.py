"""Train the shot classifier (MLP over courtsense.shots.classify.FEATURES) from labelled shots.

  python training/train_shots.py --match artifacts/2022_BCN_FinalF_1 --labels data/datasets/pt100/2022_BCN_FinalF_1/shots.csv [...]

Each labelled stroke (frame run start..end, +-3 frames) is matched to the pipeline's detected shot inside it; that
shot's features (artifacts/<match>/shots.parquet columns f_*) become the input. Labels are mapped to stroke
families (forehand / backhand / overhead); the pipeline keeps the rule-based subtype inside the chosen family.
Writes models/shots.pt; the pipeline uses it automatically (rules stay as fallback/sanity layer).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from courtsense.shots.classify import FEATURES, build_mlp, featurize  # noqa: E402

# Public labels (PadelTracker100) are stroke families: forehand / backhand (volleys included) / smash / serve.
# The model learns the family; the rules keep the finer padel subtype (volley, lob, bandeja, ...) inside it.
# Serves are left out: the rally engine decides them (first hit of a rally).
LABEL_MAP = {"forehand": "forehand", "backhand": "backhand", "smash": "overhead", "overhead": "overhead",
             "bandeja": "overhead", "vibora": "overhead", "forehand_volley": "forehand",
             "backhand_volley": "backhand"}


def load_pairs(match_dir: Path, labels: Path, tol=3):
    """Match each labelled stroke (frame run start..end) to the pipeline's detected shot inside it."""
    sh = pd.read_parquet(match_dir / "shots.parquet")
    gt = pd.read_csv(labels)
    gt["shot"] = gt.shot.str.lower().map(LABEL_MAP)
    gt = gt.dropna(subset=["shot"])
    X, y, rule, used = [], [], [], set()
    for _, g in gt.iterrows():
        lo = g.get("start", g.frame) - tol
        hi = g.get("end", g.frame) + tol
        c = sh[(sh.frame >= lo) & (sh.frame <= hi) & (sh.idx > 0) & ~sh.index.isin(used)]
        if c.empty:
            continue
        j = (c.frame - g.frame).abs().idxmin()
        used.add(j)
        r = sh.loc[j]
        X.append({k: r.get(f"f_{k}", np.nan) for k in FEATURES})
        y.append(g.shot)
        rule.append(r.get("family", None))
    return X, y, rule


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--epochs-grid", type=int, nargs="+", default=[50, 100, 200, 400])
    a = ap.parse_args()
    X, y, rule = [], [], []
    for m, l in zip(a.match, a.labels):
        xx, yy, rr = load_pairs(Path(m), Path(l))
        X += xx
        y += yy
        rule += rr
        print(m, len(xx), "matched shots")
    if len(X) < 30:
        sys.exit("not enough matched shots to train")
    classes = sorted(set(y))
    raw = np.array([[ft.get(k, np.nan) for k in FEATURES] for ft in X], float)
    Y = np.array([classes.index(c) for c in y])

    def fit(tr, epochs, seed=0):
        torch.manual_seed(seed)
        mu, sd = np.nan_to_num(np.nanmean(raw[tr], 0)), np.nan_to_num(np.nanstd(raw[tr], 0) + 1e-6, nan=1.0)
        Xt = torch.tensor(np.stack([featurize(ft, mu, sd) for ft in X]).astype(np.float32))
        net = build_mlp(Xt.shape[1], len(classes))
        opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
        w = torch.tensor(1.0 / np.maximum(1, np.bincount(Y[tr], minlength=len(classes))), dtype=torch.float32)
        lossf = torch.nn.CrossEntropyLoss(weight=w / w.sum() * len(classes))
        Yt = torch.tensor(Y)
        for _ in range(epochs):
            net.train()
            opt.zero_grad()
            lossf(net(Xt[tr]), Yt[tr]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(Xt).argmax(1).numpy()
        return net, mu, sd, pred

    # pairs are in time order: 5-fold cross-validation over contiguous time blocks (neighbouring shots of a
    # rally are correlated, so random folds would overstate accuracy); the epoch count is chosen here, never
    # by peeking at a validation score during training
    folds = np.array_split(np.arange(len(Y)), 5)
    rule_acc = np.mean([r == c for r, c in zip(rule, y)])
    print(f"rules: family accuracy {rule_acc:.3f}")
    best_ep, best_acc = None, -1
    for ep in a.epochs_grid:
        accs = []
        for va in folds:
            tr = np.setdiff1d(np.arange(len(Y)), va)
            accs.append(np.mean([(fit(tr, ep, s)[3][va] == Y[va]).mean() for s in range(3)]))
        print(f"MLP {ep:4d} epochs: CV accuracy {np.mean(accs):.3f}  (folds {np.round(accs, 2).tolist()})")
        if np.mean(accs) > best_acc:
            best_ep, best_acc = ep, float(np.mean(accs))
    if best_acc <= rule_acc:
        print("the learned model does not beat the rules on this data: not installed (rules stay in use)")
        return
    net, mu, sd, _ = fit(np.arange(len(Y)), best_ep)
    torch.save({"model": net.state_dict(), "classes": classes, "mu": mu.tolist(), "sd": sd.tolist(),
                "cv_acc": best_acc, "rule_acc": float(rule_acc), "epochs": best_ep, "features": FEATURES},
               ROOT / "models/shots.pt")
    print("installed models/shots.pt")


if __name__ == "__main__":
    main()
