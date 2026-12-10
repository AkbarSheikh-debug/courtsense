"""Own TrackNet-style ball heatmap network (3 stacked frames -> 3 heatmaps), used for training and inference.

Compact U-Net (VGG-ish encoder, skip connections). Input (B, 9, H, W) RGB of frames t-1, t, t+1 in [0,1];
output (B, 3, H, W) logits of a Gaussian ball heatmap per input frame. Trained by training/train_tracknet.py.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout, n=2):
    layers = []
    for i in range(n):
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                   nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class TrackNet(nn.Module):
    def __init__(self, in_frames: int = 3, base: int = 32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1 = _block(3 * in_frames, c[0])
        self.e2 = _block(c[0], c[1])
        self.e3 = _block(c[1], c[2], 3)
        self.e4 = _block(c[2], c[3], 3)
        self.d3 = _block(c[3] + c[2], c[2], 3)
        self.d2 = _block(c[2] + c[1], c[1])
        self.d1 = _block(c[1] + c[0], c[0])
        self.head = nn.Conv2d(c[0], in_frames, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([F.interpolate(e4, size=e3.shape[2:]), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[2:]), e2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[2:]), e1], 1))
        return self.head(d1)


def heatmap_peaks(hm: np.ndarray, thr: float = 0.5, max_n: int = 5, min_dist: int = 6) -> list[tuple[float, float, float]]:
    """Sub-pixel peaks of a probability heatmap -> [(x, y, score)]."""
    import cv2
    m = (hm >= thr).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        w = hm[ys, xs]
        out.append((float((xs * w).sum() / w.sum()), float((ys * w).sum() / w.sum()), float(w.max())))
    out.sort(key=lambda p: -p[2])
    return out[:max_n]


def load_tracknet(path, device="cuda") -> tuple[TrackNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = TrackNet(ck.get("in_frames", 3), ck.get("base", 32))
    m.load_state_dict(ck["model"])
    m.eval().to(device)
    return m, ck.get("meta", {"input_hw": [384, 640]})
