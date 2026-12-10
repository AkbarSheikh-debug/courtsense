"""Adapter to the Fast SAM 3D Body gRPC service (3D-keypoints-SAM3D-VOD, protos/sam3d.proto).

Start the service from that repo (default localhost:50052). We stream our tracked player boxes for
selected frames (baseline_fps + dense windows around every hit) and anchor the returned camera-space
joints in court coordinates:
    world_dir = R_cam^T @ joint_cam          (calibrated rotation; joints are root-relative, OpenCV axes)
    translate so the lowest foot joint sits on the smoothed ground point (z = ankle height).
"""
from __future__ import annotations

import asyncio
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..camera import Camera

log = logging.getLogger(__name__)
SVC = Path(__file__).resolve().parents[2] / "services" / "sam3d"
PIDS = ["A1", "A2", "B1", "B2"]


def select_frames(n_frames: int, fps: float, hit_frames: list[int], baseline_fps: float = 10, dense_s: float = 0.6):
    step = max(1, int(round(fps / baseline_fps)))
    sel = set(range(0, n_frames, step))
    w = int(dense_s * fps)
    for h in hit_frames:
        sel.update(range(max(0, h - w), min(n_frames, h + w + 1)))
    return sorted(sel)


def anchor_to_court(joints_cam: np.ndarray, cam: Camera, ground_xy: tuple[float, float], foot_idx: list[int]) -> np.ndarray:
    rel = joints_cam - joints_cam.mean(0)
    W = rel @ cam.R            # rows: R^T @ j
    foot = W[foot_idx]
    low = foot[np.argmin(foot[:, 2])]
    shift = np.array([ground_xy[0], ground_xy[1], 0.08]) - np.array([foot[:, 0].mean(), foot[:, 1].mean(), low[2]])
    return W + shift


def run_sam3d(video_url: str, ptracks: pd.DataFrame, smooth: pd.DataFrame, cam: Camera, frames: list[int],
              addr: str = "localhost:50052", timeout_s: float = 3600) -> pd.DataFrame:
    sys.path.insert(0, str(SVC))
    import grpc
    import sam3d_pb2
    import sam3d_pb2_grpc

    by_f = {f: g for f, g in ptracks[ptracks.pid != ""].groupby("frame")}
    smi = smooth.set_index(["pid", "frame"])[["x", "y"]]
    rows = []

    async def gen():
        yield sam3d_pb2.FrameDataRequest(frame_index=-1, video_url=video_url, job_id="courtsense")
        for f in frames:
            g = by_f.get(f)
            if g is None:
                continue
            req = sam3d_pb2.FrameDataRequest(frame_index=int(f), job_id="courtsense")
            for _, r in g.iterrows():
                req.fighters.append(sam3d_pb2.FighterBBox(fighter_index=PIDS.index(r.pid), x1=float(r.x1),
                                                          y1=float(r.y1), x2=float(r.x2), y2=float(r.y2)))
            yield req

    async def main():
        async with grpc.aio.insecure_channel(addr) as ch:
            stub = sam3d_pb2_grpc.Sam3DServiceStub(ch)
            async for resp in stub.ProcessFrames(gen(), timeout=timeout_s):
                for pose in resp.poses:
                    pid = PIDS[pose.fighter_index]
                    key = (pid, int(resp.frame_index))
                    if key not in smi.index:
                        continue
                    labels = [j.label for j in pose.joints]
                    J = np.array([[j.x, j.y, j.z] for j in pose.joints], float)
                    feet = [i for i, l in enumerate(labels) if "ankle" in l or "heel" in l or "toe" in l] or [len(J) - 1]
                    Wj = anchor_to_court(J, cam, tuple(smi.loc[key]), feet)
                    rows.append({"pid": pid, "frame": int(resp.frame_index), "labels": labels,
                                 "joints": np.round(Wj, 3).reshape(-1).tolist(),
                                 "conf": list(pose.keypoint_conf)})

    try:
        asyncio.run(main())
    except Exception as e:
        log.warning("SAM3D service unavailable (%s) - falling back to billboard lift", e)
        return pd.DataFrame()
    return pd.DataFrame(rows)
