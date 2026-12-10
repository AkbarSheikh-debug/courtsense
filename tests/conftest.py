import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from courtsense.camera import Camera  # noqa: E402
from courtsense.court import PadelCourt  # noqa: E402


def look_at_camera(C=(0.3, -15.5, 5.0), target=(0, 1.0, 0), f=1500, w=1920, h=1080, k1=0.0) -> Camera:
    C = np.array(C, float)
    fwd = np.array(target, float) - C
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])  # rows: camera axes in world
    t = -R @ C
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    dist = np.array([k1, 0, 0, 0, 0.0])
    return Camera(K, dist, cv2.Rodrigues(R)[0].reshape(3), t, w, h)


@pytest.fixture
def court():
    return PadelCourt()


@pytest.fixture
def cam():
    return look_at_camera()
