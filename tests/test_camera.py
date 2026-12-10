import cv2
import numpy as np

from courtsense.camera import homography_to_camera, solve_camera
from tests.conftest import look_at_camera


def test_project_backproject_roundtrip(cam):
    X = np.array([[1.0, 2.0, 0.0], [-4.0, 9.0, 0.0], [3.0, -8.0, 0.0]])
    uv = cam.project(X)
    back = cam.pixel_to_ground(uv)
    assert np.allclose(back, X[:, :2], atol=1e-6)


def test_homography_closed_form_recovers_focal(court, cam):
    names = [n for n, p in court.keypoints.items() if p[2] == 0]
    P3 = np.array([court.keypoints[n] for n in names])
    uv = cam.project(P3)
    H, _ = cv2.findHomography(P3[:, :2], uv, 0)
    c = homography_to_camera(H, cam.width, cam.height)
    assert abs(c.f - cam.f) / cam.f < 0.01
    assert np.allclose(c.center, cam.center, atol=0.05)


def test_solve_with_noise_and_distortion(court):
    cam = look_at_camera(k1=-0.08)
    names = list(court.keypoints)
    P3 = np.array([court.keypoints[n] for n in names])
    uv = cam.project(P3)
    ok = np.isfinite(uv).all(1) & (uv[:, 0] > 0) & (uv[:, 0] < 1920) & (uv[:, 1] > 0) & (uv[:, 1] < 1080)
    rng = np.random.default_rng(0)
    uvn = uv[ok] + rng.normal(0, 0.7, uv[ok].shape)
    c, st = solve_camera(P3[ok], uvn, 1920, 1080)
    assert st["rmse_px"] < 1.5
    assert abs(c.f - cam.f) / cam.f < 0.03
    assert np.linalg.norm(c.center - cam.center) < 0.3
    # ground mapping error at far baseline
    test = np.array([[0, 9.5, 0.0], [4.5, 9.5, 0], [-4.5, -9.0, 0]])
    err = np.linalg.norm(c.pixel_to_ground(cam.project(test)) - test[:, :2], axis=1)
    assert err.max() < 0.15
