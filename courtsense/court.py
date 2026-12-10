"""Padel court 3D model: named keypoints, painted lines, wall planes, enclosure tests.

World frame (metres): origin = floor point under the net centre; x along the net (-5..5, +x = right as
seen from the near/camera end), y along the court (-10 near end .. +10 far end), z up.
Near team (A1/A2) defends y<0, far team (B1/B2) y>0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Plane:
    name: str
    point: np.ndarray          # a point on the plane
    normal: np.ndarray         # unit normal pointing INTO the court
    # rectangular extent in plane coords for "is the hit inside this wall": (axis, lo, hi) pairs
    extent: dict = field(default_factory=dict)
    kind: str = "glass"        # glass | mesh

    def signed_distance(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p) - self.point) @ self.normal


class PadelCourt:
    def __init__(self, cfg: dict | None = None):
        c = (cfg or {}).get("court", {}) if cfg else {}
        self.W = float(c.get("width", 10.0))
        self.L = float(c.get("length", 20.0))
        self.hw, self.hl = self.W / 2, self.L / 2
        self.svc = float(c.get("service_line_from_net", 6.95))
        net = c.get("net", {})
        self.net_c = float(net.get("height_centre", 0.88))
        self.net_p = float(net.get("height_posts", 0.92))
        bw = c.get("back_wall", {})
        self.back_glass = float(bw.get("glass_height", 3.0))
        self.back_total = float(bw.get("total_height", 4.0))
        sw = c.get("side_wall", {})
        self.side_glass_len = float(sw.get("glass_length_from_back", 4.0))
        self.side_glass_h = float(sw.get("glass_height", 3.0))
        self.side_step_from_back = float(sw.get("step_from_back", 2.0))
        self.side_step_h = float(sw.get("step_height", 2.0))
        self.side_mesh_top = float(sw.get("mesh_top", 3.0))
        self.keypoints = self._keypoints()
        self.lines = self._lines()
        self.planes = self._planes()

    # ------------------------------------------------------------------ geometry
    def _keypoints(self) -> dict[str, np.ndarray]:
        hw, hl, s = self.hw, self.hl, self.svc
        sb = hl - self.side_step_from_back      # y of the side-glass step
        ge = hl - self.side_glass_len           # y where side glass ends
        k = {
            # floor (z=0)
            "floor_near_l": (-hw, -hl, 0), "floor_near_r": (hw, -hl, 0),
            "floor_far_l": (-hw, hl, 0), "floor_far_r": (hw, hl, 0),
            "floor_net_l": (-hw, 0, 0), "floor_net_r": (hw, 0, 0),
            "floor_svc_near_l": (-hw, -s, 0), "floor_svc_near_r": (hw, -s, 0),
            "floor_svc_far_l": (-hw, s, 0), "floor_svc_far_r": (hw, s, 0),
            "floor_svc_near_c": (0, -s, 0), "floor_svc_far_c": (0, s, 0),
            "floor_net_c": (0, 0, 0),
            # net
            "net_post_l": (-hw, 0, self.net_p), "net_post_r": (hw, 0, self.net_p),
            "net_top_c": (0, 0, self.net_c),
            # back walls
            "wall_near_glass_l": (-hw, -hl, self.back_glass), "wall_near_glass_r": (hw, -hl, self.back_glass),
            "wall_far_glass_l": (-hw, hl, self.back_glass), "wall_far_glass_r": (hw, hl, self.back_glass),
            "wall_near_mesh_l": (-hw, -hl, self.back_total), "wall_near_mesh_r": (hw, -hl, self.back_total),
            "wall_far_mesh_l": (-hw, hl, self.back_total), "wall_far_mesh_r": (hw, hl, self.back_total),
            # side-glass steps (3 m -> 2 m) and glass ends, both sides, both ends
            "wall_step_far_l_hi": (-hw, sb, self.side_glass_h), "wall_step_far_r_hi": (hw, sb, self.side_glass_h),
            "wall_step_far_l_lo": (-hw, sb, self.side_step_h), "wall_step_far_r_lo": (hw, sb, self.side_step_h),
            "wall_step_near_l_hi": (-hw, -sb, self.side_glass_h), "wall_step_near_r_hi": (hw, -sb, self.side_glass_h),
            "wall_step_near_l_lo": (-hw, -sb, self.side_step_h), "wall_step_near_r_lo": (hw, -sb, self.side_step_h),
            "wall_glass_end_far_l": (-hw, ge, self.side_step_h), "wall_glass_end_far_r": (hw, ge, self.side_step_h),
            "wall_glass_end_near_l": (-hw, -ge, self.side_step_h), "wall_glass_end_near_r": (hw, -ge, self.side_step_h),
        }
        return {n: np.array(v, dtype=np.float64) for n, v in k.items()}

    def _lines(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Straight 3D segments visible in the image (painted lines + wall/floor junctions + wall tops)."""
        hw, hl, s = self.hw, self.hl, self.svc
        P = lambda *v: np.array(v, float)  # noqa: E731
        return {
            "baseline_near": (P(-hw, -hl, 0), P(hw, -hl, 0)),
            "baseline_far": (P(-hw, hl, 0), P(hw, hl, 0)),
            "side_l": (P(-hw, -hl, 0), P(-hw, hl, 0)),
            "side_r": (P(hw, -hl, 0), P(hw, hl, 0)),
            "service_near": (P(-hw, -s, 0), P(hw, -s, 0)),
            "service_far": (P(-hw, s, 0), P(hw, s, 0)),
            "centre": (P(0, -s, 0), P(0, s, 0)),
            "net_top": (P(-hw, 0, self.net_p), P(hw, 0, self.net_p)),
            "far_glass_top": (P(-hw, hl, self.back_glass), P(hw, hl, self.back_glass)),
        }

    # the painted / high-contrast floor lines used for image line refinement
    FLOOR_LINES = ("service_near", "service_far", "centre", "baseline_far", "side_l", "side_r")

    def _planes(self) -> list[Plane]:
        hw, hl = self.hw, self.hl
        return [
            Plane("floor", np.array([0, 0, 0.0]), np.array([0, 0, 1.0]), kind="floor"),
            Plane("back_near", np.array([0, -hl, 0.0]), np.array([0, 1.0, 0]), {"z": (0, self.back_glass)}),
            Plane("back_far", np.array([0, hl, 0.0]), np.array([0, -1.0, 0]), {"z": (0, self.back_glass)}),
            Plane("side_left", np.array([-hw, 0, 0.0]), np.array([1.0, 0, 0])),
            Plane("side_right", np.array([hw, 0, 0.0]), np.array([-1.0, 0, 0])),
        ]

    def wall_kind(self, plane: str, p: np.ndarray) -> str:
        """glass / mesh at a contact point on a wall plane (padel rebound rules depend on it)."""
        x, y, z = p
        if plane.startswith("back"):
            return "glass" if z <= self.back_glass else "mesh"
        if plane.startswith("side"):
            d_back = self.hl - abs(y)
            if d_back <= self.side_step_from_back:
                return "glass" if z <= self.side_glass_h else "mesh"
            if d_back <= self.side_glass_len:
                return "glass" if z <= self.side_step_h else "mesh"
            return "mesh"
        return "floor"

    # ------------------------------------------------------------------ tests
    def inside_court(self, xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        xy = np.atleast_2d(xy)
        return (np.abs(xy[:, 0]) <= self.hw + margin) & (np.abs(xy[:, 1]) <= self.hl + margin)

    def inside_enclosure(self, xy: np.ndarray, margin: float = 1.2) -> np.ndarray:
        """Court plus the door run-out zones next to the net on both sides (players may play from outside)."""
        xy = np.atleast_2d(xy)
        in_court = self.inside_court(xy, margin)
        door_zone = (np.abs(xy[:, 0]) <= self.hw + 2.5) & (np.abs(xy[:, 1]) <= self.hl - self.side_glass_len + 0.5)
        return in_court | door_zone

    def side_of(self, y: float) -> str:
        return "near" if y < 0 else "far"

    def zone(self, y: float) -> str:
        """net / transition / back zone relative to own half."""
        d = abs(y)
        return "net" if d < 3.5 else ("transition" if d < self.svc + 0.3 else "back")

    def floor_line_samples(self, step: float = 0.1) -> dict[str, np.ndarray]:
        out = {}
        for n in self.FLOOR_LINES:
            a, b = self.lines[n]
            k = max(2, int(np.linalg.norm(b - a) / step))
            out[n] = a[None] + (b - a)[None] * np.linspace(0, 1, k)[:, None]
        return out

    def wireframe(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Segments for drawing the full enclosure (lines + wall outlines)."""
        hw, hl = self.hw, self.hl
        P = lambda *v: np.array(v, float)  # noqa: E731
        segs = list(self.lines.values())
        for sy in (-1, 1):
            y = sy * hl
            segs += [(P(-hw, y, 0), P(-hw, y, self.back_total)), (P(hw, y, 0), P(hw, y, self.back_total)),
                     (P(-hw, y, self.back_glass), P(hw, y, self.back_glass)),
                     (P(-hw, y, self.back_total), P(hw, y, self.back_total))]
            for sx in (-1, 1):
                x = sx * hw
                sb = sy * (hl - self.side_step_from_back)
                ge = sy * (hl - self.side_glass_len)
                segs += [(P(x, y, self.side_glass_h), P(x, sb, self.side_glass_h)),
                         (P(x, sb, self.side_glass_h), P(x, sb, self.side_step_h)),
                         (P(x, sb, self.side_step_h), P(x, ge, self.side_step_h)),
                         (P(x, ge, self.side_step_h), P(x, ge, 0))]
        return segs

    def to_json(self) -> dict:
        return {
            "width": self.W, "length": self.L, "service_line": self.svc,
            "net": {"centre": self.net_c, "posts": self.net_p},
            "back_wall": {"glass": self.back_glass, "total": self.back_total},
            "side_wall": {"glass_len": self.side_glass_len, "glass_h": self.side_glass_h,
                          "step_from_back": self.side_step_from_back, "step_h": self.side_step_h,
                          "mesh_top": self.side_mesh_top},
            "keypoints": {k: v.tolist() for k, v in self.keypoints.items()},
        }
