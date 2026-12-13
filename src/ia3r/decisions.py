"""Grasp-decision geometry for scenario A (PLAN.md §8.2 ③): gripper body, clearance and pad-gap width.

All shapes are boxes in panda_link8 coordinates (x = finger width, y = closing axis, z = approach), placed at a
T_B_E pose. Signed distances are exact for each box (negative inside) and the body distance is the minimum over
its boxes.
"""

import numpy as np
from matplotlib.path import Path
from scipy.spatial import ConvexHull

from .roi import PoseBoxes


def box_sdf(local, lo, hi):
    """Signed distance from local points (N, 3) to the box [lo, hi]; negative inside."""
    centre, half = (np.asarray(lo) + np.asarray(hi)) / 2, (np.asarray(hi) - np.asarray(lo)) / 2
    q = np.abs(np.asarray(local, dtype=float) - centre) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)


def to_local(pose, xyz):
    return (np.asarray(xyz, dtype=float) - pose[:3, 3]) @ pose[:3, :3]


class GripperBody:
    """Union of named tool-frame boxes {name: (lo, hi)}."""

    def __init__(self, parts):
        self.parts = {name: (np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
                      for name, (lo, hi) in parts.items()}
        self.lo = np.min([lo for lo, _ in self.parts.values()], axis=0)
        self.hi = np.max([hi for _, hi in self.parts.values()], axis=0)

    def contains(self, poses, xyz, grow=0.0):
        """Points inside the body (each box grown by ``grow``) at any of ``poses``."""
        return np.logical_or.reduce([PoseBoxes(poses, lo - grow, hi + grow).contains(xyz)
                                     for lo, hi in self.parts.values()])

    def clearance(self, poses, xyz, reach):
        """Per pose: the smallest signed distance from ``xyz`` to the body, capped at ``reach`` (m)."""
        xyz = np.asarray(xyz)
        out = np.full(len(poses), float(reach))
        for i, pose in enumerate(poses):
            near = xyz[self.contains(pose[None], xyz, reach)]
            if len(near):
                local = to_local(pose, near)
                d = np.min([box_sdf(local, lo, hi) for lo, hi in self.parts.values()], axis=0)
                out[i] = min(float(d.min()), reach)
        return out

    def swept_clearance(self, pose, xyz, travel, cap):
        """Smallest signed distance from ``xyz`` to the body moving straight from ``travel`` back along its z axis
        to ``pose``, capped at ``cap`` (m). Exact: a box swept along its own axis is the box extended along it."""
        local = to_local(pose, xyz)
        near = np.all((local > self.lo - [cap, cap, travel + cap]) & (local < self.hi + cap), axis=1)
        if not near.any():
            return float(cap)
        local = local[near]
        d = np.min([box_sdf(local, lo - [0, 0, travel], hi) for lo, hi in self.parts.values()], axis=0)
        return float(min(d.min(), cap))

    def silhouette(self, t_e_c, k, shape, names, grow=0.0):
        """Pixels of a camera rigidly mounted at ``t_e_c`` (T_E_C) covered by the named boxes, grown by ``grow``.
        Depth-independent, so it also catches self points whose stereo depth is wrong."""
        t_c_e = np.linalg.inv(np.asarray(t_e_c, dtype=float))
        v, u = np.indices(shape)
        pixels = np.column_stack((u.ravel(), v.ravel()))
        mask = np.zeros(shape[0] * shape[1], dtype=bool)
        for name in names:
            lo, hi = self.parts[name]
            corners = np.array(np.meshgrid(*zip(lo - grow, hi + grow, strict=True), indexing="ij")).reshape(3, -1).T
            camera = corners @ t_c_e[:3, :3].T + t_c_e[:3, 3]
            if np.any(camera[:, 2] <= 0):
                raise ValueError(f"{name} reaches behind the camera; its silhouette is not a convex polygon")
            uv = camera @ np.asarray(k, dtype=float).T
            uv = uv[:, :2] / uv[:, 2:]
            mask |= Path(uv[ConvexHull(uv).vertices]).contains_points(pixels)
        return mask.reshape(shape)


def gap_width(pose, xyz, lo, hi, percentiles):
    """Points in the tool-frame box [lo, hi] at ``pose`` and their spread along the closing axis (y)."""
    local = to_local(pose, xyz)
    inside = np.all((local >= lo) & (local <= hi), axis=1)
    if inside.sum() < 2:
        return int(inside.sum()), None
    a, b = np.percentile(local[inside, 1], percentiles)
    return int(inside.sum()), float(b - a)


def grasp_candidates(nominal, yaw_deg, x_m, y_m, depth_m, tcp):
    """Poses around ``nominal`` (pad centre at link8 z = ``tcp``): yaw about the approach axis and pad-centre
    offsets in the nominal frame. Returns (poses (N, 4, 4), parameters (N, 4) = yaw°, x, y, depth)."""
    poses, params = [], []
    centre = nominal[:3, :3] @ [0, 0, tcp] + nominal[:3, 3]
    for yaw in yaw_deg:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        rotation = nominal[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for x in x_m:
            for y in y_m:
                for depth in depth_m:
                    pose = np.eye(4)
                    pose[:3, :3] = rotation
                    pose[:3, 3] = centre + nominal[:3, :3] @ [x, y, depth] - rotation[:, 2] * tcp
                    poses.append(pose)
                    params.append((yaw, x, y, depth))
    return np.array(poses), np.array(params, dtype=float)


def closing_check(pose, xyz, region_lo, region_hi, pad_lo, pad_hi, gap, tolerance, zone=False):
    """What the closing fingers meet, from points alone. Region = box between the open fingers (tool frame); on
    each side the fingers move along the closing axis (y) toward the centre. Returns (indices of the region
    points, the pads meet the outermost region point on both sides (a pad point within ``tolerance`` of it along
    y), region points form one cluster along y with no empty gap wider than ``gap``).

    ``zone``: the outermost points are taken only over region points at the pads' height (pad z range). A wrist
    camera approaching from above sees the whole top of a handle but often only one of its sides at pad height;
    with ``zone`` off, the far edge of the top then counts as a surface the pads cannot reach (PLAN.md §8.3 step 7).
    """
    local = to_local(pose, xyz)
    inside = np.flatnonzero(np.all((local >= region_lo) & (local <= region_hi), axis=1))
    if not len(inside):
        return inside, False, False
    y, xz = local[inside, 1], local[inside][:, [0, 2]]
    pad = np.all((xz >= np.asarray(pad_lo)[[0, 2]]) & (xz <= np.asarray(pad_hi)[[0, 2]]), axis=1)
    if zone:
        level = (xz[:, 1] >= pad_lo[2]) & (xz[:, 1] <= pad_hi[2])
        reach = y[level]
    else:
        reach = y
    on_pads = bool(pad.any() and y[pad].min() <= reach.min() + tolerance and y[pad].max() >= reach.max() - tolerance)
    single = bool(len(y) < 2 or np.diff(np.sort(y)).max() <= gap)
    return inside, on_pads, single


def choose_grasp(clearance, graspable, params, margin, cap, tie):
    """Planner shared by every map. Feasible: swept clearance ≥ ``margin`` and ``graspable``. Score =
    min(clearance, cap); among scores within ``tie`` of the best, the candidate closest to the nominal
    (|yaw|/15° + offset/5 mm + |depth|/10 mm) wins. Returns the index or None (no feasible candidate)."""
    clearance = np.asarray(clearance)
    feasible = (clearance >= margin) & np.asarray(graspable, dtype=bool)
    if not feasible.any():
        return None
    score = np.where(feasible, np.minimum(clearance, cap), -np.inf)
    close = np.abs(params[:, 0]) / 15 + np.hypot(params[:, 1], params[:, 2]) / 0.005 + np.abs(params[:, 3]) / 0.01
    best = np.flatnonzero(score >= score.max() - tie)
    return int(best[np.argmin(close[best])])


def shift_poses(poses, vector):
    shifted = np.array(poses, dtype=float, copy=True)
    shifted[:, :3, 3] += vector
    return shifted


def horizontal_lateral(start, end, fallback):
    """Unit horizontal vector perpendicular to start→end (base frame); ``fallback`` projected if no extent."""
    direction = np.asarray(end, dtype=float) - np.asarray(start, dtype=float)
    direction[2] = 0
    if np.linalg.norm(direction) < 1e-3:
        lateral = np.asarray(fallback, dtype=float).copy()
        lateral[2] = 0
        return lateral / np.linalg.norm(lateral)
    return np.cross([0.0, 0.0, 1.0], direction / np.linalg.norm(direction))
