"""3D regions of interest in the robot base frame: boxes, tubes around a gripper path, and gripper boxes."""

from dataclasses import dataclass

import numpy as np
from droid_fusion.geometry import in_bounds


@dataclass(frozen=True)
class Box:
    bounds: np.ndarray  # [xmin, ymin, zmin, xmax, ymax, zmax]

    def __post_init__(self):
        bounds = np.asarray(self.bounds, dtype=float).reshape(6)
        if np.any(bounds[:3] >= bounds[3:]):
            raise ValueError("Box min bounds must be below max bounds")
        object.__setattr__(self, "bounds", bounds)

    def contains(self, xyz):
        return in_bounds(np.asarray(xyz), self.bounds)

    def describe(self):
        return dict(kind="box", bounds_m=self.bounds.tolist())


@dataclass(frozen=True)
class Tube:
    """Points within ``radius`` of a polyline (a swept sphere, i.e. a chain of capsules)."""

    polyline: np.ndarray
    radius: float

    def __post_init__(self):
        line = np.asarray(self.polyline, dtype=float).reshape(-1, 3)
        if not len(line) or self.radius <= 0:
            raise ValueError("Tube needs at least one point and a positive radius")
        object.__setattr__(self, "polyline", line)

    def contains(self, xyz):
        xyz = np.asarray(xyz)
        lo, hi = self.polyline.min(0) - self.radius, self.polyline.max(0) + self.radius
        candidates = np.flatnonzero(in_bounds(xyz, np.concatenate((lo, hi))))
        p = xyz[candidates].astype(float)
        best = np.sum((p - self.polyline[0]) ** 2, axis=1)
        for a, b in zip(self.polyline[:-1], self.polyline[1:], strict=True):
            ab = b - a
            if ab @ ab < 1e-18:
                continue
            t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
            np.minimum(best, np.sum((p - a - t[:, None] * ab) ** 2, axis=1), out=best)
        inside = np.zeros(len(xyz), dtype=bool)
        inside[candidates] = best <= self.radius**2
        return inside

    def describe(self):
        return dict(kind="tube", radius_m=float(self.radius), polyline_m=self.polyline.tolist())


@dataclass(frozen=True)
class PoseBoxes:
    """Union of one tool-frame box [lo, hi] placed at each pose: a box at one pose, or the volume a rigid
    gripper envelope sweeps along a sequence of poses (T_B_E, 4x4)."""

    poses: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        poses = np.asarray(self.poses, dtype=float).reshape(-1, 4, 4)
        lo, hi = np.asarray(self.lo, dtype=float).reshape(3), np.asarray(self.hi, dtype=float).reshape(3)
        if not len(poses) or np.any(lo >= hi):
            raise ValueError("PoseBoxes needs at least one pose and lo < hi")
        object.__setattr__(self, "poses", poses)
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    def contains(self, xyz):
        xyz = np.asarray(xyz)
        corners = np.array(np.meshgrid(*zip(self.lo, self.hi, strict=True), indexing="ij")).reshape(3, -1).T
        inside = np.zeros(len(xyz), dtype=bool)
        for pose in self.poses:
            world = corners @ pose[:3, :3].T + pose[:3, 3]
            candidates = np.flatnonzero(~inside & in_bounds(xyz, np.concatenate((world.min(0), world.max(0)))))
            local = (xyz[candidates] - pose[:3, 3]) @ pose[:3, :3]
            inside[candidates[np.all((local >= self.lo) & (local <= self.hi), axis=1)]] = True
        return inside

    def describe(self):
        return dict(kind="pose_boxes", lo_m=self.lo.tolist(), hi_m=self.hi.tolist(), poses=len(self.poses))


@dataclass(frozen=True)
class Union:
    parts: dict

    def contains(self, xyz):
        return np.logical_or.reduce([part.contains(xyz) for part in self.parts.values()])

    def describe(self):
        return dict(kind="union", parts={name: part.describe() for name, part in self.parts.items()})


def gripper_region(ee_poses, start, target, pad_centre_m, pad_box_m, envelope_lo_m, envelope_hi_m, margin_m):
    """Contact box between the open pads at ``target`` and the open-gripper envelope (grown by ``margin_m``)
    swept over observations ``start..target``, both in panda_link8 coordinates (scenario A, PLAN.md §8.3)."""
    centre, half = np.array([0.0, 0.0, pad_centre_m]), np.asarray(pad_box_m, dtype=float) / 2
    contact = PoseBoxes(ee_poses[target : target + 1], centre - half, centre + half)
    passage = PoseBoxes(
        ee_poses[start : target + 1], np.asarray(envelope_lo_m) - margin_m, np.asarray(envelope_hi_m) + margin_m
    )
    return dict(contact=contact, passage=passage, region=Union(dict(contact=contact, passage=passage)))


def simplify(points, min_step):
    """Drop consecutive samples closer than ``min_step`` (always keeps both ends)."""
    points = np.asarray(points, dtype=float)
    kept = [points[0]]
    for point in points[1:-1]:
        if np.linalg.norm(point - kept[-1]) >= min_step:
            kept.append(point)
    if len(points) > 1 and np.linalg.norm(points[-1] - kept[-1]) > 1e-9:
        kept.append(points[-1])
    return np.asarray(kept)


def tcp_positions(ee_poses, offset):
    """Fingertip-center positions: T_B_E @ offset, with the offset given in the panda_link8 frame."""
    return ee_poses[:, :3, :3] @ np.asarray(offset, dtype=float) + ee_poses[:, :3, 3]


def lateral_shift(polyline, distance):
    """Translate the path sideways, perpendicular to its start→end direction in the base xy plane."""
    direction = polyline[-1] - polyline[0]
    direction[2] = 0
    norm = np.linalg.norm(direction)
    if norm < 1e-3:
        raise ValueError("Path has no horizontal extent; cannot define a lateral shift")
    lateral = np.cross([0.0, 0.0, 1.0], direction / norm)
    return polyline + distance * lateral


def gripper_close_observation(gripper, start, delta):
    changed = np.flatnonzero(np.abs(gripper[start:] - gripper[start]) > delta)
    return int(start + changed[0]) if len(changed) else None


def approach_path(run, settings, episode_dir=None):
    """Executed TCP path from the first fusion frame to the gripper-close observation (offline oracle)."""
    start = settings.get("start_observation")
    start = run.fusion[0] if start is None else int(start)
    end = settings.get("end_observation")
    end_source = "config"
    if end is None:
        if episode_dir is None:
            raise ValueError("Set roi.path.end_observation or episode_dir to locate the gripper-close observation")
        from droid_fusion.droid_io import Episode

        end = gripper_close_observation(Episode(episode_dir).gripper, start, settings["gripper_close_delta"])
        if end is None:
            raise ValueError(f"No gripper change after observation {start}; set roi.path.end_observation")
        end_source = "first gripper change in trajectory.h5"
    end = int(end)
    if not 0 <= start < end < len(run.ee_poses):
        raise ValueError(f"Invalid path observations {start}..{end}")
    raw = tcp_positions(run.ee_poses[start : end + 1], settings["tcp_offset_m"])
    polyline = simplify(raw, settings.get("min_step_m", 0.0))
    radius = settings["gripper_width_m"] / 2 + settings["margin_m"]
    info = dict(
        source="offline_oracle: executed future trajectory (FK of measured joints)",
        start_observation=start,
        end_observation=end,
        end_source=end_source,
        tcp_offset_m=list(settings["tcp_offset_m"]),
        radius_m=radius,
        samples=len(polyline),
        length_m=float(np.sum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))),
    )
    return polyline, radius, info


def build(config, run, need_path=True):
    """Return named ROIs (``None`` when unavailable) plus path metadata."""
    rois, info = {}, {}
    manual = config["roi"].get("manual_box_m")
    rois["manual"] = Box(manual) if manual is not None else None
    if need_path:
        polyline, radius, info = approach_path(run, config["roi"]["path"], config.get("episode_dir"))
        rois["path"] = Tube(polyline, radius)
        shift = config["roi"]["path"]["shift_m"]
        rois["shifted_path"] = Tube(lateral_shift(polyline, shift), radius)
        info["shift_m"] = shift
    choice = config["roi"]["evaluation"]
    rois["evaluation"] = Box(choice) if isinstance(choice, list) else rois.get(choice)
    return rois, info
