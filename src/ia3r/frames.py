"""Wrist RGB-D frames and FK camera poses saved by a baseline ``droid-fusion run``."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from droid_fusion.geometry import apply, in_bounds, unproject


@dataclass(frozen=True)
class View:
    """One rectified left image with metric axial depth and its base-frame camera pose T_B_C."""

    observation: int
    rgb: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    k: np.ndarray
    pose: np.ndarray

    @property
    def shape(self):
        return self.depth.shape

    def subsample(self, stride):
        """Keep every ``stride``-th pixel. Pixel (u', v') is original (s·u', s·v'), so K scales by 1/s."""
        if stride == 1:
            return self
        scale = np.diag([1 / stride, 1 / stride, 1])
        s = slice(None, None, stride)
        return View(self.observation, self.rgb[s, s], self.depth[s, s], self.valid[s, s], scale @ self.k, self.pose)


@dataclass(frozen=True)
class Samples:
    """Masked base-frame points of one view."""

    xyz: np.ndarray
    rgb: np.ndarray
    pixels: tuple[np.ndarray, np.ndarray]
    valid_points: int


def row_mask(height, rows):
    """Same fractional image-row rule as the 11/30 baseline: keep pixel centers in [lo, hi)."""
    if rows is None:
        return np.ones(height, dtype=bool)
    v = (np.arange(height) + .5) / height
    return (v >= rows[0]) & (v < rows[1])


def sample(view, workspace, rows, stride=1):
    valid = view.valid & np.isfinite(view.depth) & (view.depth > 0)
    points, (v, u) = unproject(view.depth, view.k, valid, stride)
    xyz = apply(view.pose, points)
    keep = row_mask(view.shape[0], rows)[v] & in_bounds(xyz, workspace)
    return Samples(xyz[keep].astype(np.float32), view.rgb[v[keep], u[keep]], (v[keep], u[keep]), len(points))


def observed_mask(view, workspace, rows):
    """Valid held-out pixels after the shared row and workspace masks, with their base-frame points."""
    s = sample(view, workspace, rows)
    mask = np.zeros(view.shape, dtype=bool)
    mask[s.pixels] = True
    return mask, s


class FrameRun:
    def __init__(self, directory):
        self.directory = Path(directory)
        selection = self.directory / "frame_selection.csv"
        if not selection.is_file():
            raise ValueError(f"{self.directory} is not a baseline run (missing frame_selection.csv). "
                             "Run scripts/prepare_frames.sh or set frames_run.")
        with selection.open() as stream:
            rows = list(csv.DictReader(stream))
        self.fusion = [int(r["observation"]) for r in rows if r.get("split") == "fusion"]
        self.held_out = [int(r["observation"]) for r in rows if r.get("split") == "held_out"]
        if not self.fusion or not self.held_out:
            raise ValueError(f"{selection} has no fusion/held_out split")
        with np.load(self.directory / "camera_poses.npz") as poses:
            self.camera_poses = poses["T_B_C_fk"]
            self.ee_poses = poses["T_B_E_fk"]
        calibration = self.directory / "calibration.json"
        self.calibration = json.loads(calibration.read_text()) if calibration.is_file() else {}
        metrics = self.directory / "metrics.json"
        self.metrics = json.loads(metrics.read_text()) if metrics.is_file() else None
        runtime = self.directory / "runtime.json"
        self.runtime = json.loads(runtime.read_text()) if runtime.is_file() else None
        missing = [i for i in self.fusion + self.held_out if not self.frame_path(i).is_file()]
        if missing:
            raise ValueError(f"Missing frame NPZs for observations {missing} in {self.directory / 'frames'}")

    def frame_path(self, observation):
        return self.directory / "frames" / f"{observation:06}.npz"

    def view(self, observation):
        with np.load(self.frame_path(observation)) as frame:
            return View(observation, frame["rgb"], frame["depth_m"], frame["valid"], frame["K"],
                        self.camera_poses[observation])

    def accumulate(self, observations, workspace, rows, stride=1):
        """Concatenate masked base-frame XYZ (float32) and RGB (uint8) with per-frame counts."""
        xyz, rgb, counts = [], [], []
        for observation in observations:
            view = self.view(observation)
            s = sample(view, workspace, rows, stride)
            xyz.append(s.xyz)
            rgb.append(s.rgb)
            counts.append(dict(observation=observation, height=view.shape[0], width=view.shape[1],
                               rgb_dtype=str(view.rgb.dtype), depth_dtype=str(view.depth.dtype),
                               image_bytes=view.rgb.nbytes + view.depth.nbytes,
                               valid_points=s.valid_points, masked_points=len(s.xyz)))
        return np.concatenate(xyz), np.concatenate(rgb), counts
