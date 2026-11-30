"""Deterministic streaming voxel averages and binary PLY point clouds."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray
    counts: np.ndarray
    frame_rgb: np.ndarray


def _reduce(keys, sums):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    values = np.column_stack([np.bincount(inverse, weights=col) for col in sums.T])
    return unique, values


class VoxelMap:
    def __init__(self, voxel_m):
        if not np.isfinite(voxel_m) or voxel_m <= 0:
            raise ValueError("Voxel size must be positive and finite")
        self.voxel_m = voxel_m
        self.keys = np.empty((0, 3), dtype=np.int64)
        self.sums = np.empty((0, 10), dtype=float)

    def add(self, points, colors, frame_color):
        if not len(points):
            return
        keys = np.floor(points / self.voxel_m).astype(np.int64)
        sums = np.column_stack((points, colors, np.broadcast_to(frame_color, points.shape), np.ones(len(points))))
        keys, sums = _reduce(keys, sums)
        self.keys, self.sums = _reduce(np.concatenate((self.keys, keys)), np.concatenate((self.sums, sums)))

    def cloud(self, max_points=None):
        values = self.sums
        if max_points is not None and len(values) > max_points:
            values = values[np.linspace(0, len(values) - 1, max_points, dtype=int)]
        means = values[:, :9] / values[:, 9, None]
        return Cloud(means[:, :3].astype(np.float32), np.rint(means[:, 3:6]).astype(np.uint8),
                     values[:, 9].astype(np.uint32), np.rint(means[:, 6:9]).astype(np.uint8))

    def __len__(self):
        return len(self.keys)


def write_ply(path, cloud, frame_colors=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [(axis, "<f4") for axis in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")] + [("count", "<u4")]
    data = np.empty(len(cloud.xyz), dtype=fields)
    for axis, xyz in zip("xyz", cloud.xyz.T):
        data[axis] = xyz
    colors = cloud.frame_rgb if frame_colors else cloud.rgb
    for name, color in zip(("red", "green", "blue"), colors.T):
        data[name] = color
    data["count"] = cloud.counts
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property uint count\nend_header\n")
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        data.tofile(stream)
