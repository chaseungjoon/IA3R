"""Uniform and ROI-adaptive voxel downsampling at a matched point budget.

Every voxel grid is anchored at the base-frame origin. In an adaptive map each input point is assigned
once, to the ROI interior (inner voxel) or exterior (outer voxel), and each occupied voxel stores the
mean position and color of its points.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class SparseMap:
    name: str
    xyz: np.ndarray  # (N, 3) float32, base frame, meters
    rgb: np.ndarray  # (N, 3) uint8
    inside: np.ndarray  # (N,) bool, produced from the map's own ROI interior
    inner_voxel_m: float
    outer_voxel_m: float
    roi: dict | None = None
    budget: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.xyz)

    @property
    def nbytes(self):
        return self.xyz.nbytes + self.rgb.nbytes

    @property
    def metadata_bytes(self):
        return self.inside.nbytes if self.roi is not None else 0


def _keys(xyz, voxel):
    cells = np.floor(np.asarray(xyz, dtype=float) / voxel).astype(np.int64)
    lo = cells.min(axis=0)
    span = cells.max(axis=0) - lo + 1
    if np.prod(span.astype(float)) >= 2**62:
        raise ValueError("Voxel grid too large to index; check the workspace bounds")
    return np.ravel_multi_index(tuple((cells - lo).T), tuple(span))


def count_voxels(xyz, voxel):
    return len(np.unique(_keys(xyz, voxel))) if len(xyz) else 0


def downsample(xyz, rgb, voxel):
    if not len(xyz):
        return np.empty((0, 3), np.float32), np.empty((0, 3), np.uint8)
    _, inverse, counts = np.unique(_keys(xyz, voxel), return_inverse=True, return_counts=True)
    columns = np.column_stack((xyz, rgb)).astype(float)
    means = np.column_stack([np.bincount(inverse, weights=c) for c in columns.T]) / counts[:, None]
    return means[:, :3].astype(np.float32), np.rint(means[:, 3:]).astype(np.uint8)


def raw_map(xyz, rgb):
    return SparseMap("raw", xyz, rgb, np.zeros(len(xyz), bool), 0.0, 0.0)


def uniform_map(xyz, rgb, voxel, name="uniform"):
    out_xyz, out_rgb = downsample(xyz, rgb, voxel)
    return SparseMap(name, out_xyz, out_rgb, np.zeros(len(out_xyz), bool), voxel, voxel)


def adaptive_map(xyz, rgb, inside, inner, outer, name, roi=None):
    in_xyz, in_rgb = downsample(xyz[inside], rgb[inside], inner)
    out_xyz, out_rgb = downsample(xyz[~inside], rgb[~inside], outer)
    flags = np.concatenate((np.ones(len(in_xyz), bool), np.zeros(len(out_xyz), bool)))
    return SparseMap(
        name, np.concatenate((in_xyz, out_xyz)), np.concatenate((in_rgb, out_rgb)), flags, inner, outer, roi
    )


def solve_outer(xyz, inside, target, inner, max_outer, tolerance, iterations=40, counter=None):
    """Outer voxel size that brings the adaptive point count closest to ``target`` for a fixed inner size.

    The count decreases (almost) monotonically with the outer size, so a log-space bisection is used and
    the closest evaluated size is returned. ``counter(mask, voxel)`` counts the occupied voxels of ``xyz[mask]``
    (default: count_voxels on the CPU; ia3r.gpu.VoxelCounter gives the same counts on the GPU).
    """
    if counter is None:
        counter = lambda mask, voxel: count_voxels(xyz[mask], voxel)  # noqa: E731
    n_in = counter(inside, inner)
    log = []

    def total(outer):
        n = n_in + counter(~inside, outer)
        log.append(dict(inner_voxel_m=inner, outer_voxel_m=outer, points=n))
        return n

    lo, hi = np.log(inner), np.log(max_outer)
    candidates = [(inner, total(inner)), (max_outer, total(max_outer))]
    if candidates[1][1] <= target <= candidates[0][1]:
        for _ in range(iterations):
            mid = (lo + hi) / 2
            n = total(float(np.exp(mid)))
            candidates.append((float(np.exp(mid)), n))
            if abs(n - target) / target < tolerance / 10:
                break
            lo, hi = (mid, hi) if n > target else (lo, mid)
    outer, n = min(candidates, key=lambda c: abs(c[1] - target))
    error = (n - target) / target
    return dict(
        inner_voxel_m=inner,
        outer_voxel_m=float(outer),
        points=int(n),
        points_inside=n_in,
        relative_error=float(error),
        feasible=bool(abs(error) <= tolerance),
        search=log,
    )


def choose_voxels(xyz, insides, target, candidates, max_outer, tolerance, counter=None):
    """Pick one inner size shared by all adaptive maps: the first candidate feasible for every map.

    Falls back to the candidate with the smallest worst-case budget error (reported as infeasible).
    """
    tried = []
    for inner in candidates:
        solutions = {
            name: solve_outer(xyz, inside, target, inner, max_outer, tolerance, counter=counter)
            for name, inside in insides.items()
        }
        tried.append(solutions)
        if all(s["feasible"] for s in solutions.values()):
            return inner, solutions, tried
    best = min(tried, key=lambda s: max(abs(v["relative_error"]) for v in s.values()))
    return next(iter(best.values()))["inner_voxel_m"], best, tried
