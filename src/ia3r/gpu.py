"""CUDA versions of the simulation's hot loops (torch). Each follows its CPU counterpart operation by operation:

- ``swept_clearance``  ia3r.decisions.GripperBody.swept_clearance, for many poses at once (float64)
- ``closing``          ia3r.decisions.closing_check, for many poses at once (float64)
- ``VoxelCounter``     ia3r.sampling.count_voxels for the budget search (float64 cell index, exact integers)
- ``see_through``      ia3r.frames.see_through (float32, as on the CPU)

The CPU stays the reference. tests/test_gpu.py checks every kernel against it; results agree up to floating-point
rounding (a few ulp in a distance, never a different verdict in the tests). Stereo matching stays on the CPU: a
CUDA matcher would compute different depth.
"""

from contextlib import contextmanager

import numpy as np

try:
    import torch
except ImportError:  # the gpu dependency group is optional
    torch = None

DEVICE = "cuda"
_slots = None


def available():
    return torch is not None and torch.cuda.is_available()


def share(slots):
    """Process-pool initializer: worker processes take turns on the GPU through the shared semaphore ``slots``."""
    global _slots
    _slots = slots


@contextmanager
def slot():
    """Hold one of the shared GPU slots (if any) and return the cached memory to the device afterwards, so that
    several worker processes fit on one card."""
    if _slots is not None:
        _slots.acquire()
    try:
        yield
    finally:
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if _slots is not None:
            _slots.release()


def _t(array, dtype):
    return torch.as_tensor(np.ascontiguousarray(array), device=DEVICE).to(dtype)


def _local(poses, xyz):
    """(P, N, 3) tool-frame coordinates of base-frame points ``xyz`` (N, 3) at each pose (P, 4, 4)."""
    return torch.einsum("pnj,pji->pni", xyz[None] - poses[:, None, :3, 3], poses[:, :3, :3])


def _chunk(n_points, per_chunk=8e6):
    return max(1, int(per_chunk // max(n_points, 1)))


def _box_sdf(local, lo, hi):
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    q = (local - centre).abs() - half
    return q.clamp(min=0).norm(dim=-1) + q.max(dim=-1).values.clamp(max=0)


def swept_clearance(parts, poses, xyz, travel, cap):
    """Per pose: GripperBody(parts).swept_clearance(pose, xyz, travel, cap)."""
    lo = torch.as_tensor(np.array([p[0] for p in parts.values()]), dtype=torch.float64, device=DEVICE)
    hi = torch.as_tensor(np.array([p[1] for p in parts.values()]), dtype=torch.float64, device=DEVICE)
    out = np.full(len(poses), float(cap))
    if not len(xyz) or not len(poses):
        return out
    points = _t(xyz, torch.float64)
    poses_t = _t(poses, torch.float64)
    sweep = torch.tensor([0.0, 0.0, travel], dtype=torch.float64, device=DEVICE)
    near_lo = lo.min(0).values - torch.tensor([cap, cap, travel + cap], dtype=torch.float64, device=DEVICE)
    near_hi = hi.max(0).values + cap
    step = _chunk(len(xyz))
    for start in range(0, len(poses), step):
        local = _local(poses_t[start:start + step], points)
        pose, point = torch.nonzero(((local > near_lo) & (local < near_hi)).all(dim=-1), as_tuple=True)
        if not len(pose):
            continue
        near = local[pose, point]
        del local
        d = torch.full((len(near),), float("inf"), dtype=torch.float64, device=DEVICE)
        for b in range(len(lo)):
            d = torch.minimum(d, _box_sdf(near, lo[b] - sweep, hi[b]))
        best = torch.full((min(step, len(poses) - start),), float(cap), dtype=torch.float64, device=DEVICE)
        best.scatter_reduce_(0, pose, d, reduce="amin")
        out[start:start + len(best)] = best.clamp(max=cap).cpu().numpy()
    return out


def closing(poses, xyz, region_lo, region_hi, pad_lo, pad_hi, gap, tolerance, label=None):
    """Per pose, as ia3r.decisions.closing_check. Returns a dict of arrays: ``points`` (region point count),
    ``on_pads`` (pads meet the outermost points on both sides), ``on_pads_zone`` (the same with ``zone=True``),
    ``single`` (one cluster along the closing axis) and, for the diagnosis, ``y_min``/``y_max`` (outermost region
    points), ``pad_min``/``pad_max`` (outermost points in the pads' x–z extent; ±inf if none) and ``widest``
    (largest empty gap along y). With a boolean ``label`` per point, also ``labelled``: every region point is
    labelled (and there is at least one)."""
    n = len(poses)
    out = dict(points=np.zeros(n, dtype=np.int64), on_pads=np.zeros(n, dtype=bool), single=np.zeros(n, dtype=bool),
               on_pads_zone=np.zeros(n, dtype=bool),
               y_min=np.full(n, np.nan), y_max=np.full(n, np.nan), pad_min=np.full(n, np.inf),
               pad_max=np.full(n, -np.inf), widest=np.zeros(n))
    if label is not None:
        out["labelled"] = np.zeros(n, dtype=bool)
    if not len(xyz) or not n:
        return out
    f64 = torch.float64
    points, poses_t = _t(xyz, f64), _t(poses, f64)
    region_lo, region_hi = _t(region_lo, f64), _t(region_hi, f64)
    pad_z = (float(pad_lo[2]), float(pad_hi[2]))
    pad_lo, pad_hi = _t(np.asarray(pad_lo)[[0, 2]], f64), _t(np.asarray(pad_hi)[[0, 2]], f64)
    mark = None if label is None else _t(np.asarray(label, dtype=bool), torch.bool)
    step = _chunk(len(xyz))
    for start in range(0, n, step):
        m = min(step, n - start)
        local = _local(poses_t[start:start + m], points)
        pose, point = torch.nonzero(((local >= region_lo) & (local <= region_hi)).all(dim=-1), as_tuple=True)
        if not len(pose):
            continue
        inside = local[pose, point]
        del local
        y, xz = inside[:, 1], inside[:, [0, 2]]
        k = torch.zeros(m, dtype=torch.int64, device=DEVICE).index_add_(0, pose, torch.ones_like(pose))
        inf = torch.full((m,), float("inf"), dtype=f64, device=DEVICE)
        y_min = inf.clone().scatter_reduce_(0, pose, y, reduce="amin")
        y_max = (-inf).scatter_reduce_(0, pose, y, reduce="amax")
        pad = ((xz >= pad_lo) & (xz <= pad_hi)).all(dim=-1)
        p_min = inf.clone().scatter_reduce_(0, pose[pad], y[pad], reduce="amin")
        p_max = (-inf).scatter_reduce_(0, pose[pad], y[pad], reduce="amax")
        meets = (p_min <= y_min + tolerance) & (p_max >= y_max - tolerance)  # inf/−inf when no pad point
        level = (inside[:, 2] >= pad_z[0]) & (inside[:, 2] <= pad_z[1])
        z_min = inf.clone().scatter_reduce_(0, pose[level], y[level], reduce="amin")
        z_max = (-inf).scatter_reduce_(0, pose[level], y[level], reduce="amax")
        meets_zone = (p_min <= z_min + tolerance) & (p_max >= z_max - tolerance)
        order = torch.sort(y, stable=True).indices
        order = order[torch.sort(pose[order], stable=True).indices]
        ys, ps = y[order], pose[order]
        same = ps[1:] == ps[:-1]
        widest = torch.zeros(m, dtype=f64, device=DEVICE).scatter_reduce_(0, ps[1:][same], (ys[1:] - ys[:-1])[same],
                                                                            reduce="amax")
        has = k > 0
        window = slice(start, start + m)
        out["points"][window] = k.cpu().numpy()
        out["on_pads"][window] = (has & meets).cpu().numpy()
        out["on_pads_zone"][window] = (has & meets_zone).cpu().numpy()
        out["single"][window] = (has & ((k < 2) | (widest <= gap))).cpu().numpy()
        out["y_min"][window] = torch.where(has, y_min, torch.nan).cpu().numpy()
        out["y_max"][window] = torch.where(has, y_max, torch.nan).cpu().numpy()
        out["pad_min"][window] = p_min.cpu().numpy()
        out["pad_max"][window] = p_max.cpu().numpy()
        out["widest"][window] = widest.cpu().numpy()
        if mark is not None:
            off = torch.zeros(m, dtype=torch.int64, device=DEVICE).index_add_(0, pose, (~mark[point]).long())
            out["labelled"][window] = (has & (off == 0)).cpu().numpy()
    return out


class VoxelCounter:
    """Occupied voxels of a point subset on the base-origin grid (ia3r.sampling.count_voxels), with the points kept
    on the GPU for the many counts of the budget search."""

    def __init__(self, xyz):
        self.xyz = _t(np.asarray(xyz, dtype=float), torch.float64)

    def __call__(self, mask, voxel):
        xyz = self.xyz if mask is None else self.xyz[_t(mask, torch.bool)]
        if not len(xyz):
            return 0
        cells = torch.floor(xyz / voxel).to(torch.int64)
        cells -= cells.min(dim=0).values
        span = cells.max(dim=0).values + 1
        if float(np.prod(span.cpu().numpy().astype(float))) >= 2 ** 62:
            raise ValueError("Voxel grid too large to index; check the workspace bounds")
        keys = (cells[:, 0] * span[1] + cells[:, 1]) * span[2] + cells[:, 2]
        return int(torch.unique(keys).numel())


def see_through(xyz, source, views, rows, margin, min_views, gap):
    """ia3r.frames.see_through on the GPU, in float32 like the CPU version."""
    from .frames import row_mask

    f32 = torch.float32
    points = _t(np.asarray(xyz, dtype=np.float32), f32)
    source_t = _t(np.asarray(source), torch.int64)
    contradicted = torch.zeros(len(points), dtype=torch.int64, device=DEVICE)
    supported = torch.zeros(len(points), dtype=torch.int64, device=DEVICE)
    for view in views:
        rotation = _t(view.pose[:3, :3].astype(np.float32), f32)
        origin = _t(view.pose[:3, 3].astype(np.float32), f32)
        k = _t(view.k.T.astype(np.float32), f32)
        voters = torch.nonzero((source_t - view.observation).abs() >= gap, as_tuple=True)[0]
        camera = _matmul3(points[voters] - origin, rotation)
        z = camera[:, 2]
        front = z > 1e-3
        voters, camera, z = voters[front], camera[front], z[front]
        uv = _matmul3(camera, k)
        u, v = torch.round(uv[:, 0] / z).long(), torch.round(uv[:, 1] / z).long()
        height, width = view.shape
        rows_ok = _t(row_mask(height, rows), torch.bool)
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        inside &= rows_ok[v.clamp(0, height - 1)]
        voters, z, u, v = voters[inside], z[inside], u[inside], v[inside]
        depth = _t(np.where(view.valid, view.depth, np.nan).astype(np.float32), f32)
        observed = depth[v, u]
        known = torch.isfinite(observed)
        contradicted += torch.bincount(voters[known & (observed > z + margin)], minlength=len(points))
        supported += torch.bincount(voters[known & ((observed - z).abs() <= margin)], minlength=len(points))
    keep = ~((contradicted >= min_views) & (contradicted > supported))
    return (keep.cpu().numpy(), contradicted.to(torch.int16).cpu().numpy(),
            supported.to(torch.int16).cpu().numpy())


def _matmul3(a, b):
    """(N, 3) @ (3, 3) as explicit float32 multiply-adds (no TF32, no library-dependent blocking)."""
    return a[:, 0:1] * b[0] + a[:, 1:2] * b[1] + a[:, 2:3] * b[2]


def pose_boxes_contains(boxes, xyz):
    """ia3r.roi.PoseBoxes.contains (float64): points inside the box [lo, hi] at any of its poses."""
    points = _t(np.asarray(xyz, dtype=float), torch.float64)
    lo, hi = _t(boxes.lo, torch.float64), _t(boxes.hi, torch.float64)
    inside = torch.zeros(len(points), dtype=torch.bool, device=DEVICE)
    for pose in _t(boxes.poses, torch.float64):
        local = _matmul3(points - pose[:3, 3], pose[:3, :3])
        inside |= ((local >= lo) & (local <= hi)).all(dim=-1)
    return inside.cpu().numpy()
