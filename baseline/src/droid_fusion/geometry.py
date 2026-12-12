"""Metric geometry. T_A_B maps column vectors from frame B into frame A."""

import numpy as np
from scipy.spatial.transform import Rotation


def transform(rotation, translation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = translation
    return result


def pose6(pose):
    pose = np.asarray(pose)
    result = np.broadcast_to(np.eye(4), (*pose.shape[:-1], 4, 4)).copy()
    result[..., :3, :3] = Rotation.from_euler("xyz", pose[..., 3:]).as_matrix()
    result[..., :3, 3] = pose[..., :3]
    return validate_transform(result)


def validate_transform(matrix, max_translation_m=5):
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected finite 4x4 transform(s)")
    rot = matrix[..., :3, :3]
    if (not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1e-7)
        or not np.allclose(np.linalg.det(rot), 1, atol=1e-7)
        or np.any(np.linalg.norm(matrix[..., :3, 3], axis=-1) > max_translation_m)):
        raise ValueError("Invalid SE(3) transform or implausible metric translation")
    return matrix


def inverse(matrix):
    transpose = matrix[:3, :3].T
    return transform(transpose, -transpose @ matrix[:3, 3])


def apply(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def pose_error(a, b):
    translation = np.linalg.norm(a[..., :3, 3] - b[..., :3, 3], axis=-1)
    delta = a[..., :3, :3].swapaxes(-1, -2) @ b[..., :3, :3]
    return translation, np.rad2deg(Rotation.from_matrix(delta).magnitude())


def resize_intrinsics(k, old_size, new_size, crop_xy=(0, 0)):
    sx, sy = np.asarray(new_size) / old_size
    x, y = crop_xy
    return np.array([[sx, 0, sx * (0.5 - x) - 0.5],
                     [0, sy, sy * (0.5 - y) - 0.5],
                     [0, 0, 1]]) @ k


def unproject(depth_m, k, mask=None, stride=1):
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid[::stride, ::stride])
    v, u = v * stride, u * stride
    rays = np.column_stack((u, v, np.ones_like(u))) @ np.linalg.inv(k).T
    return rays * depth_m[v, u, None], (v, u)


def project(points, k):
    points = np.asarray(points)
    keep = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
    uvw = points[keep] @ k.T
    return uvw[:, :2] / uvw[:, 2, None], points[keep, 2], keep


def workspace_sphere(roi):
    """Return (center, radius) for a spherical workspace {center_m: [x, y, z], radius_m: r}, else None."""
    if not isinstance(roi, dict):
        return None
    if set(roi) != {"center_m", "radius_m"}:
        raise ValueError("A spherical workspace needs exactly center_m [x, y, z] and radius_m")
    center = np.asarray(roi["center_m"], dtype=float)
    radius = float(roi["radius_m"])
    if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Spherical workspace needs a finite 3D center_m and a positive radius_m")
    return center, radius


def workspace_bounds(roi):
    """Axis-aligned bounds of the workspace: null box bounds become unbounded axes; a sphere gives its AABB."""
    sphere = workspace_sphere(roi)
    if sphere is not None:
        center, radius = sphere
        return np.stack((center - radius, center + radius))
    values = np.asarray(roi, dtype=object)
    if values.shape != (6,):
        raise ValueError("Workspace must provide six bounds [xmin, ymin, zmin, xmax, ymax, zmax]")
    given = np.array([value is not None for value in values])
    bounds = values.astype(float)
    if not np.isfinite(bounds[given]).all():
        raise ValueError("Workspace bounds must be finite numbers or null")
    bounds[:3] = np.where(given[:3], bounds[:3], -np.inf)
    bounds[3:] = np.where(given[3:], bounds[3:], np.inf)
    bounds = bounds.reshape(2, 3)
    if np.any(bounds[0] >= bounds[1]):
        raise ValueError("Workspace min bounds must be below max bounds")
    return bounds


def in_bounds(points, roi):
    sphere = workspace_sphere(roi)
    if sphere is not None:
        center, radius = sphere
        points = np.asarray(points)
        return np.isfinite(points).all(axis=1) & (np.square(points - center).sum(axis=1) <= radius * radius)
    roi = np.asarray(roi).reshape(2, 3)
    if roi.dtype == object:
        roi = workspace_bounds(roi.ravel())
        return (np.isfinite(points) & (points >= roi[0]) & (points <= roi[1])).all(axis=1)
    return ((points >= roi[0]) & (points <= roi[1])).all(axis=1)


def plot_bounds(roi, xyz):
    """Fill open workspace bounds with observed extents for display only."""
    bounds = workspace_bounds(roi)
    if np.isfinite(bounds).all():
        return bounds
    if len(xyz):
        extents = np.stack((xyz.min(axis=0) - .01, xyz.max(axis=0) + .01))
    else:
        extents = np.stack((np.where(np.isfinite(bounds[1]), bounds[1] - .01, -.01),
                            np.where(np.isfinite(bounds[0]), bounds[0] + .01, .01)))
    return np.where(np.isfinite(bounds), bounds, extents)
