"""Held-out axial depth and symmetric unsquared point-set agreement."""

import numpy as np
from scipy.spatial import cKDTree

from .geometry import apply, inverse, project


def held_out_split(indices, every=5):
    if every < 2:
        raise ValueError("Hold-out interval must be at least two")
    return ([v for i, v in enumerate(indices, 1) if i % every],
            [v for i, v in enumerate(indices, 1) if not i % every])


def zbuffer(points, pose, k, shape, splat=0):
    uv, axial, _ = project(apply(inverse(pose), points), k)
    h, w = shape
    raster = np.full(h * w, np.inf)
    bounded = ((uv[:, 0] >= -splat - 1) & (uv[:, 0] <= w + splat)
               & (uv[:, 1] >= -splat - 1) & (uv[:, 1] <= h + splat))
    pixel = np.rint(uv[bounded]).astype(int)
    axial = axial[bounded]
    for dv in range(-splat, splat + 1):
        for du in range(-splat, splat + 1):
            u, v = pixel[:, 0] + du, pixel[:, 1] + dv
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            np.minimum.at(raster, v[inside] * w + u[inside], axial[inside])
    raster[~np.isfinite(raster)] = np.nan
    return raster.reshape(shape)


def summarize_errors(errors_m):
    values = np.asarray(errors_m) * 1000
    if not len(values):
        return dict(mae_mm=None, median_ae_mm=None, rmse_mm=None, within_10mm=None, within_20mm=None)
    return dict(mae_mm=float(values.mean()), median_ae_mm=float(np.median(values)),
                rmse_mm=float(np.sqrt(np.mean(values**2))),
                within_10mm=float(np.mean(values <= 10)), within_20mm=float(np.mean(values <= 20)))


def depth_agreement(observed, predicted, minimum):
    valid = np.isfinite(observed) & (observed > 0)
    overlap = valid & np.isfinite(predicted) & (predicted > 0)
    count = int(overlap.sum())
    errors = np.abs(predicted[overlap] - observed[overlap]) if count >= minimum else np.empty(0)
    num_valid = int(valid.sum())
    return dict(observed_pixels=num_valid, overlap_pixels=count, accepted=count >= minimum,
                overlap_fraction=count / num_valid if num_valid else None,
                **summarize_errors(errors)), errors


def visible_gate(points, view, tolerance_m):
    """Retain points inside the image with observed static depth near that axial distance."""
    depth, pose, k = view
    uv, axial, positive = project(apply(inverse(pose), points), k)
    h, w = depth.shape
    bounded = ((uv[:, 0] >= -0.5) & (uv[:, 0] < w - 0.5)
               & (uv[:, 1] >= -0.5) & (uv[:, 1] < h - 0.5))
    u, v = np.rint(uv[bounded]).astype(int).T
    sampled = depth[v, u]
    keep = np.zeros(len(points), bool)
    keep[np.flatnonzero(positive)[bounded]] = np.isfinite(sampled) & (abs(sampled - axial[bounded]) <= tolerance_m)
    return keep


def point_agreement(a, b, minimum=1):
    result = dict(points_a=len(a), points_b=len(b), accepted=min(len(a), len(b)) >= minimum,
                  a_to_b_mean_mm=None, a_to_b_median_mm=None, b_to_a_mean_mm=None, b_to_a_median_mm=None,
                  chamfer_unsquared_mm=None, **{f"{metric}_{t}mm": None
                                                for metric in ("precision", "recall", "f1") for t in (10, 20)})
    if not result["accepted"]:
        return result
    ab = cKDTree(b).query(a)[0] * 1000
    ba = cKDTree(a).query(b)[0] * 1000
    result.update(a_to_b_mean_mm=float(ab.mean()), a_to_b_median_mm=float(np.median(ab)),
                  b_to_a_mean_mm=float(ba.mean()), b_to_a_median_mm=float(np.median(ba)),
                  chamfer_unsquared_mm=float((ab.mean() + ba.mean()) / 2))
    for t in (10, 20):
        p, r = np.mean(ab <= t), np.mean(ba <= t)
        result.update({f"precision_{t}mm": float(p), f"recall_{t}mm": float(r),
                       f"f1_{t}mm": float(2*p*r/(p+r)) if p+r else 0.0})
    return result
