"""Held-out wrist reprojection metrics inside and outside a fixed evaluation ROI (PLAN.md §5.3)."""

import numpy as np
from droid_fusion.evaluate import summarize_errors, zbuffer

from .frames import observed_mask


def _prefixed(prefix, errors):
    return {f"{prefix}_{key}": value for key, value in summarize_errors(errors).items()}


def _ratio(a, b):
    return a / b if b else None


def evaluate(maps, views, evaluation_roi, workspace, rows, splat_px, min_pixels):
    """Compare every map on the same held-out views, masks, z-buffer rule and ROI pixels.

    ``evaluation_roi=None`` evaluates the whole masked workspace (the 11/30 baseline protocol).
    Returns per-method summaries, per-frame rows, and rasters of the first view for figures.
    """
    names = list(maps)
    pools = {name: dict(roi=[], common=[]) for name in names}
    totals = {name: dict(roi=0, roi_hit=0, roi_far=0, outside=0, outside_hit=0, common=0, accepted=0) for name in names}
    per_frame, example = [], None
    for view in views:
        observed, samples = observed_mask(view, workspace, rows)
        in_roi = observed.copy()
        if evaluation_roi is not None:
            in_roi[samples.pixels] = evaluation_roi.contains(samples.xyz)
        outside = observed & ~in_roi
        predicted = {name: zbuffer(maps[name].xyz, view.pose, view.k, view.shape, splat_px) for name in names}
        hit = {name: np.isfinite(p) & (p > 0) for name, p in predicted.items()}
        common = in_roi & np.logical_and.reduce([hit[name] for name in names])
        error = {name: np.abs(predicted[name] - view.depth) for name in names}
        for name in names:
            roi_hit = in_roi & hit[name]
            # Large positive residuals flag potential background bleed through a foreground surface.
            roi_far = roi_hit & (predicted[name] > view.depth + 0.03)
            accepted = int(roi_hit.sum()) >= min_pixels
            roi_errors = error[name][roi_hit] if accepted else np.empty(0)
            common_errors = error[name][common] if int(common.sum()) >= min_pixels else np.empty(0)
            pools[name]["roi"].append(roi_errors)
            pools[name]["common"].append(common_errors)
            counts = dict(
                roi=int(in_roi.sum()),
                roi_hit=int(roi_hit.sum()),
                roi_far=int(roi_far.sum()),
                outside=int(outside.sum()),
                outside_hit=int((outside & hit[name]).sum()),
                common=int(common.sum()),
                accepted=int(accepted),
            )
            for key, value in counts.items():
                totals[name][key] += value
            per_frame.append(
                dict(
                    method=name,
                    frame=view.observation,
                    roi_pixels=counts["roi"],
                    roi_covered=counts["roi_hit"],
                    roi_coverage=_ratio(counts["roi_hit"], counts["roi"]),
                    roi_far_pixels=counts["roi_far"],
                    roi_far_fraction=_ratio(counts["roi_far"], counts["roi"]),
                    outside_pixels=counts["outside"],
                    outside_covered=counts["outside_hit"],
                    outside_coverage=_ratio(counts["outside_hit"], counts["outside"]),
                    common_pixels=counts["common"],
                    accepted=accepted,
                    **_prefixed("roi", roi_errors),
                    **_prefixed("common", common_errors),
                )
            )
        if example is None:
            example = dict(view=view, observed=observed, in_roi=in_roi, predicted=predicted)
    summary = {}
    for name in names:
        t = totals[name]
        roi_errors = np.concatenate(pools[name]["roi"])
        common_errors = np.concatenate(pools[name]["common"])
        summary[name] = dict(
            roi_pixels=t["roi"],
            roi_covered=t["roi_hit"],
            roi_coverage=_ratio(t["roi_hit"], t["roi"]),
            roi_far_pixels=t["roi_far"],
            roi_far_fraction=_ratio(t["roi_far"], t["roi"]),
            outside_pixels=t["outside"],
            outside_covered=t["outside_hit"],
            outside_coverage=_ratio(t["outside_hit"], t["outside"]),
            common_pixels=t["common"],
            accepted_frames=t["accepted"],
            frames=len(views),
            roi_error_pixels=len(roi_errors),
            **_prefixed("roi", roi_errors),
            **_prefixed("common", common_errors),
        )
    return summary, per_frame, example
