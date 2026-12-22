"""Headless figures: ROI preview and the uniform-vs-adaptive comparison (PLAN.md §5.4)."""

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from droid_fusion.geometry import plot_bounds  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from .roi import Box, Tube  # noqa: E402

LABELS = {
    "uniform": "A · uniform",
    "manual": "B · manual ROI",
    "path": "C · path ROI",
    "shifted_path": "D · shifted path ROI",
}
ROI_COLORS = {"manual": "#e4572e", "path": "#17bebb", "shifted_path": "#a06cd5", "evaluation": "#ffc914"}
AXES = {"top": (0, 1, "x (m)", "y (m)"), "side": (0, 2, "x (m)", "z (m)")}


def _save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _thin(xyz, rgb, limit=200_000):
    if len(xyz) <= limit:
        return xyz, rgb
    keep = np.linspace(0, len(xyz) - 1, limit, dtype=int)
    return xyz[keep], rgb[keep]


def _draw_roi(ax, roi, view, color, label):
    i, j, _, _ = AXES[view]
    if isinstance(roi, Box):
        lo, hi = roi.bounds[:3], roi.bounds[3:]
        ax.add_patch(Rectangle((lo[i], lo[j]), hi[i] - lo[i], hi[j] - lo[j], fill=False, lw=1.6, ec=color, label=label))
    elif isinstance(roi, Tube):
        line = roi.polyline
        ax.plot(line[:, i], line[:, j], color=color, lw=1.4, label=label)
        for center in line[:: max(1, len(line) // 12)]:
            ax.add_patch(plt.Circle((center[i], center[j]), roi.radius, fill=False, ec=color, lw=0.5, alpha=0.5))
        if len(line) > 1:
            ax.annotate(
                "", xy=line[-1, [i, j]], xytext=line[-2, [i, j]], arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4)
            )


def _cloud(ax, xyz, rgb, view, workspace):
    i, j, xlabel, ylabel = AXES[view]
    bounds = plot_bounds(workspace, xyz)
    xyz, rgb = _thin(xyz, rgb)
    order = np.argsort(xyz[:, 2] if view == "top" else -xyz[:, 1])
    ax.scatter(xyz[order, i], xyz[order, j], c=rgb[order] / 255, s=0.4, linewidths=0, rasterized=True)
    ax.set_xlim(bounds[:, i])
    ax.set_ylim(bounds[:, j])
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def roi_preview(path, xyz, rgb, workspace, rois, view=None, view_inside=None):
    """Fused cloud in fixed top/side views with candidate ROIs, plus a wrist frame with the ROI overlay."""
    columns = 3 if view is not None else 2
    fig, axes = plt.subplots(1, columns, figsize=(6 * columns, 5.6), layout="constrained")
    for ax, name in zip(axes[:2], ("top", "side"), strict=True):
        _cloud(ax, xyz, rgb, name, workspace)
        for key, roi in rois.items():
            if roi is not None and key != "evaluation":
                _draw_roi(ax, roi, name, ROI_COLORS[key], LABELS.get(key, key))
        ax.set_title(f"Fused fusion frames · {name} view (base frame)")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8)
    if view is not None:
        tint = view.rgb.astype(float)
        if view_inside is not None:
            tint[view_inside] = 0.45 * tint[view_inside] + 0.55 * np.array([228, 87, 46])
        axes[2].imshow(tint.astype(np.uint8))
        axes[2].set_title(f"Observation {view.observation} · manual ROI pixels tinted")
        axes[2].axis("off")
    _save(fig, path)


def comparison(path, maps, rois, example, workspace, depth_range):
    """Row 1: top views of each map with the evaluation ROI and approach path. Row 2: held-out RGB, observed
    depth and every map's reprojected depth on the same color scale with the ROI contour."""
    names = list(maps)
    fig, axes = plt.subplots(
        2, len(names) + 1, figsize=(4.4 * (len(names) + 1), 8.6), layout="constrained", squeeze=False
    )
    evaluation = rois.get("evaluation")
    for ax, name in zip(axes[0], names, strict=False):
        m = maps[name]
        _cloud(ax, m.xyz, m.rgb, "top", workspace)
        if evaluation is not None:
            _draw_roi(ax, evaluation, "top", ROI_COLORS["evaluation"], "evaluation ROI")
        if rois.get("path") is not None:
            _draw_roi(ax, rois["path"], "top", ROI_COLORS["path"], "approach path")
        voxels = (
            f"{m.inner_voxel_m * 1000:.1f}/{m.outer_voxel_m * 1000:.1f} mm"
            if m.roi
            else f"{m.inner_voxel_m * 1000:.1f} mm"
        )
        ax.set_title(f"{LABELS.get(name, name)}\n{len(m):,} pts · {voxels}", fontsize=10)
    if axes[0, 0].get_legend_handles_labels()[0]:
        axes[0, 0].legend(loc="upper right", fontsize=7)
    view = example["view"]
    axes[0, -1].imshow(view.rgb)
    axes[0, -1].contour(example["in_roi"], levels=[0.5], colors=ROI_COLORS["evaluation"], linewidths=1)
    axes[0, -1].set_title(f"Held-out RGB · observation {view.observation}")
    lo, hi = depth_range
    cmap = plt.get_cmap("turbo").with_extremes(bad="#21242a")
    shown = [("Observed depth", np.where(example["observed"], view.depth, np.nan))]
    shown += [(f"{LABELS.get(n, n)} reprojection", example["predicted"][n]) for n in names]
    for ax, (title, depth) in zip(axes[1], shown, strict=False):
        image = ax.imshow(depth, cmap=cmap, vmin=lo, vmax=hi)
        ax.contour(example["in_roi"], levels=[0.5], colors=ROI_COLORS["evaluation"], linewidths=1)
        ax.set_title(title, fontsize=10)
    for ax in (axes[0, -1], *axes[1]):
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes[1, :], label="axial depth (m)", fraction=0.02, pad=0.01)
    _save(fig, path)
