"""Headless metric previews and fixed robot-base views."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import cv2
import numpy as np

from .geometry import apply, plot_bounds, pose_error


def _save(fig, path):
    fig.savefig(path, dpi=145, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def rgb_depth(path, frames, lo, hi):
    sampled = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int))]
    fig, axes = plt.subplots(4, len(sampled), figsize=(2.9 * len(sampled), 7.4), squeeze=False, layout="constrained")
    cmap = plt.get_cmap("turbo").with_extremes(bad="#21242a")
    for col, frame in enumerate(sampled):
        axes[0, col].imshow(frame.rgb)
        axes[0, col].set_title(f"Frame {frame.observation}")
        depth = axes[1, col].imshow(frame.depth, cmap=cmap, vmin=lo, vmax=hi)
        masked = np.where(frame.roi_mask[:, :, None], frame.rgb, np.asarray([35, 39, 49], dtype=np.uint8))
        axes[2, col].imshow(frame.valid, cmap="gray", vmin=0, vmax=1)
        axes[3, col].imshow(masked)
    for row, label in enumerate(("Wrist RGB", "Axial depth", "Stereo valid", "Tabletop ROI")):
        for col, ax in enumerate(axes[row]):
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label)
    fig.colorbar(depth, ax=axes[1, :], label="m", fraction=0.02, pad=0.015)
    _save(fig, path)


def stereo_preview(path, pair, calibration, frame):
    left, right = np.hsplit(pair, 2)
    views = (left, right)
    if calibration.maps is not None:
        views += tuple(cv2.remap(eye, *mapping, cv2.INTER_LINEAR)
                       for eye, mapping in zip(views, calibration.maps, strict=True))
    fig, axes = plt.subplots(len(views)//2, 2, figsize=(10, 3.2*len(views)//2),
                             squeeze=False, layout="constrained")
    for index, (ax, eye) in enumerate(zip(axes.flat, views, strict=True)):
        state = "Input" if index < 2 else "Rectified"
        side = "left" if index % 2 == 0 else "right"
        ax.imshow(cv2.cvtColor(eye, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{state} {side}")
        ax.axis("off")
    fig.suptitle(f"Wrist stereo · observation {frame}")
    _save(fig, path)


def trajectory(path, frames, diagnostics):
    fig = plt.figure(figsize=(11.5, 6.3), layout="constrained")
    grid = fig.add_gridspec(3, 2, width_ratios=(1.25, 1))
    ax = fig.add_subplot(grid[:, 0], projection="3d")
    xyz = np.asarray([v.pose[:3, 3] for v in frames])
    ax.plot(*xyz.T, color="#096b82")
    ax.scatter([0], [0], [0], marker="^", color="black", label="Robot base")
    for i in np.linspace(0, len(frames) - 1, min(7, len(frames)), dtype=int):
        t = frames[i].pose
        corners = apply(t, np.array([[0,0,0], [-.035,-.02,.065], [.035,-.02,.065],
                                     [.035,.02,.065], [-.035,.02,.065], [-.035,-.02,.065]]))
        ax.plot(*corners[1:].T, color="#12699e", lw=0.8)
        for j in range(1, 5):
            ax.plot(*corners[[0, j]].T, color="#12699e", lw=0.7)
        for j, color in enumerate(("red", "green", "blue")):
            ax.quiver(*t[:3, 3], *t[:3, j], length=.03, color=color, linewidth=.85)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)", title="Left optical frusta")
    ax.legend(loc="upper left")
    ax = fig.add_subplot(grid[0, 1])
    indices = [r["frame"] for r in diagnostics]
    observations = [f.observation for f in frames]
    for i, label in enumerate("XYZ"):
        ax.plot(observations, xyz[:, i], label=label)
    ax.set(ylabel="Position (m)", title="Selected left optical poses")
    ax.legend(ncols=3)
    ax = fig.add_subplot(grid[1, 1])
    poses = np.asarray([f.pose for f in frames])
    _, angles = pose_error(np.broadcast_to(poses[0], poses.shape), poses)
    ax.plot(observations, angles, color="#096b82")
    ax.set(xlabel="Selected observation index", ylabel="Rotation from first (deg)")
    ax = fig.add_subplot(grid[2, 1])
    ax.semilogy(indices, np.maximum(1e-9, [r["fk_ee_mm"] for r in diagnostics]), label="EE translation (mm)")
    ax.semilogy(indices, np.maximum(1e-9, [r["fk_ee_deg"] for r in diagnostics]), label="EE rotation (deg)")
    ax.set(xlabel="Native observation index", title="FK vs recorded Cartesian state")
    ax.legend()
    _save(fig, path)


def cloud_panels(path, clouds, bounds, *, frame_colors=False, title=None):
    bounds = plot_bounds(bounds, np.concatenate([cloud.xyz for cloud in clouds.values()]))
    fig = plt.figure(figsize=(4.0 * len(clouds), 4.3), layout="constrained")
    if title:
        fig.suptitle(title)
    for i, (label, cloud) in enumerate(clouds.items()):
        ax = fig.add_subplot(1, len(clouds), i + 1, projection="3d")
        idx = np.linspace(0, len(cloud.xyz) - 1, min(30000, len(cloud.xyz)), dtype=int)
        colors = cloud.frame_rgb if frame_colors else cloud.rgb
        ax.scatter(*cloud.xyz[idx].T, c=colors[idx] / 255, s=1.0, depthshade=False, linewidths=0, rasterized=True)
        label_z = "Z (m)" if i == len(clouds) - 1 else ""
        ax.set(xlim=bounds[:,0], ylim=bounds[:,1], zlim=bounds[:,2], xlabel="X (m)", ylabel="Y (m)",
               zlabel=label_z, title=f"{label}\n{len(cloud.xyz):,} points")
        ax.set_box_aspect(bounds[1] - bounds[0])
        ax.view_init(elev=58, azim=-60)
        ax.zaxis.set_major_locator(MaxNLocator(3))
    _save(fig, path)


def evaluation(path, rows, coverage):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.55), layout="constrained")
    for method in dict.fromkeys(entry["method"] for entry in rows):
        selected = [v for v in rows if v["method"] == method]
        x = [v["frame"] for v in selected]
        style = "x--" if method == "recorded_pose" else "o-"
        axes[0].plot(x, [v["mae_mm"] for v in selected], style, label=method)
        axes[1].plot(x, [v["overlap_fraction"] for v in selected], style, label=method)
    for method in dict.fromkeys(entry["method"] for entry in coverage):
        selected = [v for v in coverage if v["method"] == method]
        style = "--" if method == "recorded_pose" else "-"
        axes[2].plot([v["fusion_frames"] for v in selected], [v["occupied_voxels"] for v in selected], style, label=method)
    axes[0].set(xlabel="Held-out observation", ylabel="Mean absolute depth error (mm)")
    axes[1].set(xlabel="Held-out observation", ylabel="Overlap / observed ROI pixels", ylim=(0, 1))
    axes[2].set(xlabel="Fusion frames", ylabel="Occupied voxels")
    axes[0].legend()
    _save(fig, path)
