"""Render two fixed CLVR hold-out views from the saved, uncapped A and B maps."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from droid_fusion.evaluate import zbuffer  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

from ia3r.frames import FrameRun, observed_mask  # noqa: E402
from ia3r.roi import Box  # noqa: E402


def load_xyz(path):
    dtype = [(axis, "<f4") for axis in "xyz"] + [(key, "u1") for key in ("red", "green", "blue", "roi")]
    with path.open("rb") as stream:
        for line in stream:
            if line.strip() == b"end_header":
                cloud = np.fromfile(stream, dtype=dtype)
                return np.column_stack([cloud[axis] for axis in "xyz"])
    raise ValueError(f"Missing PLY header terminator in {path}")


def draw(compare, output):
    config = yaml.safe_load((compare / "config.resolved.yaml").read_text())
    run = FrameRun(config["frames_run"])
    masks, ev = config["masks"], config["evaluation"]
    box = Box(config["roi"]["manual_box_m"])
    maps = [load_xyz(compare / "clouds" / f"{name}.ply") for name in ("uniform", "manual")]
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    fig, axes = plt.subplots(2, 4, figsize=(8.5, 4.55), layout="constrained")
    cmap = plt.get_cmap("turbo").with_extremes(bad="#e5e6e8")
    for row, observation in enumerate((48, 108)):
        if observation not in run.held_out:
            raise ValueError(f"Observation {observation} is missing from CLVR hold-out views")
        view = run.view(observation).subsample(ev["pixel_stride"])
        observed, samples = observed_mask(view, masks["workspace_m"], masks["mask_rows"])
        roi = np.zeros(view.shape, dtype=bool)
        roi[samples.pixels] = box.contains(samples.xyz)
        vs, us = np.nonzero(roi)
        pad = 16
        region = (slice(max(vs.min() - pad, 0), vs.max() + pad), slice(max(us.min() - pad, 0), us.max() + pad))
        lo, hi = np.quantile(view.depth[roi], [0.02, 0.98]) + [-0.04, 0.08]
        tinted = view.rgb.astype(float) / 255
        tinted[roi] = 0.45 * tinted[roi] + 0.55 * np.array([1, 0.75, 0])
        axes[row, 0].imshow(tinted[region])
        axes[row, 0].set_ylabel(f"CLVR {observation}번", fontsize=9)
        panels = [np.where(observed, view.depth, np.nan)]
        panels.extend(zbuffer(xyz, view.pose, view.k, view.shape, ev["splat_px"]) for xyz in maps)
        for col, depth in enumerate(panels, 1):
            depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
            image = axes[row, col].imshow(depth[region], cmap=cmap, vmin=lo, vmax=hi)
            axes[row, col].contour(roi[region], [0.5], colors="#18232c", linewidths=0.4)
        colorbar = fig.colorbar(image, ax=list(axes[row, 1:]), fraction=0.025, pad=0.018, label="m")
        colorbar.ax.tick_params(labelsize=8)
    titles = ("RGB · 노랑은 평가 ROI", "관측 depth", "A 균일 재투영", "B 수동 ROI 재투영")
    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title, fontsize=10)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    fig.savefig(output, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compare", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.compare, args.output)
