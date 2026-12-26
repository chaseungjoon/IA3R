"""Ideal vs stereo depth for one simulated wrist view (the last observation, at the nominal pregrasp).

ideal  = the renderer's own depth buffer (exact surfaces, limited only by pixel size)
stereo = the rendered left/right pair through the DROID SGBM settings (configs/baseline_scenario_a.yaml)

    uv run python docs/meeting/1215/depth_fig.py docs/meeting/1215/depth.png --scene 4
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

EN = False


def tr(ko, en):
    return en if EN else ko


ROOT = Path(__file__).resolve().parents[3]


def render(index):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    import simulate_scenario_a as S
    from droid_fusion.depth import OpenCVStereo, StereoCalibration

    import ia3r.sim as sim

    cfg = yaml.safe_load(Path("configs/scenario_a_sim.yaml").read_text())
    baseline = yaml.safe_load(Path(cfg["baseline_config"]).read_text())
    tcp = yaml.safe_load(Path(cfg["labels"]).read_text())["settings"]["tcp_offset_m"]
    g = cfg["grasp"]
    # same random stream as S.simulate up to the observation poses
    rng = np.random.default_rng([cfg["seed"], index])
    scene, _ = sim.sample_scene(rng, cfg, cfg["menagerie"])
    top, axis, across = scene.handle()
    nominal = S.noisy(rng, S.handle_grasp(top, axis, across, g["prior"]["depth_m"], tcp), g["prior"], tcp)
    pregrasp = S.along(nominal, -g["pregrasp_m"])
    poses = S.observation_poses(rng, pregrasp, g["observe"], sim.interpolate_poses)
    rgb, depth, pair = scene.render(poses[-1], stereo=True)
    ideal = scene.ideal_view(0, poses[-1], rgb, depth, cfg["camera"]["max_depth_m"])
    stereo = OpenCVStereo(
        StereoCalibration(scene.k, scene.k, cfg["camera"]["baseline_m"], tuple(cfg["camera"]["size"]), np.eye(4), {}),
        baseline["stereo"],
    )
    r = stereo.frame(pair, 0)
    return rgb, np.where(ideal.valid, ideal.depth, np.nan), np.where(r.valid_mask, r.depth_m, np.nan)


def draw(index, output):
    rgb, ideal, stereo = render(index)
    both = np.isfinite(ideal) & np.isfinite(stereo)
    error = np.full(ideal.shape, np.nan)
    error[both] = np.abs(stereo[both] - ideal[both]) * 1000
    lo, hi = np.nanpercentile(ideal, [2, 98])

    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    plt.rcParams["font.size"] = 9
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 1.9), layout="constrained")
    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad("black")
    axes[0].imshow(rgb)
    axes[0].set_title(tr("(a) 왼쪽 카메라 영상", "(a) left image"))
    axes[1].imshow(ideal, cmap=cmap, vmin=lo, vmax=hi)
    axes[1].set_title(tr("(b) ideal 깊이", "(b) ideal depth"))
    axes[2].imshow(stereo, cmap=cmap, vmin=lo, vmax=hi)
    axes[2].set_title(tr("(c) stereo 깊이 (검정 = 깊이 없음)", "(c) stereo depth (black = no depth)"))
    err_cmap = plt.get_cmap("magma").copy()
    err_cmap.set_bad("#d0d0d0")
    image = axes[3].imshow(error, cmap=err_cmap, vmin=0, vmax=10)
    axes[3].set_title(tr("(d) |c − b|, 중앙값 {:.1f} mm", "(d) |c − b|, median {:.1f} mm").format(np.nanmedian(error)))
    fig.colorbar(image, ax=axes[3], shrink=0.9, label="mm")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.savefig(output, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=int, default=4)
    parser.add_argument("--en", action="store_true", help="English labels")
    args = parser.parse_args()
    EN = args.en
    draw(args.scene, args.output.resolve())
