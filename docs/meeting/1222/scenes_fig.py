"""The four scene families: external view of the settled scene and the last wrist view (12/22 meeting).

Scenes are re-sampled from the study's seeds (deterministic), so the figure shows the evaluated scenes.

    uv run --group sim python docs/meeting/1222/scenes_fig.py docs/meeting/1222/scenes.png
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scenario_smoke import FAMILIES, load_config  # noqa: E402

from ia3r import scenes as Y  # noqa: E402

PICK = dict(clutter=100, shelf=101, bin=100, thin=100)
CAMERA = dict(clutter=(0.7, 200, -40), shelf=(0.85, 20, -12), bin=(0.7, 200, -55), thin=(0.6, 200, -45))
TITLE = dict(
    clutter="clutter (pile, top ±30°)",
    shelf="shelf (back row, front ±15°)",
    bin="bin (walls 15–20 cm, top ±15°)",
    thin="thin (lying flat, top ±45°)",
)


def render(family, index, cfg):
    fam = cfg["families"][family]
    rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index(family), 0, 0, index])
    scene, info = Y.sample(rng, family, cfg, cfg["menagerie"])
    tgt = scene.target.name
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])
    wrist, _, _ = scene.render(poses[-1], stereo=False)
    seg = scene.segment(poses[-1])
    scene.set_ee(poses[0])  # gripper at the start of the observation
    renderer = mujoco.Renderer(scene.model, 450, 800)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = centre
    cam.distance, cam.azimuth, cam.elevation = CAMERA[family]
    renderer.update_scene(scene.data, camera=cam)
    outside = renderer.render().copy()
    renderer.close()
    scene.close()
    return outside, wrist, seg == tgt, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
    cfg["_pick_place"] = False
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 4, figsize=(13, 4.3), layout="constrained")
    for j, family in enumerate(("clutter", "shelf", "bin", "thin")):
        outside, wrist, mask, info = render(family, PICK[family], cfg)
        axes[0, j].imshow(outside)
        axes[0, j].set_title(
            f"{TITLE[family]}\ntarget {info['target'][4:]} · {len(info['objects'])} objects", fontsize=9.5
        )
        axes[1, j].imshow(wrist)
        axes[1, j].contour(mask, levels=[0.5], colors="cyan", linewidths=1.0)
        for ax in axes[:, j]:
            ax.axis("off")
    axes[0, 0].text(-0.02, 0.5, "external view", transform=axes[0, 0].transAxes, rotation=90, ha="right", va="center")
    axes[1, 0].text(
        -0.02,
        0.5,
        "last wrist view (target outlined)",
        transform=axes[1, 0].transAxes,
        rotation=90,
        ha="right",
        va="center",
    )
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
