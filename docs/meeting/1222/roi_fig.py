"""Uniform 5 mm vs contact ROI at the same point budget around a GraspGenX candidate on a thin object (12/22).

Cross-section through the pads of the most confident candidate (|x| ≤ 4 mm in the gripper frame):
true surfaces, the two maps' points and the open pads. Calibration scene, re-simulated from its seed (ideal depth).

    MUJOCO_GL=egl uv run --group sim --group gpu python docs/meeting/1222/roi_fig.py docs/meeting/1222/roi.png
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scenario_smoke import FAMILIES, backproject, load_config  # noqa: E402

from ia3r import gpu  # noqa: E402
from ia3r import scenes as Y  # noqa: E402
from ia3r.roi import PoseBoxes  # noqa: E402
from ia3r.sampling import adaptive_map, choose_voxels, uniform_map  # noqa: E402

STUDY = ROOT / "outputs" / "harder_scenarios" / "study" / "calib"
PINCH = np.array([0.0, 0.0, 0.1583])
PAD_HALF = np.asarray([0.022, 0.085, 0.0375]) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", default="thin")
    parser.add_argument("--scene", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
    cfg["_pick_place"] = False
    st = cfg["study"]
    family, index = args.family, args.scene
    fam = cfg["families"][family]
    d = np.load(STUDY / "scenes" / f"{family}_{index:03d}_ideal.npz")
    rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index(family), 0, 0, index])
    scene, info = Y.sample(rng, family, cfg, cfg["menagerie"])
    tgt = scene.target.name
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])
    xyz = []
    for pose in poses:
        _, depth, _ = scene.render(pose, stereo=False)
        seg = scene.segment(pose)
        ok = np.isfinite(depth) & (depth > 0) & (depth < cfg["camera"]["max_depth_m"]) & (seg != "gripper")
        xyz.append(backproject(depth, ok, scene.k, scene.camera_pose(pose)))
    xyz = np.concatenate(xyz)
    xyz = xyz[np.linalg.norm(xyz - centre, axis=1) < st["workspace_m"]]
    truth, owner = scene.true_surface(0.0005)
    scene.close()

    cands, top = d["cands"], d["top"]
    half = PAD_HALF + st["rois"]["contact_margin_m"]
    roi = PoseBoxes(cands[top], PINCH - half, PINCH + half)
    b = st["budget"]
    rgb = np.zeros_like(xyz, dtype=np.uint8)
    uni = uniform_map(xyz, rgb, b["uniform_voxel_m"])
    inside = gpu.pose_boxes_contains(roi, xyz)
    inner, sol, _ = choose_voxels(
        xyz,
        {"contact": inside},
        len(uni),
        b["inner_voxel_candidates_m"],
        b["max_outer_voxel_m"],
        b["tolerance"],
        counter=gpu.VoxelCounter(xyz),
    )
    con = adaptive_map(xyz, rgb, inside, sol["contact"]["inner_voxel_m"], sol["contact"]["outer_voxel_m"], "contact")

    grasp = cands[top[0]]

    def local(p):
        return (p - grasp[:3, 3]) @ grasp[:3, :3]

    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), layout="constrained", sharey=True)
    tl = local(truth)
    slab = lambda q: np.abs(q[:, 0]) <= 0.004  # noqa: E731
    for ax, mp, name in (
        (axes[0], uni, f"uniform: 5 mm everywhere ({len(uni):,} points)"),
        (
            axes[1],
            con,
            f"ROI-adaptive: {sol['contact']['inner_voxel_m'] * 1000:.0f} mm inside, "
            f"{sol['contact']['outer_voxel_m'] * 1000:.1f} mm outside ({len(con):,})",
        ),
    ):
        ax.scatter(tl[slab(tl), 1] * 1000, tl[slab(tl), 2] * 1000, s=0.4, c="#b0b0b0", rasterized=True)
        tt = slab(tl) & (owner == tgt)
        ax.scatter(tl[tt, 1] * 1000, tl[tt, 2] * 1000, s=0.4, c="#e08a1e", rasterized=True)
        ml = local(mp.xyz)
        ax.scatter(ml[slab(ml), 1] * 1000, ml[slab(ml), 2] * 1000, s=9, c="#1f5fbf", rasterized=True)
        for side in (-1, 1):  # open pads: 42.6–74 mm from the centre, z 118–163 mm
            y0 = 42.6 if side > 0 else -74.1
            ax.add_patch(Rectangle((y0, 118.3), 31.5, 44.5, fill=False, ec="k", lw=1))
        ax.add_patch(
            Rectangle(
                ((PINCH - half)[1] * 1000, (PINCH - half)[2] * 1000),
                half[1] * 2000,
                half[2] * 2000,
                fill=False,
                ec="#e6b800",
                lw=1.2,
                ls="--",
            )
        )
        ax.set_title(name, fontsize=9.5)
        ax.set_xlim(-110, 110)
        ax.set_ylim(105, 200)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xlabel("closing axis y (mm)")
    axes[0].set_ylabel("approach z (mm, down = deeper)")
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
