"""Why rule R2: side view of a shelf scene with the swept volume of two candidates coloured by what the wrist views
saw (12/22 meeting). Left: the uniform-map R1 choice (free on the map, through the top board in truth). Right: the
R2 choice. Calibration scene (outputs/harder_scenarios/study/calib), re-simulated from its seed.

    MUJOCO_GL=egl uv run --group sim --group gpu python docs/meeting/1222/unseen_fig.py docs/meeting/1222/unseen.png
"""

import argparse
import json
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
from scenario_smoke import FAMILIES, backproject, load_config  # noqa: E402

from ia3r import gpu  # noqa: E402
from ia3r import scenes as Y  # noqa: E402
from ia3r.decisions import GripperBody  # noqa: E402

STUDY = ROOT / "outputs" / "harder_scenarios" / "study" / "calib"


def status(world, views, near):
    """Per point: 0 out of view, 1 no depth, 2 behind other, 3 seen (as ia3r.gpu.swept_unknown)."""
    out = np.zeros(len(world), int)
    for depth, lab, k, pose in views:
        cam = (world - pose[:3, 3]) @ pose[:3, :3]
        z = cam[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = np.round(cam[:, 0] / z * k[0, 0] + k[0, 2])
            v = np.round(cam[:, 1] / z * k[1, 1] + k[1, 2])
        ins = (z > 1e-3) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
        d = np.full(len(z), np.nan)
        la = np.zeros(len(z), int)
        d[ins] = depth[v[ins].astype(int), u[ins].astype(int)]
        la[ins] = lab[v[ins].astype(int), u[ins].astype(int)]
        seen = np.isfinite(d) & ((z < d + near) | (la == gpu.TARGET) | (la == gpu.SUPPORT))
        out = np.maximum(out, np.where(seen, 3, np.where(np.isfinite(d), 2, np.where(ins, 1, 0))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=int, default=8)
    args = parser.parse_args()
    import harder_study as H

    cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
    cfg["_pick_place"] = False
    family, index = "shelf", args.scene
    fam = cfg["families"][family]
    rows = json.loads((STUDY / "scenes" / f"{family}_{index:03d}.json").read_text())["rows"]
    pick = {r["rule"]: r for r in rows if r["condition"] == "ideal" and r["planner"] == "uniform"}
    d = np.load(STUDY / "scenes" / f"{family}_{index:03d}_ideal.npz")
    rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index(family), 0, 0, index])
    scene, info = Y.sample(rng, family, cfg, cfg["menagerie"])
    tgt = scene.target.name
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])
    views, cloud = [], []
    for pose in poses:
        _, depth, _ = scene.render(pose, stereo=False)
        seg = scene.segment(pose)
        lab = H.labels_of(seg, tgt, set(fam["support_parts"]))
        ok = np.isfinite(depth) & (depth > 0) & (depth < cfg["camera"]["max_depth_m"]) & (seg != "gripper")
        dd = np.where(ok, depth, np.nan).astype(np.float32)
        dd[seg == ""] = cfg["camera"]["max_depth_m"]
        views.append((dd, lab, scene.k, scene.camera_pose(pose)))
        cloud.append(backproject(depth, ok, scene.k, scene.camera_pose(pose)))
    cloud = np.concatenate(cloud)
    truth, owner = scene.true_surface(0.004)
    body = GripperBody(scene.hull_boxes(cfg["grasp"]["body_slab_m"]))
    lattice = gpu.body_lattice(body.parts, cfg["execute"]["pregrasp_m"], 0.005)
    cams = np.array([scene.camera_pose(p)[:3, 3] for p in poses])
    scene.close()

    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained", sharey=True)
    keep = np.abs(truth[:, 1] - centre[1]) < 0.12
    fixture = keep & ~np.char.startswith(owner.astype(str), "obj")
    objects = keep & np.char.startswith(owner.astype(str), "obj") & (owner != tgt)
    rngp = np.random.default_rng(0)
    for ax, rule, title in ((axes[0], "R1", "uniform map · R1 choice"), (axes[1], "R2", "uniform map · R2 choice")):
        c = pick[rule]["choice"]
        world = lattice @ d["cands"][c][:3, :3].T + d["cands"][c][:3, 3]
        st = status(world, views, cfg["study"]["rules"]["near_m"])
        ax.scatter(truth[fixture, 0], truth[fixture, 2], s=0.3, c="#b0b0b0", rasterized=True)
        ax.scatter(truth[objects, 0], truth[objects, 2], s=0.3, c="#606060", rasterized=True)
        t = owner == tgt
        ax.scatter(truth[t, 0], truth[t, 2], s=0.3, c="#e08a1e", rasterized=True)
        sub = cloud[rngp.choice(len(cloud), min(len(cloud), 30000), replace=False)]
        sub = sub[np.abs(sub[:, 1] - centre[1]) < 0.12]
        ax.scatter(sub[:, 0], sub[:, 2], s=0.2, c="#1f5fbf", alpha=0.4, rasterized=True)
        ax.scatter(world[st == 3, 0], world[st == 3, 2], s=1.2, c="#2e8b57", alpha=0.25, rasterized=True)
        ax.scatter(world[st < 3, 0], world[st < 3, 2], s=1.2, c="#d62728", alpha=0.35, rasterized=True)
        ax.plot(cams[:, 0], cams[:, 2], "kx", ms=4)
        unseen = float(np.mean(st < 3))
        gt = float(d["gt_other"][c]) * 1000
        ax.set_title(
            f"{title}: candidate #{c} (conf {d['conf'][c]:.2f})\nunseen {unseen:.0%} of swept volume · "
            f"true clearance {gt:+.0f} mm · {'hit ' + pick[rule]['hits'] if pick[rule].get('hits') else 'no hit'}",
            fontsize=9.5,
        )
        ax.set_aspect("equal")
        ax.set_xlim(0.15, 0.95)
        ax.set_ylim(-0.02, 0.5)
        ax.set_xlabel("x (m) → into the shelf")
    axes[0].set_ylabel("z (m)")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], ls="", marker="o", color=c, label=lab)
        for c, lab in (
            ("#b0b0b0", "shelf / table (truth)"),
            ("#606060", "other objects (truth)"),
            ("#e08a1e", "target"),
            ("#1f5fbf", "observed points"),
            ("#2e8b57", "swept volume: seen"),
            ("#d62728", "swept volume: unseen"),
        )
    ] + [Line2D([], [], ls="", marker="x", color="k", label="wrist camera")]
    fig.legend(handles=handles, loc="outside lower center", ncols=7, frameon=False, fontsize=8.5)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
