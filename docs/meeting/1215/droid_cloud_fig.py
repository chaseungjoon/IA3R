"""DROID scenario-A episode: the wrist image with the contact ROI, and the uniform 5 mm, contact-ROI and shifted-ROI
maps at the same point budget, each drawn from that wrist camera (one dot per stored point).

    uv run python docs/meeting/1215/droid_cloud_fig.py 05716-iprl docs/meeting/1215/droid_cloud.png
"""

import argparse
import json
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


def build(episode_id):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT / "scripts"))
    import csv

    from compare_scenario_a_roi import build_rois, fuse, self_masked

    from ia3r import gpu
    from ia3r.decisions import GripperBody
    from ia3r.frames import FrameRun, see_through, spaced_split
    from ia3r.sampling import adaptive_map, choose_voxels, uniform_map

    config = yaml.safe_load(Path("configs/scenario_a_comparison.yaml").read_text())
    eval_config = yaml.safe_load(Path(config["evaluation_config"]).read_text())
    labels = yaml.safe_load(Path(eval_config["labels"]).read_text())["settings"]
    study = json.loads((Path(eval_config["baseline"]) / "study.json").read_text())
    workspace, rows = study["config"]["baseline"]["roi"], study["config"]["baseline"]["mask_rows"]
    r = next(x for x in csv.DictReader((Path(config["eval_regions"]) / "episodes.csv").open()) if x["id"] == episode_id)
    episode = dict(id=episode_id, sweep_start=int(r["sweep_start"]), target_close=int(r["target_close"]))
    run = FrameRun(r["frames_run"])
    fusion, held_out, _ = spaced_split(sorted(run.fusion + run.held_out), config["split"]["every"],
                                       config["split"]["gap"])
    body = GripperBody(config["gripper_body"])
    view, _ = self_masked(run, body, config["self_filter"])
    check = gpu.see_through if gpu.available() else see_through
    xyz, rgb, _, _ = fuse(view, run, fusion, workspace, rows, body, config["self_filter"]["grow_m"],
                          config["free_space"], check)
    _, rois, _ = build_rois(run, episode, labels, eval_config, config)
    b = config["budget"]
    maps = dict(uniform=uniform_map(xyz, rgb, b["uniform_voxel_m"]))
    insides = {name: rois[name].contains(xyz) for name in ("contact", "shifted_contact")}
    _, solutions, _ = choose_voxels(xyz, insides, len(maps["uniform"]), b["inner_voxel_candidates_m"],
                                    b["max_outer_voxel_m"], b["tolerance"])
    for name in insides:
        s = solutions[name]
        maps[name] = adaptive_map(xyz, rgb, insides[name], s["inner_voxel_m"], s["outer_voxel_m"], name)
    return maps, rois, [view(o) for o in fusion]


def project(points, pose, k):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    uv = camera @ k.T
    return uv[:, 0] / z, uv[:, 1] / z, z


def box_edges(roi):
    lo, hi = roi.lo, roi.hi
    corners = np.array(np.meshgrid(*zip(lo, hi, strict=True), indexing="ij")).reshape(3, -1).T
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(corners[i] != corners[j]) == 1]
    pose = roi.poses[0]
    return corners @ pose[:3, :3].T + pose[:3, 3], edges


def draw(episode_id, output, frame=0.5, pad=40, dot=0.5):
    maps, rois, views = build(episode_id)
    view = views[int(round(frame * (len(views) - 1)))]
    k, pose = view.k, view.pose
    corners, edges = box_edges(rois["contact"])
    cu, cv, _ = project(corners, pose, k)
    roi = rois["contact"]
    grasp = roi.poses[0]
    centre, half = (roi.lo + roi.hi) / 2, (roi.hi - roi.lo) / 2
    margin = 0.015
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 9
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.4), layout="constrained", width_ratios=[1.45, 1, 1, 1])
    ax = axes[0]
    ax.imshow(view.rgb)
    for i, j in edges:
        ax.plot(cu[[i, j]], cv[[i, j]], color="#ffb000", lw=1.4)
    ax.set_xlim(max(0, cu.min() - 4 * pad), min(view.shape[1], cu.max() + 4 * pad))
    ax.set_ylim(min(view.shape[0], cv.max() + 3 * pad), max(0, cv.min() - 3 * pad))
    ax.set_title(tr("손목 영상과 접촉 ROI (노란 상자)", "wrist image + contact ROI (yellow box)"), fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    titles = [(tr("균일 5 mm (기준선)", "uniform 5 mm (baseline)"), "uniform"),
              (tr("접촉 ROI: 상자 안 2 mm", "contact ROI: 2 mm in box"), "contact"),
              (tr("옮긴 ROI (대조군)", "shifted ROI (control)"), "shifted_contact")]
    for ax, (title, name) in zip(axes[1:], titles, strict=True):
        m = maps[name]
        local = (m.xyz.astype(float) - grasp[:3, 3]) @ grasp[:3, :3] - centre
        near = np.all(np.abs(local) <= half + margin, axis=1)
        inside = np.all(np.abs(local) <= half, axis=1)
        y, z = local[near, 1] * 1000, local[near, 2] * 1000
        ax.scatter(y, z, s=dot * 6, c=m.rgb[near] / 255, linewidths=0)
        hy, hz = half[1] * 1000, half[2] * 1000
        ax.plot([-hy, hy, hy, -hy, -hy], [-hz, -hz, hz, hz, -hz], color="#ffb000", lw=1.4)
        ax.set_xlim(-hy - margin * 1000, hy + margin * 1000)
        ax.set_ylim(hz + margin * 1000, -hz - margin * 1000)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        counts = tr("\n상자 안 {:,}점 (전체 {:,}점)", "\n{:,} pts in box ({:,} total)")
        ax.set_title(title + counts.format(int(inside.sum()), len(m)), fontsize=9)
    fig.savefig(output, dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode")
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", type=float, default=0.5, help="viewpoint: fraction along the fusion frames")
    parser.add_argument("--pad", type=float, default=40, help="crop margin around the ROI (px)")
    parser.add_argument("--dot", type=float, default=0.5, help="dot size (pt²)")
    parser.add_argument("--en", action="store_true", help="English labels")
    args = parser.parse_args()
    global EN
    EN = args.en
    draw(args.episode, args.output.resolve(), args.frame, args.pad, args.dot)


if __name__ == "__main__":
    main()
