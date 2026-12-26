"""Smoke test of the harder YCB scenarios end to end (configs/harder_scenarios.yaml; PLAN.md §10). Rendering follows
the config (`render.gl`: egl / cgl on the GPU, osmesa on the CPU); GraspGenX runs on the CPU here
(scripts/harder_study.py is the full GPU study).

Per scene:
1. scene      sample and settle a family (clutter / shelf / bin / thin), optionally with a tray (--pick-place)
2. observe    wrist frames toward the target (RGB, ideal axial depth, segmentation);
              --dynamic pushes the target halfway through, so the early frames show where it was
3. clouds     fused base-frame points at 2 mm: target (from segmentation: oracle masks) and everything else
4. grasps     GraspGenX (scripts/graspgenx_infer.py, robotiq_2f_85) on the target cloud → flange poses
5. check      straight-approach swept clearance of each candidate (open-gripper hull boxes, as in scenario A) to
              the observed non-target points (what a planner sees) and to the true non-target surfaces
6. execute    the most confident candidate with observed clearance ≥ margin, in physics (if none: the planner
              abstains, and the candidate with the largest observed clearance is run anyway, marked "forced"); also
              report how the top-confidence and the chosen candidates fare against the truth

Writes <output>/<family>[_pp][_dyn]_NNN/{summary.json, views.png} and <output>/smoke.md. This prepares the full
study (uniform vs ROI maps at a matched budget on these scenes); it does not compare maps yet.

    uv run --group sim python scripts/scenario_smoke.py --family all --scenes 2
    uv run --group sim python scripts/scenario_smoke.py --family shelf --pick-place --dynamic
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("clutter", "shelf", "bin", "thin")


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((ROOT / cfg["base_config"]).read_text())
    merged = {**base, **cfg}  # the harder config overrides table / output / seed
    for key in ("assets", "ycb", "output"):
        merged[key] = str(ROOT / merged[key])
    merged["menagerie"] = str(ROOT / base["menagerie"])
    if merged["render"]["gl"] == "auto":
        merged["render"] = dict(merged["render"], gl="cgl" if sys.platform == "darwin" else "egl")
    return merged


def backproject(depth, mask, k, camera_pose):
    v, u = np.nonzero(mask)
    z = depth[v, u]
    xyz = np.column_stack(((u - k[0, 2]) * z / k[0, 0], (v - k[1, 2]) * z / k[1, 1], z))
    return xyz @ camera_pose[:3, :3].T + camera_pose[:3, 3]


def voxel_down(xyz, size):
    if not len(xyz):
        return xyz
    keys = np.floor(xyz / size).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    sums = np.zeros((len(first), 3))
    np.add.at(sums, inverse.ravel(), xyz)
    return (sums / np.bincount(inverse.ravel())[:, None]).astype(np.float32)


def run_scene(index, family, cfg, args):
    from ia3r import graspgenx
    from ia3r import scenes as Y
    from ia3r.decisions import GripperBody

    rng = np.random.default_rng([cfg["seed"], FAMILIES.index(family), int(args.pick_place), int(args.dynamic), index])
    cfg = dict(cfg, _pick_place=args.pick_place)
    fam = cfg["families"][family]
    scene, info = Y.sample(rng, family, cfg, cfg["menagerie"])
    tgt = scene.target.name
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])

    event = int(round(cfg["dynamic"]["event_fraction"] * len(poses))) if args.dynamic else None
    target_xyz, other_xyz, shots, pixels = [], [], [], []
    for i, pose in enumerate(poses):
        if i == event:
            Y.push(rng, scene, cfg["dynamic"])
        rgb, depth, _ = scene.render(pose, stereo=False)
        seg = scene.segment(pose)
        valid = np.isfinite(depth) & (depth > 0) & (depth < cfg["camera"]["max_depth_m"]) & (seg != "gripper")
        cam = scene.camera_pose(pose)
        target_xyz.append(backproject(depth, valid & (seg == tgt), scene.k, cam))
        other_xyz.append(backproject(depth, valid & (seg != tgt) & (seg != ""), scene.k, cam))
        pixels.append(int((seg == tgt).sum()))
        if i in (0, len(poses) - 1):
            shots.append((rgb, seg == tgt))
    state = scene.snapshot()  # execution starts from the scene as it is after the observation (pushed, if dynamic)
    target_cloud = voxel_down(np.concatenate(target_xyz), 0.002)
    other_cloud = voxel_down(np.concatenate(other_xyz), 0.002)
    row = dict(
        index=index,
        **info,
        pick_place=args.pick_place,
        dynamic=args.dynamic,
        target_pixels_first_last=[pixels[0], pixels[-1]],
        target_visible_frames=int(np.sum(np.array(pixels) > 50)),
        target_points=len(target_cloud),
        other_points=len(other_cloud),
    )
    if len(target_cloud) < 100:  # GraspGenX needs at least 100 object points
        row.update(status="target barely observed (< 100 points)")
        scene.close()
        return row, shots, None, None

    g = cfg["graspgenx"]
    out = graspgenx.generate(
        {"target": target_cloud},
        python=g["python"],
        gripper=g["gripper"],
        planner=g["planner"],
        num_grasps=g["num_grasps"],
        topk=g["topk"],
        seed=index,
        threads=args.threads,
    )["target"]
    candidates, conf = out["poses"], out["conf"]
    row.update(
        graspgenx_seconds=round(out["seconds"], 2),
        candidates=len(candidates),
        best_conf=float(conf[0]) if len(conf) else None,
    )
    if not len(candidates):
        row.update(status="no grasps")
        scene.close()
        return row, shots, target_cloud, None

    e = cfg["execute"]
    body = GripperBody(scene.hull_boxes(cfg["grasp"]["body_slab_m"]))
    truth, owner = scene.true_surface(cfg["truth"]["spacing_m"])
    near = np.linalg.norm(truth - centre, axis=1) < 0.45
    truth_other = truth[near & (owner != tgt)]
    reach = 0.05
    map_clear = np.array([body.swept_clearance(p, other_cloud, e["pregrasp_m"], reach) for p in candidates])
    true_clear = np.array([body.swept_clearance(p, truth_other, e["pregrasp_m"], reach) for p in candidates])
    feasible = map_clear >= e["margin_m"]
    chosen = int(np.flatnonzero(feasible)[0]) if feasible.any() else None
    row.update(
        map_feasible=int(feasible.sum()),
        true_feasible=int((true_clear >= 0).sum()),
        false_free=int((feasible & (true_clear < 0)).sum()),
        false_blocked=int((~feasible & (true_clear >= e["margin_m"])).sum()),
        top_true_clearance_mm=round(float(true_clear[0]) * 1000, 1),
    )
    status = "executed"
    if chosen is None:  # the planner would abstain; still run the least-blocked candidate to exercise physics
        chosen, status = int(np.argmax(map_clear)), "abstain → forced (best observed clearance)"
    retreat = e["shelf_retreat_m"] if fam["approach"] == "front" else None
    result = scene.execute(
        state, poses[0], candidates[chosen], cfg, place=cfg["pick_place"] if args.pick_place else None, retreat=retreat
    )
    row.update(
        status=status,
        chosen_rank=chosen,
        chosen_conf=float(conf[chosen]),
        chosen_map_clearance_mm=round(float(map_clear[chosen]) * 1000, 1),
        chosen_true_clearance_mm=round(float(true_clear[chosen]) * 1000, 1),
        **result,
    )
    scene.close()
    return row, shots, target_cloud, candidates[chosen : chosen + 1]


def figure(path, shots, cloud, grasp, row):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, (rgb, mask), title in zip(axes[:2], shots, ("first wrist view", "last wrist view"), strict=False):
        ax.imshow(rgb)
        ax.contour(mask, levels=[0.5], colors="cyan", linewidths=0.8)
        ax.set_title(title)
        ax.axis("off")
    ax = axes[2]
    if cloud is not None and len(cloud):
        ax.scatter(cloud[:, 0], cloud[:, 1], s=0.3, c=cloud[:, 2], cmap="viridis")
        if grasp is not None:
            for pose in grasp:
                pinch = pose[:3, :3] @ [0, 0, 0.1583] + pose[:3, 3]
                y = pose[:3, 1] * 0.0425
                ax.plot([pinch[0] - y[0], pinch[0] + y[0]], [pinch[1] - y[1], pinch[1] + y[1]], "r-", lw=2)
        ax.set_aspect("equal")
    ax.set_title(f"target cloud (top view) · {row.get('status')}")
    fig.suptitle(f"{row['family']} · target {row['target']} · objects {len(row['objects'])}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "harder_scenarios.yaml")
    parser.add_argument("--family", default="all", choices=[*FAMILIES, "all"])
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--pick-place", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    gl = cfg["render"]["gl"]
    os.environ["MUJOCO_GL"] = gl  # before ia3r.sim imports mujoco's GL backend
    if gl == "osmesa":
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    sys.path.insert(0, str(ROOT / "src"))
    output = args.output or Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=True)
    families = FAMILIES if args.family == "all" else (args.family,)
    tag = ("_pp" if args.pick_place else "") + ("_dyn" if args.dynamic else "")
    rows = []
    for family in families:
        for index in range(args.scenes):
            folder = output / f"{family}{tag}_{index:03d}"
            folder.mkdir(exist_ok=True)
            began = time.time()
            try:
                row, shots, cloud, grasp = run_scene(index, family, cfg, args)
            except Exception as exc:  # keep going: a smoke run reports every family
                import traceback

                row, shots, cloud, grasp = (
                    dict(family=family, index=index, target=None, objects=[], status=f"error: {exc!r}"),
                    [],
                    None,
                    None,
                )
                (folder / "error.txt").write_text(traceback.format_exc())
            row["seconds"] = round(time.time() - began, 1)
            (folder / "summary.json").write_text(json.dumps(row, indent=1, default=str))
            if shots:
                figure(folder / "views.png", shots, cloud, grasp, row)
            rows.append(row)
            print(
                json.dumps(
                    {
                        k: row.get(k)
                        for k in (
                            "family",
                            "index",
                            "target",
                            "status",
                            "candidates",
                            "map_feasible",
                            "true_feasible",
                            "false_free",
                            "lifted",
                            "placed",
                            "approach_contacts",
                            "seconds",
                        )
                    },
                    default=str,
                ),
                flush=True,
            )
    lines = [
        "| family | scene | target | objects | target px first/last | cands | map-feasible | true-feasible | "
        "false free | status | lifted | placed | approach contacts |",
        "|" + " --- |" * 13,
    ]
    for r in rows:
        lines.append(
            f"| {r['family']}{tag} | {r['index']} | {r.get('target')} | {len(r.get('objects', []))} | "
            f"{r.get('target_pixels_first_last')} | {r.get('candidates')} | {r.get('map_feasible')} | "
            f"{r.get('true_feasible')} | {r.get('false_free')} | {r['status']} | {r.get('lifted')} | "
            f"{r.get('placed')} | {', '.join(r.get('approach_contacts') or []) or '–'} |"
        )
    with (output / "smoke.md").open("a") as f:
        f.write("\n".join(lines) + "\n\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
