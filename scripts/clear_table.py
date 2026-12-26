"""Multiple objects: clear a clutter scene object by object (PLAN.md §10.7; 12/22 meeting question "does it work for
several objects?"). Ideal depth, GPU as in harder_study.py.

Per scene, until the table is clear or attempts run out (objects + 3):
1. target     the remaining object whose centre is highest (top of the pile first: least occluded)
2. observe    12 wrist frames toward it from above (as in the study), fused with the scene as it is now: objects
              already picked are gone, the rest may have been disturbed by earlier attempts
3. choose     GraspGenX candidates (cone, 100 most confident); policy ``map``: uniform 5 mm map with rule R2
              (study settings); policy ``none``: most confident candidate, no check
4. execute    in physics from the current state; a lifted object is removed from the scene (moved away, gravity
              compensated); otherwise the scene settles as it is and the next attempt may retry the same object
              (an abstention skips it for this round)

    uv run --group sim --group gpu python scripts/clear_table.py --scenes 20 --jobs 4

``--snapshots`` also saves an external view of the table before the first attempt and after each one
(``<output>/snapshots/<scene>_<policy>_<attempt>.png``, attempt -1 = start; 12/22 meeting figure).
"""

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harder_study import labels_of, overview, setup_worker  # noqa: E402
from scenario_smoke import FAMILIES, backproject, load_config, voxel_down  # noqa: E402

PORT = 47031


def attempt(scene, rng, target, cfg, policy, client, body, lattice, seed):
    import mujoco

    from ia3r import gpu
    from ia3r import scenes as Y
    from ia3r.sampling import uniform_map

    fam, st = cfg["families"]["clutter"], cfg["study"]
    rule = st["rules"]
    support = set(fam["support_parts"])
    info = next(it for it in scene.items if it.name == target).asset
    centre = Y.transform(scene.object_pose(target), Y.surface(info)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])
    xyz, lab, views = [], [], []
    for pose in poses:
        _, depth, _ = scene.render(pose, stereo=False)
        seg = scene.segment(pose)
        la = labels_of(seg, target, support)
        ok = np.isfinite(depth) & (depth > 0) & (depth < cfg["camera"]["max_depth_m"]) & (seg != "gripper")
        cam = scene.camera_pose(pose)
        xyz.append(backproject(depth, ok, scene.k, cam))
        lab.append(la[ok])
        free = np.where(ok, depth, np.nan).astype(np.float32)
        free[seg == ""] = cfg["camera"]["max_depth_m"]
        views.append((free, la, scene.k, cam))
    xyz, lab = np.concatenate(xyz), np.concatenate(lab)
    inside = np.linalg.norm(xyz - centre, axis=1) < st["workspace_m"]
    xyz, lab = xyz[inside], lab[inside]
    cloud = voxel_down(xyz[lab == gpu.TARGET], 0.002)
    if len(cloud) < 100:
        return dict(status="target barely observed")
    out = client.generate({"t": cloud}, num_grasps=st["candidates"]["num_grasps"], topk=-1, seed=seed)["t"]
    angle = np.degrees(np.arccos(np.clip(out["poses"][:, :3, 2] @ [0, 0, -1.0], -1, 1)))
    keep = np.flatnonzero(angle <= fam["cone_deg"])[: st["candidates"]["keep"]]
    cands = out["poses"][keep]
    if not len(cands):
        return dict(status="no candidate in the approach cone")
    choice = 0
    if policy == "map":
        from scipy.spatial import cKDTree

        mp = uniform_map(xyz, np.zeros_like(xyz, dtype=np.uint8), st["budget"]["uniform_voxel_m"])
        labels = lab[cKDTree(xyz).query(mp.xyz, workers=2)[1]]
        travel = cfg["execute"]["pregrasp_m"]
        with gpu.slot():
            other = gpu.swept_clearance(body.parts, cands, mp.xyz[labels == gpu.OTHER], travel, rule["reach_m"])
            sup = gpu.swept_clearance(body.parts, cands, mp.xyz[labels == gpu.SUPPORT], travel, rule["reach_m"])
            unseen = gpu.swept_unknown(cands, lattice, views, rule["near_m"]).sum(axis=1) / len(lattice)
        ok = (other >= rule["margin_m"]) & (sup >= -rule["support_allow_m"]) & (unseen <= rule["unseen_max"])
        if not ok.any():
            return dict(status="abstain")
        choice = int(np.flatnonzero(ok)[0])
    state = scene.snapshot()
    scene.set_target(target)  # execute lifts and checks the pads against this object
    res = scene.execute(state, poses[0], cands[choice], cfg)
    hits = [h for h in res["approach_contacts"] if h != target and h not in support]
    if res["lifted"]:  # take it out of the scene: far away, weightless, at rest
        q, v = scene.qpos[target], scene.qvel[target]
        scene.data.qpos[q : q + 3] = [5.0 + 0.3 * len(scene.removed), 5.0, 0.5]
        scene.data.qvel[v : v + 6] = 0
        scene.model.body_gravcomp[scene.body[target]] = 1.0
        scene.removed.append(target)
    scene.set_ee(Y.pose_from(np.eye(3), cfg["physics"]["park_m"]))
    mujoco.mj_forward(scene.model, scene.data)
    scene.settle(1.0)
    return dict(status="executed", lifted=res["lifted"], hits=hits, rank=choice)


def clear(job):
    from ia3r import gpu, graspgenx
    from ia3r import scenes as Y
    from ia3r.decisions import GripperBody

    cfg, index, policy = job["cfg"], job["index"], job["policy"]
    began = time.time()
    rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index("clutter"), 0, 0, index])
    scene, info = Y.sample(rng, "clutter", dict(cfg, _pick_place=False), cfg["menagerie"])
    rng = np.random.default_rng([cfg["seed"], 11, index, int(policy == "map")])
    scene.removed = []
    client = graspgenx.Client(job["port"])
    body = GripperBody(scene.hull_boxes(cfg["grasp"]["body_slab_m"]))
    lattice = gpu.body_lattice(body.parts, cfg["execute"]["pregrasp_m"], cfg["study"]["rules"]["lattice_m"])
    objects = [it.name for it in scene.items]
    log, skipped = [], set()
    shots = job.get("snapshots")
    if shots:  # fixed external camera on the pile (overview() parks the flange out of view; rendering only)
        Path(shots).mkdir(parents=True, exist_ok=True)
        pile = np.mean([scene.object_pose(n)[:3, 3] for n in objects], axis=0)
        overview(scene, pile, Path(shots) / f"{index:03d}_{policy}_-1.png")
    for k in range(len(objects) + 3):
        on_table = [
            n
            for n in objects
            if n not in scene.removed and scene.object_pose(n)[2, 3] > -0.05 and scene.object_pose(n)[0, 3] < 1.2
        ]
        if not on_table:
            break
        candidates = [n for n in on_table if n not in skipped]
        if not candidates:  # every remaining object failed or abstained once: give them all another try
            skipped, candidates = set(), on_table
        target = max(candidates, key=lambda n: scene.object_pose(n)[2, 3])
        r = attempt(scene, rng, target, cfg, policy, client, body, lattice, seed=index * 100 + k)
        r.update(attempt=k, target=target, ycb=next(it.ycb for it in scene.items if it.name == target))
        if r["status"] != "executed" or not r.get("lifted"):
            skipped.add(target)
        log.append(r)
        if shots:
            overview(scene, pile, Path(shots) / f"{index:03d}_{policy}_{k}.png")
    picked = len(scene.removed)
    fallen = sum(1 for n in objects if n not in scene.removed and scene.object_pose(n)[2, 3] < -0.05)
    scene.close()
    return dict(
        scene=index,
        policy=policy,
        objects=len(objects),
        picked=picked,
        fell_off=fallen,
        attempts=len(log),
        hits=sum(bool(r.get("hits")) for r in log),
        abstained=sum(r["status"] == "abstain" for r in log),
        seconds=round(time.time() - began, 1),
        log=log,
    )


def safe(job):
    try:
        return clear(job)
    except Exception as exc:
        return dict(scene=job["index"], policy=job["policy"], error=repr(exc), trace=traceback.format_exc())


def main():
    from ia3r.config import default_jobs

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "harder_scenarios.yaml")
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument(
        "--jobs", type=int, default=default_jobs(4), help="worker processes (default: as many as fit in RAM, at most 4)"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "harder_scenarios" / "study" / "clear")
    parser.add_argument("--snapshots", action="store_true", help="save a table view before and after each attempt")
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "src"))
    from ia3r import gpu, graspgenx

    g, st = cfg["graspgenx"], cfg["study"]
    shots = str(args.output / "snapshots") if args.snapshots else None
    jobs = [
        dict(cfg=cfg, index=i, policy=p, port=PORT, snapshots=shots)
        for i in range(args.start, args.start + args.scenes)
        for p in ("map", "none")
    ]

    def done(j):
        path = args.output / f"{j['index']:03d}_{j['policy']}.json"
        return path.exists() and "error" not in json.loads(path.read_text())

    jobs = [j for j in jobs if not done(j)]
    ctx = multiprocessing.get_context("spawn")
    slots = ctx.Semaphore(1)
    with graspgenx.Server(
        PORT,
        python=g["python"],
        device=gpu.DEVICE,
        gripper=g["gripper"],
        planner=g["planner"],
        num_grasps=st["candidates"]["num_grasps"],
        topk=-1,
        log=args.output / "graspgenx.log",
    ):
        with ProcessPoolExecutor(
            args.jobs, mp_context=ctx, initializer=setup_worker, initargs=(cfg["render"]["gl"], slots)
        ) as pool:
            for fut in as_completed([pool.submit(safe, j) for j in jobs]):
                r = fut.result()
                (args.output / f"{r['scene']:03d}_{r['policy']}.json").write_text(json.dumps(r, default=str))
                print(
                    {k: r.get(k) for k in ("scene", "policy", "objects", "picked", "attempts", "hits", "error")},
                    flush=True,
                )
    results = [json.loads(p.read_text()) for p in sorted(args.output.glob("*_*.json"))]
    lines = [
        "| policy | scenes | objects | picked | cleared scenes | attempts | approach hits | abstentions |",
        "|" + " --- |" * 8,
    ]
    for policy in ("map", "none"):
        rs = [r for r in results if r["policy"] == policy and "error" not in r]
        if rs:
            lines.append(
                f"| {policy} | {len(rs)} | {sum(r['objects'] for r in rs)} | {sum(r['picked'] for r in rs)} | "
                f"{sum(r['picked'] == r['objects'] for r in rs)} | {sum(r['attempts'] for r in rs)} | "
                f"{sum(r['hits'] for r in rs)} | {sum(r['abstained'] for r in rs)} |"
            )
    (args.output / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
