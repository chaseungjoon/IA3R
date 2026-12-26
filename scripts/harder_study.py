"""Uniform vs ROI maps on the harder YCB scenes, with GraspGenX candidates (configs/harder_scenarios.yaml `study`;
PLAN.md §10.7). Scenario A's comparison (§8.3) moved to scenes where the clearance verdict is tight.

Per scene (one worker process each; GPU: EGL rendering, torch checks, GraspGenX on CUDA through one server):
1. scene       sample and settle a family (clutter / shelf / bin / thin); --pick-place adds a tray, --dynamic pushes
               the target halfway through the observation
2. observe     12 wrist frames toward the target: RGB, ideal axial depth, the stereo pair (SGBM with the DROID
               settings, CPU) and segmentation (oracle masks: target / support / other / gripper)
3. per depth   condition (ideal, stereo; with --dynamic: all frames = "stale" and post-push frames = "update"):
   a. input    back-projected points within workspace_m of the target, gripper pixels dropped, scenario A's
               see-through cleaning; the target's points (2 mm) are GraspGenX's input
   b. grasps   GraspGenX (robotiq_2f_85, 1000 diffusion + 50 OBB), approach cone, 100 most confident
   c. maps     same point budget: uniform 5 mm, contact ROI (pad boxes + 2 cm at the 10 most confident candidates
               that pass on the uniform map), shifted contact ROI (control), approach ROI (swept open gripper of the
               top 3), and the 2 mm reference (not budget-matched). Map points take the label of the nearest input
               point
   d. rules    per candidate, straight swept clearance of the open gripper (hull boxes) to the map's non-target
               points: R0 every non-target point ≥ 2 mm (smoke rule); R1 support points (what objects rest on)
               only ≥ −5 mm; R2 R1 and the swept volume observed (< 1 cm³ in space no view has seen, the target's
               own shadow excepted; ia3r.gpu.swept_unknown, from the depth images, the same for every map)
   e. choose   per map × rule, the most confident candidate that passes (none: abstain = failure); also the true
               surfaces (R0, R1) and no planning (most confident candidate)
   f. execute  every distinct choice in physics: approach, close, lift (shelf: lift 3 cm and pull out 20 cm)
               [, carry to the tray]; lifted = both pads on the target, carried ≥ 8 cm

Writes <output>/scenes.csv, decisions.csv, summary.md, per scene <output>/scenes/<id>.json (+ overview.png for
the first few per family).

    uv run --group sim --group gpu python scripts/harder_study.py --scenes 100 --jobs 8
    uv run --group sim --group gpu python scripts/harder_study.py --family clutter --scenes 30 --dynamic
"""

# ruff: noqa: B023 - the helpers defined inside the per-condition loop are only called within that iteration
import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scenario_smoke import FAMILIES, backproject, load_config, voxel_down  # noqa: E402

MAPS = ("uniform", "contact", "shifted_contact", "approach", "reference")
# --roi-variants: more ways to place the same-budget ROI (12/22 follow-up), all checked with rule R2 only
VARIANT_MAPS = (
    "uniform",
    "contact",
    "contact_k3",
    "contact_k30",
    "fingertip",
    "approach",
    "uncertain",
    "shifted_contact",
    "reference",
)
RULES = ("R0", "R1", "R2")
PORT = 47021


def setup_worker(gl, slots):
    os.environ["MUJOCO_GL"] = gl
    if gl == "osmesa":
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    sys.path.insert(0, str(ROOT / "src"))
    from ia3r import gpu

    gpu.share(slots)


def labels_of(seg, target, support):
    from ia3r import gpu

    out = np.full(seg.shape, gpu.OTHER, dtype=np.int8)
    out[seg == ""] = gpu.NONE
    out[seg == "gripper"] = gpu.NONE
    out[np.isin(seg, list(support))] = gpu.SUPPORT
    out[seg == target] = gpu.TARGET
    return out


def shift_along(poses, distance):
    """Poses moved ``distance`` along their own approach (z) axis."""
    out = np.array(poses, dtype=float, copy=True)
    out[:, :3, 3] += out[:, :3, 2] * distance
    return out


def angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.asarray(a) @ np.asarray(b), -1, 1)))


def overview(scene, centre, path, size=(640, 400)):
    """External view of the settled scene (free camera looking at the target)."""
    import mujoco
    from matplotlib import pyplot as plt

    renderer = mujoco.Renderer(scene.model, size[1], size[0])
    cam = mujoco.MjvCamera()
    cam.lookat[:] = centre
    cam.distance, cam.azimuth, cam.elevation = 0.75, 200.0, -35.0
    scene.set_ee(np.array([[1, 0, 0, 0.55], [0, 1, 0, 0], [0, 0, 1, 1.2], [0, 0, 0, 1.0]]))
    renderer.update_scene(scene.data, camera=cam)
    plt.imsave(path, renderer.render())
    renderer.close()


def run_scene(job):
    """One scene, every condition, map, rule and execution. Returns (scene row, decision rows)."""
    import cv2
    from droid_fusion.depth import OpenCVStereo, StereoCalibration
    from scipy.spatial import cKDTree

    from ia3r import gpu, graspgenx
    from ia3r import scenes as Y
    from ia3r.decisions import GripperBody, horizontal_lateral, shift_poses
    from ia3r.frames import View
    from ia3r.roi import PoseBoxes
    from ia3r.sampling import adaptive_map, choose_voxels, uniform_map

    cv2.setNumThreads(2)
    family, index, cfg, opts = job["family"], job["index"], job["cfg"], job["opts"]
    began = time.time()
    st = cfg["study"]
    rule, fam = st["rules"], cfg["families"][family]
    rng = np.random.default_rng(
        [cfg["seed"], 7, FAMILIES.index(family), int(opts["pick_place"]), int(opts["dynamic"]), index]
    )
    cfg = dict(cfg, _pick_place=opts["pick_place"])
    scene, info = Y.sample(rng, family, cfg, cfg["menagerie"])
    tgt = scene.target.name
    support = set(fam["support_parts"])
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
    _, rotation = Y.approach_frame(rng, fam, cfg)
    poses = Y.observation_poses(rng, centre, rotation, cfg["observe"])
    direction = np.array([1.0, 0, 0]) if fam["approach"] == "front" else np.array([0, 0, -1.0])
    sid = f"{family}{job['tag']}_{index:03d}"
    if job["overview"]:
        overview(scene, centre, Path(opts["output"]) / "scenes" / f"{sid}_overview.png")

    # 2. observe
    stereo = OpenCVStereo(
        StereoCalibration(scene.k, scene.k, cfg["camera"]["baseline_m"], tuple(cfg["camera"]["size"]), np.eye(4), {}),
        opts["stereo"],
    )
    event = int(round(cfg["dynamic"]["event_fraction"] * len(poses))) if opts["dynamic"] else None
    frames = {c: [] for c in ("ideal", "stereo")}
    wrist = []
    for i, pose in enumerate(poses):
        if i == event:
            Y.push(rng, scene, cfg["dynamic"])
        rgb, depth, pair = scene.render(pose, stereo="stereo" in st["conditions"])
        seg = scene.segment(pose)
        lab = labels_of(seg, tgt, support)
        cam = scene.camera_pose(pose)
        keep = seg != "gripper"
        ok = np.isfinite(depth) & (depth > 0) & (depth < cfg["camera"]["max_depth_m"]) & keep
        frames["ideal"].append(View(i, rgb, np.where(ok, depth, np.nan).astype(np.float32), ok, scene.k, cam))
        if pair is not None:
            r = stereo.frame(pair, i)
            ok = r.valid_mask & keep
            frames["stereo"].append(View(i, r.rgb, np.where(ok, r.depth_m, np.nan).astype(np.float32), ok, r.k, cam))
        frames.setdefault("labels", []).append(lab)
        # background (no surface within max_depth: the sim has no floor or walls beyond the table) counts as seen
        # free up to max_depth in the free-space test, as a real room's floor and walls would be measured
        frames.setdefault("background", []).append(seg == "")
        if i in (0, len(poses) - 1):
            wrist.append(rgb)
    if job["overview"]:
        from matplotlib import pyplot as plt

        for name, image in zip(("first", "last"), wrist, strict=False):
            plt.imsave(Path(opts["output"]) / "scenes" / f"{sid}_wrist_{name}.jpg", image[::2, ::2])
    state = scene.snapshot()  # executions start from the scene as it is after the observation
    centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)  # moved if pushed

    # truth (current state), within the workspace
    truth, owner = scene.true_surface(cfg["truth"]["spacing_m"])
    near = np.linalg.norm(truth - centre, axis=1) < st["workspace_m"]
    truth, owner = truth[near], owner[near]
    t_support = np.isin(owner, list(support))
    t_other = (owner != tgt) & ~t_support
    body = GripperBody(scene.hull_boxes(cfg["grasp"]["body_slab_m"]))
    travel, reach = cfg["execute"]["pregrasp_m"], rule["reach_m"]
    lattice = gpu.body_lattice(body.parts, travel, rule["lattice_m"])
    pad_half = np.asarray([0.022, 0.085, 0.0375]) / 2  # pad box (scenario A labels), centred on the pinch point
    pinch = np.array([0.0, 0.0, 0.1583])
    client = graspgenx.Client(opts["port"])

    conditions = [(c, list(range(len(poses)))) for c in st["conditions"]]
    if opts["dynamic"]:
        frames_of = dict(stale=list(range(len(poses))), update=list(range(event, len(poses))))
        conditions = [(f"{c}_{policy}", frames_of[policy]) for c in st["conditions"] for policy in ("stale", "update")]
    scene_row = dict(
        scene=sid,
        family=family,
        index=index,
        target=info["target"],
        objects=len(info["objects"]),
        object_names=";".join(info["objects"]),
        pick_place=opts["pick_place"],
        dynamic=opts["dynamic"],
        truth_points=len(truth),
        unseen_max=rule["unseen_max"],
        entry_m=travel,
    )
    rows, executed = [], {}
    for condition, used in conditions:
        depth_kind = condition.split("_")[0]
        views = [frames[depth_kind][i] for i in used]
        labs = [frames["labels"][i] for i in used]
        xyz, lab, src = [], [], []
        for v, la in zip(views, labs, strict=True):
            p = backproject(v.depth, v.valid, v.k, v.pose)
            xyz.append(p)
            lab.append(la[v.valid])
            src.append(np.full(len(p), v.observation))
        xyz, lab, src = np.concatenate(xyz), np.concatenate(lab), np.concatenate(src)
        inside = np.linalg.norm(xyz - centre, axis=1) < st["workspace_m"]
        xyz, lab, src = xyz[inside], lab[inside], src[inside]
        s = st["see_through"]
        with gpu.slot():
            keep, _, _ = gpu.see_through(xyz, src, views, None, s["margin_m"], s["min_views"], s["gap"])
        xyz, lab = xyz[keep], lab[keep]
        target_cloud = voxel_down(xyz[lab == gpu.TARGET], 0.002)
        c_row = {f"{condition}_input_points": len(xyz), f"{condition}_target_points": len(target_cloud)}
        scene_row.update(c_row)
        if len(target_cloud) < 100:
            scene_row[f"{condition}_status"] = "target barely observed"
            for planner in (*(VARIANT_MAPS if opts.get("roi_variants") else MAPS), "truth", "top"):
                for r in RULES:
                    rows.append(
                        dict(
                            scene=sid,
                            family=family,
                            condition=condition,
                            planner=planner,
                            rule=r,
                            abstain=True,
                            lifted=False,
                            clean=False,
                            observed=False,
                        )
                    )
            continue
        c = st["candidates"]
        try:
            out = client.generate({"t": target_cloud}, num_grasps=c["num_grasps"], topk=-1, seed=index)["t"]
        except RuntimeError as exc:  # GraspGenX drops outliers and may end up under its 100-point minimum
            if "at least 100 object points" not in str(exc):
                raise
            out = None
        if out is None:
            scene_row[f"{condition}_status"] = "target barely observed"
            for planner in (*(VARIANT_MAPS if opts.get("roi_variants") else MAPS), "truth", "top"):
                for r in RULES:
                    rows.append(
                        dict(
                            scene=sid,
                            family=family,
                            condition=condition,
                            planner=planner,
                            rule=r,
                            abstain=True,
                            lifted=False,
                            clean=False,
                            observed=False,
                        )
                    )
            continue
        cone = angle_deg(out["poses"][:, :3, 2], direction) <= fam["cone_deg"]
        order = np.flatnonzero(cone)  # already sorted by confidence
        if c["keep"] > 0:
            order = order[: c["keep"]]
        cands, conf = out["poses"][order], out["conf"][order]
        scene_row.update(
            {
                f"{condition}_generated": len(out["poses"]),
                f"{condition}_in_cone": int(cone.sum()),
                f"{condition}_candidates": len(cands),
            }
        )
        if not len(cands):
            scene_row[f"{condition}_status"] = "no candidate in the approach cone"
            for planner in (*(VARIANT_MAPS if opts.get("roi_variants") else MAPS), "truth", "top"):
                for r in RULES:
                    rows.append(
                        dict(
                            scene=sid,
                            family=family,
                            condition=condition,
                            planner=planner,
                            rule=r,
                            abstain=True,
                            lifted=False,
                            clean=False,
                            observed=True,
                        )
                    )
            continue
        # --deep: every candidate also pushed 1, 2, 3 cm further along its approach (study.deep_m); allp holds
        # depth-major variants (index = variant · K + candidate), the first K are the candidates themselves
        K = len(cands)
        depths = st["deep_m"] if opts.get("deep") else [0.0]
        allp = np.concatenate([shift_along(cands, d) for d in depths]) if len(depths) > 1 else cands
        with gpu.slot():
            gt_other = gpu.swept_clearance(body.parts, allp, truth[t_other], travel, reach)
            gt_support = gpu.swept_clearance(body.parts, allp, truth[t_support], travel, reach)
            far = cfg["camera"]["max_depth_m"]
            depth_views = [
                (np.where(frames["background"][v.observation], far, v.depth), la, v.k, v.pose)
                for v, la in zip(views, labs, strict=True)
            ]
            unknown = gpu.swept_unknown(allp, lattice, depth_views, rule["near_m"])
            # ablation: the 100 most confident of all 1050, without the approach cone
            plain = out["poses"][:100]
            p_other = gpu.swept_clearance(body.parts, plain, truth[t_other], travel, reach)
            p_sup = gpu.swept_clearance(body.parts, plain, truth[t_support], travel, reach)
        scene_row[f"{condition}_nocone_truth_R1"] = int(
            ((p_other >= rule["margin_m"]) & (p_sup >= -rule["support_allow_m"])).sum()
        )
        scene_row[f"{condition}_nocone_n"] = len(plain)
        truth_ok = dict(
            R0=np.minimum(gt_other, gt_support) >= rule["margin_m"],
            R1=(gt_other >= rule["margin_m"]) & (gt_support >= -rule["support_allow_m"]),
        )
        truth_ok["R2"] = truth_ok["R1"]
        unseen = unknown.sum(axis=1) / len(lattice)  # share of the swept volume no view has seen
        observed_ok = unseen <= rule["unseen_max"]

        def verdicts(points, labels):
            with gpu.slot():
                other = gpu.swept_clearance(body.parts, allp, points[labels == gpu.OTHER], travel, reach)
                sup = gpu.swept_clearance(body.parts, allp, points[labels == gpu.SUPPORT], travel, reach)
            r0 = np.minimum(other, sup) >= rule["margin_m"]
            r1 = (other >= rule["margin_m"]) & (sup >= -rule["support_allow_m"])
            return dict(R0=r0, R1=r1, R2=r1 & observed_ok), other, sup

        # maps
        budget = st["budget"]
        maps = dict(uniform=uniform_map(xyz, np.zeros_like(xyz, dtype=np.uint8), budget["uniform_voxel_m"]))
        tree = cKDTree(xyz)
        label_of = lambda mp: lab[tree.query(mp.xyz, workers=2)[1]]  # noqa: E731
        coarse, c_other, c_sup = verdicts(maps["uniform"].xyz, label_of(maps["uniform"]))
        ranked = list(np.flatnonzero(coarse["R2"][:K])) + list(np.flatnonzero(~coarse["R2"][:K]))
        top = np.array(ranked[: st["rois"]["top_k"]])
        half = pad_half + st["rois"]["contact_margin_m"]
        grow = st["rois"]["approach_margin_m"]
        lead = cands[top[0]]
        lateral = horizontal_lateral(
            lead[:3, :3] @ pinch + lead[:3, 3] - lead[:3, 2] * travel, lead[:3, :3] @ pinch + lead[:3, 3], lead[:3, 0]
        )
        rois = dict(
            contact=PoseBoxes(cands[top], pinch - half, pinch + half),
            shifted_contact=PoseBoxes(
                shift_poses(cands[top], st["rois"]["shift_m"] * lateral), pinch - half, pinch + half
            ),
            approach=PoseBoxes(
                cands[top[: st["rois"]["approach_k"]]], body.lo - [grow, grow, travel + grow], body.hi + grow
            ),
        )
        if opts.get("roi_variants"):
            ro = st["rois"]
            for k in ro["top_k_variants"]:
                rois[f"contact_k{k}"] = PoseBoxes(cands[np.array(ranked[:k])], pinch - half, pinch + half)
            # fingertip: last 1.2 cm of the pads to 1.5 cm beyond the tips (where pads meet supports / neighbours)
            tip_z = pinch[2] + pad_half[2]
            m = ro["tip_margin_m"]
            rois["fingertip"] = PoseBoxes(
                cands[top],
                np.array([-pad_half[0] - m, -pad_half[1] - 0.011 - m, tip_z - 0.012 - m]),
                np.array([pad_half[0] + m, pad_half[1] + 0.011 + m, tip_z + 0.015 + m]),
            )
            # uncertain: candidates whose uniform-map verdict sits within one voxel of the threshold, by confidence
            band = ro["uncertain_band_m"]
            unsure = (
                (np.abs(c_other[:K] - rule["margin_m"]) < band) | (np.abs(c_sup[:K] + rule["support_allow_m"]) < band)
            ) & observed_ok[:K]
            pick = np.flatnonzero(unsure)[: st["rois"]["top_k"]]
            scene_row[f"{condition}_uncertain_n"] = int(unsure.sum())
            rois["uncertain"] = PoseBoxes(cands[pick if len(pick) else top], pinch - half, pinch + half)
        target_n = len(maps["uniform"])
        with gpu.slot():
            insides = {n: gpu.pose_boxes_contains(rois[n], xyz) for n in rois}
            counter = gpu.VoxelCounter(xyz)
            inner, solutions, _ = choose_voxels(
                xyz,
                insides,
                target_n,
                budget["inner_voxel_candidates_m"],
                budget["max_outer_voxel_m"],
                budget["tolerance"],
                counter=counter,
            )
            del counter
        rgb0 = np.zeros_like(xyz, dtype=np.uint8)
        for n in rois:
            sol = solutions[n]
            maps[n] = adaptive_map(xyz, rgb0, insides[n], sol["inner_voxel_m"], sol["outer_voxel_m"], n)
        maps["reference"] = uniform_map(xyz, rgb0, budget["reference_voxel_m"])
        scene_row.update(
            {
                f"{condition}_budget": target_n,
                f"{condition}_inner_mm": inner * 1000,
                f"{condition}_unknown_blocked": int((~observed_ok).sum()),
                **{f"{condition}_{n}_points": len(maps[n]) for n in maps},
                **{f"{condition}_{n}_outer_mm": solutions[n]["outer_voxel_m"] * 1000 for n in rois},
                **{f"{condition}_{n}_feasible_budget": bool(solutions[n]["feasible"]) for n in rois},
                **{f"{condition}_truth_{r}": int(truth_ok[r].sum()) for r in ("R0", "R1")},
            }
        )

        def run(choice):
            key = (condition, int(choice))
            if key not in executed:
                place = cfg["pick_place"] if opts["pick_place"] else None
                retreat = cfg["execute"]["shelf_retreat_m"] if fam["approach"] == "front" else None
                executed[key] = scene.execute(state, poses[0], allp[choice], cfg, place=place, retreat=retreat)
            return executed[key]

        def deepest(ok):
            """The most confident candidate that passes, pushed as deep as it keeps passing (contiguous variants)."""
            base = np.flatnonzero(ok[:K])
            if not len(base):
                return None
            best = int(base[0])
            for v in range(1, len(depths)):
                if not ok[v * K + base[0]]:
                    break
                best = v * K + int(base[0])
            return best

        def record(planner, r, ok, extra, deep=False):
            if deep:
                choice = deepest(ok)
            else:
                ok = ok[:K]
                choice = int(np.flatnonzero(ok)[0]) if ok.any() else None
            row = dict(
                scene=sid,
                family=family,
                condition=condition,
                planner=planner,
                rule=r,
                observed=True,
                abstain=choice is None,
                feasible=int(ok[:K].sum()),
                choice=choice,
                depth_mm=None if choice is None else depths[choice // K] * 1000,
                **extra,
            )
            if choice is None:
                row.update(lifted=False, clean=False)
            else:
                res = run(choice)
                hits = [h for h in res["approach_contacts"] if h != tgt and h not in support]
                row.update(
                    lifted=res["lifted"],
                    approach_hit=bool(hits),
                    hits=";".join(hits),
                    clean=bool(res["lifted"] and not hits),
                    placed=res.get("placed"),
                    chosen_true_ok=bool(truth_ok.get(r, truth_ok["R1"])[choice]),
                    chosen_true_clearance_mm=float(gt_other[choice] * 1000),
                    chosen_true_support_mm=float(gt_support[choice] * 1000),
                    chosen_conf=float(conf[choice % K]),
                    chosen_unseen=float(unseen[choice]),
                )
            rows.append(row)

        verdict_dump = {}
        for name, mp in maps.items():
            ok, other, sup = verdicts(mp.xyz, label_of(mp))
            verdict_dump |= {f"{name}_other": other, f"{name}_support": sup}
            for r in ("R2",) if opts.get("roi_variants") else RULES:
                t, o = truth_ok[r][:K], ok[r][:K]
                record(
                    name,
                    r,
                    ok[r],
                    dict(
                        false_free=float(np.mean(o & ~t)),
                        false_blocked=float(np.mean(~o & t)),
                        agree=float(np.mean(o == t)),
                        clearance_err_mm=float(
                            np.median(np.abs(np.minimum(other[:K], reach) - np.minimum(gt_other[:K], reach))) * 1000
                        ),
                    ),
                )
                if len(depths) > 1 and r in ("R1", "R2"):
                    t, o = truth_ok[r][K:], ok[r][K:]
                    record(
                        f"{name}+deep",
                        r,
                        ok[r],
                        dict(false_free=float(np.mean(o & ~t)), false_blocked=float(np.mean(~o & t))),
                        deep=True,
                    )
        for r in ("R0", "R1"):
            record("truth", r, truth_ok[r], {})
            if len(depths) > 1 and r == "R1":
                record("truth+deep", r, truth_ok[r], {}, deep=True)
        record("top", "none", np.ones(len(allp), dtype=bool), {})
        if opts.get("save_candidates"):
            np.savez_compressed(
                Path(opts["output"]) / "scenes" / f"{sid}_{condition}.npz",
                cands=allp,
                conf=conf,
                gt_other=gt_other,
                gt_support=gt_support,
                unknown=unknown,
                lattice=len(lattice),
                target_cloud=target_cloud,
                top=top,
                obs_dir=rotation[:, 2],
                **verdict_dump,
            )
    scene_row.update(executions=len(executed), seconds=round(time.time() - began, 1))
    scene.close()
    return scene_row, rows


def safe(job):
    for attempt in range(4):
        try:
            return run_scene(job)
        except Exception as exc:  # one bad scene must not stop the study
            if "out of memory" in repr(exc) and attempt < 3:  # another worker held the GPU memory: wait, retry
                import torch

                torch.cuda.empty_cache()
                time.sleep(10 * (attempt + 1))
                continue
            return dict(
                scene=f"{job['family']}{job['tag']}_{job['index']:03d}",
                family=job["family"],
                error=repr(exc),
                trace=traceback.format_exc(),
            ), []


def mean(values):
    values = [float(v) for v in values if v is not None and v == v]
    return sum(values) / len(values) if values else float("nan")


def summarize(scenes, rows, path):
    errors = sum(1 for s in scenes if s.get("error"))
    lines = [f"# Harder scenarios · map comparison ({len(scenes)} scenes, {errors} errors)", ""]
    groups = {}
    for r in rows:
        groups.setdefault(r["condition"], {}).setdefault((r["family"], r["planner"], r["rule"]), []).append(r)
    for cond, by in groups.items():
        lines += [
            f"## {cond}",
            "",
            "| family | planner | rule | n | abstain | lifted | clean | approach hit | false free | false blocked |",
            "|" + " --- |" * 10,
        ]
        for (fam, planner, r), g in sorted(by.items()):
            f = lambda k: mean(x.get(k) for x in g)  # noqa: E731
            lines.append(
                f"| {fam} | {planner} | {r} | {len(g)} | {f('abstain'):.2f} | {f('lifted'):.2f} | "
                f"{f('clean'):.2f} | {f('approach_hit'):.2f} | {f('false_free'):.3f} | "
                f"{f('false_blocked'):.3f} |"
            )
        lines.append("")
    path.write_text("\n".join(lines))


def main():
    from ia3r.config import default_jobs

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "harder_scenarios.yaml")
    parser.add_argument("--family", default="all", choices=[*FAMILIES, "all"])
    parser.add_argument("--scenes", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--pick-place", action="store_true")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument(
        "--jobs", type=int, default=default_jobs(8), help="worker processes (default: as many as fit in RAM, at most 8)"
    )
    parser.add_argument("--gpu-slots", type=int, default=1)
    parser.add_argument("--overviews", type=int, default=3, help="overview images for the first N scenes per family")
    parser.add_argument("--no-candidates", action="store_true", help="do not keep per-candidate arrays")
    parser.add_argument("--num-grasps", type=int, help="override study.candidates.num_grasps (GraspGenX samples)")
    parser.add_argument("--keep", type=int, help="override study.candidates.keep (-1: every candidate in the cone)")
    parser.add_argument(
        "--deep",
        action="store_true",
        help="add '<map>+deep' planners: push the chosen candidate "
        "as far along its approach (study.deep_m) as the map still allows",
    )
    parser.add_argument(
        "--roi-variants", action="store_true", help="compare more ROI placements (VARIANT_MAPS), rule R2 only"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    st = cfg["study"]
    for key in ("num_grasps", "keep"):
        if getattr(args, key) is not None:
            st["candidates"][key] = getattr(args, key)
    tag = ("_pp" if args.pick_place else "") + ("_dyn" if args.dynamic else "")
    output = args.output or ROOT / st["output"] / (tag.strip("_") or "base")
    (output / "scenes").mkdir(parents=True, exist_ok=True)
    baseline = yaml.safe_load((ROOT / "configs" / "baseline_scenario_a.yaml").read_text())
    opts = dict(
        pick_place=args.pick_place,
        dynamic=args.dynamic,
        output=str(output),
        port=PORT,
        stereo=baseline["stereo"],
        save_candidates=not args.no_candidates,
        deep=args.deep,
        roi_variants=args.roi_variants,
    )
    families = FAMILIES if args.family == "all" else (args.family,)
    jobs = [
        dict(family=f, index=i, cfg=cfg, opts=opts, tag=tag, overview=i - args.start < args.overviews)
        for i in range(args.start, args.start + args.scenes)
        for f in families
    ]
    done = {p.stem for p in (output / "scenes").glob("*.json") if "error" not in json.loads(p.read_text())["scene"]}
    jobs = [j for j in jobs if f"{j['family']}{tag}_{j['index']:03d}" not in done]
    print(f"{len(jobs)} scenes to run ({len(done)} done) → {output}", flush=True)

    sys.path.insert(0, str(ROOT / "src"))
    from ia3r import gpu, graspgenx

    g = cfg["graspgenx"]
    ctx = multiprocessing.get_context("spawn")
    slots = ctx.Semaphore(args.gpu_slots)
    began = time.time()
    with graspgenx.Server(
        PORT,
        python=g["python"],
        device=gpu.DEVICE,
        gripper=g["gripper"],
        planner=g["planner"],
        num_grasps=st["candidates"]["num_grasps"],
        topk=-1,
        log=output / "graspgenx.log",
    ):
        with ProcessPoolExecutor(
            args.jobs, mp_context=ctx, initializer=setup_worker, initargs=(cfg["render"]["gl"], slots)
        ) as pool:
            futures = [pool.submit(safe, j) for j in jobs]
            for n, fut in enumerate(as_completed(futures), 1):
                scene_row, rows = fut.result()
                (output / "scenes" / f"{scene_row['scene']}.json").write_text(
                    json.dumps(dict(scene=scene_row, rows=rows), default=float)
                )
                print(
                    f"[{n}/{len(jobs)} {time.time() - began:.0f}s] {scene_row['scene']} "
                    f"{scene_row.get('error') or scene_row.get('seconds')}",
                    flush=True,
                )
    collect(output)


def write_csv(path, rows):
    import csv

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def collect(output):
    scenes, rows = [], []
    for p in sorted((output / "scenes").glob("*.json")):
        d = json.loads(p.read_text())
        scenes.append(d["scene"])
        rows += d["rows"]
    write_csv(output / "scenes.csv", scenes)
    write_csv(output / "decisions.csv", rows)
    summarize(scenes, rows, output / "summary.md")


if __name__ == "__main__":
    main()
