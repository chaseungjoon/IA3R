"""Uniform vs ROI maps at a matched budget in simulation with known geometry (PLAN.md §8.3 step 6).

Per scene (configs/scenario_a_sim.yaml, seeded):
1. scene     a utensil crock with one free target tool and static neighbours, settled in MuJoCo
2. grasp     true handle grasp; nominal grasp = true + detector-like noise (what an ROI may use)
3. observe   wrist stereo frames from a random start to the nominal pregrasp; depth per condition: the rendered
             axial depth (ideal) or SGBM on the rendered pair with the DROID baseline settings (stereo)
4. input     the comparison's cleaning: fingertip silhouette, 3D self filter, free-space (see-through) check
5. maps      uniform 5 mm (the budget), 2 mm reference, contact ROI (pad box at the nominal grasp + margin),
             approach ROI (open envelope along the nominal descent + margin), both shifted sideways as controls
6. metrics   against the true box surfaces: completeness / accuracy in the descent region and around the true
             pads; swept clearance of every planner candidate vs the truth (false free / false blocked); handle
             width between the pads at the nominal grasp
7. planner   the same planner on every map (+ the true surfaces, + no planning = nominal), each choice executed
             in physics: success = lifted with both pads on the target; clean = also no contact with anything
             else on the way in and the target not pushed

Writes maps.csv (scene × condition × map), scenes.csv, summary.md and figures/, and per scene the candidate-level
checks (candidates/scene_NNN.npz) that scripts/diagnose_scenario_a_abstention.py reads.

With torch + CUDA or Apple MPS (uv sync --group gpu) the swept clearance, closing check, voxel budget search and
free-space check run on the GPU (ia3r.gpu, checked against the CPU in tests/test_gpu.py); --cpu forces the CPU path.
SGBM stays on the CPU.

    uv sync --group sim --group gpu
    uv run python scripts/simulate_scenario_a.py --jobs 12
"""

import argparse
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from ia3r import gpu  # noqa: E402
from ia3r.artifacts import save_csv, save_json  # noqa: E402
from ia3r.config import default_jobs  # noqa: E402
from ia3r.decisions import (  # noqa: E402
    GripperBody,
    choose_grasp,
    closing_check,
    gap_width,
    grasp_candidates,
    horizontal_lateral,
    shift_poses,
)
from ia3r.frames import View, see_through  # noqa: E402
from ia3r.roi import PoseBoxes  # noqa: E402
from ia3r.sampling import adaptive_map, choose_voxels, uniform_map  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_scenario_a_roi import fuse  # noqa: E402

ROIS = ("contact", "shifted_contact", "approach", "shifted_approach")
MAPS = ("uniform", *ROIS, "reference")
PLANNERS = (*MAPS, "truth", "nominal")
LABELS = dict(
    uniform="uniform 5 mm",
    contact="contact ROI",
    shifted_contact="shifted contact",
    approach="approach ROI",
    shifted_approach="shifted approach",
    reference="2 mm reference",
    truth="true surfaces",
    nominal="nominal (no planning)",
)
PARTS = ("descent", "contact")
PAD_KEY = dict(strict="on_pads", zone="on_pads_zone")  # closing-check pad rules (ia3r.decisions.closing_check)


def rule_names(cfg):
    return cfg["grasp"].get("pad_rules", ["strict"])


def arm_name(condition, rule):
    """Rows are grouped by depth condition and pad rule; the strict rule keeps the plain condition name."""
    return condition if rule == "strict" else f"{condition}+{rule}"


def arms(cfg):
    return [arm_name(c, r) for r in rule_names(cfg) for c in cfg["depth"]]


def along(pose, distance):
    """``pose`` moved ``distance`` along its own z axis."""
    out = pose.copy()
    out[:3, 3] += pose[:3, 2] * distance
    return out


def rotz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def handle_grasp(top, axis, across, depth, tcp):
    """Flange pose with the pad centre ``depth`` below the handle top, approaching along −axis, closing across."""
    z, y = -axis, across
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((np.cross(y, z), y, z))
    pose[:3, 3] = top - axis * depth - z * tcp
    return pose


def noisy(rng, grasp, prior, tcp):
    """Detector-like nominal grasp: pad centre offset (⊥ and along the approach) and yaw about the approach."""
    r = grasp[:3, :3]
    pad = r @ [0, 0, tcp] + grasp[:3, 3]
    pad = pad + r @ [*rng.normal(0, prior["position_sigma_m"], 2), rng.normal(0, prior["depth_sigma_m"])]
    pose = np.eye(4)
    pose[:3, :3] = r @ rotz(np.radians(rng.normal(0, prior["yaw_sigma_deg"])))
    pose[:3, 3] = pad - pose[:3, 2] * tcp
    return pose


def observation_poses(rng, pregrasp, observe, interpolate):
    """Straight wrist path from a random start (back along the approach, sideways, yawed) to the pregrasp."""
    r = pregrasp[:3, :3]
    phi = rng.uniform(0, 2 * np.pi)
    start = np.eye(4)
    start[:3, :3] = r @ rotz(np.radians(rng.uniform(-observe["yaw_deg"], observe["yaw_deg"])))
    start[:3, 3] = pregrasp[:3, 3] - r[:, 2] * observe["back_m"] + r @ [np.cos(phi), np.sin(phi), 0] * observe["side_m"]
    return interpolate(start, pregrasp, observe["frames"])


def true_surface(boxes, spacing, centre, radius, surface):
    """Dense true surface points within ``radius`` of ``centre`` and the owner name of each."""
    xyz, owner = [], []
    for box in boxes:
        if np.linalg.norm(box.centre - centre) - np.linalg.norm(box.half) > radius:
            continue
        p = surface(box, spacing)
        p = p[np.linalg.norm(p - centre, axis=1) <= radius]
        xyz.append(p)
        owner += [box.name] * len(p)
    return np.concatenate(xyz).astype(np.float32), np.array(owner)


def assess(xyz, poses, body, travel, reach, closing, target=None, use_gpu=False):
    """Per candidate: swept clearance vs all points (capped at ``reach``) and the closing check: enough region
    points, pads meet the outermost ones, one cluster. With a ``target`` mask (truth): also the clearance vs the
    non-target points and whether the region holds target points only. On the GPU the closing check also returns
    its intermediate values (outermost region / pad points, widest gap) for the abstention diagnosis."""
    if use_gpu:
        with gpu.slot():
            return _assess_gpu(np.asarray(xyz), poses, body, travel, reach, closing, target)
    out = {k: [] for k in ("clearance", "points", "on_pads", "on_pads_zone", "single", "other_clearance", "on_target")}
    others, own = (xyz, None) if target is None else (xyz[~target], xyz[target])
    for pose in poses:
        if target is None:
            out["clearance"].append(body.swept_clearance(pose, xyz, travel, reach))
        else:
            other = body.swept_clearance(pose, others, travel, reach)
            out["clearance"].append(min(other, body.swept_clearance(pose, own, travel, reach)))
            out["other_clearance"].append(other)
        inside, on_pads, single = closing_check(pose, xyz, *closing)
        out["points"].append(len(inside))
        out["on_pads"].append(on_pads)
        out["on_pads_zone"].append(closing_check(pose, xyz, *closing, zone=True)[1])
        out["single"].append(single)
        if target is not None:
            out["on_target"].append(bool(len(inside)) and bool(target[inside].all()))
    return {k: np.array(v) for k, v in out.items() if v}


def _assess_gpu(xyz, poses, body, travel, reach, closing, target):
    if target is None:
        out = dict(clearance=gpu.swept_clearance(body.parts, poses, xyz, travel, reach))
    else:
        other = gpu.swept_clearance(body.parts, poses, xyz[~target], travel, reach)
        own = gpu.swept_clearance(body.parts, poses, xyz[target], travel, reach)
        out = dict(clearance=np.minimum(other, own), other_clearance=other)
    c = gpu.closing(poses, xyz, *closing, label=target)
    if target is not None:
        c["on_target"] = c.pop("labelled")
    return out | c


def nearest_mm(query, target):
    if not len(query) or not len(target):
        return None
    return cKDTree(target).query(query, workers=1)[0] * 1000


def gpu_see_through(*args):
    with gpu.slot():
        return gpu.see_through(*args)


def build_maps(xyz, rgb, rois, budget, use_gpu=False):
    maps = dict(uniform=uniform_map(xyz, rgb, budget["uniform_voxel_m"], "uniform"))
    target = len(maps["uniform"])
    if use_gpu:
        with gpu.slot():
            insides = {name: gpu.pose_boxes_contains(rois[name], xyz) for name in ROIS}
            counter = gpu.VoxelCounter(xyz)
            inner, solutions, _ = choose_voxels(
                xyz,
                insides,
                target,
                budget["inner_voxel_candidates_m"],
                budget["max_outer_voxel_m"],
                budget["tolerance"],
                counter=counter,
            )
            del counter
    else:
        insides = {name: rois[name].contains(xyz) for name in ROIS}
        inner, solutions, _ = choose_voxels(
            xyz, insides, target, budget["inner_voxel_candidates_m"], budget["max_outer_voxel_m"], budget["tolerance"]
        )
    for name in ROIS:
        s = solutions[name]
        maps[name] = adaptive_map(
            xyz, rgb, insides[name], s["inner_voxel_m"], s["outer_voxel_m"], name, rois[name].describe()
        )
        maps[name].budget = dict(relative_error=(len(maps[name]) - target) / target, feasible=s["feasible"])
    maps["reference"] = uniform_map(xyz, rgb, budget["reference_voxel_m"], "reference")
    return maps, target, inner


def simulate(index, cfg, comparison, baseline, settings, envelope, use_gpu=False, output=None):
    import cv2
    from droid_fusion.depth import OpenCVStereo, StereoCalibration

    import ia3r.sim as S

    cv2.setNumThreads(1)
    began = time.time()
    rng = np.random.default_rng([cfg["seed"], index])
    g, m, phys = cfg["grasp"], cfg["metrics"], dict(cfg["physics"], pregrasp_m=cfg["grasp"]["pregrasp_m"])
    tcp = settings["tcp_offset_m"]
    scene, attempts = S.sample_scene(rng, cfg, cfg["menagerie"])
    state = scene.snapshot()
    top, axis, across = scene.handle()
    true = handle_grasp(top, axis, across, g["prior"]["depth_m"], tcp)
    nominal = noisy(rng, true, g["prior"], tcp)
    pregrasp = along(nominal, -g["pregrasp_m"])
    poses = observation_poses(rng, pregrasp, g["observe"], S.interpolate_poses)
    pad_nominal = nominal[:3, :3] @ [0, 0, tcp] + nominal[:3, 3]
    pad_true = true[:3, :3] @ [0, 0, tcp] + true[:3, 3]

    truth, owner = true_surface(scene.boxes(), cfg["truth"]["spacing_m"], pad_nominal, g["local_m"], S.box_surface)
    target = np.char.startswith(owner.astype(str), scene.target.name + "_")

    body = GripperBody(scene.hull_boxes(g["body_slab_m"]))
    candidates, params = grasp_candidates(
        nominal, *(g["candidates"][k] for k in ("yaw_deg", "x_m", "y_m", "depth_m")), tcp
    )
    nominal_index = int(np.flatnonzero(~params.any(axis=1))[0])
    pad_half = np.asarray(settings["pad_box_m"]) / 2
    pad_lo, pad_hi = np.array([0, 0, tcp]) - pad_half, np.array([0, 0, tcp]) + pad_half
    closing = (*np.asarray(g["closing_region"]), pad_lo, pad_hi, g["gap_m"], g["contact_tolerance_m"])
    gt = assess(truth, candidates, body, g["pregrasp_m"], m["reach_m"], closing, target, use_gpu)
    dump = {"params": params, "nominal_index": nominal_index, **{f"truth/{k}": v for k, v in gt.items()}}
    gt_clearance = gt["clearance"]
    # planner rule on the true surfaces (target-only region instead of the map's one-cluster test), per pad rule
    rules = rule_names(cfg)
    gt_closes = {r: (gt["points"] >= g["min_points"]) & gt[PAD_KEY[r]] & gt["on_target"] for r in rules}
    # truth graspability (validated against physics in step 6, strict pad rule): nothing but the target touched on
    # the way in, the pads close on target points only (contacts with the target's own top on the way in are
    # harmless)
    graspable = (gt["other_clearance"] >= 0) & (gt["points"] >= g["min_points"]) & gt["on_pads"] & gt["on_target"]
    widths = comparison["decisions"]["width_percentiles"]
    _, truth_width = gap_width(nominal, truth, pad_lo, pad_hi, widths)

    # observation: render once, depth per condition
    sf = comparison["self_filter"]
    shape = tuple(cfg["camera"]["size"][::-1])
    cleaning = GripperBody(comparison["gripper_body"])
    silhouette = cleaning.silhouette(scene.t_e_c, scene.k, shape, sf["silhouette_parts"], sf["grow_m"])
    stereo = OpenCVStereo(
        StereoCalibration(scene.k, scene.k, cfg["camera"]["baseline_m"], tuple(cfg["camera"]["size"]), np.eye(4), {}),
        baseline["stereo"],
    )
    views = {c: [] for c in cfg["depth"]}
    stereo_error = []
    for i, pose in enumerate(poses):
        rgb, depth, pair = scene.render(pose, stereo="stereo" in views)
        ideal = scene.ideal_view(i, pose, rgb, depth, cfg["camera"]["max_depth_m"])
        if "ideal" in views:
            views["ideal"].append(replace(ideal, valid=ideal.valid & ~silhouette))
        if "stereo" in views:
            r = stereo.frame(pair, i)
            views["stereo"].append(View(i, r.rgb, r.depth_m, r.valid_mask & ~silhouette, r.k, ideal.pose))
            both = r.valid_mask & ideal.valid
            stereo_error.append(np.abs(r.depth_m[both] - ideal.depth[both]))
    run = SimpleNamespace(ee_poses=poses)

    # ROIs and evaluation parts from the nominal grasp (true grasp only for the evaluation contact part)
    centre = np.array([0.0, 0.0, tcp])
    half = pad_half + comparison["rois"]["contact_margin_m"]
    descent = S.interpolate_poses(pregrasp, nominal, g["descent_poses"])
    grow = envelope["margin"]
    approach = PoseBoxes(descent, envelope["lo"] - grow, envelope["hi"] + grow)
    lateral = horizontal_lateral(descent[0, :3, :3] @ centre + descent[0, :3, 3], pad_nominal, nominal[:3, 0])
    shift = comparison["rois"]["shift_m"] * lateral
    rois = dict(
        contact=PoseBoxes(nominal[None], centre - half, centre + half),
        approach=approach,
        shifted_contact=PoseBoxes(shift_poses(nominal[None], shift), centre - half, centre + half),
        shifted_approach=PoseBoxes(shift_poses(descent, shift), approach.lo, approach.hi),
    )
    parts = dict(descent=approach, contact=PoseBoxes(true[None], centre - half, centre + half))
    truth_in = {part: parts[part].contains(truth) for part in PARTS}

    workspace, rows = baseline["roi"], baseline["mask_rows"]
    visible, rows_out, decisions = None, [], {}
    scene_row = dict(
        scene=index,
        attempts=attempts,
        handle_width_mm=scene.target.handle[0] * 1000,
        handle_thickness_mm=scene.target.handle[1] * 1000,
        lean_deg=float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))),
        nominal_offset_mm=float(np.linalg.norm(pad_nominal - pad_true) * 1000),
        nominal_yaw_deg=float(np.degrees(np.arccos(np.clip(nominal[:3, 1] @ true[:3, 1], -1, 1)))),
        truth_points=len(truth),
        truth_width_mm=None if truth_width is None else truth_width * 1000,
        graspable_candidates=int(graspable.sum()),
        nominal_graspable=bool(graspable[nominal_index]),
        nominal_true_clearance_mm=float(gt_clearance[nominal_index] * 1000),
        stereo_median_error_mm=float(np.median(np.concatenate(stereo_error)) * 1000) if stereo_error else None,
    )
    for condition in cfg["depth"]:
        frames = views[condition]
        xyz, rgb, self_fraction, see_fraction = fuse(
            lambda o, f=frames: f[o],
            run,
            list(range(len(frames))),
            workspace,
            rows,
            cleaning,
            sf["grow_m"],
            comparison["free_space"],
            gpu_see_through if use_gpu else see_through,
        )
        if condition == "ideal" or visible is None:
            visible = nearest_mm(truth, xyz) <= m["visible_mm"]
        maps, budget, inner = build_maps(xyz, rgb, rois, comparison["budget"], use_gpu)
        scene_row.update(
            {
                f"{condition}_input_points": len(xyz),
                f"{condition}_budget": budget,
                f"{condition}_inner_voxel_mm": inner * 1000,
                f"{condition}_self_filtered": self_fraction,
                f"{condition}_see_through": see_fraction,
            }
        )
        for name in PLANNERS:
            base = dict(scene=index, map=name)
            if name in MAPS:
                mp = maps[name]
                local = mp.xyz[np.linalg.norm(mp.xyz - pad_nominal, axis=1) <= g["local_m"]]
                a = assess(local, candidates, body, g["pregrasp_m"], m["reach_m"], closing, use_gpu=use_gpu)
                dump |= {f"{condition}/{name}/{k}": v for k, v in a.items()}
                clearance = a["clearance"]
                base.update(
                    points=len(mp),
                    budget_error=(len(mp) - budget) / budget,
                    inner_voxel_mm=mp.inner_voxel_m * 1000,
                    outer_voxel_mm=mp.outer_voxel_m * 1000,
                )
                for part in PARTS:
                    seen = truth[truth_in[part] & visible]
                    own = mp.xyz[parts[part].contains(mp.xyz)]
                    completeness, accuracy = nearest_mm(seen, mp.xyz), nearest_mm(own, truth)
                    base.update(
                        {
                            f"{part}_points": len(own),
                            f"{part}_visible_truth": len(seen),
                            f"{part}_completeness": None
                            if completeness is None
                            else float(np.mean(completeness <= m["within_mm"])),
                            f"{part}_accuracy_mm": None if accuracy is None else float(np.median(accuracy)),
                        }
                    )
                delta = (clearance - gt_clearance) * 1000
                free = clearance >= g["margin_m"]
                _, width = gap_width(nominal, local, pad_lo, pad_hi, widths)
                base.update(
                    clearance_abs_err_mm=float(np.median(np.abs(delta))),
                    clearance_over=float(np.mean(delta > m["flag_mm"])),
                    false_free=float(np.mean(free & (gt_clearance < 0))),
                    false_blocked=float(np.mean(~free & (gt_clearance >= g["margin_m"]))),
                    nominal_clearance_err_mm=float(delta[nominal_index]),
                    width_mm=None if width is None else width * 1000,
                    abs_width_err_mm=None if width is None or truth_width is None else abs(width - truth_width) * 1000,
                )
            for rule in rules:
                arm = arm_name(condition, rule)
                row = dict(base, condition=arm)
                if name in MAPS:
                    closes = (a["points"] >= g["min_points"]) & a[PAD_KEY[rule]] & a["single"]
                    row.update(closes_agree=float(np.mean(closes == gt_closes[rule])))
                    choice = choose_grasp(clearance, closes, params, g["margin_m"], g["clearance_cap_m"], g["tie_m"])
                elif name == "truth":
                    choice = choose_grasp(
                        gt_clearance, gt_closes[rule], params, g["margin_m"], g["clearance_cap_m"], g["tie_m"]
                    )
                else:
                    choice = nominal_index
                if choice is not None and choice not in decisions:
                    decisions[choice] = scene.execute(state, poses[-1], candidates[choice], phys)
                dump[f"{arm}/{name}/choice"] = -1 if choice is None else choice
                outcome = decisions.get(choice) if choice is not None else None
                row.update(
                    abstain=choice is None,
                    choice=choice,
                    choice_params=None if choice is None else "/".join(f"{v:g}" for v in params[choice]),
                    chosen_true_clearance_mm=None if choice is None else float(gt_clearance[choice] * 1000),
                    chosen_graspable=bool(choice is not None and graspable[choice]),
                )
                if outcome is None:
                    row.update(success=False, clean_success=False, approach_contact=False, pushed_mm=None, rise_mm=None)
                else:
                    contact = bool(outcome["approach_contacts"])
                    row.update(
                        success=outcome["success"],
                        approach_contact=contact,
                        approach_contacts=";".join(outcome["approach_contacts"]),
                        pushed_mm=outcome["pushed_m"] * 1000,
                        rise_mm=outcome["rise_m"] * 1000,
                        clean_success=bool(
                            outcome["success"] and not contact and outcome["pushed_m"] < phys["pushed_m"]
                        ),
                    )
                rows_out.append(row)
    scene_row["executions"] = len(decisions)
    scene_row["seconds"] = time.time() - began
    dump["graspable"] = graspable
    for k in ("success", "approach_contact", "pushed_m", "rise_m"):
        key = "approach_contacts" if k == "approach_contact" else k
        dump[f"executed/{k}"] = np.array(
            [[c, bool(o[key]) if k == "approach_contact" else o[key]] for c, o in sorted(decisions.items())],
            dtype=float,
        ).reshape(-1, 2)
    if output is not None:
        np.savez_compressed(Path(output) / "candidates" / f"scene_{index:03d}.npz", **dump)
    return scene_row, rows_out


def paired(rows, condition, metric, a, b, higher_better):
    """Scenes where planner/map ``a`` beats / loses to / ties ``b`` on ``metric`` (booleans count as 0/1)."""
    by = {(r["scene"], r["map"]): r.get(metric) for r in rows if r["condition"] == condition}
    scenes = sorted({r["scene"] for r in rows})
    diffs = np.array(
        [
            float(by[(s, a)]) - float(by[(s, b)])
            for s in scenes
            if by.get((s, a)) is not None and by.get((s, b)) is not None
        ]
    ) * (1 if higher_better else -1)
    win, loss = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
    p = binomtest(win, win + loss).pvalue if win + loss else None
    return dict(
        win=win,
        loss=loss,
        tie=len(diffs) - win - loss,
        mean=float(diffs.mean()) if len(diffs) else None,
        median=float(np.median(diffs)) if len(diffs) else None,
        p=p,
    )


GEOMETRY = [  # (column, label, higher is better)
    ("descent_completeness", "descent region: visible truth within 2 mm", True),
    ("descent_accuracy_mm", "descent region: map → truth median (mm)", False),
    ("contact_completeness", "true pad region: visible truth within 2 mm", True),
    ("contact_accuracy_mm", "true pad region: map → truth median (mm)", False),
    ("clearance_abs_err_mm", "candidate swept clearance |map − truth| median (mm)", False),
    ("clearance_over", "candidates with clearance over-estimated > 2 mm", False),
    ("false_free", "candidates free on the map but colliding in truth", False),
    ("false_blocked", "candidates blocked on the map but free in truth", False),
    ("abs_width_err_mm", "|width − true width| at the nominal grasp (mm)", False),
    ("closes_agree", "candidates whose closing check matches the true surfaces", True),
]
OUTCOMES = [  # (column, label, higher is better)
    ("abstain", "no feasible candidate", False),
    ("chosen_graspable", "chosen grasp graspable in truth (no non-target contact, pads on the target)", True),
    ("approach_contact", "physics: gripper touched a non-target on the way in", False),
    ("success", "physics: target lifted with both pads", True),
    ("clean_success", "physics: clean success (+ no other contact, not pushed)", True),
]
PAIRS = [
    ("contact", "uniform"),
    ("approach", "uniform"),
    ("contact", "shifted_contact"),
    ("uniform", "nominal"),
    ("contact", "nominal"),
]


def fmt(value, spec=".3f"):
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else format(value, spec)


def aggregate(rows, condition, name, metric):
    values = [
        float(r[metric]) for r in rows if r["condition"] == condition and r["map"] == name and r.get(metric) is not None
    ]
    return values


def summary_markdown(cfg, scenes, rows):
    e = lambda key: np.median([s[key] for s in scenes if s.get(key) is not None])  # noqa: E731
    g = cfg["grasp"]
    count = int(np.prod([len(g["candidates"][k]) for k in ("yaw_deg", "x_m", "y_m", "depth_m")]))
    budgets = ", ".join(
        f"{c} {e(f'{c}_budget'):,.0f} points (input {e(f'{c}_input_points'):,.0f}, inner voxel "
        f"{e(f'{c}_inner_voxel_mm'):g} mm)"
        for c in cfg["depth"]
    )
    lines = [
        "# Scenario A · simulation with known geometry (PLAN.md §8.3 step 6)",
        "",
        f"{len(scenes)} scenes (seed {cfg['seed']}). Target handle median {e('handle_width_mm'):.1f} × "
        f"{e('handle_thickness_mm'):.1f} mm, lean {e('lean_deg'):.1f}°. Nominal grasp = true + noise (median pad "
        f"offset {e('nominal_offset_mm'):.1f} mm, yaw {e('nominal_yaw_deg'):.1f}°); nominal graspable in truth in "
        f"{sum(s['nominal_graspable'] for s in scenes)}/{len(scenes)} scenes; median "
        f"{e('graspable_candidates'):.0f} of {count} candidates graspable in truth. {g['observe']['frames']} wrist "
        f"frames per scene; SGBM median depth error "
        f"{e('stereo_median_error_mm'):.2f} mm on pixels valid in both.",
        "",
        f"Budgets (median): {budgets}.",
        "",
    ]
    for condition in arms(cfg):
        lines += [
            f"## {condition} depth",
            "",
            "| metric | " + " | ".join(LABELS[n] for n in PLANNERS) + " |",
            "| --- |" + " ---: |" * len(PLANNERS),
        ]
        for metric, label, _ in GEOMETRY:
            cells = []
            for n in PLANNERS:
                v = aggregate(rows, condition, n, metric)
                cells.append(fmt(float(np.median(v))) if v and n in MAPS else "")
            lines.append(f"| {label} (median) | " + " | ".join(cells) + " |")
        for metric, label, _ in OUTCOMES:
            cells = []
            for n in PLANNERS:
                v = aggregate(rows, condition, n, metric)
                cells.append(f"{int(sum(v))}/{len(v)}" if v else "")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "Paired by scene (win / loss / tie · mean improvement · sign-test p):",
            "",
            "| metric | " + " | ".join(f"{LABELS[a]} vs {LABELS[b]}" for a, b in PAIRS) + " |",
            "| --- |" + " --- |" * len(PAIRS),
        ]
        for metric, label, higher in GEOMETRY + OUTCOMES:
            cells = []
            for a, b in PAIRS:
                if metric in dict((x[0], 1) for x in GEOMETRY) and "nominal" in (a, b):
                    cells.append("")
                    continue
                p = paired(rows, condition, metric, a, b, higher)
                cells.append(f"{p['win']}/{p['loss']}/{p['tie']} · {fmt(p['mean'], '+.3f')} · p={fmt(p['p'], '.2g')}")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Scenes",
        "",
        "| scene | handle w×t (mm) | nominal off (mm) | graspable | "
        + " | ".join(f"{c}: U/C/A clean" for c in arms(cfg))
        + " | truth / nominal clean |",
        "| --- | --- | --- | --- |" + " --- |" * len(arms(cfg)) + " --- |",
    ]
    by = {(r["scene"], r["condition"], r["map"]): r for r in rows}
    mark = lambda r: "✓" if r["clean_success"] else ("s" if r["success"] else ("–" if r["abstain"] else "✗"))  # noqa: E731
    for s in scenes:
        cells = ["/".join(mark(by[(s["scene"], c, n)]) for n in ("uniform", "contact", "approach")) for c in arms(cfg)]
        c0 = cfg["depth"][0]
        lines.append(
            f"| {s['scene']} | {s['handle_width_mm']:.1f}×{s['handle_thickness_mm']:.1f} | "
            f"{s['nominal_offset_mm']:.1f} | {s['graspable_candidates']} | "
            + " | ".join(cells)
            + f" | {mark(by[(s['scene'], c0, 'truth')])} / {mark(by[(s['scene'], c0, 'nominal')])} |"
        )
    lines += ["", "✓ clean success, s success with other contact or push, ✗ failure, – planner abstained.", ""]
    return "\n".join(lines)


def figure(path, cfg, rows):
    picks = [
        ("contact_completeness", "true pad region completeness", True),
        ("clearance_abs_err_mm", "clearance |map − truth| (mm)", False),
        ("abs_width_err_mm", "|width − truth| (mm)", False),
    ]
    fig, axes = plt.subplots(
        len(arms(cfg)),
        len(picks) + 1,
        figsize=(4.2 * (len(picks) + 1), 3.6 * len(arms(cfg))),
        layout="constrained",
        squeeze=False,
    )
    for row_axes, condition in zip(axes, arms(cfg), strict=True):
        for ax, (metric, label, higher) in zip(row_axes, picks, strict=False):
            by = {(r["scene"], r["map"]): r.get(metric) for r in rows if r["condition"] == condition}
            scenes = sorted({r["scene"] for r in rows})
            for i, name in enumerate(ROIS + ("reference",)):
                d = [
                    by[(s, name)] - by[(s, "uniform")]
                    for s in scenes
                    if by.get((s, name)) is not None and by.get((s, "uniform")) is not None
                ]
                ax.scatter(
                    np.full(len(d), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)), d, s=9, alpha=0.7
                )
                if d:
                    ax.plot([i - 0.3, i + 0.3], [np.median(d)] * 2, color="k")
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xticks(
                range(len(ROIS) + 1), [LABELS[n] for n in ROIS + ("reference",)], rotation=30, ha="right", fontsize=8
            )
            ax.set_title(
                f"{condition}: {label}\n(map − uniform; {'higher' if higher else 'lower'} is better)", fontsize=9
            )
            ax.grid(alpha=0.25)
        ax = row_axes[-1]
        for j, metric in enumerate(("success", "clean_success")):
            rates = [np.mean(aggregate(rows, condition, n, metric)) for n in PLANNERS]
            ax.bar(np.arange(len(PLANNERS)) + (j - 0.5) * 0.4, rates, 0.4, label=metric.replace("_", " "))
        ax.set_xticks(range(len(PLANNERS)), [LABELS[n] for n in PLANNERS], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{condition}: physics outcome rate", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, axis="y")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/scenario_a_sim.yaml"))
    parser.add_argument(
        "--jobs", type=int, default=default_jobs(8), help="worker processes (default: as many as fit in RAM, at most 8)"
    )
    parser.add_argument("--scenes", type=int, help="override the scene count")
    parser.add_argument("--output", type=Path, help="override the output directory")
    parser.add_argument("--seed", type=int, help="override the scene seed")
    parser.add_argument("--cpu", action="store_true", help="do not use the GPU kernels (ia3r.gpu)")
    parser.add_argument("--gpu-slots", type=int, default=3, help="worker processes on the GPU at once")
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(args.config.read_text())
    if args.scenes is not None:
        cfg["scenes"] = args.scenes
    if args.seed is not None:
        cfg["seed"] = args.seed
    use_gpu = gpu.available() and not args.cpu
    print(f"decision geometry, voxel budgets and free-space check on the {'GPU' if use_gpu else 'CPU'}", flush=True)
    comparison = yaml.safe_load(Path(cfg["comparison_config"]).read_text())
    baseline = yaml.safe_load(Path(cfg["baseline_config"]).read_text())
    evaluation = yaml.safe_load(Path(cfg["evaluation_config"]).read_text())
    settings = yaml.safe_load(Path(cfg["labels"]).read_text())["settings"]
    envelope = dict(
        lo=np.asarray(evaluation["gripper"]["open_envelope_lo_m"]),
        hi=np.asarray(evaluation["gripper"]["open_envelope_hi_m"]),
        margin=evaluation["passage_margin_m"],
    )
    output = args.output or Path(cfg["output"])
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "candidates").mkdir(exist_ok=True)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    context = multiprocessing.get_context("spawn")
    slots = context.BoundedSemaphore(args.gpu_slots)
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=context, initializer=gpu.share, initargs=(slots,)
    ) as pool:
        futures = [
            pool.submit(simulate, i, cfg, comparison, baseline, settings, envelope, use_gpu, output)
            for i in range(cfg["scenes"])
        ]
        results = []
        for f in futures:
            results.append(f.result())
            print(f"scene {results[-1][0]['scene']} done in {results[-1][0]['seconds']:.0f}s", flush=True)
    scenes = [r[0] for r in results]
    rows = [row for r in results for row in r[1]]
    save_csv(output / "scenes.csv", scenes)
    save_csv(output / "maps.csv", rows)
    save_json(
        output / "config.json",
        dict(
            config=cfg,
            comparison=comparison,
            settings=dict(tcp_offset_m=settings["tcp_offset_m"], pad_box_m=settings["pad_box_m"]),
        ),
    )
    (output / "summary.md").write_text(summary_markdown(cfg, scenes, rows))
    figure(output / "figures" / "sim_comparison.png", cfg, rows)
    print(f"{len(scenes)} scenes → {output}")


if __name__ == "__main__":
    main()
