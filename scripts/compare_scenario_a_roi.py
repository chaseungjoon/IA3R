"""Uniform vs ROI maps at a matched point budget on every scenario-A episode (PLAN.md §8.3 next steps 3–4).

Per episode (configs/scenario_a_comparison.yaml):
1. split    re-select held-out frames with a gap: the middle observation of every block is held out and its
            neighbours are dropped from fusion
2. input    fuse the fusion frames after removing each frame's own fingertip pixels (image silhouette of the
            distal fingers, every view incl. held-out) and points inside the body at the frame's pose, then drop
            points that other fusion views see through (free-space check against close-range stereo artifacts)
3. maps     uniform 5 mm (the budget), dense 2 mm reference, and four ROI maps at the same budget (±tolerance):
            contact (pad box at the target close + margin, grasp pose given), approach (the evaluation passage,
            offline oracle) and both ROIs shifted sideways as controls
4. metrics  ① held-out reprojection inside the fixed evaluation region and its contact part
            ② distance to the reference inside the region (reference → map and map → reference)
            ③ signed clearance of the open gripper body at every approach pose vs the reference, false collisions
              on the recorded approach far from the grasp (collision-free there), and the handle
              width between the pads at the target close vs the reference and the gripper reading

Writes maps.csv (one row per episode × map), episodes.csv, clearance.csv, per_view.csv, summary.md and figures/.

    uv run python scripts/compare_scenario_a_roi.py
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from ia3r.artifacts import save_csv, save_json  # noqa: E402
from ia3r.decisions import GripperBody, gap_width, horizontal_lateral, shift_poses  # noqa: E402
from ia3r.evaluate import evaluate  # noqa: E402
from ia3r.frames import FrameRun, sample, see_through, spaced_split  # noqa: E402
from ia3r.roi import PoseBoxes  # noqa: E402
from ia3r.sampling import adaptive_map, choose_voxels, uniform_map  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from define_scenario_a_eval_regions import regions_for  # noqa: E402

ROIS = ("contact", "shifted_contact", "approach", "shifted_approach")
MAPS = ("uniform", *ROIS, "reference")
LABELS = dict(
    uniform="uniform 5 mm",
    contact="contact ROI",
    shifted_contact="shifted contact",
    approach="approach ROI (oracle)",
    shifted_approach="shifted approach",
    reference="2 mm reference",
)
PARTS = ("region", "contact")


def nearest_mm(query, target):
    if not len(query) or not len(target):
        return None
    return cKDTree(target).query(query, workers=1)[0] * 1000


def camera_gap_mm(run, held_out, fusion):
    tree = cKDTree(run.camera_poses[fusion, :3, 3])
    return float(np.median(tree.query(run.camera_poses[held_out, :3, 3])[0]) * 1000)


def held_gripper(raw, close, open_, band):
    with h5py.File(raw / "trajectory.h5") as h5:
        g = h5["observation/robot_state/gripper_position"][:]
    hold = g[close : open_ if open_ is not None else len(g)]
    return float(np.median(hold[hold >= hold.max() - band]))


def self_masked(run, body, self_filter):
    """run.view with the fingertip silhouette marked invalid (same pixels in every frame: the camera is rigid)."""
    view = run.view(run.fusion[0])
    mask = body.silhouette(
        run.calibration["T_E_C"], view.k, view.shape, self_filter["silhouette_parts"], self_filter["grow_m"]
    )
    return lambda observation: replace(v := run.view(observation), valid=v.valid & ~mask), float(mask.mean())


def fuse(view, run, fusion, workspace, rows, body, grow, free_space, check=see_through):
    """Masked, self-filtered fusion points; ``check`` is the free-space test (ia3r.gpu.see_through gives the same
    result on the GPU)."""
    xyz, rgb, source, removed, total = [], [], [], 0, 0
    for observation in fusion:
        s = sample(view(observation), workspace, rows)
        own = body.contains(run.ee_poses[observation : observation + 1], s.xyz, grow)
        xyz.append(s.xyz[~own])
        rgb.append(s.rgb[~own])
        source.append(np.full(int((~own).sum()), observation))
        removed += int(own.sum())
        total += len(s.xyz)
    xyz, rgb, source = np.concatenate(xyz), np.concatenate(rgb), np.concatenate(source)
    keep, _, _ = check(
        xyz, source, [view(o) for o in fusion], rows, free_space["margin_m"], free_space["min_views"], free_space["gap"]
    )
    return xyz[keep], rgb[keep], removed / total, float(1 - keep.mean())


def build_rois(run, episode, labels, eval_config, config):
    regions = regions_for(run.ee_poses, episode["sweep_start"], episode["target_close"], labels, eval_config)
    start, target = episode["sweep_start"], episode["target_close"]
    centre = np.array([0.0, 0.0, labels["tcp_offset_m"]])
    half = np.asarray(labels["pad_box_m"]) / 2 + config["rois"]["contact_margin_m"]
    grasp = run.ee_poses[target : target + 1]
    passage = regions["passage"]
    tcp = run.ee_poses[[start, target], :3, :3] @ centre + run.ee_poses[[start, target], :3, 3]
    lateral = horizontal_lateral(tcp[0], tcp[1], run.ee_poses[target, :3, 0])
    shift = config["rois"]["shift_m"] * lateral
    rois = dict(
        contact=PoseBoxes(grasp, centre - half, centre + half),
        approach=passage,
        shifted_contact=PoseBoxes(shift_poses(grasp, shift), centre - half, centre + half),
        shifted_approach=PoseBoxes(shift_poses(passage.poses, shift), passage.lo, passage.hi),
    )
    return regions, rois, lateral


def compare_episode(episode, labels, eval_config, config, workspace, rows):
    run = FrameRun(episode["frames_run"])
    observations = sorted(run.fusion + run.held_out)
    sp = config["split"]
    fusion, held_out, dropped = spaced_split(observations, sp["every"], sp["gap"])
    body = GripperBody(config["gripper_body"])
    view, silhouette_fraction = self_masked(run, body, config["self_filter"])
    xyz, rgb, self_fraction, see_through_fraction = fuse(
        view, run, fusion, workspace, rows, body, config["self_filter"]["grow_m"], config["free_space"]
    )
    regions, rois, lateral = build_rois(run, episode, labels, eval_config, config)
    b = config["budget"]
    maps = dict(uniform=uniform_map(xyz, rgb, b["uniform_voxel_m"], "uniform"))
    target = len(maps["uniform"])
    insides = {name: rois[name].contains(xyz) for name in ROIS}
    inner, solutions, _ = choose_voxels(
        xyz, insides, target, b["inner_voxel_candidates_m"], b["max_outer_voxel_m"], b["tolerance"]
    )
    for name in ROIS:
        s = solutions[name]
        maps[name] = adaptive_map(
            xyz, rgb, insides[name], s["inner_voxel_m"], s["outer_voxel_m"], name, rois[name].describe()
        )
        maps[name].budget = dict(relative_error=(len(maps[name]) - target) / target, feasible=s["feasible"])
    maps["reference"] = uniform_map(xyz, rgb, b["reference_voxel_m"], "reference")
    region_input = regions["region"].contains(xyz)
    overlap = {name: float((insides[name] & region_input).sum() / max(insides[name].sum(), 1)) for name in ROIS}
    covers = {name: float((insides[name] & region_input).sum() / max(region_input.sum(), 1)) for name in ROIS}
    input_points, input_in_region = len(xyz), int(region_input.sum())
    del xyz, rgb, insides, region_input

    ev = eval_config["evaluation"]
    views = [view(o).subsample(ev["pixel_stride"]) for o in held_out]
    reprojection, per_view = {}, []
    for part in PARTS:
        summary, frames, _ = evaluate(maps, views, regions[part], workspace, rows, 1, ev["min_pixels"])
        reprojection[part] = summary
        per_view += [dict(id=episode["id"], part=part, **f) for f in frames]

    d = config["decisions"]
    sweep = run.ee_poses[episode["sweep_start"] : episode["target_close"] + 1]
    near = {
        name: m.xyz[PoseBoxes(sweep, *np.array([[-0.2, -0.2, -0.1], [0.2, 0.2, 0.3]])).contains(m.xyz)]
        for name, m in maps.items()
    }
    clearance = {name: body.clearance(sweep, near[name], d["clearance_reach_m"]) * 1000 for name in MAPS}
    tcp_path = sweep[:, :3, :3] @ np.array([0.0, 0.0, labels["tcp_offset_m"]]) + sweep[:, :3, 3]
    far = np.linalg.norm(tcp_path - tcp_path[-1], axis=1) > d["far_from_grasp_m"]
    centre = np.array([0.0, 0.0, labels["tcp_offset_m"]])
    half = np.asarray(labels["pad_box_m"]) / 2
    grasp = run.ee_poses[episode["target_close"]]
    width = {}
    for name in MAPS:
        n, w = gap_width(grasp, near[name], centre - half, centre + half, d["width_percentiles"])
        width[name] = (n, None if w is None else w * 1000)
    g = episode["held_g"]
    truth = (
        None if g >= d["empty_close_g"] else float(np.interp(g, d["gripper_gap_mm"]["g"], d["gripper_gap_mm"]["mm"]))
    )

    reference = maps["reference"]
    ref_in = {part: reference.xyz[regions[part].contains(reference.xyz)] for part in PARTS}
    map_rows = []
    for name in MAPS:
        m = maps[name]
        row = dict(
            id=episode["id"],
            map=name,
            points=len(m),
            budget_error=(len(m) - target) / target,
            inner_voxel_mm=m.inner_voxel_m * 1000,
            outer_voxel_mm=m.outer_voxel_m * 1000,
            points_in_build_roi=int(m.inside.sum()) if m.roi else None,
        )
        for part in PARTS:
            r = reprojection[part][name]
            own = m.xyz[regions[part].contains(m.xyz)]
            completeness, accuracy = nearest_mm(ref_in[part], m.xyz), nearest_mm(own, reference.xyz)
            row.update(
                {
                    f"{part}_points": len(own),
                    f"{part}_coverage": r["roi_coverage"],
                    f"{part}_mae_mm": r["roi_mae_mm"],
                    f"{part}_common_mae_mm": r["common_mae_mm"],
                    f"{part}_far_fraction": r["roi_far_fraction"],
                    f"{part}_accepted_views": r["accepted_frames"],
                    f"{part}_ref_within_2mm": None if completeness is None else float(np.mean(completeness <= 2)),
                    f"{part}_ref_median_mm": None if completeness is None else float(np.median(completeness)),
                    f"{part}_ref_p95_mm": None if completeness is None else float(np.percentile(completeness, 95)),
                    f"{part}_map_to_ref_median_mm": None if accuracy is None else float(np.median(accuracy)),
                }
            )
        row["outside_coverage"] = reprojection["region"][name]["outside_coverage"]
        delta = clearance[name] - clearance["reference"]
        n, w = width[name]
        row.update(
            clearance_abs_err_median_mm=float(np.median(np.abs(delta))),
            clearance_over_fraction=float(np.mean(delta > d["clearance_flag_mm"])),
            clearance_under_fraction=float(np.mean(delta < -d["clearance_flag_mm"])),
            clearance_min_mm=float(clearance[name].min()),
            clearance_grasp_mm=float(clearance[name][-1]),
            penetrating_poses=float(np.mean(clearance[name] < 0)),
            far_poses=int(far.sum()),
            false_collision_far=float(np.mean(clearance[name][far] < -d["penetration_tolerance_mm"]))
            if far.any()
            else None,
            false_collision_near=float(np.mean(clearance[name][~far] < -d["penetration_tolerance_mm"])),
            gap_points=n,
            width_mm=w,
            width_err_ref_mm=None if w is None or width["reference"][1] is None else w - width["reference"][1],
            width_err_gripper_mm=None if w is None or truth is None else w - truth,
        )
        map_rows.append(row)
    clearance_rows = [
        dict(
            id=episode["id"],
            observation=episode["sweep_start"] + i,
            **{f"{name}_mm": float(clearance[name][i]) for name in MAPS},
        )
        for i in range(len(sweep))
    ]
    old_gap = camera_gap_mm(run, run.held_out, run.fusion)
    episode_row = dict(
        id=episode["id"],
        run=Path(episode["maps"]).name,
        window=json.dumps(episode["window"]),
        observations=len(observations),
        fusion=len(fusion),
        held_out=len(held_out),
        dropped=len(dropped),
        camera_gap_mm=camera_gap_mm(run, held_out, fusion),
        previous_camera_gap_mm=old_gap,
        self_filtered_fraction=self_fraction,
        silhouette_fraction=silhouette_fraction,
        see_through_fraction=see_through_fraction,
        input_points=input_points,
        input_in_region=input_in_region,
        budget=target,
        inner_voxel_mm=inner * 1000,
        lateral=json.dumps(np.round(lateral, 3).tolist()),
        **{f"{name}_region_overlap": overlap[name] for name in ROIS},
        **{f"{name}_covers_region": covers[name] for name in ROIS},
        contact_metrics=episode["contact_metrics"],
        held_g=g,
        gripper_width_mm=truth,
        reference_width_mm=width["reference"][1],
        reference_gap_points=width["reference"][0],
    )
    return episode_row, map_rows, clearance_rows, per_view


def paired(rows, metric, a, b, higher_better, ids=None):
    """Episodes where map ``a`` beats / loses to / ties map ``b`` on ``metric`` (ties within 1e-9)."""
    by = {(r["id"], r["map"]): r[metric] for r in rows}
    episodes = sorted({r["id"] for r in rows} if ids is None else ids)
    diffs = [by[(e, a)] - by[(e, b)] for e in episodes if by.get((e, a)) is not None and by.get((e, b)) is not None]
    diffs = np.array(diffs) * (1 if higher_better else -1)
    win, loss = int((diffs > 1e-9).sum()), int((diffs < -1e-9).sum())
    p = binomtest(win, win + loss).pvalue if win + loss else None
    return dict(
        win=win, loss=loss, tie=len(diffs) - win - loss, median=float(np.median(diffs)) if len(diffs) else None, p=p
    )


METRICS = [  # (column, label, higher is better, contact-part metric)
    ("region_coverage", "① region coverage", True, False),
    ("region_mae_mm", "① region MAE (mm)", False, False),
    ("region_common_mae_mm", "① region common-pixel MAE (mm)", False, False),
    ("outside_coverage", "① outside-region coverage", True, False),
    ("contact_coverage", "① contact coverage", True, True),
    ("contact_mae_mm", "① contact MAE (mm)", False, True),
    ("region_ref_within_2mm", "② region: reference within 2 mm", True, False),
    ("region_ref_p95_mm", "② region: reference → map p95 (mm)", False, False),
    ("contact_ref_within_2mm", "② contact: reference within 2 mm", True, True),
    ("clearance_abs_err_median_mm", "③ clearance |map − ref| median (mm)", False, False),
    ("clearance_over_fraction", "③ poses with clearance over-estimated > flag", False, False),
    ("false_collision_far", "③ false collision: far approach poses with a point inside the body", False, False),
    ("false_collision_near", "③ poses near the grasp with a point inside the body", False, False),
    ("abs_width_err_ref_mm", "③ |width − ref width| (mm)", False, True),
    ("abs_width_err_gripper_mm", "③ |width − gripper width| (mm)", False, True),
]


def fmt(value, spec=".3f"):
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else format(value, spec)


def median(rows, name, metric, ids=None):
    values = [r[metric] for r in rows if r["map"] == name and r[metric] is not None and (ids is None or r["id"] in ids)]
    return float(np.median(values)) if values else None


def summary_markdown(config, episodes, rows):
    contact_ids = {e["id"] for e in episodes if e["contact_metrics"]}
    width_ids = {e["id"] for e in episodes if e["contact_metrics"] and e["gripper_width_mm"] is not None}
    ids_for = lambda contact: contact_ids if contact else None  # noqa: E731
    e = lambda key: np.median([x[key] for x in episodes])  # noqa: E731
    sp, b = config["split"], config["budget"]
    lines = [
        "# Scenario A · uniform vs ROI at a matched budget (PLAN.md §8.3 steps 3–4)",
        "",
        f"{len(episodes)} episodes. Held-out: middle of every {sp['every']} observations, ±{sp['gap']} dropped "
        f"(median {e('fusion'):.0f} fusion / {e('held_out'):.0f} held-out / {e('dropped'):.0f} dropped; nearest fusion "
        f"camera {e('camera_gap_mm'):.1f} mm from a held-out camera, was {e('previous_camera_gap_mm'):.1f} mm). "
        f"The self silhouette masks {100 * e('silhouette_fraction'):.1f}% of the image; the 3D self filter removed "
        f"{100 * e('self_filtered_fraction'):.2f}% of input points and the free-space check "
        f"{100 * e('see_through_fraction'):.2f}% of the rest (median). Budget = uniform "
        f"{b['uniform_voxel_m'] * 1000:g} mm point count ±{100 * b['tolerance']:g}%; shared inner voxel median "
        f"{e('inner_voxel_mm'):g} mm. Contact metrics use the {len(contact_ids)} episodes with contact pixels; "
        f"gripper width truth exists for {len(width_ids)} of them. With an inner voxel equal to the reference voxel an "
        "ROI map holds the reference points inside its own ROI, so ② and ③ there match the reference by construction; "
        "① uses separate held-out frames.",
        "",
        "Build ROIs vs the evaluation region (input points, median): share of the ROI inside the region · share of "
        "the region inside the ROI: "
        + ", ".join(f"{n} {e(f'{n}_region_overlap'):.2f} · {e(f'{n}_covers_region'):.2f}" for n in ROIS)
        + ".",
        "",
        "## Cohort medians",
        "",
        "| metric | " + " | ".join(LABELS[n] for n in MAPS) + " |",
        "| --- |" + " ---: |" * len(MAPS),
        "| points | " + " | ".join(fmt(median(rows, n, "points"), ",.0f") for n in MAPS) + " |",
        "| budget error | " + " | ".join(fmt(median(rows, n, "budget_error"), "+.3f") for n in MAPS) + " |",
    ]
    for metric, label, _, contact in METRICS:
        lines.append(f"| {label} | " + " | ".join(fmt(median(rows, n, metric, ids_for(contact))) for n in MAPS) + " |")
    lines += [
        "",
        "## Paired comparison (episodes: win / loss / tie, median improvement, sign-test p)",
        "",
        "| metric | " + " | ".join(f"{LABELS[a]} vs {LABELS[b]}" for a, b in PAIRS) + " |",
        "| --- |" + " --- |" * len(PAIRS),
    ]
    for metric, label, higher, contact in METRICS:
        cells = []
        for a, b2 in PAIRS:
            p = paired(rows, metric, a, b2, higher, ids_for(contact) if contact else None)
            cells.append(f"{p['win']}/{p['loss']}/{p['tie']} · {fmt(p['median'], '+.3f')} · p={fmt(p['p'], '.2g')}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Episodes",
        "",
        "| episode | fusion/held-out | inner mm | ref width · gripper width (mm) | region cov U/C/A | "
        "region ref≤2mm U/C/A | clearance |err| U/C/A (mm) | width err vs ref U/C/A (mm) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    by = {(r["id"], r["map"]): r for r in rows}
    for x in episodes:

        def get(metric, spec, x=x):
            return "/".join(fmt(by[(x["id"], n)][metric], spec) for n in ("uniform", "contact", "approach"))

        lines.append(
            f"| {x['id']}{'' if x['contact_metrics'] else ' †'} | {x['fusion']}/{x['held_out']} | "
            f"{x['inner_voxel_mm']:g} | {fmt(x['reference_width_mm'], '.1f')} · "
            f"{fmt(x['gripper_width_mm'], '.1f')} | {get('region_coverage', '.3f')} | "
            f"{get('region_ref_within_2mm', '.3f')} | {get('clearance_abs_err_median_mm', '.2f')} | "
            f"{get('width_err_ref_mm', '+.1f')} |"
        )
    lines += ["", "† no held-out frame with enough contact pixels: excluded from contact metrics.", ""]
    return "\n".join(lines)


PAIRS = [
    ("contact", "uniform"),
    ("approach", "uniform"),
    ("contact", "shifted_contact"),
    ("approach", "shifted_approach"),
    ("shifted_contact", "uniform"),
]


def figure(path, rows, episodes):
    contact_ids = {e["id"] for e in episodes if e["contact_metrics"]}
    picks = [
        m
        for m in METRICS
        if m[0]
        in (
            "region_coverage",
            "region_common_mae_mm",
            "contact_coverage",
            "region_ref_within_2mm",
            "clearance_abs_err_median_mm",
            "abs_width_err_ref_mm",
        )
    ]
    fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 4), layout="constrained")
    by = {(r["id"], r["map"]): r for r in rows}
    for ax, (metric, label, higher, contact) in zip(axes, picks, strict=True):
        ids = sorted(contact_ids if contact else {r["id"] for r in rows})
        for i, name in enumerate(ROIS):
            d = [
                by[(e, name)][metric] - by[(e, "uniform")][metric]
                for e in ids
                if by[(e, name)][metric] is not None and by[(e, "uniform")][metric] is not None
            ]
            ax.scatter(np.full(len(d), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(d)), d, s=10, alpha=0.7)
            ax.plot([i - 0.3, i + 0.3], [np.median(d)] * 2, color="k") if d else None
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(
            range(len(ROIS)), [LABELS[n].replace(" (oracle)", "*") for n in ROIS], rotation=30, ha="right", fontsize=8
        )
        ax.set_title(f"{label}\n(map − uniform; {'higher' if higher else 'lower'} is better)", fontsize=9)
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/scenario_a_comparison.yaml"))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--only", nargs="*", help="episode ids (default: all)")
    args = parser.parse_args()
    os.chdir(ROOT)
    config = yaml.safe_load(args.config.read_text())
    eval_config = yaml.safe_load(Path(config["evaluation_config"]).read_text())
    labels = yaml.safe_load(Path(eval_config["labels"]).read_text())["settings"]
    study = json.loads((Path(eval_config["baseline"]) / "study.json").read_text())
    workspace, rows = study["config"]["baseline"]["roi"], study["config"]["baseline"]["mask_rows"]
    raw_root = Path(study["config"]["raw_root"])
    with Path(eval_config["episode_table"]).open() as stream:
        table = {r["id"]: r for r in csv.DictReader(stream)}
    episodes = []
    with (Path(config["eval_regions"]) / "episodes.csv").open() as stream:
        for r in csv.DictReader(stream):
            if args.only and r["id"] not in args.only:
                continue
            t = table[r["id"]]
            target = int(r["target_close"])
            close = next(c for c in json.loads(t["closes"]) if c["close"] == target)
            episodes.append(
                dict(
                    id=r["id"],
                    frames_run=r["frames_run"],
                    maps=r["maps"],
                    window=json.loads(r["window"]),
                    sweep_start=int(r["sweep_start"]),
                    target_close=target,
                    contact_metrics=int(r["contact_frames_ok"]) > 0,
                    held_g=held_gripper(
                        raw_root / t["raw_path"], target, close["open"], config["decisions"]["hold_band"]
                    ),
                )
            )
    output = Path(config["output"])
    (output / "figures").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(compare_episode, e, labels, eval_config, config, workspace, rows) for e in episodes]
        results = [f.result() for f in futures]
    episode_rows = [r[0] for r in results]
    map_rows = [row for r in results for row in r[1]]
    for row in map_rows:
        for key in ("width_err_ref_mm", "width_err_gripper_mm"):
            row[f"abs_{key}"] = None if row[key] is None else abs(row[key])
    save_csv(output / "episodes.csv", episode_rows)
    save_csv(output / "maps.csv", map_rows)
    save_csv(output / "clearance.csv", [row for r in results for row in r[2]])
    save_csv(output / "per_view.csv", [row for r in results for row in r[3]])
    save_json(
        output / "config.json",
        dict(
            config=config,
            evaluation_config=eval_config,
            labels=dict(tcp_offset_m=labels["tcp_offset_m"], pad_box_m=labels["pad_box_m"]),
        ),
    )
    (output / "summary.md").write_text(summary_markdown(config, episode_rows, map_rows))
    figure(output / "figures" / "paired_differences.png", map_rows, episode_rows)
    print(f"{len(episode_rows)} episodes → {output}")


if __name__ == "__main__":
    main()
