"""Commands: ROI preview, 11/30 reproduction and the uniform-vs-adaptive comparison (PLAN.md §5)."""

import logging
import resource
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from . import figures
from .artifacts import create_run, manifest, save_csv, save_json, start_logging, write_ply
from .evaluate import evaluate
from .frames import FrameRun, sample
from .roi import build
from .sampling import adaptive_map, choose_voxels, uniform_map

LOG = logging.getLogger(__name__)


def _masks(config):
    masks = config["masks"]
    return masks["workspace_m"], masks.get("mask_rows"), masks.get("pixel_stride", 1)


def _peak_rss_mib():
    unit = 2**20 if sys.platform == "darwin" else 1024  # ru_maxrss is in bytes on macOS and in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def _needs_path(config):
    return any(m in ("path", "shifted_path") for m in config["methods"]) or config["roi"]["evaluation"] == "path"


def build_maps(config, rois, xyz, rgb):
    """Map A at the reference voxel, then budget-matched adaptive maps sharing one inner voxel size."""
    reference = config["budget"]["reference_voxel_m"]
    uniform = uniform_map(xyz, rgb, reference)
    target = len(uniform)
    uniform.budget = dict(target=target, relative_error=0.0, feasible=True)
    maps, skipped, insides = {"uniform": uniform}, {}, {}
    for name in config["methods"]:
        if name == "uniform":
            continue
        if rois.get(name) is None:
            skipped[name] = "ROI not configured"
            continue
        inside = rois[name].contains(xyz)
        if not inside.any():
            skipped[name] = "ROI contains no observed points"
            continue
        insides[name] = inside
    info = dict(
        target_points=target,
        reference_voxel_m=reference,
        tolerance=config["budget"]["tolerance"],
        skipped=skipped,
        inner_voxel_m=None,
        search=[],
    )
    if not insides:
        return maps, info
    adaptive = config["adaptive"]
    inner, solutions, tried = choose_voxels(
        xyz,
        insides,
        target,
        adaptive["inner_voxel_candidates_m"],
        adaptive["max_outer_voxel_m"],
        config["budget"]["tolerance"],
    )
    info.update(inner_voxel_m=inner, search=tried)
    for name, inside in insides.items():
        s = solutions[name]
        m = adaptive_map(xyz, rgb, inside, s["inner_voxel_m"], s["outer_voxel_m"], name, rois[name].describe())
        m.budget = dict(
            target=target,
            relative_error=(len(m) - target) / target,
            feasible=s["feasible"],
            input_points_inside=int(inside.sum()),
            input_points_outside=int((~inside).sum()),
        )
        if not s["feasible"]:
            LOG.warning(
                "%s misses the ±%.0f%% budget: %+.1f%%",
                name,
                100 * config["budget"]["tolerance"],
                100 * m.budget["relative_error"],
            )
        maps[name] = m
    return maps, info


def _map_rows(maps, evaluation_roi):
    rows = {}
    for name, m in maps.items():
        in_eval = int(evaluation_roi.contains(m.xyz).sum()) if evaluation_roi is not None else None
        rows[name] = dict(
            method=name,
            inner_voxel_mm=m.inner_voxel_m * 1000,
            outer_voxel_mm=m.outer_voxel_m * 1000,
            points=len(m),
            points_in_build_roi=int(m.inside.sum()) if m.roi else None,
            points_outside_build_roi=int((~m.inside).sum()) if m.roi else None,
            points_in_evaluation_roi=in_eval,
            map_bytes=m.nbytes,
            map_mib=m.nbytes / 2**20,
            roi_metadata_bytes=m.metadata_bytes,
            budget_target=m.budget.get("target"),
            budget_relative_error=m.budget.get("relative_error"),
            budget_feasible=m.budget.get("feasible"),
        )
    return rows


def _fmt(value, spec):
    return "—" if value is None else format(value, spec)


def _markdown(rows, skipped, path_info, config, budget):
    lines = [
        "# IA3R matched-budget comparison",
        "",
        f"Target budget: {budget['target_points']:,} points (uniform {budget['reference_voxel_m'] * 1000:g} mm), "
        f"tolerance ±{budget['tolerance'] * 100:g}%. Shared inner voxel: "
        f"{_fmt(budget['inner_voxel_m'] and budget['inner_voxel_m'] * 1000, 'g')} mm. "
        f"Evaluation ROI: `{config['roi']['evaluation']}` (fixed for all methods).",
        "",
        "| Method | Inner/outer voxel (mm) | Points · in/out build ROI | Budget Δ | Map MiB | ROI MAE (mm) "
        "| Common-pixel MAE (mm) | ROI coverage | Outside-ROI coverage |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("uniform", "manual", "path", "shifted_path"):
        label = figures.LABELS[name]
        if name in skipped:
            lines.append(f"| {label} | not run: {skipped[name]} | — | — | — | — | — | — | — |")
            continue
        if name not in rows:
            continue
        r = rows[name]
        split = (
            f"{r['points']:,} · {r['points_in_build_roi']:,}/{r['points_outside_build_roi']:,}"
            if r["points_in_build_roi"] is not None
            else f"{r['points']:,}"
        )
        oracle = " (offline oracle)" if name in ("path", "shifted_path") else ""
        lines.append(
            f"| {label}{oracle} | {r['inner_voxel_mm']:g}/{r['outer_voxel_mm']:.2f} | {split} "
            f"| {r['budget_relative_error'] * 100:+.1f}% | {r['map_mib']:.3f} "
            f"| {_fmt(r['roi_mae_mm'], '.2f')} | {_fmt(r['common_mae_mm'], '.2f')} "
            f"| {_fmt(r['roi_coverage'], '.1%')} | {_fmt(r['outside_coverage'], '.1%')} |"
        )
    if path_info:
        p = path_info
        lines += [
            "",
            f"Path ROI source: {p['source']}; observations {p['start_observation']}–"
            f"{p['end_observation']} ({p['end_source']}), tube radius {p['radius_m'] * 1000:.0f} mm, "
            f"lateral shift for D {p['shift_m'] * 1000:.0f} mm.",
        ]
    return "\n".join(lines) + "\n"


def compare(config, command):
    output = create_run(Path(config["output"]) / "compare")
    handler = start_logging(output / "logs" / "run.log")
    try:
        manifest(output, config, command)
        times = {}
        t = perf_counter()
        run = FrameRun(config["frames_run"])
        workspace, rows, stride = _masks(config)
        rois, path_info = build(config, run, need_path=_needs_path(config))
        if rois["evaluation"] is None:
            raise ValueError(
                "Evaluation ROI is unavailable. Set roi.manual_box_m (inspect `ia3r roi-preview`) "
                "or choose roi.evaluation: path / an explicit box."
            )
        xyz, rgb, frame_rows = run.accumulate(run.fusion, workspace, rows, stride)
        times["load_and_mask_s"] = perf_counter() - t
        LOG.info(
            "%d fusion frames → %d masked points; %d held-out frames", len(run.fusion), len(xyz), len(run.held_out)
        )
        t = perf_counter()
        maps, budget = build_maps(config, rois, xyz, rgb)
        times["sampling_s"] = perf_counter() - t
        del xyz, rgb
        t = perf_counter()
        ev = config["evaluation"]
        views = [run.view(i).subsample(ev["pixel_stride"]) for i in run.held_out]
        summary, per_frame, example = evaluate(
            maps, views, rois["evaluation"], workspace, rows, ev["splat_px"], ev["min_pixels"]
        )
        check, _, _ = evaluate(
            {"uniform": maps["uniform"]}, views, None, workspace, rows, ev["splat_px"], ev["baseline_check_min_pixels"]
        )
        times["evaluation_s"] = perf_counter() - t
        table = _map_rows(maps, rois["evaluation"])
        for name in table:
            table[name].update(summary[name])
        for name, m in maps.items():
            write_ply(output / "clouds" / f"{name}.ply", m)
        observed = example["view"].depth[example["observed"]]
        depth_range = np.percentile(observed, [2, 98]) if len(observed) else (0.15, 0.85)
        figures.comparison(output / "figures" / "comparison.png", maps, rois, example, workspace, depth_range)
        times["peak_rss_mib"] = _peak_rss_mib()
        results = dict(
            status="completed",
            frames_run=str(run.directory),
            fusion=run.fusion,
            held_out=run.held_out,
            evaluation_roi=rois["evaluation"].describe(),
            rois={k: v.describe() for k, v in rois.items() if v is not None and k != "evaluation"},
            path=path_info,
            budget=budget,
            methods=table,
            baseline_check=dict(
                description="uniform map, whole masked workspace, 11/30 acceptance rule",
                evaluation_pixel_stride=ev["pixel_stride"],
                **check["uniform"],
                archived=(run.metrics or {}).get("held_out_depth", {}).get("fk"),
            ),
            runtime=times,
        )
        save_json(output / "results.json", results)
        save_csv(output / "results.csv", table.values())
        save_csv(output / "per_frame.csv", per_frame)
        save_csv(output / "fusion_frames.csv", frame_rows)
        (output / "results.md").write_text(_markdown(table, budget["skipped"], path_info, config, budget))
        LOG.info("Results in %s", output)
        return output, results
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def reproduce(config, command):
    """Rebuild the uniform map and evaluate the whole workspace exactly as the 11/30 baseline did."""
    output = create_run(Path(config["output"]) / "reproduce")
    manifest(output, config, command)
    run = FrameRun(config["frames_run"])
    workspace, rows, stride = _masks(config)
    xyz, rgb, _ = run.accumulate(run.fusion, workspace, rows, stride)
    uniform = uniform_map(xyz, rgb, config["budget"]["reference_voxel_m"])
    ev = config["evaluation"]
    views = [run.view(i).subsample(ev["pixel_stride"]) for i in run.held_out]
    summary, per_frame, _ = evaluate(
        {"uniform": uniform}, views, None, workspace, rows, ev["splat_px"], ev["baseline_check_min_pixels"]
    )
    archived = (run.metrics or {}).get("held_out_depth", {}).get("fk")
    result = dict(reproduced=dict(points=len(uniform), **summary["uniform"]), archived=archived)
    save_json(output / "reproduce.json", result)
    save_csv(output / "per_frame.csv", per_frame)
    return output, result


def roi_preview(config, command):
    """Figures for choosing the manual box and checking the TCP offset against the fused cloud."""
    output = create_run(Path(config["output"]) / "roi_preview")
    handler = start_logging(output / "logs" / "run.log")
    try:
        manifest(output, config, command)
        run = FrameRun(config["frames_run"])
        workspace, rows, stride = _masks(config)
        xyz, rgb, _ = run.accumulate(run.fusion, workspace, rows, stride)
        cloud = uniform_map(xyz, rgb, config["budget"]["reference_voxel_m"])
        try:
            rois, path_info = build(config, run, need_path=True)
        except ValueError as ex:
            LOG.warning("Path ROI unavailable: %s", ex)
            rois, path_info = build(config, run, need_path=False)
        rois.pop("evaluation", None)
        view = run.view(run.fusion[-1])
        inside = None
        if rois.get("manual") is not None:
            s = sample(view, workspace, rows)
            inside = np.zeros(view.shape, dtype=bool)
            inside[s.pixels] = rois["manual"].contains(s.xyz)
        figures.roi_preview(output / "figures" / "roi_preview.png", cloud.xyz, cloud.rgb, workspace, rois, view, inside)
        write_ply(output / "clouds" / "fusion_uniform.ply", cloud)
        counts = {
            name: dict(input_points_inside=int(roi.contains(xyz).sum()), **roi.describe())
            for name, roi in rois.items()
            if roi is not None
        }
        info = dict(
            frames_run=str(run.directory),
            input_points=len(xyz),
            workspace_m=workspace,
            rois=counts,
            path=path_info,
            cloud_bounds_m=[cloud.xyz.min(0).tolist(), cloud.xyz.max(0).tolist()],
        )
        save_json(output / "roi_preview.json", info)
        return output, info
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
