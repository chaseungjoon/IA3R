"""Scenario-A uniform-map baseline over every raw-resolved episode (PLAN.md §8.2).

Per episode: droid-fusion builds native wrist RGB-D frames and FK poses for the approach window, then
ia3r.baseline_study writes per-frame base-frame clouds, the uniform 5 mm map, the dense reference map, a voxel
sweep and held-out reprojection / shape metrics. Cohort tables: episodes.csv, maps.csv, per_frame.csv,
study.json and summary.md.

    bash scripts/setup_data.sh scenario-a --skip-lerobot
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python scripts/run_scenario_a_baseline.py --jobs 6

--windows replaces the approach window of the listed episodes with explicit observation ranges, e.g. the
target windows written by scripts/annotate_scenario_a_episodes.py, and runs only those episodes.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from droid_fusion.geometry import workspace_bounds

from ia3r import baseline_study
from ia3r.artifacts import create_run, manifest, save_csv, save_json

ROOT = Path(__file__).resolve().parents[1]


def episode_name(episode):
    return f"{episode['episode_index']:05d}-{episode['raw_path'].split('/')[0].lower()}"


def prepare_frames(episode, settings, frames_root, logs, window=None):
    name = episode_name(episode)
    directory = frames_root / name
    if not (directory / "run_manifest.json").is_file():
        source = Path(settings["raw_root"]) / episode["raw_path"]
        with (logs / f"{name}-frames.log").open("w") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "droid_fusion.cli",
                    "run",
                    "--config",
                    settings["baseline_config"],
                    "--episode-dir",
                    str(source),
                    "--output",
                    str(directory),
                    *(("--start-frame", str(window["start"]), "--end-frame", str(window["end"])) if window else ()),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
    failure = directory / "failure.json"
    if failure.is_file():
        return directory, json.loads(failure.read_text())["reason"]
    metrics = directory / "metrics.json"
    if not metrics.is_file():
        return directory, f"droid-fusion produced no metrics; see {logs / f'{name}-frames.log'}"
    status = json.loads(metrics.read_text())
    if status["status"] != "completed" and not status["wrist_frames"]["held_out"]:
        return directory, status.get("reason", "no held-out frames")
    return directory, None


def run_episode(episode, settings, output, frames_root, window=None):
    name = episode_name(episode)
    row = dict(
        id=name,
        episode_index=episode["episode_index"],
        task_index=episode["task_index"],
        task=episode["task"],
        raw_path=episode["raw_path"],
    )
    try:
        frames, reason = prepare_frames(episode, settings, frames_root, output / "logs", window)
        row["frames_run"] = str(frames)
        if reason:
            return dict(row, status="rejected", reason=reason)
        baseline = settings["baseline"]
        metrics = json.loads((frames / "metrics.json").read_text())
        maps, evaluation = settings["maps"], settings["evaluation"]
        results = baseline_study.run(
            frames,
            output / name,
            baseline["roi"],
            baseline["mask_rows"],
            maps["uniform_voxel_m"],
            maps["reference_voxel_m"],
            maps.get("sweep_voxel_m", ()),
            evaluation["pixel_stride"],
            evaluation["splat_px"],
            evaluation["min_pixels"],
            settings["frame_clouds"],
        )
        window = [r for r in csv.DictReader((frames / "frame_selection.csv").open())]
        row.update(
            status="completed",
            droid_fusion_status=metrics["status"],
            window=[int(window[0]["observation"]), int(window[-1]["observation"])],
            pose_fk_camera_median_mm=metrics["pose"].get("fk_camera", {}).get("median_mm"),
            **baseline_study.baseline_row(results),
        )
        print(
            f"{name}: {row['fusion_frames']} fusion / {row['held_out_frames']} held out, uniform "
            f"{row['uniform_points']:,} pts, MAE {row['uniform_mae_mm']}",
            flush=True,
        )
        return row
    except Exception as ex:  # one bad episode must not stop the cohort
        (output / "logs" / f"{name}-study.log").write_text(traceback.format_exc())
        print(f"{name}: failed: {ex}", flush=True)
        return dict(row, status="failed", reason=f"{type(ex).__name__}: {ex}")


def _median(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(values)) if values else None


def summary_markdown(settings, rows, skipped):
    done = [r for r in rows if r["status"] == "completed"]
    voxel = settings["maps"]["uniform_voxel_m"] * 1000
    ref = settings["maps"]["reference_voxel_m"] * 1000
    lines = [
        "# Scenario A · uniform-map baseline",
        "",
        f"Episodes: {len(rows)} raw-resolved ({len(done)} completed, "
        f"{sum(r['status'] == 'rejected' for r in rows)} rejected by droid-fusion, "
        f"{sum(r['status'] == 'failed' for r in rows)} failed); {len(skipped)} scenario-A LeRobot episodes "
        "have no DROID Raw 1.0.1 folder and are not included.",
        "",
        f"Maps fuse the approach-window fusion frames (every observation until 4 before the first gripper "
        f"change; every 5th held out). Uniform {voxel:g} mm baseline vs dense {ref:g} mm reference; held-out "
        "reprojection on the whole masked workspace.",
        "",
        "| metric (median over episodes) | value |",
        "| --- | --- |",
    ]
    for label, key, fmt in (
        ("fusion frames", "fusion_frames", "{:.0f}"),
        ("held-out frames", "held_out_frames", "{:.0f}"),
        ("camera travel (m)", "camera_travel_m", "{:.3f}"),
        ("valid depth fraction", "median_valid_fraction", "{:.3f}"),
        ("raw fused points", "raw_points", "{:,.0f}"),
        ("raw MiB", "raw_mib", "{:.1f}"),
        (f"uniform {voxel:g} mm points", "uniform_points", "{:,.0f}"),
        (f"uniform {voxel:g} mm MiB", "uniform_mib", "{:.2f}"),
        (f"reference {ref:g} mm points", "reference_points", "{:,.0f}"),
        ("uniform held-out coverage", "uniform_coverage", "{:.3f}"),
        ("reference held-out coverage", "reference_coverage", "{:.3f}"),
        ("uniform held-out MAE (mm)", "uniform_mae_mm", "{:.2f}"),
        ("reference held-out MAE (mm)", "reference_mae_mm", "{:.2f}"),
        ("uniform MAE on shared pixels (mm)", "uniform_common_mae_mm", "{:.2f}"),
        ("reference MAE on shared pixels (mm)", "reference_common_mae_mm", "{:.2f}"),
        ("reference → uniform median (mm)", "reference_to_uniform_median_mm", "{:.2f}"),
        ("reference → uniform p95 (mm)", "reference_to_uniform_p95_mm", "{:.2f}"),
        ("reference points within 2 mm of uniform", "reference_within_2mm_of_uniform", "{:.3f}"),
    ):
        value = _median(done, key)
        lines.append(f"| {label} | {fmt.format(value) if value is not None else 'n/a'} |")
    lines += [
        "",
        "| episode | task | frames (fusion/held) | uniform pts | uniform MAE mm | ref MAE mm | status |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        if r["status"] == "completed":
            mae = f"{r['uniform_mae_mm']:.2f}" if r["uniform_mae_mm"] is not None else "n/a"
            ref_mae = f"{r['reference_mae_mm']:.2f}" if r["reference_mae_mm"] is not None else "n/a"
            lines.append(
                f"| {r['id']} | {r['task']} | {r['fusion_frames']}/{r['held_out_frames']} | "
                f"{r['uniform_points']:,} | {mae} | {ref_mae} | completed |"
            )
        else:
            lines.append(f"| {r['id']} | {r['task']} | | | | | {r['status']}: {r['reason'][:80]} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/scenario_a_baseline.yaml"))
    parser.add_argument("--output", type=Path, help="Defaults to the config's output (a new _NN run if it exists)")
    parser.add_argument("--reuse-frames", type=Path, help="Existing frames root with one subfolder per episode")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--limit", type=int, help="Only the first N raw-resolved episodes (smoke test)")
    parser.add_argument("--episodes", type=int, nargs="+", help="Only these LeRobot episode indices")
    parser.add_argument("--windows", type=Path, help="YAML {episode id: {start, end}}; only these episodes")
    parser.add_argument("--no-frame-clouds", action="store_true", help="Skip the per-frame PLY files")
    args = parser.parse_args()
    os.chdir(ROOT)
    settings = yaml.safe_load(args.config.read_text())
    settings["baseline"] = yaml.safe_load(Path(settings["baseline_config"]).read_text())
    workspace_bounds(settings["baseline"]["roi"])
    if args.no_frame_clouds:
        settings["frame_clouds"] = False
    episodes = yaml.safe_load(Path(settings["episodes"]).read_text())["episodes"]
    resolved = [e for e in episodes if e["raw_path"]]
    skipped = [
        dict(episode_index=e["episode_index"], task=e["task"], status=e["status"])
        for e in episodes
        if not e["raw_path"]
    ]
    if args.episodes:
        resolved = [e for e in resolved if e["episode_index"] in args.episodes]
    windows = {}
    if args.windows is not None:
        windows = yaml.safe_load(args.windows.read_text()) or {}
        resolved = [e for e in resolved if episode_name(e) in windows]
    if args.limit:
        resolved = resolved[: args.limit]
    output = create_run(args.output or settings["output"])
    frames_root = args.reuse_frames or output / "frames"
    print(f"Study output: {output} ({len(resolved)} episodes)", flush=True)
    manifest(output, {k: v for k, v in settings.items()}, sys.argv)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_episode, e, settings, output, frames_root, windows.get(episode_name(e))) for e in resolved
        ]
        rows = [future.result() for future in futures]
    save_csv(output / "episodes.csv", rows)
    map_rows, frame_rows = [], []
    for row in rows:
        if row["status"] != "completed":
            continue
        for name, target in (("maps.csv", map_rows), ("per_frame.csv", frame_rows)):
            with (output / row["id"] / name).open() as stream:
                target.extend(dict(episode=row["id"], **r) for r in csv.DictReader(stream))
    save_csv(output / "maps.csv", map_rows)
    save_csv(output / "per_frame.csv", frame_rows)
    save_json(output / "study.json", dict(config=settings, episodes=rows, not_in_raw=skipped))
    summary = summary_markdown(settings, rows, skipped)
    if args.windows is not None:
        summary += f"\nInput windows are the explicit observation ranges in `{args.windows}`.\n"
    (output / "summary.md").write_text(summary)
    print((output / "summary.md").read_text())


if __name__ == "__main__":
    main()
