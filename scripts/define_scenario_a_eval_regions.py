"""Fix the scenario-A evaluation region of every completed episode (PLAN.md §8.3 next step 2).

Per episode, from FK and the episode table only (configs/scenario_a_evaluation.yaml):
- contact: the box between the open Robotiq pads at the target close
- passage: the open-gripper envelope, grown by the margin, at every observation from the input-window start to
  the target close
- region: contact ∪ passage
Window-mismatch episodes use the baseline run on the window that ends just before the target close.

Reports, per part, the 5 mm and 2 mm map points inside and the observed held-out pixels inside (same pixel
stride, row mask and workspace as the baseline evaluation), and draws one overlay per episode on its last
held-out frame. Writes regions.json, episodes.csv, per_frame.csv, summary.md and previews/ to the output.

    uv run python scripts/define_scenario_a_eval_regions.py
"""

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from ia3r.artifacts import save_csv, save_json
from ia3r.frames import FrameRun, observed_mask
from ia3r.roi import gripper_region

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from annotate_scenario_a_episodes import read_ply_xyz  # noqa: E402

PARTS = ("contact", "passage", "region")
COLORS = dict(passage=(40, 120, 255), contact=(255, 40, 40))


def regions_for(ee_poses, start, target, labels, config):
    g = config["gripper"]
    return gripper_region(
        ee_poses,
        start,
        target,
        labels["tcp_offset_m"],
        labels["pad_box_m"],
        g["open_envelope_lo_m"],
        g["open_envelope_hi_m"],
        config["passage_margin_m"],
    )


def measure(episode, labels, config, workspace, rows, previews):
    run = FrameRun(episode["frames_run"])
    regions = regions_for(run.ee_poses, episode["sweep_start"], episode["target_close"], labels, config)
    clouds = Path(episode["maps"]) / episode["id"] / "clouds"
    result = dict(episode)
    for voxel in (5, 2):
        xyz = read_ply_xyz(clouds / f"uniform_{voxel}mm.ply")
        for part in PARTS:
            result[f"{part}_map_{voxel}mm_points"] = int(regions[part].contains(xyz).sum())
    ev = config["evaluation"]
    per_frame, totals, last = [], dict.fromkeys(("observed", *PARTS), 0), None
    for observation in run.held_out:
        view = run.view(observation).subsample(ev["pixel_stride"])
        observed, samples = observed_mask(view, workspace, rows)
        inside = {part: regions[part].contains(samples.xyz) for part in PARTS}
        counts = dict(observed=int(observed.sum()), **{part: int(inside[part].sum()) for part in PARTS})
        per_frame.append(
            dict(id=episode["id"], observation=observation, **{f"{k}_pixels": v for k, v in counts.items()})
        )
        for key, value in counts.items():
            totals[key] += value
        last = (view, samples, inside)
    frames = len(run.held_out)
    result.update(held_out_frames=frames, observed_pixels=totals["observed"])
    for part in PARTS:
        counted = [f[f"{part}_pixels"] for f in per_frame]
        result.update(
            {
                f"{part}_pixels": totals[part],
                f"{part}_pixel_fraction": round(totals[part] / totals["observed"], 4),
                f"{part}_frames_ok": sum(c >= ev["min_pixels"] for c in counted),
                f"{part}_pixels_per_frame_median": float(np.median(counted)),
            }
        )
    view, samples, inside = last
    image = view.rgb.copy()
    for part in ("passage", "contact"):
        v, u = samples.pixels[0][inside[part]], samples.pixels[1][inside[part]]
        image[v, u] = (0.4 * image[v, u] + 0.6 * np.array(COLORS[part])).astype(np.uint8)
    Image.fromarray(image).save(previews / f"{episode['id']}.jpg", quality=85)
    return result, per_frame


def summary_markdown(config, labels, rows):
    g, ev = config["gripper"], config["evaluation"]
    size = (np.array(g["open_envelope_hi_m"]) - np.array(g["open_envelope_lo_m"])) * 1000
    med = lambda key: np.median([r[key] for r in rows])  # noqa: E731
    lines = [
        "# Scenario A · fixed evaluation regions (PLAN.md §8.3 step 2)",
        "",
        f"{len(rows)} episodes. contact = box between the open pads at the target close "
        f"({' × '.join(f'{v * 1000:g}' for v in labels['pad_box_m'])} mm, centre {labels['tcp_offset_m']} m below "
        f"panda_link8). passage = open Robotiq 2F-85 envelope ({' × '.join(f'{v:.1f}' for v in size)} mm) grown by "
        f"{config['passage_margin_m'] * 1000:g} mm, at every observation from the input-window start to the target "
        f"close. region = contact ∪ passage. Held-out pixels: stride {ev['pixel_stride']}, baseline row mask and "
        f"workspace; a frame counts when it has ≥ {ev['min_pixels']} pixels in the part.",
        "",
        "| | contact | passage | region |",
        "| --- | --- | --- | --- |",
        "| 5 mm / 2 mm map points (median) | "
        + " | ".join(f"{med(f'{p}_map_5mm_points'):.0f} / {med(f'{p}_map_2mm_points'):.0f}" for p in PARTS)
        + " |",
        "| held-out pixels per frame (median) | "
        + " | ".join(f"{med(f'{p}_pixels_per_frame_median'):.0f}" for p in PARTS)
        + " |",
        "| share of observed held-out pixels (median) | "
        + " | ".join(f"{med(f'{p}_pixel_fraction'):.3f}" for p in PARTS)
        + " |",
        "| episodes with no counted frame | "
        + " | ".join(str(sum(r[f"{p}_frames_ok"] == 0 for r in rows)) for p in PARTS)
        + " |",
        "",
        "| episode | run | sweep | poses | contact 5/2 mm | passage 5/2 mm | contact px/frame · frames ok | "
        "region px/frame · frames ok | region share |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['id']} | {Path(r['maps']).name} | {r['sweep_start']}–{r['target_close']} | {r['poses']} | "
            f"{r['contact_map_5mm_points']}/{r['contact_map_2mm_points']} | {r['passage_map_5mm_points']}/"
            f"{r['passage_map_2mm_points']} | {r['contact_pixels_per_frame_median']:.0f} · {r['contact_frames_ok']}/"
            f"{r['held_out_frames']} | {r['region_pixels_per_frame_median']:.0f} · {r['region_frames_ok']}/"
            f"{r['held_out_frames']} | {r['region_pixel_fraction']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/scenario_a_evaluation.yaml"))
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    config = yaml.safe_load(args.config.read_text())
    labels = yaml.safe_load(Path(config["labels"]).read_text())["settings"]
    study = json.loads((Path(config["baseline"]) / "study.json").read_text())["config"]
    workspace, rows = study["baseline"]["roi"], study["baseline"]["mask_rows"]
    runs = {}
    for name in ("baseline", "target_window_baseline"):
        with (Path(config[name]) / "episodes.csv").open() as stream:
            runs[name] = {r["id"]: r for r in csv.DictReader(stream) if r["status"] == "completed"}
    episodes = []
    with Path(config["episode_table"]).open() as stream:
        for r in csv.DictReader(stream):
            source = "target_window_baseline" if r.get("a_window") else "baseline"
            if source == "target_window_baseline" and r["id"] not in runs[source]:
                raise ValueError(f"{r['id']} has a target window but no completed run in {config[source]}")
            window = json.loads(r["a_window"]) if r.get("a_window") else [int(r["window_start"]), int(r["window_end"])]
            target = int(r["target_close"])
            episodes.append(
                dict(
                    id=r["id"],
                    frames_run=runs[source][r["id"]]["frames_run"],
                    maps=config[source],
                    window=window,
                    sweep_start=window[0],
                    target_close=target,
                    poses=target - window[0] + 1,
                )
            )
    output = Path(config["output"])
    previews = output / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(measure, e, labels, config, workspace, rows, previews) for e in episodes]
        results = [f.result() for f in futures]
    table = [r for r, _ in results]
    save_csv(
        output / "episodes.csv", [{k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()} for r in table]
    )
    save_csv(output / "per_frame.csv", [f for _, frames in results for f in frames])
    save_json(
        output / "regions.json",
        dict(
            config=config,
            labels=dict(tcp_offset_m=labels["tcp_offset_m"], pad_box_m=labels["pad_box_m"]),
            episodes={
                e["id"]: dict(
                    frames_run=e["frames_run"],
                    maps=e["maps"],
                    window=e["window"],
                    sweep=[e["sweep_start"], e["target_close"]],
                    contact_pose=e["target_close"],
                )
                for e in episodes
            },
        ),
    )
    (output / "summary.md").write_text(summary_markdown(config, labels, table))
    print(f"{len(table)} episodes → {output}")


if __name__ == "__main__":
    main()
