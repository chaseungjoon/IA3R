"""Rebuild the meeting's native DROID cohort and run every comparison and memory condition."""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ia3r import config as cfg
from ia3r.artifacts import create_run, save_csv, save_json
from ia3r.frames import FrameRun, sample
from ia3r.roi import Box

ROOT = Path(__file__).resolve().parents[1]
BASELINE_CONFIG = Path("configs/baseline_clvr_native.yaml")
IA3R_CONFIG = Path("configs/clvr.yaml")
COHORT = Path("configs/meeting_episodes.yaml")
DROID_URI = "gs://gresearch/robotics/droid_raw/1.0.1/"
MAX_FRAMES = 23


def read_json(path):
    return json.loads(path.read_text())


def invoke(module, args, log):
    with log.open("w") as stream:
        return subprocess.run(
            [sys.executable, "-m", module, *map(str, args)], stdout=stream, stderr=subprocess.STDOUT, check=False
        ).returncode


def prepare_frames(episode, frames_root, reuse, logs):
    name, source = episode["id"], episode["source"]
    directory = frames_root / name
    first, last, stride = episode["window"]
    uri = DROID_URI + source
    if not reuse:
        invoke(
            "droid_fusion.cli",
            [
                "run",
                "--config",
                BASELINE_CONFIG,
                "--episode-uri",
                uri,
                "--output",
                directory,
                "--start-frame",
                first,
                "--end-frame",
                last,
                "--stride",
                stride,
                "--max-frames",
                MAX_FRAMES,
            ],
            logs / f"{name}-frames.log",
        )
    raw_manifest = read_json(directory / "run_manifest.json")
    settings = raw_manifest["config"]
    command = raw_manifest["command"]
    baseline = yaml.safe_load(BASELINE_CONFIG.read_text())
    baseline.update(max_frames=MAX_FRAMES)
    baseline.pop("output")
    expected = {"start_frame": first, "end_frame": last, "stride": stride}
    if (
        command[command.index("--episode-uri") + 1] != uri
        or settings["overrides"] != expected
        or any(settings.get(key) != value for key, value in baseline.items())
    ):
        raise ValueError(f"{directory} does not match the cohort's source, window and baseline settings")
    failure = directory / "failure.json"
    if failure.is_file():
        reason = read_json(failure)["reason"]
        if episode.get("expected_rejection") and reason.startswith(episode["expected_rejection"]):
            return directory, reason
        raise ValueError(f"{name} failed frame preparation: {reason}")
    if "expected_rejection" in episode:
        raise ValueError(f"{name} now passes frame preparation and needs a fusion-only ROI annotation")
    if read_json(directory / "metrics.json")["status"] != "completed":
        raise ValueError(f"{directory} has an incomplete stereo run")
    return directory, None


def run_condition(command, config, root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{command}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    log = root / f"{command}.log"
    if invoke("ia3r", [command, "--config", path], log):
        raise RuntimeError(f"{command} failed. See {log}")
    return read_json(root / command / "results.json")


def run_episode(episode, output, frames_root, reuse):
    name = episode["id"]
    frames, rejection = prepare_frames(episode, frames_root, reuse, output / "logs")
    if rejection:
        print(f"{name}: {rejection}", flush=True)
        return {**episode, "status": "rejected", "reason": rejection}
    root = output / name
    config = cfg.load(IA3R_CONFIG, frames, root, episode["manual_box_m"])
    config["episode_dir"] = str(Path("baseline/data/episodes") / episode["source"])
    comparison = run_condition("compare", config, root)
    methods = comparison["methods"]
    if (
        set(methods) != set(config["methods"])
        or any(not row["budget_feasible"] for row in methods.values())
        or any(row["common_mae_mm"] is None for row in methods.values())
    ):
        raise ValueError(f"{name} is missing a method, a matched budget or shared evaluation support. See {root}")
    # Measure the manual map from the comparison even if B alone could use a finer inner voxel.
    config["adaptive"]["inner_voxel_candidates_m"] = [comparison["budget"]["inner_voxel_m"]]
    memory = run_condition("memory", config, root)
    if (
        not memory["source"]["native"]
        or any(row["status"] != "completed" for row in memory["conditions"])
        or memory["conditions"][-1]["final_points"] != methods["manual"]["points"]
    ):
        raise ValueError(f"{name} has incomplete memory results or a different B map. See {root}")
    print(f"{name}: {len(comparison['fusion'])} fusion, {len(comparison['held_out'])} held out", flush=True)
    return {**episode, "status": "completed", "frames_run": str(frames), "comparison": comparison, "memory": memory}


def historical_clvr(original, output):
    root = output / "clvr-191050-historical-mask"
    config = cfg.load(IA3R_CONFIG, original["frames_run"], root, original["manual_box_m"])
    config["masks"]["workspace_m"][2::3] = [-0.12, 0.16]
    compare = run_condition("compare", config, root)
    run = FrameRun(config["frames_run"])
    roi = Box(original["manual_box_m"])
    workspace = [*config["masks"]["workspace_m"]]
    workspace[2::3] = [None, None]
    support = []
    for observation in run.held_out:
        view = run.view(observation).subsample(config["evaluation"]["pixel_stride"])
        points = sample(view, workspace, config["masks"]["mask_rows"]).xyz
        inside = points[roi.contains(points)]
        support.append(
            dict(
                observation=observation,
                roi_pixels=len(inside),
                roi_above_original_cap=int(np.count_nonzero(inside[:, 2] > 0.16)),
            )
        )
    return dict(comparison=compare, uncapped_support=support)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/ia3r/meeting_uncapped/study"))
    parser.add_argument("--reuse-frames", type=Path, help="Existing native frames root with one subfolder per episode")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = create_run(args.output)
    print(f"Study output: {output}", flush=True)
    frames_root = args.reuse_frames or output / "frames"
    episodes = yaml.safe_load(COHORT.read_text())["episodes"]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(run_episode, episode, output, frames_root, args.reuse_frames is not None)
            for episode in episodes
        ]
        results = [future.result() for future in futures]
    historical = historical_clvr(next(episode for episode in results if episode["id"] == "clvr-191050"), output)
    save_json(output / "study.json", dict(episodes=results, historical_clvr=historical))
    method_rows, frame_rows = [], []
    for episode in results:
        if episode["status"] != "completed":
            continue
        name = episode["id"]
        method_rows.extend(dict(episode=name, **row) for row in episode["comparison"]["methods"].values())
        with (output / name / "compare" / "per_frame.csv").open() as stream:
            frame_rows.extend(dict(episode=name, **row) for row in csv.DictReader(stream))
    save_csv(output / "per_episode.csv", method_rows)
    save_csv(output / "per_frame.csv", frame_rows)


if __name__ == "__main__":
    main()
