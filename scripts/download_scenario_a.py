"""Download everything for scenario A: full DROID Raw 1.0.1 folders (HDF5, SVO stereo, MP4 incl. stereo MP4),
ZED factory calibrations for every camera, and the LeRobot parquet + videos of all scenario-A episodes.

Reads configs/scenario_a_episodes.yaml (scripts/select_scenario_a.py). Layout under --data:
  raw/1.0.1/<lab>/<status>/<date>/<episode>/...   mirror of gs://gresearch/robotics/droid_raw/1.0.1
  raw/1.0.1/.../SN<serial>.conf                    Stereolabs factory calibration (wrist, ext1, ext2)
  lerobot/{meta,data,videos}/...                   subset of huggingface.co/datasets/cadene/droid
  scenario_a_download.json                         per-file sizes and totals
Existing files of the expected size are skipped, so the command resumes.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests
import yaml
from requests.adapters import HTTPAdapter

from ia3r import droid_index as di

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3


def session(jobs):
    http = requests.Session()
    adapter = HTTPAdapter(pool_connections=jobs, pool_maxsize=jobs, max_retries=3)
    http.mount("https://", adapter)
    return http


def calibration(http, path, serial):
    if not path.is_file():
        di.download(http, di.CALIBRATION_URL + serial, path)
    if not path.read_bytes().lstrip().startswith(b"["):
        path.unlink()
        raise ValueError(f"Invalid Stereolabs calibration for serial {serial}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, default=ROOT / "configs" / "scenario_a_episodes.yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "droid")
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--skip-lerobot", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if args.skip_raw and args.skip_lerobot:
        parser.error("choose at least one of raw DROID or LeRobot")
    http = session(args.jobs)
    bucket = di.Bucket(http)
    episodes = yaml.safe_load(args.episodes.read_text())["episodes"]
    raw_dir = args.data / "raw" / "1.0.1"
    jobs = []  # (url, path, size or None, group)
    if not args.skip_raw:
        prefixes = [di.RAW_ROOT + e["raw_path"] + "/" for e in episodes if e["raw_path"]]
        with ThreadPoolExecutor(args.jobs) as pool:
            listings = list(pool.map(lambda prefix: bucket.list(prefix)[0], prefixes))
        for prefix, objects in zip(prefixes, listings, strict=True):
            if not any(name.endswith("trajectory.h5") for name, _ in objects):
                raise ValueError(f"gs://{di.BUCKET}/{prefix} has no trajectory.h5")
            jobs += [
                (di.GCS_DOWNLOAD + quote(name, safe="/"), raw_dir / name[len(di.RAW_ROOT) :], size, "raw")
                for name, size in objects
            ]
    if not args.skip_lerobot:
        lerobot = args.data / "lerobot"
        for name in ("meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl", "meta/episodes_stats.jsonl"):
            jobs.append((di.LEROBOT_URL + name, lerobot / name, None, "lerobot"))
        for e in episodes:
            jobs += [
                (di.LEROBOT_URL + name, lerobot / name, None, "lerobot")
                for name in di.lerobot_files(e["episode_index"])
            ]

    planned = sum(size or 0 for *_, size, _ in jobs)
    print(f"{len(jobs)} files, {planned / GIB:.2f} GiB of listed raw objects", flush=True)

    def fetch(job):
        url, path, size, group = job
        transferred = di.download(http, url, path, size)
        return dict(
            path=str(path.relative_to(args.data)),
            url=url,
            group=group,
            size_bytes=path.stat().st_size,
            transferred_bytes=transferred,
        )

    files = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for count, row in enumerate(pool.map(fetch, jobs), 1):
            files.append(row)
            if count % 100 == 0:
                print(f"  {count}/{len(jobs)}", flush=True)

    calibrations = []
    if not args.skip_raw:
        for e in episodes:
            if not e["raw_path"]:
                continue
            for role in ("wrist", "ext1", "ext2"):
                serial = e[f"{role}_serial"]
                path = calibration(http, raw_dir / e["raw_path"] / f"SN{serial}.conf", serial)
                calibrations.append(
                    dict(
                        episode_index=e["episode_index"],
                        role=role,
                        serial=serial,
                        path=str(path.relative_to(args.data)),
                    )
                )
        missing = [
            e["episode_index"]
            for e in episodes
            if e["raw_path"]
            and not (raw_dir / e["raw_path"] / "recordings" / "SVO" / f"{e['wrist_serial']}.svo").is_file()
        ]
        if missing:
            raise ValueError(f"Wrist SVO missing for LeRobot episodes {missing}")

    totals = {}
    for row in files:
        totals.setdefault(row["group"], dict(files=0, bytes=0))
        totals[row["group"]]["files"] += 1
        totals[row["group"]]["bytes"] += row["size_bytes"]
    for value in totals.values():
        value["gib"] = round(value["bytes"] / GIB, 3)
    manifest = dict(
        episodes_config=str(args.episodes),
        raw_episodes=sum(1 for e in episodes if e["raw_path"]),
        lerobot_episodes=len(episodes),
        totals=totals,
        calibrations=calibrations,
        files=files,
    )
    args.data.mkdir(parents=True, exist_ok=True)
    (args.data / "scenario_a_download.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
