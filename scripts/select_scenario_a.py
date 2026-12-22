"""Select scenario A (tool out of a holder) from LeRobot DROID and resolve each episode to DROID Raw 1.0.1.

Writes configs/scenario_a_episodes.yaml. Metadata caches go to data/droid/meta and the raw metadata JSON of
every candidate to data/droid/raw/1.0.1/<lab>/<status>/<date>/<episode>/.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import yaml

from ia3r import droid_index as di

ROOT = Path(__file__).resolve().parents[1]


def fetch(http, url, path):
    di.download(http, url, path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "droid")
    parser.add_argument("--output", type=Path, default=ROOT / "configs" / "scenario_a_episodes.yaml")
    parser.add_argument("--refresh-index", action="store_true", help="Re-list Raw 1.0.1 metadata objects")
    args = parser.parse_args()
    http = requests.Session()
    meta = args.data / "meta"
    tasks_path = fetch(http, di.LEROBOT_URL + "meta/tasks.jsonl", meta / "lerobot_tasks.jsonl")
    episodes_path = fetch(http, di.LEROBOT_URL + "meta/episodes.jsonl", meta / "lerobot_episodes.jsonl")
    annotations_path = fetch(http, di.ANNOTATIONS_URL, meta / "droid_language_annotations.json")
    index_path = meta / "raw_1.0.1_metadata_objects.json"
    if args.refresh_index or not index_path.is_file():
        index_path.write_text(json.dumps(di.Bucket(http).metadata_names()))

    tasks = {row["task_index"]: row["task"] for row in di.read_jsonl(tasks_path)}
    task_ids = {text: index for index, text in tasks.items()}
    chosen = {index for index, text in tasks.items() if di.is_scenario_a(index, text)}
    episodes = []
    for row in di.read_jsonl(episodes_path):
        index = task_ids.get(row["tasks"][0]) if row["tasks"] else None
        if index in chosen:
            episodes.append(dict(episode_index=row["episode_index"], length=row["length"], task_index=index))
    by_text = di.annotation_index(json.loads(annotations_path.read_text()))
    raw = di.raw_episode_index(json.loads(index_path.read_text()))

    candidates = {c for ep in episodes for c in by_text.get(di.normalize(tasks[ep["task_index"]]), ()) if c in raw}
    raw_dir = args.data / "raw" / "1.0.1"

    def metadata(raw_id):
        prefix = raw[raw_id]
        path = raw_dir / prefix[len(di.RAW_ROOT) :] / f"metadata_{raw_id}.json"
        di.download(http, di.GCS_DOWNLOAD + prefix + path.name, path)
        return raw_id, json.loads(path.read_text())

    with ThreadPoolExecutor(16) as pool:
        metas = dict(pool.map(metadata, sorted(candidates)))
    rows = di.resolve(episodes, tasks, by_text, raw, {k: v["trajectory_length"] for k, v in metas.items()})
    lerobot_dir = args.data / "lerobot"

    def states(row):
        parquet = lerobot_dir / di.lerobot_files(row["episode_index"])[0]
        di.download(http, di.LEROBOT_URL + di.lerobot_files(row["episode_index"])[0], parquet)
        options = [row["raw_id"]] if row["raw_id"] else row["length_matches"]
        found = {}
        for raw_id in options:
            h5 = raw_dir / raw[raw_id][len(di.RAW_ROOT) :] / "trajectory.h5"
            di.download(http, di.GCS_DOWNLOAD + raw[raw_id] + "trajectory.h5", h5)
            found[raw_id] = di.same_trajectory(di.lerobot_state(parquet), di.raw_state(h5))
        return found

    with ThreadPoolExecutor(8) as pool:
        checks = list(pool.map(states, rows))
    used = set()
    for row, found in zip(rows, checks, strict=True):
        same = [raw_id for raw_id, ok in found.items() if ok]
        verified = [raw_id for raw_id in same if raw_id not in used]
        if len(verified) == 1:
            used.add(verified[0])
            row.update(
                status="resolved",
                raw_id=verified[0],
                length_matches=[],
                raw_path=raw[verified[0]][len(di.RAW_ROOT) :].rstrip("/"),
                raw_trajectory_length=metas[verified[0]]["trajectory_length"],
            )
        elif found:
            missing = None in row["candidates"].values()
            status = "ambiguous" if same else "not_in_raw_release" if missing else "state_mismatch"
            row.update(status=status, raw_id=None, raw_path=None, raw_trajectory_length=None, length_matches=same)
        row["state_verified"] = row["status"] == "resolved"
    for row in rows:
        m = metas.get(row["raw_id"])
        if m:
            row.update(
                wrist_serial=str(m["wrist_cam_serial"]),
                ext1_serial=str(m["ext1_cam_serial"]),
                ext2_serial=str(m["ext2_cam_serial"]),
                building=m.get("building"),
                scene_id=m.get("scene_id"),
            )
    counts = Counter(row["status"] for row in rows)
    document = dict(
        scenario="A · take a tool or utensil out of a holder",
        source=dict(
            lerobot=di.LEROBOT_REPO,
            raw=f"gs://{di.BUCKET}/{di.RAW_ROOT}",
            annotations=di.ANNOTATIONS_URL,
            rule="ia3r.droid_index.SCENARIO_A_RULE + SCENARIO_A_EXTRA",
            matching="normalized task string in KarlP/droid annotations; raw trajectory_length == "
            "LeRobot length + 1; LeRobot observation.state equals the first raw cartesian and "
            "gripper states; each raw episode assigned once",
        ),
        summary=dict(
            tasks=len(chosen),
            episodes=len(rows),
            frames=sum(r["lerobot_length"] for r in rows),
            **{f"status_{k}": v for k, v in sorted(counts.items())},
        ),
        episodes=sorted(rows, key=lambda r: r["episode_index"]),
    )
    args.output.write_text(
        "# Generated by scripts/select_scenario_a.py. Do not edit by hand.\n"
        + yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120)
    )
    print(f"{len(chosen)} tasks, {len(rows)} episodes: {dict(counts)} → {args.output}")


if __name__ == "__main__":
    main()
