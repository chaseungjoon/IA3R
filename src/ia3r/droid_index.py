"""Scenario-A task rule and LeRobot DROID → DROID Raw 1.0.1 episode resolution (PLAN.md §7–8).

LeRobot ``cadene/droid`` stores one task string per episode. ``KarlP/droid`` maps raw episode IDs
(``LAB+hash+YYYY-MM-DD-HHh-MMm-SSs``) to up to three instructions, so a task string names a small set of
candidate raw episodes. The candidate whose raw ``trajectory_length`` is one longer than the LeRobot
episode is the match (the LeRobot conversion drops the last observation).
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import pyarrow.parquet as pq
import requests

LEROBOT_REPO = "cadene/droid"
LEROBOT_URL = f"https://huggingface.co/datasets/{LEROBOT_REPO}/resolve/main/"
ANNOTATIONS_URL = "https://huggingface.co/KarlP/droid/resolve/main/droid_language_annotations.json"
BUCKET = "gresearch"
RAW_ROOT = "robotics/droid_raw/1.0.1/"
GCS_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
GCS_DOWNLOAD = f"https://storage.googleapis.com/{BUCKET}/"
CALIBRATION_URL = "https://calib.stereolabs.com/?SN="
LEROBOT_CAMERAS = ("exterior_image_1_left", "exterior_image_2_left", "wrist_image_left")

_VERB = r"(?:remove|take|pick|pull|grab|get|retrieve|move|unload|lift|extract)"
_TOOL = (
    r"(?:spatula|ladle|whisk|tongs|spoon|fork|knife|knives|utensil|wrench|screwdriver|scissors|turner|"
    r"chopsticks?|hammer|pliers|tool|peeler|scoop|skimmer|masher|cutlery|silverware|brush)s?"
)
_HOLDER = r"(?:holder|organi[sz]er|caddy|crock|knife block|utensil rack|cutlery rack|tool rack|rack)"
# Extraction verb, tool, then "from/out of/off" a holder. Dish/drying/draining/plate/spice racks are scenario B
# or unrelated containers.
SCENARIO_A_RULE = re.compile(
    rf"\b{_VERB}\b(?:\s+\S+){{0,6}}?\s+{_TOOL}\b.*?\b(?:from|out of|off)\s+(?:the\s+|a\s+|an\s+)?(?:\S+\s+){{0,3}}?"
    rf"(?<!dish )(?<!drying )(?<!draining )(?<!plate )(?<!spice ){_HOLDER}\b",
    re.IGNORECASE,
)
# Reviewed tool-from-holder tasks the rule misses (place/unhang verbs, T-handle, spanner).
SCENARIO_A_EXTRA = frozenset({12583, 17349, 22659, 27880})


def is_scenario_a(task_index, task):
    return task_index in SCENARIO_A_EXTRA or bool(SCENARIO_A_RULE.search(task))


def normalize(text):
    return " ".join(text.lower().split()).rstrip(".")


def lerobot_files(episode_index, chunk_size=1000):
    """Repository-relative parquet and video paths of one LeRobot v2.1 episode."""
    chunk = f"chunk-{episode_index // chunk_size:03d}"
    name = f"episode_{episode_index:06d}"
    return [
        f"data/{chunk}/{name}.parquet",
        *(f"videos/{chunk}/observation.images.{camera}/{name}.mp4" for camera in LEROBOT_CAMERAS),
    ]


def annotation_index(annotations):
    """Normalized instruction → raw episode IDs."""
    index = {}
    for episode_id, instructions in annotations.items():
        for text in instructions.values():
            if text:
                index.setdefault(normalize(text), set()).add(episode_id)
    return index


def raw_episode_index(metadata_names):
    """Raw episode ID → bucket prefix of its folder, from ``.../metadata_<id>.json`` object names."""
    index = {}
    for name in metadata_names:
        folder, leaf = name.rsplit("/", 1)
        index[leaf.removeprefix("metadata_").removesuffix(".json")] = folder + "/"
    return index


def resolve(episodes, tasks, by_text, raw, trajectory_lengths):
    """Match each LeRobot episode to one raw folder.

    ``episodes``: dicts with ``episode_index``, ``length`` and ``task_index``. ``trajectory_lengths``: raw ID →
    ``trajectory_length`` for every candidate present in ``raw``. A raw episode is assigned at most once.
    Status: ``resolved``, ``ambiguous`` (several candidates with the matching length), ``not_in_raw_release``
    (annotated IDs missing from Raw 1.0.1) or ``length_mismatch``/``no_annotation``.
    """
    rows = []
    for ep in episodes:
        task = tasks[ep["task_index"]]
        candidates = sorted(by_text.get(normalize(task), ()))
        available = [c for c in candidates if c in raw]
        matches = [c for c in available if trajectory_lengths.get(c) == ep["length"] + 1]
        rows.append(dict(ep, task=task, candidates=candidates, available=available, matches=matches))
    taken = set()
    changed = True
    while changed:
        changed = False
        open_rows = [row for row in rows if row.get("raw_id") is None]
        claims = {}
        for row in open_rows:
            for c in row["matches"]:
                if c not in taken:
                    claims[c] = claims.get(c, 0) + 1
        for row in open_rows:
            free = [c for c in row["matches"] if c not in taken]
            # Assign only uncontested pairs; equal-length episodes with the same task stay ambiguous.
            if len(free) == 1 and claims[free[0]] == 1:
                row["raw_id"] = free[0]
                taken.add(free[0])
                changed = True
    out = []
    for row in rows:
        raw_id = row.get("raw_id")
        if raw_id:
            status = "resolved"
        elif not row["candidates"]:
            status = "no_annotation"
        elif [c for c in row["matches"] if c not in taken]:
            status = "ambiguous"
        elif len(row["available"]) < len(row["candidates"]):
            status = "not_in_raw_release"
        else:
            status = "length_mismatch"
        out.append(
            dict(
                episode_index=row["episode_index"],
                task_index=row["task_index"],
                task=row["task"],
                lerobot_length=row["length"],
                status=status,
                raw_id=raw_id,
                raw_path=raw[raw_id][len(RAW_ROOT) :].rstrip("/") if raw_id else None,
                raw_trajectory_length=trajectory_lengths.get(raw_id),
                length_matches=[] if raw_id else [c for c in row["matches"] if c not in taken],
                candidates={c: (raw[c][len(RAW_ROOT) :].rstrip("/") if c in raw else None) for c in row["candidates"]},
            )
        )
    return out


class Bucket:
    """Anonymous, paginated access to the public ``gresearch`` bucket."""

    def __init__(self, session=None):
        self.http = session or requests.Session()

    def list(self, prefix, delimiter=None, match_glob=None):
        """All objects (name, size) and sub-prefixes below ``prefix``."""
        items, prefixes, token = [], [], None
        while True:
            params = dict(prefix=prefix, maxResults=1000, fields="items(name,size),prefixes,nextPageToken")
            if delimiter:
                params["delimiter"] = delimiter
            if match_glob:
                params["matchGlob"] = match_glob
            if token:
                params["pageToken"] = token
            response = self.http.get(GCS_API, params=params, timeout=60)
            response.raise_for_status()
            page = response.json()
            items += [(item["name"], int(item["size"])) for item in page.get("items", [])]
            prefixes += page.get("prefixes", [])
            token = page.get("nextPageToken")
            if not token:
                return items, prefixes

    def metadata_names(self, jobs=16):
        """Every ``metadata_*.json`` in Raw 1.0.1 (success and failure), one listing per lab."""
        _, labs = self.list(RAW_ROOT, delimiter="/")
        with ThreadPoolExecutor(jobs) as pool:
            pages = pool.map(lambda lab: self.list(lab, match_glob="**/metadata_*.json")[0], labs)
        return sorted(name for page in pages for name, _ in page)


def download(http, url, path, size=None, chunk=1 << 20):
    """Stream ``url`` to ``path`` atomically. Skips an existing file of the expected size."""
    path = Path(path)
    if path.is_file() and (size is None or path.stat().st_size == size):
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False)
    pending = Path(stream.name)
    try:
        with stream, http.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            for block in response.iter_content(chunk):
                stream.write(block)
            written = stream.tell()
        if size is not None and written != size:
            raise OSError(f"Size mismatch for {url}: expected {size} bytes")
        pending.replace(path)
        return written
    finally:
        pending.unlink(missing_ok=True)


def read_jsonl(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def lerobot_state(parquet):
    return np.asarray(pq.read_table(parquet, columns=["observation.state"]).column(0).to_pylist(), dtype=float)


def raw_state(h5_path):
    with h5py.File(h5_path, "r") as h5:
        state = h5["observation/robot_state"]
        return np.column_stack((state["cartesian_position"][:], state["gripper_position"][:]))


def same_trajectory(lerobot, raw, tolerance=1e-4):
    """LeRobot ``observation.state`` (xyz, euler, pad, gripper) equals the first rows of the raw robot state."""
    n = len(lerobot)
    if len(raw) < n:
        return False
    xyz = np.abs(raw[:n, :3] - lerobot[:, :3]).max()
    gripper = np.abs(raw[:n, 6] - lerobot[:, 7]).max()
    return bool(xyz < tolerance and gripper < tolerance)
