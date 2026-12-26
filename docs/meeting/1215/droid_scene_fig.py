"""DROID scenario-A examples for the 12/15 meeting: exterior and wrist frames shortly before the grasp.

uv run python docs/meeting/1215/droid_scene_fig.py docs/meeting/1215/droid_scene.png
"""

import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import yaml  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
# (episode, exterior camera, caption)
EXAMPLES = [
    ("05716-iprl", "ext2_serial", "IPRL · 금속 꽂이에서 나무 뒤집개"),
    ("15007-iris", "ext1_serial", "IRIS · 금속 꽂이에서 나무 숟가락"),
]
BEFORE = 25  # frames before the target close


def frame(mp4, index, path):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(mp4),
            "-vf",
            f"select=eq(n\\,{index})",
            "-vframes",
            "1",
            str(path),
        ],
        check=True,
    )
    return plt.imread(path)


def draw(output):
    episodes = {
        f"{e['episode_index']:05d}": e
        for e in yaml.safe_load((ROOT / "configs/scenario_a_episodes.yaml").read_text())["episodes"]
    }
    table = {r["id"]: r for r in csv.DictReader((ROOT / "outputs/scenario_a/episode_table/episodes.csv").open())}
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.3), layout="constrained")
    with tempfile.TemporaryDirectory() as tmp:
        for row, (eid, camera, caption) in zip(axes, EXAMPLES, strict=True):
            e = episodes[eid.split("-")[0]]
            mp4 = ROOT / "data/droid/raw/1.0.1" / e["raw_path"] / "recordings/MP4"
            index = max(0, int(table[eid]["target_close"]) - BEFORE)
            for ax, serial, label in ((row[0], e[camera], "외부 카메라"), (row[1], e["wrist_serial"], "손목 카메라")):
                ax.imshow(frame(mp4 / f"{serial}.mp4", index, Path(tmp) / f"{eid}_{serial}.jpg"))
                ax.set_title(f"{caption} · {label}", fontsize=8.5)
                ax.set_xticks([])
                ax.set_yticks([])
    fig.savefig(output, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output.resolve())
