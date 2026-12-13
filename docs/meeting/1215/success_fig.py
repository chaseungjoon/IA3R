"""Clean grasp success on the 400 held-out scenes (pad-height rule) for the 12/15 meeting.

    uv run python docs/meeting/1215/success_fig.py outputs/scenario_a/sim_step7_eval docs/meeting/1215/success.png
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

ARMS = [("ideal+zone", "깊이 정확 (ideal)"), ("stereo+zone", "stereo 깊이")]
PLANNERS = [("uniform", "균일 5 mm", "#7f8a99"), ("contact", "접촉 ROI", "#1f5fbf"),
            ("shifted_contact", "옮긴 ROI", "#9fb7d9"), ("truth", "정답 형상", "#2e8b57"),
            ("nominal", "계획 없이 잡기", "#c25b00")]


def draw(directory, output):
    rows = list(csv.DictReader((directory / "maps.csv").open()))
    n = len({r["scene"] for r in rows})
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, ax = plt.subplots(figsize=(7.6, 3.4), layout="constrained")
    width = 0.16
    for j, (name, label, color) in enumerate(PLANNERS):
        counts = [sum(r["clean_success"] == "True" for r in rows if r["condition"] == arm and r["map"] == name)
                  for arm, _ in ARMS]
        x = np.arange(len(ARMS)) + (j - 2) * width
        bars = ax.bar(x, np.array(counts) / n, width, color=color, label=label)
        for bar, c in zip(bars, counts, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, str(c), ha="center", fontsize=8)
    ax.set_xticks(range(len(ARMS)), [a[1] for a in ARMS])
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel(f"파지 성공 비율 ({n}장면)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, frameon=False, ncols=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.savefig(output, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.directory, args.output)
