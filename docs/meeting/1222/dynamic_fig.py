"""Dynamic modifier: the target is pushed 3–8 cm and turned ≤ 30° halfway through the observation. Lifted rate
with all frames fused (stale: the early frames still show the old pose) vs only the frames after the push (update)
(12/22 meeting).

    uv run python docs/meeting/1222/dynamic_fig.py outputs/harder_scenarios/study/dynamic docs/meeting/1222/dynamic.png
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

FAMILIES = ("clutter", "shelf", "bin", "thin")
BARS = [
    ("stale", ("top", "none"), "stale · no check", "#f0b27a"),
    ("stale", ("uniform", "R1"), "stale · uniform R1", "#a3abb7"),
    ("update", ("top", "none"), "update · no check", "#c25b00"),
    ("update", ("uniform", "R1"), "update · uniform R1", "#1f5fbf"),
    ("update", ("uniform", "R2"), "update · uniform R2", "#9fb7d9"),
    ("update", ("truth", "R1"), "update · true surfaces R1", "#2e8b57"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    by = defaultdict(list)
    for r in csv.DictReader((args.directory / "decisions.csv").open()):
        by[(r["condition"], r["family"], r["planner"], r["rule"])].append(r["lifted"] == "True")
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained", sharey=True)
    width = 0.13
    for ax, depth in zip(axes, ("ideal", "stereo"), strict=True):
        for j, (policy, key, label, color) in enumerate(BARS):
            vals = [by[(f"{depth}_{policy}", f, *key)] for f in FAMILIES]
            x = np.arange(len(FAMILIES)) + (j - (len(BARS) - 1) / 2) * width
            ax.bar(x, [np.mean(v) if v else 0 for v in vals], width, color=color, label=label)
        n = [len(by[(f"{depth}_stale", f, "top", "none")]) for f in FAMILIES]
        ax.set_xticks(range(len(FAMILIES)), [f"{f}\n(n = {k})" for f, k in zip(FAMILIES, n, strict=True)])
        ax.set_title(f"{depth} depth")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("lifted rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=6, frameon=False, fontsize=8)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
