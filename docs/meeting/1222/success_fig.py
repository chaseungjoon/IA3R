"""Lifted rate per scene family and planner, ideal and stereo depth (12/22 meeting).

uv run python docs/meeting/1222/success_fig.py outputs/harder_scenarios/study/main docs/meeting/1222/success.png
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
PLANNERS = [
    (("top", "none"), "no check (most confident)", "#c25b00"),
    (("uniform", "R0"), "uniform 5 mm · R0", "#c9ced6"),
    (("uniform", "R1"), "uniform 5 mm · R1", "#a3abb7"),
    (("uniform", "R2"), "uniform 5 mm · R2", "#7f8a99"),
    (("contact", "R2"), "contact ROI · R2", "#1f5fbf"),
    (("truth", "R1"), "true surfaces · R1", "#2e8b57"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--key", default="lifted")
    args = parser.parse_args()
    rows = list(csv.DictReader((args.directory / "decisions.csv").open()))
    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], r["family"], r["planner"], r["rule"])].append(r[args.key] == "True")
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    conditions = ("ideal", "stereo")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained", sharey=True)
    width = 0.13
    for ax, cond in zip(axes, conditions, strict=True):
        for j, (key, label, color) in enumerate(PLANNERS):
            vals = [by[(cond, f, *key)] for f in FAMILIES]
            x = np.arange(len(FAMILIES)) + (j - (len(PLANNERS) - 1) / 2) * width
            ax.bar(x, [np.mean(v) if v else 0 for v in vals], width, color=color, label=label)
        n = [len(by[(cond, f, "top", "none")]) for f in FAMILIES]
        ax.set_xticks(range(len(FAMILIES)), [f"{f}\n(n = {k})" for f, k in zip(FAMILIES, n, strict=True)])
        ax.set_title(f"{cond} depth")
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("lifted rate (abstain = fail)" if args.key == "lifted" else args.key)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=6, frameon=False, fontsize=8)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
