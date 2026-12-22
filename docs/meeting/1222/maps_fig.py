"""Same-budget maps under rule R2: candidate false-free rate and lifted rate per family (12/22 meeting).

uv run python docs/meeting/1222/maps_fig.py outputs/harder_scenarios/study/main docs/meeting/1222/maps.png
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
MAPS = [
    ("uniform", "uniform 5 mm", "#7f8a99"),
    ("contact", "contact ROI", "#1f5fbf"),
    ("shifted_contact", "shifted ROI", "#9fb7d9"),
    ("approach", "approach ROI", "#6a3d9a"),
    ("reference", "2 mm (≈3× points)", "#2e8b57"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rule", default="R2")
    args = parser.parse_args()
    rows = [r for r in csv.DictReader((args.directory / "decisions.csv").open()) if r["rule"] == args.rule]
    ff, lifted = defaultdict(list), defaultdict(list)
    for r in rows:
        k = (r["condition"], r["family"], r["planner"])
        if r.get("false_free"):
            ff[k].append(float(r["false_free"]))
        lifted[k].append(r["lifted"] == "True")
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.2), layout="constrained", sharex=True)
    width = 0.16
    for col, cond in enumerate(("ideal", "stereo")):
        for row, (data, label) in enumerate(
            ((ff, "candidates free on the map,\ncolliding in truth (%)"), (lifted, "lifted rate"))
        ):
            ax = axes[row, col]
            for j, (name, text, color) in enumerate(MAPS):
                vals = [
                    np.mean(data[(cond, f, name)]) * (100 if row == 0 else 1) if data[(cond, f, name)] else 0
                    for f in FAMILIES
                ]
                x = np.arange(len(FAMILIES)) + (j - 2) * width
                ax.bar(x, vals, width, color=color, label=text)
            ax.grid(axis="y", alpha=0.3)
            if col == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"{cond} depth · rule {args.rule}")
        axes[1, col].set_xticks(range(len(FAMILIES)), FAMILIES)
        axes[1, col].set_ylim(0, 1)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5, frameon=False, fontsize=8)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
