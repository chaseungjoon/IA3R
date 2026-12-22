"""What each rule does to the outcome: per family, the share of scenes that end in a clean lift, a lift with a hit
on the way in, a hit without a lift, a failed grasp without a hit, or an abstention (uniform 5 mm map, 12/22 meeting).

    uv run python docs/meeting/1222/rules_fig.py outputs/harder_scenarios/study/main docs/meeting/1222/rules.png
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
ARMS = [(("top", "none"), "none"), (("uniform", "R0"), "R0"), (("uniform", "R1"), "R1"), (("uniform", "R2"), "R2"),
        (("truth", "R1"), "truth")]
KINDS = [("clean", "lifted, no hit", "#2e8b57"), ("lift_hit", "lifted after a hit", "#9fd3a8"),
         ("hit", "hit, not lifted", "#d62728"), ("miss", "no hit, not lifted", "#b0b0b0"),
         ("abstain", "abstained", "#ffffff")]


def kind(r):
    if r["abstain"] == "True":
        return "abstain"
    lifted, hit = r["lifted"] == "True", r.get("approach_hit") == "True"
    return ("lift_hit" if hit else "clean") if lifted else ("hit" if hit else "miss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    by = defaultdict(list)
    for r in csv.DictReader((args.directory / "decisions.csv").open()):
        by[(r["condition"], r["family"], r["planner"], r["rule"])].append(kind(r))
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 9.5
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.0), layout="constrained", sharey=True)
    for row, cond in enumerate(("ideal", "stereo")):
        for col, fam in enumerate(FAMILIES):
            ax = axes[row, col]
            bottom = np.zeros(len(ARMS))
            for name, label, color in KINDS:
                vals = np.array([np.mean([k == name for k in by[(cond, fam, *key)]]) for key, _ in ARMS])
                ax.bar(range(len(ARMS)), vals, 0.7, bottom=bottom, color=color, edgecolor="#666", lw=0.5,
                       label=label, hatch="//" if name == "abstain" else None)
                bottom += vals
            ax.set_xticks(range(len(ARMS)), [a for _, a in ARMS])
            ax.set_ylim(0, 1)
            if row == 0:
                ax.set_title(fam)
            if col == 0:
                ax.set_ylabel(f"{cond} depth\nshare of scenes")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=5, frameon=False)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
