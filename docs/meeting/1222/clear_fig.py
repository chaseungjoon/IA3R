"""Clearing a clutter scene object by object (12/22 meeting): table views before the first attempt and after
attempts 2, 4, 6 and the last, map check (uniform R2) vs no check. From a snapshot rerun of one scene:

    uv run --group sim --group gpu python scripts/clear_table.py --start 104 --scenes 1 --jobs 2 --snapshots \
        --output outputs/harder_scenarios/study/clear_snap
    uv run python docs/meeting/1222/clear_fig.py

GraspGenX on the GPU is not bit-exact between runs, so a rerun can differ from the study run of the same scene
(scene 104 in the study: map 6/7 picked, no check 2/7 with 6 hits; rerun: 6/7 and 4/7 with 3 hits).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
SNAP = HERE.parents[2] / "outputs" / "harder_scenarios" / "study" / "clear_snap"
SCENE = 104


def main():
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 11
    logs = {p: json.loads((SNAP / f"{SCENE}_{p}.json").read_text()) for p in ("map", "none")}
    fig, axes = plt.subplots(2, 5, figsize=(13, 4.3), layout="constrained")
    for i, (policy, label) in enumerate((("map", "map check (uniform R2)"), ("none", "no check"))):
        d = logs[policy]
        last = len(d["log"]) - 1
        for j, k in enumerate((-1, 1, 3, 5, last)):
            img = plt.imread(SNAP / "snapshots" / f"{SCENE:03d}_{policy}_{k}.png")
            ax = axes[i, j]
            ax.imshow(img[70:380, 60:600])
            ax.set_xticks([])
            ax.set_yticks([])
            done = d["log"][: k + 1]
            picked = sum(bool(r.get("lifted")) for r in done)
            hits = sum(bool(r.get("hits")) for r in done)
            title = "start" if k < 0 else f"after {k + 1} attempts"
            ax.set_title(f"{title}\npicked {picked}/{d['objects']} · hits {hits}" if k >= 0 else
                         f"{title}\n{d['objects']} objects", fontsize=10)
        axes[i, 0].set_ylabel(label, fontsize=11.5)
    fig.savefig(HERE / "clear.png", dpi=170)


if __name__ == "__main__":
    main()
