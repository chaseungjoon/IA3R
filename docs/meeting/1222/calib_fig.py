"""Rule R2's unseen-volume threshold τ on the calibration scenes (0–19 per family) (12/22 meeting).

uv run python docs/meeting/1222/calib_fig.py outputs/harder_scenarios/study/calib docs/meeting/1222/calib.png
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402

COLORS = dict(clutter="#1f5fbf", shelf="#c25b00", bin="#6a3d9a", thin="#2e8b57")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cal = json.loads((args.directory / "calibration.json").read_text())
    taus = sorted(float(t) for t in cal["table"])
    table = {float(t): v for t, v in cal["table"].items()}
    plt.rcParams["font.family"] = "Noto Sans CJK KR"
    plt.rcParams["font.size"] = 10
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    x = [min(t, 1.0) for t in taus]
    ax = axes[0]
    ax.plot(x, [table[t]["good"] for t in taus], "k-o", ms=4, label="all (pooled)")
    for f, c in COLORS.items():
        ax.plot(x, [table[t]["per_family"][f] for t in taus], "-o", ms=3, color=c, label=f, alpha=0.85)
    ax.axvline(cal["best"], color="#999", ls="--", lw=1)
    ax.set_xlabel("τ: max share of the swept volume unseen (1 = R1, no test)")
    ax.set_ylabel("choice collision-free in truth\n(abstain = miss)")
    ax.legend(fontsize=8, frameon=False, ncols=5, loc="upper left", bbox_to_anchor=(0, 1.18))
    ax.grid(alpha=0.3)
    ax = axes[1]
    ax.plot(x, [table[t]["false_free"] * 100 for t in taus], "-o", ms=4, color="#c25b00", label="false free")
    ax.plot(x, [table[t]["false_blocked"] * 100 for t in taus], "-o", ms=4, color="#1f5fbf", label="false blocked")
    ax.plot(x, [table[t]["abstain"] * 100 for t in taus], "-o", ms=4, color="#7f8a99", label="abstain (scenes)")
    ax.axvline(cal["best"], color="#999", ls="--", lw=1)
    ax.set_xlabel("τ")
    ax.set_ylabel("%")
    ax.legend(fontsize=8, frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.18))
    ax.grid(alpha=0.3)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
