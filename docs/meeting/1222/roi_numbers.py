"""uniform vs ROI-adaptive point clouds, several ROI placements (12/22 meeting, run with harder_study.py
--roi-variants --deep). Reads the per-scene JSON (works on a partial run), writes roi_numbers.md and the two
figures roi_accuracy.png (does the map judge candidates right?) and roi_success.png (does that change grasp
success?).

    uv run --group sim python docs/meeting/1222/roi_numbers.py
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "outputs" / "harder_scenarios" / "study" / "roi_variants"
FAMILIES = ("clutter", "shelf", "bin", "thin")
# ROI-adaptive placements, same point count as uniform (reference: 2 mm everywhere, ~6x the points, upper bound)
VARIANTS = ("contact", "contact_k3", "contact_k30", "fingertip", "approach", "uncertain", "shifted_contact")
LABEL = dict(
    uniform="uniform",
    contact="contact (top 10)",
    contact_k3="contact (top 3)",
    contact_k30="contact (top 30)",
    fingertip="fingertip",
    approach="approach path",
    uncertain="uncertain candidates",
    shifted_contact="shifted (control)",
    reference="2 mm everywhere",
)


def load():
    rows, scenes = [], []
    for p in sorted((RUN / "scenes").glob("*.json")):
        d = json.loads(p.read_text())
        if d["scene"].get("error"):
            continue
        scenes.append(d["scene"])
        rows += d["rows"]
    return scenes, rows


def index(rows):
    """(condition, planner) → {scene: row}, map planners with rule R2, truth R1, top none."""
    out = defaultdict(dict)
    for r in rows:
        if r["rule"] == "R2" or (r["planner"].startswith("truth") and r["rule"] == "R1") or r["planner"] == "top":
            out[(r["condition"], r["planner"])][r["scene"]] = r
    return out


def mean(xs):
    xs = [float(x) for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def paired(a, b):
    """a vs b over common scenes: (scenes only a lifted, only b lifted, sign-test p, share with the same choice)."""
    common = sorted(set(a) & set(b))
    wa = sum(bool(a[s]["lifted"]) and not b[s]["lifted"] for s in common)
    wb = sum(bool(b[s]["lifted"]) and not a[s]["lifted"] for s in common)
    p = binomtest(wa, wa + wb).pvalue if wa + wb else 1.0
    both = [s for s in common if a[s].get("choice") is not None and b[s].get("choice") is not None]
    same = mean(a[s]["choice"] == b[s]["choice"] for s in both) if both else float("nan")
    return wa, wb, p, same


def table(ix, cond, fams):
    keep = lambda d: {s: r for s, r in d.items() if r["family"] in fams}  # noqa: E731
    lines = [
        f"### {cond} · {', '.join(fams)}",
        "",
        "| map | n | false free % | false blocked % | lifted | hit | abstain | vs uniform (A/B, p) | same "
        "choice | lifted +deep | vs uniform+deep (A/B, p) | depth mm | false free deep % |",
        "|" + " --- |" * 13,
    ]
    base, based = keep(ix[(cond, "uniform")]), keep(ix[(cond, "uniform+deep")])
    for m in ("uniform", *VARIANTS, "reference", "truth", "top"):
        a = keep(ix.get((cond, m), {}))
        if not a:
            continue
        ad = keep(ix.get((cond, f"{m}+deep"), {}))
        f = lambda d, k: mean(r.get(k) for r in d.values())  # noqa: E731
        wa, wb, p, same = paired(a, base)
        line = (
            f"| {m} | {len(a)} | {100 * f(a, 'false_free'):.2f} | {100 * f(a, 'false_blocked'):.2f} | "
            f"{f(a, 'lifted'):.3f} | {f(a, 'approach_hit'):.3f} | {f(a, 'abstain'):.3f} | {wa}/{wb}, {p:.2f} | "
            f"{same:.2f} |"
        )
        if ad:
            wa, wb, p, _ = paired(ad, based)
            line += (
                f" {f(ad, 'lifted'):.3f} | {wa}/{wb}, {p:.2f} | {f(ad, 'depth_mm'):.1f} | "
                f"{100 * f(ad, 'false_free'):.2f} |"
            )
        else:
            line += " – | – | – | – |"
        lines.append(line)
    return lines + [""]


def figures(ix):
    plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Apple SD Gothic Neo"]
    plt.rcParams["font.size"] = 11
    maps = ("uniform", *VARIANTS, "reference")
    colors = ["#7f8a99"] + ["#1f5fbf"] * 6 + ["#a7bde0", "#2e8b57"]
    # accuracy: false-free share, all families and thin
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained", sharey=False)
    for ax, fams, title in ((axes[0], FAMILIES, "all 4 scene types"), (axes[1], ("thin",), "thin objects")):
        x = np.arange(len(maps))
        for j, cond in enumerate(("ideal", "stereo")):
            vals = [
                100 * mean(r.get("false_free") for r in ix[(cond, m)].values() if r["family"] in fams) for m in maps
            ]
            ax.bar(
                x + (j - 0.5) * 0.38,
                vals,
                0.38,
                color=colors,
                alpha=1.0 if j == 0 else 0.55,
                edgecolor="white",
                label=f"{cond} depth",
            )
        ax.set_xticks(x, [LABEL[m] for m in maps], rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", color="#e4e4e4")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("candidates free on the map,\ncolliding in truth (%)")
    from matplotlib.patches import Patch

    axes[1].legend(
        handles=[Patch(color="#555555", label="ideal depth"), Patch(color="#555555", alpha=0.55, label="stereo depth")],
        frameon=False,
        fontsize=9.5,
    )
    fig.savefig(HERE / "roi_accuracy.png", dpi=180)
    plt.close(fig)

    # success: lifted difference vs uniform (percentage points), planner that inserts as deep as the map allows
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), layout="constrained", sharey=True)
    for ax, fams, title in (
        (axes[0], FAMILIES, "all 4 scene types (400 scenes)"),
        (axes[1], ("thin",), "thin objects (100 scenes)"),
    ):
        x = np.arange(len(maps) - 1)
        for j, cond in enumerate(("ideal", "stereo")):
            keep = lambda d, fams=fams: {s: r for s, r in d.items() if r["family"] in fams}  # noqa: E731
            base = keep(ix[(cond, "uniform+deep")])
            vals, stars = [], []
            for m in maps[1:]:
                a = keep(ix[(cond, f"{m}+deep")])
                common = set(a) & set(base)
                vals.append(100 * (mean(a[s]["lifted"] for s in common) - mean(base[s]["lifted"] for s in common)))
                stars.append(paired(a, base)[2] < 0.05)
            xs = x + (j - 0.5) * 0.38
            ax.bar(xs, vals, 0.38, color=colors[1:], alpha=1.0 if j == 0 else 0.5, edgecolor="white")
            for xi, v, st in zip(xs, vals, stars, strict=True):
                if st:
                    ax.text(
                        xi,
                        v + (0.3 if v >= 0 else -0.3),
                        "*",
                        ha="center",
                        va="bottom" if v >= 0 else "top",
                        fontsize=15,
                    )
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, [LABEL[m] for m in maps[1:]], rotation=35, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", color="#e4e4e4")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("lifted rate − uniform\n(percentage points)")
    fig.legend(
        handles=[
            Patch(color="#1f5fbf", label="ideal depth"),
            Patch(color="#1f5fbf", alpha=0.5, label="stereo depth"),
            Patch(color="white", label="* paired sign test p < 0.05"),
        ],
        loc="outside upper center",
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    fig.savefig(HERE / "roi_success.png", dpi=180)
    plt.close(fig)


def main():
    scenes, rows = load()
    ix = index(rows)
    by_fam = defaultdict(int)
    for s in scenes:
        by_fam[s["family"]] += 1
    lines = [
        f"# uniform vs ROI-adaptive ({len(scenes)} scenes: " + ", ".join(f"{f} {by_fam[f]}" for f in FAMILIES) + ")",
        "",
        "Rule R2 on every map. A/B = scenes only this map lifted / only uniform lifted (sign test). "
        "same choice = share of scenes where both chose the same candidate.",
        "",
    ]
    unc = {c: mean(s.get(f"{c}_uncertain_n") for s in scenes) for c in ("ideal", "stereo")}
    lines += [f"uncertain candidates per scene (of 100): ideal {unc['ideal']:.1f}, stereo {unc['stereo']:.1f}", ""]
    for cond in ("ideal", "stereo"):
        lines += table(ix, cond, FAMILIES)
        for fam in FAMILIES:
            lines += table(ix, cond, (fam,))
    (HERE / "roi_numbers.md").write_text("\n".join(lines))
    figures(ix)
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
