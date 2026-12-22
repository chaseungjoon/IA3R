"""Calibrate rule R2's unseen-volume threshold on the calibration scenes (harder_study.py --output .../calib,
scenes 0–19 per family), never on the evaluation scenes (PLAN.md §10.7).

R2 = R1 on the uniform 5 mm map and at most τ of the open gripper's swept volume unseen by every view. For each τ
the planner takes the most confident candidate that passes; the score is the share of (scene, depth condition)
pairs whose choice is collision-free on the true surfaces under R1 (an abstention counts as a miss). Also prints
the candidate-level false-free and false-blocked rates and the score per family and per kind of unseen space.

    uv run python scripts/calibrate_unseen.py outputs/harder_scenarios/study/calib
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.01]


def load(directory, rules):
    out = []
    for path in sorted((directory / "scenes").glob("*_*.npz")):
        family = path.name.split("_")[0]
        d = np.load(path)
        truth = (d["gt_other"] >= rules["margin_m"]) & (d["gt_support"] >= -rules["support_allow_m"])
        coarse = (d["uniform_other"] >= rules["margin_m"]) & (d["uniform_support"] >= -rules["support_allow_m"])
        unseen = d["unknown"] / float(d["lattice"])
        out.append(dict(family=family, condition=path.stem.split("_")[-1], truth=truth, coarse=coarse, unseen=unseen))
    return out


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def score(items, tau, kinds=(0, 1, 2)):
    good = abstain = 0
    ff = fb = n = 0
    for it in items:
        observed = it["unseen"][:, list(kinds)].sum(axis=1) <= tau
        ok = it["coarse"] & observed
        c = first(ok)
        abstain += c is None
        good += c is not None and bool(it["truth"][c])
        ff += int((ok & ~it["truth"]).sum())
        fb += int((~ok & it["truth"]).sum())
        n += len(ok)
    return dict(good=good / len(items), abstain=abstain / len(items), false_free=ff / n, false_blocked=fb / n)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "harder_scenarios.yaml")
    args = parser.parse_args()
    rules = yaml.safe_load(args.config.read_text())["study"]["rules"]
    items = load(args.directory, rules)
    families = sorted({it["family"] for it in items})
    lines = [
        f"# R2 unseen-volume threshold · {len(items)} (scene, condition) pairs",
        "",
        "τ = 1.01 is R1 (no unseen test). good = choice collision-free in truth (abstain = miss).",
        "",
        "| τ | good | abstain | false free | false blocked | " + " | ".join(f"good {f}" for f in families) + " |",
        "|" + " --- |" * (5 + len(families)),
    ]
    table = {}
    for tau in GRID:
        s = score(items, tau)
        per = [score([it for it in items if it["family"] == f], tau)["good"] for f in families]
        table[tau] = dict(s, per_family=dict(zip(families, per, strict=True)))
        lines.append(
            f"| {tau:g} | {s['good']:.3f} | {s['abstain']:.3f} | {s['false_free']:.3f} | "
            f"{s['false_blocked']:.3f} | " + " | ".join(f"{p:.3f}" for p in per) + " |"
        )
    best = max(GRID, key=lambda t: (round(table[t]["good"], 6), -t))
    lines += [
        "",
        f"Best τ (pooled good, ties → smaller τ): **{best:g}**",
        "",
        "Which unseen space matters (good at the best τ when only these kinds count):",
        "",
    ]
    for name, kinds in (
        ("out of view", (0,)),
        ("no depth (fingers, holes)", (1,)),
        ("behind other", (2,)),
        ("all", (0, 1, 2)),
    ):
        lines.append(f"- {name}: {score(items, best, kinds)['good']:.3f}")
    text = "\n".join(lines) + "\n"
    (args.directory / "calibration.md").write_text(text)
    (args.directory / "calibration.json").write_text(json.dumps(dict(best=best, table=table), indent=1))
    print(text)


if __name__ == "__main__":
    main()
