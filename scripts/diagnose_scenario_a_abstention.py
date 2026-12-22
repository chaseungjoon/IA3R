"""Why the map planners abstain in the scenario-A simulation (PLAN.md §8.3 step 7).

Reads the candidate-level checks that scripts/simulate_scenario_a.py saves (candidates/scene_NNN.npz). A candidate is
feasible on a map when all four checks pass:

    clear    straight swept clearance ≥ margin (2 mm)
    enough   ≥ min_points (5) map points between the open fingers
    pads     the pads meet the outermost of those points on both sides (within 2 mm)
    single   those points form one cluster along the closing axis (no empty gap > 6 mm)

On the true surfaces, the same rule is used with "only target points between the fingers" in place of `single`.
For every (scene, depth, map) the script reports which checks reject the candidates that are feasible on the true
surfaces, and for every abstention which single check, if dropped, would leave a feasible candidate.

    uv run python scripts/diagnose_scenario_a_abstention.py outputs/scenario_a/sim_step7_dev
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ia3r.artifacts import save_csv

MAPS = ("uniform", "contact", "shifted_contact", "approach", "shifted_approach", "reference")
CHECKS = ("clear", "enough", "pads", "single")


def checks(d, prefix, margin, min_points, pads="on_pads"):
    return dict(
        clear=d[f"{prefix}/clearance"] >= margin,
        enough=d[f"{prefix}/points"] >= min_points,
        pads=d[f"{prefix}/{pads}"],
        single=d[f"{prefix}/single"],
    )


def pad_miss_mm(d, prefix):
    """How far (mm) the outermost region point lies beyond the outermost pad-reachable point, worse side."""
    low = d[f"{prefix}/pad_min"] - d[f"{prefix}/y_min"]
    high = d[f"{prefix}/y_max"] - d[f"{prefix}/pad_max"]
    return np.maximum(low, high) * 1000


def analyse(directory):
    config = json.loads((directory / "config.json").read_text())["config"]
    g = config["grasp"]
    margin, min_points = g["margin_m"], g["min_points"]
    rows, candidates = [], []
    for path in sorted((directory / "candidates").glob("scene_*.npz")):
        scene = int(path.stem.split("_")[1])
        d = np.load(path)
        truth = dict(
            clear=d["truth/clearance"] >= margin,
            enough=d["truth/points"] >= min_points,
            pads=d["truth/on_pads"],
            target_only=d["truth/on_target"],
        )
        truth_ok = np.logical_and.reduce(list(truth.values()))
        for condition in config["depth"]:
            for name in MAPS:
                prefix = f"{condition}/{name}"
                c = checks(d, prefix, margin, min_points)
                ok = np.logical_and.reduce(list(c.values()))
                abstain = int(d[f"{prefix}/choice"]) < 0
                row = dict(
                    scene=scene,
                    condition=condition,
                    map=name,
                    abstain=abstain,
                    feasible=int(ok.sum()),
                    truth_feasible=int(truth_ok.sum()),
                )
                for x in CHECKS:
                    others = np.logical_and.reduce([c[y] for y in CHECKS if y != x])
                    row[f"pass_{x}"] = int(c[x].sum())
                    # truth-feasible candidates this check rejects on the map / rejects alone
                    row[f"reject_{x}"] = int((truth_ok & ~c[x]).sum())
                    row[f"only_{x}"] = int((truth_ok & ~c[x] & others).sum())
                    # dropping this check alone leaves a feasible candidate
                    row[f"unblock_{x}"] = bool(others.any())
                if f"{prefix}/on_pads_zone" in d.files:
                    z = checks(d, prefix, margin, min_points, "on_pads_zone")
                    zone_ok = np.logical_and.reduce(list(z.values()))
                    truth_zone = (
                        truth_ok
                        if "truth/on_pads_zone" not in d.files
                        else (truth["clear"] & truth["enough"] & d["truth/on_pads_zone"] & truth["target_only"])
                    )
                    row.update(
                        zone_feasible=int(zone_ok.sum()),
                        zone_reject_pads=int((truth_zone & ~z["pads"]).sum()),
                        zone_truth_feasible=int(truth_zone.sum()),
                        zone_abstain=int(d[f"{condition}+zone/{name}/choice"]) < 0
                        if f"{condition}+zone/{name}/choice" in d.files
                        else None,
                    )
                rows.append(row)
                miss = pad_miss_mm(d, prefix)
                gap = d[f"{prefix}/widest"] * 1000
                for i in np.flatnonzero(truth_ok):
                    candidates.append(
                        dict(
                            scene=scene,
                            condition=condition,
                            map=name,
                            candidate=int(i),
                            points=int(d[f"{prefix}/points"][i]),
                            truth_points=int(d["truth/points"][i]),
                            **{x: bool(c[x][i]) for x in CHECKS},
                            pad_miss_mm=float(miss[i]) if np.isfinite(miss[i]) else None,
                            widest_gap_mm=float(gap[i]),
                            clearance_mm=float(d[f"{prefix}/clearance"][i] * 1000),
                            truth_clearance_mm=float(d["truth/clearance"][i] * 1000),
                        )
                    )
            if condition == config["depth"][0]:
                rows.append(
                    dict(
                        scene=scene,
                        condition="truth",
                        map="truth",
                        abstain=int(d[f"{condition}/truth/choice"]) < 0,
                        feasible=int(truth_ok.sum()),
                        truth_feasible=int(truth_ok.sum()),
                        **{f"pass_{x}": int(v.sum()) for x, v in truth.items()},
                    )
                )
    return config, rows, candidates


def summary(config, rows, candidates):
    lines = [
        "# Scenario A · why the map planners abstain (PLAN.md §8.3 step 7)",
        "",
        f"{len({r['scene'] for r in rows})} scenes. Checks: clear = swept clearance ≥ "
        f"{config['grasp']['margin_m'] * 1000:g} mm; enough = ≥ {config['grasp']['min_points']} points between "
        "the fingers; pads = pads meet the outermost points on both sides; single = one cluster along the "
        f"closing axis (gap ≤ {config['grasp']['gap_m'] * 1000:g} mm). Truth-feasible = feasible on the true "
        "surfaces.",
        "",
    ]
    truth = [r for r in rows if r["condition"] == "truth"]
    lines += [
        f"True surfaces: abstain {sum(r['abstain'] for r in truth)}/{len(truth)}, truth-feasible candidates "
        f"median {np.median([r['feasible'] for r in truth]):.0f} of 525.",
        "",
    ]
    for condition in config["depth"]:
        lines += [
            f"## {condition} depth",
            "",
            "Abstentions, and for how many of them dropping one check alone would leave a feasible candidate:",
            "",
            "| map | abstain | feasible (median) | " + " | ".join(f"drop {x}" for x in CHECKS) + " |",
            "| --- | ---: | ---: |" + " ---: |" * len(CHECKS),
        ]
        for name in MAPS:
            rs = [r for r in rows if r["condition"] == condition and r["map"] == name]
            ab = [r for r in rs if r["abstain"]]
            lines.append(
                f"| {name} | {len(ab)}/{len(rs)} | {np.median([r['feasible'] for r in rs]):.0f} | "
                + " | ".join(f"{sum(r[f'unblock_{x}'] for r in ab)}" for x in CHECKS)
                + " |"
            )
        lines += [
            "",
            "Truth-feasible candidates rejected on the map, by check (share of all truth-feasible "
            "candidates over all scenes; 'alone' = the only failing check):",
            "",
            "| map | truth-feasible | " + " | ".join(f"{x} (alone)" for x in CHECKS) + " | accepted |",
            "| --- | ---: |" + " ---: |" * len(CHECKS) + " ---: |",
        ]
        for name in MAPS:
            cs = [c for c in candidates if c["condition"] == condition and c["map"] == name]
            n = len(cs)
            cells = []
            for x in CHECKS:
                rej = sum(not c[x] for c in cs)
                alone = sum(not c[x] and all(c[y] for y in CHECKS if y != x) for c in cs)
                cells.append(f"{rej / n:.2f} ({alone / n:.2f})")
            acc = sum(all(c[x] for x in CHECKS) for c in cs) / n
            lines.append(f"| {name} | {n} | " + " | ".join(cells) + f" | {acc:.2f} |")
        if any("zone_feasible" in r for r in rows):
            lines += [
                "",
                "Zone pad rule (only region points at pad height count), same maps:",
                "",
                "| map | abstain strict → zone | pads rejects truth-feasible strict → zone |",
                "| --- | --- | --- |",
            ]
            for name in MAPS:
                rs = [r for r in rows if r["condition"] == condition and r["map"] == name]
                strict = sum(r["reject_pads"] for r in rs) / max(1, sum(r["truth_feasible"] for r in rs))
                zone = sum(r["zone_reject_pads"] for r in rs) / max(1, sum(r["zone_truth_feasible"] for r in rs))
                lines.append(
                    f"| {name} | {sum(r['abstain'] for r in rs)} → {sum(bool(r['zone_abstain']) for r in rs)}"
                    f" | {strict:.2f} → {zone:.2f} |"
                )
        for name in ("uniform", "contact"):
            cs = [c for c in candidates if c["condition"] == condition and c["map"] == name]
            miss = np.array([c["pad_miss_mm"] for c in cs if not c["pads"] and c["pad_miss_mm"] is not None])
            gaps = np.array([c["widest_gap_mm"] for c in cs if not c["single"] and c["points"] >= 2])
            few = np.array([c["points"] for c in cs if not c["enough"]])
            lines += [
                "",
                f"{name}: pads failures {len(miss)} — outermost point beyond the pad reach, median "
                f"{np.median(miss) if len(miss) else float('nan'):.1f} mm (p90 "
                f"{np.percentile(miss, 90) if len(miss) else float('nan'):.1f}); single failures {len(gaps)} — "
                f"widest gap median {np.median(gaps) if len(gaps) else float('nan'):.1f} mm; enough failures "
                f"{len(few)} — points median {np.median(few) if len(few) else float('nan'):.0f}.",
            ]
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("outputs/scenario_a/sim_step7_dev"))
    args = parser.parse_args()
    config, rows, candidates = analyse(args.directory)
    out = args.directory / "diagnosis"
    out.mkdir(exist_ok=True)
    save_csv(out / "abstentions.csv", rows)
    save_csv(out / "truth_feasible_candidates.csv", candidates)
    (out / "summary.md").write_text(summary(config, rows, candidates))
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
