"""Every number on the 12/22 slides, from the harder-scenario study outputs (scripts/harder_study.py).

    uv run python docs/meeting/1222/slide_numbers.py outputs/harder_scenarios/study > docs/meeting/1222/numbers.md

Reads <study>/{main,dynamic,pick_place}/{scenes,decisions}.csv and <study>/calib/calibration.json. Rates are over
scenes (one decision per scene, condition, planner and rule); an abstention counts as not lifted. Paired
comparisons count the scenes where one planner lifts and the other does not, with a two-sided sign test.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

FAMILIES = ("clutter", "shelf", "bin", "thin")
MAPS = ("uniform", "contact", "shifted_contact", "approach", "reference")


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def truthy(v):
    return v == "True"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def index(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["condition"], r["planner"], r["rule"])][r["scene"]] = r
    return by


def rate(group, key):
    vals = [truthy(r.get(key)) for r in group.values()]
    return np.mean(vals) if vals else float("nan"), sum(vals), len(vals)


def fam(group, family):
    return {s: r for s, r in group.items() if r["family"] == family}


def paired(a, b, key="lifted"):
    scenes = sorted(set(a) & set(b))
    wins = sum(truthy(a[s][key]) and not truthy(b[s][key]) for s in scenes)
    losses = sum(truthy(b[s][key]) and not truthy(a[s][key]) for s in scenes)
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return wins, losses, p


def table(by, condition, planners, key, families=FAMILIES, fmt="{:.2f}"):
    lines = ["| planner | rule | " + " | ".join(families) + " | all |", "|" + " --- |" * (len(families) + 3)]
    for planner, rule in planners:
        g = by.get((condition, planner, rule), {})
        cells = []
        for f in (*families, None):
            sub = g if f is None else fam(g, f)
            m, k, n = rate(sub, key)
            cells.append(f"{fmt.format(m)} ({k}/{n})" if n else "–")
        lines.append(f"| {planner} | {rule} | " + " | ".join(cells) + " |")
    return lines


def mean_table(by, condition, planners, key, families=FAMILIES):
    lines = ["| planner | rule | " + " | ".join(families) + " | all |", "|" + " --- |" * (len(families) + 3)]
    for planner, rule in planners:
        g = by.get((condition, planner, rule), {})
        cells = []
        for f in (*families, None):
            sub = g if f is None else fam(g, f)
            vals = [num(r.get(key)) for r in sub.values()]
            vals = [v for v in vals if v == v]
            cells.append(f"{np.mean(vals):.3f}" if vals else "–")
        lines.append(f"| {planner} | {rule} | " + " | ".join(cells) + " |")
    return lines


def bin_all(study):
    """Bin with every candidate in the cone (4000 samples) vs the main run, same scenes."""
    new = index([r for r in read(study / "bin_all_candidates" / "decisions.csv")])
    old = index([r for r in read(study / "main" / "decisions.csv") if r["family"] == "bin"])
    if not new:
        return []
    out = ["## Bin: every candidate in the cone (4000 samples) vs main (1000, top 100)", ""]
    sn = {s["scene"]: s for s in read(study / "bin_all_candidates" / "scenes.csv")}
    so = {s["scene"]: s for s in read(study / "main" / "scenes.csv") if s["family"] == "bin"}
    for c in ("ideal", "stereo"):
        tn = [num(s.get(f"{c}_truth_R1")) for s in sn.values() if s.get(f"{c}_truth_R1")]
        to = [num(s.get(f"{c}_truth_R1")) for s in so.values() if s.get(f"{c}_truth_R1")]
        cand = [num(s.get(f"{c}_candidates")) for s in sn.values() if s.get(f"{c}_candidates")]
        out.append(
            f"- {c}: candidates per scene {np.mean(cand):.0f}; scenes with 0 truth-feasible {sum(t == 0 for t in to)}"
            f"/{len(to)} → {sum(t == 0 for t in tn)}/{len(tn)}"
        )
        for planner, rule in (
            ("top", "none"),
            ("uniform", "R1"),
            ("uniform", "R2"),
            ("contact", "R2"),
            ("truth", "R1"),
        ):
            a, b = new.get((c, planner, rule), {}), old.get((c, planner, rule), {})
            w, lo, pv = paired(a, b)
            out.append(
                f"  - {planner} {rule}: lifted {rate(b, 'lifted')[1]} → {rate(a, 'lifted')[1]} (new only {w}, old only "
                f"{lo}, p = {pv:.3f}); abstain {rate(b, 'abstain')[1]} → {rate(a, 'abstain')[1]}; hit "
                f"{rate(b, 'approach_hit')[1]} → {rate(a, 'approach_hit')[1]}"
            )
    return out + [""]


def deep(study):
    """--deep: push the chosen candidate as far (0–3 cm) as the map allows."""
    rows = read(study / "deep" / "decisions.csv")
    if not rows:
        return []
    by = index(rows)
    out = [f"## Deep insertion ({len({r['scene'] for r in rows})} scenes)", ""]
    arms = [
        ("uniform", "R2"),
        ("uniform+deep", "R2"),
        ("contact+deep", "R2"),
        ("approach+deep", "R2"),
        ("reference+deep", "R2"),
        ("truth", "R1"),
        ("truth+deep", "R1"),
    ]
    for c in ("ideal", "stereo"):
        out += [
            f"### {c}",
            "",
            "| family | planner | rule | n | lifted | abstain | hit | mean depth (mm) | false free (deep variants) |",
            "|" + " --- |" * 9,
        ]
        for f in (*sorted({r["family"] for r in rows}), None):
            for planner, rule in arms:
                g = by.get((c, planner, rule), {})
                g = g if f is None else fam(g, f)
                if not g:
                    continue
                # scenes without an observed target or candidates have rows for the base planners only: count
                # them for every planner (as abstentions), so all rates share one denominator
                base = by.get((c, "uniform", "R2"), {})
                n = len(base if f is None else fam(base, f))
                k = lambda key, g=g: sum(truthy(r.get(key)) for r in g.values())  # noqa: E731
                depth = [num(r.get("depth_mm")) for r in g.values() if r.get("depth_mm")]
                ff = [num(r.get("false_free")) for r in g.values() if r.get("false_free")]
                out.append(
                    f"| {f or 'all'} | {planner} | {rule} | {n} | {k('lifted') / n:.2f} | "
                    f"{(k('abstain') + n - len(g)) / n:.2f} | {k('approach_hit') / n:.2f} | "
                    f"{np.nanmean(depth) if depth else float('nan'):.1f} | "
                    f"{np.mean(ff) if ff else float('nan'):.3f} |"
                )
        out.append("")
        for f in (*sorted({r["family"] for r in rows}), None):
            for a_, b_ in (
                (("uniform+deep", "R2"), ("uniform", "R2")),
                (("contact+deep", "R2"), ("uniform+deep", "R2")),
                (("approach+deep", "R2"), ("uniform+deep", "R2")),
                (("reference+deep", "R2"), ("uniform+deep", "R2")),
                (("truth+deep", "R1"), ("truth", "R1")),
            ):
                ga, gb = by.get((c, *a_), {}), by.get((c, *b_), {})
                if f is not None:
                    ga, gb = fam(ga, f), fam(gb, f)
                w, lo, pv = paired(ga, gb)
                out.append(f"- {f or 'all'} {a_[0]} vs {b_[0]}: {w} vs {lo} (p = {pv:.3f})")
        out.append("")
    return out


def clear(study):
    folder = study / "clear"
    if not (folder / "summary.md").exists():
        return []
    return ["## Clearing a clutter scene object by object", "", (folder / "summary.md").read_text(), ""]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    out = []
    main_rows = read(args.study / "main" / "decisions.csv")
    scenes = read(args.study / "main" / "scenes.csv")
    by = index(main_rows)
    conditions = sorted({r["condition"] for r in main_rows})
    out += [
        f"# 12/22 numbers · main study: {len(scenes)} scenes "
        f"({', '.join(f'{f} {sum(s["family"] == f for s in scenes)}' for f in FAMILIES)})",
        "",
    ]
    out += [
        f"R2 threshold τ used: {sorted({s.get('unseen_max') for s in scenes})}, straight entry (m): "
        f"{sorted({s.get('entry_m') for s in scenes})}",
        "",
    ]
    errors = [s for s in scenes if s.get("error")]
    out += [f"Errors: {len(errors)}", ""]

    # scenes: objects, observation, candidates
    out += [
        "## Scenes and candidates (ideal)",
        "",
        "| family | objects (mean) | target barely observed | in cone (mean) "
        "| truth-feasible in cone top-100 (mean) | same without cone (mean) | scenes with 0 truth-feasible (cone)"
        " | same without cone |",
        "|" + " --- |" * 8,
    ]
    for f in FAMILIES:
        ss = [s for s in scenes if s["family"] == f and not s.get("error")]
        if not ss:
            continue
        observed = [s for s in ss if s.get("ideal_candidates")]
        tr = [num(s.get("ideal_truth_R1")) for s in observed]
        nc = [num(s.get("ideal_nocone_truth_R1")) for s in observed]
        out.append(
            f"| {f} | {np.mean([num(s['objects']) for s in ss]):.1f} | "
            f"{sum(s.get('ideal_status') == 'target barely observed' for s in ss)}/{len(ss)} | "
            f"{np.mean([num(s.get('ideal_in_cone')) for s in observed]):.0f} | {np.nanmean(tr):.1f} | "
            f"{np.nanmean(nc):.1f} | {sum(t == 0 for t in tr)}/{len(observed)} | "
            f"{sum(t == 0 for t in nc)}/{len(observed)} |"
        )
    out.append("")
    for c in ("ideal", "stereo"):
        sec = [num(s.get("seconds")) for s in scenes if s.get("seconds")]
        med = lambda key, c=c: np.nanmedian([num(s.get(f"{c}_{key}")) for s in scenes])  # noqa: E731
        feasible = [s.get(f"{c}_contact_feasible_budget") == "True" for s in scenes if s.get(f"{c}_budget")]
        out.append(
            f"- {c}: budget median {med('budget'):.0f} points, inner voxel median {med('inner_mm'):.1f} mm, "
            f"contact-ROI outer voxel median {med('contact_outer_mm'):.1f} mm, approach-ROI "
            f"{med('approach_outer_mm'):.1f} mm, budget-feasible contact ROI {np.mean(feasible):.2f}"
        )
    out.append(f"- seconds per scene (one worker): median {np.nanmedian(sec):.0f}")
    out.append("")

    planners = [
        ("top", "none"),
        ("truth", "R0"),
        ("truth", "R1"),
        ("uniform", "R0"),
        ("uniform", "R1"),
        ("uniform", "R2"),
        ("contact", "R2"),
        ("shifted_contact", "R2"),
        ("approach", "R2"),
        ("reference", "R2"),
        ("contact", "R1"),
        ("reference", "R1"),
    ]
    for c in conditions:
        for key, title in (
            ("lifted", "Lifted"),
            ("abstain", "Abstain"),
            ("approach_hit", "Approach hit (non-target, non-support)"),
            ("clean", "Clean (lifted, no hit)"),
        ):
            out += [f"## {title} · {c}", ""] + table(by, c, planners, key) + [""]
        for key, title in (
            ("false_free", "Candidate false-free rate"),
            ("false_blocked", "Candidate false-blocked rate"),
            ("clearance_err_mm", "Median |clearance error| (mm, capped at 50)"),
        ):
            out += [f"## {title} · {c}", ""] + mean_table(by, c, [p for p in planners if p[0] in MAPS], key) + [""]
        out += [f"## Paired (lifted) · {c}", "", "| family | comparison | A only | B only | p |", "|" + " --- |" * 5]
        pairs = [
            (("contact", "R2"), ("uniform", "R2")),
            (("shifted_contact", "R2"), ("uniform", "R2")),
            (("approach", "R2"), ("uniform", "R2")),
            (("reference", "R2"), ("uniform", "R2")),
            (("contact", "R1"), ("uniform", "R1")),
            (("uniform", "R1"), ("uniform", "R0")),
            (("uniform", "R2"), ("uniform", "R1")),
            (("uniform", "R1"), ("top", "none")),
            (("truth", "R1"), ("uniform", "R1")),
        ]
        for f in (*FAMILIES, None):
            for a, b in pairs:
                ga, gb = by.get((c, *a), {}), by.get((c, *b), {})
                if f is not None:
                    ga, gb = fam(ga, f), fam(gb, f)
                w, lo, p = paired(ga, gb)
                out.append(f"| {f or 'all'} | {a[0]} {a[1]} vs {b[0]} {b[1]} | {w} | {lo} | {p:.3f} |")
        out.append("")
        # same choice?
        out += [f"## Same choice as uniform (R2) · {c}", ""]
        u = by.get((c, "uniform", "R2"), {})
        for m in MAPS[1:]:
            g = by.get((c, m, "R2"), {})
            same = [g[s]["choice"] == u[s]["choice"] for s in set(g) & set(u)]
            out.append(f"- {m}: {np.mean(same):.3f} ({sum(same)}/{len(same)})")
        out.append("")
        # hits by part
        out += [f"## What uniform R1 / R2 hit · {c}", ""]
        for rule in ("R1", "R2"):
            hits = defaultdict(int)
            for r in by.get((c, "uniform", rule), {}).values():
                for h in (r.get("hits") or "").split(";"):
                    if h:
                        hits[f"{r['family']}:{'obj' if h.startswith('obj') else h}"] += 1
            out.append(f"- {rule}: " + ", ".join(f"{k} {v}" for k, v in sorted(hits.items())))
        out.append("")

    # multi-object / occlusion: lifted (uniform R2, ideal) by object count and target visibility
    if scenes:
        out += ["## Multi-object and occlusion (ideal, uniform R2 and truth R1)", ""]
        u, t = by.get(("ideal", "uniform", "R2"), {}), by.get(("ideal", "truth", "R1"), {})
        info = {s["scene"]: s for s in scenes}
        for f in ("clutter", "bin"):
            out.append(f"### {f}")
            for lo, hi in ((0, 6), (6, 8), (8, 11)):
                ss = [s for s in u if info[s]["family"] == f and lo <= num(info[s]["objects"]) < hi]
                if ss:
                    a = np.mean([truthy(u[s]["lifted"]) for s in ss])
                    b = np.mean([truthy(t[s]["lifted"]) for s in ss if s in t])
                    out.append(f"- objects {lo}–{hi - 1}: uniform R2 lifted {a:.2f}, truth R1 {b:.2f} (n = {len(ss)})")
            pts = [
                (num(info[s].get("ideal_target_points")), truthy(u[s]["lifted"])) for s in u if info[s]["family"] == f
            ]
            pts = [p for p in pts if p[0] == p[0]]
            if pts:
                q = np.percentile([p[0] for p in pts], [33, 67])
                for name, lo, hi in (("low", -np.inf, q[0]), ("mid", q[0], q[1]), ("high", q[1], np.inf)):
                    g = [ok for v, ok in pts if lo <= v < hi]
                    out.append(
                        f"- target points {name} (tertiles {q[0]:.0f}/{q[1]:.0f}): lifted {np.mean(g):.2f} "
                        f"(n = {len(g)})"
                    )
            out.append("")

    # dynamic
    dyn = read(args.study / "dynamic" / "decisions.csv")
    if dyn:
        bd = index(dyn)
        conds = sorted({r["condition"] for r in dyn})
        out += [f"## Dynamic ({len({r['scene'] for r in dyn})} scenes)", ""]
        for c in conds:
            out += (
                [f"### {c}", ""]
                + table(
                    bd,
                    c,
                    [("top", "none"), ("uniform", "R1"), ("uniform", "R2"), ("contact", "R2"), ("truth", "R1")],
                    "lifted",
                )
                + [""]
            )
            out += ["approach hit", ""] + table(bd, c, [("uniform", "R1"), ("uniform", "R2")], "approach_hit") + [""]
        for d in ("ideal", "stereo"):
            for planner, rule in (("uniform", "R2"), ("uniform", "R1"), ("top", "none")):
                a, b = bd.get((f"{d}_update", planner, rule), {}), bd.get((f"{d}_stale", planner, rule), {})
                w, lo, p = paired(a, b)
                out.append(f"- {d} {planner} {rule}: update only {w}, stale only {lo}, p = {p:.3f}")
        dscenes = read(args.study / "dynamic" / "scenes.csv")
        for d in ("ideal", "stereo"):
            for pol in ("stale", "update"):
                miss = sum(s.get(f"{d}_{pol}_status") == "target barely observed" for s in dscenes)
                out.append(f"- {d} {pol}: target barely observed in {miss}/{len(dscenes)} scenes")
        out.append("")

    # pick and place
    pp = read(args.study / "pick_place" / "decisions.csv")
    if pp:
        bp = index(pp)
        out += [f"## Pick and place ({len({r['scene'] for r in pp})} scenes)", ""]
        for c in sorted({r["condition"] for r in pp}):
            out.append(f"### {c}")
            for planner, rule in (("top", "none"), ("uniform", "R2"), ("contact", "R2"), ("truth", "R1")):
                g = bp.get((c, planner, rule), {})
                for f in ("clutter", "thin"):
                    sub = fam(g, f)
                    lifted = [truthy(r["lifted"]) for r in sub.values()]
                    placed = [truthy(r.get("placed")) for r in sub.values()]
                    if sub:
                        out.append(
                            f"- {planner} {rule} {f}: lifted {np.mean(lifted):.2f}, placed {np.mean(placed):.2f} "
                            f"({sum(placed)}/{len(placed)}; placed | lifted {sum(placed)}/{sum(lifted)})"
                        )
            out.append("")

    out += bin_all(args.study) + deep(args.study) + clear(args.study)
    cal = args.study / "calib" / "calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text())
        out += [f"## Calibration: best τ = {c['best']}", ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
