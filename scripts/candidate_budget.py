"""How many GraspGenX samples a family needs (PLAN.md §10.7): for the calibration scenes, re-generate candidates for
the saved target clouds with 200 / 1000 / 4000 diffusion samples and count those collision-free in truth (rule R1)
among (a) the 100 most confident in the approach cone and (b) every candidate in the cone. Talks to a running
GraspGenX server (harder_study.py starts one on port 47021; or scripts/graspgenx_infer.py --serve).

    uv run --group sim --group gpu python scripts/candidate_budget.py outputs/harder_scenarios/study/calib --family bin
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scenario_smoke import FAMILIES, load_config  # noqa: E402

from ia3r import gpu, graspgenx  # noqa: E402
from ia3r import scenes as Y  # noqa: E402
from ia3r.decisions import GripperBody  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--family", default="bin")
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--port", type=int, default=47021)
    parser.add_argument("--samples", default="200,1000,4000")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
    cfg["_pick_place"] = False
    fam, rule = cfg["families"][args.family], cfg["study"]["rules"]
    direction = np.array([1.0, 0, 0]) if fam["approach"] == "front" else np.array([0, 0, -1.0])
    client = graspgenx.Client(args.port)
    samples = [int(s) for s in args.samples.split(",")]
    rows = []
    for index in range(args.scenes):
        path = args.directory / "scenes" / f"{args.family}_{index:03d}_ideal.npz"
        if not path.exists():
            continue
        cloud = np.load(path)["target_cloud"]
        rng = np.random.default_rng([cfg["seed"], 7, FAMILIES.index(args.family), 0, 0, index])
        scene, info = Y.sample(rng, args.family, cfg, cfg["menagerie"])
        tgt = scene.target.name
        centre = Y.transform(scene.object_pose(tgt), Y.surface(scene.target.asset)).mean(axis=0)
        truth, owner = scene.true_surface(cfg["truth"]["spacing_m"])
        near = np.linalg.norm(truth - centre, axis=1) < cfg["study"]["workspace_m"]
        truth, owner = truth[near], owner[near]
        support = np.isin(owner, fam["support_parts"])
        other = (owner != tgt) & ~support
        body = GripperBody(scene.hull_boxes(cfg["grasp"]["body_slab_m"]))
        scene.close()
        row = dict(scene=index, target=info["target"])
        for n in samples:
            out = client.generate({"t": cloud}, num_grasps=n, topk=-1, seed=index)["t"]
            angle = np.degrees(np.arccos(np.clip(out["poses"][:, :3, 2] @ direction, -1, 1)))
            cone = np.flatnonzero(angle <= fam["cone_deg"])
            poses = out["poses"][cone]
            with gpu.slot():
                o = gpu.swept_clearance(body.parts, poses, truth[other], cfg["execute"]["pregrasp_m"], rule["reach_m"])
                s = gpu.swept_clearance(body.parts, poses, truth[support], cfg["execute"]["pregrasp_m"],
                                        rule["reach_m"])
            ok = (o >= rule["margin_m"]) & (s >= -rule["support_allow_m"])
            row[f"n{n}_cone"] = len(cone)
            row[f"n{n}_ok_top100"] = int(ok[:100].sum())
            row[f"n{n}_ok_all"] = int(ok.sum())
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {}
    for n in samples:
        summary[n] = dict(scenes_with_ok_top100=sum(r[f"n{n}_ok_top100"] > 0 for r in rows),
                          scenes_with_ok_all=sum(r[f"n{n}_ok_all"] > 0 for r in rows), scenes=len(rows),
                          mean_cone=float(np.mean([r[f"n{n}_cone"] for r in rows])))
    print(json.dumps(summary, indent=1))
    (args.directory / f"candidate_budget_{args.family}.json").write_text(json.dumps(dict(rows=rows, summary=summary),
                                                                                    indent=1))


if __name__ == "__main__":
    main()
