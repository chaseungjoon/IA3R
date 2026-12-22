"""Uniform-map baseline study on the synthetic baseline run."""

import csv

import numpy as np

from ia3r import baseline_study
from ia3r.frames import FrameRun
from ia3r.sampling import count_voxels


def test_voxel_keys_match_voxel_counts():
    xyz = np.random.default_rng(0).uniform(-1, 1, (5000, 3))
    assert len(baseline_study.voxel_keys(xyz, 0.05)) == count_voxels(xyz, 0.05)


def test_baseline_study_writes_frame_clouds_maps_and_metrics(synthetic_run, tmp_path):
    workspace, rows = synthetic_run["masks"]["workspace_m"], synthetic_run["masks"]["mask_rows"]
    out = tmp_path / "study"
    results = baseline_study.run(
        synthetic_run["frames_run"],
        out,
        workspace,
        rows,
        uniform_voxel=0.02,
        reference_voxel=0.005,
        sweep=(0.04,),
        pixel_stride=1,
        min_pixels=5,
    )
    run = FrameRun(synthetic_run["frames_run"])
    assert len(list((out / "frame_clouds").glob("*.ply"))) == len(run.fusion) + len(run.held_out)
    maps = {m["role"]: m for m in results["maps"] if m["role"] != "sweep"}
    assert maps["reference"]["points"] > maps["baseline"]["points"]
    assert maps["reference"]["reference_to_map_median_mm"] == 0
    assert maps["reference"]["heldout_coverage"] > 0.5 and maps["reference"]["heldout_mae_mm"] < 5
    with (out / "per_frame.csv").open() as stream:
        fused = [int(r["fused_voxels"]) for r in csv.DictReader(stream) if r["split"] == "fusion"]
    # Cumulative voxel counts grow monotonically to the final uniform map size.
    assert fused == sorted(fused) and fused[-1] == maps["baseline"]["points"]
    assert baseline_study.baseline_row(results)["uniform_points"] == maps["baseline"]["points"]
