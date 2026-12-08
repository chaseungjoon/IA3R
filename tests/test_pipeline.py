"""End-to-end commands on the synthetic baseline run from conftest."""

import json
from pathlib import Path

import pytest
from PIL import Image

from ia3r import config as cfg
from ia3r.experiment import compare, reproduce, roi_preview
from ia3r.frames import FrameRun
from ia3r.memory import decoder_size, run_all


def test_reproduce_exact_geometry_has_near_zero_error(synthetic_run):
    _, result = reproduce(synthetic_run, ["test"])
    r = result["reproduced"]
    assert r["roi_coverage"] > 0.5 and r["accepted_frames"] == 2
    # Voxel centroids on a flat table are exact; the block edges add a few cm-scale mixed voxels.
    assert r["roi_median_ae_mm"] < 1.0


def test_compare_matches_budget_and_densifies_the_roi(synthetic_run):
    output, results = compare(synthetic_run, ["test"])
    methods = results["methods"]
    assert set(methods) == {"uniform", "manual", "path", "shifted_path"}
    target = results["budget"]["target_points"]
    for name in ("manual", "path", "shifted_path"):
        assert abs(methods[name]["points"] - target) / target <= 0.05
        assert methods[name]["inner_voxel_mm"] == results["budget"]["inner_voxel_m"] * 1000
    assert methods["manual"]["points_in_evaluation_roi"] > 2 * methods["uniform"]["points_in_evaluation_roi"]
    assert methods["manual"]["roi_coverage"] >= methods["uniform"]["roi_coverage"]
    assert results["path"]["source"].startswith("offline_oracle")
    assert results["baseline_check"]["roi_coverage"] is not None
    table = (output / "results.md").read_text()
    assert "B · manual ROI" in table and "offline oracle" in table
    assert json.loads((output / "results.json").read_text())["status"] == "completed"
    assert b"element vertex" in (output / "clouds" / "manual.ply").read_bytes()
    with Image.open(output / "figures" / "comparison.png") as figure:
        assert figure.width > 400


def test_compare_requires_an_evaluation_roi(synthetic_run):
    synthetic_run["roi"]["manual_box_m"] = None
    with pytest.raises(ValueError, match="Evaluation ROI"):
        compare(synthetic_run, ["test"])


def test_open_workspace_preserves_raised_surface_in_fusion_and_evaluation(synthetic_run):
    synthetic_run["masks"]["workspace_m"] = [-0.4, -0.3, None, 0.4, 0.3, None]
    synthetic_run["methods"] = ["uniform", "manual"]
    synthetic_run["roi"]["manual_box_m"] = [0.04, -0.06, 0.03, 0.11, 0.06, 0.09]
    _, uncapped = compare(cfg.validate(synthetic_run), ["test"])
    synthetic_run["masks"]["workspace_m"][-1] = 0.04
    _, capped = compare(cfg.validate(synthetic_run), ["test"])
    assert uncapped["methods"]["uniform"]["points"] > capped["methods"]["uniform"]["points"]
    assert uncapped["methods"]["manual"]["roi_pixels"] > 0
    assert capped["methods"]["uniform"]["roi_pixels"] == 0


def test_memory_conditions_run_in_fresh_processes(synthetic_run):
    output, results = run_all(synthetic_run, ["test"])
    by_name = {r["condition"]: r for r in results}
    assert all(r["status"] == "completed" for r in results), results
    run = FrameRun(synthetic_run["frames_run"])
    single = by_name["single_raw"]
    assert single["final_points"] == single["masked_points_total"] and single["frames"] == 1
    assert by_name["fusion_raw"]["frames"] == len(run.fusion)
    assert by_name["fusion_uniform"]["final_points"] < by_name["fusion_raw"]["final_points"]
    assert abs(by_name["fusion_manual_roi"]["budget"]["relative_error"]) <= 0.05
    assert all(r["peak_rss_mib"] >= r["rss_after_imports_mib"] > 0 for r in results)
    summary = json.loads((output / "results.json").read_text())
    assert summary["source"]["native"] is True
    assert "Peak RSS" in (output / "memory.md").read_text()


def test_decoder_size_reads_legacy_text_input_from_manifest(synthetic_run):
    run = Path(synthetic_run["frames_run"])
    assert decoder_size(FrameRun(run)) == [80, 60]  # current dict format
    (run / "calibration.json").write_text(json.dumps({"geometry": {"input": "unrectified SVO1"}}))
    assert decoder_size(FrameRun(run)) is None
    (run / "run_manifest.json").write_text(json.dumps({"config": {"stereo": {"size": [1280, 720]}}}))
    assert decoder_size(FrameRun(run)) == [1280, 720]


def test_roi_preview_writes_figure(synthetic_run):
    output, info = roi_preview(synthetic_run, ["test"])
    assert info["rois"]["manual"]["input_points_inside"] > 0
    assert info["path"]["end_observation"] == 9
    assert (output / "figures" / "roi_preview.png").stat().st_size > 10_000


def test_config_inheritance_and_validation():
    root = Path(__file__).resolve().parents[1] / "configs"
    config = cfg.load(root / "clvr_reproduce_1130.yaml")
    assert config["frames_run"] == "baseline/outputs/clvr_final"
    assert config["masks"]["workspace_m"][2::3] == [-0.12, 0.16]
    assert cfg.load(root / "clvr.yaml")["masks"]["workspace_m"][2::3] == [None, None]
    assert config["masks"]["pixel_stride"] == 2 and config["masks"]["mask_rows"] == [0.0, 0.73]
    assert config["evaluation"]["pixel_stride"] == 1 and config["budget"]["reference_voxel_m"] == 0.005
    with pytest.raises(ValueError, match="manual_box_m"):
        cfg.load(root / "clvr.yaml", manual_box=[0, 0, 0, -1, 1, 1])
