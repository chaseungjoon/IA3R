"""Synthetic fronto-parallel surface through the fusion/output path."""

import csv
import json

import numpy as np
from PIL import Image

from droid_fusion.artifacts import create_run, save_csv, save_json
from droid_fusion.evaluate import held_out_split
from droid_fusion.experiment import _frame, _fuse, _held_out
from droid_fusion.geometry import pose6
from droid_fusion.visualize import cloud_panels, evaluation, rgb_depth


def test_headless_synthetic_artifacts(tmp_path):
    out = create_run(tmp_path / "synthetic")
    assert create_run(tmp_path / "synthetic").name == "synthetic_01"
    settings = dict(voxel_size=.008, max_points=10000, pixel_stride=2, min_overlap_pixels=10, splat_px=1)
    shape = (32, 48)
    rgb = np.full((*shape, 3), [60, 115, 200], dtype=np.uint8)
    k = np.array([[45,0,24], [0,45,16], [0,0,1]])
    roi = [-2,-2,.2,2,2,1.2]
    frames = {}
    for index in range(10):
        z = index * .018
        pose = pose6([0, 0, z, 0, 0, 0])
        depth = np.full(shape, .8-z, dtype=np.float32)
        frames[index] = _frame(index, rgb, depth, np.isfinite(depth), k, pose, None, roi, settings, None)
    used, held_out = held_out_split(list(frames))
    assert set(used).isdisjoint(held_out)
    clouds, snapshots, coverage = _fuse([frames[i] for i in used], roi, settings, out)
    aggregate, per_frame = _held_out(clouds, [frames[i] for i in held_out], settings)
    assert aggregate["fk"]["mae_mm"] < .001
    assert aggregate["no_motion"]["mae_mm"] > 10
    assert aggregate["fk"]["accepted_frames"] == 2
    save_json(out / "metrics.json", {"data_kind": "synthetic", "held_out_depth": aggregate})
    save_csv(out / "per_frame_metrics.csv", per_frame)
    assert json.loads((out / "metrics.json").read_text())["data_kind"] == "synthetic"
    with (out / "per_frame_metrics.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    for method, cloud in clouds.items():
        assert np.isfinite(cloud.xyz).all() and len(cloud.xyz)
        assert f"element vertex {len(cloud.xyz)}".encode() in (out / f"clouds/{method}.ply").read_bytes()
    rgb_depth(out / "figures/rgb_depth.png", [frames[0]], .2, 1.2)
    cloud_panels(out / "figures/progressive_fusion.png", snapshots, roi)
    evaluation(out / "figures/evaluation.png", per_frame, coverage)
    for path in (out / "figures").glob("*.png"):
        with Image.open(path) as figure:
            assert figure.width > 200 and figure.height > 200
