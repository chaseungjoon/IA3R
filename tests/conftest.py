"""Synthetic baseline run: a down-looking wrist camera translating over a table with a raised block."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ia3r import config as cfg

ROOT = Path(__file__).resolve().parents[1]
SHAPE = (60, 80)
K = np.array([[60.0, 0, 39.5], [0, 60.0, 29.5], [0, 0, 1]])
CUP = (0.05, 0.10, -0.05, 0.05, 0.06)  # xmin xmax ymin ymax height
HEIGHT = 0.5


def camera_pose(x):
    pose = np.eye(4)
    pose[:3, :3] = np.diag([1.0, -1.0, -1.0])  # optical z points down the base -z axis
    pose[:3, 3] = [x, 0.0, HEIGHT]
    return pose


def render(pose):
    """Axial depth of the table (z=0) and the block top (z=CUP height) seen from ``pose``."""
    v, u = np.indices(SHAPE)
    rays = np.stack((u, v, np.ones_like(u)), -1).reshape(-1, 3) @ np.linalg.inv(K).T
    origin, rotation = pose[:3, 3], pose[:3, :3]
    world = rays @ rotation.T
    depth = np.full(len(rays), np.nan)
    for z, bounded in ((0.0, False), (CUP[4], True)):
        t = (z - origin[2]) / world[:, 2]
        hit = origin + t[:, None] * world
        inside = t > 0
        if bounded:
            inside &= (hit[:, 0] >= CUP[0]) & (hit[:, 0] <= CUP[1]) & (hit[:, 1] >= CUP[2]) & (hit[:, 1] <= CUP[3])
        depth = np.where(inside & ~(np.isfinite(depth) & (depth < t)), t, depth)
    return depth.reshape(SHAPE).astype(np.float32)


@pytest.fixture
def synthetic_run(tmp_path):
    run = tmp_path / "frames_run"
    (run / "frames").mkdir(parents=True)
    observations = list(range(10))
    camera = np.stack([camera_pose(-0.06 + 0.012 * i) for i in observations])
    ee = camera.copy()
    rows = []
    for i in observations:
        depth = render(camera[i])
        rgb = np.zeros((*SHAPE, 3), np.uint8)
        rgb[..., 0] = np.clip(depth * 400, 0, 255).astype(np.uint8)
        np.savez_compressed(
            run / "frames" / f"{i:06}.npz",
            rgb=rgb,
            depth_m=depth,
            K=K,
            valid=np.isfinite(depth),
            roi_mask=np.isfinite(depth),
            timestamp_ms=i,
        )
        rows.append(dict(observation=i, status="synchronized", split="held_out" if (i + 1) % 5 == 0 else "fusion"))
    with (run / "frame_selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(run / "camera_poses.npz", T_B_C_fk=camera, T_B_E_fk=ee, observation_indices=observations)
    (run / "calibration.json").write_text(json.dumps({"geometry": {"input": {"size": [SHAPE[1], SHAPE[0]]}}}))
    (run / "runtime.json").write_text(json.dumps({"peak_rss_mib": 100.0}))
    config = cfg._read(ROOT / "configs" / "clvr.yaml")
    config.update(
        frames_run=str(run),
        output=str(tmp_path / "out"),
        episode_dir=None,
        config_path=str(ROOT / "configs" / "clvr.yaml"),
    )
    config["masks"].update(workspace_m=[-0.4, -0.3, -0.05, 0.4, 0.3, 0.2], mask_rows=None)
    config["budget"].update(reference_voxel_m=0.02)
    config["adaptive"].update(inner_voxel_candidates_m=[0.01, 0.015], max_outer_voxel_m=0.1)
    config["roi"]["manual_box_m"] = [0.03, -0.07, -0.01, 0.12, 0.07, 0.09]
    config["roi"]["path"].update(
        tcp_offset_m=[0.0, 0.0, HEIGHT - 0.04], end_observation=9, shift_m=0.15, gripper_width_m=0.06, margin_m=0.02
    )
    config["evaluation"].update(pixel_stride=1, min_pixels=5, baseline_check_min_pixels=5)
    return cfg.validate(config)
