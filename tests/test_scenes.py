"""Harder-scenario helpers: GraspGenX ↔ flange frames and scene geometry that needs no assets or rendering."""

from pathlib import Path

import numpy as np
import pytest

from ia3r import graspgenx

ROOT = Path(__file__).resolve().parents[1]


def test_graspgenx_frame_round_trip_and_axes():
    rng = np.random.default_rng(0)
    from scipy.spatial.transform import Rotation

    g = np.repeat(np.eye(4)[None], 5, axis=0)
    g[:, :3, :3] = Rotation.random(5, random_state=rng).as_matrix()
    g[:, :3, 3] = rng.normal(size=(5, 3))
    flange = graspgenx.to_flange(g)
    assert np.allclose(graspgenx.to_graspgenx(flange), g)
    # same approach axis (z), GraspGenX closing axis (x) = flange closing axis (y) up to sign
    assert np.allclose(flange[:, :3, 2], g[:, :3, 2])
    assert np.allclose(np.abs(np.einsum("ni,ni->n", flange[:, :3, 1], g[:, :3, 0])), 1)
    # the GraspGenX base-link origin is the Menagerie base body: 13.3 mm in front of the flange
    assert np.allclose(g[:, :3, 3], flange[:, :3, 3] + flange[:, :3, 2] * graspgenx.BASE_Z_M)


def test_open_box_and_approach_frames():
    pytest.importorskip("mujoco")
    from ia3r import scenes

    walls = scenes.open_box("bin", np.array([0.6, 0.0]), np.array([0.15, 0.11]), 0.18, 0.01)
    lo = np.min([b.centre - b.half for b in walls], axis=0)
    hi = np.max([b.centre + b.half for b in walls], axis=0)
    assert np.allclose(lo, [0.44, -0.12, 0.0]) and np.allclose(hi, [0.76, 0.12, 0.18])
    rng = np.random.default_rng(1)
    for approach in ("top", "front"):
        for _ in range(20):
            d, r = scenes.approach_frame(rng, dict(approach=approach, tilt_deg=30), {})
            assert np.allclose(r.T @ r, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(r), 1)
            assert np.allclose(r[:, 2], d)
            if approach == "top":
                assert d[2] <= -np.cos(np.radians(30)) + 1e-9
            else:
                assert d[0] >= np.cos(np.radians(30)) - 1e-9 and abs(r[2, 1]) < 1e-9  # closing axis horizontal


def test_flat_rotation_lays_smallest_side_vertical():
    pytest.importorskip("mujoco")
    from ia3r import scenes

    folder = ROOT / "data" / "sim" / "ycb_mj" / "033_spatula"
    if not (folder / "asset.json").is_file():
        pytest.skip("YCB assets not prepared (bash scripts/setup_assets.sh ycb)")
    info = scenes.load_asset(folder.parent, "033_spatula")
    r = scenes.flat_rotation(info, 0.7)
    spread = np.ptp(scenes.surface(info) @ r.T, axis=0)
    assert spread[2] == spread.min() and np.isclose(np.linalg.det(r), 1)


def test_sim_spec_refactor_compiles():
    mujoco = pytest.importorskip("mujoco")
    import yaml

    from ia3r import sim

    cfg = yaml.safe_load((ROOT / "configs" / "scenario_a_sim.yaml").read_text())
    menagerie = ROOT / cfg["menagerie"]
    if not (menagerie / "robotiq_2f85" / "2f85.xml").is_file():
        pytest.skip("Menagerie not fetched (bash scripts/setup_assets.sh menagerie)")
    model = sim.build_spec([], cfg, str(menagerie)).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pinch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper/pinch")
    ee = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ee")
    local = (data.site_xpos[pinch] - data.xpos[ee]) @ data.xmat[ee].reshape(3, 3)
    assert np.allclose(local, [0, 0, 0.1583], atol=1e-4)


def test_set_target_switches_what_execute_measures():
    """Table clearing picks one object after another: set_target must move the lift / pad-contact bookkeeping."""
    pytest.importorskip("mujoco")
    import sys

    from ia3r import scenes

    sys.path.insert(0, str(ROOT / "scripts"))
    from scenario_smoke import load_config

    cfg = load_config(ROOT / "configs" / "harder_scenarios.yaml")
    if not (ROOT / "data" / "sim" / "ycb_mj" / "025_mug" / "asset.json").is_file():
        pytest.skip("YCB assets not prepared (bash scripts/setup_assets.sh ycb)")
    if not (Path(cfg["menagerie"]) / "robotiq_2f85" / "2f85.xml").is_file():
        pytest.skip("Menagerie not fetched (bash scripts/setup_assets.sh menagerie)")
    items = [
        scenes.Item(
            f"obj{i}", name, scenes.pose_from(np.eye(3), [0.5, y, 0.05]), i == 0, scenes.load_asset(cfg["assets"], name)
        )
        for i, (name, y) in enumerate((("025_mug", -0.15), ("005_tomato_soup_can", 0.15)))
    ]
    scene = scenes.YcbScene(items, [], cfg, cfg["menagerie"])
    first = set(scene.target_geoms)
    scene.set_target("obj1")
    assert scene.target.name == "obj1" and scene.target_body == scene.body["obj1"]
    assert scene.target_geoms and not scene.target_geoms & first
    assert all(scene.geom_owner[g] == "obj1" for g in scene.target_geoms)
