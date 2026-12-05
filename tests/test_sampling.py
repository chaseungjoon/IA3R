import numpy as np

from ia3r.sampling import adaptive_map, choose_voxels, count_voxels, downsample


def _plane(n=200, spacing=0.002):
    g = np.arange(n) * spacing
    x, y = np.meshgrid(g, g)
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))).astype(np.float32)
    return xyz, np.full((len(xyz), 3), 100, np.uint8)


def test_downsample_averages_points_and_colors_per_voxel():
    xyz = np.array([[0.001, 0.001, 0.001], [0.003, 0.001, 0.001], [0.011, 0.0, 0.0]], np.float32)
    rgb = np.array([[0, 0, 0], [100, 50, 10], [7, 7, 7]], np.uint8)
    out_xyz, out_rgb = downsample(xyz, rgb, 0.01)
    order = np.argsort(out_xyz[:, 0])
    np.testing.assert_allclose(out_xyz[order[0]], [0.002, 0.001, 0.001], atol=1e-7)
    np.testing.assert_array_equal(out_rgb[order], [[50, 25, 5], [7, 7, 7]])


def test_adaptive_map_assigns_each_point_once():
    xyz, rgb = _plane()
    inside = xyz[:, 0] < 0.1
    m = adaptive_map(xyz, rgb, inside, 0.004, 0.012, "test", {"kind": "box"})
    assert int(m.inside.sum()) == count_voxels(xyz[inside], 0.004)
    assert int((~m.inside).sum()) == count_voxels(xyz[~inside], 0.012)
    assert np.all(m.xyz[m.inside, 0] < 0.1) and np.all(m.xyz[~m.inside, 0] >= 0.1)


def test_shared_inner_voxel_matches_budget_within_tolerance():
    xyz, _ = _plane()
    target = count_voxels(xyz, 0.01)
    insides = {"a": xyz[:, 0] < 0.08, "b": xyz[:, 1] < 0.08}
    inner, solutions, _ = choose_voxels(xyz, insides, target, [0.005, 0.0075], 0.05, 0.05)
    assert inner == 0.005
    for s in solutions.values():
        assert s["feasible"] and s["inner_voxel_m"] == inner and s["outer_voxel_m"] > 0.01
        assert abs(s["points"] - target) / target <= 0.05


def test_infeasible_budget_is_reported_not_hidden():
    xyz, _ = _plane()
    target = count_voxels(xyz, 0.01)
    # The whole cloud is ROI at a finer inner voxel: the count cannot drop to the budget.
    _, solutions, tried = choose_voxels(xyz, {"all": np.ones(len(xyz), bool)}, target, [0.005], 0.05, 0.05)
    assert not solutions["all"]["feasible"] and solutions["all"]["relative_error"] > 0.05 and len(tried) == 1
