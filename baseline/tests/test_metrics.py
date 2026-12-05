import numpy as np

from droid_fusion.evaluate import depth_agreement, held_out_split, point_agreement, zbuffer


def test_chamfer_thresholds_and_empty():
    a = np.array([[0, 0, 1], [1, 0, 1]])
    b = a + [0, .015, 0]
    assert point_agreement(a, a)["chamfer_unsquared_mm"] == 0
    stats = point_agreement(a, b)
    assert np.isclose(stats["chamfer_unsquared_mm"], 15)
    assert stats["f1_10mm"] == 0 and stats["f1_20mm"] == 1
    assert point_agreement(a, np.empty((0,3)))["chamfer_unsquared_mm"] is None


def test_holdout_zbuffer_and_minimum_overlap():
    fusion, query = held_out_split(list(range(1, 12)), 5)
    assert query == [5, 10]
    assert 1 in fusion and not set(fusion)&set(query)
    points = np.array([[0,0,1], [0,0,2], [0,0,-1], [1,0,1], [30,0,1]])
    result = zbuffer(points, np.eye(4), np.eye(3), (2,2))
    np.testing.assert_allclose(result, [[1,1], [np.nan,np.nan]])
    observed = np.array([[1.01, 1.02], [.99, np.nan]])
    row, errors = depth_agreement(observed, result, 2)
    assert row["overlap_fraction"] == 2/3 and np.isclose(row["mae_mm"], 15)
    assert len(errors) == 2
    row, _ = depth_agreement(observed, result, 3)
    assert not row["accepted"] and row["mae_mm"] is None
