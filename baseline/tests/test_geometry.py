import numpy as np
import pytest

from droid_fusion.geometry import apply, inverse, pose6, project, resize_intrinsics, unproject, validate_transform


def test_noncommuting_transform_and_inverse():
    t_b_e = pose6([1, 2, 3, 0, 0, np.pi/2])
    t_e_c = pose6([2, 0, 0, 0, 0, 0])
    p = np.array([[1, 0, 0]])
    expected = [[1, 5, 3]]
    np.testing.assert_allclose(apply(t_b_e @ t_e_c, p), expected)
    assert not np.allclose(apply(t_e_c @ t_b_e, p), expected)
    np.testing.assert_allclose(apply(inverse(t_b_e @ t_e_c), np.array(expected)), p, atol=1e-12)
    with pytest.raises(ValueError):
        validate_transform(np.diag([1, 1, -1, 1]))


def test_pinhole_round_trip_and_positive_z():
    k = np.array([[120, 0, 1.5], [0, 150, 1.0], [0, 0, 1]])
    z = np.array([[np.nan, .3, 0], [-.2, .5, .8]])
    p, (v, u) = unproject(z, k, np.array([[1, 1, 1], [1, 0, 1]], dtype=bool))
    uv, depth, keep = project(np.concatenate([p, [[0, 0, -1], [np.inf, 0, 1]]]), k)
    np.testing.assert_allclose(uv, np.column_stack([u, v]), atol=1e-12)
    np.testing.assert_allclose(depth, [.3, .8])
    assert keep.tolist() == [True, True, False, False]


def test_resize_crop_pixel_centers():
    k = np.array([[200, 0, 55], [0, 190, 44], [0, 0, 1]])
    k2 = resize_intrinsics(k, (100, 80), (50, 20), (5, 4))
    np.testing.assert_allclose(k2, [[100, 0, 24.75], [0, 47.5, 9.625], [0, 0, 1]])
