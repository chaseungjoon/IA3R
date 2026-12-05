import numpy as np

from ia3r.roi import Box, Tube, gripper_close_observation, lateral_shift, simplify


def test_tube_contains_points_within_radius_of_any_segment():
    tube = Tube([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0]], 0.1)
    points = np.array([[0.5, 0.09, 0], [0.5, 0.11, 0], [1.05, 0.5, 0], [-0.09, 0, 0], [-0.2, 0, 0], [1, 1.09, 0]])
    np.testing.assert_array_equal(tube.contains(points), [True, False, True, True, False, True])


def test_lateral_shift_is_horizontal_and_perpendicular_to_approach():
    path = np.array([[0.3, 0.0, 0.2], [0.5, 0.0, 0.1]])
    shifted = lateral_shift(path, 0.12)
    np.testing.assert_allclose(shifted - path, [[0, 0.12, 0], [0, 0.12, 0]], atol=1e-12)


def test_simplify_keeps_ends_and_drops_dense_samples():
    path = np.array([[0, 0, 0], [0.001, 0, 0], [0.01, 0, 0], [0.012, 0, 0]])
    np.testing.assert_allclose(simplify(path, 0.005), [[0, 0, 0], [0.01, 0, 0], [0.012, 0, 0]])


def test_gripper_close_is_first_change_after_start():
    gripper = np.array([0.0, 0.5, 0.0, 0.0, 0.01, 0.2, 0.8])
    assert gripper_close_observation(gripper, 2, 0.025) == 5
    assert gripper_close_observation(np.zeros(5), 0, 0.025) is None


def test_box_bounds_are_inclusive():
    box = Box([0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(box.contains([[1, 1, 1], [1.01, 0.5, 0.5]]), [True, False])
