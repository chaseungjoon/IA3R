import h5py
import numpy as np
import pytest

from droid_fusion.droid_io import resolve
from droid_fusion.sync import image_mapping, interpolate_states


def test_interpolation_brackets_and_rejects_dropout():
    q = np.array([[0]*7, [4]*7, [300]*7])
    results = list(interpolate_states([0, 40, 340], q, [-1, 10, 40, 80, 400], 50))
    assert results[0] == (None, None, None, None)
    np.testing.assert_allclose(results[1][0], [1]*7)
    assert results[1][1:] == (0, 1, 30)
    np.testing.assert_allclose(results[2][0], q[1])
    assert results[3] == (None, 1, 2, 260)
    assert results[4] == (None, None, None, None)


def test_maps_partially_matched_svo_and_rejects_ambiguous_index():
    assert image_mapping([100, 200, 300, 400], [100, 175, 300]) == {0: 0, 2: 2}
    assert image_mapping([100, 200], frame_count=2) == {0: 0, 1: 1}
    with pytest.raises(ValueError):
        image_mapping([100, 200], frame_count=1)
    with pytest.raises(ValueError):
        image_mapping([100, 100], frame_count=2)
    with pytest.raises(ValueError):
        image_mapping([100, 200], [100, 100])


def test_hdf5_resolution_ignores_action_and_rejects_ambiguity(tmp_path):
    measured = ("observation/robot_state/joint_positions", "observation/robot_state/joint_position")
    with h5py.File(tmp_path / "synthetic.h5", "w") as h5:
        h5["action/joint_position"] = np.ones((5, 7))
        with pytest.raises(ValueError):
            resolve(h5, *measured)
        h5[measured[0]] = np.zeros((5, 7))
        assert resolve(h5, *measured) == measured[0]
        h5[measured[1]] = np.ones((5, 7))
        with pytest.raises(ValueError, match="Expected one"):
            resolve(h5, *measured)
