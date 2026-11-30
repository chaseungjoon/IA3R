import json
from pathlib import Path

import numpy as np
import pytest

from droid_fusion.fk import BASE, JOINTS, TIP, forward


def test_panda_against_independent_mujoco_reference():
    source = Path(__file__).resolve().parents[1] / "assets" / "panda_link8_mujoco.json"
    data = json.loads(source.read_text())
    joints = [case["q_rad"] for case in data["fixtures"]]
    output = forward(joints)
    assert BASE == "panda_link0"
    assert TIP == data["tip"] == "panda_link8"
    assert JOINTS == tuple(f"panda_joint{i}" for i in range(1, 8))
    assert output.shape == (4, 4, 4)
    for i, expected in enumerate(data["fixtures"]):
        np.testing.assert_allclose(output[i, :3, 3], expected["position_m"], atol=2e-7)
        np.testing.assert_allclose(output[i, :3, :3], expected["rotation"], atol=2e-7)


@pytest.mark.parametrize("q", [[0] * 6, [float("nan")] * 7])
def test_reject_invalid_joints(q):
    with pytest.raises(ValueError):
        forward(q)
