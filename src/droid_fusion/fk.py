"""Franka Panda/FR3 common kinematics from the pinned franka_ros URDF xacro."""

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transform, validate_transform

BASE = "panda_link0"
TIP = "panda_link8"
JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))

# franka_description/robots/common/franka_arm.xacro. URDF evaluates
# origin translation and RPY before the joint's local +Z rotation.
_ORIGINS = (
    ((0, 0, 0.333), 0),
    ((0, 0, 0), -np.pi / 2),
    ((0, -0.316, 0), np.pi / 2),
    ((0.0825, 0, 0), np.pi / 2),
    ((-0.0825, 0.384, 0), -np.pi / 2),
    ((0, 0, 0), np.pi / 2),
    ((0.088, 0, 0), np.pi / 2),
)
_FIXED = tuple(transform(Rotation.from_euler("x", roll).as_matrix(), xyz) for xyz, roll in _ORIGINS)
_FLANGE = transform(np.eye(3), [0, 0, 0.107])


def forward(q):
    """Accept (..., 7) measured radians in JOINTS order. Return T_B_link8."""
    q = np.asarray(q, dtype=float)
    if q.ndim == 0 or q.shape[-1] != 7 or not np.isfinite(q).all():
        raise ValueError("Panda FK requires seven finite measured joint positions")
    result = np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4)).copy()
    for index, origin in enumerate(_FIXED):
        angle = q[..., index]
        rotation = np.broadcast_to(np.eye(4), result.shape).copy()
        c, s = np.cos(angle), np.sin(angle)
        rotation[..., 0, 0] = rotation[..., 1, 1] = c
        rotation[..., 1, 0], rotation[..., 0, 1] = s, -s
        result = result @ origin @ rotation
    return validate_transform(result @ _FLANGE)
