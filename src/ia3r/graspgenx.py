"""GraspGenX grasp candidates in IA3R's flange (panda_link8) convention.

GraspGenX (NVlabs, CVPR 2026; external/GraspGenX) generates 6-DoF grasps for a segmented object point cloud and
any gripper given its swept volume. It pins numpy 1.26, so it runs in its own environment through
scripts/graspgenx_cpu.py (CPU only) and the two sides exchange .npz files.

Frames. GraspGenX returns the pose of the gripper URDF root (``world``), +z the approach and +x the closing
direction; the URDF puts ``robotiq_arg2f_base_link`` at its origin turned +90° about z (drivers at base-link
y = ±0.0306 m, z = 0.0549 m). IA3R poses are the flange: the Menagerie Robotiq ``base`` body (the same link and
driver offsets) sits at flange z = 0.0133 m with the flange's orientation, closing along flange y (measured on the
compiled scene). So T_flange_G = [Rz(−90°) | (0, 0, 0.0133)] and a flange pose is G · T_flange_G⁻¹. The gripper
is symmetric about its approach axis, so a grasp and its 180° turn are the same grasp.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_Z_M = 0.0133  # Menagerie base body in the flange frame (mount_z_m 0.0025 + base_mount 0.007 + base 0.0038)
T_FLANGE_G = np.array([[0.0, 1.0, 0.0, 0.0],
                       [-1.0, 0.0, 0.0, 0.0],
                       [0.0, 0.0, 1.0, BASE_Z_M],
                       [0.0, 0.0, 0.0, 1.0]])
T_G_FLANGE = np.linalg.inv(T_FLANGE_G)


def to_flange(grasps):
    """GraspGenX base-link poses (K, 4, 4) → flange poses (K, 4, 4) in the same world frame."""
    return np.asarray(grasps, dtype=float) @ T_G_FLANGE


def to_graspgenx(poses):
    return np.asarray(poses, dtype=float) @ T_FLANGE_G


def generate(clouds, python=None, gripper="robotiq_2f_85", planner="graspmoe", num_grasps=200, topk=100, seed=0,
             threads=8, workdir=None):
    """Grasps for each named object cloud {name: (N, 3)}. Returns {name: dict(poses (K, 4, 4) flange, conf (K,),
    obb (K,) bool, seconds)} sorted by confidence. Runs scripts/graspgenx_cpu.py in the GraspGenX environment."""
    python = Path(python or ROOT / "external" / "GraspGenX" / ".venv" / "bin" / "python")
    if not python.is_absolute():
        python = ROOT / python
    if not python.exists():
        raise FileNotFoundError(f"{python} missing: run scripts/setup_graspgenx.sh")
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(src, **{name: np.asarray(p, dtype=np.float32) for name, p in clouds.items()})
        cmd = [str(python), "-I", str(ROOT / "scripts" / "graspgenx_cpu.py"), str(src), str(dst), "--gripper",
               gripper, "--planner", planner, "--num-grasps", str(num_grasps), "--topk", str(topk), "--seed",
               str(seed), "--threads", str(threads)]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"GraspGenX failed ({done.returncode}):\n{done.stderr[-4000:]}")
        with np.load(dst) as out:
            return {name: dict(poses=to_flange(out[f"{name}/grasps"]), conf=out[f"{name}/conf"],
                               obb=out[f"{name}/obb"], seconds=float(out[f"{name}/seconds"]))
                    for name in clouds}
