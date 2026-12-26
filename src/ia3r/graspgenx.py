"""GraspGenX grasp candidates in IA3R's flange (panda_link8) convention.

GraspGenX (NVlabs, CVPR 2026; external/GraspGenX) generates 6-DoF grasps for a segmented object point cloud and
any gripper given its swept volume. It pins numpy 1.26, so it runs in its own environment through
scripts/graspgenx_infer.py and the two sides exchange .npz bytes: ``generate`` runs it once on files (CPU or CUDA);
``Server`` keeps one model loaded (on the GPU) and ``Client`` sends it clouds from any worker process.

Frames. GraspGenX returns the pose of the gripper URDF root (``world``), +z the approach and +x the closing
direction; the URDF puts ``robotiq_arg2f_base_link`` at its origin turned +90° about z (drivers at base-link
y = ±0.0306 m, z = 0.0549 m). IA3R poses are the flange: the Menagerie Robotiq ``base`` body (the same link and
driver offsets) sits at flange z = 0.0133 m with the flange's orientation, closing along flange y (measured on the
compiled scene). So T_flange_G = [Rz(−90°) | (0, 0, 0.0133)] and a flange pose is G · T_flange_G⁻¹. The gripper
is symmetric about its approach axis, so a grasp and its 180° turn are the same grasp.
"""

import io
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_Z_M = 0.0133  # Menagerie base body in the flange frame (mount_z_m 0.0025 + base_mount 0.007 + base 0.0038)
T_FLANGE_G = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, BASE_Z_M], [0.0, 0.0, 0.0, 1.0]])
T_G_FLANGE = np.linalg.inv(T_FLANGE_G)


def to_flange(grasps):
    """GraspGenX base-link poses (K, 4, 4) → flange poses (K, 4, 4) in the same world frame."""
    return np.asarray(grasps, dtype=float) @ T_G_FLANGE


def to_graspgenx(poses):
    return np.asarray(poses, dtype=float) @ T_FLANGE_G


def _python(python):
    python = Path(python or ROOT / "external" / "GraspGenX" / ".venv" / "bin" / "python")
    if not python.is_absolute():
        python = ROOT / python
    if not python.exists():
        raise FileNotFoundError(f"{python} missing: run scripts/setup_graspgenx.sh")
    return python


def _unpack(out, names):
    if "_error" in out.files:
        raise RuntimeError(f"GraspGenX failed: {out['_error']}")
    return {
        name: dict(
            poses=to_flange(out[f"{name}/grasps"]),
            conf=out[f"{name}/conf"],
            obb=out[f"{name}/obb"],
            seconds=float(out[f"{name}/seconds"]),
        )
        for name in names
    }


class Server:
    """scripts/graspgenx_infer.py --serve in the GraspGenX environment, as a context manager."""

    def __init__(
        self,
        port,
        python=None,
        device="cuda",
        gripper="robotiq_2f_85",
        planner="graspmoe",
        num_grasps=200,
        topk=100,
        log=None,
    ):
        self.port = port
        self.cmd = [
            str(_python(python)),
            "-I",
            str(ROOT / "scripts" / "graspgenx_infer.py"),
            "--serve",
            str(port),
            "--device",
            device,
            "--gripper",
            gripper,
            "--planner",
            planner,
            "--num-grasps",
            str(num_grasps),
            "--topk",
            str(topk),
        ]
        self.log = log

    def __enter__(self):
        out = open(self.log, "a") if self.log else subprocess.DEVNULL  # noqa: SIM115
        self.process = subprocess.Popen(self.cmd, stdout=out, stderr=out)
        for _ in range(600):
            if self.process.poll() is not None:
                raise RuntimeError(f"GraspGenX server exited ({self.process.returncode}); see {self.log}")
            try:
                Client(self.port).ping()
                return self
            except (ConnectionRefusedError, OSError):
                time.sleep(0.5)
        raise TimeoutError("GraspGenX server did not come up")

    def __exit__(self, *exc):
        try:
            Client(self.port).stop()
        except OSError:
            pass
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()


class Client:
    """Requests to a running Server (one connection per request)."""

    def __init__(self, port):
        self.port = port
        self.key = os.environ.get("IA3R_GRASPGENX_KEY", "ia3r").encode()

    def _send(self, arrays):
        from multiprocessing.connection import Client as Connection

        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        with Connection(("127.0.0.1", self.port), authkey=self.key) as conn:
            conn.send_bytes(buffer.getvalue())
            if "_stop" in arrays:
                return None
            reply = conn.recv_bytes()
            return np.load(io.BytesIO(reply)) if reply else None

    def ping(self):
        self._send({"_ping": np.zeros(0)})

    def stop(self):
        self._send({"_stop": np.zeros(0)})

    def generate(self, clouds, num_grasps=None, topk=None, seed=0):
        arrays = {name: np.asarray(p, dtype=np.float32) for name, p in clouds.items()}
        arrays["_seed"] = np.int64(seed)
        if num_grasps is not None:
            arrays["_num_grasps"] = np.int64(num_grasps)
        if topk is not None:
            arrays["_topk"] = np.int64(topk)
        return _unpack(self._send(arrays), clouds)


def generate(
    clouds,
    python=None,
    gripper="robotiq_2f_85",
    planner="graspmoe",
    num_grasps=200,
    topk=100,
    seed=0,
    threads=8,
    workdir=None,
    device="cpu",
):
    """Grasps for each named object cloud {name: (N, 3)}. Returns {name: dict(poses (K, 4, 4) flange, conf (K,),
    obb (K,) bool, seconds)} sorted by confidence. Runs scripts/graspgenx_infer.py in the GraspGenX environment."""
    python = _python(python)
    with tempfile.TemporaryDirectory(dir=workdir) as tmp:
        src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
        np.savez(src, **{name: np.asarray(p, dtype=np.float32) for name, p in clouds.items()})
        cmd = [
            str(python),
            "-I",
            str(ROOT / "scripts" / "graspgenx_infer.py"),
            str(src),
            str(dst),
            "--gripper",
            gripper,
            "--planner",
            planner,
            "--num-grasps",
            str(num_grasps),
            "--topk",
            str(topk),
            "--seed",
            str(seed),
            "--threads",
            str(threads),
            "--device",
            device,
        ]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"GraspGenX failed ({done.returncode}):\n{done.stderr[-4000:]}")
        with np.load(dst) as out:
            return _unpack(out, clouds)
