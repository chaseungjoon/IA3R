"""Resolve audited native DROID paths and retain the inspected HDF5 schema."""

from dataclasses import dataclass
import json
from pathlib import Path

import h5py
import numpy as np


def read_metadata(directory):
    files = list(Path(directory).glob("metadata_*.json"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one metadata_*.json in {directory}, found {len(files)}")
    with files[0].open() as stream:
        value = json.load(stream)
    for key in ("uuid", "robot_serial", "wrist_cam_serial", "trajectory_length"):
        if key not in value:
            raise ValueError(f"Missing DROID episode metadata field {key}")
    return files[0], value


def resolve(h5, *aliases, required=True):
    found = [key for key in aliases if isinstance(h5.get(key), h5py.Dataset)]
    if len(found) > 1 or (required and not found):
        raise ValueError(f"Expected one native observation dataset among {aliases}. Found {found}")
    return found[0] if found else None


def summarize(h5):
    schema = {}

    def visit(key, item):
        entry = {"attributes": dict(item.attrs)}
        if isinstance(item, h5py.Dataset):
            sample = np.asarray(item[0] if item.ndim and len(item) else item[()] if not item.ndim else [])
            if sample.dtype.kind in "ifub":
                sample = sample.flatten()[:12]
                sample = [(v.item() if np.isfinite(v) else None) for v in sample]
            else:
                sample = str(sample)[:200]
            entry.update(shape=item.shape, dtype=str(item.dtype), first_row_sample=sample)
        schema[key] = entry

    h5.visititems(visit)
    return {"root_attributes": dict(h5.attrs), "datasets_and_groups": schema}


@dataclass
class Camera:
    serial: str
    received_ms: np.ndarray
    estimated_ms: np.ndarray | None
    recorded: np.ndarray | None
    mount: np.ndarray | None
    intrinsics: np.ndarray | None


class Episode:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.metadata_path, self.metadata = read_metadata(self.directory)
        self.h5_path = self.directory / "trajectory.h5"
        if not self.h5_path.is_file():
            raise ValueError(f"Missing native trajectory file {self.h5_path}")
        self.keys = {}
        with h5py.File(self.h5_path) as h5:
            self.schema = summarize(h5)
            self.schema["resolved"] = self.keys
            self.schema["metadata"] = self.metadata
            root = "observation/robot_state/"
            self.q = self._read(h5, "measured_joints", root + "joint_positions", root + "joint_position")
            self.cartesian = self._read(h5, "measured_cartesian", root + "cartesian_position")
            self.gripper = self._read(h5, "gripper", root + "gripper_position")
            if self.q.ndim != 2 or self.q.shape[1] != 7 or not np.isfinite(self.q).all():
                raise ValueError("Measured joint position dataset is not finite Nx7")
            n = len(self.q)
            if n != int(self.metadata["trajectory_length"]) or self.cartesian.shape != (n, 6) or self.gripper.shape != (n,):
                raise ValueError("Trajectory and observation lengths disagree")
            prefix = "observation/timestamp/robot_state/"
            seconds = self._read(h5, "robot_seconds", prefix + "robot_timestamp_seconds")
            nanos = self._read(h5, "robot_nanos", prefix + "robot_timestamp_nanos")
            if seconds.shape != (n,) or nanos.shape != (n,) or np.any((nanos < 0) | (nanos >= 1e9)):
                raise ValueError("Invalid native robot seconds/nanoseconds")
            self.robot_ms = seconds.astype(float) * 1000 + nanos.astype(float) / 1e6
            host_start = self._read(h5, "robot_read_start", prefix + "read_start")
            host_end = self._read(h5, "robot_read_end", prefix + "read_end")
            if host_start.shape != (n,) or host_end.shape != (n,) or np.any(host_end < host_start):
                raise ValueError("Invalid local wall-clock robot read interval")
            self.robot_host_ms = (host_start.astype(float) + host_end) / 2
            self.cameras = {}
            for role in ("wrist", "ext1", "ext2"):
                serial = str(self.metadata.get(f"{role}_cam_serial", ""))
                if not serial.isdigit():
                    if role == "wrist":
                        raise ValueError("Wrist camera serial is missing from metadata")
                    continue
                prefix = f"observation/timestamp/cameras/{serial}"
                received = self._read(h5, role + "_received", prefix + "_frame_received", required=role == "wrist")
                if received is None:
                    self.schema.setdefault("camera_warnings", {})[role] = f"No frame timestamps for {serial}"
                    continue
                estimated = self._read(h5, role + "_estimated", prefix + "_estimated_capture", required=False)
                camera_type = self._read(h5, role + "_type", f"observation/camera_type/{serial}", required=False)
                if camera_type is not None and not np.all(camera_type == (0 if role == "wrist" else 1)):
                    raise ValueError(f"Native camera role disagrees with metadata for {serial}")
                ex = f"observation/camera_extrinsics/{serial}_left"
                recorded = self._read(h5, role + "_recorded", ex, required=False)
                mount = self._read(h5, role + "_mount", ex + "_gripper_offset", required=False)
                k = self._read(h5, role + "_K", f"observation/camera_intrinsics/{serial}_left", required=False)
                if received.shape != (n,) or not np.isfinite(received).all() or np.any(np.diff(received) < 0):
                    raise ValueError(f"Invalid camera timestamp series for {serial}")
                for array, shape in ((estimated, (n,)), (recorded, (n, 6))):
                    if array is not None and (array.shape != shape or not np.isfinite(array).all()):
                        raise ValueError(f"Invalid per-observation camera data for {serial}")
                self.cameras[role] = Camera(serial, received, estimated, recorded, mount, k)

    def _read(self, h5, name, *aliases, required=True):
        path = resolve(h5, *aliases, required=required)
        self.keys[name] = path
        return h5[path][()] if path is not None else None

    def stereo_path(self, camera):
        return self.directory / "recordings" / "MP4" / f"{camera.serial}-stereo.mp4"

    def svo_path(self, camera):
        return self.directory / "recordings" / "SVO" / f"{camera.serial}.svo"

    def mono_path(self, camera):
        return self.directory / "recordings" / "MP4" / f"{camera.serial}.mp4"
