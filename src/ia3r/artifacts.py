"""Run directories, PLY export and reproducibility metadata."""

import logging
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from droid_fusion.artifacts import save_csv, save_json

__all__ = ["save_csv", "save_json", "create_run", "write_ply", "manifest", "start_logging"]

ROOT = Path(__file__).resolve().parents[2]


def create_run(path):
    """Create ``path`` or the first unused ``path_NN`` so earlier results are never overwritten."""
    base = Path(path)
    for suffix in range(1000):
        folder = base if not suffix else base.with_name(f"{base.name}_{suffix:02}")
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        for sub in ("clouds", "figures", "logs"):
            (folder / sub).mkdir()
        return folder
    raise ValueError(f"Could not create an unused run directory under {base}")


def start_logging(path):
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in root.handlers):
        console = logging.StreamHandler(sys.stderr)
        console.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        root.addHandler(console)
    return handler


def write_ply(path, cloud):
    """Binary PLY with float32 xyz, uchar rgb and uchar ``roi`` (1 = point from the map's ROI interior)."""
    fields = [(a, "<f4") for a in "xyz"] + [(c, "u1") for c in ("red", "green", "blue")] + [("roi", "u1")]
    data = np.empty(len(cloud.xyz), dtype=fields)
    for axis, values in zip("xyz", cloud.xyz.T, strict=True):
        data[axis] = values
    for channel, values in zip(("red", "green", "blue"), cloud.rgb.T, strict=True):
        data[channel] = values
    data["roi"] = cloud.inside
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(data)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "property uchar roi\nend_header\n")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        data.tofile(stream)


def manifest(output, config, command):
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True,
                           check=False)
    (Path(output) / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_json(Path(output) / "run_manifest.json",
              dict(command=command, created=datetime.now(UTC).isoformat(), output=str(output),
                   git_revision=head.stdout.strip() or None, git_dirty=bool(dirty.stdout.strip()),
                   python=platform.python_version(), platform=platform.platform(),
                   packages={name: version(name) for name in ("numpy", "scipy", "matplotlib", "droid-fusion",
                                                              "snu-vgi-ia3r")}))
