"""Artifact serialization and local reproducibility metadata."""

import csv
import json
import logging
from pathlib import Path
import platform
import subprocess

import numpy as np

from .acquire import digest


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=_json_value, allow_nan=False) + "\n")


def save_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def create_run(path):
    base = Path(path)
    for suffix in range(1000):
        folder = base if not suffix else base.with_name(f"{base.name}_{suffix:02}")
        try:
            folder.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            continue
        for sub in ("logs", "figures", "clouds", "frames"):
            (folder / sub).mkdir()
        return folder
    raise ValueError(f"Could not create an unused run directory under {base}")


def logger_for_run(path):
    log = logging.getLogger()
    log.setLevel(logging.INFO)
    file = logging.FileHandler(path)
    file.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(file)
    return file


def code_identity():
    root = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    files = sorted((root / "src" / "droid_fusion").glob("*.py"))
    return dict(git_revision=head.stdout.strip() if head.returncode == 0 else None,
                python=platform.python_version(),
                source_sha256={str(f.relative_to(root)): digest(f) for f in files})
