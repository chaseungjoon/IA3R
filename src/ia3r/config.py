"""YAML experiment configuration with ``extends`` inheritance and validation."""

import copy
import os
from pathlib import Path

import numpy as np
import yaml
from droid_fusion.geometry import workspace_bounds

METHODS = ("uniform", "manual", "path", "shifted_path")
MEMORY_CONDITIONS = ("single_raw", "fusion_raw", "fusion_uniform", "fusion_manual_roi")


def _merge(base, override):
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError(f"Config inheritance cycle at {path}")
    with path.open() as stream:
        config = yaml.safe_load(stream) or {}
    parent = config.pop("extends", None)
    if parent is None:
        return config
    return _merge(_read(path.parent / parent, (*seen, path)), config)


def box(values, name):
    values = np.asarray(values, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all() or np.any(values[:3] >= values[3:]):
        raise ValueError(f"{name} must be [xmin, ymin, zmin, xmax, ymax, zmax] with min < max")
    return values.tolist()


def validate(config):
    for key in ("frames_run", "output", "masks", "budget", "adaptive", "roi", "evaluation", "methods"):
        if key not in config:
            raise ValueError(f"Config is missing '{key}'")
    masks = config["masks"]
    bounds = workspace_bounds(masks["workspace_m"]).ravel()
    if not isinstance(masks["workspace_m"], dict):
        masks["workspace_m"] = [float(value) if np.isfinite(value) else None for value in bounds]
    rows = masks.get("mask_rows")
    if rows is not None and not 0 <= rows[0] < rows[1] <= 1:
        raise ValueError("masks.mask_rows must satisfy 0 <= lo < hi <= 1")
    budget, adaptive = config["budget"], config["adaptive"]
    candidates = adaptive["inner_voxel_candidates_m"]
    if (
        budget["reference_voxel_m"] <= 0
        or not 0 < budget["tolerance"] < 1
        or not candidates
        or min(candidates) <= 0
        or adaptive["max_outer_voxel_m"] < max(candidates)
    ):
        raise ValueError("Budget voxel, tolerance or adaptive voxel candidates are invalid")
    if config["roi"].get("manual_box_m") is not None:
        config["roi"]["manual_box_m"] = box(config["roi"]["manual_box_m"], "roi.manual_box_m")
    evaluation_roi = config["roi"]["evaluation"]
    if isinstance(evaluation_roi, list):
        config["roi"]["evaluation"] = box(evaluation_roi, "roi.evaluation")
    elif evaluation_roi not in ("manual", "path"):
        raise ValueError("roi.evaluation must be 'manual', 'path' or a 6-value box")
    path = config["roi"]["path"]
    if path["gripper_width_m"] <= 0 or path["margin_m"] < 0 or len(path["tcp_offset_m"]) != 3:
        raise ValueError("roi.path needs positive gripper width, non-negative margin and a 3D TCP offset")
    unknown = set(config["methods"]) - set(METHODS)
    if unknown or "uniform" not in config["methods"]:
        raise ValueError(f"methods must include 'uniform' and only use {METHODS}")
    unknown = set(config.get("memory", {}).get("conditions", [])) - set(MEMORY_CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown memory conditions {sorted(unknown)}; use {MEMORY_CONDITIONS}")
    evaluation = config["evaluation"]
    if evaluation["pixel_stride"] < 1 or masks.get("pixel_stride", 1) < 1 or evaluation["splat_px"] < 0:
        raise ValueError("Pixel strides must be >= 1 and splat_px >= 0")
    return config


def load(path, frames_run=None, output=None, manual_box=None):
    config = _read(path)
    if frames_run is not None:
        config["frames_run"] = str(frames_run)
    if output is not None:
        config["output"] = str(output)
    if manual_box is not None:
        config.setdefault("roi", {})["manual_box_m"] = list(manual_box)
    config["config_path"] = str(Path(path).resolve())
    return validate(config)


def default_jobs(limit, worker_gb=7):
    """Simulation worker processes that fit in this machine's RAM (up to ~6.6 GB each), at most ``limit``."""
    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return max(1, min(limit, int(ram_gb // worker_gb)))
