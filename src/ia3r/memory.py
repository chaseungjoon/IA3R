"""Native-resolution memory measurements (PLAN.md §3). Each condition runs in a fresh Python process.

Peak RSS here covers loading cached RGB-D frames, back-projection, masking and map building. Stereo
decoding and depth computation happen in the baseline run; its peak RSS is copied from runtime.json.
"""

import argparse
import json
import logging
import resource
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from .artifacts import create_run, manifest, save_csv, save_json
from .frames import FrameRun
from .roi import Box
from .sampling import adaptive_map, choose_voxels, count_voxels, raw_map, uniform_map

LOG = logging.getLogger(__name__)
MIB = 2**20
LABELS = {
    "single_raw": "1 frame · no downsampling",
    "fusion_raw": "fusion frames · no downsampling",
    "fusion_uniform": "fusion frames · uniform voxel",
    "fusion_manual_roi": "fusion frames · manual ROI voxel",
}


def _rss_mib():
    unit = 2**20 if sys.platform == "darwin" else 1024  # ru_maxrss is in bytes on macOS and in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def measure(config, condition):
    """Run one condition in the current process and return its measurements."""
    rss_imports = _rss_mib()
    box = config["roi"].get("manual_box_m")
    if condition == "fusion_manual_roi" and box is None:
        return dict(condition=condition, status="not_run", reason="roi.manual_box_m is not set")
    run = FrameRun(config["frames_run"])
    masks = config["masks"]
    observations = run.fusion[:1] if condition == "single_raw" else run.fusion
    xyz, rgb, frames = run.accumulate(
        observations, masks["workspace_m"], masks.get("mask_rows"), masks.get("pixel_stride", 1)
    )
    reference = config["budget"]["reference_voxel_m"]
    budget = None
    if condition in ("single_raw", "fusion_raw"):
        cloud = raw_map(xyz, rgb)
    elif condition == "fusion_uniform":
        cloud = uniform_map(xyz, rgb, reference)
    else:
        inside = Box(box).contains(xyz)
        target = count_voxels(xyz, reference)
        adaptive = config["adaptive"]
        _, solutions, _ = choose_voxels(
            xyz,
            {"manual": inside},
            target,
            adaptive["inner_voxel_candidates_m"],
            adaptive["max_outer_voxel_m"],
            config["budget"]["tolerance"],
        )
        s = solutions["manual"]
        cloud = adaptive_map(xyz, rgb, inside, s["inner_voxel_m"], s["outer_voxel_m"], "manual")
        budget = dict(
            target=target,
            inner_voxel_m=s["inner_voxel_m"],
            outer_voxel_m=s["outer_voxel_m"],
            relative_error=(len(cloud) - target) / target,
            feasible=s["feasible"],
        )
    valid = np.array([f["valid_points"] for f in frames])
    masked = np.array([f["masked_points"] for f in frames])
    return dict(
        condition=condition,
        status="completed",
        label=LABELS[condition],
        frames=len(frames),
        observations=observations,
        height=frames[0]["height"],
        width=frames[0]["width"],
        rgb_dtype=frames[0]["rgb_dtype"],
        depth_dtype=frames[0]["depth_dtype"],
        depth_unit="m (axial Z, NaN = invalid)",
        pixel_stride=masks.get("pixel_stride", 1),
        image_bytes=int(sum(f["image_bytes"] for f in frames)),
        valid_points_total=int(valid.sum()),
        masked_points_total=int(masked.sum()),
        valid_points_median=float(np.median(valid)),
        masked_points_median=float(np.median(masked)),
        accumulated_input_bytes=xyz.nbytes + rgb.nbytes,
        final_points=len(cloud),
        inner_voxel_m=cloud.inner_voxel_m,
        outer_voxel_m=cloud.outer_voxel_m,
        map_layout="xyz float32 + rgb uint8 (15 B/point)",
        map_bytes=cloud.nbytes,
        map_mib=cloud.nbytes / MIB,
        xyzrgb_float32_mib=len(cloud) * 24 / MIB,
        open3d_legacy_float64_mib=len(cloud) * 48 / MIB,
        budget=budget,
        rss_after_imports_mib=rss_imports,
        peak_rss_mib=_rss_mib(),
        per_frame=frames,
    )


def theoretical(height, width, frames):
    pixels = height * width
    rows = []
    for name, per_unit in (
        ("RGB uint8 x3 + depth float32", 7),
        ("XYZRGB float32", 24),
        ("Open3D legacy XYZRGB float64", 48),
    ):
        rows.append(
            dict(
                storage=name,
                bytes_per_unit=per_unit,
                per_frame_mib=pixels * per_unit / MIB,
                fusion_frames=frames,
                fusion_mib=frames * pixels * per_unit / MIB,
            )
        )
    return rows


def _markdown(results, theory, source):
    lines = [
        "# IA3R memory measurements",
        "",
        f"Decoder input: {source['decoder_size']} · depth/RGB frames: {source['frame_size']} "
        f"(native: {source['native']}). Baseline stereo run peak RSS: {source['baseline_peak_rss_mib']} MiB.",
        "",
        "## Theoretical storage (every pixel valid, one point per pixel)",
        "",
        "| Storage | B per pixel/point | Per frame MiB | Fusion frames MiB |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in theory:
        lines.append(
            f"| {r['storage']} | {r['bytes_per_unit']} | {r['per_frame_mib']:.2f} "
            f"| {r['fusion_mib']:.2f} ({r['fusion_frames']} frames) |"
        )
    lines += [
        "",
        "## Measured (fresh process per condition)",
        "",
        "| Condition | Resolution · dtype | Valid points/frame · before/after mask (median) | Final points "
        "| Map array MiB | Peak RSS MiB |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for r in results:
        if r["status"] != "completed":
            lines.append(f"| {LABELS[r['condition']]} | not run: {r.get('reason', '')} | — | — | — | — |")
            continue
        lines.append(
            f"| {r['label']} | {r['width']}x{r['height']} · {r['rgb_dtype']}/{r['depth_dtype']} "
            f"| {r['valid_points_median']:,.0f} / {r['masked_points_median']:,.0f} | {r['final_points']:,} "
            f"| {r['map_mib']:.2f} | {r['peak_rss_mib']:.0f} |"
        )
    lines += [
        "",
        "Map arrays are float32 XYZ + uint8 RGB. `results.json` also lists the 24 B/point float32 and "
        "48 B/point Open3D-legacy equivalents, the per-frame counts and the RSS after imports.",
    ]
    return "\n".join(lines) + "\n"


def decoder_size(run):
    """Per-eye size the baseline decoded. Older runs store geometry.input as text without the size; their
    decoder was checked against the configured stereo size (svo.decode_frames), so use that instead."""
    source = run.calibration.get("geometry", {}).get("input")
    if isinstance(source, dict) and source.get("size"):
        return list(source["size"])
    manifest_path = run.directory / "run_manifest.json"
    if manifest_path.is_file():
        size = json.loads(manifest_path.read_text()).get("config", {}).get("stereo", {}).get("size")
        if size:
            return list(size)
    return None


def run_all(config, command):
    output = create_run(Path(config["output"]) / "memory")
    manifest(output, config, command)
    resolved = output / "config.resolved.yaml"
    run = FrameRun(config["frames_run"])
    first = run.view(run.fusion[0])
    decoder = decoder_size(run)
    source = dict(
        decoder_size=decoder,
        frame_size=[first.shape[1], first.shape[0]],
        native=decoder is not None and [first.shape[1], first.shape[0]] == list(decoder),
        baseline_peak_rss_mib=(run.runtime or {}).get("peak_rss_mib"),
    )
    if not source["native"]:
        LOG.warning(
            "Frames are %s but the decoder delivered %s. Run scripts/prepare_frames.sh for native frames.",
            source["frame_size"],
            decoder,
        )
    results = []
    for condition in config.get("memory", {}).get("conditions", list(LABELS)):
        process = subprocess.run(
            [sys.executable, "-m", "ia3r.memory", str(resolved), condition], capture_output=True, text=True, check=False
        )
        if process.returncode:
            reason = (process.stderr.strip().splitlines() or ["worker failed"])[-1]
            LOG.error("%s failed: %s", condition, reason)
            results.append(dict(condition=condition, status="failed", reason=reason))
            continue
        results.append(json.loads(process.stdout.strip().splitlines()[-1]))
        LOG.info("%s: %s", condition, {k: results[-1].get(k) for k in ("final_points", "map_mib", "peak_rss_mib")})
    theory = theoretical(first.shape[0], first.shape[1], len(run.fusion))
    save_json(output / "results.json", dict(source=source, theoretical=theory, conditions=results))
    save_csv(
        output / "results.csv",
        [{k: v for k, v in r.items() if k not in ("per_frame", "observations", "budget")} for r in results],
    )
    save_csv(
        output / "per_frame.csv", [dict(condition=r["condition"], **f) for r in results for f in r.get("per_frame", [])]
    )
    (output / "memory.md").write_text(_markdown(results, theory, source))
    return output, results


def _worker():
    parser = argparse.ArgumentParser(description="Measure one memory condition (internal)")
    parser.add_argument("config", type=Path)
    parser.add_argument("condition", choices=list(LABELS))
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    print(json.dumps(measure(config, args.condition), default=lambda v: v.tolist() if hasattr(v, "tolist") else v))


if __name__ == "__main__":
    _worker()
