"""Uniform-map baseline for one DROID wrist episode (scenario A, PLAN.md §8.2).

From a ``droid-fusion run`` (rectified native wrist RGB-D frames + measured-joint FK poses):

1. back-project every usable frame into the base frame (shared row and workspace masks), optionally save it as
   a per-frame PLY, and track how the fused raw / uniform-voxel point counts grow frame by frame;
2. fuse the fusion frames into uniform voxel maps (the 5 mm baseline, a dense 2 mm reference and a sweep);
3. evaluate every map on the held-out wrist frames (z-buffer reprojection, whole masked workspace) and measure
   how far each map's points are from the dense reference (shape preservation) and how many bytes it needs.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from . import figures  # noqa: E402
from .artifacts import save_csv, save_json, write_ply  # noqa: E402
from .evaluate import evaluate  # noqa: E402
from .frames import FrameRun, sample  # noqa: E402
from .sampling import raw_map, uniform_map  # noqa: E402

POINT_BYTES = 15  # float32 xyz + uint8 rgb
_BIAS = 1 << 20  # voxel index offset; 21 bits per axis


def map_name(voxel):
    return f"uniform_{voxel * 1000:g}mm"


def voxel_keys(xyz, voxel):
    """Unique int64 keys of the occupied ``voxel`` cells (origin-anchored grid, ±5 km at 5 mm)."""
    cells = np.floor(np.asarray(xyz, dtype=float) / voxel).astype(np.int64) + _BIAS
    if len(cells) and (cells.min() < 0 or cells.max() >= 1 << 21):
        raise ValueError("Points too far from the origin for the voxel key")
    return np.unique((cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2])


def distance_stats(query, target):
    """Nearest-neighbor distances (mm) from ``query`` to ``target``."""
    if not len(query) or not len(target):
        return dict(mean_mm=None, median_mm=None, p95_mm=None, within_2mm=None, within_5mm=None)
    d = cKDTree(target).query(query, workers=-1)[0] * 1000
    return dict(
        mean_mm=float(d.mean()),
        median_mm=float(np.median(d)),
        p95_mm=float(np.percentile(d, 95)),
        within_2mm=float(np.mean(d <= 2)),
        within_5mm=float(np.mean(d <= 5)),
    )


def frame_clouds(run, observations, workspace, rows, voxel, directory=None):
    """Per-frame base-frame clouds and cumulative growth over the fusion frames (in observation order)."""
    fusion = set(run.fusion)
    keys = np.empty(0, np.int64)
    xyz_parts, rgb_parts, stats = [], [], []
    raw_total = 0
    first = None
    for observation in observations:
        view = run.view(observation)
        s = sample(view, workspace, rows)
        position = view.pose[:3, 3]
        first = position if first is None else first
        frame_keys = voxel_keys(s.xyz, voxel)
        row = dict(
            observation=observation,
            split="fusion" if observation in fusion else "held_out",
            width=view.shape[1],
            height=view.shape[0],
            valid_fraction=float((view.valid & np.isfinite(view.depth) & (view.depth > 0)).mean()),
            valid_points=s.valid_points,
            masked_points=len(s.xyz),
            frame_bytes=len(s.xyz) * POINT_BYTES,
            frame_voxels=len(frame_keys),
            camera_x_m=float(position[0]),
            camera_y_m=float(position[1]),
            camera_z_m=float(position[2]),
            camera_travel_m=float(np.linalg.norm(position - first)),
            median_depth_m=float(np.median(view.depth[view.valid])) if view.valid.any() else None,
        )
        if observation in fusion:
            raw_total += len(s.xyz)
            new = np.setdiff1d(frame_keys, keys, assume_unique=True)
            keys = np.union1d(keys, frame_keys)
            xyz_parts.append(s.xyz)
            rgb_parts.append(s.rgb)
            row.update(fused_raw_points=raw_total, fused_voxels=len(keys), new_voxels=len(new))
        stats.append(row)
        if directory is not None:
            cloud = raw_map(s.xyz, s.rgb)
            write_ply(Path(directory) / f"{observation:06}.ply", cloud)
    if not xyz_parts:
        raise ValueError("No fusion frames")
    return np.concatenate(xyz_parts), np.concatenate(rgb_parts), stats


def _growth_figure(path, stats, voxel):
    fused = [r for r in stats if r["split"] == "fusion"]
    x = np.arange(1, len(fused) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    axes[0].plot(x, [r["fused_raw_points"] / 1e6 for r in fused], label="raw points")
    axes[0].plot(x, [r["fused_voxels"] / 1e6 for r in fused], label=f"{voxel * 1000:g} mm voxels")
    axes[0].set(xlabel="fusion frames", ylabel="million points", title="Fused map growth")
    axes[0].legend()
    axes[1].bar(x, [r["new_voxels"] for r in fused], color="#17bebb")
    axes[1].set(xlabel="fusion frame", ylabel="new voxels", title="New voxels per frame")
    for ax in axes:
        ax.grid(alpha=0.25)
    figures._save(fig, path)


def _maps_figure(path, maps, workspace):
    fig, axes = plt.subplots(2, len(maps), figsize=(5 * len(maps), 9), layout="constrained", squeeze=False)
    for column, (name, m) in enumerate(maps.items()):
        for row, view in enumerate(("top", "side")):
            figures._cloud(axes[row, column], m.xyz, m.rgb, view, workspace)
            axes[row, column].set_title(f"{name} · {len(m):,} pts · {view}", fontsize=10)
    figures._save(fig, path)


def run(
    frames_run,
    output,
    workspace,
    mask_rows,
    uniform_voxel=0.005,
    reference_voxel=0.002,
    sweep=(),
    pixel_stride=2,
    splat_px=1,
    min_pixels=50,
    save_frame_clouds=True,
):
    """Run the baseline on one frames run. Returns the per-episode results dict (also saved as results.json)."""
    output = Path(output)
    for sub in ("clouds", "figures"):
        (output / sub).mkdir(parents=True, exist_ok=True)
    frames = FrameRun(frames_run)
    observations = sorted(frames.fusion + frames.held_out)
    xyz, rgb, per_frame = frame_clouds(
        frames,
        observations,
        workspace,
        mask_rows,
        uniform_voxel,
        output / "frame_clouds" if save_frame_clouds else None,
    )
    voxels = sorted({reference_voxel, uniform_voxel, *sweep})
    maps = {map_name(v): uniform_map(xyz, rgb, v, map_name(v)) for v in voxels}
    baseline, reference = map_name(uniform_voxel), map_name(reference_voxel)
    views = [frames.view(o).subsample(pixel_stride) for o in frames.held_out]
    summary, per_view, example = evaluate(maps, views, None, workspace, mask_rows, splat_px, min_pixels)
    ref = maps[reference]
    rows = []
    for v in voxels:
        name = map_name(v)
        m = maps[name]
        s = summary[name]
        rows.append(
            dict(
                map=name,
                voxel_mm=v * 1000,
                role="baseline" if name == baseline else "reference" if name == reference else "sweep",
                points=len(m),
                bytes=m.nbytes,
                compression_vs_raw=len(xyz) / len(m) if len(m) else None,
                heldout_coverage=s["roi_coverage"],
                heldout_mae_mm=s["roi_mae_mm"],
                heldout_median_ae_mm=s["roi_median_ae_mm"],
                heldout_rmse_mm=s["roi_rmse_mm"],
                heldout_within_10mm=s["roi_within_10mm"],
                heldout_far_fraction=s["roi_far_fraction"],
                common_mae_mm=s["common_mae_mm"],
                accepted_views=s["accepted_frames"],
                **{f"reference_to_map_{k}": val for k, val in distance_stats(ref.xyz, m.xyz).items()},
                **{f"map_to_reference_{k}": val for k, val in distance_stats(m.xyz, ref.xyz).items()},
            )
        )
    write_ply(output / "clouds" / f"{baseline}.ply", maps[baseline])
    write_ply(output / "clouds" / f"{reference}.ply", ref)
    save_csv(output / "per_frame.csv", per_frame)
    save_csv(output / "maps.csv", rows)
    save_csv(output / "per_view.csv", per_view)
    _growth_figure(output / "figures" / "growth.png", per_frame, uniform_voxel)
    _maps_figure(output / "figures" / "maps.png", {k: maps[k] for k in (baseline, reference)}, workspace)
    depths = np.concatenate([v.depth[v.valid] for v in views]) if views else np.array([0.2, 1.0])
    figures.comparison(
        output / "figures" / "heldout_reprojection.png",
        {k: maps[k] for k in (baseline, reference)},
        {},
        example,
        workspace,
        tuple(np.percentile(depths, [2, 98])),
    )
    fused = [r for r in per_frame if r["split"] == "fusion"]
    results = dict(
        frames_run=str(frames_run),
        status="completed",
        frames=dict(
            fusion=frames.fusion,
            held_out=frames.held_out,
            observations=len(observations),
            resolution=[per_frame[0]["width"], per_frame[0]["height"]],
            median_valid_fraction=float(np.median([r["valid_fraction"] for r in per_frame])),
            camera_travel_m=max(r["camera_travel_m"] for r in per_frame),
        ),
        raw=dict(
            points=len(xyz),
            bytes=len(xyz) * POINT_BYTES,
            mean_points_per_frame=float(np.mean([r["masked_points"] for r in fused])),
        ),
        baseline=baseline,
        reference=reference,
        maps=rows,
        evaluation=dict(
            views=len(views),
            pixel_stride=pixel_stride,
            splat_px=splat_px,
            min_pixels=min_pixels,
            region="whole masked workspace",
            workspace_m=workspace,
            mask_rows=mask_rows,
        ),
    )
    save_json(output / "results.json", results)
    return results


def baseline_row(results):
    """Flat summary of the uniform baseline vs the dense reference for cohort tables."""
    by_role = {row["role"]: row for row in results["maps"] if row["role"] in ("baseline", "reference")}
    b, r = by_role["baseline"], by_role["reference"]
    return dict(
        fusion_frames=len(results["frames"]["fusion"]),
        held_out_frames=len(results["frames"]["held_out"]),
        camera_travel_m=results["frames"]["camera_travel_m"],
        median_valid_fraction=results["frames"]["median_valid_fraction"],
        raw_points=results["raw"]["points"],
        raw_mib=results["raw"]["bytes"] / 2**20,
        uniform_points=b["points"],
        uniform_mib=b["bytes"] / 2**20,
        reference_points=r["points"],
        reference_mib=r["bytes"] / 2**20,
        uniform_coverage=b["heldout_coverage"],
        uniform_mae_mm=b["heldout_mae_mm"],
        reference_coverage=r["heldout_coverage"],
        reference_mae_mm=r["heldout_mae_mm"],
        uniform_common_mae_mm=b["common_mae_mm"],
        reference_common_mae_mm=r["common_mae_mm"],
        reference_to_uniform_median_mm=b["reference_to_map_median_mm"],
        reference_to_uniform_p95_mm=b["reference_to_map_p95_mm"],
        reference_within_2mm_of_uniform=b["reference_to_map_within_2mm"],
    )
