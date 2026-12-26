"""Run the calibrated depth, FK fusion and evaluation pipeline."""

from dataclasses import dataclass
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import cv2
import matplotlib
import numpy as np

from . import visualize
from .acquire import digest
from .artifacts import save_csv, save_json
from .calibration import calibrate_camera
from .depth import OpenCVStereo
from .droid_io import Episode
from .evaluate import depth_agreement, held_out_split, point_agreement, summarize_errors, visible_gate, zbuffer
from .fk import BASE, JOINTS, TIP, forward
from .fusion import VoxelMap, write_ply
from .geometry import apply, in_bounds, pose6, pose_error, unproject, validate_transform
from .svo import decode_frames, extract_hevc, inspect_svo
from .sync import image_mapping

LOG = logging.getLogger(__name__)


@dataclass
class Imaging:
    backend: OpenCVStereo
    video: Path
    mapping: dict
    key: str
    image_count: int
    calibration_last_obs: int


@dataclass
class Frame:
    observation: int
    rgb: np.ndarray
    depth: np.ndarray
    valid: np.ndarray
    roi_mask: np.ndarray
    observed: np.ndarray
    k: np.ndarray
    pose: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    recorded_pose: np.ndarray | None
    unfiltered_points: np.ndarray
    unfiltered_colors: np.ndarray

    @property
    def view(self):
        return self.observed, self.pose, self.k


def _input_key(paths, settings):
    h = sha256(json.dumps(settings, sort_keys=True).encode())
    for path in paths:
        h.update(digest(path).encode())
    return h.hexdigest()


def prepare_imaging(episode, camera, factory, settings):
    svo = episode.svo_path(camera)
    stereo = episode.stereo_path(camera)
    mono = episode.mono_path(camera)
    if not svo.is_file() or not (stereo.is_file() or mono.is_file()):
        raise ValueError(f"Camera {camera.serial} needs timestamped SVO and at least one matching MP4 "
                         "to verify native image timing and stereo calibration")
    index = inspect_svo(svo, camera.serial)
    mapping = image_mapping(camera.received_ms, index.timestamp_ms)
    if len(mapping) < .95 * len(camera.received_ms):
        raise ValueError(f"Only {len(mapping)}/{len(camera.received_ms)} SVO timestamps match native observations")
    published = stereo if stereo.is_file() else mono
    key = _input_key((svo, published, factory, episode.h5_path, Path(__file__), Path(__file__).with_name("depth.py"),
                      Path(__file__).with_name("calibration.py"), Path(__file__).with_name("svo.py")),
                     {"uuid": episode.metadata["uuid"], "serial": camera.serial, "settings": settings["stereo"],
                      "backend": settings["stereo_backend"]})
    cache = Path(settings["cache"]) / "derived" / key
    raw = extract_hevc(svo, index, cache / "stream.hevc")
    calibration = calibrate_camera(factory, raw, published, (index.width, index.height), len(index.packets),
                                   rectified=stereo.is_file())
    last_cal = max(calibration.metadata["validation_video_indices"])
    last_obs = max(obs for obs, image in mapping.items() if image <= last_cal)
    return Imaging(OpenCVStereo(calibration, settings["stereo"]),
                   published if calibration.maps is None else raw, mapping, key, len(index.packets), last_obs)


def _poses(episode, wrist, settings):
    fk = forward(episode.q)
    ee = pose6(episode.cartesian)
    recorded = pose6(wrist.recorded) if wrist.recorded is not None else None
    if wrist.mount is None:
        raise ValueError("Recorded wrist mount offset is missing. Supply an episode with native left_gripper_offset.")
    mount = pose6(wrist.mount)
    if mount.shape != (len(episode.q), 4, 4) or not np.allclose(mount, mount[0], atol=1e-7, rtol=0):
        raise ValueError("Wrist mount must be constant across observations")
    composed = validate_transform(ee @ mount[0])
    camera = validate_transform(fk @ mount[0])
    diagnostics = {"fk_ee": pose_error(fk, ee)}
    if recorded is not None:
        diagnostics.update(fk_camera=pose_error(camera, recorded), recorded_composition=pose_error(composed, recorded))
    rows = []
    for i in range(len(fk)):
        row = {"frame": i}
        for name, (m, deg) in diagnostics.items():
            row.update({name + "_mm": m[i] * 1000, name + "_deg": deg[i]})
        rows.append(row)
    stats = {}
    for name, (m, deg) in diagnostics.items():
        stats[name] = {"median_mm": float(np.median(m) * 1000), "max_mm": float(np.max(m) * 1000),
                       "median_deg": float(np.median(deg)), "max_deg": float(np.max(deg))}
    return camera, recorded, mount[0], rows, stats


def _window(episode, imaging, settings, camera):
    reviewed = settings["reviewed_windows"].get(episode.metadata["uuid"], {})
    override = settings["overrides"]
    start = override.get("start_frame", reviewed.get("start", imaging.calibration_last_obs + 1))
    stride = override.get("stride", reviewed.get("stride", settings["stride"]))
    roi = override.get("roi", reviewed.get("roi", settings["roi"]))
    end = override.get("end_frame", reviewed.get("end"))
    method = reviewed.get("notes") if reviewed else "Heuristic before first gripper change. Review the contact sheet for static scene."
    if end is None:
        changes = np.flatnonzero(abs(episode.gripper - episode.gripper[0]) > .025)
        end = min(len(episode.q) - 1, int(changes[0]) - 4) if len(changes) else len(episode.q)-1
    if start <= imaging.calibration_last_obs or end >= len(episode.q) or end < start or stride < 1:
        raise ValueError(f"Invalid frame window {start}..{end} stride {stride}. Start after calibration "
                         f"observation {imaging.calibration_last_obs} and use end <= {len(episode.q)-1}")
    indices = list(range(start, end + 1, stride))
    if len(indices) > settings["max_frames"]:
        indices = [indices[i] for i in np.linspace(0, len(indices)-1, settings["max_frames"], dtype=int)]
    rows = []
    for i in indices:
        receive = int(camera.received_ms[i])
        est = int(camera.estimated_ms[i]) if camera.estimated_ms is not None else None
        host = float(episode.robot_host_ms[i])
        image_index = imaging.mapping.get(i)
        skew = receive - host
        status = "synchronized"
        if image_index is None:
            status = "no_exact_svo_timestamp"
        elif abs(skew) > settings["max_receive_skew_ms"]:
            status = "received_to_robot_host_read_skew"
        rows.append(dict(observation=i, image_index=image_index, image_received_ms=receive,
                         estimated_capture_ms=est, robot_host_read_midpoint_ms=host,
                         state_index_left=i, state_index_right=i, robot_clock_ms=float(episode.robot_ms[i]),
                         receive_minus_host_ms=skew, estimated_capture_minus_host_ms=est-host if est is not None else None,
                         status=status, split=None))
    return rows, roi, method


def _depths(imaging, observations, camera, settings):
    cache = Path(settings["cache"]) / "derived" / imaging.key / "depth"
    cache.mkdir(parents=True, exist_ok=True)
    mapped = {imaging.mapping[i]: i for i in observations}
    missing = {index for index in mapped if not (cache / f"{index:06}.npz").is_file()}
    if missing:
        width, height = imaging.backend.cal.native_size
        for index, bgr in decode_frames(imaging.video, missing, (2*width, height)):
            frame = imaging.backend.frame(bgr, camera.received_ms[mapped[index]])
            target = cache / f"{index:06}.npz"
            pending = target.with_name(f".{target.stem}.{os.getpid()}.npz")
            np.savez_compressed(pending, rgb=frame.rgb, depth_m=frame.depth_m, K=frame.k,
                                validity=frame.valid_mask, timestamp_ms=frame.timestamp_ms)
            pending.replace(target)
    for index, i in sorted(mapped.items(), key=lambda pair: pair[1]):
        with np.load(cache / f"{index:06}.npz") as frame:
            yield i, frame["rgb"], frame["depth_m"], frame["validity"], frame["K"]


def _frame(i, rgb, depth, valid, k, pose, recorded, roi, settings, mask_rows):
    if mask_rows is None:
        row_mask = np.ones(depth.shape[0], dtype=bool)
    else:
        v = (np.arange(depth.shape[0]) + .5) / depth.shape[0]
        row_mask = (v >= mask_rows[0]) & (v < mask_rows[1])
    points, (v, u) = unproject(depth, k, valid)
    colors = rgb[v, u]
    keep = row_mask[v] & in_bounds(apply(pose, points), roi)
    roi_mask = np.zeros(depth.shape, bool)
    roi_mask[v[keep], u[keep]] = True
    stride = settings["pixel_stride"]
    sampled = (v % stride == 0) & (u % stride == 0)
    return Frame(i, rgb, depth, valid, roi_mask, np.where(roi_mask, depth, np.nan), k, pose,
                 points[keep & sampled], colors[keep & sampled], recorded, points[sampled], colors[sampled])


def _fuse(frames, roi, settings, output):
    methods = ["single", "no_motion", "fk"]
    if frames[0].recorded_pose is not None:
        methods.append("recorded_pose")
    maps = {method: VoxelMap(settings["voxel_size"]) for method in methods}
    stats, snapshots = [], {}
    frame_colors = matplotlib.colormaps["turbo"](np.linspace(.08, .94, len(frames)))[:, :3] * 255
    for count, (frame, color) in enumerate(zip(frames, frame_colors, strict=True), 1):
        poses = {"single": frame.pose, "no_motion": frames[0].pose,
                 "fk": frame.pose, "recorded_pose": frame.recorded_pose}
        for method in methods:
            if method == "single" and count > 1:
                continue
            world = apply(poses[method], frame.points)
            # Common per-pixel mask above, then the same base AABB for all maps.
            keep = in_bounds(world, roi)
            maps[method].add(world[keep], frame.colors[keep], color)
            stats.append({"method": method, "frame": frame.observation, "fusion_frames": count,
                          "input_points": len(world), "retained_points": int(keep.sum()),
                          "occupied_voxels": len(maps[method])})
        if count in {1, 5, 10, 20, len(frames)}:
            cloud = maps["fk"].cloud(settings["max_points"])
            snapshots["1 frame" if count == 1 else f"{count} frames"] = cloud
            write_ply(output / "clouds" / f"fk_{count:03}.ply", cloud)
    clouds = {method: m.cloud(settings["max_points"]) for method, m in maps.items()}
    if any(not len(cloud.xyz) for cloud in clouds.values()):
        raise ValueError("A fusion condition has no points. Inspect the common ROI and frame filtering.")
    for method, cloud in clouds.items():
        write_ply(output / "clouds" / f"{method}.ply", cloud)
    write_ply(output / "clouds" / "fk_frame_colors.ply", clouds["fk"], frame_colors=True)
    raw = VoxelMap(settings["voxel_size"])
    first = frames[0]
    raw.add(apply(first.pose, first.unfiltered_points), first.unfiltered_colors, [128, 128, 128])
    write_ply(output / "clouds" / "first_before_roi.ply", raw.cloud(settings["max_points"]))
    return clouds, snapshots, stats


def _held_out(clouds, queries, settings):
    aggregate, rows = {}, []
    for method, cloud in clouds.items():
        values, by_frame = [], []
        for query in queries:
            pred = zbuffer(cloud.xyz, query.pose, query.k, query.depth.shape, settings["splat_px"])
            row, error = depth_agreement(query.observed, pred, settings["min_overlap_pixels"])
            by_frame.append(dict(method=method, frame=query.observation, **row))
            if len(error):
                values.append(error)
        overlap = sum(r["overlap_pixels"] for r in by_frame)
        observed = sum(r["observed_pixels"] for r in by_frame)
        pool = np.concatenate(values) if values else np.empty(0)
        aggregate[method] = dict(points=len(cloud.xyz), observed_pixels=observed, overlap_pixels=overlap,
                                 overlap_fraction=overlap/observed if observed else None,
                                 accepted_frames=len(values), error_pixels=len(pool), **summarize_errors(pool))
        rows.extend(by_frame)
    return aggregate, rows


def _pairwise(fusion, settings):
    rows = []
    for a, b in zip(fusion, fusion[1:]):
        xa, xb = apply(a.pose, a.points), apply(b.pose, b.points)
        tol = settings["visibility_tolerance_m"]
        ka, kb = visible_gate(xa, b.view, tol), visible_gate(xb, a.view, tol)
        stats = point_agreement(xa[ka], xb[kb], settings["min_pair_points"])
        rows.append(dict(frame_a=a.observation, frame_b=b.observation, total_a=len(xa), total_b=len(xb), **stats))
    return rows


def _reference(store, episode, object_index, fusion, clouds, roi, settings, output):
    if not settings["reference"]:
        return {"status": "not_available", "reason": "reference evaluation disabled", "metrics": None}
    role = settings["reference_role"]
    details = dict(role=role)
    try:
        camera = episode.cameras[role]
        details["serial"] = camera.serial
        if camera.recorded is None:
            raise ValueError("Missing exterior recorded optical poses")
        pose = pose6(camera.recorded)
        if not np.allclose(pose, pose[0], atol=1e-7, rtol=0):
            raise ValueError("Exterior camera transform is not constant")
        cal_file = store.camera_inputs(episode, camera, object_index, None)
        imaging = prepare_imaging(episode, camera, cal_file, settings)
        first, last = fusion[0].observation, fusion[-1].observation
        options = [f.observation for f in fusion if f.observation in imaging.mapping
                   and f.observation > imaging.calibration_last_obs
                   and abs(camera.received_ms[f.observation] - episode.cameras["wrist"].received_ms[f.observation])
                       <= settings["max_receive_skew_ms"]]
        if not options:
            raise ValueError(f"No synchronized exterior frame in verified wrist window {first}..{last}")
        # Earliest progressing wrist view limits the exterior view of the
        # moving gripper near the object. The same base ROI gates both rigs.
        i = options[min(2, len(options)-1)]
        corrected = validate_transform(pose[i] @ imaging.backend.cal.t_recorded_optical)
        frame = _frame(*next(_depths(imaging, [i], camera, settings)), corrected, None, roi, settings, None)
        details.update(observation=i, video_index=imaging.mapping[i],
                       receive_skew_ms=int(camera.received_ms[i]-episode.cameras["wrist"].received_ms[i]),
                       T_B_ext_optical=corrected, calibration=imaging.backend.cal.metadata,
                       stereo=imaging.backend.details(), valid_fraction=float(frame.valid.mean()))
        points = apply(frame.pose, frame.points)
        voxel = VoxelMap(settings["voxel_size"])
        voxel.add(points, frame.colors, [128]*3)
        reference = voxel.cloud(settings["max_points"])
        details["full_points"] = len(reference.xyz)
        visualize.rgb_depth(output / "figures" / "reference_rgb_depth.png", [frame], *settings["preview_depth_m"])
        if len(reference.xyz) < settings["min_pair_points"]:
            raise ValueError("Exterior stereo has too few valid ROI points")
        write_ply(output / "clouds" / "reference.ply", reference)
        tol = settings["visibility_tolerance_m"]
        common = np.logical_or.reduce([visible_gate(reference.xyz, f.view, tol) for f in fusion])
        voxel = VoxelMap(settings["voxel_size"])
        voxel.add(reference.xyz[common], reference.rgb[common], [128]*3)
        # Existing centroids are unique in this same voxel grid.
        overlap = voxel.cloud(settings["max_points"])
        details["common_points"] = len(overlap.xyz)
        if len(overlap.xyz) < settings["min_pair_points"]:
            raise ValueError(f"Only {len(overlap.xyz)} exterior voxels were jointly observed")
        write_ply(output / "clouds" / "reference_overlap.ply", overlap)
        results = {}
        for method, cloud in clouds.items():
            keep = visible_gate(cloud.xyz, frame.view, tol)
            results[method] = dict(wrist_total_points=len(cloud.xyz),
                                   reference_total_points=len(reference.xyz),
                                   wrist_visibility_fraction=float(np.mean(keep)),
                                   reference_visibility_fraction=float(np.mean(common)),
                                   **point_agreement(cloud.xyz[keep], overlap.xyz, settings["min_pair_points"]))
        return dict(status="available", kind="exterior stereo pseudo-reference",
                    visibility_tolerance_m=tol, metrics=results, **details)
    except (ValueError, OSError, KeyError, cv2.error) as ex:
        LOG.warning("Exterior pseudo-reference unavailable: %s", ex)
        return {"status": "not_available", "reason": str(ex), "metrics": None, **details}


def run_episode(directory, object_index, store, settings, output, times):
    t = perf_counter()
    episode = Episode(directory)
    wrist = episode.cameras["wrist"]
    for path in (episode.metadata_path, episode.h5_path):
        store.record(path)
    save_json(output / "schema.json", episode.schema)
    camera_pose, recorded, mount, diagnostics, errors = _poses(episode, wrist, settings)
    save_csv(output / "pose_diagnostics.csv", diagnostics)
    save_json(output / "pose_diagnostics.json", errors)
    for name, values in errors.items():
        max_mm = min(.1, settings["pose_warning_mm"]) if name == "recorded_composition" else settings["pose_warning_mm"]
        max_deg = min(.1, settings["pose_warning_deg"]) if name == "recorded_composition" else settings["pose_warning_deg"]
        if values["median_mm"] > max_mm or values["median_deg"] > max_deg:
            raise ValueError(f"Pose check failed for {name}: {values}. Check the tip or hand-eye calibration.")
    times["fk_and_schema_s"] = perf_counter() - t
    LOG.info("Verified %s FK and hand-eye composition for %s", TIP, episode.metadata["uuid"])
    t = perf_counter()
    calfile = store.camera_inputs(episode, wrist, object_index, settings["overrides"].get("calibration"))
    times["camera_input_io_s"] = perf_counter() - t
    t = perf_counter()
    imaging = prepare_imaging(episode, wrist, calfile, settings)
    cal = imaging.backend.cal
    camera_pose = validate_transform(camera_pose @ cal.t_recorded_optical)
    if recorded is not None:
        recorded = validate_transform(recorded @ cal.t_recorded_optical)
    rows, roi, scene = _window(episode, imaging, settings, wrist)
    save_json(output / "calibration.json",
              dict(camera_serial=wrist.serial, base=BASE, tip=TIP, measured_joint_order=JOINTS,
                   convention="T_A_B maps from B into A, OpenCV optical x right y down z forward, axial Z meters",
                   T_E_recorded_left=mount, T_recorded_left_backend_left=cal.t_recorded_optical,
                   T_E_C=mount @ cal.t_recorded_optical, stereo=imaging.backend.details(),
                   K_left_native=cal.k_left, K_right_native=cal.k_right, baseline_m=cal.baseline_m,
                   geometry=cal.metadata, roi_m=roi, mask_rows=settings["mask_rows"], scene_selection=scene))
    times["stereo_verification_s"] = perf_counter() - t
    np.savez_compressed(output / "camera_poses.npz", T_B_C_fk=camera_pose,
                        T_B_C_recorded=recorded if recorded is not None else np.empty((0,4,4)),
                        T_B_E_fk=forward(episode.q), T_B_E_recorded=pose6(episode.cartesian),
                        observation_indices=np.arange(len(episode.q)))
    save_csv(output / "frame_selection.csv", rows)
    t = perf_counter()
    synchronized = [v["observation"] for v in rows if v["status"] == "synchronized"]
    frames = {}
    if not synchronized:
        raise ValueError("No requested observations passed camera timestamp and host read skew checks")
    for i, rgb, depth, valid, k in _depths(imaging, synchronized, wrist, settings):
        frames[i] = _frame(i, rgb, depth, valid, k, camera_pose[i], recorded[i] if recorded is not None else None,
                           roi, settings, settings["mask_rows"])
        frame = frames[i]
        np.savez_compressed(output / "frames" / f"{i:06}.npz", rgb=rgb, depth_m=depth, K=k, valid=valid,
                            roi_mask=frame.roi_mask, timestamp_ms=wrist.received_ms[i])
    for row in rows:
        i = row["observation"]
        if i in frames:
            frame = frames[i]
            row.update(valid_fraction=float(frame.valid.mean()), roi_pixels=int(frame.roi_mask.sum()),
                       retained_points=len(frame.points))
            if len(frame.points) < settings["min_pair_points"]:
                row["status"] = "insufficient_static_roi_points"
    usable = [r["observation"] for r in rows if r["status"] == "synchronized"]
    fusion_idx, query_idx = held_out_split(usable, settings["holdout_every"])
    for row in rows:
        i = row["observation"]
        row["split"] = "fusion" if i in fusion_idx else "held_out" if i in query_idx else None
    save_csv(output / "frame_selection.csv", rows)
    times["depth_and_frame_io_s"] = perf_counter() - t
    if frames:
        visualize.rgb_depth(output / "figures" / "rgb_depth.png", list(frames.values()), *settings["preview_depth_m"])
    if not query_idx:
        reason = f"Only {len(usable)} usable synchronized observations and no hold-out query"
        metrics = dict(status="partial", episode_uuid=episode.metadata["uuid"], real_data=True, reason=reason,
                       wrist_frames=dict(requested=len(rows), usable=len(usable), fusion=fusion_idx, held_out=[]),
                       held_out_depth=None, exterior_reference=dict(status="not_available", reason=reason, metrics=None))
        save_json(output / "metrics.json", metrics)
        LOG.warning("%s. See frame_selection.csv and RGB-D previews.", reason)
        return episode.metadata, metrics
    LOG.info("%s accepted observations, %s for fusion, %s held out", len(usable), len(fusion_idx), len(query_idx))
    t = perf_counter()
    fusion = [frames[i] for i in fusion_idx]
    queries = [frames[i] for i in query_idx]
    clouds, snapshots, coverage = _fuse(fusion, roi, settings, output)
    times["fusion_and_ply_s"] = perf_counter() - t
    t = perf_counter()
    aggregate, per_frame = _held_out(clouds, queries, settings)
    pairs = _pairwise(fusion, settings)
    times["wrist_evaluation_s"] = perf_counter() - t
    t = perf_counter()
    reference = _reference(store, episode, object_index, fusion, clouds, roi, settings, output)
    times["exterior_reference_s"] = perf_counter() - t
    distances, angles = pose_error(np.broadcast_to(camera_pose[usable[0]], (len(usable),4,4)), camera_pose[usable])
    motion = dict(max_from_first_translation_m=float(distances.max()), max_from_first_rotation_deg=float(angles.max()))
    motion["meets_target"] = motion["max_from_first_translation_m"] > .05 or motion["max_from_first_rotation_deg"] > 10
    captures = np.asarray([wrist.received_ms[i] for i in usable])
    accepted_skew = np.abs([r["receive_minus_host_ms"] for r in rows if r["split"]])
    valid_fractions = [frames[i].valid.mean() for i in usable]
    qualified = (len(usable) >= settings["min_frames"] and motion["meets_target"]
                 and aggregate["fk"]["accepted_frames"] > 0)
    pair_distances = [row["chamfer_unsquared_mm"] for row in pairs if row["accepted"]]
    metrics = dict(status="completed" if qualified else "partial", episode_uuid=episode.metadata["uuid"],
                   real_data=True, units={"depth_errors": "mm", "point_distances": "mm", "ratios": "fraction"},
                   wrist_frames=dict(requested=len(rows), usable=len(usable), dropped=len(rows)-len(usable),
                                     fusion=fusion_idx, held_out=query_idx,
                                     median_spacing_s=float(np.median(np.diff(captures))/1000),
                                     median_valid_fraction=float(np.median(valid_fractions)),
                                     median_invalid_fraction=float(1-np.median(valid_fractions))),
                   synchronization=dict(method="exact SVO image-received timestamp to HDF5 observation, paired measured robot state",
                                        clock="camera and robot read on capture host in epoch ms. Robot-origin timestamp saved separately.",
                                        received_minus_host_abs_median_ms=float(np.median(accepted_skew)),
                                        received_minus_host_abs_max_ms=float(np.max(accepted_skew)),
                                        estimated_capture_minus_host_median_ms=float(np.median(
                                            [r["estimated_capture_minus_host_ms"] for r in rows
                                             if r["split"] and r["estimated_capture_minus_host_ms"] is not None]))
                                            if wrist.estimated_ms is not None else None,
                                        synchronized_recording_frames=len(imaging.mapping), svo_frames=imaging.image_count,
                                        observation_count=len(episode.q)),
                   motion=motion, roi_m=roi, pose=errors, held_out_depth=aggregate, exterior_reference=reference,
                   nearest_neighbor_rule=f"consecutive fusion observations, mutually observed ROI depth gate ±{settings['visibility_tolerance_m']} m",
                   pairwise_accepted=len(pair_distances),
                   pairwise_median_chamfer_mm=float(np.median(pair_distances)) if pair_distances else None,
                   evaluation=dict(evaluation_pose="measured-joint FK with recorded hand-eye", splat_radius_px=settings["splat_px"],
                                   minimum_valid_overlap_px=settings["min_overlap_pixels"],
                                   holdout_every=settings["holdout_every"], voxel_size_m=settings["voxel_size"]))
    save_json(output / "metrics.json", metrics)
    save_csv(output / "metrics.csv", [dict(method=method, episode_uuid=episode.metadata["uuid"], **metrics)
                                      for method, metrics in aggregate.items()])
    save_csv(output / "per_frame_metrics.csv", per_frame)
    save_csv(output / "pairwise_metrics.csv", pairs)
    save_csv(output / "coverage.csv", coverage)
    if reference["metrics"] is not None:
        save_csv(output / "reference_metrics.csv", [dict(method=method, **row) for method, row in reference["metrics"].items()])
    t = perf_counter()
    image_index = imaging.mapping[usable[0]]
    _, pair = next(decode_frames(imaging.video, {image_index}))
    visualize.stereo_preview(output / "figures" / "stereo_pair.png", pair, cal, usable[0])
    visualize.trajectory(output / "figures" / "pose_trajectory.png", [frames[i] for i in usable], diagnostics)
    visualize.cloud_panels(output / "figures" / "fusion_comparison.png", clouds, roi, title="Held-out evaluation maps")
    visualize.cloud_panels(output / "figures" / "progressive_fusion.png", snapshots, roi, title="Measured-joint FK fusion")
    visualize.cloud_panels(output / "figures" / "fusion_frame_colors.png", {k: clouds[k] for k in ("no_motion", "fk")},
                           roi, frame_colors=True, title="Wrist fusion colored by contributing observation")
    visualize.evaluation(output / "figures" / "evaluation.png", per_frame, coverage)
    times["figures_s"] = perf_counter() - t
    # ru_maxrss is in bytes on macOS and in KiB on Linux
    times["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    times["opencv_threads"] = cv2.getNumThreads()
    times["resolution_px"] = settings["stereo"]["size"]
    return episode.metadata, metrics
