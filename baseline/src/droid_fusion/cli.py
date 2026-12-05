"""Public inspect and run commands."""

import argparse
from importlib.metadata import version
from itertools import islice
import json
import logging
from pathlib import Path
import shutil
import sys
from time import perf_counter

import cv2
import numpy as np
import requests
import yaml

from .acquire import BUCKET, PublicStore, parse_uri
from .artifacts import code_identity, create_run, logger_for_run, save_json
from .droid_io import Episode
from .experiment import run_episode
from .svo import inspect_svo, video_info

LOG = logging.getLogger(__name__)
_FAILURES = (ValueError, OSError, KeyError, RuntimeError, cv2.error, requests.RequestException)


def _parser():
    parser = argparse.ArgumentParser(prog="droid-fusion", description="Measured-joint wrist stereo point cloud fusion")
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "run"):
        sub = subs.add_parser(name)
        sub.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
        source = sub.add_mutually_exclusive_group(required=True)
        source.add_argument("--episode-dir", type=Path)
        source.add_argument("--episode-uri")
        source.add_argument("--auto", action="store_true")
        sub.add_argument("--cache", type=Path)
        sub.add_argument("--seed", type=int)
        sub.add_argument("--download-cap-gib", "--download-gib", dest="download_gib", type=float)
        sub.add_argument("--max-candidates", type=int)
        sub.add_argument("--output", type=Path)
    run = subs.choices["run"]
    run.add_argument("--start-frame", type=int)
    run.add_argument("--end-frame", type=int, help="Inclusive observation index")
    run.add_argument("--stride", type=int)
    run.add_argument("--max-frames", type=int)
    run.add_argument("--stereo-backend", choices=["sgbm"])
    run.add_argument("--calibration", type=Path, help="Serial-specific ZED factory .conf for the wrist")
    run.add_argument("--voxel-size", type=float, help="Voxel side in meters")
    run.add_argument("--roi", type=float, nargs=6, metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"))
    run.add_argument("--reference", "--reference-evaluation", action=argparse.BooleanOptionalAction, default=None)
    run.add_argument("--reference-role", choices=["ext1", "ext2"])
    run.add_argument("--device", choices=["cpu"])
    return parser


def _settings(args):
    with args.config.open() as stream:
        config = yaml.safe_load(stream)
    args = vars(args)
    config["overrides"] = {key: args[key] for key in ("start_frame", "end_frame", "stride", "roi", "calibration")
                           if args.get(key) is not None}
    for key in ("cache", "seed", "download_gib", "max_candidates", "output", "max_frames", "stereo_backend",
                "voxel_size", "reference", "reference_role", "device"):
        if args.get(key) is not None:
            config[key] = args[key]
    for key in ("cache", "output"):
        config[key] = str(Path(config[key]).expanduser())
    if not np.isfinite(config["download_gib"]) or not 0 <= config["download_gib"] <= 5:
        raise ValueError("Download budget must be within 0–5 GiB")
    if not 1 <= config["max_candidates"] <= 5 or not 1 <= config["max_probes"] <= 50:
        raise ValueError("Discovery limits are at most five candidates and 50 list probes")
    if (config["min_frames"] < 1 or config["max_frames"] < 1 or config["pixel_stride"] < 1
        or config["threads"] < 1 or config["max_points"] < 1 or config["splat_px"] < 0
        or config["max_receive_skew_ms"] < 0 or config["min_overlap_pixels"] < 1):
        raise ValueError("Invalid frame, thread, evaluation, synchronization or point limit")
    roi = np.asarray(config["overrides"].get("roi", config["roi"])).reshape(2, 3)
    if not np.isfinite(roi).all() or np.any(roi[0] >= roi[1]):
        raise ValueError("ROI must provide finite min bounds below max bounds along all three axes")
    if config["device"] != "cpu" or config["stereo_backend"] != "sgbm":
        raise ValueError("Available baseline is --device cpu --stereo-backend sgbm")
    return config


def _sources(args, store, config):
    if args.episode_dir is not None:
        yield Path(args.episode_dir).expanduser(), None, None
        return
    if args.auto:
        local = Path(config["cache"]) / "local"
        candidates = (folder for folder in sorted(local.iterdir())
                      if folder.is_dir() and any(folder.glob("metadata_*.json"))) if local.is_dir() else ()
        remaining = config["max_candidates"]
        for folder in islice(candidates, remaining):
            remaining -= 1
            yield folder, None, None
        if not remaining:
            return
        prefixes = store.candidates(config["seed"], remaining, config.get("preferred_episode_uri"))
    else:
        prefixes = [parse_uri(args.episode_uri)]
    for prefix in prefixes:
        uri = f"gs://{BUCKET}/{prefix.rstrip('/')}"
        try:
            folder, index = store.episode_metadata(prefix)
        except _FAILURES as ex:
            if not args.auto:
                raise
            LOG.warning("Metadata candidate failed: %s: %s", uri, ex)
            continue
        yield folder, index, uri


def _inspect(folder, index, uri):
    ep = Episode(folder)
    ep.schema["episode_uri"] = uri
    ep.schema["videos"] = {}
    for role, camera in ep.cameras.items():
        available = {"serial": camera.serial}
        for path in (ep.stereo_path(camera), ep.mono_path(camera), ep.svo_path(camera)):
            if path.is_file():
                if path.suffix == ".svo":
                    info = inspect_svo(path, camera.serial)
                    available[path.name] = dict(path=str(path), count=len(info.packets), size=[info.width, info.height],
                                                timestamp_matches=int(np.isin(camera.received_ms, info.timestamp_ms).sum()))
                else:
                    available[path.name] = video_info(path)
            elif index is not None and (obj := index.get(path.relative_to(ep.directory).as_posix())):
                available[path.name] = dict(size_bytes=obj.size, uri=f"gs://{BUCKET}/{obj.name}")
        ep.schema["videos"][role] = available
    return ep.schema


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        config = _settings(args)
        cv2.setNumThreads(config["threads"])
        cv2.setRNGSeed(config["seed"] % (2**31 - 1))
        store = PublicStore(config["cache"], int(config["download_gib"] * 1024**3), config["max_probes"])
        if args.command == "inspect":
            sources = _sources(args, store, config)
            try:
                schema = _inspect(*next(sources))
            except StopIteration as ex:
                raise ValueError("No usable DROID metadata candidate found") from ex
            if args.output:
                save_json(args.output, schema)
            else:
                print(json.dumps(schema, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value), indent=2))
            return 0
        errors = []
        last_output = None
        started = perf_counter()
        resources = {"free_disk_bytes": shutil.disk_usage(".").free}
        memory = Path("/proc/meminfo")
        if memory.is_file():
            resources["available_ram_bytes"] = next(
                int(line.split()[1]) * 1024 for line in memory.read_text().splitlines() if line.startswith("MemAvailable:"))
        for number, (folder, index, uri) in enumerate(_sources(args, store, config), 1):
            output = create_run(config["output"])
            last_output = output
            handler = logger_for_run(output / "logs" / "run.log")
            t = perf_counter()
            times = {"discovery_and_metadata_s": t-started, "device": "cpu"}
            metrics, meta = None, None
            try:
                meta, metrics = run_episode(folder, index, store, config, output, times)
            except _FAILURES as ex:
                errors.append(dict(uri=uri, directory=str(folder), reason=str(ex), run=str(output)))
                LOG.exception("Episode candidate failed")
                save_json(output / "failure.json", errors[-1])
            finally:
                times["total_s"] = perf_counter()-started
                save_json(output / "runtime.json", times)
                save_json(output / "run_manifest.json",
                          dict(command=["droid-fusion", *(sys.argv[1:] if argv is None else argv)], config=config,
                               resolved_output=output, episode_uuid=meta["uuid"] if meta else None,
                               episode_uri=uri, episode_directory=folder.resolve(), versions=code_identity(),
                               packages={name: version(name) for name in ("numpy", "scipy", "h5py",
                                                                           "opencv-python-headless", "matplotlib")},
                               files=list(store.files.values()), download=dict(max_bytes=store.limit,
                                   transferred_bytes=store.transferred, gcs_list_probes=store.probes),
                               initial_resources=resources,
                               candidate_failures=errors, device="cpu"))
                logging.getLogger().removeHandler(handler)
                handler.close()
            if metrics is not None:
                print(f"{metrics['status']}: {metrics['episode_uuid']} → {output}")
                return 0 if metrics["status"] == "completed" else 2
            if not args.auto:
                break
            print(f"Candidate {number}: {errors[-1]['reason']}", file=sys.stderr)
        if last_output:
            raise ValueError(f"No candidate passed. Last failure: {errors[-1]['reason']}. See {last_output / 'logs/run.log'}")
        raise ValueError("No DROID episode could be located. Check GCS access or use --episode-dir.")
    except _FAILURES as ex:
        print(f"droid-fusion: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
