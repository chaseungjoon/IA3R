"""``ia3r`` command line: roi-preview, memory, reproduce and compare."""

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config as cfg

COMMANDS = {
    "roi-preview": "Fused cloud, TCP path and candidate ROIs for choosing the manual box",
    "memory": "Native-resolution storage and peak RSS per condition (PLAN.md §3)",
    "reproduce": "Rebuild the 11/30 uniform 5 mm map and re-evaluate the whole workspace",
    "compare": "A uniform / B manual / C path / D shifted-path maps at a matched budget (PLAN.md §5)",
}


def _parser():
    parser = argparse.ArgumentParser(prog="ia3r", description="Interaction-Adaptive 3D Representation experiments")
    subs = parser.add_subparsers(dest="command", required=True)
    for name, text in COMMANDS.items():
        sub = subs.add_parser(name, help=text, description=text)
        sub.add_argument("--config", type=Path, default=Path("configs/clvr.yaml"))
        sub.add_argument("--frames-run", type=Path, help="Baseline run directory with frames/ and camera_poses.npz")
        sub.add_argument("--output", type=Path, help="Output root; each command writes <output>/<command>[_NN]")
        sub.add_argument(
            "--manual-box",
            type=float,
            nargs=6,
            metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
            help="Override roi.manual_box_m (meters, robot base frame)",
        )
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    command = ["ia3r", *(sys.argv[1:] if argv is None else argv)]
    try:
        config = cfg.load(args.config, args.frames_run, args.output, args.manual_box)
        from . import experiment, memory

        handlers = {
            "roi-preview": experiment.roi_preview,
            "memory": memory.run_all,
            "reproduce": experiment.reproduce,
            "compare": experiment.compare,
        }
        output, result = handlers[args.command](config, command)
    except (ValueError, OSError, KeyError) as ex:
        print(f"ia3r {args.command}: {ex}", file=sys.stderr)
        return 1
    if args.command == "reproduce":
        print(json.dumps(result, indent=2, default=str))
    print(f"{args.command}: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
