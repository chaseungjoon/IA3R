"""GraspGenX grasp candidates for segmented object point clouds, on the CPU (no CUDA, no TensorRT).

GraspGenX (NVlabs, CVPR 2026) pins numpy 1.26 and so lives in its own environment under external/GraspGenX
(scripts/setup_graspgenx.sh). Run this file with that environment's Python; the IA3R side only exchanges .npz files:

    external/GraspGenX/.venv/bin/python -I scripts/graspgenx_cpu.py IN.npz OUT.npz [--gripper robotiq_2f_85]

IN.npz   one array per object, ``<name>`` = (N, 3) float points in any metric frame (e.g. the robot base)
OUT.npz  per object: ``<name>/grasps`` (K, 4, 4) gripper base-link poses in the same frame (GraspGenX convention:
         +z approach, +x closing; Robotiq 2F-85 pad centre at z ≈ 0.13–0.14 m), ``<name>/conf`` (K,) discriminator
         confidence in [0, 1], ``<name>/obb`` (K,) bool, True for the analytic top-down OBB branch of GraspMoE
         and ``<name>/seconds``

The released code hard-codes ``.cuda()`` in a few places (model load, input tensors). Every model op is device-
agnostic, and the PTv3 encoder in this release is plain PyTorch (no spconv or flash-attention), so ``.cuda()`` is
made a no-op and everything runs on the CPU; outputs are the same model, only slower (~seconds per object).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

torch.Tensor.cuda = lambda self, *a, **k: self  # noqa: E731 - CPU only (see docstring)
torch.nn.Module.cuda = lambda self, *a, **k: self  # noqa: E731
os.environ.setdefault("GRASPGENX_GPU_OBB", "0")

REPO = Path(os.environ.get("GRASPGENX_REPO", Path(__file__).resolve().parents[1] / "external" / "GraspGenX"))


def load(gripper, num_grasps, obb_yaws, z_offsets_cm):
    from graspgenx import get_checkpoints_version_dir
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    root = get_checkpoints_version_dir()
    cfg = load_model_cfg(str(root / "gen"), str(root / "dis"), None, None)
    return GraspGenXSampler(cfg, gripper, assets_dir=str(REPO / "assets"), diffusion_grasps=num_grasps,
                            obb_grasps=obb_yaws * len(z_offsets_cm))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gripper", default="robotiq_2f_85")
    parser.add_argument("--planner", default="graspmoe", choices=["graspmoe", "diffusion"])
    parser.add_argument("--num-grasps", type=int, default=200, help="diffusion samples per pass")
    parser.add_argument("--topk", type=int, default=100, help="keep this many best grasps per object (-1: all)")
    parser.add_argument("--threshold", type=float, default=-1.0, help="confidence threshold (-1: top-k only)")
    parser.add_argument("--obb-yaws", type=int, default=10)
    parser.add_argument("--z-offsets-cm", default="-8,-6,-4,-2,0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8, help="torch intra-op threads")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    from graspgenx.samplers import run_planner_on_object

    z_offsets = tuple(float(x) for x in args.z_offsets_cm.split(","))
    sampler = load(args.gripper, args.num_grasps, args.obb_yaws, z_offsets)
    out = {}
    with np.load(args.input) as clouds:
        for name in clouds.files:
            points = np.asarray(clouds[name], dtype=np.float32)
            t0 = time.perf_counter()
            with torch.inference_mode():
                grasps, conf, tags, _ = run_planner_on_object(
                    points, sampler, planner=args.planner, grasp_threshold=args.threshold,
                    num_grasps=args.num_grasps, topk_num_grasps=args.topk, moe_num_yaws=args.obb_yaws,
                    moe_z_offsets_cm=z_offsets)
            seconds = time.perf_counter() - t0
            order = np.argsort(-np.asarray(conf))
            out[f"{name}/grasps"] = np.asarray(grasps, dtype=np.float32)[order]
            out[f"{name}/conf"] = np.asarray(conf, dtype=np.float32)[order]
            out[f"{name}/obb"] = np.array([t == "obb" for t in tags], dtype=bool)[order]
            out[f"{name}/seconds"] = np.float32(seconds)
            print(f"{name}: {len(points)} points → {len(grasps)} grasps in {seconds:.1f} s "
                  f"(best {out[f'{name}/conf'][:1]})", file=sys.stderr)
    np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    main()
