"""GraspGenX grasp candidates for segmented object point clouds, on CUDA, Apple MPS or the CPU (no TensorRT).

GraspGenX (NVlabs, CVPR 2026) pins numpy 1.26 and so lives in its own environment under external/GraspGenX
(scripts/setup_graspgenx.sh). Run this file with that environment's Python; the IA3R side only exchanges .npz bytes
(the .npy format reads the same under numpy 1 and 2, pickles do not):

    external/GraspGenX/.venv/bin/python -I scripts/graspgenx_infer.py IN.npz OUT.npz [--device cuda|mps]
    external/GraspGenX/.venv/bin/python -I scripts/graspgenx_infer.py --serve 47001 --device cuda

IN.npz   one array per object, ``<name>`` = (N, 3) float points in any metric frame (e.g. the robot base); in server
         mode also optional scalars ``_num_grasps``, ``_topk``, ``_seed``
OUT.npz  per object: ``<name>/grasps`` (K, 4, 4) gripper base-link poses in the same frame (GraspGenX convention:
         +z approach, +x closing; Robotiq 2F-85 pad centre at z ≈ 0.13–0.14 m), ``<name>/conf`` (K,) discriminator
         confidence in [0, 1], ``<name>/obb`` (K,) bool, True for the analytic top-down OBB branch of GraspMoE
         and ``<name>/seconds``

``--serve PORT`` loads the model once and answers requests on localhost (multiprocessing.connection, authkey from
the environment variable IA3R_GRASPGENX_KEY), one at a time; ia3r.graspgenx.Client talks to it, so many simulation
workers share one model on the GPU.

On the CPU and MPS, the released code's hard-coded ``.cuda()`` calls (model load, input tensors) are redirected: every
model op is device-agnostic and the PTv3 encoder in this release is plain PyTorch (no spconv or flash-attention).
"""

import argparse
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("GRASPGENX_REPO", Path(__file__).resolve().parents[1] / "external" / "GraspGenX"))


def load(gripper, num_grasps, obb_yaws, z_offsets_cm):
    from graspgenx import get_checkpoints_version_dir
    from graspgenx.grasp_server import GraspGenXSampler
    from graspgenx.utils.checkpoint_io import load_model_cfg

    root = get_checkpoints_version_dir()
    cfg = load_model_cfg(str(root / "gen"), str(root / "dis"), None, None)
    return GraspGenXSampler(
        cfg,
        gripper,
        assets_dir=str(REPO / "assets"),
        diffusion_grasps=num_grasps,
        obb_grasps=obb_yaws * len(z_offsets_cm),
    )


def infer(sampler, clouds, args, num_grasps, topk, seed):
    from graspgenx.samplers import run_planner_on_object

    z_offsets = tuple(float(x) for x in args.z_offsets_cm.split(","))
    out = {}
    for name in clouds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        points = np.asarray(clouds[name], dtype=np.float32)
        t0 = time.perf_counter()
        with torch.inference_mode():
            grasps, conf, tags, _ = run_planner_on_object(
                points,
                sampler,
                planner=args.planner,
                grasp_threshold=args.threshold,
                num_grasps=num_grasps,
                topk_num_grasps=topk,
                moe_num_yaws=args.obb_yaws,
                moe_z_offsets_cm=z_offsets,
            )
        seconds = time.perf_counter() - t0
        grasps = grasps.cpu().numpy() if torch.is_tensor(grasps) else np.asarray(grasps)
        conf = conf.cpu().numpy() if torch.is_tensor(conf) else np.asarray(conf)
        order = np.argsort(-conf, kind="stable")
        out[f"{name}/grasps"] = grasps.astype(np.float32)[order]
        out[f"{name}/conf"] = conf.astype(np.float32)[order]
        out[f"{name}/obb"] = np.array([t == "obb" for t in tags], dtype=bool)[order]
        out[f"{name}/seconds"] = np.float32(seconds)
        print(f"{name}: {len(points)} points → {len(grasps)} grasps in {seconds:.2f} s", file=sys.stderr, flush=True)
    return out


def serve(sampler, args):
    from multiprocessing.connection import Listener

    key = os.environ.get("IA3R_GRASPGENX_KEY", "ia3r").encode()
    with Listener(("127.0.0.1", args.serve), authkey=key) as listener:
        print(f"serving GraspGenX on 127.0.0.1:{args.serve} ({args.device})", file=sys.stderr, flush=True)
        while True:
            with listener.accept() as conn:
                try:
                    request = np.load(io.BytesIO(conn.recv_bytes()))
                except EOFError:
                    continue
                if "_stop" in request.files:
                    return
                if "_ping" in request.files:
                    conn.send_bytes(b"")
                    continue
                clouds = {n: request[n] for n in request.files if not n.startswith("_")}
                given = {k: int(request[k]) for k in ("_num_grasps", "_topk", "_seed") if k in request.files}
                try:
                    out = infer(
                        sampler,
                        clouds,
                        args,
                        given.get("_num_grasps", args.num_grasps),
                        given.get("_topk", args.topk),
                        given.get("_seed", args.seed),
                    )
                except Exception as exc:  # report to the client, keep serving
                    out = {"_error": np.array(repr(exc))}
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()  # share the card with the simulation workers
                elif args.device == "mps":
                    torch.mps.empty_cache()
                buffer = io.BytesIO()
                np.savez(buffer, **out)
                conn.send_bytes(buffer.getvalue())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--serve", type=int, help="serve requests on this localhost port instead of files")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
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
    if args.device == "mps" and not torch.backends.mps.is_available():
        sys.exit("--device mps: this environment's torch has no MPS")
    if args.device in ("cpu", "mps"):
        # MPS has no float64: convert before the transfer
        torch.Tensor.cuda = lambda self, *a, **k: (self.float() if self.dtype == torch.float64 else self).to(
            args.device
        )
        torch.nn.Module.cuda = lambda self, *a, **k: self.to(args.device)
        os.environ.setdefault("GRASPGENX_GPU_OBB", "0")
    elif not torch.cuda.is_available():
        sys.exit("--device cuda: this environment's torch has no CUDA (scripts/setup_graspgenx.sh --cuda)")
    torch.set_num_threads(args.threads)
    sampler = load(args.gripper, args.num_grasps, args.obb_yaws, args.z_offsets_cm.split(","))
    if args.serve:
        serve(sampler, args)
        return
    with np.load(args.input) as clouds:
        out = infer(sampler, {n: clouds[n] for n in clouds.files}, args, args.num_grasps, args.topk, args.seed)
    np.savez_compressed(args.output, **out)


if __name__ == "__main__":
    main()
