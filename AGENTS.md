# Agent instructions

## Compute: use the GPU whenever correctness allows

Time is the most valuable resource. This machine is a Mac with an Apple M6 (12 CPU cores, 24 GB of RAM shared with the GPU). There is no CUDA: the GPU is reached through torch's MPS backend.

- Wherever a GPU implementation gives the same result as the CPU version, use the GPU. This covers bulk array math such as distances, SDFs, swept clearance, voxelization, KD-tree-style nearest neighbours and batched transforms, done with torch on MPS (CuPy needs CUDA). Do not settle for a long CPU run because it seems "reasonable" when the job could finish in a few minutes on the GPU.
- Before launching any run longer than about 5 minutes, profile where the time goes and port the hot loops to the GPU first.
- Stay on the CPU only when the GPU would change the result. Example: the DROID baseline uses OpenCV SGBM, and a GPU stereo matcher computes different depth, which breaks parity. Say so explicitly when you make that call.
- MPS has no float64. Use float32 where the result stays within tolerance, and keep steps that must be exact (such as the voxel cell index) in float64 on the CPU. See `src/ia3r/gpu.py`.
- Simulation workers use up to about 6.6 GB each. Keep the default `--jobs` (3 here) instead of copying `--jobs 8` from the docs.
- After porting, check GPU against CPU on a small case (matching within float tolerance) before the full run.
