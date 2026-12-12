# Agent instructions

## Compute: use the GPU whenever correctness allows

Time is the most valuable resource. This machine has an RTX 5070 (plus 32 CPUs and 60 GB of RAM).

- Wherever a GPU implementation gives the same result as the CPU version, use the GPU. This covers bulk array math such as distances, SDFs, swept clearance, voxelization, KD-tree-style nearest neighbours and batched transforms, done with torch or CuPy. Do not settle for a long CPU run because it seems "reasonable" when the job could finish in a few minutes on the GPU.
- Before launching any run longer than about 5 minutes, profile where the time goes and port the hot loops to the GPU first.
- Stay on the CPU only when the GPU would change the result. Example: the DROID baseline uses OpenCV SGBM, and a CUDA stereo matcher computes different depth, which breaks parity. Say so explicitly when you make that call.
- After porting, check GPU against CPU on a small case (matching within float tolerance) before the full run.
