"""GPU kernels (ia3r.gpu) against their CPU references. Skipped without torch (uv sync --group gpu);
they run on gpu.DEVICE (CUDA, MPS or the CPU)."""

import numpy as np
import pytest

from ia3r import gpu
from ia3r.decisions import GripperBody, closing_check, grasp_candidates
from ia3r.frames import View, see_through
from ia3r.sampling import choose_voxels, count_voxels

pytestmark = pytest.mark.skipif(gpu.torch is None, reason="needs torch")

PARTS = {
    "palm": ([-0.0375, -0.0424, 0.0025], [0.0375, 0.0424, 0.1033]),
    "left": ([-0.0135, -0.0741, 0.1183], [0.0135, -0.0426, 0.1628]),
    "right": ([-0.0135, 0.0426, 0.1183], [0.0135, 0.0741, 0.1628]),
}
TCP = 0.144


def scene(seed, n=40000):
    """Points around a handle-like slab at the pad centre of a nominal grasp, plus clutter."""
    rng = np.random.default_rng(seed)
    nominal = np.eye(4)
    nominal[:3, :3] = np.diag([1.0, -1.0, -1.0])
    nominal[:3, 3] = [0.5, 0.0, 0.40]
    pad = nominal[:3, :3] @ [0, 0, TCP] + nominal[:3, 3]
    handle = pad + rng.uniform([-0.01, -0.006, -0.05], [0.01, 0.006, 0.05], (n // 2, 3))
    clutter = pad + rng.uniform(-0.12, 0.12, (n - n // 2, 3))
    xyz = np.concatenate((handle, clutter)).astype(np.float32)
    poses, _ = grasp_candidates(nominal, [-30, 0, 30], [-0.01, 0, 0.01], [-0.01, 0, 0.01], [-0.01, 0, 0.01], TCP)
    return xyz, poses, np.arange(len(xyz)) < n // 2


@pytest.mark.parametrize("seed", [0, 1])
def test_swept_clearance_matches_cpu(seed):
    xyz, poses, _ = scene(seed)
    body = GripperBody(PARTS)
    atol = 1e-7 if gpu.DEVICE == "mps" else 1e-12  # float32 on MPS
    cpu = np.array([body.swept_clearance(p, xyz, 0.10, 0.05) for p in poses])
    np.testing.assert_allclose(gpu.swept_clearance(body.parts, poses, xyz, 0.10, 0.05), cpu, rtol=0, atol=atol)


@pytest.mark.parametrize("seed,n", [(0, 40000), (1, 3000)])
def test_closing_matches_cpu(seed, n):
    xyz, poses, label = scene(seed, n)
    region = (np.array([-0.0195, -0.0426, 0.1033]), np.array([0.0195, 0.0426, 0.1628]))
    pad_lo, pad_hi = np.array([-0.011, -0.0425, 0.125]), np.array([0.011, 0.0425, 0.163])
    out = gpu.closing(poses, xyz, *region, pad_lo, pad_hi, 0.006, 0.002, label)
    assert out["on_pads"].any() and (~out["on_pads"]).any()
    if n < 10000:
        assert (~out["single"]).any()
    for i, pose in enumerate(poses):
        inside, pads, one = closing_check(pose, xyz, *region, pad_lo, pad_hi, 0.006, 0.002)
        assert (out["points"][i], out["on_pads"][i], out["single"][i]) == (len(inside), pads, one)
        assert out["on_pads_zone"][i] == closing_check(pose, xyz, *region, pad_lo, pad_hi, 0.006, 0.002, zone=True)[1]
        assert out["labelled"][i] == (bool(len(inside)) and bool(label[inside].all()))


def test_voxel_counts_and_budget_match_cpu():
    rng = np.random.default_rng(2)
    xyz = rng.uniform(-0.3, 0.3, (200000, 3)).astype(np.float32)
    counter = gpu.VoxelCounter(xyz)
    for voxel in (0.002, 0.005, 0.0137):
        assert counter(None, voxel) == count_voxels(xyz, voxel)
    insides = {"a": np.linalg.norm(xyz, axis=1) < 0.1, "b": xyz[:, 0] > 0.2}
    target = count_voxels(xyz, 0.005)
    args = (xyz, insides, target, [0.002, 0.0025], 0.02, 0.05)
    inner, cpu, _ = choose_voxels(*args)
    inner_gpu, on_gpu, _ = choose_voxels(*args, counter=counter)
    assert inner_gpu == inner
    for name in insides:
        assert {k: v for k, v in on_gpu[name].items()} == {k: v for k, v in cpu[name].items()}


def test_see_through_matches_cpu():
    rng = np.random.default_rng(3)
    k = np.array([[300.0, 0, 159.5], [0, 300.0, 119.5], [0, 0, 1]])
    views = []
    for i in range(8):
        pose = np.eye(4)
        pose[:3, 3] = [0.02 * i, 0.0, 0.0]
        depth = rng.uniform(0.3, 0.6, (240, 320)).astype(np.float32)
        views.append(View(i, np.zeros((240, 320, 3), np.uint8), depth, rng.random((240, 320)) > 0.1, k, pose))
    xyz = np.column_stack(
        (rng.uniform(-0.2, 0.3, 100000), rng.uniform(-0.15, 0.15, 100000), rng.uniform(0.25, 0.65, 100000))
    ).astype(np.float32)
    source = rng.integers(0, 8, len(xyz))
    cpu = see_through(xyz, source, views, (0.0, 0.73), 0.02, 2, 3)
    out = gpu.see_through(xyz, source, views, (0.0, 0.73), 0.02, 2, 3)
    mismatch = [np.mean(a != b) for a, b in zip(cpu, out, strict=True)]
    assert max(mismatch) < 1e-4, mismatch


def test_pose_boxes_contains_matches_cpu():
    from ia3r.roi import PoseBoxes

    rng = np.random.default_rng(4)
    xyz = rng.uniform(-0.3, 0.3, (300000, 3)).astype(np.float32)
    _, poses, _ = scene(5, 10)
    poses = poses[::7].copy()
    poses[:, :3, 3] -= [0.5, 0.0, 0.3]  # bring the candidate boxes into the cloud
    boxes = PoseBoxes(poses, [-0.04, -0.05, 0.0], [0.04, 0.05, 0.17])
    cpu = boxes.contains(xyz)
    assert cpu.any() and (~cpu).any()
    assert np.array_equal(gpu.pose_boxes_contains(boxes, xyz), cpu)


def test_swept_unknown_kinds():
    """One camera at the origin looking along +z at a wall 1 m away: in front of the wall is seen free, the wall
    itself (within ``near``) is seen, behind an 'other' wall is unseen (kind 2), behind a target or support wall is
    seen; out of the image is kind 0, no depth is kind 1."""
    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    depth = np.ones((100, 100), dtype=np.float32)
    lattice = np.array([[0, 0, 0.5], [0, 0, 1.005], [0, 0, 1.2], [5.0, 0, 1.0]])
    pose = np.eye(4)[None]
    for label, behind in ((gpu.OTHER, 1), (gpu.TARGET, 0), (gpu.SUPPORT, 0)):
        views = [(depth, np.full((100, 100), label, dtype=np.int8), k, np.eye(4))]
        counts = gpu.swept_unknown(pose, lattice, views, 0.01)[0]
        assert counts.tolist() == [1, 0, behind]
    holes = [(np.full((100, 100), np.nan, dtype=np.float32), np.zeros((100, 100), np.int8), k, np.eye(4))]
    assert gpu.swept_unknown(pose, lattice, holes, 0.01)[0].tolist() == [1, 3, 0]
    # a second view that sees the far point in front of its own surface makes it known
    views = [
        (depth, np.full((100, 100), gpu.OTHER, dtype=np.int8), k, np.eye(4)),
        (np.full((100, 100), 2.0, dtype=np.float32), np.full((100, 100), gpu.OTHER, dtype=np.int8), k, np.eye(4)),
    ]
    assert gpu.swept_unknown(pose, lattice, views, 0.01)[0].tolist() == [1, 0, 0]
    # poses move the lattice: shifted 5 m sideways, the out-of-view point comes into view and the rest leaves
    shifted = np.eye(4)[None].copy()
    shifted[0, 0, 3] = -5.0
    assert gpu.swept_unknown(shifted, lattice, views[:1], 0.01)[0].tolist() == [3, 0, 0]


def test_body_lattice_inside_swept_boxes():
    lattice = gpu.body_lattice(PARTS, 0.1, 0.005)
    inside = np.zeros(len(lattice), dtype=bool)
    for lo, hi in PARTS.values():
        inside |= np.all((lattice >= np.asarray(lo) - [0, 0, 0.1]) & (lattice <= hi), axis=1)
    assert inside.all() and len(lattice) > 1000
    assert lattice[:, 2].min() < PARTS["palm"][0][2] - 0.09  # reaches back along the approach
