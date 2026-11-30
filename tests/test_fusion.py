import numpy as np

from droid_fusion.fusion import VoxelMap, write_ply
from droid_fusion.geometry import apply, inverse, pose6


def test_two_camera_views_align_and_voxel_weights_are_preserved(tmp_path):
    x, y = np.meshgrid(np.arange(1, 5)*.04, np.arange(1, 5)*.04)
    surface = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, .501)))
    first = pose6([0, 0, 0, 0, 0, 0])
    second = pose6([0, 0, .10, 0, 0, 0])
    local_a, local_b = [apply(inverse(p), surface) for p in (first, second)]
    a, b = np.full(surface.shape, 50), np.full(surface.shape, 200)
    aligned = VoxelMap(.01)
    negative = VoxelMap(.01)
    for m in (aligned, negative):
        m.add(local_a, a, [32, 32, 32])
    aligned.add(apply(second, local_b), b, [64, 64, 64])
    negative.add(local_b, b, [64, 64, 64])
    assert len(negative) == 2*len(aligned) == 2*len(surface)
    aligned.add(local_a, a, [32, 32, 32])
    cloud = aligned.cloud()
    np.testing.assert_array_equal(cloud.counts, 3)
    np.testing.assert_array_equal(cloud.rgb, 100)
    other = VoxelMap(.01)
    other.add(apply(second, local_b)[::-1], b, [64, 64, 64])
    other.add(local_a, a, [32, 32, 32])
    other.add(local_a, a, [32, 32, 32])
    np.testing.assert_array_equal(cloud.xyz, other.cloud().xyz)
    file = tmp_path / "synthetic.ply"
    write_ply(file, cloud)
    header, body = file.read_bytes().split(b"end_header\n")
    assert b"format binary_little_endian 1.0" in header
    assert f"element vertex {len(surface)}".encode() in header
    assert len(body) == len(surface)*19
    assert np.isfinite(cloud.xyz).all()
