import numpy as np

from ia3r.decisions import GripperBody, box_sdf, choose_grasp, closing_check, gap_width, horizontal_lateral
from ia3r.frames import spaced_split


def test_spaced_split_keeps_a_gap_around_every_held_out_frame():
    fusion, held_out, dropped = spaced_split(list(range(100, 125)), every=10, gap=2)
    assert held_out == [105, 115]
    assert dropped == [103, 104, 106, 107, 113, 114, 116, 117]
    assert min(abs(f - h) for f in fusion for h in held_out) == 3
    assert sorted(fusion + held_out + dropped) == list(range(100, 125))


def test_box_sdf_is_signed_euclidean_distance():
    d = box_sdf([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0.5, 0, 0]], [-1, -1, -1], [1, 1, 1])
    np.testing.assert_allclose(d, [-1, 1, np.sqrt(2), -0.5])


def test_clearance_uses_each_pose_and_caps_at_reach():
    body = GripperBody(dict(a=([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01])))
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[1, :3, 3] = [0.03, 0, 0]
    poses[2, :3, 3] = [1, 0, 0]
    clearance = body.clearance(poses, [[0.035, 0, 0]], reach=0.05)
    np.testing.assert_allclose(clearance, [0.025, -0.005, 0.05])


def test_gap_width_measures_spread_along_the_closing_axis_in_the_tool_frame():
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # local y → base −x
    points = [[-0.01, 0, 0.1], [0.01, 0, 0.1], [0.0, 0.05, 0.1]]
    n, width = gap_width(pose, points, [-0.02, -0.04, 0.05], [0.02, 0.04, 0.15], [0, 100])
    assert n == 2
    np.testing.assert_allclose(width, 0.02)


def test_lateral_falls_back_to_the_tool_axis_without_horizontal_motion():
    np.testing.assert_allclose(horizontal_lateral([0, 0, 0.3], [0.1, 0, 0.3], [1, 0, 0]), [0, 1, 0])
    np.testing.assert_allclose(horizontal_lateral([0, 0, 0.3], [0, 0, 0.1], [0, 2, 1]), [0, 1, 0])


def test_see_through_drops_point_other_views_see_past():
    from ia3r.frames import View, see_through

    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    depth = np.full((100, 100), 1.0, dtype=np.float32)
    views = [
        View(o, np.zeros((100, 100, 3), np.uint8), depth, np.ones((100, 100), bool), k, np.eye(4)) for o in (10, 20, 30)
    ]
    xyz = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.0], [0.0, 0.0, 0.5]])
    keep, contradicted, supported = see_through(xyz, np.array([0, 0, 29]), views, None, 0.02, 2, 3)
    assert keep.tolist() == [False, True, False]  # view 30 is within the gap of the third point
    assert contradicted.tolist() == [3, 0, 2] and supported.tolist() == [0, 3, 0]


def test_silhouette_marks_the_projected_box():
    body = GripperBody({"tip": ([-0.1, -0.1, 1.0], [0.1, 0.1, 2.0])})
    k = np.array([[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]])
    mask = body.silhouette(np.eye(4), k, (100, 100), ["tip"])
    assert mask[50, 50] and mask[41, 59] and not mask[38, 50] and not mask[5, 5]


def test_swept_clearance_covers_the_straight_approach():
    body = GripperBody({"finger": ([-0.01, -0.01, 0.0], [0.01, 0.01, 0.02])})
    pose = np.eye(4)
    above = np.array([[0.0, 0.0, -0.05]])  # passed through on the way in, not at the final pose
    assert body.swept_clearance(pose, above, travel=0.1, cap=0.05) < 0
    assert np.isclose(body.swept_clearance(pose, above, travel=0.03, cap=0.05), 0.02)
    assert body.swept_clearance(pose, np.array([[1.0, 0, 0]]), travel=0.1, cap=0.05) == 0.05


def test_choose_grasp_needs_margin_and_graspable_then_prefers_the_nominal_among_ties():
    params = np.array([[0, 0, 0, 0], [30, 0, 0, 0], [0, 0.005, 0, 0], [0, 0, 0, -0.005]], dtype=float)
    clearance = np.array([0.001, 0.010, 0.0045, 0.008])
    assert choose_grasp(clearance, [True] * 4, params, 0.002, 0.005, 0.001) == 3  # capped ties → closest to nominal
    assert choose_grasp(clearance, [True, True, True, False], params, 0.002, 0.005, 0.001) == 2
    assert choose_grasp(clearance, [False] * 4, params, 0.002, 0.005, 0.001) is None


def test_closing_check_counts_region_points_pad_contacts_and_clusters():
    region, pad = ([-0.02, -0.04, 0.10], [0.02, 0.04, 0.16]), ([-0.01, -0.04, 0.12], [0.01, 0.04, 0.16])
    handle = np.array([[x, y, z] for x in (-0.004, 0.004) for y in np.linspace(-0.008, 0.008, 5) for z in (0.13, 0.15)])
    inside, on_pads, single = closing_check(np.eye(4), handle, *region, *pad, 0.006, 0.002)
    assert len(inside) == 20 and on_pads and single
    neighbour = np.vstack([handle, [[0.0, 0.03, 0.14]]])  # second object 22 mm away along the closing axis
    assert not closing_check(np.eye(4), neighbour, *region, *pad, 0.006, 0.002)[2]
    corner = np.vstack([handle, [[0.018, 0.012, 0.14]]])  # outermost point beside the pads: a finger edge hits it
    assert not closing_check(np.eye(4), corner, *region, *pad, 0.006, 0.002)[1]


def test_closing_zone_ignores_the_top_of_a_handle_whose_far_side_is_unseen():
    region = (np.array([-0.0195, -0.0426, 0.1033]), np.array([0.0195, 0.0426, 0.1628]))
    pad_lo, pad_hi = np.array([-0.011, -0.0425, 0.125]), np.array([0.011, 0.0425, 0.163])
    # handle 10 mm thick along y: the whole top cap (z = 0.11) is seen, but at pad height only the near side y = -5 mm
    top = [[0, y, 0.11] for y in np.linspace(-0.005, 0.005, 6)]
    near = [[0, -0.005, z] for z in np.linspace(0.13, 0.16, 6)]
    seen = np.array(top + near)
    args = (np.eye(4), seen, *region, pad_lo, pad_hi, 0.006, 0.002)
    assert not closing_check(*args)[1]
    assert closing_check(*args, zone=True)[1]
    # both sides seen at pad height: both rules accept
    both = np.array(top + near + [[0, 0.005, z] for z in np.linspace(0.13, 0.16, 6)])
    assert closing_check(np.eye(4), both, *region, pad_lo, pad_hi, 0.006, 0.002)[1]
    # a wider part at pad height than the pads' x–z extent reaches (x beyond the pad) still fails with zone
    wide = np.array(near + [[0.015, 0.02, 0.14]])
    assert not closing_check(np.eye(4), wide, *region, pad_lo, pad_hi, 0.006, 0.002, zone=True)[1]
