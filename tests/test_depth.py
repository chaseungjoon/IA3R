import cv2
import numpy as np

from droid_fusion.depth import OpenCVStereo, StereoCalibration, disparity_to_depth


def test_disparity_metric_scale_and_principal_point():
    disp = np.array([12, 22, 2, 0, np.nan, 500], dtype=np.float32)
    target = np.array([1.0, .5, np.nan, np.nan, np.nan, np.nan])
    np.testing.assert_allclose(disparity_to_depth(disp, 200, .05, 2), target)
    assert disparity_to_depth(disp, 200, .05, 2).dtype == "float32"


def test_sgbm_depth_for_known_image_disparity():
    h, w, disparity = 100, 240, 12
    rng = np.random.default_rng(2)
    left = cv2.GaussianBlur(rng.integers(0, 256, size=(h,w), dtype=np.uint8), (3,3), .7)
    right = np.zeros_like(left)
    right[:, :-disparity] = left[:, disparity:]
    pair = cv2.cvtColor(np.hstack([left, right]), cv2.COLOR_GRAY2BGR)
    k = np.array([[160, 0, 120], [0, 160, 50], [0, 0, 1]])
    cal = StereoCalibration(k, k, .06, (w,h), np.eye(4), {})
    parameters = dict(size=[w,h], min_depth_m=.2, max_depth_m=2, lr_consistency_px=1,
                      block_size=5, uniqueness=10, speckle_window=30, speckle_range=2, num_disparities=32)
    data = OpenCVStereo(cal, parameters).frame(pair, 1000)
    region = data.depth_m[10:-10, 50:-50]
    assert np.isfinite(region).mean() > .95
    np.testing.assert_allclose(np.nanmedian(region), .8, atol=.005)
    assert data.timestamp_ms == 1000
