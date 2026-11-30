"""CPU stereo in the OpenCV left optical frame. Depth is positive axial Z in meters."""

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from .geometry import resize_intrinsics


@dataclass
class StereoCalibration:
    k_left: np.ndarray
    k_right: np.ndarray
    baseline_m: float
    native_size: tuple[int, int]
    t_recorded_optical: np.ndarray
    metadata: dict
    maps: tuple | None = None


@dataclass
class RGBD:
    rgb: np.ndarray
    depth_m: np.ndarray
    k: np.ndarray
    valid_mask: np.ndarray
    timestamp_ms: int
    metadata: dict


def disparity_to_depth(disparity, fx, baseline_m, principal_offset_px=0.0, minimum_m=.15, maximum_m=2.5):
    corrected = np.asarray(disparity, dtype=np.float32) - principal_offset_px
    depth = np.full(corrected.shape, np.nan, dtype=np.float32)
    np.divide(fx * baseline_m, corrected, out=depth, where=np.isfinite(corrected) & (corrected > 0))
    depth[(depth < minimum_m) | (depth > maximum_m)] = np.nan
    return depth


class OpenCVStereo:
    def __init__(self, calibration, settings):
        self.cal = calibration
        self.settings = settings
        self.size = tuple(settings["size"])
        self.k = resize_intrinsics(calibration.k_left, calibration.native_size, self.size)
        k_right = resize_intrinsics(calibration.k_right, calibration.native_size, self.size)
        self.offset = self.k[0, 2] - k_right[0, 2]
        near, far = settings["min_depth_m"], settings["max_depth_m"]
        self.minimum = int(settings.get("min_disparity", np.floor(self.k[0, 0] * calibration.baseline_m / far + self.offset) - 2))
        suggested = self.k[0, 0] * calibration.baseline_m / near + self.offset + 2 - self.minimum
        self.count = int(settings.get("num_disparities", 16 * ceil(suggested / 16)))
        block = int(settings["block_size"])
        if (self.count <= 0 or self.count % 16 or abs(self.minimum) + self.count >= self.size[0]
            or block < 3 or block % 2 != 1 or not 0 < near < far
            or settings["lr_consistency_px"] <= 0):
            raise ValueError("Invalid stereo depth range, disparity search range, stereo block, or LR threshold")
        opts = dict(numDisparities=self.count, blockSize=block, P1=8*block**2, P2=32*block**2,
                    disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=settings["uniqueness"],
                    speckleWindowSize=settings["speckle_window"], speckleRange=settings["speckle_range"],
                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left = cv2.StereoSGBM_create(minDisparity=self.minimum, **opts)
        self.right_min = -self.minimum - self.count + 1
        self.right = cv2.StereoSGBM_create(minDisparity=self.right_min, **opts)

    def details(self):
        return {"K": self.k, "output_size": self.size, "principal_offset_px": self.offset,
                "min_disparity_px": self.minimum, "num_disparities": self.count,
                "right_min_disparity_px": self.right_min, "settings": self.settings}

    def frame(self, bgr_pair, timestamp_ms):
        w, h = self.cal.native_size
        if bgr_pair.shape[:2] != (h, 2*w):
            raise ValueError(f"Expected a left/right side-by-side {2*w}x{h} frame")
        left, right = bgr_pair[:, :w], bgr_pair[:, w:]
        if self.cal.maps is not None:
            left, right = [cv2.remap(eye, *mapping, cv2.INTER_LINEAR) for eye, mapping in zip((left, right), self.cal.maps)]
        left, right = (cv2.resize(eye, self.size, interpolation=cv2.INTER_AREA) for eye in (left, right))
        a, b = [cv2.cvtColor(eye, cv2.COLOR_BGR2GRAY) for eye in (left, right)]
        dl = self.left.compute(a, b).astype(np.float32) / 16
        dr = self.right.compute(b, a).astype(np.float32) / 16
        v, u = np.indices(dl.shape)
        ur = np.rint(u - dl).astype(int)
        other = dr[v, ur.clip(0, self.size[0] - 1)]
        consistency = ((dl >= self.minimum) & (other >= self.right_min) & (ur >= 0) & (ur < self.size[0])
                       & (abs(dl + other) <= self.settings["lr_consistency_px"]))
        depth = disparity_to_depth(np.where(consistency, dl, np.nan), self.k[0, 0],
                                   self.cal.baseline_m, self.offset,
                                   self.settings["min_depth_m"], self.settings["max_depth_m"])
        return RGBD(cv2.cvtColor(left, cv2.COLOR_BGR2RGB), depth, self.k, np.isfinite(depth),
                    int(timestamp_ms), self.details())
