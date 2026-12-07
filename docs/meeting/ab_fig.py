# ruff: noqa  -- one-off figure script for the meeting PDF
"""A vs B reprojection near the cup, far and near held-out view. Run from the repo root."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1])
FONT = "Noto Sans CJK KR"

# ---- 2. A vs B, far and near view ----
plt.rcParams["font.family"] = FONT
from droid_fusion.evaluate import zbuffer
from ia3r import config as cfg
from ia3r.experiment import build_maps
from ia3r.frames import FrameRun, observed_mask
from ia3r.roi import build
config = cfg.validate(cfg._read(Path("configs/clvr.yaml").resolve())); config["methods"] = ["uniform", "manual"]
ws, rows = config["masks"]["workspace_m"], config["masks"].get("mask_rows")
run = FrameRun(config["frames_run"]); rois, _ = build(config, run, need_path=False)
xyz, rgb, _ = run.accumulate(run.fusion, ws, rows, 1)
maps, _ = build_maps(config, rois, xyz, rgb)
ev = config["evaluation"]
frames = [(48, "48번 (컵까지 39 cm)"), (108, "108번 (21 cm)")]
fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
for r, (obs, label) in enumerate(frames):
    v = run.view(obs).subsample(ev["pixel_stride"])
    observed, s = observed_mask(v, ws, rows)
    roi = np.zeros_like(observed); roi[s.pixels] = rois["manual"].contains(s.xyz)
    vs, us = np.nonzero(roi); pad = 30
    sl = (slice(max(vs.min() - pad, 0), vs.max() + pad), slice(max(us.min() - pad, 0), us.max() + pad))
    lo, hi = np.nanpercentile(v.depth[roi], [2, 98])
    img = v.rgb.astype(float) / 255
    img[roi] = img[roi] * .35 + np.array([1, .75, 0]) * .65
    axes[r, 0].imshow(img[sl]); axes[r, 0].set_ylabel(label, fontsize=10)
    panels = [np.where(observed, v.depth, np.nan)] + [zbuffer(maps[n].xyz, v.pose, v.k, v.shape, ev["splat_px"])
                                                      for n in ("uniform", "manual")]
    for c, im in enumerate(panels, 1):
        im = np.where(np.isfinite(im) & (im > 0), im, np.nan)
        axes[r, c].imshow(im[sl], cmap="turbo", vmin=lo - .03, vmax=hi + .08)
        axes[r, c].contour(roi[sl], [.5], colors="k", linewidths=.5)
    for c, t in enumerate(["RGB, 노랑 = 평가 ROI", "관측 depth", "A 균일 재투영", "B 수동 ROI 재투영"]):
        if r == 0: axes[r, c].set_title(t, fontsize=10)
    for a in axes[r]: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(out / "ab.png", dpi=150); plt.close(fig)
