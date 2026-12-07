# ruff: noqa  -- one-off figure script for the meeting PDF
"""Monochrome architecture figure with thumbnails from the CLVR run. Run from the repo root: uv run python docs/meeting/arch_fig.py docs/meeting"""
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrow, FancyBboxPatch, Rectangle

from ia3r import config as cfg
from ia3r.experiment import build_maps
from ia3r.frames import FrameRun
from ia3r.roi import build

plt.rcParams["font.family"] = "Noto Sans CJK KR"
out = Path(sys.argv[1])

config = cfg.validate(cfg._read(Path("configs/clvr.yaml").resolve()))
config["methods"] = ["uniform", "manual"]
ws, rows = config["masks"]["workspace_m"], config["masks"].get("mask_rows")
run = FrameRun(config["frames_run"])
rois, _ = build(config, run, need_path=True)
xyz, rgb, _ = run.accumulate(run.fusion, ws, rows, 1)
maps, _ = build_maps(config, rois, xyz, rgb)
box = np.array(config["roi"]["manual_box_m"])
path = rois["path"].polyline


def render(draw, w, h, dpi=200):
    f = plt.figure(figsize=(w, h), dpi=dpi)
    a = f.add_axes([0, 0, 1, 1])
    draw(a)
    buf = io.BytesIO(); f.savefig(buf, format="png", dpi=dpi); plt.close(f)
    buf.seek(0)
    return plt.imread(buf)


def gray(img):
    g = img[..., :3].astype(float) @ [0.299, 0.587, 0.114]
    return g / 255 if g.max() > 1 else g


def frame_rgb(obs):
    with np.load(run.frame_path(obs)) as f:
        return gray(f["rgb"])


def frame_depth(obs):
    with np.load(run.frame_path(obs)) as f:
        d = f["depth_m"].copy()
    d[~np.isfinite(d)] = np.nan
    return d


def top_view(a, pts, col, s, lim):
    a.scatter(pts[:, 0], pts[:, 1], s=s, c=col, cmap="gray", vmin=0, vmax=1, linewidths=0)
    a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3]); a.set_aspect("equal"); a.axis("off")


sub = xyz[::25]
shade = gray(rgb[::25]) * 0.6 + 0.3
LIM = (0.30, 0.80, -0.50, 0.10)


def cloud3d():
    f = plt.figure(figsize=(2.6, 2.2), dpi=200)
    a = f.add_axes([-0.32, -0.36, 1.64, 1.7], projection="3d")
    keep = (sub[:, 0] > 0.42) & (sub[:, 1] < 0.05)
    p = sub[keep]
    a.scatter(p[:, 0], p[:, 1], p[:, 2], s=0.9, c=shade[keep] * 0.8, cmap="gray", vmin=0, vmax=1, linewidths=0,
              depthshade=False)
    a.view_init(elev=32, azim=-128)
    a.set_box_aspect((np.ptp(p[:, 0]), np.ptp(p[:, 1]), np.ptp(p[:, 2]) * 1.6))
    a.set_axis_off()
    buf = io.BytesIO(); f.savefig(buf, format="png", dpi=200); plt.close(f)
    buf.seek(0)
    return plt.imread(buf)


def roi_view(a):
    top_view(a, sub, np.full(len(sub), 0.8), 0.3, (0.36, 0.74, -0.47, 0.0))
    a.add_patch(Rectangle((box[0], box[1]), box[3] - box[0], box[4] - box[1], fill=False, lw=1.6, ec="k"))
    a.plot(path[:, 0], path[:, 1], "k--", lw=1.2)


def side(name):
    m = maps[name]
    sel = (m.xyz[:, 0] > 0.53) & (m.xyz[:, 0] < 0.69) & (m.xyz[:, 1] > box[1] - .02) & (m.xyz[:, 1] < box[4] + .02)
    p = m.xyz[sel]

    def draw(a):
        a.scatter(p[:, 0], p[:, 2], s=0.6, c="k", linewidths=0)
        a.add_patch(Rectangle((box[0], box[2]), box[3] - box[0], 0.16 - box[2], fill=False, lw=1, ls="--", ec="k"))
        a.set_xlim(0.53, 0.69); a.set_ylim(0.075, 0.165); a.set_aspect("equal"); a.axis("off")
    return draw


thumbs = dict(
    rgb=[frame_rgb(o) for o in (32, 76, 120)],
    depth=frame_depth(32),
    cloud=cloud3d(),
    roi=render(roi_view, 1.9, 2.4),
    A=render(side("uniform"), 2.4, 1.35),
    B=render(side("manual"), 2.4, 1.35),
    held=frame_rgb(108),
)

# ---------------- layout (data units, equal aspect) ----------------
fig = plt.figure(figsize=(15, 5.9))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 150); ax.set_ylim(0, 59); ax.set_aspect("equal"); ax.axis("off")


def rbox(x, y, w, h, text=None, fs=12.5, lw=1.2, pad=0.8, dashed=False, title=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={pad}", fc="white", ec="k",
                                lw=lw, ls="--" if dashed else "-", zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.35)
    if title:
        ax.text(x + w / 2, y + 1.2, title, ha="center", va="bottom", fontsize=12.5, zorder=3)


def harrow(x0, y0, x1, y1, w=1.4, label=None, above=True, fs=11.2):
    dx, dy = x1 - x0, y1 - y0
    ln = np.hypot(dx, dy)
    ax.add_patch(FancyArrow(x0, y0, dx, dy, width=w, head_width=w * 2.2, head_length=min(2.2, ln * .45),
                            length_includes_head=True, fc="white", ec="k", lw=1.1, zorder=4))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (2.2 if above else -2.2), label, ha="center",
                va="bottom" if above else "top", fontsize=fs, zorder=5)


def img(a, x, y, w, cmap="gray", border=True, vmin=None, vmax=None):
    h = w * a.shape[0] / a.shape[1]
    ax.imshow(a, extent=[x, x + w, y, y + h], cmap=cmap, vmin=vmin, vmax=vmax, zorder=3, interpolation="antialiased")
    if border:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, ec="k", lw=0.8, zorder=4))
    return h


# stage titles
for x, t in ((10, "입력"), (46, "공통 점군"), (89, "점 배분 (같은 점 예산 N)"), (133, "평가 · 출력")):
    ax.text(x, 57, t, ha="center", va="center", fontsize=17.5)

# --- inputs ---
dimg = thumbs["depth"]
cm = plt.get_cmap("gray").copy(); cm.set_bad("0.97")
img(np.ma.masked_invalid(dimg), 5.5, 41.5, 13, cmap=cm, vmin=np.nanpercentile(dimg, 2), vmax=np.nanpercentile(dimg, 98) + .1)
for i, g in enumerate(thumbs["rgb"][:2]):
    img(g, 1.5 + 2.0 * i, 37.5 - 2.0 * i, 13)
ax.text(10, 33.2, "손목 RGB-D 19프레임\n1280×720, depth (m)", ha="center", va="top", fontsize=11.2)
rbox(2, 16, 16, 7, "관절각 q\n(trajectory.h5)", fs=11.9)
rbox(2, 2, 16, 9, "행동 입력\n수동 3D 상자 또는\n실행 경로 + 그리퍼 폭", fs=11.2)

# --- common cloud ---
rbox(27, 35, 18, 12, "역투영\nu, v, depth, K", fs=11.9)
rbox(27, 16, 18, 11, "FK(q) · T_E_C\n→ T_B_C (pose)", fs=11.9)
harrow(18.5, 41, 27, 41, label="RGB, depth, K", above=False)
harrow(18, 19.5, 27, 19.5, label="q")
harrow(36, 27, 36, 35, w=1.2)
harrow(45, 41, 49, 41, w=1.2)
img(thumbs["cloud"], 49, 32, 15)
ax.text(56.5, 31.5, "base 좌표 XYZRGB\n약 202만 점", ha="center", va="top", fontsize=11.2)

# ROI from action
harrow(18, 6.5, 49, 6.5, label="상자 / 경로")
img(thumbs["roi"], 49, 1.5, 9)
ax.text(59, 9.5, "3D ROI", ha="left", va="center", fontsize=11.2)
ax.text(59, 5.8, "— 상자\n- - 경로", ha="left", va="center", fontsize=10.0)

# --- sampling stage group ---
rbox(70, 1, 39, 51, lw=1.2, pad=1.4)
ax.text(89.5, 49.5, "voxel 다운샘플링 (voxel마다 평균 1점)", ha="center", va="top", fontsize=11.9)
rbox(73, 35, 13, 9, "균일\n5 mm", fs=12.5)
rbox(73, 9, 13, 14, "ROI 안 2.5 mm\nROI 밖 ~5.4 mm\n(점 수가 N이\n되도록 탐색)", fs=10.6)
img(thumbs["A"], 89, 34, 17.5)
img(thumbs["B"], 89, 10, 17.5)
ax.text(97.7, 32.5, "A: 21,761 점", ha="center", va="top", fontsize=11.2)
ax.text(97.7, 8.5, "B: 21,819 점", ha="center", va="top", fontsize=11.2)
ax.text(97.7, 4.6, "측면도 (x–z), 점선 = ROI", ha="center", va="top", fontsize=10.0)
ax.annotate("", (79.5, 23.5), (79.5, 35), arrowprops=dict(arrowstyle="-|>", ls="--", lw=1, color="k"))
ax.text(80.5, 29.2, "N", fontsize=12.5, va="center")
harrow(64.5, 39.5, 73, 39.5, w=1.2)
harrow(64.5, 35, 73, 19, w=1.2)
harrow(66, 6.5, 73, 11.5, w=1.2)

# --- evaluation / output ---
harrow(109.5, 39.5, 118, 30, w=1.2)
ax.text(110, 41.5, "지도 A", fontsize=11.2, ha="left", va="bottom")
harrow(109.5, 16, 118, 16, w=1.2, label="지도 B, C, D")
img(thumbs["held"], 117.5, 41.5, 15)
ax.text(125, 51.5, "held-out 4프레임\n정답 = stereo depth", ha="center", va="bottom", fontsize=10.6)
harrow(125, 41.5, 125, 34, w=1.2)
rbox(118, 6, 14, 28, "재투영\n\n같은 K, pose\nz-buffer", fs=11.9)
harrow(132, 20, 135, 20, w=1.2)
rbox(135, 6, 14, 28, "평가 ROI 안\nMAE · 중앙값\ncoverage\n\nROI 밖 coverage\n지도 MiB · RSS", fs=10.6)

fig.savefig(out / "arch.png", dpi=170, bbox_inches="tight", pad_inches=0.05)
