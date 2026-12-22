"""Fill the PLAN.md §8.1 episode table for the completed scenario-A baseline episodes.

Video-read columns (target, holder, neighbours, grasped part, target close, failed earlier closes) come from
configs/scenario_a_episode_labels.yaml. Everything else is measured from trajectory.h5, FK and the baseline frames
and maps:
- gripper closes (hysteresis close/open thresholds), with the flange lift and peak opening of each close
- approach start (TCP moved more than approach_m), first gripper change and the baseline input window
- the grasp point (flange + tcp_offset_m at the target close) and the box between the pads around it
- per window frame, that frame's own masked depth points in the box and, when there are too few, why
  (out of image, finger-mask rows, no depth, a nearer surface in front, or seen through)
- 5 mm and 2 mm map points in the box ("sensor-valid points")

For window-mismatch episodes (target close long after the first gripper change) it also writes
target_windows.yaml: from the previous close's reopening to the target close - 4. Re-run the baseline on it with
run_scenario_a_baseline.py --windows and pass that run as --target-baseline to fill A (target box on the target
window). B is the first failed close's box on the original window.

Writes episodes.csv, per_frame.csv, table.md, target_windows.yaml and study.json to --output.
"""

import argparse
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import yaml
from droid_fusion.geometry import apply, inverse

from ia3r.artifacts import save_csv, save_json
from ia3r.frames import FrameRun, row_mask, sample

ROOT = Path(__file__).resolve().parents[1]
STATES = {
    "V": "패드 사이 점 있음",
    "O": "화면 밖",
    "M": "손가락 마스크 행",
    "N": "depth 없음",
    "C": "앞 물체에 가림",
    "E": "뒤 배경만 보임",
}


def gripper_closes(gripper, close_above, open_below):
    """[(close, open)] with hysteresis; open = len(gripper) if it never reopens."""
    events, start = [], None
    for i, g in enumerate(gripper):
        if start is None and g > close_above:
            start = i
        elif start is not None and g < open_below:
            events.append((start, i))
            start = None
    if start is not None:
        events.append((start, len(gripper)))
    return events


def box_mask(ee_pose, xyz, offset, half):
    local = (xyz - ee_pose[:3, 3]) @ ee_pose[:3, :3] - (0, 0, offset)
    return np.all(np.abs(local) <= half, axis=1)


def read_ply_xyz(path):
    data = path.read_bytes()
    start = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:start].decode()
    names = [line.split()[-1] for line in header.splitlines() if line.startswith("property")]
    types = {"x": "<f4", "y": "<f4", "z": "<f4"}
    vertices = np.frombuffer(data[start:], dtype=[(n, types.get(n, "u1")) for n in names])
    return np.stack([vertices["x"], vertices["y"], vertices["z"]], axis=1).astype(float)


def frame_state(view, ee_pose, points, s, rows):
    """Why the box has fewer than min_points of this frame's own points (V if it has enough)."""
    if points >= s["min_points"]:
        return "V"
    center = ee_pose[:3, :3] @ (0, 0, s["tcp_offset_m"]) + ee_pose[:3, 3]
    p = apply(inverse(view.pose), center[None])[0]
    height, width = view.shape
    if p[2] <= 0.02:
        return "O"
    u, v = (view.k @ p)[:2] / p[2]
    if not (0 <= u < width and 0 <= v < height):
        return "O"
    if not row_mask(height, rows)[int(v)]:
        return "M"
    r = max(3, int(view.k[0, 0] * 0.02 / p[2]))  # 2 cm disk around the grasp point
    dv, du = np.mgrid[-r : r + 1, -r : r + 1]
    disk = dv**2 + du**2 <= r * r
    ys = np.clip(int(v) + dv[disk], 0, height - 1)
    xs = np.clip(int(u) + du[disk], 0, width - 1)
    depth = view.depth[ys, xs]
    ok = view.valid[ys, xs] & np.isfinite(depth) & (depth > 0)
    if ok.mean() < 0.5:
        return "N"
    return "C" if np.median(depth[ok]) < p[2] - s["pad_box_m"][1] / 2 else "E"


def box_metrics(run, pose, clouds, settings, workspace, rows):
    """Own points of every window frame in the pad box at ``pose``, the occlusion-clear frame and map points."""
    s = settings
    half = np.asarray(s["pad_box_m"]) / 2
    window = sorted(run.fusion + run.held_out)
    per_frame, counts, states = [], [], ""
    for observation in window:
        view = run.view(observation)
        points = int(box_mask(pose, sample(view, workspace, rows).xyz, s["tcp_offset_m"], half).sum())
        state = frame_state(view, pose, points, s, rows)
        counts.append(points)
        states += state
        per_frame.append(dict(observation=observation, box_points=points, state=state))
    map5, map2 = (
        int(box_mask(pose, read_ply_xyz(clouds / f"uniform_{v}mm.ply"), s["tcp_offset_m"], half).sum()) for v in (5, 2)
    )
    clear = next((i for i, c in enumerate(counts) if c >= s["min_points"]), None)
    blocked = states[:clear] if clear is not None else states
    cause = max(set(blocked), key=blocked.count) if blocked else ""
    return dict(
        window=[window[0], window[-1]],
        occlusion_clear=window[clear] if clear is not None else None,
        blocked_before=cause and STATES[cause],
        frames_with_points=round(sum(c >= s["min_points"] for c in counts) / len(counts), 2),
        max_frame_points=max(counts),
        map_5mm_points=map5,
        map_2mm_points=map2,
        states=states,
    ), per_frame


def clear_text(m):
    text = f"{m['occlusion_clear']}" if m["occlusion_clear"] is not None else "끝까지 없음"
    return text + (f" ({m['blocked_before']})" if m["blocked_before"] else "")


def annotate(row, label, settings, baseline_dir, raw_root, workspace, rows, target_row=None):
    s = settings
    raw = raw_root / row["raw_path"]
    with h5py.File(raw / "trajectory.h5") as h5:
        gripper = h5["observation/robot_state/gripper_position"][:]
    metadata = json.loads(Path(glob.glob(str(raw / "metadata_*.json"))[0]).read_text())
    run = FrameRun(row["frames_run"])
    ee = run.ee_poses
    tcp = ee[:, :3, 3] + ee[:, :3, 2] * s["tcp_offset_m"]
    closes = gripper_closes(gripper, s["close_above"], s["open_below"])
    target = label.get("target_close", closes[0][0])
    index = next(i for i, (a, b) in enumerate(closes) if a <= target < b)
    first_change = int(np.flatnonzero(np.abs(gripper - gripper[0]) > 0.025)[0])
    approach = int(np.flatnonzero(np.linalg.norm(tcp - tcp[0], axis=1) > s["approach_m"])[0])
    clouds = baseline_dir / row["id"] / "clouds"
    main, frames = box_metrics(run, ee[target], clouds, s, workspace, rows)
    per_frame = [dict(episode=row["id"], window="baseline", box="target", **f) for f in frames]
    flange_z = ee[:, 2, 3]
    close_rows = [
        dict(
            close=int(a),
            open=int(b) if b < len(gripper) else None,
            lift_cm=round(100 * float(flange_z[a:b].max() - flange_z[a]), 1),
            g_max=round(float(gripper[a:b].max()), 2),
        )
        for a, b in closes
    ]
    gap = target - first_change
    failures = []
    if index > 0 and label.get("first_attempt"):
        evidence = ", ".join(
            f"{c['close']}→{c['open']} 상승 {c['lift_cm']} cm, g {c['g_max']}" for c in close_rows[:index]
        )
        failures.append(f"재시도 {index}회: {label['first_attempt']} ({evidence})")
    if main["occlusion_clear"] is None:
        failures.append(
            f"관측 부족: 창 안 어느 프레임에도 패드 사이 점이 {s['min_points']}개 미만"
            f"(주로 {main['blocked_before']}), 지도 5/2 mm {main['map_5mm_points']}/"
            f"{main['map_2mm_points']}점"
        )
    mismatch = gap > s["window_mismatch_frames"]
    if mismatch:
        failures.append(f"창 불일치: 첫 그리퍼 변화 {first_change}, 목표 닫힘 {target}")
    # A: the target close against a window that ends just before it (relaxed rule: from the previous close's
    # reopening, g < open_below, to close_above at the target close minus 4). B: the first failed close against
    # the baseline window, which ends just before it.
    target_window = None
    if mismatch:
        start = close_rows[index - 1]["open"] if index > 0 else main["window"][0]
        target_window = dict(episode_index=int(row["episode_index"]), start=int(start), end=int(target) - 4)
    a = b = {}
    if target_row is not None:
        a, frames = box_metrics(
            FrameRun(target_row["frames_run"]),
            ee[target],
            Path(target_row["output"]) / row["id"] / "clouds",
            s,
            workspace,
            rows,
        )
        per_frame += [dict(episode=row["id"], window="target", box="target", **f) for f in frames]
    if index > 0 and label.get("first_attempt"):
        b, frames = box_metrics(run, ee[closes[0][0]], clouds, s, workspace, rows)
        per_frame += [dict(episode=row["id"], window="baseline", box="first_close", **f) for f in frames]
    return (
        dict(
            id=row["id"],
            task_index=int(row["task_index"]),
            episode_index=int(row["episode_index"]),
            task=row["task"],
            raw_path=row["raw_path"],
            lab=metadata["lab"],
            timestamp=metadata["timestamp"],
            success_label=metadata["success"],
            observations=len(gripper),
            stereo_calibration="SVO+보정 있음",
            approach_start=approach,
            first_change=first_change,
            first_close=closes[0][0],
            target_close=int(target),
            closes_before_target=index,
            closes=json.dumps(close_rows, ensure_ascii=False),
            window_start=main["window"][0],
            window_end=main["window"][1],
            target_after_first_change=int(gap),
            target=label["target"],
            holder=label["holder"],
            neighbours=label["neighbours"],
            part=label["part"],
            note=label.get("note", ""),
            grasp_point=json.dumps([round(float(v), 4) for v in tcp[target]]),
            occlusion_clear=main["occlusion_clear"],
            blocked_before=main["blocked_before"],
            window_frames_with_points=main["frames_with_points"],
            max_frame_points=main["max_frame_points"],
            map_5mm_points=main["map_5mm_points"],
            map_2mm_points=main["map_2mm_points"],
            frame_states=main["states"],
            failure="; ".join(failures) or "없음",
            uniform_map_failure="미판정(§8.3 3단계)",
            **{f"a_{k}": v for k, v in a.items()},
            **{f"b_{k}": v for k, v in b.items()},
        ),
        per_frame,
        target_window,
    )


def table_markdown(settings, rows):
    s = settings
    lines = [
        "# Scenario A · episode table (PLAN.md §8.1)",
        "",
        f"{len(rows)} completed baseline episodes. Grasp point = `panda_link8` + {s['tcp_offset_m']} m at the "
        f"target close; box between the pads = {' × '.join(f'{v * 1000:g}' for v in s['pad_box_m'])} mm "
        f"(link8 x × y (closing) × z). 접근 = TCP moved > {s['approach_m'] * 100:g} cm. 닫힘 g > "
        f"{s['close_above']}, 열림 g < {s['open_below']}. 가림 해제 = first window frame with ≥ "
        f"{s['min_points']} of its own points in the box. 센서 유효점 = 5 mm / 2 mm map points in the box.",
        "",
        "| 에피소드 | task_index | 원본 경로 | 촬영 시각 | 접근 / 첫 닫힘 / 목표 닫힘 | 입력 창 | 목표 | 파지 부분 | "
        "거치대 · 인접 도구 | 가림 해제 (이전 상태) | 센서 유효점 5/2 mm | 실패 유형과 근거 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        clear = clear_text(r)
        target = r["target"] + (f" · {r['note']}" if r["note"] else "")
        lines.append(
            f"| {r['id']} | {r['task_index']} | `{r['raw_path']}` | {r['timestamp']} | {r['approach_start']} / "
            f"{r['first_close']} / {r['target_close']} | {r['window_start']}–{r['window_end']} | {target} | "
            f"{r['part']} | {r['holder']} · {r['neighbours']} | {clear} | {r['map_5mm_points']}/"
            f"{r['map_2mm_points']} | {r['failure']} |"
        )
    mismatched = [r for r in rows if "a_window" in r or "b_window" in r]
    if mismatched:
        lines += [
            "",
            "## 창 불일치 에피소드 · A (목표 닫힘 직전 창)와 B (첫 시도 · 기존 창)",
            "",
            f"A: the target close against a re-run baseline whose window runs from the previous close's reopening "
            f"(g < {s['open_below']}; observation 16 when there is none) to the target close − 4. "
            "B: the box at the first failed close against the original window, which ends just before it.",
            "",
            "| 에피소드 | 목표 닫힘 | A 창 | A 가림 해제 | A 유효점 5/2 mm | 기존 창 유효점 5/2 mm | 첫 닫힘 | "
            "B 가림 해제 | B 유효점 5/2 mm |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in mismatched:
            a = {k[2:]: v for k, v in r.items() if k.startswith("a_")}
            b = {k[2:]: v for k, v in r.items() if k.startswith("b_")}
            a_cells = (
                (f"{a['window'][0]}–{a['window'][1]} | {clear_text(a)} | {a['map_5mm_points']}/{a['map_2mm_points']}")
                if a
                else "실행 안 함 | | "
            )
            b_cells = (
                f"{r['first_close']} | {clear_text(b)} | {b['map_5mm_points']}/{b['map_2mm_points']}"
                if b
                else f"{r['first_close']} | 해당 없음 | "
            )
            lines.append(
                f"| {r['id']} | {r['target_close']} | {a_cells} | {r['map_5mm_points']}/"
                f"{r['map_2mm_points']} | {b_cells} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", type=Path, default=Path("outputs/scenario_a/baseline_01"))
    parser.add_argument("--labels", type=Path, default=Path("configs/scenario_a_episode_labels.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/scenario_a/episode_table"))
    parser.add_argument(
        "--target-baseline",
        type=Path,
        help="Baseline run over target_windows.yaml (run_scenario_a_baseline.py --windows) for A",
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    labels = yaml.safe_load(args.labels.read_text())
    settings = labels["settings"]
    study = json.loads((args.baseline / "study.json").read_text())["config"]
    workspace, rows = study["baseline"]["roi"], study["baseline"]["mask_rows"]
    with (args.baseline / "episodes.csv").open() as stream:
        episodes = [r for r in csv.DictReader(stream) if r["status"] == "completed"]
    missing = {e["id"] for e in episodes} ^ set(labels["episodes"])
    if missing:
        raise ValueError(f"labels and completed episodes differ: {sorted(missing)}")
    target_rows = {}
    if args.target_baseline:
        with (args.target_baseline / "episodes.csv").open() as stream:
            target_rows = {
                r["id"]: dict(r, output=str(args.target_baseline))
                for r in csv.DictReader(stream)
                if r["status"] == "completed"
            }
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [
            pool.submit(
                annotate,
                e,
                labels["episodes"][e["id"]],
                settings,
                args.baseline,
                Path(study["raw_root"]),
                workspace,
                rows,
                target_rows.get(e["id"]),
            )
            for e in episodes
        ]
        results = [f.result() for f in futures]
    table = [r for r, _, _ in results]
    args.output.mkdir(parents=True, exist_ok=True)
    windows = {r["id"]: w for r, _, w in results if w}
    (args.output / "target_windows.yaml").write_text(yaml.safe_dump(windows, sort_keys=True))
    save_csv(args.output / "episodes.csv", table)
    save_csv(args.output / "per_frame.csv", [f for _, frames, _ in results for f in frames])
    save_json(
        args.output / "study.json",
        dict(settings=settings, baseline=str(args.baseline), labels=str(args.labels), states=STATES, episodes=table),
    )
    (args.output / "table.md").write_text(table_markdown(settings, table))
    print(f"{len(table)} episodes → {args.output}")


if __name__ == "__main__":
    main()
