"""Turn the downloaded YCB meshes (scripts/download_ycb.py) into MuJoCo-ready assets for the harder scenarios.

Per object with a ``google_16k`` scan, under --out/<object>/:
  collision/NNN.obj   convex pieces from CoACD (MuJoCo collides every mesh as its convex hull, so concave objects such
                      as the bowl, mug, plate or clamps need a decomposition to be graspable at their rims/handles)
  surface.npy         float32 (N, 3) dense true surface samples, about one per ``--spacing`` (1 mm) on the scan — the
                      ground truth that the box-only scenario-A sim got from box faces
  asset.json          extents (oriented bounding box), area, volume, mass, hull count, shape tags (thin, flat, ...)
The visual mesh stays the textured scan (data/sim/ycb/<object>/google_16k/textured.obj + texture_map.png), so the
stereo pair sees the real YCB texture. Coordinates are the scan's own frame in metres.

CPU only (CoACD is a CPU library). Objects already converted are skipped; --force redoes them.

    uv run --group sim python scripts/prepare_ycb_assets.py --jobs 12
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def tags(extents):
    """Shape tags from sorted OBB extents (m): thin = smallest side < 2 cm (hard for a 2-finger gripper lying flat),
    flat = thin and both other sides > 6 cm, long = longest side > 3 × middle, small = longest side < 4 cm,
    wide = middle side > 8.5 cm (the Robotiq 2F-85 stroke)."""
    a, b, c = sorted(extents)
    out = []
    if a < 0.02:
        out.append("thin")
        if b > 0.06:
            out.append("flat")
    if c > 3 * b:
        out.append("long")
    if c < 0.04:
        out.append("small")
    if b > 0.085:
        out.append("wide")
    return out


def convert(name, ycb, out, spacing, threshold, max_hulls, density, force):
    import coacd
    import trimesh

    src = ycb / name / "google_16k"
    dst = out / name
    if (dst / "asset.json").is_file() and not force:
        return dict(object=name, skipped=True)
    t0 = time.perf_counter()
    mesh = trimesh.load(src / "textured.obj", force="mesh", process=False)
    geometry = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(
        coacd.Mesh(geometry.vertices, geometry.faces),
        threshold=threshold,
        max_convex_hull=max_hulls,
        preprocess_mode="auto",
        seed=0,
    )
    (dst / "collision").mkdir(parents=True, exist_ok=True)
    for old in (dst / "collision").glob("*.obj"):
        old.unlink()
    hull_volume = 0.0
    kept = 0
    for vertices, faces in parts:
        hull = trimesh.Trimesh(vertices, faces).convex_hull
        if hull.volume < 1e-9:  # degenerate (MuJoCo rejects coplanar hulls)
            continue
        hull.export(dst / "collision" / f"{kept:03d}.obj")
        hull_volume += hull.volume
        kept += 1
    count = max(1000, int(geometry.area / spacing**2))
    surface, _ = trimesh.sample.sample_surface_even(geometry, count, radius=spacing * 0.7, seed=0)
    np.save(dst / "surface.npy", surface.astype(np.float32))
    obb = geometry.bounding_box_oriented
    extents = np.asarray(obb.primitive.extents, dtype=float)
    volume = float(geometry.volume) if geometry.is_watertight else hull_volume
    info = dict(
        object=name,
        visual=str((src / "textured.obj").relative_to(ROOT)),
        texture=str((src / "texture_map.png").relative_to(ROOT)),
        extents_m=sorted(extents.round(4).tolist()),
        obb_transform=obb.primitive.transform.round(6).tolist(),
        bounds_m=geometry.bounds.round(4).tolist(),
        centroid_m=geometry.centroid.round(4).tolist(),
        area_m2=round(float(geometry.area), 6),
        volume_m3=round(volume, 8),
        watertight=bool(geometry.is_watertight),
        hulls=kept,
        hull_volume_m3=round(hull_volume, 8),
        mass_kg=round(float(np.clip(volume * density, 0.02, 1.5)), 4),
        surface_points=len(surface),
        tags=tags(extents),
        seconds=round(time.perf_counter() - t0, 1),
    )
    (dst / "asset.json").write_text(json.dumps(info, indent=1))
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ycb", type=Path, default=ROOT / "data" / "sim" / "ycb")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "sim" / "ycb_mj")
    parser.add_argument("--objects", nargs="*")
    parser.add_argument("--spacing", type=float, default=0.001, help="true surface sample spacing (m)")
    parser.add_argument("--threshold", type=float, default=0.03, help="CoACD concavity threshold")
    parser.add_argument("--max-hulls", type=int, default=32)
    parser.add_argument("--density", type=float, default=500.0, help="kg/m³ for the mass (clipped to 0.02–1.5 kg)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    names = args.objects or sorted(p.parent.name for p in args.ycb.glob("*/google_16k"))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [
            pool.submit(
                convert, n, args.ycb, args.out, args.spacing, args.threshold, args.max_hulls, args.density, args.force
            )
            for n in names
        ]
        for f in futures:
            row = f.result()
            if row.get("skipped"):
                row = json.loads((args.out / row["object"] / "asset.json").read_text())
            else:
                print(
                    f"{row['object']:28s} hulls {row['hulls']:3d}  extents {row['extents_m']}  {row['tags']}  "
                    f"{row['seconds']} s",
                    flush=True,
                )
            rows.append(row)
    index = {r["object"]: {k: r[k] for k in ("extents_m", "mass_kg", "hulls", "tags", "watertight")} for r in rows}
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(rows)} objects → {args.out / 'index.json'}")


if __name__ == "__main__":
    main()
