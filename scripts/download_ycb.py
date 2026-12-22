"""Download the YCB object meshes (the lab's object set) for the harder simulation scenarios.

Fetches the Google-scanner 16k-vertex textured meshes (``google_16k``) of every object in the official index
(https://ycb-benchmarks.s3.amazonaws.com/data/objects.json). Objects without ``google_16k`` fall back to the
Berkeley TSDF mesh (``berkeley_processed``). Layout under --data:

  <object>/google_16k/{textured.obj, textured.mtl, texture_map.png, nontextured.ply, ...}
  ycb_download.json     per object: source archive, bytes, sha256, mesh used

Archives are extracted with tarfile's ``data`` filter (no absolute paths, links or devices) and deleted afterwards.
Objects already extracted are skipped, so the command resumes. 25 of the 103 indexed objects have no public mesh
at all (e.g. 001_chips_can, 023_wine_glass, 039_key, 049_small_clamp, 076_timer); they are listed as missing.
The meshes are CC BY 4.0 (Calli et al., 2015).
"""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://ycb-benchmarks.s3.amazonaws.com/data"
KINDS = ("google_16k", "berkeley_processed")  # preferred first


def session(jobs):
    http = requests.Session()
    adapter = HTTPAdapter(pool_connections=jobs, pool_maxsize=jobs, max_retries=3)
    http.mount("https://", adapter)
    return http


def url(name, kind):
    folder = "google" if kind.startswith("google") else "berkeley"
    return f"{BASE}/{folder}/{name}_{kind}.tgz"


def fetch(http, name, data):
    for kind in KINDS:  # an extracted folder is only moved into place once complete
        if (data / name / kind).is_dir():
            return dict(object=name, kind=kind, skipped=True)
    for kind in KINDS:
        head = http.head(url(name, kind), timeout=60)
        if head.status_code != 200:
            continue
        with tempfile.TemporaryDirectory(dir=data) as tmp:
            archive = Path(tmp) / "a.tgz"
            digest = hashlib.sha256()
            with http.get(url(name, kind), stream=True, timeout=120) as r:
                r.raise_for_status()
                with archive.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        digest.update(chunk)
            out = Path(tmp) / "x"
            with tarfile.open(archive) as tar:
                tar.extractall(out, filter="data")
            src = out / name / kind
            if not src.is_dir():  # e.g. 076_timer: the google_16k archive is empty
                continue
            (data / name).mkdir(parents=True, exist_ok=True)
            shutil.rmtree(data / name / kind, ignore_errors=True)
            shutil.move(src, data / name / kind)
            return dict(
                object=name, kind=kind, url=url(name, kind), bytes=archive.stat().st_size, sha256=digest.hexdigest()
            )
    return dict(object=name, kind=None, error="no public mesh (google_16k/berkeley_processed missing or empty)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sim" / "ycb")
    parser.add_argument("--objects", nargs="*", help="object names (default: the whole official index)")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    http = session(args.jobs)
    names = args.objects or http.get(f"{BASE}/objects.json", timeout=60).json()["objects"]
    manifest_path = args.data / "ycb_download.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for row in pool.map(lambda n: fetch(http, n, args.data), names):
            if not row.get("skipped") or row["object"] not in manifest:
                manifest[row["object"]] = {k: v for k, v in row.items() if k != "skipped"}
            print(f"{row['object']:32s} {row.get('kind')} {'(kept)' if row.get('skipped') else row.get('bytes', '')}")
    manifest_path.write_text(json.dumps(dict(sorted(manifest.items())), indent=1))
    missing = [n for n, r in manifest.items() if not r.get("kind")]
    total = sum(r.get("bytes", 0) for r in manifest.values())
    print(f"{len(manifest)} objects, {total / 2**20:.0f} MiB downloaded, missing: {missing or 'none'}")


if __name__ == "__main__":
    main()
