"""Read-only public GCS acquisition with bounded discovery and transfer accounting."""

from dataclasses import dataclass
from hashlib import sha256
import logging
import os
from pathlib import Path, PurePosixPath
import random
from urllib.parse import quote, urlsplit

import requests

from .droid_io import read_metadata

BUCKET = "gresearch"
ROOT = "robotics/droid_raw/1.0.1/"
API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
GCS = f"https://storage.googleapis.com/{BUCKET}/"
CALIB = "https://calib.stereolabs.com/?SN="
LOG = logging.getLogger(__name__)


def digest(path):
    with Path(path).open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    from hashlib import file_digest
    return file_digest(stream, "sha256").hexdigest()


@dataclass
class Object:
    name: str
    size: int


class PublicStore:
    def __init__(self, cache, budget_bytes, max_probes=50):
        self.cache = Path(cache)
        self.limit = budget_bytes
        self.max_probes = max_probes
        self.probes = 0
        self.transferred = 0
        self.files = {}
        self.http = requests.Session()

    def listing(self, prefix, limit=40, delimiter=None):
        if self.probes >= self.max_probes:
            raise ValueError(f"GCS discovery reached the {self.max_probes}-probe limit")
        self.probes += 1
        params = {"prefix": prefix, "maxResults": limit, "fields": "prefixes,items(name,size),nextPageToken"}
        if delimiter:
            params["delimiter"] = delimiter
        response = self.http.get(API, params=params, timeout=25)
        response.raise_for_status()
        value = response.json()
        return value.get("prefixes", []), [Object(item["name"], int(item["size"])) for item in value.get("items", [])]

    def object(self, obj, path):
        return self.download(GCS + quote(obj.name, safe="/"), path, obj.size, f"gs://{BUCKET}/{obj.name}")

    def download(self, url, path, size, uri=None):
        path = Path(path)
        uri = uri or url
        if size < 0:
            raise ValueError(f"Missing trustworthy content size for {uri}")
        status = "cached"
        if not path.is_file() or path.stat().st_size != size:
            if self.transferred + size > self.limit:
                raise ValueError(f"Download cap would be exceeded by {uri} ({size:,} bytes)")
            path.parent.mkdir(parents=True, exist_ok=True)
            pending = path.with_name(f".{path.name}.{os.getpid()}.part")
            try:
                with self.http.get(url, stream=True, timeout=(15, 60)) as response, pending.open("wb") as stream:
                    response.raise_for_status()
                    for chunk in response.iter_content(2**20):
                        self.transferred += len(chunk)
                        if self.transferred > self.limit or stream.tell() + len(chunk) > size:
                            raise ValueError(f"Response exceeded declared size or remaining budget for {uri}")
                        stream.write(chunk)
                if pending.stat().st_size != size:
                    raise ValueError(f"Transfer size differs from listing for {uri}")
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
            status = "downloaded"
        self.record(path, uri, status, size)
        return path

    def record(self, path, uri=None, status="local", size=None):
        path = Path(path)
        if path not in self.files:
            self.files[path] = {"path": str(path.resolve()), "uri": uri or path.resolve().as_uri(),
                                "size_bytes": size if size is not None else path.stat().st_size,
                                "status": status, "sha256": digest(path)}
            LOG.info("%s %s (%s bytes)", status, uri or path, self.files[path]["size_bytes"])
        return path

    def calibration(self, directory, serial, from_public):
        path = Path(directory) / f"SN{serial}.conf"
        url = CALIB + serial
        if path.exists():
            return self.record(path, url if from_public else None, "cached" if from_public else "local")
        leaf = self.http.head(url, allow_redirects=True, timeout=15)
        leaf.raise_for_status()
        length = leaf.headers.get("Content-Length")
        if length is not None and 0 < int(length) <= 64 * 1024:
            return self.download(url, path, int(length))
        # Some calibration endpoints omit size on HEAD. Read no more than 64 KiB.
        with self.http.get(url, stream=True, timeout=15) as response:
            response.raise_for_status()
            limit = min(64 * 1024, self.limit - self.transferred)
            content = response.raw.read(limit + 1, decode_content=True)
        self.transferred += len(content)
        if len(content) > limit or not content.startswith(b"["):
            raise ValueError(f"Invalid or oversized serial calibration from {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_name(f".{path.name}.{os.getpid()}.part")
        pending.write_bytes(content)
        pending.replace(path)
        return self.record(path, url, "downloaded")

    def candidates(self, seed, max_episodes, first=None):
        """Walk a bounded lab/success/date/episode hierarchy, with a validated cached preference."""
        seen = set()
        if first:
            prefix = parse_uri(first)
            seen.add(prefix)
            yield prefix
        rng = random.Random(seed)
        labs, _ = self.listing(ROOT, delimiter="/")
        rng.shuffle(labs)
        yielded = len(seen)
        for lab in labs:
            if yielded >= max_episodes:
                break
            dates, _ = self.listing(lab + "success/", 16, "/")
            rng.shuffle(dates)
            for date in dates[:2]:
                if yielded >= max_episodes:
                    break
                episodes, _ = self.listing(date, 10, "/")
                rng.shuffle(episodes)
                for prefix in episodes[:2]:
                    if prefix in seen or yielded >= max_episodes:
                        continue
                    yielded += 1
                    seen.add(prefix)
                    yield prefix

    def episode_metadata(self, prefix):
        _, objects = self.listing(prefix, 40)
        index = {item.name[len(prefix):]: item for item in objects}
        meta = [key for key in index if key.startswith("metadata_") and "/" not in key and key.endswith(".json")]
        if len(meta) != 1 or "trajectory.h5" not in index:
            raise ValueError(f"No unique native metadata and trajectory in gs://{BUCKET}/{prefix}")
        directory = self.cache / "episodes" / Path(*PurePosixPath(prefix[len(ROOT):]).parts)
        self.object(index[meta[0]], directory / meta[0])
        _, value = read_metadata(directory)
        if PurePosixPath(value.get("hdf5_path", "")).name != "trajectory.h5":
            raise ValueError("Native HDF5 path disagrees with metadata")
        self.object(index["trajectory.h5"], directory / "trajectory.h5")
        return directory, index

    def camera_inputs(self, episode, camera, index, explicit_calibration):
        """Prefer verified rectified MP4. An SVO verifies exact raw frame timestamps and calibration."""
        paths = [episode.stereo_path(camera), episode.svo_path(camera), episode.mono_path(camera)]
        if index is not None:
            for i, path in enumerate(paths):
                obj = index.get(path.relative_to(episode.directory).as_posix())
                if obj is not None and (i < 2 or not paths[0].exists()):
                    self.object(obj, path)
        for path in paths:
            if path.exists():
                self.record(path)
        calib = (self.record(explicit_calibration) if explicit_calibration else
                 self.calibration(episode.directory, camera.serial, index is not None))
        return calib


def parse_uri(uri):
    value = urlsplit(uri)
    if value.scheme != "gs" or value.netloc != BUCKET:
        raise ValueError(f"Expected gs://{BUCKET}/{ROOT}<episode>")
    prefix = value.path.strip("/") + "/"
    leaf = PurePosixPath(prefix[len(ROOT):]).parts
    if not prefix.startswith(ROOT) or len(leaf) != 4 or ".." in leaf or value.query or value.fragment:
        raise ValueError(f"Expected an episode under gs://{BUCKET}/{ROOT}<lab>/<status>/<date>/<episode>")
    return prefix
