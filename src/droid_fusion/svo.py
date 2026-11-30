"""Read the observed SVO1 -11 H.265 layout and verify its native frame timestamps."""

from dataclasses import dataclass
import os
from pathlib import Path
import struct

import cv2
import numpy as np


@dataclass
class SvoIndex:
    width: int
    height: int
    serial: str
    timestamp_ms: np.ndarray
    packets: tuple[tuple[int, int], ...]


def inspect_svo(path, expect_serial):
    size = path.stat().st_size
    if size < 320:
        raise ValueError(f"Truncated SVO recording {path}")
    with path.open("rb") as stream:
        version, width, height, serial = struct.unpack("<4i", stream.read(16))
        if version != -11 or str(serial) != expect_serial or not (320 <= width <= 4096 and 240 <= height <= 2304):
            raise ValueError(f"Unsupported SVO1 recording header or serial mismatch in {path}")
        stream.seek(-4, 2)
        count, = struct.unpack("<I", stream.read(4))
        footer = size - 4 - 16 * count
        if count < 1 or footer < 296 or count > 100_000:
            raise ValueError(f"Unsupported SVO1 index in {path}")
        stream.seek(footer)
        offsets = np.frombuffer(stream.read(count * 16), dtype="<u8").reshape(-1, 2)[:, 0].tolist()
        packets, times = [], []
        for i, (offset, next_offset) in enumerate(zip(offsets, offsets[1:] + [footer], strict=True)):
            if not 276 <= offset <= next_offset - 24:
                raise ValueError(f"Invalid SVO packet offset at index {i}")
            stream.seek(offset)
            frame, timestamp, _, length = struct.unpack("<IQII", stream.read(20))
            start = stream.read(6)
            valid_start = start[:4] == b"\x00\x00\x00\x01" and (i > 0 or start[4:] == b"\x40\x01")
            if frame != i or length < 6 or offset + 20 + length > next_offset or not valid_start:
                raise ValueError(f"Unsupported SVO H.265 frame at index {i}")
            times.append(timestamp // 1_000_000)
            packets.append((offset + 20, length))
    return SvoIndex(width, height, expect_serial, np.asarray(times, dtype=np.int64), tuple(packets))


def extract_hevc(path, index, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = sum(length for _, length in index.packets)
    if target.is_file() and target.stat().st_size == expected:
        return target
    temporary = target.with_name(f".{target.name}.{os.getpid()}.part")
    with path.open("rb") as stream, temporary.open("wb") as output:
        for offset, length in index.packets:
            stream.seek(offset)
            output.write(stream.read(length))
    temporary.replace(target)
    return target


def decode_frames(path, indices, expected_size=None):
    """Decode sequentially. Compressed seeking can be ambiguous around keyframes."""
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video with OpenCV FFmpeg: {path}")
        if expected_size and tuple(int(capture.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)) != expected_size:
            raise ValueError(f"Video {path} does not match calibrated resolution {expected_size}")
        rotation = capture.get(cv2.CAP_PROP_ORIENTATION_META)
        if rotation % 360:
            raise ValueError(f"Unsupported video rotation {rotation} for {path}")
        for index in range(max(indices) + 1):
            if not capture.grab():
                raise ValueError(f"Video {path} ended at frame {index}")
            if index in indices:
                success, frame = capture.retrieve()
                if not success:
                    raise ValueError(f"Cannot retrieve frame {index} from {path}")
                yield index, frame
    finally:
        capture.release()


def video_info(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video {path}")
        keys = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT,
                cv2.CAP_PROP_FPS, cv2.CAP_PROP_ORIENTATION_META, cv2.CAP_PROP_FOURCC)
        w, h, count, fps, rotation, codec = [capture.get(k) for k in keys]
        return {"size": [int(w), int(h)], "count": int(count), "container_fps": fps,
                "rotation_deg": rotation, "codec_fourcc": int(codec).to_bytes(4, "little").decode("ascii", "replace")}
    finally:
        capture.release()
