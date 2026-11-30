from struct import pack

import pytest

from droid_fusion.svo import extract_hevc, inspect_svo


def test_synthetic_svo_index_and_decode_payload_extraction(tmp_path):
    serial = "12345678"
    header = pack("<4i", -11, 1280, 720, int(serial)).ljust(276, b"\0")
    first = b"\0\0\0\1\x40\x01vps"
    second = b"\0\0\0\1\x02\x01frame"
    a = pack("<IQII", 0, 1_001_500_000, 3, len(first)) + first
    b = pack("<IQII", 1, 1_070_100_000, 0, len(second)) + second
    footer = pack("<QQQQI", len(header), 3, len(header)+len(a), 0, 2)
    path = tmp_path / "synthetic.svo"
    path.write_bytes(header + a + b + footer)
    index = inspect_svo(path, serial)
    assert index.timestamp_ms.tolist() == [1001, 1070]
    assert (index.width, index.height) == (1280, 720)
    assert extract_hevc(path, index, tmp_path / "synthetic.hevc").read_bytes() == first + second
    with pytest.raises(ValueError, match="serial mismatch"):
        inspect_svo(path, "87654321")
