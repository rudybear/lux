"""render_harness / dynamic_splat_gltf accept GLBv2 and GLBv3 via the shared parser."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "playground"))

from playground.dynamic_splat_gltf import _read_glb  # noqa: E402

JSON_T, BIN_T = 0x4E4F534A, 0x004E4942


def _doc(n=2):
    return {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"mode": 0, "attributes": {
            "POSITION": 0, "_ROTATION": 1, "_SCALE": 2, "_OPACITY": 3}}]}],
        "buffers": [{"byteLength": n * 48}],
    }


def _splat(n=2):
    pos = np.arange(n * 3, dtype=np.float32)
    rot = np.tile(np.array([0, 0, 0, 1], np.float32), n)
    scl = np.full(n * 3, -2.0, np.float32)
    opa = np.full(n, 1.0, np.float32)
    blobs = [pos, rot, scl, opa]
    comps = [("VEC3", 3), ("VEC4", 4), ("VEC3", 3), ("SCALAR", 1)]
    bin_blob, views, accs, off = b"", [], [], 0
    for i, (b, (t, c)) in enumerate(zip(blobs, comps)):
        raw = b.tobytes()
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        accs.append({"bufferView": i, "componentType": 5126, "count": n, "type": t})
        bin_blob += raw
        off += len(raw)
    doc = _doc(n)
    doc["bufferViews"], doc["accessors"] = views, accs
    doc["buffers"] = [{"byteLength": len(bin_blob)}]
    return doc, bin_blob


def _glb2(doc, b):
    j = json.dumps(doc).encode(); j += b" " * (-len(j) % 4)
    out = struct.pack("<II", len(j), JSON_T) + j + struct.pack("<II", len(b), BIN_T) + b
    return struct.pack("<III", 0x46546C67, 2, 12 + len(out)) + out


def _glb3(doc, b):
    j = json.dumps(doc).encode()
    body = struct.pack("<IIQ", JSON_T, 0, len(j)) + j
    body += b"\0" * (-len(body) % 8)
    body += struct.pack("<IIQ", BIN_T, 0, len(b)) + b
    return struct.pack("<IIQ", 0x46546C67, 3, 16 + len(body)) + body


@pytest.mark.parametrize("builder", [_glb2, _glb3])
def test_dynamic_splat_reader_accepts_v2_and_v3(tmp_path, builder):
    doc, b = _splat()
    p = tmp_path / "s.glb"
    p.write_bytes(builder(doc, b))
    gltf, bin_data = _read_glb(p)
    assert gltf["asset"]["version"] == "2.0"
    assert bytes(bin_data[:len(b)]) == b


@pytest.mark.parametrize("builder", [_glb2, _glb3])
def test_load_splat_glb_accepts_v2_and_v3(tmp_path, builder):
    pytest.importorskip("wgpu")
    from render_harness import load_splat_glb
    doc, b = _splat()
    p = tmp_path / "s.glb"
    p.write_bytes(builder(doc, b))
    assert load_splat_glb(p)["num_splats"] == 2


def test_no_duplicate_glb_parsers():
    for f in ("playground/render_harness.py", "playground/dynamic_splat_gltf.py"):
        assert "0x46546C67" not in (ROOT / f).read_text()
