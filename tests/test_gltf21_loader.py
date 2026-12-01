"""Tests for glTF 2.1 (draft) loading in the Python playground loader.

Covers GLBv2/GLBv3 containers, buffer.chunk, chunkEncoding refusal, minVersion
gating, node visibility, emissive strength, quantized attributes, texcoord gaps.
"""

import json
import struct
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygltflib")
sys.path.insert(0, str(Path(__file__).parent.parent / "playground"))

import gltf_loader as gl  # noqa: E402
from gltf_loader import GltfLoadError, load_gltf, flatten_scene  # noqa: E402

JSON_T, BIN_T = 0x4E4F534A, 0x004E4942


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def build_glb2(doc, bin_blob=None):
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    out = struct.pack("<II", len(j), JSON_T) + j
    if bin_blob is not None:
        b = bin_blob + b"\0" * (-len(bin_blob) % 4)
        out += struct.pack("<II", len(b), BIN_T) + b
    return struct.pack("<III", 0x46546C67, 2, 12 + len(out)) + out


def build_glb3(chunks):
    """chunks: list of (type, encoding, payload). Pads to 8 (padding not in length)."""
    body = b""
    for i, (t, e, p) in enumerate(chunks):
        body += struct.pack("<IIQ", t, e, len(p)) + p
        if i != len(chunks) - 1:
            body += b"\0" * (-len(body) % 8)
    hdr = struct.pack("<IIQ", 0x46546C67, 3, 16 + len(body))
    return hdr + body


def jchunk(doc):
    return (JSON_T, 0, json.dumps(doc).encode())


def write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return p


def tri_doc(min_version="2.1", **extra):
    """One triangle: POSITION float vec3 in buffer 0 chunk 1."""
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [{}],
        "buffers": [{"byteLength": 36}],
        "bufferViews": [{"buffer": 0, "byteLength": 36}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}],
    }
    if min_version:
        doc["asset"]["minVersion"] = min_version
    doc.update(extra)
    return doc


POS = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype=np.float32).tobytes()


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------

def test_version_compare_numeric():
    assert gl.version_at_least("2.1", (2, 1))
    assert gl.version_at_least("2.10", (2, 1))
    assert gl.version_at_least("3.0", (2, 1))
    assert not gl.version_at_least("2.0", (2, 1))
    assert not gl.version_at_least(None, (2, 1))
    assert not gl.version_at_least("garbage", (2, 1))


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

def test_glb2_unchanged(tmp_path):
    s = load_gltf(write(tmp_path, "a.glb", build_glb2(tri_doc(None), POS)))
    assert s.meshes[0].num_vertices == 3
    v = np.frombuffer(s.meshes[0].vertex_data, dtype=np.float32).reshape(3, 8)
    assert v[1, 0] == 1.0 and v[2, 1] == 1.0


def test_glb3_implicit_buffer0_with_padding(tmp_path):
    doc = tri_doc()
    data = build_glb3([jchunk(doc), (BIN_T, 0, POS)])  # JSON length is not a multiple of 8
    s = load_gltf(write(tmp_path, "a.glb", data))
    assert s.meshes[0].num_vertices == 3


def test_glb3_buffer_chunk_multiple_bins_and_leading_unknown_chunk(tmp_path):
    other = np.array([9, 9, 9, 8, 8, 8, 7, 7, 7], dtype=np.float32).tobytes()
    doc = tri_doc()
    doc["buffers"] = [{"byteLength": 36, "chunk": 3}, {"byteLength": 36, "chunk": 2}]
    doc["bufferViews"][0]["buffer"] = 1  # position data lives in chunk 2
    data = build_glb3([
        (0x12345678, 0, b"xyz"),      # non-JSON chunk before the main JSON
        jchunk(doc),
        (BIN_T, 0, POS),              # chunk 2
        (BIN_T, 0, other + b"pad"),   # chunk 3 (longer than buffer is allowed)
    ])
    s = load_gltf(write(tmp_path, "a.glb", data))
    v = np.frombuffer(s.meshes[0].vertex_data, dtype=np.float32).reshape(3, 8)
    assert v[1, 0] == 1.0


def test_glb3_buffer_can_reference_json_chunk(tmp_path):
    doc = tri_doc()
    doc["buffers"] = [{"byteLength": 36, "chunk": 1}, {"byteLength": 4, "chunk": 0}]
    gltf = gl.parse_glb(build_glb3([jchunk(doc), (BIN_T, 0, POS)]))[1]
    raw = doc
    bufs = gl.resolve_buffers(raw, gltf, 3, tmp_path)
    assert bufs[0] == POS and bufs[1] == json.dumps(doc).encode()


def test_glb3_unknown_encoding_main_json_refused(tmp_path):
    data = build_glb3([(JSON_T, 7, b"{}")])
    with pytest.raises(GltfLoadError, match="unknown chunk encoding"):
        load_gltf(write(tmp_path, "a.glb", data))


def test_glb3_unknown_encoding_other_chunk_refused_only_when_used(tmp_path):
    doc = tri_doc()
    doc["buffers"] = [{"byteLength": 36, "chunk": 1}]
    data = build_glb3([jchunk(doc), (BIN_T, 5, b"compressed")])
    with pytest.raises(GltfLoadError, match="unknown chunk encoding"):
        load_gltf(write(tmp_path, "a.glb", data))
    # unused unknown-encoding chunk is fine
    doc2 = tri_doc()
    doc2["buffers"] = [{"byteLength": 36, "chunk": 1}]
    data2 = build_glb3([jchunk(doc2), (BIN_T, 0, POS), (BIN_T, 5, b"junk")])
    assert load_gltf(write(tmp_path, "b.glb", data2)).meshes[0].num_vertices == 3


def test_glb3_implicit_requires_bin_at_chunk1(tmp_path):
    data = build_glb3([jchunk(tri_doc()), (0x12345678, 0, POS)])
    with pytest.raises(GltfLoadError, match="not a BIN"):
        load_gltf(write(tmp_path, "a.glb", data))


def test_glb3_msb_lengths_refused():
    bad = struct.pack("<IIQ", 0x46546C67, 3, 1 << 63)
    with pytest.raises(GltfLoadError):
        gl.parse_glb(bad)
    chunk = struct.pack("<IIQ", JSON_T, 0, (1 << 63) | 2) + b"{}"
    with pytest.raises(GltfLoadError):
        gl.parse_glb(struct.pack("<IIQ", 0x46546C67, 3, 16 + len(chunk)) + chunk)


def test_missing_chunk_reference_refused(tmp_path):
    doc = tri_doc()
    doc["buffers"] = [{"byteLength": 36, "chunk": 9}]
    with pytest.raises(GltfLoadError, match="missing chunk"):
        load_gltf(write(tmp_path, "a.glb", build_glb3([jchunk(doc), (BIN_T, 0, POS)])))


def test_gltf_json_with_data_uri(tmp_path):
    import base64
    doc = tri_doc()
    doc["buffers"] = [{"byteLength": 36, "uri": "data:application/octet-stream;base64," + base64.b64encode(POS).decode()}]
    s = load_gltf(write(tmp_path, "a.gltf", json.dumps(doc).encode()))
    assert s.meshes[0].num_vertices == 3


# ---------------------------------------------------------------------------
# Visibility
# ---------------------------------------------------------------------------

def _vis_doc(min_version, nodes):
    doc = tri_doc(min_version)
    doc["nodes"] = nodes
    doc["scenes"] = [{"nodes": [0]}]
    doc["buffers"] = [{"byteLength": 36, "chunk": 1}]
    return doc


def _draws(tmp_path, doc, name="v.glb"):
    s = load_gltf(write(tmp_path, name, build_glb3([jchunk(doc), (BIN_T, 0, POS)])))
    return s, flatten_scene(s)


def test_core_visible_gated_by_min_version(tmp_path):
    nodes = [{"mesh": 0, "visible": False}]
    _, d = _draws(tmp_path, _vis_doc("2.1", nodes))
    assert d == []
    _, d = _draws(tmp_path, _vis_doc(None, nodes), "b.glb")
    assert len(d) == 1                       # ignored without minVersion >= 2.1
    _, d = _draws(tmp_path, _vis_doc("2.0", nodes), "c.glb")
    assert len(d) == 1
    _, d = _draws(tmp_path, _vis_doc("2.10", nodes), "d.glb")
    assert d == []


def test_khr_node_visibility_always_works(tmp_path):
    nodes = [{"mesh": 0, "extensions": {"KHR_node_visibility": {"visible": False}}}]
    _, d = _draws(tmp_path, _vis_doc(None, nodes))
    assert d == []


def test_visibility_inherited_from_ancestors(tmp_path):
    nodes = [
        {"children": [1], "visible": False},
        {"children": [2]},
        {"mesh": 0},
    ]
    s, d = _draws(tmp_path, _vis_doc("2.1", nodes))
    assert d == []
    assert [n.effective_visible for n in s.nodes] == [False, False, False]
    # KHR form on the ancestor
    nodes[0] = {"children": [1], "extensions": {"KHR_node_visibility": {"visible": False}}}
    _, d = _draws(tmp_path, _vis_doc(None, nodes), "b.glb")
    assert d == []
    # visible parent, hidden leaf sibling only hides the leaf
    nodes = [{"children": [1, 2]}, {"mesh": 0, "visible": False}, {"mesh": 0}]
    _, d = _draws(tmp_path, _vis_doc("2.1", nodes), "c.glb")
    assert len(d) == 1


def test_visible_animation_parsed(tmp_path):
    times = np.array([0.0, 1.0], dtype=np.float32).tobytes()
    vals = bytes([1, 0, 0, 0])
    blob = POS + times + vals
    doc = _vis_doc("2.1", [{"mesh": 0}])
    doc["buffers"] = [{"byteLength": len(blob), "chunk": 1}]
    doc["bufferViews"] = [
        {"buffer": 0, "byteOffset": 0, "byteLength": 36},
        {"buffer": 0, "byteOffset": 36, "byteLength": 8},
        {"buffer": 0, "byteOffset": 44, "byteLength": 2},
    ]
    doc["accessors"] += [
        {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR"},
        {"bufferView": 2, "componentType": 5121, "count": 2, "type": "SCALAR"},
    ]
    doc["animations"] = [{
        "samplers": [{"input": 1, "output": 2, "interpolation": "STEP"}],
        "channels": [{"sampler": 0, "target": {"node": 0, "path": "visible"}}],
    }]
    s = load_gltf(write(tmp_path, "a.glb", build_glb3([jchunk(doc), (BIN_T, 0, blob)])))
    assert len(s.visibility_animations) == 1
    a = s.visibility_animations[0]
    assert a["node"] == 0 and list(a["values"]) == [True, False]


# ---------------------------------------------------------------------------
# Emissive strength
# ---------------------------------------------------------------------------

def _mat_scene(tmp_path, min_version, material):
    doc = tri_doc(min_version)
    doc["materials"] = [material]
    doc["buffers"] = [{"byteLength": 36, "chunk": 1}]
    return load_gltf(write(tmp_path, "m.glb", build_glb3([jchunk(doc), (BIN_T, 0, POS)])))


def test_core_emissive_strength_gated(tmp_path):
    s = _mat_scene(tmp_path, "2.1", {"emissiveFactor": [1, 0, 0], "emissiveStrength": 5.0})
    assert s.materials[0].extensions["emissive_strength"]["emissiveStrength"] == 5.0
    s = _mat_scene(tmp_path, "2.0", {"emissiveStrength": 5.0})
    assert "emissive_strength" not in s.materials[0].extensions
    s = _mat_scene(tmp_path, None, {"emissiveStrength": 5.0})
    assert "emissive_strength" not in s.materials[0].extensions


def test_khr_emissive_strength_same_state(tmp_path):
    s = _mat_scene(tmp_path, None, {"extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 3.0}}})
    assert s.materials[0].extensions["emissive_strength"]["emissiveStrength"] == 3.0


def test_engine_emissive_wiring(tmp_path):
    pytest.importorskip("wgpu")
    import engine
    s = _mat_scene(tmp_path, "2.1", {"emissiveStrength": 4.0})
    path = tmp_path / "m.glb"
    sd = engine._load_gltf_scene(str(path))
    assert sd.materials[0].emissive_strength == 4.0


# ---------------------------------------------------------------------------
# Quantized attributes / texcoord gaps
# ---------------------------------------------------------------------------

def _attr_doc(min_version, attrs_spec, blob, extensions_used=None, material=None):
    """attrs_spec: {name: (componentType, type, count, normalized, bytes)}; laid out sequentially."""
    views, accs, attrs, off, data = [], [], {}, 0, b""
    for name, (ct, typ, count, norm, raw) in attrs_spec.items():
        raw = raw + b"\0" * (-len(raw) % 4)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw)})
        a = {"bufferView": len(views) - 1, "componentType": ct, "count": count, "type": typ}
        if norm:
            a["normalized"] = True
        accs.append(a)
        attrs[name] = len(accs) - 1
        off += len(raw)
        data += raw
    doc = {
        "asset": {"version": "2.0", **({"minVersion": min_version} if min_version else {})},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": attrs, "material": 0}]}],
        "materials": [material or {}],
        "buffers": [{"byteLength": len(data), "chunk": 1}],
        "bufferViews": views, "accessors": accs,
    }
    if extensions_used:
        doc["extensionsUsed"] = extensions_used
    return doc, data


def _load(tmp_path, doc, data):
    return load_gltf(write(tmp_path, "q.glb", build_glb3([jchunk(doc), (BIN_T, 0, data)])))


def test_quantized_int16_non_normalized_by_value(tmp_path):
    pos = np.array([[0, 0, 0], [100, -200, 300], [1, 2, 3]], dtype=np.int16)
    doc, data = _attr_doc("2.1", {"POSITION": (5122, "VEC3", 3, False, pos.tobytes())}, None)
    v = np.frombuffer(_load(tmp_path, doc, data).meshes[0].vertex_data, dtype=np.float32).reshape(3, 8)
    assert v[1, 0] == 100.0 and v[1, 1] == -200.0 and v[1, 2] == 300.0


def test_quantized_normalized_formulas(tmp_path):
    pos = np.zeros((3, 3), dtype=np.float32)
    nrm = np.array([[127, -128, 0]] * 3, dtype=np.int8)
    uv = np.array([[0, 65535], [32768, 0], [65535, 65535]], dtype=np.uint16)
    doc, data = _attr_doc("2.1", {
        "POSITION": (5126, "VEC3", 3, False, pos.tobytes()),
        "NORMAL": (5120, "VEC3", 3, True, nrm.tobytes()),
        "TEXCOORD_0": (5123, "VEC2", 3, True, uv.tobytes()),
    }, None)
    v = np.frombuffer(_load(tmp_path, doc, data).meshes[0].vertex_data, dtype=np.float32).reshape(3, 8)
    assert v[0, 3] == pytest.approx(1.0) and v[0, 4] == pytest.approx(-1.0)  # max(-128/127,-1) = -1
    assert v[0, 7] == pytest.approx(1.0) and v[1, 6] == pytest.approx(32768 / 65535)


def test_quantized_uint8_tangent_and_khr_mesh_quantization(tmp_path):
    pos = np.zeros((3, 3), dtype=np.int8)
    tan = np.array([[255, 0, 0, 255]] * 3, dtype=np.uint8)
    doc, data = _attr_doc(None, {
        "POSITION": (5120, "VEC3", 3, False, pos.tobytes()),
        "TANGENT": (5121, "VEC4", 3, True, tan.tobytes()),
    }, None, extensions_used=["KHR_mesh_quantization"])
    m = _load(tmp_path, doc, data).meshes[0]
    assert m.has_tangents and m.vertex_stride == 48
    v = np.frombuffer(m.vertex_data, dtype=np.float32).reshape(3, 12)
    assert v[0, 8] == pytest.approx(1.0) and v[0, 11] == pytest.approx(1.0)


def test_strided_quantized_positions(tmp_path):
    # 3 vertices, VEC3 int16 with stride 8
    raw = b"".join(struct.pack("<hhhh", i, i * 2, i * 3, 0) for i in range(3))
    doc, data = _attr_doc("2.1", {"POSITION": (5122, "VEC3", 3, False, raw)}, None)
    doc["bufferViews"][0]["byteStride"] = 8
    v = np.frombuffer(_load(tmp_path, doc, data).meshes[0].vertex_data, dtype=np.float32).reshape(3, 8)
    assert list(v[2, :3]) == [2.0, 4.0, 6.0]


def test_texcoord_gap_does_not_crash_or_misassign(tmp_path):
    pos = np.zeros((3, 3), dtype=np.float32)
    uv1 = np.array([[0.25, 0.5]] * 3, dtype=np.float32)
    doc, data = _attr_doc("2.1", {
        "POSITION": (5126, "VEC3", 3, False, pos.tobytes()),
        "TEXCOORD_1": (5126, "VEC2", 3, False, uv1.tobytes()),
    }, None, material={"emissiveTexture": {"index": 0, "texCoord": 1}})
    s = _load(tmp_path, doc, data)
    m = s.meshes[0]
    assert sorted(m.texcoord_sets) == [1]
    v0 = np.frombuffer(m.vertex_data, dtype=np.float32).reshape(3, 8)
    assert (v0[:, 6:8] == 0).all()  # set 0 absent -> zeros, not set 1
    assert s.materials[0].tex_coords == {"emissive": 1}
    swapped = gl.mesh_vertex_data_for_material(m, s.materials[0])
    v1 = np.frombuffer(swapped, dtype=np.float32).reshape(3, 8)
    assert v1[0, 6] == 0.25 and v1[0, 7] == 0.5
    # material on set 0 keeps vertex data unchanged
    s.materials[0].tex_coords = {"emissive": 0}
    assert gl.mesh_vertex_data_for_material(m, s.materials[0]) == m.vertex_data


def test_color_gap_ignored(tmp_path):
    pos = np.zeros((3, 3), dtype=np.float32)
    col = np.ones((3, 4), dtype=np.uint8) * 255
    doc, data = _attr_doc("2.1", {
        "POSITION": (5126, "VEC3", 3, False, pos.tobytes()),
        "COLOR_1": (5121, "VEC4", 3, True, col.tobytes()),
    }, None)
    assert _load(tmp_path, doc, data).meshes[0].num_vertices == 3


# ---------------------------------------------------------------------------
# WebP
# ---------------------------------------------------------------------------

def _webp_bytes():
    PIL = pytest.importorskip("PIL.Image")
    import io
    buf = io.BytesIO()
    try:
        PIL.new("RGBA", (2, 2), (10, 20, 30, 255)).save(buf, "WEBP", lossless=True)
    except Exception:
        pytest.skip("Pillow without WebP support")
    return buf.getvalue()


def test_webp_plain_source_decodes_when_21(tmp_path):
    wp = _webp_bytes()
    blob = POS + wp
    doc = tri_doc("2.1")
    doc["buffers"] = [{"byteLength": len(blob), "chunk": 1}]
    doc["bufferViews"] = [{"buffer": 0, "byteLength": 36},
                          {"buffer": 0, "byteOffset": 36, "byteLength": len(wp)}]
    doc["images"] = [{"bufferView": 1, "mimeType": "image/webp"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    s = load_gltf(write(tmp_path, "w.glb", build_glb3([jchunk(doc), (BIN_T, 0, blob)])))
    img = s.materials[0].base_color_texture
    assert img.shape == (2, 2, 4) and tuple(img[0, 0]) == (10, 20, 30, 255)


def test_undecodable_webp_gives_placeholder_and_warning(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    fake = b"RIFF\x04\x00\x00\x00WEBPjunk"
    blob = POS + fake
    doc = tri_doc("2.1")
    doc["buffers"] = [{"byteLength": len(blob), "chunk": 1}]
    doc["bufferViews"] = [{"buffer": 0, "byteLength": 36},
                          {"buffer": 0, "byteOffset": 36, "byteLength": len(fake)}]
    doc["images"] = [{"bufferView": 1}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    with pytest.warns(UserWarning, match="WebP"):
        s = load_gltf(write(tmp_path, "w.glb", build_glb3([jchunk(doc), (BIN_T, 0, blob)])))
    assert s.materials[0].base_color_texture.shape == (4, 4, 4)


def _light_doc(min_version, nodes, scene_nodes=(0,)):
    doc = _vis_doc(min_version, nodes)
    doc["scenes"] = [{"nodes": list(scene_nodes)}]
    doc["extensions"] = {"KHR_lights_punctual": {"lights": [
        {"type": "point", "name": "a"}, {"type": "point", "name": "b"}]}}
    return doc


def test_lights_on_hidden_nodes_suppressed(tmp_path):
    L = lambda i, **kw: {"extensions": {"KHR_lights_punctual": {"light": i}}, **kw}
    nodes = [
        {"children": [1, 2], "visible": False},   # hidden parent
        L(0),                                      # light a: hidden via ancestor
        L(1),                                      # light b also referenced below
        {"children": [4]},
        L(1),                                      # light b visible via visible node
    ]
    nodes[0]["children"] = [1]
    nodes[3] = L(1)
    nodes = [nodes[0], nodes[1], {"mesh": 0}, nodes[3]]
    s, _ = _draws(tmp_path, _light_doc("2.1", nodes, (0, 3)))
    assert [l.visible for l in s.lights] == [False, True]
    # core `visible` is gated: ignored without minVersion >= 2.1
    s, _ = _draws(tmp_path, _light_doc(None, nodes, (0, 3)), "b.glb")
    assert [l.visible for l in s.lights] == [True, True]
    # KHR_node_visibility always applies
    k = [{"children": [1], "extensions": {"KHR_node_visibility": {"visible": False}}}, L(0)]
    s, _ = _draws(tmp_path, _light_doc(None, k), "c.glb")
    assert [l.visible for l in s.lights] == [False, True]  # b unreferenced stays
