"""Shared glTF 2.1 conformance fixtures (tests/fixtures/gltf-2.1, synced by
scripts/sync_gltf21_fixtures.py) against the Python playground loader.

Every manifest entry is loaded: valid files must load with the expected values,
invalid files must raise GltfLoadError containing the manifest's errorSubstring.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pygltflib")
sys.path.insert(0, str(Path(__file__).parent.parent / "playground"))

import gltf_loader as gl  # noqa: E402
from gltf_loader import GltfLoadError, flatten_scene, load_gltf  # noqa: E402

FIX = Path(__file__).parent / "fixtures" / "gltf-2.1"
MANIFEST = json.loads((FIX / "manifest.json").read_text())
ENTRIES = MANIFEST["files"]


def _raw(path: Path) -> dict:
    data = path.read_bytes()
    if data[:4] == b"glTF":
        return gl.parse_glb(data)[0]
    return json.loads(data)


def _tree(scene, idx):
    n = scene.nodes[idx]
    out = {"name": n.name}
    if n.mesh_index >= 0:
        prims = scene.mesh_primitives[n.mesh_index]
        out["mesh"] = {"vertexCount": sum(scene.meshes[i].num_vertices for i in prims)}
    if n.children:
        out["children"] = [_tree(scene, c) for c in n.children]
    return out


def _subset(expected, actual, path="$"):
    """Expected is a structural subset of actual (dict keys / equal-length lists)."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        for k, v in expected.items():
            assert k in actual, f"{path}.{k} missing"
            _subset(v, actual[k], f"{path}.{k}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(expected) == len(actual), f"{path}: {actual}"
        for i, (e, a) in enumerate(zip(expected, actual)):
            _subset(e, a, f"{path}[{i}]")
    else:
        assert expected == actual, f"{path}: {expected!r} != {actual!r}"


def _load(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_gltf(path)


def test_manifest_is_complete():
    on_disk = {p.relative_to(FIX).as_posix() for p in FIX.rglob("*") if p.is_file()
               and p.name not in ("manifest.json", "SOURCE_COMMIT")}
    assert on_disk == {e["file"] for e in ENTRIES}
    assert (FIX / "SOURCE_COMMIT").read_text().strip()


@pytest.mark.parametrize("entry", ENTRIES, ids=[e["file"] for e in ENTRIES])
def test_fixture(entry):
    path = FIX / entry["file"]
    exp = entry["expect"]
    if not entry["valid"]:
        with pytest.raises(GltfLoadError) as ei:
            _load(path)
        assert exp["errorSubstring"].lower() in str(ei.value).lower()
        return

    if path.suffix == ".bin":
        assert path.stat().st_size > 0   # raw buffer used as an alias target
        return
    raw_bytes = path.read_bytes()
    if raw_bytes[:4] == b"glTF":
        raw, chunks, ver = gl.parse_glb(raw_bytes)
        if "glbVersion" in exp:
            assert ver == exp["glbVersion"]
        if "chunkCount" in exp:
            assert len(chunks) == exp["chunkCount"]
        for ec, (ctype, enc, payload) in zip(exp.get("chunks", []), chunks):
            assert enc == ec["encoding"]
            if "length" in ec and payload is not None:
                assert len(payload) == ec["length"]
            if ec["type"] in ("JSON", "BIN"):
                assert ctype == (gl._CHUNK_JSON if ec["type"] == "JSON" else gl._CHUNK_BIN)
        bufs = gl.resolve_buffers(raw, chunks, ver, path.parent)
        for eb, buf in zip(exp.get("buffers", []), bufs):
            assert len(buf) == eb["length"]
    else:
        raw = json.loads(raw_bytes)

    if entry.get("role") == "support" and "meshes" not in exp and "sceneGraph" not in exp:
        # Support files (e.g. asset-d.gltf needs an alias for its buffer) are exercised via parents.
        if entry["file"].endswith(".glb"):
            _load(path)
        return

    scene = _load(path)
    flatten_scene(scene)

    for ei, em in enumerate(exp.get("meshes", [])):
        prims = scene.mesh_primitives[ei]
        mesh = scene.meshes[prims[0]]
        assert mesh.num_vertices == em["vertexCount"]
        if "indexCount" in em:
            assert mesh.num_indices == em["indexCount"]
        tol = em.get("tolerance", 1e-6)
        vb = np.frombuffer(mesh.vertex_data, dtype=np.float32).reshape(mesh.num_vertices, -1)
        for name, expected in em.get("decoded", {}).items():
            got = {"POSITION": vb[:, 0:3], "NORMAL": vb[:, 3:6], "TEXCOORD_0": vb[:, 6:8]}[name]
            np.testing.assert_allclose(got, np.array(expected), atol=tol)
        attrs = raw["meshes"][ei]["primitives"][0]["attributes"]
        for a in em.get("attributes", []):
            assert a in attrs
        for a in em.get("absentAttributes", []):
            assert a not in attrs
        if "attributes" in em or "absentAttributes" in em:
            assert 1 in mesh.texcoord_sets and 0 not in mesh.texcoord_sets

    for k, v in exp.get("nodeVisibility", {}).items():
        assert scene.nodes[int(k)].effective_visible == v, k
    if exp.get("animationIgnored"):
        assert scene.visibility_animations == []
    if "animation" in exp:
        assert len(scene.visibility_animations) == 1
        anim = scene.visibility_animations[0]
        assert exp["animation"]["target"] == f"/nodes/{anim['node']}/visible"
        assert [s["time"] for s in exp["animation"]["samples"]] == pytest.approx(list(anim["times"]))
        assert [s["visible"] for s in exp["animation"]["samples"]] == [bool(x) for x in anim["values"]]

    for k, m in exp.get("materials", {}).items():
        mat = scene.materials[int(k)]
        strength = mat.extensions.get("emissive_strength", {}).get("emissiveStrength", 1.0)
        if "emissiveStrength" in m:
            assert strength == m["emissiveStrength"]
        np.testing.assert_allclose(np.array(mat.emissive) * strength, m["effectiveEmissive"], atol=1e-6)

    if "uniqueIds" in exp:
        assert {u: v.pointer for u, v in scene.unique_ids.items()} == exp["uniqueIds"]
        assert all(v.obj is not None for v in scene.unique_ids.values())
        assert scene.unique_ids["rootNode"].obj is scene.nodes[0]

    if "shapeTypes" in exp:
        assert [s.type for s in scene.shapes] == exp["shapeTypes"]
    for k, bvexp in exp.get("boundingVolumes", {}).items():
        bv = scene.nodes[int(k)].bounding_volume
        assert bv.shape == bvexp["shape"] and scene.shapes[bv.shape].type == bvexp["type"]
        lo, hi = gl.bounding_volume_world_aabb(scene, int(k))
        assert np.all(hi > lo)

    if "defaultScene" in exp:
        assert scene.root_nodes == raw["scenes"][exp["defaultScene"]]["nodes"]

    if "sceneGraph" in exp:
        assert len(scene.root_nodes) == 1
        _subset(exp["sceneGraph"], _tree(scene, scene.root_nodes[0]))
    if "externalAssetInstances" in exp:
        assert sum(1 for n in scene.nodes if n.external_asset >= 0) == exp["externalAssetInstances"]

    if "images" in exp:
        pytest.importorskip("PIL")
        from PIL import features
        if not features.check("webp"):
            pytest.skip("Pillow without WebP")
        img = scene.materials[0].base_color_texture
        assert img is not None
        for want, got in zip(exp["images"][0]["texels"], img.reshape(-1, 4)):
            assert list(got) == want


def test_external_asset_instances_share_geometry_but_not_nodes():
    scene = _load(FIX / "external-assets" / "asset-a.gltf")
    meshes_before = len(scene.meshes)
    # Node A1 and A2 instantiate the same asset: distinct node copies, same GPU mesh indices.
    a1, a2 = scene.nodes[1], scene.nodes[2]
    b1_a, b1_b = scene.nodes[a1.children[0]], scene.nodes[a2.children[0]]
    assert b1_a is not b1_b and a1.children != a2.children
    assert meshes_before == len(scene.meshes)


def test_external_asset_cycle(tmp_path):
    for a, b in (("a", "b"), ("b", "a")):
        (tmp_path / f"{a}.gltf").write_text(json.dumps({
            "asset": {"version": "2.1"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "files": [{"uri": f"{b}.gltf", "mimeType": "model/gltf+json"}],
            "externalAssets": [{"file": 0}], "nodes": [{"externalAsset": 0}]}))
    with pytest.raises(GltfLoadError, match="cycle"):
        load_gltf(tmp_path / "a.gltf")


def test_external_asset_without_default_scene_attaches_nothing(tmp_path):
    (tmp_path / "child.gltf").write_text(json.dumps({
        "asset": {"version": "2.1"}, "nodes": [{"name": "orphan"}]}))
    (tmp_path / "p.gltf").write_text(json.dumps({
        "asset": {"version": "2.1"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "files": [{"uri": "child.gltf", "mimeType": "model/gltf+json"}],
        "externalAssets": [{"file": 0}], "nodes": [{"externalAsset": 0}]}))
    scene = load_gltf(tmp_path / "p.gltf")
    assert len(scene.nodes) == 1 and scene.nodes[0].children == []


def test_external_asset_transform_and_visibility_compose(tmp_path):
    (tmp_path / "child.gltf").write_text(json.dumps({
        "asset": {"version": "2.1"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point"}]}},
        "nodes": [{"translation": [1, 0, 0], "extensions": {"KHR_lights_punctual": {"light": 0}}}]}))
    (tmp_path / "p.gltf").write_text(json.dumps({
        "asset": {"version": "2.1", "minVersion": "2.1"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "files": [{"uri": "child.gltf", "mimeType": "model/gltf+json"}],
        "externalAssets": [{"file": 0}],
        "nodes": [{"translation": [0, 2, 0], "externalAsset": 0},
                  {"visible": False, "externalAsset": 0}]}))
    scene = load_gltf(tmp_path / "p.gltf")
    flatten_scene(scene)
    inst = scene.nodes[scene.nodes[0].children[0]]
    np.testing.assert_allclose(inst.world_transform[3, :3], [1, 2, 0])
    hidden = scene.nodes[scene.nodes[1].children[0]]
    assert inst.effective_visible and not hidden.effective_visible
    assert len(scene.lights) == 2 and [l.visible for l in scene.lights] == [True, False]


def test_accessor_component_types():
    import struct
    cases = {
        5124: ("<i", [-3, 7]), 5130: ("<d", [0.5, -2.0]), 5131: ("<e", [0.5, -2.0]),
    }
    for ct, (fmt, vals) in cases.items():
        data = b"".join(struct.pack(fmt, v) for v in vals)
        out = gl.decode_accessor(data, ct, "SCALAR", 2)
        np.testing.assert_allclose(out.reshape(-1), vals)
    with pytest.warns(UserWarning, match="64-bit"):
        out = gl.decode_accessor(struct.pack("<qQ", -5, 9), 5134, "SCALAR", 1)
    assert out[0, 0] == -5
    with pytest.warns(UserWarning, match="64-bit"):
        assert gl.decode_accessor(struct.pack("<Q", 9), 5135, "SCALAR", 1)[0, 0] == 9
    # strided VEC2 float16
    data = struct.pack("<eeee", 1, 2, 9, 9) + struct.pack("<eeee", 3, 4, 9, 9)
    out = gl.decode_accessor(data, 5131, "VEC2", 2, byte_stride=8)
    np.testing.assert_allclose(out, [[1, 2], [3, 4]])
