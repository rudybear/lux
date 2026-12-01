//! Conformance tests: load every entry of the shared glTF 2.1 fixture manifest
//! (tests/fixtures/gltf-2.1, synced by scripts/sync_gltf21_fixtures.py) and
//! assert its expectations.

use crate::gltf21;
use crate::gltf_loader::{flatten_scene, load_gltf, GltfScene};
use serde_json::Value;
use std::path::PathBuf;

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("fixtures").join("gltf-2.1")
}

fn manifest() -> Value {
    serde_json::from_slice(&std::fs::read(fixtures_dir().join("manifest.json")).unwrap()).unwrap()
}

fn near(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn effective_visible(scene: &GltfScene, mut i: usize) -> bool {
    let mut guard = 0;
    loop {
        if !scene.nodes[i].visible {
            return false;
        }
        if scene.nodes[i].parent < 0 || guard > scene.nodes.len() {
            return true;
        }
        i = scene.nodes[i].parent as usize;
        guard += 1;
    }
}

fn graph_matches(scene: &GltfScene, idx: usize, exp: &Value, path: &str) {
    let n = &scene.nodes[idx];
    if let Some(name) = exp.get("name").and_then(|v| v.as_str()) {
        assert_eq!(n.name, name, "{}: node name", path);
    }
    if let Some(vc) = exp.get("mesh").and_then(|m| m.get("vertexCount")).and_then(|v| v.as_u64()) {
        assert!(n.mesh_index >= 0, "{}: expected a mesh", path);
        let (st, _) = scene.mesh_primitive_ranges[n.mesh_index as usize];
        assert_eq!(scene.meshes[st].vertices.len() as u64, vc, "{}: vertex count", path);
    }
    let kids = exp.get("children").and_then(|c| c.as_array()).cloned().unwrap_or_default();
    assert_eq!(n.children.len(), kids.len(), "{}: child count of {}", path, n.name);
    for (k, (&c, e)) in n.children.iter().zip(kids.iter()).enumerate() {
        graph_matches(scene, c, e, &format!("{}/{}[{}]", path, n.name, k));
    }
}

fn check_valid(file: &str, expect: &Value, scene: &mut GltfScene) {
    let path = fixtures_dir().join(file);
    let bytes = std::fs::read(&path).unwrap();
    flatten_scene(scene);

    // Container-level expectations.
    if gltf21::is_glb(&bytes) {
        let glb = gltf21::parse_glb(&bytes).unwrap();
        if let Some(v) = expect.get("glbVersion").and_then(|v| v.as_u64()) {
            assert_eq!(glb.version as u64, v, "{}: glbVersion", file);
        }
        if let Some(c) = expect.get("chunkCount").and_then(|v| v.as_u64()) {
            assert_eq!(glb.chunks.len() as u64, c, "{}: chunkCount", file);
        }
        for (i, ch) in expect.get("chunks").and_then(|c| c.as_array()).into_iter().flatten().enumerate() {
            let c = &glb.chunks[i];
            if let Some(t) = ch.get("type").and_then(|t| t.as_str()) {
                let want = match t {
                    "JSON" => gltf21::CHUNK_JSON,
                    "BIN" => gltf21::CHUNK_BIN,
                    hex => u32::from_str_radix(hex.trim_start_matches("0x"), 16).unwrap(),
                };
                assert_eq!(c.ty, want, "{}: chunk {} type", file, i);
            }
            if let Some(e) = ch.get("encoding").and_then(|v| v.as_u64()) {
                assert_eq!(c.encoding as u64, e, "{}: chunk {} encoding", file, i);
            }
            if let Some(l) = ch.get("length").and_then(|v| v.as_u64()) {
                assert_eq!(c.len as u64, l, "{}: chunk {} length", file, i);
            }
        }
        if let Some(m) = expect.get("mainJsonChunkIndex").and_then(|v| v.as_u64()) {
            let first_json = glb.chunks.iter().position(|c| c.ty == gltf21::CHUNK_JSON).unwrap();
            assert_eq!(first_json as u64, m, "{}: main JSON chunk index", file);
        }
    }

    // Meshes (by glTF mesh index -> first primitive).
    for (i, m) in expect.get("meshes").and_then(|m| m.as_array()).into_iter().flatten().enumerate() {
        let (st, cnt) = scene.mesh_primitive_ranges[i];
        assert!(cnt >= 1, "{}: mesh {} has no primitives", file, i);
        let mesh = &scene.meshes[st];
        if let Some(vc) = m.get("vertexCount").and_then(|v| v.as_u64()) {
            assert_eq!(mesh.vertices.len() as u64, vc, "{}: mesh {} vertexCount", file, i);
        }
        if let Some(ic) = m.get("indexCount").and_then(|v| v.as_u64()) {
            assert_eq!(mesh.indices.len() as u64, ic, "{}: mesh {} indexCount", file, i);
        }
        let tol = m.get("tolerance").and_then(|t| t.as_f64()).unwrap_or(1e-6);
        if let Some(dec) = m.get("decoded").and_then(|d| d.as_object()) {
            for (attr, rows) in dec {
                for (vi, row) in rows.as_array().unwrap().iter().enumerate() {
                    let got: Vec<f32> = match attr.as_str() {
                        "POSITION" => mesh.vertices[vi].position.to_vec(),
                        "NORMAL" => mesh.vertices[vi].normal.to_vec(),
                        "TEXCOORD_0" => mesh.vertices[vi].uv.to_vec(),
                        other => panic!("{}: unsupported decoded attribute {}", file, other),
                    };
                    for (c, want) in row.as_array().unwrap().iter().enumerate() {
                        assert!(
                            near(got[c] as f64, want.as_f64().unwrap(), tol),
                            "{}: {}[{}][{}] = {} want {}", file, attr, vi, c, got[c], want
                        );
                    }
                }
            }
        }
    }

    // Visibility (effective, after hierarchy).
    if let Some(v) = expect.get("nodeVisibility").and_then(|v| v.as_object()) {
        for (k, want) in v {
            let i: usize = k.parse().unwrap();
            assert_eq!(effective_visible(scene, i), want.as_bool().unwrap(), "{}: node {} visibility", file, i);
        }
    }

    // Materials: effective emissive.
    if let Some(mats) = expect.get("materials").and_then(|m| m.as_object()) {
        for (k, m) in mats {
            let mat = &scene.materials[k.parse::<usize>().unwrap()];
            if let Some(s) = m.get("emissiveStrength").and_then(|v| v.as_f64()) {
                assert!(near(mat.emissive_strength as f64, s, 1e-6), "{}: emissiveStrength", file);
            }
            if let Some(e) = m.get("effectiveEmissive").and_then(|v| v.as_array()) {
                for c in 0..3 {
                    let got = mat.emissive[c] as f64 * mat.emissive_strength as f64;
                    assert!(near(got, e[c].as_f64().unwrap(), 1e-5), "{}: effectiveEmissive[{}] = {}", file, c, got);
                }
            }
        }
    }

    // Images (WebP texels).
    for im in expect.get("images").and_then(|i| i.as_array()).into_iter().flatten() {
        let tex = scene.materials.iter().find_map(|m| m.base_color_image.as_ref()).expect("textured material");
        assert_eq!((tex.width as u64, tex.height as u64), (im["width"].as_u64().unwrap(), im["height"].as_u64().unwrap()));
        for (t, px) in im["texels"].as_array().unwrap().iter().enumerate() {
            for c in 0..4 {
                assert_eq!(tex.pixels[t * 4 + c] as u64, px[c].as_u64().unwrap(), "{}: texel {} comp {}", file, t, c);
            }
        }
    }

    // Unique IDs.
    if let Some(u) = expect.get("uniqueIds").and_then(|u| u.as_object()) {
        assert_eq!(scene.unique_ids.len(), u.len(), "{}: uniqueIds count", file);
        for (uid, ptr) in u {
            let got = scene.find_unique_id(uid).unwrap_or_else(|| panic!("{}: missing uid {}", file, uid));
            assert_eq!(got.pointer, ptr.as_str().unwrap());
        }
        // Typed lookups.
        if let Some(n) = scene.node_by_unique_id("child-a_1") {
            assert_eq!(n.name, "Child A");
        }
    }

    // Shapes / bounding volumes.
    if let Some(types) = expect.get("shapeTypes").and_then(|t| t.as_array()) {
        let got: Vec<&str> = scene.shapes.iter().map(|s| s.ty.as_str()).collect();
        let want: Vec<&str> = types.iter().map(|t| t.as_str().unwrap()).collect();
        assert_eq!(got, want, "{}: shape types", file);
    }
    if let Some(bvs) = expect.get("boundingVolumes").and_then(|b| b.as_object()) {
        for (k, bv) in bvs {
            let n = &scene.nodes[k.parse::<usize>().unwrap()];
            let got = n.bounding_volume.as_ref().unwrap_or_else(|| panic!("{}: node {} bounding volume", file, k));
            assert_eq!(got.shape as u64, bv["shape"].as_u64().unwrap());
            assert_eq!(scene.shapes[got.shape].ty, bv["type"].as_str().unwrap());
        }
    }

    // External assets.
    if let Some(g) = expect.get("sceneGraph") {
        graph_matches(scene, scene.root_nodes[0], g, "");
    }
    if let Some(n) = expect.get("externalAssetInstances").and_then(|v| v.as_u64()) {
        assert_eq!(scene.external_asset_instances as u64, n, "{}: externalAssetInstances", file);
    }
}

#[test]
fn shared_fixture_manifest() {
    let m = manifest();
    let files = m["files"].as_array().unwrap();
    assert!(files.len() >= 20);
    let (mut valid, mut invalid, mut skipped) = (0, 0, 0);
    for entry in files {
        let file = entry["file"].as_str().unwrap();
        let expect = &entry["expect"];
        let path = fixtures_dir().join(file);
        if !(file.ends_with(".gltf") || file.ends_with(".glb")) {
            skipped += 1; // raw data file (buffer), only referenced by others
            continue;
        }
        let res = load_gltf(&path);
        if entry["valid"].as_bool().unwrap() {
            if expect.get("note").is_some() {
                // Support file that is only loadable through a parent's alias.
                skipped += 1;
                assert!(res.is_err(), "{}: expected standalone load to fail (missing buffer)", file);
                continue;
            }
            let mut scene = res.unwrap_or_else(|e| panic!("{}: should load: {}", file, e));
            check_valid(file, expect, &mut scene);
            valid += 1;
        } else {
            let err = match res {
                Ok(_) => panic!("{}: should be refused", file),
                Err(e) => e,
            };
            let sub = expect["errorSubstring"].as_str().unwrap();
            assert!(err.to_lowercase().contains(&sub.to_lowercase()), "{}: error {:?} lacks {:?}", file, err, sub);
            invalid += 1;
        }
    }
    eprintln!("fixtures: {} valid, {} invalid, {} alias-only", valid, invalid, skipped);
    assert_eq!(valid + invalid + skipped, files.len());
}

#[test]
fn alias_redirects_missing_buffer() {
    let scene = load_gltf(&fixtures_dir().join("external-assets").join("asset-a-aliases.gltf")).unwrap();
    // Nested asset D's buffer asset-d.bin does not exist on disk; the alias supplies override.bin.
    assert_eq!(scene.meshes.len(), 1);
    assert_eq!(scene.meshes[0].vertices.len(), 3);
    assert!(scene.meshes[0].vertices[0].position.iter().any(|&c| c != 0.0));
}

#[test]
fn instances_share_geometry_but_have_distinct_nodes() {
    let scene = load_gltf(&fixtures_dir().join("external-assets").join("asset-a.gltf")).unwrap();
    // Instances of B (A1, A2) share one merged copy of B's meshes/materials.
    let n_inst = scene.external_asset_instances;
    assert_eq!(n_inst, 3);
    let b1_nodes: Vec<_> = scene.nodes.iter().enumerate().filter(|(_, n)| n.name == "Root Node B1").collect();
    assert_eq!(b1_nodes.len(), 2);
    assert_ne!(b1_nodes[0].0, b1_nodes[1].0);
    assert_ne!(b1_nodes[0].1.parent, b1_nodes[1].1.parent);
}

#[test]
fn float16_float64_int32_accessors_decode() {
    use serde_json::json;
    let h = |f: f32| -> [u8; 2] {
        // encode a few exactly-representable halves
        match f {
            x if x == 1.0 => 0x3C00u16.to_le_bytes(),
            x if x == -2.0 => 0xC000u16.to_le_bytes(),
            x if x == 0.5 => 0x3800u16.to_le_bytes(),
            _ => 0u16.to_le_bytes(),
        }
    };
    let mut bin = Vec::new();
    for f in [1.0f32, -2.0, 0.5, 0.0, 1.0, 0.5] {
        bin.extend_from_slice(&h(f)); // 3 x VEC2 half = 12 bytes
    }
    for d in [3.0f64, -4.5, 0.25] {
        bin.extend_from_slice(&d.to_le_bytes()); // 3 x f64 SCALAR = 24
    }
    for i in [7i32, -9, 100] {
        bin.extend_from_slice(&i.to_le_bytes()); // 3 x i32 = 12
    }
    for u in [5u64, 6, 7] {
        bin.extend_from_slice(&u.to_le_bytes()); // u64 = 24
    }
    let mut j = json!({
        "asset": {"version": "2.1", "minVersion": "2.1"},
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 12}, {"buffer": 0, "byteOffset": 12, "byteLength": 24},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 12}, {"buffer": 0, "byteOffset": 48, "byteLength": 24}],
        "accessors": [
            {"bufferView": 0, "componentType": 5131, "count": 3, "type": "VEC2"},
            {"bufferView": 1, "componentType": 5130, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5124, "count": 3, "type": "SCALAR"},
            {"bufferView": 3, "componentType": 5135, "count": 3, "type": "SCALAR"}]
    });
    let mut bufs = vec![gltf::buffer::Data(bin)];
    assert_eq!(gltf21::promote_extended_accessors(&mut j, &mut bufs), 4);
    let g = gltf::Gltf::from_slice_without_validation(&serde_json::to_vec(&j).unwrap()).unwrap();
    let accs: Vec<_> = g.document.accessors().collect();
    let get = |i: usize| gltf21::read_accessor_floats(&accs[i], &bufs).unwrap().0;
    assert_eq!(get(0), vec![1.0, -2.0, 0.5, 0.0, 1.0, 0.5]);
    assert_eq!(get(1), vec![3.0, -4.5, 0.25]);
    assert_eq!(get(2), vec![7.0, -9.0, 100.0]);
    assert_eq!(get(3), vec![5.0, 6.0, 7.0]);
    assert_eq!(gltf21::f16_to_f32(0x0001), 2f32.powi(-24)); // smallest subnormal
    assert!(gltf21::f16_to_f32(0x7C00).is_infinite());
}

#[test]
fn bounding_volume_aabb_is_conservative() {
    let scene = load_gltf(&fixtures_dir().join("shapes-bounding-volumes.gltf")).unwrap();
    let mut scene = scene;
    flatten_scene(&mut scene);
    let (mn, mx) = scene.node_bounding_aabb(0).unwrap();
    // box size [1,2,3] translated +0.5 in Y: x +-0.5, y [-0.5, 1.5], z +-1.5
    assert!((mn - glam::Vec3::new(-0.5, -0.5, -1.5)).abs().max_element() < 1e-5, "{:?}", mn);
    assert!((mx - glam::Vec3::new(0.5, 1.5, 1.5)).abs().max_element() < 1e-5, "{:?}", mx);
    // Sphere under non-uniform scale/rotation: AABB must contain the transformed centre +- 0 and be non-degenerate.
    let (smn, smx) = scene.node_bounding_aabb(1).unwrap();
    assert!((smx - smn).min_element() > 0.0);
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("lux_g21_{}_{}", tag, std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ext_doc(target: &str, extra: Value) -> Value {
    let mut j = serde_json::json!({
        "asset": {"version": "2.1", "minVersion": "2.1"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "files": [{"uri": target, "mimeType": "model/gltf+json"}],
        "externalAssets": [{"file": 0}],
        "nodes": [{"externalAsset": 0}]
    });
    if let (Some(o), Some(e)) = (j.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            o.insert(k.clone(), v.clone());
        }
    }
    j
}

#[test]
fn external_asset_cycle_is_refused() {
    let d = tmpdir("cycle");
    std::fs::write(d.join("a.gltf"), serde_json::to_vec(&ext_doc("b.gltf", Value::Null)).unwrap()).unwrap();
    std::fs::write(d.join("b.gltf"), serde_json::to_vec(&ext_doc("a.gltf", Value::Null)).unwrap()).unwrap();
    let err = load_gltf(&d.join("a.gltf")).err().expect("cycle must fail");
    assert!(err.contains("cycle"), "{}", err);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn nested_without_default_scene_attaches_nothing_and_lights_inherit_visibility() {
    let d = tmpdir("nested");
    // child.gltf has nodes but no `scene`: nothing attached.
    let child = serde_json::json!({"asset": {"version": "2.1", "minVersion": "2.1"},
        "scenes": [{"nodes": [0]}], "nodes": [{"name": "x"}]});
    std::fs::write(d.join("child.gltf"), serde_json::to_vec(&child).unwrap()).unwrap();
    // lit.gltf has a default scene with a point light node.
    let lit = serde_json::json!({"asset": {"version": "2.1", "minVersion": "2.1"},
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point"}]}},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "lamp", "translation": [0, 1, 0], "extensions": {"KHR_lights_punctual": {"light": 0}}}]});
    std::fs::write(d.join("lit.gltf"), serde_json::to_vec(&lit).unwrap()).unwrap();
    let parent = serde_json::json!({"asset": {"version": "2.1", "minVersion": "2.1"},
        "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
        "files": [{"uri": "child.gltf", "mimeType": "model/gltf+json"}, {"uri": "lit.gltf", "mimeType": "model/gltf+json"}],
        "externalAssets": [{"file": 0}, {"file": 1}],
        "nodes": [{"externalAsset": 0},
                  {"externalAsset": 1, "translation": [5, 0, 0]},
                  {"externalAsset": 1, "visible": false}]});
    std::fs::write(d.join("parent.gltf"), serde_json::to_vec(&parent).unwrap()).unwrap();
    let mut scene = load_gltf(&d.join("parent.gltf")).unwrap();
    assert!(scene.nodes[0].children.is_empty(), "no default scene -> nothing attached");
    assert_eq!(scene.lights.len(), 2, "one light per instance");
    flatten_scene(&mut scene);
    let vis: Vec<bool> = scene.lights.iter().map(|l| l.visible).collect();
    assert_eq!(vis, vec![true, false], "hidden instance parent hides its nested light");
    assert!((scene.lights[0].position - glam::Vec3::new(5.0, 1.0, 0.0)).length() < 1e-5, "nested transforms compose");
    let _ = std::fs::remove_dir_all(&d);
}
