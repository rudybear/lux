# glTF 2.1 (draft) loading support

Pinned draft: KhronosGroup/glTF `draft-2.1` @ 895b1e2. Implemented in all four loaders
(C++ `playground_cpp/src/gltf21.{h,cpp}`, Rust `playground_rust/src/gltf21.rs`,
Python `playground/gltf_loader.py`, Web `playground_web/src/glb.ts`).

## Supported
- GLBv2 and GLBv3 containers: u64 lengths, 8-byte aligned chunks (padding not counted), multiple JSON/BIN chunks,
  non-JSON chunks before the main JSON, `buffer.chunk`, implicit buffer 0 -> chunk 1 (BIN).
  Unknown `chunkEncoding`: main JSON refuses the file; other chunks refuse only when a buffer uses them.
  u64 length with MSB set is refused. No encodings are decoded.
- `asset.minVersion` compared numerically (major, then minor; "2.10" > "2.1"; "2.0" fails).
- Gated on minVersion >= 2.1: core `node.visible`, `material.emissiveStrength`. Extension forms
  (`KHR_node_visibility`, `KHR_materials_emissive_strength`) always apply and map to the same state.
- Effective visibility = own AND all ancestors (hidden subtree draws skipped; transforms still computed;
  lights/cameras unaffected). RT instance lists, splats and KHR_lights_punctual lights follow the same rule (a light shared by several nodes
  stays on if any carrying node is visible; unreferenced lights stay on). Lights follow animated `visible` only in C++
  `flattenScene`; GPU light buffers are populated at load, so callers must re-run `populateLightsFromGltf`.
- Quantized int8/uint8/int16/uint16 POSITION/NORMAL/TANGENT/TEXCOORD (normalized or not) converted to float on load.
  Lenient: done regardless of minVersion / KHR_mesh_quantization.
- TEXCOORD_n/COLOR_n gaps do not crash; the single UV slot uses the set the material's textures reference,
  else TEXCOORD_0, else the lowest present.
- WebP without `EXT_texture_webp`: Web (createImageBitmap), Rust (`image` crate), Python (Pillow, optional),
  C++ (optional libwebp via CMake, `LUX_HAVE_WEBP`; Android/iOS not linked). Otherwise warning + placeholder/empty texture.
- Animation `visible` (STEP): parsed in C++ (`visibilityTracks`, `applyVisibilityAnimation`), Rust (counted, warned),
  Python (`visibility_animations`); none of the playgrounds has a node animation player, so it is not played. Web: not parsed.

## Per-engine notes
- C++: pre-pass in front of unmodified cgltf; GLBv3 -> `cgltf_parse` on main JSON + buffers from chunks. Hidden splats get opacity 0 at load.
- Rust: the `gltf` crate only sees the main JSON; buffers are supplied manually. Hidden-node lights are skipped in `populate_lights_from_gltf` (default light still added if none remain).
- Python: `flatten_scene` now emits all primitives of multi-primitive meshes. `render_harness.py` and
  `dynamic_splat_gltf.py` now use the shared GLBv2/v3 parser (`read_glb_json_and_buffer0`).
- Web: accessors read from the referenced buffer with `byteStride`; splats skipped when all owner nodes hidden.

## Phase 2 support matrix

Conformance: `tests/fixtures/gltf-2.1/` (synced by `scripts/sync_gltf21_fixtures.py`, source commit in
`SOURCE_COMMIT`) is loaded entry-by-entry by every engine (pytest `test_gltf21_fixtures.py`, cargo
`gltf21_fixtures_test`, C++ `gltf21_test`, Web `npm run test:glb`).

| Feature | C++ | Rust | Python | Web |
| --- | --- | --- | --- | --- |
| External assets (`files` uri / data URL / bufferView, `aliases`, cycle + depth guard) | yes | yes | yes | yes |
| Per-node distinct instances of nested default scene (transform/visibility/lights compose) | yes | yes | yes | yes |
| Shared geometry across instances | CPU/GPU mesh+material shared; RT bakes world-space (no BLAS sharing) | CPU shared; RT bakes (no BLAS sharing) | shared meshes/materials | GPU meshes/materials shared |
| `shapes`, `node.boundingVolume` + conservative world AABB | yes (+wireframe helper, no overlay) | yes | yes | yes (+ wireframe overlay toggle) |
| Frustum culling with bounding volumes | engine has none | engine has none | none | engine has none |
| `uniqueIds` uid -> object lookup | yes (+ ImGui tree) | yes | yes | yes |
| float16 / float64 / int32 accessors | yes | yes | yes | yes |
| int64 / uint64 accessors | float + warning | float + warning | float + warning | float + warning |
| fp16/f64/normalized splat attributes | yes | yes | harness + dynamic splats | yes |

Semantics: nested asset with no scenes/default scene attaches nothing (top-level orphan fallback unchanged);
aliases apply only to the nested asset they are declared for and resolve in the declaring parent; embedded
(data URL / bufferView) assets resolve relative URIs against the parent's base; each unique file is loaded once;
cycles raise "cycle". Invalid documents raise: externalAsset together with mesh, forbidden/empty uid characters,
unresolvable uid pointers, bounding-volume shapes other than box/sphere.

Gaps: splats inside nested assets are ignored (C++/Rust/Web warn or skip); external image *files* unsupported in
C++; sparse overrides ignored for the new component types; nested uniqueIds are not exposed (per-asset namespace);
no BLAS instancing in the RT renderers (would need shader/SBT changes untestable here); no debug overlay in C++/Rust
(no line pipeline).

## Known gaps / out of scope
Sparse accessors for
vertex attributes, per-texture `texCoord` mixing (one UV slot in all engines), COLOR_n in materials, chunk-encoding decoders.
