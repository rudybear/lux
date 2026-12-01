//! glTF 2.1 (draft) support helpers used by `gltf_loader`.
//!
//! The `gltf` crate (v1) only understands GLBv2 and glTF 2.0 core. This module
//! is a pre-pass that:
//!   * parses the GLB container (GLBv2 and GLBv3) ourselves and hands the
//!     `gltf` crate only the main JSON (buffers/images are resolved here);
//!   * resolves `buffer.chunk` / the implicit "buffer 0 -> chunk 1" rule and
//!     refuses unknown `chunkEncoding` values;
//!   * parses `asset.minVersion` and gates the 2.1 core properties
//!     (`node.visible`, `material.emissiveStrength`) on it;
//!   * decodes images itself with the `image` crate (adds WebP);
//!   * reads vertex accessors of any component type (quantized attributes).

use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

pub const GLB_MAGIC: &[u8; 4] = b"glTF";
pub const CHUNK_JSON: u32 = 0x4E4F534A;
pub const CHUNK_BIN: u32 = 0x004E4942;

#[derive(Debug, Clone, Copy)]
pub struct Chunk {
    pub ty: u32,
    pub encoding: u32,
    pub start: usize,
    pub len: usize,
}

/// A parsed GLB container: chunk table over the original bytes.
#[derive(Debug, Clone)]
pub struct Glb {
    pub version: u32,
    pub chunks: Vec<Chunk>,
}

fn rd_u32(d: &[u8], o: usize) -> Option<u32> {
    d.get(o..o + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}
fn rd_u64(d: &[u8], o: usize) -> Option<u64> {
    d.get(o..o + 8).map(|b| {
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        u64::from_le_bytes(a)
    })
}

pub fn is_glb(data: &[u8]) -> bool {
    data.len() >= 4 && &data[0..4] == GLB_MAGIC
}

/// Parse the GLB chunk table (GLBv2 or GLBv3). Unknown chunk encodings are not
/// rejected here (only when the chunk is used); see [`Container::chunk_bytes`].
pub fn parse_glb(data: &[u8]) -> Result<Glb, String> {
    if !is_glb(data) {
        return Err("not a GLB file (bad magic)".into());
    }
    let version = rd_u32(data, 4).ok_or("truncated GLB header")?;
    let mut chunks = Vec::new();
    match version {
        2 => {
            let total = rd_u32(data, 8).ok_or("truncated GLB header")? as usize;
            if total > data.len() {
                return Err(format!("GLB declares {} bytes but file has {}", total, data.len()));
            }
            let mut off = 12usize;
            while off + 8 <= total {
                let len = rd_u32(data, off).unwrap() as usize;
                let ty = rd_u32(data, off + 4).unwrap();
                let start = off + 8;
                let end = start.checked_add(len).ok_or("GLB chunk length overflow")?;
                if end > total {
                    return Err("GLB chunk exceeds file length".into());
                }
                chunks.push(Chunk { ty, encoding: 0, start, len });
                off = (end + 3) & !3;
            }
        }
        3 => {
            let total = rd_u64(data, 8).ok_or("truncated GLBv3 header")?;
            if total >> 63 != 0 {
                return Err("GLBv3 length has most significant bit set".into());
            }
            let total = usize::try_from(total).map_err(|_| "GLBv3 length too large")?;
            if total > data.len() {
                return Err(format!("GLBv3 declares {} bytes but file has {}", total, data.len()));
            }
            let mut off = 16usize;
            while off + 16 <= total {
                let ty = rd_u32(data, off).unwrap();
                let encoding = rd_u32(data, off + 4).unwrap();
                let len = rd_u64(data, off + 8).unwrap();
                if len >> 63 != 0 {
                    return Err("GLBv3 chunkLength has most significant bit set".into());
                }
                let len = usize::try_from(len).map_err(|_| "GLBv3 chunk too large")?;
                let start = off + 16;
                let end = start.checked_add(len).ok_or("GLBv3 chunk length overflow")?;
                if end > total {
                    return Err("GLBv3 chunk exceeds file length".into());
                }
                chunks.push(Chunk { ty, encoding, start, len });
                off = end.checked_add(7).ok_or("GLBv3 chunk overflow")? & !7;
            }
        }
        v => return Err(format!("unsupported GLB container version {}", v)),
    }
    Ok(Glb { version, chunks })
}

/// A loaded glTF file: raw bytes, optional GLB chunk table, and the main JSON.
pub struct Container {
    pub data: Vec<u8>,
    pub glb: Option<Glb>,
    /// Parsed main JSON (after `normalize_json`).
    pub json: Value,
    /// True when `normalize_json` changed the JSON and it must be re-serialised
    /// before handing it to the `gltf` crate.
    pub json_patched: bool,
}

impl Container {
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, String> {
        let (glb, json_bytes): (Option<Glb>, &[u8]) = if is_glb(&data) {
            let glb = parse_glb(&data)?;
            let main = glb
                .chunks
                .iter()
                .find(|c| c.ty == CHUNK_JSON)
                .ok_or("GLB has no JSON chunk")?;
            if main.encoding != 0 {
                return Err(format!(
                    "main glTF JSON chunk has unknown chunk encoding (chunkEncoding 0x{:08X}); refusing to load",
                    main.encoding
                ));
            }
            let (s, l) = (main.start, main.len);
            (Some(glb), &data[s..s + l])
        } else {
            (None, &data[..])
        };
        let mut json: Value =
            serde_json::from_slice(json_bytes).map_err(|e| format!("invalid glTF JSON: {}", e))?;
        let json_patched = normalize_json(&mut json);
        Ok(Container { data, glb, json, json_patched })
    }

    /// Bytes handed to `gltf::Gltf::from_slice_without_validation` (JSON only).
    pub fn json_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(&self.json).unwrap_or_default()
    }

    /// Payload of chunk `index`; refuses chunks with an unknown encoding.
    pub fn chunk_bytes(&self, index: usize) -> Result<&[u8], String> {
        let glb = self.glb.as_ref().ok_or("buffer references a GLB chunk but file is not a GLB")?;
        let c = glb
            .chunks
            .get(index)
            .ok_or_else(|| format!("buffer references missing GLB chunk {}", index))?;
        if c.encoding != 0 {
            return Err(format!(
                "GLB chunk {} has unknown chunk encoding (chunkEncoding 0x{:08X}); refusing to use it",
                index, c.encoding
            ));
        }
        Ok(&self.data[c.start..c.start + c.len])
    }
}

/// Make the JSON digestible by the `gltf` crate. Currently: textures that only
/// carry `EXT_texture_webp.source` get a core `source` so the typed parser
/// (which requires it) accepts them. Returns true if anything changed.
pub fn normalize_json(json: &mut Value) -> bool {
    let mut changed = false;
    if let Some(textures) = json.get_mut("textures").and_then(|t| t.as_array_mut()) {
        for t in textures {
            if t.get("source").is_none() {
                let src = t
                    .get("extensions")
                    .and_then(|e| e.get("EXT_texture_webp"))
                    .and_then(|w| w.get("source"))
                    .cloned();
                if let Some(s) = src {
                    t["source"] = s;
                    changed = true;
                }
            }
        }
    }
    changed
}

// ---------------------------------------------------------------------------
// Versions and gated core properties
// ---------------------------------------------------------------------------

/// Parse "major[.minor]" into numeric components ("2.10" -> (2, 10)).
pub fn parse_version(s: &str) -> Option<(u32, u32)> {
    let mut it = s.trim().split('.');
    let major = it.next()?.parse::<u32>().ok()?;
    let minor = match it.next() {
        Some(m) => m.parse::<u32>().ok()?,
        None => 0,
    };
    if it.next().is_some() {
        return None;
    }
    Some((major, minor))
}

/// `asset.minVersion >= 2.1` (numeric comparison).
pub fn min_version_at_least_2_1(json: &Value) -> bool {
    json.get("asset")
        .and_then(|a| a.get("minVersion"))
        .and_then(|v| v.as_str())
        .and_then(parse_version)
        .map_or(false, |v| v >= (2, 1))
}

fn uses_extension(json: &Value, name: &str) -> bool {
    json.get("extensionsUsed")
        .and_then(|e| e.as_array())
        .map_or(false, |a| a.iter().any(|v| v.as_str() == Some(name)))
}

/// Per-node *own* visibility. Core `visible` is honoured only when
/// minVersion >= 2.1; the `KHR_node_visibility` extension is always honoured.
/// Both map to the same state (AND-combined).
pub fn own_node_visibility(json: &Value) -> Vec<bool> {
    let core = min_version_at_least_2_1(json);
    json.get("nodes")
        .and_then(|n| n.as_array())
        .map(|nodes| {
            nodes
                .iter()
                .map(|n| {
                    let c = !core || n.get("visible").and_then(|v| v.as_bool()).unwrap_or(true);
                    let e = n
                        .get("extensions")
                        .and_then(|e| e.get("KHR_node_visibility"))
                        .and_then(|k| k.get("visible"))
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    c && e
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Per-node effective visibility (own `visible` AND all ancestors).
pub fn effective_node_visibility(json: &Value) -> Vec<bool> {
    let nodes = match json.get("nodes").and_then(|n| n.as_array()) {
        Some(n) => n,
        None => return Vec::new(),
    };
    let own = own_node_visibility(json);
    let mut eff = own.clone();
    // Top-down propagation from every node; guarded against cycles.
    let mut has_parent = vec![false; nodes.len()];
    for n in nodes {
        for c in n.get("children").and_then(|c| c.as_array()).into_iter().flatten() {
            if let Some(ci) = c.as_u64().map(|x| x as usize) {
                if ci < has_parent.len() {
                    has_parent[ci] = true;
                }
            }
        }
    }
    let mut seen = vec![false; nodes.len()];
    let mut stack: Vec<(usize, bool)> = (0..nodes.len()).filter(|&i| !has_parent[i]).map(|i| (i, true)).collect();
    while let Some((i, parent_vis)) = stack.pop() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        eff[i] = own[i] && parent_vis;
        for c in nodes[i].get("children").and_then(|c| c.as_array()).into_iter().flatten() {
            if let Some(ci) = c.as_u64().map(|x| x as usize) {
                if ci < nodes.len() {
                    stack.push((ci, eff[i]));
                }
            }
        }
    }
    eff
}

/// Count animation channels that target node visibility (core `visible`
/// target path, or KHR_animation_pointer to `.../visible`).
pub fn count_visibility_animation_channels(json: &Value) -> usize {
    let mut n = 0;
    for a in json.get("animations").and_then(|a| a.as_array()).into_iter().flatten() {
        for c in a.get("channels").and_then(|c| c.as_array()).into_iter().flatten() {
            let t = match c.get("target") {
                Some(t) => t,
                None => continue,
            };
            let path = t.get("path").and_then(|p| p.as_str()).unwrap_or("");
            let ptr = t
                .get("extensions")
                .and_then(|e| e.get("KHR_animation_pointer"))
                .and_then(|k| k.get("pointer"))
                .and_then(|p| p.as_str())
                .unwrap_or("");
            if path == "visible" || ptr.ends_with("/visible") {
                n += 1;
            }
        }
    }
    n
}

/// Core `material.emissiveStrength` (gated on minVersion >= 2.1).
pub fn core_emissive_strength(json: &Value, material_index: usize) -> Option<f32> {
    if !min_version_at_least_2_1(json) {
        return None;
    }
    json.get("materials")?
        .get(material_index)?
        .get("emissiveStrength")?
        .as_f64()
        .map(|v| v as f32)
}

// ---------------------------------------------------------------------------
// Buffers and images
// ---------------------------------------------------------------------------

fn b64_val(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a') as u32 + 26),
        b'0'..=b'9' => Some((c - b'0') as u32 + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        if c == b'=' || c == b'\n' || c == b'\r' || c == b' ' {
            continue;
        }
        let v = b64_val(c).ok_or("invalid base64 character")?;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Load the bytes behind a `uri` (data URI or relative file).
pub fn load_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let comma = rest.find(',').ok_or("malformed data URI")?;
        let (meta, payload) = (&rest[..comma], &rest[comma + 1..]);
        if meta.ends_with(";base64") {
            base64_decode(payload)
        } else {
            Ok(percent_decode(payload).into_bytes())
        }
    } else {
        let p = base.map(|b| b.join(percent_decode(uri))).unwrap_or_else(|| percent_decode(uri).into());
        std::fs::read(&p).map_err(|e| format!("failed to read '{}': {}", p.display(), e))
    }
}

/// Data redirected by a file object's `aliases` (spec "File References"):
/// the resolved bytes of the alias target plus the base its own relative URIs
/// resolve against.
#[derive(Debug, Clone)]
pub struct AliasTarget {
    pub bytes: Vec<u8>,
    pub base: Option<PathBuf>,
    /// Identity used for cycle detection / caching.
    pub identity: String,
}

/// alias string (exact match of a `uri`, never a data URL) -> target.
/// Aliases are not inherited: every nested asset gets exactly the aliases its
/// own referencing file object declares.
pub type Aliases = HashMap<String, AliasTarget>;

/// Load a `uri` honouring aliases. Returns the bytes.
pub fn load_uri_aliased(uri: &str, base: Option<&Path>, aliases: &Aliases) -> Result<Vec<u8>, String> {
    if !uri.starts_with("data:") {
        if let Some(t) = aliases.get(uri) {
            return Ok(t.bytes.clone());
        }
    }
    load_uri(uri, base)
}

pub fn identity_of_bytes(bytes: &[u8]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut h);
    format!("mem:{:016x}:{}", h.finish(), bytes.len())
}

/// Resolve every glTF buffer: `uri`, explicit `chunk`, or the GLBv2-style
/// implicit rule (buffer 0 without uri/chunk -> chunk 1, which must be BIN).
pub fn resolve_buffers(c: &Container, base: Option<&Path>, aliases: &Aliases) -> Result<Vec<gltf::buffer::Data>, String> {
    let mut out = Vec::new();
    let buffers = c.json.get("buffers").and_then(|b| b.as_array());
    for (i, b) in buffers.into_iter().flatten().enumerate() {
        let byte_length = b.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bytes: Vec<u8> = if let Some(chunk) = b.get("chunk").and_then(|v| v.as_u64()) {
            c.chunk_bytes(chunk as usize).map_err(|e| format!("buffer {}: {}", i, e))?.to_vec()
        } else if let Some(uri) = b.get("uri").and_then(|v| v.as_str()) {
            load_uri_aliased(uri, base, aliases).map_err(|e| format!("buffer {}: {}", i, e))?
        } else if i == 0 {
            let glb = c.glb.as_ref().ok_or("buffer 0 has no uri/chunk and file is not a GLB")?;
            match glb.chunks.get(1) {
                Some(ch) if ch.ty == CHUNK_BIN => c.chunk_bytes(1).map_err(|e| format!("buffer 0: {}", e))?.to_vec(),
                _ => return Err("buffer 0 has no uri/chunk and GLB chunk 1 is not a BIN chunk".into()),
            }
        } else {
            return Err(format!("buffer {} has neither 'uri' nor 'chunk'", i));
        };
        if bytes.len() < byte_length {
            return Err(format!("buffer {} data ({} bytes) shorter than byteLength {}", i, bytes.len(), byte_length));
        }
        out.push(gltf::buffer::Data(bytes));
    }
    Ok(out)
}

/// Decode all images with the `image` crate (format sniffed from content, so
/// WebP works with or without `EXT_texture_webp`). Failures yield a 1x1
/// magenta placeholder and a warning rather than aborting the load.
pub fn import_images(
    c: &Container,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    aliases: &Aliases,
) -> Vec<gltf::image::Data> {
    let mut out = Vec::new();
    let images = c.json.get("images").and_then(|b| b.as_array());
    for (i, im) in images.into_iter().flatten().enumerate() {
        let encoded: Result<Vec<u8>, String> = if let Some(uri) = im.get("uri").and_then(|v| v.as_str()) {
            load_uri_aliased(uri, base, aliases)
        } else if let Some(bv) = im.get("bufferView").and_then(|v| v.as_u64()) {
            (|| {
                let v = c.json.get("bufferViews").and_then(|b| b.get(bv as usize)).ok_or("missing bufferView")?;
                let buf = v.get("buffer").and_then(|x| x.as_u64()).ok_or("bufferView.buffer")? as usize;
                let off = v.get("byteOffset").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let len = v.get("byteLength").and_then(|x| x.as_u64()).ok_or("bufferView.byteLength")? as usize;
                let data = buffers.get(buf).ok_or("bufferView buffer out of range")?;
                data.get(off..off + len).map(|s| s.to_vec()).ok_or_else(|| "bufferView out of range".to_string())
            })()
        } else {
            Err("image has neither uri nor bufferView".into())
        };
        let decoded = encoded.and_then(|bytes| {
            image::load_from_memory(&bytes).map_err(|e| format!("decode failed: {}", e))
        });
        match decoded {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (width, height) = rgba.dimensions();
                out.push(gltf::image::Data {
                    pixels: rgba.into_raw(),
                    format: gltf::image::Format::R8G8B8A8,
                    width,
                    height,
                });
            }
            Err(e) => {
                log::warn!("image {}: {} -- using 1x1 placeholder", i, e);
                out.push(gltf::image::Data {
                    pixels: vec![255, 0, 255, 255],
                    format: gltf::image::Format::R8G8B8A8,
                    width: 1,
                    height: 1,
                });
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Accessors (quantized attributes)
// ---------------------------------------------------------------------------

/// Read an accessor as f32 components, whatever its component type. Normalised
/// accessors use the glTF normalisation formulas; non-normalised integers are
/// converted by value. Sparse accessors are not applied (base data only).
/// Returns `(values, components_per_element)`.
pub fn read_accessor_floats(
    acc: &gltf::Accessor,
    buffers: &[gltf::buffer::Data],
) -> Option<(Vec<f32>, usize)> {
    use gltf::accessor::{DataType, Dimensions};
    let ncomp = match acc.dimensions() {
        Dimensions::Scalar => 1,
        Dimensions::Vec2 => 2,
        Dimensions::Vec3 => 3,
        Dimensions::Vec4 => 4,
        _ => return None,
    };
    let view = acc.view()?;
    let data = buffers.get(view.buffer().index())?;
    let csize = acc.data_type().size();
    let stride = view.stride().unwrap_or(ncomp * csize);
    let base = view.offset() + acc.offset();
    let norm = acc.normalized();
    let mut out = Vec::with_capacity(acc.count() * ncomp);
    for i in 0..acc.count() {
        for c in 0..ncomp {
            let o = base + i * stride + c * csize;
            let b = data.get(o..o + csize)?;
            let v = match acc.data_type() {
                DataType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                DataType::I8 => {
                    let x = b[0] as i8 as f32;
                    if norm { (x / 127.0).max(-1.0) } else { x }
                }
                DataType::U8 => {
                    let x = b[0] as f32;
                    if norm { x / 255.0 } else { x }
                }
                DataType::I16 => {
                    let x = i16::from_le_bytes([b[0], b[1]]) as f32;
                    if norm { (x / 32767.0).max(-1.0) } else { x }
                }
                DataType::U16 => {
                    let x = u16::from_le_bytes([b[0], b[1]]) as f32;
                    if norm { x / 65535.0 } else { x }
                }
                DataType::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            };
            out.push(v);
        }
    }
    Some((out, ncomp))
}

// ---------------------------------------------------------------------------
// Accessor component types not modelled by the `gltf` crate
// ---------------------------------------------------------------------------

/// IEEE-754 binary16 -> f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign << 31
        } else {
            // subnormal: normalise
            let mut e: i32 = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7F80_0000 | (man << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn component_count_of(ty: &str) -> Option<usize> {
    Some(match ty {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => return None,
    })
}

/// Size in bytes of the component types the `gltf` crate cannot represent
/// (int32 5124, float64 5130, float16 5131, int64 5134, uint64 5135).
fn extended_component_size(ct: u64) -> Option<usize> {
    match ct {
        5124 => Some(4),
        5131 => Some(2),
        5130 | 5134 | 5135 => Some(8),
        _ => None,
    }
}

fn decode_extended(ct: u64, b: &[u8]) -> f32 {
    match ct {
        5124 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        5131 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        5130 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        5134 => i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
        _ => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
    }
}

/// Promote every accessor whose component type the `gltf` crate cannot
/// represent (float16 KHR_accessor_float16, float64 KHR_accessor_float64,
/// int32, int64/uint64) to a synthetic float32 accessor: the values are
/// decoded here, appended as a new buffer/bufferView, and the accessor JSON is
/// rewritten to componentType 5126. Everything downstream (mesh attributes,
/// KHR_gaussian_splatting splat attributes, animation samplers) then sees plain
/// float data. int64/uint64 lose precision beyond 2^24 (warned). Sparse
/// substitution is not applied to promoted accessors. Returns the number promoted.
pub fn promote_extended_accessors(json: &mut Value, buffers: &mut Vec<gltf::buffer::Data>) -> usize {
    let accs: Vec<(usize, u64)> = json
        .get("accessors")
        .and_then(|a| a.as_array())
        .map(|a| {
            a.iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    let ct = x.get("componentType")?.as_u64()?;
                    extended_component_size(ct).map(|_| (i, ct))
                })
                .collect()
        })
        .unwrap_or_default();
    let mut promoted = 0;
    for (ai, ct) in accs {
        let csize = extended_component_size(ct).unwrap();
        let acc = json["accessors"][ai].clone();
        let count = acc.get("count").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let ncomp = acc
            .get("type")
            .and_then(|t| t.as_str())
            .and_then(component_count_of)
            .unwrap_or(1);
        if ct == 5134 || ct == 5135 {
            log::warn!(
                "accessor {}: 64-bit integer component type decoded to float32 (precision loss above 2^24)",
                ai
            );
        }
        let mut out: Vec<u8> = Vec::with_capacity(count * ncomp * 4);
        let mut ok = true;
        if let Some(bvi) = acc.get("bufferView").and_then(|v| v.as_u64()) {
            let bv = json.get("bufferViews").and_then(|b| b.get(bvi as usize)).cloned();
            if let Some(bv) = bv {
                let bi = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let base = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize
                    + acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let stride = bv
                    .get("byteStride")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(ncomp * csize);
                match buffers.get(bi) {
                    Some(data) => {
                        'outer: for i in 0..count {
                            for c in 0..ncomp {
                                let o = base + i * stride + c * csize;
                                match data.get(o..o + csize) {
                                    Some(b) => out.extend_from_slice(&decode_extended(ct, b).to_le_bytes()),
                                    None => {
                                        ok = false;
                                        break 'outer;
                                    }
                                }
                            }
                        }
                    }
                    None => ok = false,
                }
            } else {
                ok = false;
            }
        } else {
            out.resize(count * ncomp * 4, 0); // no bufferView: zeros (sparse not applied)
        }
        if !ok {
            log::warn!("accessor {}: data out of range, filled with zeros", ai);
            out.clear();
            out.resize(count * ncomp * 4, 0);
        }
        let nb = buffers.len();
        let len = out.len();
        buffers.push(gltf::buffer::Data(out));
        let jb = json.as_object_mut().unwrap();
        let barr = jb.entry("buffers").or_insert_with(|| Value::Array(vec![]));
        let nbj = barr.as_array().map(|a| a.len()).unwrap_or(0);
        // Keep JSON buffer indices aligned with the `buffers` vector.
        for _ in nbj..nb {
            barr.as_array_mut().unwrap().push(serde_json::json!({"byteLength": 0}));
        }
        barr.as_array_mut().unwrap().push(serde_json::json!({"byteLength": len}));
        let bvarr = jb.entry("bufferViews").or_insert_with(|| Value::Array(vec![]));
        let nbv = bvarr.as_array().map(|a| a.len()).unwrap_or(0);
        bvarr
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!({"buffer": nb, "byteOffset": 0, "byteLength": len}));
        let a = &mut json["accessors"][ai];
        a["bufferView"] = Value::from(nbv);
        a["componentType"] = Value::from(5126);
        if let Some(o) = a.as_object_mut() {
            o.remove("byteOffset");
            o.remove("normalized");
            o.remove("sparse");
        }
        promoted += 1;
    }
    promoted
}

// ---------------------------------------------------------------------------
// Unique IDs, shapes, bounding volumes (core 2.1)
// ---------------------------------------------------------------------------

/// Resolve an RFC 6901 JSON pointer.
pub fn resolve_json_pointer<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    if pointer.is_empty() {
        return Some(root);
    }
    if !pointer.starts_with('/') {
        return None;
    }
    let mut cur = root;
    for raw in pointer[1..].split('/') {
        let mut key = String::new();
        let mut it = raw.chars();
        while let Some(c) = it.next() {
            if c == '~' {
                match it.next() {
                    Some('0') => key.push('~'),
                    Some('1') => key.push('/'),
                    _ => return None,
                }
            } else {
                key.push(c);
            }
        }
        cur = match cur {
            Value::Array(a) => {
                let ok = key == "0"
                    || (!key.starts_with('0') && !key.is_empty() && key.bytes().all(|b| b.is_ascii_digit()));
                if !ok {
                    return None;
                }
                a.get(key.parse::<usize>().ok()?)?
            }
            Value::Object(o) => o.get(&key)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn uid_char_forbidden(c: char) -> bool {
    matches!(
        c,
        '"' | '#' | '*' | ',' | '.' | ':' | '|' | '?' | '@' | '<' | '>' | '{' | '}' | '[' | ']' | '/' | '\\' | '%'
    ) || c.is_control()
}

/// What a unique ID's pointer resolves to, when it names a top-level object
/// the scene exposes as a typed element.
#[derive(Debug, Clone, PartialEq)]
pub enum UidTarget {
    Node(usize),
    /// glTF mesh index (see `GltfScene::mesh_primitive_ranges`).
    Mesh(usize),
    Material(usize),
    Camera(usize),
    Shape(usize),
    /// Any other element (accessors, textures, ...): see the pointer.
    Other,
}

#[derive(Debug, Clone)]
pub struct UniqueId {
    pub pointer: String,
    pub target: UidTarget,
}

/// Parse `uniqueIds` into uid -> UniqueId (assumes `validate_21` passed).
pub fn parse_unique_ids(json: &Value) -> BTreeMap<String, UniqueId> {
    let mut out = BTreeMap::new();
    if let Some(o) = json.get("uniqueIds").and_then(|u| u.as_object()) {
        for (k, v) in o {
            if let Some(p) = v.get("pointer").and_then(|p| p.as_str()) {
                let parts: Vec<&str> = p.trim_start_matches('/').split('/').collect();
                let target = if parts.len() == 2 {
                    let idx = parts[1].parse::<usize>().ok();
                    match (parts[0], idx) {
                        ("nodes", Some(i)) => UidTarget::Node(i),
                        ("meshes", Some(i)) => UidTarget::Mesh(i),
                        ("materials", Some(i)) => UidTarget::Material(i),
                        ("cameras", Some(i)) => UidTarget::Camera(i),
                        ("shapes", Some(i)) => UidTarget::Shape(i),
                        _ => UidTarget::Other,
                    }
                } else {
                    UidTarget::Other
                };
                out.insert(k.clone(), UniqueId { pointer: p.to_string(), target });
            }
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum ShapeKind {
    Box { size: [f32; 3] },
    Sphere { radius: f32 },
    Capsule { height: f32, radius_top: f32, radius_bottom: f32 },
    Cylinder { height: f32, radius_top: f32, radius_bottom: f32 },
    /// `None` = infinite extent along that axis.
    Plane { size_x: Option<f32>, size_z: Option<f32> },
    Mesh { mesh: usize },
    ConvexMesh { mesh: usize },
    /// Extension-defined shape type (name kept).
    Other(String),
}

#[derive(Debug, Clone)]
pub struct GltfShape {
    pub name: String,
    /// The `type` string as written.
    pub ty: String,
    pub kind: ShapeKind,
}

/// Node `boundingVolume`: a box/sphere shape plus TRS relative to the node.
#[derive(Debug, Clone)]
pub struct BoundingVolume {
    pub shape: usize,
    pub translation: [f32; 3],
    /// Unit quaternion (x, y, z, w).
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

fn f32_arr<const N: usize>(v: Option<&Value>, def: [f32; N]) -> [f32; N] {
    let mut out = def;
    if let Some(a) = v.and_then(|v| v.as_array()) {
        for (i, x) in a.iter().take(N).enumerate() {
            if let Some(f) = x.as_f64() {
                out[i] = f as f32;
            }
        }
    }
    out
}

pub fn parse_shapes(json: &Value) -> Vec<GltfShape> {
    let mut out = Vec::new();
    for sh in json.get("shapes").and_then(|s| s.as_array()).into_iter().flatten() {
        let ty = sh.get("type").and_then(|t| t.as_str()).unwrap_or("").to_string();
        let sub = sh.get(&ty);
        let num = |k: &str, d: f32| sub.and_then(|s| s.get(k)).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(d);
        let opt = |k: &str| sub.and_then(|s| s.get(k)).and_then(|v| v.as_f64()).map(|v| v as f32);
        let mesh = sub.and_then(|s| s.get("mesh")).and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let kind = match ty.as_str() {
            "box" => ShapeKind::Box { size: f32_arr(sub.and_then(|s| s.get("size")), [1.0; 3]) },
            "sphere" => ShapeKind::Sphere { radius: num("radius", 0.5) },
            "capsule" => ShapeKind::Capsule {
                height: num("height", 1.0),
                radius_top: num("radiusTop", 0.5),
                radius_bottom: num("radiusBottom", 0.5),
            },
            "cylinder" => ShapeKind::Cylinder {
                height: num("height", 2.0),
                radius_top: num("radiusTop", 0.5),
                radius_bottom: num("radiusBottom", 0.5),
            },
            "plane" => ShapeKind::Plane { size_x: opt("sizeX"), size_z: opt("sizeZ") },
            "mesh" => ShapeKind::Mesh { mesh },
            "convexMesh" => ShapeKind::ConvexMesh { mesh },
            _ => ShapeKind::Other(ty.clone()),
        };
        out.push(GltfShape {
            name: sh.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
            ty,
            kind,
        });
    }
    out
}

pub fn parse_bounding_volume(node: &Value) -> Option<BoundingVolume> {
    let bv = node.get("boundingVolume")?;
    Some(BoundingVolume {
        shape: bv.get("shape")?.as_u64()? as usize,
        translation: f32_arr(bv.get("translation"), [0.0; 3]),
        rotation: f32_arr(bv.get("rotation"), [0.0, 0.0, 0.0, 1.0]),
        scale: f32_arr(bv.get("scale"), [1.0; 3]),
    })
}

/// Conservative world-space AABB `(min, max)` of a bounding volume under
/// `node_world`. Box: the 8 transformed corners. Sphere: the exact AABB of the
/// transformed ellipsoid (centre +/- radius * row norms of the linear part), which
/// stays conservative under non-uniform scale and skew.
pub fn bounding_volume_world_aabb(
    bv: &BoundingVolume,
    shapes: &[GltfShape],
    node_world: glam::Mat4,
) -> Option<(glam::Vec3, glam::Vec3)> {
    use glam::{Mat4, Quat, Vec3};
    let shape = shapes.get(bv.shape)?;
    let local = Mat4::from_scale_rotation_translation(
        Vec3::from(bv.scale),
        Quat::from_array(bv.rotation).normalize(),
        Vec3::from(bv.translation),
    );
    let m = node_world * local;
    match &shape.kind {
        ShapeKind::Box { size } => {
            let h = Vec3::from(*size) * 0.5;
            let mut mn = Vec3::splat(f32::INFINITY);
            let mut mx = Vec3::splat(f32::NEG_INFINITY);
            for i in 0..8 {
                let c = Vec3::new(
                    if i & 1 == 0 { -h.x } else { h.x },
                    if i & 2 == 0 { -h.y } else { h.y },
                    if i & 4 == 0 { -h.z } else { h.z },
                );
                let p = m.transform_point3(c);
                mn = mn.min(p);
                mx = mx.max(p);
            }
            Some((mn, mx))
        }
        ShapeKind::Sphere { radius } => {
            let c = m.transform_point3(Vec3::ZERO);
            let r = *radius;
            let ext = Vec3::new(
                r * Vec3::new(m.x_axis.x, m.y_axis.x, m.z_axis.x).length(),
                r * Vec3::new(m.x_axis.y, m.y_axis.y, m.z_axis.y).length(),
                r * Vec3::new(m.x_axis.z, m.y_axis.z, m.z_axis.z).length(),
            );
            Some((c - ext, c + ext))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Structural validation (core 2.1 document-level constructs)
// ---------------------------------------------------------------------------

fn is_gltf_mime(m: &str) -> bool {
    m == "model/gltf+json" || m == "model/gltf-binary"
}

/// Validate uniqueIds, files/externalAssets/node.externalAsset, shapes and
/// bounding volumes. Returns the first violation as an error.
/// Container-level 2.1 checks: a `files` entry must not take its data from the main
/// (first) JSON chunk (spec "File References": MUST NOT).
pub fn validate_container_21(c: &Container) -> Result<(), String> {
    let (Some(glb), Some(files)) = (c.glb.as_ref(), c.json.get("files").and_then(|f| f.as_array())) else {
        return Ok(());
    };
    let Some(main_idx) = glb.chunks.iter().position(|ch| ch.ty == CHUNK_JSON) else { return Ok(()) };
    let views = c.json.get("bufferViews").and_then(|b| b.as_array());
    let buffers = c.json.get("buffers").and_then(|b| b.as_array());
    for (i, f) in files.iter().enumerate() {
        let Some(bvi) = f.get("bufferView").and_then(|v| v.as_u64()) else { continue };
        let Some(bv) = views.and_then(|v| v.get(bvi as usize)) else { continue };
        let bi = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let Some(buf) = buffers.and_then(|b| b.get(bi)) else { continue };
        let chunk = match buf.get("chunk").and_then(|v| v.as_u64()) {
            Some(ci) => Some(ci as usize),
            None if bi == 0 && buf.get("uri").is_none() => Some(1),
            None => None,
        };
        if chunk == Some(main_idx) {
            return Err(format!("files[{}]: file data must not come from the main (first) JSON chunk", i));
        }
    }
    Ok(())
}

pub fn validate_21(json: &Value) -> Result<(), String> {
    let arr = |k: &str| json.get(k).and_then(|v| v.as_array()).cloned().unwrap_or_default();

    // --- uniqueIds ---
    if let Some(u) = json.get("uniqueIds") {
        let o = u.as_object().ok_or("uniqueIds must be an object")?;
        for (k, v) in o {
            if k.is_empty() {
                return Err("unique ID must not be an empty string".into());
            }
            if let Some(c) = k.chars().find(|&c| uid_char_forbidden(c)) {
                return Err(format!("unique ID {:?} contains a forbidden character {:?}", k, c));
            }
            let p = v
                .get("pointer")
                .and_then(|p| p.as_str())
                .ok_or_else(|| format!("unique ID {:?} needs a string `pointer`", k))?;
            if p.is_empty() {
                return Err(format!("unique ID {:?}: pointer must not be empty", k));
            }
            if p == "/uniqueIds" || p.starts_with("/uniqueIds/") {
                return Err(format!("unique ID {:?}: pointer must not point into uniqueIds", k));
            }
            if resolve_json_pointer(json, p).is_none() {
                return Err(format!(
                    "unique ID {:?}: pointer {:?} does not resolve to an element of the asset",
                    k, p
                ));
            }
        }
    }

    // --- files / externalAssets ---
    let files = arr("files");
    let n_bv = arr("bufferViews").len();
    for (i, f) in files.iter().enumerate() {
        let mime = f.get("mimeType").and_then(|m| m.as_str());
        if mime.map_or(true, |m| m.is_empty()) {
            return Err(format!("files[{}]: mimeType is required", i));
        }
        let has_uri = f.get("uri").is_some();
        let has_bv = f.get("bufferView").is_some();
        if has_uri == has_bv {
            return Err(format!("files[{}]: exactly one of uri or bufferView is required", i));
        }
        if let Some(bv) = f.get("bufferView").and_then(|b| b.as_u64()) {
            if bv as usize >= n_bv {
                return Err(format!("files[{}]: bufferView {} does not exist", i, bv));
            }
        }
        for (ai, a) in f.get("aliases").and_then(|a| a.as_array()).into_iter().flatten().enumerate() {
            let ok = a.get("alias").and_then(|x| x.as_str()).is_some()
                && a.get("file").and_then(|x| x.as_u64()).map_or(false, |x| (x as usize) < files.len());
            if !ok {
                return Err(format!("files[{}].aliases[{}]: needs `alias` string and a valid `file` index", i, ai));
            }
        }
    }
    let eas = arr("externalAssets");
    for (i, ea) in eas.iter().enumerate() {
        let fi = ea.get("file").and_then(|f| f.as_u64()).map(|f| f as usize);
        match fi.and_then(|f| files.get(f)) {
            None => return Err(format!("externalAssets[{}]: `file` does not reference an existing file", i)),
            Some(f) => {
                let m = f.get("mimeType").and_then(|m| m.as_str()).unwrap_or("");
                if !is_gltf_mime(m) {
                    return Err(format!(
                        "externalAssets[{}]: file mimeType {:?} must be model/gltf+json or model/gltf-binary",
                        i, m
                    ));
                }
            }
        }
    }
    let shapes = arr("shapes");
    for (i, n) in arr("nodes").iter().enumerate() {
        if let Some(ea) = n.get("externalAsset") {
            if ea.as_u64().map_or(true, |e| e as usize >= eas.len()) {
                return Err(format!(
                    "nodes[{}]: externalAsset does not reference an existing externalAssets entry",
                    i
                ));
            }
            if n.get("mesh").is_some() {
                return Err(format!("nodes[{}]: a node must not define both externalAsset and mesh", i));
            }
        }
        if let Some(bv) = n.get("boundingVolume") {
            let si = bv.get("shape").and_then(|s| s.as_u64()).map(|s| s as usize);
            match si.and_then(|s| shapes.get(s)) {
                None => {
                    return Err(format!(
                        "nodes[{}].boundingVolume: shape does not reference an existing shape",
                        i
                    ))
                }
                Some(s) => {
                    let t = s.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    if t != "box" && t != "sphere" {
                        return Err(format!(
                            "nodes[{}].boundingVolume: shape must be of type box or sphere (got {:?})",
                            i, t
                        ));
                    }
                }
            }
        }
    }

    // --- shapes ---
    const BUILTIN: [&str; 7] = ["box", "capsule", "convexMesh", "cylinder", "mesh", "plane", "sphere"];
    let meshes = arr("meshes");
    for (i, sh) in shapes.iter().enumerate() {
        let ty = sh
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| format!("shapes[{}]: type is required", i))?;
        if BUILTIN.contains(&ty) {
            for o in BUILTIN {
                if o != ty && sh.get(o).is_some() {
                    return Err(format!("shapes[{}]: a {} shape must not define a {} sub-object", i, ty, o));
                }
            }
        }
        let sub = sh.get(ty);
        if (ty == "mesh" || ty == "convexMesh") && sub.map_or(true, |s| !s.is_object()) {
            return Err(format!("shapes[{}]: {} shape requires a {} sub-object", i, ty, ty));
        }
        let pos = |k: &str, def: Option<f64>| -> Result<(), String> {
            let v = sub.and_then(|s| s.get(k)).and_then(|v| v.as_f64()).or(def);
            match v {
                Some(x) if x <= 0.0 => Err(format!("shapes[{}].{}.{} must be positive", i, ty, k)),
                _ => Ok(()),
            }
        };
        match ty {
            "sphere" => pos("radius", Some(0.5))?,
            "box" => {
                if let Some(a) = sub.and_then(|s| s.get("size")) {
                    let ok = a
                        .as_array()
                        .map_or(false, |a| a.len() == 3 && a.iter().all(|x| x.as_f64().map_or(false, |v| v > 0.0)));
                    if !ok {
                        return Err(format!("shapes[{}].box.size must have three positive components", i));
                    }
                }
            }
            "cylinder" | "capsule" => {
                pos("height", Some(if ty == "cylinder" { 2.0 } else { 1.0 }))?;
                let g = |k: &str| sub.and_then(|s| s.get(k)).and_then(|v| v.as_f64()).unwrap_or(0.5);
                if g("radiusTop") < 0.0 || g("radiusBottom") < 0.0 {
                    return Err(format!("shapes[{}].{}: radii must be non-negative", i, ty));
                }
                if g("radiusTop") == 0.0 && g("radiusBottom") == 0.0 {
                    return Err(format!("shapes[{}].{}: at least one radius must be non-zero", i, ty));
                }
            }
            "plane" => {
                pos("sizeX", None)?;
                pos("sizeZ", None)?;
            }
            "mesh" | "convexMesh" => {
                let mi = sub.and_then(|s| s.get("mesh")).and_then(|v| v.as_u64()).map(|m| m as usize);
                let mesh = mi.and_then(|m| meshes.get(m)).ok_or_else(|| {
                    format!("shapes[{}].{}.mesh does not reference an existing mesh", i, ty)
                })?;
                let prims = mesh.get("primitives").and_then(|p| p.as_array()).cloned().unwrap_or_default();
                if prims.len() != 1 {
                    return Err(format!("shapes[{}]: meshes used by shapes must have exactly one primitive", i));
                }
                let mode = prims[0].get("mode").and_then(|m| m.as_u64()).unwrap_or(4);
                if !(4..=6).contains(&mode) {
                    return Err(format!("shapes[{}]: mesh shape primitive must use a triangle mode", i));
                }
                if prims[0].get("attributes").and_then(|a| a.get("POSITION")).is_none() {
                    return Err(format!("shapes[{}]: mesh shape primitive needs a POSITION attribute", i));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// External assets: file resolution
// ---------------------------------------------------------------------------

/// A resolved `files[]` entry.
#[derive(Debug, Clone)]
pub struct FileSource {
    pub bytes: Vec<u8>,
    /// Base for the file's own relative URIs: its own directory for `uri` files,
    /// the parent's base for data URLs / bufferView-embedded files.
    pub base: Option<PathBuf>,
    pub identity: String,
}

/// Resolve `files[idx]` of an asset whose buffers are `buffers`, whose relative
/// URIs resolve against `base`, and whose incoming aliases are `aliases`.
pub fn resolve_file(
    json: &Value,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    aliases: &Aliases,
    idx: usize,
) -> Result<FileSource, String> {
    let f = json
        .get("files")
        .and_then(|f| f.get(idx))
        .ok_or_else(|| format!("files[{}] does not exist", idx))?;
    if let Some(uri) = f.get("uri").and_then(|u| u.as_str()) {
        if !uri.starts_with("data:") {
            if let Some(t) = aliases.get(uri) {
                return Ok(FileSource { bytes: t.bytes.clone(), base: t.base.clone(), identity: t.identity.clone() });
            }
        }
        let bytes = load_uri(uri, base).map_err(|e| format!("files[{}]: {}", idx, e))?;
        if uri.starts_with("data:") {
            let identity = identity_of_bytes(&bytes);
            return Ok(FileSource { bytes, base: base.map(|b| b.to_path_buf()), identity });
        }
        let joined = base.map(|b| b.join(percent_decode(uri))).unwrap_or_else(|| percent_decode(uri).into());
        let identity = std::fs::canonicalize(&joined).unwrap_or_else(|_| joined.clone()).to_string_lossy().into_owned();
        let fbase = joined.parent().map(|p| p.to_path_buf());
        return Ok(FileSource { bytes, base: fbase, identity });
    }
    let bvi = f
        .get("bufferView")
        .and_then(|b| b.as_u64())
        .ok_or_else(|| format!("files[{}]: no uri or bufferView", idx))? as usize;
    let bv = json
        .get("bufferViews")
        .and_then(|b| b.get(bvi))
        .ok_or_else(|| format!("files[{}]: bufferView {} missing", idx, bvi))?;
    let bi = bv.get("buffer").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let len = bv.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let data = buffers.get(bi).ok_or_else(|| format!("files[{}]: buffer {} missing", idx, bi))?;
    let bytes = data
        .get(off..off + len)
        .ok_or_else(|| format!("files[{}]: bufferView out of range", idx))?
        .to_vec();
    let identity = identity_of_bytes(&bytes);
    Ok(FileSource { bytes, base: base.map(|b| b.to_path_buf()), identity })
}

/// Build the alias table declared by `files[idx]` (targets are resolved as
/// files of this same asset; aliases of the targets themselves are ignored).
pub fn resolve_aliases(
    json: &Value,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    parent_aliases: &Aliases,
    idx: usize,
) -> Result<Aliases, String> {
    let mut out = Aliases::new();
    let list = json
        .get("files")
        .and_then(|f| f.get(idx))
        .and_then(|f| f.get("aliases"))
        .and_then(|a| a.as_array());
    for a in list.into_iter().flatten() {
        let (Some(name), Some(fi)) = (a.get("alias").and_then(|x| x.as_str()), a.get("file").and_then(|x| x.as_u64())) else {
            continue;
        };
        let src = resolve_file(json, buffers, base, parent_aliases, fi as usize)?;
        out.insert(name.to_string(), AliasTarget { bytes: src.bytes, base: src.base, identity: src.identity });
    }
    Ok(out)
}

/// Stable signature of an alias table (part of the nested-asset cache key).
pub fn aliases_signature(a: &Aliases) -> String {
    let mut v: Vec<String> = a.iter().map(|(k, t)| format!("{}={}", k, t.identity)).collect();
    v.sort();
    v.join(";")
}

#[allow(dead_code)]
pub fn extension_used(json: &Value, name: &str) -> bool {
    uses_extension(json, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn v3_chunk(ty: u32, enc: u32, payload: &[u8], last: bool) -> Vec<u8> {
        let mut o = Vec::new();
        o.extend_from_slice(&ty.to_le_bytes());
        o.extend_from_slice(&enc.to_le_bytes());
        o.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        o.extend_from_slice(payload);
        if !last {
            while o.len() % 8 != 0 {
                o.push(0);
            }
        }
        o
    }

    fn v3_glb(chunks: &[(u32, u32, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (i, (ty, enc, p)) in chunks.iter().enumerate() {
            body.extend(v3_chunk(*ty, *enc, p, i + 1 == chunks.len()));
        }
        let mut o = Vec::new();
        o.extend_from_slice(b"glTF");
        o.extend_from_slice(&3u32.to_le_bytes());
        o.extend_from_slice(&((16 + body.len()) as u64).to_le_bytes());
        o.extend(body);
        o
    }

    fn v2_glb(json: &[u8], bin: &[u8]) -> Vec<u8> {
        let mut j = json.to_vec();
        while j.len() % 4 != 0 { j.push(b' '); }
        let mut b = bin.to_vec();
        while b.len() % 4 != 0 { b.push(0); }
        let total = 12 + 8 + j.len() + 8 + b.len();
        let mut o = Vec::new();
        o.extend_from_slice(b"glTF");
        o.extend_from_slice(&2u32.to_le_bytes());
        o.extend_from_slice(&(total as u32).to_le_bytes());
        o.extend_from_slice(&(j.len() as u32).to_le_bytes());
        o.extend_from_slice(&CHUNK_JSON.to_le_bytes());
        o.extend(j);
        o.extend_from_slice(&(b.len() as u32).to_le_bytes());
        o.extend_from_slice(&CHUNK_BIN.to_le_bytes());
        o.extend(b);
        o
    }

    #[test]
    fn version_compare() {
        assert_eq!(parse_version("2.1"), Some((2, 1)));
        assert!(parse_version("2.10").unwrap() > (2, 1));
        assert!(parse_version("2.0").unwrap() < (2, 1));
        assert_eq!(parse_version("2"), Some((2, 0)));
        assert_eq!(parse_version("x"), None);
        assert!(min_version_at_least_2_1(&json!({"asset":{"version":"2.0","minVersion":"2.10"}})));
        assert!(!min_version_at_least_2_1(&json!({"asset":{"version":"2.0","minVersion":"2.0"}})));
        assert!(!min_version_at_least_2_1(&json!({"asset":{"version":"2.0"}})));
    }

    #[test]
    fn glbv2_unchanged() {
        let g = v2_glb(br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":4}]}"#, &[1, 2, 3, 4]);
        let c = Container::from_bytes(g).unwrap();
        let bufs = resolve_buffers(&c, None, &Aliases::new()).unwrap();
        assert_eq!(bufs[0].0, vec![1, 2, 3, 4]);
    }

    #[test]
    fn glbv3_chunks_padding_and_explicit_chunk() {
        // Non-JSON chunk before JSON, odd lengths (padding not counted), two BIN chunks.
        let json = br#"{"asset":{"version":"2.0","minVersion":"2.1"},"buffers":[{"byteLength":3,"chunk":2},{"byteLength":5,"chunk":3}]}"#;
        let g = v3_glb(&[
            (0x12345678, 0, vec![9, 9, 9]),
            (CHUNK_JSON, 0, json.to_vec()),
            (CHUNK_BIN, 0, vec![1, 2, 3]),
            (CHUNK_BIN, 0, vec![4, 5, 6, 7, 8]),
        ]);
        let glb = parse_glb(&g).unwrap();
        assert_eq!(glb.version, 3);
        assert_eq!(glb.chunks.len(), 4);
        assert_eq!(glb.chunks[0].start % 8, 0);
        assert_eq!(glb.chunks[2].start % 8, 0);
        let c = Container::from_bytes(g).unwrap();
        let bufs = resolve_buffers(&c, None, &Aliases::new()).unwrap();
        assert_eq!(bufs[0].0, vec![1, 2, 3]);
        assert_eq!(bufs[1].0, vec![4, 5, 6, 7, 8]);
    }

    #[test]
    fn glbv3_implicit_buffer0_needs_chunk1_bin() {
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":2}]}"#;
        let ok = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (CHUNK_BIN, 0, vec![7, 8])]);
        let c = Container::from_bytes(ok).unwrap();
        assert_eq!(resolve_buffers(&c, None, &Aliases::new()).unwrap()[0].0, vec![7, 8]);
        let bad = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (0xABCD, 0, vec![7, 8])]);
        let c = Container::from_bytes(bad).unwrap();
        assert!(resolve_buffers(&c, None, &Aliases::new()).is_err());
    }

    #[test]
    fn file_from_main_json_chunk_refused() {
        let json = br#"{"asset":{"version":"2.1"},"buffers":[{"byteLength":8,"chunk":0}],
            "bufferViews":[{"buffer":0,"byteLength":8}],
            "files":[{"bufferView":0,"mimeType":"model/gltf+json"}]}"#;
        let g = v3_glb(&[(CHUNK_JSON, 0, json.to_vec())]);
        let c = Container::from_bytes(g).unwrap();
        let e = validate_container_21(&c).unwrap_err();
        assert!(e.contains("main (first) JSON chunk"), "{}", e);
        // A second JSON chunk is fine.
        let json2 = br#"{"asset":{"version":"2.1"},"buffers":[{"byteLength":2,"chunk":1}],
            "bufferViews":[{"buffer":0,"byteLength":2}],
            "files":[{"bufferView":0,"mimeType":"model/gltf+json"}]}"#;
        let g = v3_glb(&[(CHUNK_JSON, 0, json2.to_vec()), (CHUNK_JSON, 0, b"{}".to_vec())]);
        assert!(validate_container_21(&Container::from_bytes(g).unwrap()).is_ok());
    }

    #[test]
    fn glbv3_json_chunk_as_buffer() {
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":2,"chunk":1}]}"#;
        let g = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (CHUNK_JSON, 0, b"{}".to_vec())]);
        let c = Container::from_bytes(g).unwrap();
        assert_eq!(resolve_buffers(&c, None, &Aliases::new()).unwrap()[0].0, b"{}".to_vec());
    }

    #[test]
    fn unknown_chunk_encoding_refused() {
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":2,"chunk":1}]}"#;
        // Main JSON with unknown encoding -> whole file refused.
        let g = v3_glb(&[(CHUNK_JSON, 1, json.to_vec())]);
        assert!(Container::from_bytes(g).is_err());
        // Non-main chunk with unknown encoding -> refused only when used.
        let g = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (CHUNK_BIN, 7, vec![1, 2])]);
        let c = Container::from_bytes(g).unwrap();
        assert!(resolve_buffers(&c, None, &Aliases::new()).is_err());
    }

    #[test]
    fn glbv3_msb_length_rejected() {
        let mut g = v3_glb(&[(CHUNK_JSON, 0, b"{}".to_vec())]);
        g[8 + 7] = 0x80;
        assert!(parse_glb(&g).is_err());
    }

    #[test]
    fn visibility_core_gated_and_extension() {
        let nodes = json!([
            {"children":[1,2], "visible": false},
            {"children":[3]},
            {"extensions":{"KHR_node_visibility":{"visible":false}}},
            {}
        ]);
        let gated = json!({"asset":{"version":"2.0","minVersion":"2.1"},"nodes":nodes});
        assert_eq!(effective_node_visibility(&gated), vec![false, false, false, false]);
        // Without minVersion the core property is ignored; extension still applies.
        let ungated = json!({"asset":{"version":"2.0"},"nodes":nodes});
        assert_eq!(effective_node_visibility(&ungated), vec![true, true, false, true]);
        // Hidden ancestor overrides visible child.
        let anc = json!({"asset":{"version":"2.0","minVersion":"2.1"},
            "nodes":[{"children":[1],"visible":false},{"visible":true}]});
        assert_eq!(effective_node_visibility(&anc), vec![false, false]);
    }

    #[test]
    fn emissive_strength_gated() {
        let m = json!([{"emissiveStrength": 4.0}]);
        let on = json!({"asset":{"version":"2.0","minVersion":"2.1"},"materials":m});
        let off = json!({"asset":{"version":"2.0"},"materials":m});
        assert_eq!(core_emissive_strength(&on, 0), Some(4.0));
        assert_eq!(core_emissive_strength(&off, 0), None);
        assert_eq!(core_emissive_strength(&on, 1), None);
    }

    #[test]
    fn webp_texture_source_patched_and_anim_counted() {
        let mut j = json!({"textures":[{"extensions":{"EXT_texture_webp":{"source":2}}}],
            "animations":[{"channels":[{"target":{"node":0,"path":"visible"}}]}]});
        assert!(normalize_json(&mut j));
        assert_eq!(j["textures"][0]["source"], 2);
        assert_eq!(count_visibility_animation_channels(&j), 1);
    }

    #[test]
    fn base64_roundtrip() {
        assert_eq!(base64_decode("AQIDBA==").unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(load_uri("data:application/octet-stream;base64,AQID", None).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn quantized_accessor_conversion() {
        // Build a tiny document with i8 normalized VEC3, u16 non-normalized VEC2, via gltf crate.
        let bin: Vec<u8> = vec![127, 0x81, 0, 0, /*pad*/ 10, 0, 20, 0];
        let j = json!({"asset":{"version":"2.0","minVersion":"2.1"},
          "buffers":[{"byteLength":8,"uri":"data:application/octet-stream;base64,f4EAAAoAFAA="}],
          "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":4},{"buffer":0,"byteOffset":4,"byteLength":4}],
          "accessors":[
            {"bufferView":0,"componentType":5120,"normalized":true,"count":1,"type":"VEC3"},
            {"bufferView":1,"componentType":5123,"count":2,"type":"SCALAR"}]});
        let _ = bin;
        let g = gltf::Gltf::from_slice_without_validation(&serde_json::to_vec(&j).unwrap()).unwrap();
        let c = Container::from_bytes(serde_json::to_vec(&j).unwrap()).unwrap();
        let bufs = resolve_buffers(&c, None, &Aliases::new()).unwrap();
        let accs: Vec<_> = g.document.accessors().collect();
        let (v, n) = read_accessor_floats(&accs[0], &bufs).unwrap();
        assert_eq!(n, 3);
        assert_eq!(v, vec![1.0, -1.0, 0.0]); // 127 -> 1, -127 -> -1 (0x81), 0 -> 0
        let (v, _) = read_accessor_floats(&accs[1], &bufs).unwrap();
        assert_eq!(v, vec![10.0, 20.0]); // by value
    }
}
