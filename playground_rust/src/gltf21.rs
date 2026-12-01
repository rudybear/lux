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
use std::path::Path;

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
                    "main glTF JSON chunk uses unknown chunkEncoding 0x{:08X}; refusing to load",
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
                "GLB chunk {} uses unknown chunkEncoding 0x{:08X}; refusing to use it",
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

/// Resolve every glTF buffer: `uri`, explicit `chunk`, or the GLBv2-style
/// implicit rule (buffer 0 without uri/chunk -> chunk 1, which must be BIN).
pub fn resolve_buffers(c: &Container, base: Option<&Path>) -> Result<Vec<gltf::buffer::Data>, String> {
    let mut out = Vec::new();
    let buffers = c.json.get("buffers").and_then(|b| b.as_array());
    for (i, b) in buffers.into_iter().flatten().enumerate() {
        let byte_length = b.get("byteLength").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let bytes: Vec<u8> = if let Some(chunk) = b.get("chunk").and_then(|v| v.as_u64()) {
            c.chunk_bytes(chunk as usize).map_err(|e| format!("buffer {}: {}", i, e))?.to_vec()
        } else if let Some(uri) = b.get("uri").and_then(|v| v.as_str()) {
            load_uri(uri, base).map_err(|e| format!("buffer {}: {}", i, e))?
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
) -> Vec<gltf::image::Data> {
    let mut out = Vec::new();
    let images = c.json.get("images").and_then(|b| b.as_array());
    for (i, im) in images.into_iter().flatten().enumerate() {
        let encoded: Result<Vec<u8>, String> = if let Some(uri) = im.get("uri").and_then(|v| v.as_str()) {
            load_uri(uri, base)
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
        let bufs = resolve_buffers(&c, None).unwrap();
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
        let bufs = resolve_buffers(&c, None).unwrap();
        assert_eq!(bufs[0].0, vec![1, 2, 3]);
        assert_eq!(bufs[1].0, vec![4, 5, 6, 7, 8]);
    }

    #[test]
    fn glbv3_implicit_buffer0_needs_chunk1_bin() {
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":2}]}"#;
        let ok = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (CHUNK_BIN, 0, vec![7, 8])]);
        let c = Container::from_bytes(ok).unwrap();
        assert_eq!(resolve_buffers(&c, None).unwrap()[0].0, vec![7, 8]);
        let bad = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (0xABCD, 0, vec![7, 8])]);
        let c = Container::from_bytes(bad).unwrap();
        assert!(resolve_buffers(&c, None).is_err());
    }

    #[test]
    fn glbv3_json_chunk_as_buffer() {
        let json = br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":2,"chunk":1}]}"#;
        let g = v3_glb(&[(CHUNK_JSON, 0, json.to_vec()), (CHUNK_JSON, 0, b"{}".to_vec())]);
        let c = Container::from_bytes(g).unwrap();
        assert_eq!(resolve_buffers(&c, None).unwrap()[0].0, b"{}".to_vec());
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
        assert!(resolve_buffers(&c, None).is_err());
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
        let bufs = resolve_buffers(&c, None).unwrap();
        let accs: Vec<_> = g.document.accessors().collect();
        let (v, n) = read_accessor_floats(&accs[0], &bufs).unwrap();
        assert_eq!(n, 3);
        assert_eq!(v, vec![1.0, -1.0, 0.0]); // 127 -> 1, -127 -> -1 (0x81), 0 -> 0
        let (v, _) = read_accessor_floats(&accs[1], &bufs).unwrap();
        assert_eq!(v, vec![10.0, 20.0]); // by value
    }
}
