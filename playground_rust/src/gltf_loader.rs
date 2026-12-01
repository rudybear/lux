//! glTF 2.0 scene loader for the Rust/ash playground.
//!
//! Uses the `gltf` crate to parse .glb/.gltf files.
//! Produces GPU-ready interleaved vertex data matching Lux PBR vertex layout:
//!   position(vec3) + normal(vec3) + uv(vec2) + tangent(vec4) = 48 bytes per vertex.
//!
//! Also extracts texture images from GLB files, decoding PNG/JPEG to RGBA u8 pixels.

use glam::{Mat4, Quat, Vec3};
use log::info;
use serde_json::Value as JsonValue;
use std::path::Path;

// ===========================================================================
// Data structures
// ===========================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GltfVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub tangent: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct GltfMesh {
    pub name: String,
    pub vertices: Vec<GltfVertex>,
    pub indices: Vec<u32>,
    pub material_index: usize,
    pub has_tangents: bool,
    pub vertex_stride: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub scale: [f32; 2],
    pub rotation: f32,
}

impl Default for UvTransform {
    fn default() -> Self {
        Self {
            offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
        }
    }
}

/// Decoded RGBA image data extracted from a GLB texture.
#[derive(Debug, Clone)]
pub struct TextureImage {
    /// RGBA u8 pixel data.
    pub pixels: Vec<u8>,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

#[derive(Debug, Clone)]
pub struct GltfMaterial {
    pub name: String,
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    /// Base color / albedo texture (RGBA pixels).
    pub base_color_image: Option<TextureImage>,
    /// Normal map texture (RGBA pixels).
    pub normal_image: Option<TextureImage>,
    /// Metallic-roughness texture (RGBA pixels).
    pub metallic_roughness_image: Option<TextureImage>,
    /// Occlusion texture (RGBA pixels).
    pub occlusion_image: Option<TextureImage>,
    /// Emissive texture (RGBA pixels).
    pub emissive_image: Option<TextureImage>,

    // --- KHR_materials_* extension fields ---
    pub has_clearcoat: bool,
    pub clearcoat_factor: f32,
    pub clearcoat_roughness_factor: f32,
    pub clearcoat_image: Option<TextureImage>,
    pub clearcoat_roughness_image: Option<TextureImage>,

    pub has_sheen: bool,
    pub sheen_color_factor: [f32; 3],
    pub sheen_roughness_factor: f32,
    pub sheen_color_image: Option<TextureImage>,

    pub has_transmission: bool,
    pub transmission_factor: f32,
    pub transmission_image: Option<TextureImage>,

    pub ior: f32,
    pub emissive_strength: f32,
    pub is_unlit: bool,

    // KHR_texture_transform
    pub base_color_uv_xform: UvTransform,
    pub normal_uv_xform: UvTransform,
    pub metallic_roughness_uv_xform: UvTransform,

    // Custom properties (from glTF extras, for extended bindless structs)
    pub custom_float_properties: std::collections::BTreeMap<String, f32>,
    pub custom_vec4_properties: std::collections::BTreeMap<String, [f32; 4]>,
}

impl Default for GltfMaterial {
    fn default() -> Self {
        Self {
            name: "default".to_string(),
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 1.0,
            emissive: [0.0, 0.0, 0.0],
            alpha_mode: "OPAQUE".to_string(),
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color_image: None,
            normal_image: None,
            metallic_roughness_image: None,
            occlusion_image: None,
            emissive_image: None,
            has_clearcoat: false,
            clearcoat_factor: 0.0,
            clearcoat_roughness_factor: 0.0,
            clearcoat_image: None,
            clearcoat_roughness_image: None,
            has_sheen: false,
            sheen_color_factor: [0.0, 0.0, 0.0],
            sheen_roughness_factor: 0.0,
            sheen_color_image: None,
            has_transmission: false,
            transmission_factor: 0.0,
            transmission_image: None,
            ior: 1.5,
            emissive_strength: 1.0,
            is_unlit: false,
            base_color_uv_xform: UvTransform::default(),
            normal_uv_xform: UvTransform::default(),
            metallic_roughness_uv_xform: UvTransform::default(),
            custom_float_properties: std::collections::BTreeMap::new(),
            custom_vec4_properties: std::collections::BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GltfNode {
    pub name: String,
    pub local_transform: Mat4,
    pub world_transform: Mat4,
    pub mesh_index: i32,
    pub camera_index: i32,
    pub light_index: i32,
    pub children: Vec<usize>,
    pub parent: i32,
    /// Own visibility (core `visible` when minVersion >= 2.1, and/or
    /// KHR_node_visibility). Effective visibility also needs all ancestors visible.
    pub visible: bool,
    /// Core 2.1 `boundingVolume` (box/sphere shape + TRS in node-local space).
    /// `shape` indexes `GltfScene::shapes`.
    pub bounding_volume: Option<crate::gltf21::BoundingVolume>,
}

#[derive(Debug, Clone)]
pub struct GltfCamera {
    pub name: String,
    pub camera_type: String,
    pub fov_y: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
    pub position: Vec3,
    pub direction: Vec3,
}

#[derive(Debug, Clone)]
pub struct GltfLight {
    pub name: String,
    pub light_type: String,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cone_angle: f32,
    pub outer_cone_angle: f32,
    pub position: Vec3,
    pub direction: Vec3,
    /// False when every node referencing this light is effectively invisible
    /// (own visibility AND all ancestors). Updated by `flatten_scene`.
    pub visible: bool,
}

// ---------------------------------------------------------------------------
// Dynamic (4D) Gaussian splats: morph-target keyframe animation.
// See docs/lux-4d-spec.md and mobiledlss/gltf/dyn_splat_gltf.py (reference
// writer/reader for the MOBILEDLSS_dynamic_splats convention).
// ---------------------------------------------------------------------------

/// One sparse morph target: deltas from the base attributes at `indices`.
#[derive(Default, Clone)]
pub struct SplatMorphTarget {
    /// Global indices into the base splat arrays.
    pub indices: Vec<u32>,
    pub dpos: Vec<[f32; 3]>,
    pub drot: Vec<[f32; 4]>,
    pub dsh0: Vec<[f32; 3]>,
}

/// One animation keyframe: a time (seconds) and the per-target weight vector
/// at that time (typically one-hot; keyframes[0] is all-zero -- the base).
#[derive(Default, Clone)]
pub struct SplatKeyframe {
    pub time: f32,
    pub weights: Vec<f32>,
}

#[derive(Default, Clone)]
pub struct SplatDynamics {
    pub has_motion: bool,
    /// Length K (one per non-base keyframe).
    pub targets: Vec<SplatMorphTarget>,
    /// Length K+1; keyframes[0] is the base (all-zero weights).
    pub keyframes: Vec<SplatKeyframe>,
    /// mesh.extras.MOBILEDLSS_dynamic_splats, when present (informative --
    /// the animation above is authoritative for interpolation semantics).
    pub extras_frames: Vec<i64>,
    pub extras_fps: Option<f32>,
    pub rotation_blend: String,
}

/// Result of evaluating the animation at a point in time.
#[derive(Clone, Copy, Debug)]
pub struct SplatMorphState {
    /// Valid index into `dynamics.targets` / the segment list.
    pub high_target_index: usize,
    /// Valid index into `dynamics.targets`, or `None` for the first segment
    /// (whose "low" side is the base frame).
    pub low_target_index: Option<usize>,
    pub weight_low: f32,
    pub weight_high: f32,
}

/// Evaluate the animation at `time_seconds`, clamped to the keyframe range.
pub fn evaluate_splat_morph_state(dyn_: &SplatDynamics, time_seconds: f32) -> SplatMorphState {
    if !dyn_.has_motion || dyn_.keyframes.len() < 2 || dyn_.targets.is_empty() {
        return SplatMorphState { high_target_index: 0, low_target_index: None, weight_low: 0.0, weight_high: 0.0 };
    }
    let kf = &dyn_.keyframes;
    let mut t = time_seconds;
    if t <= kf[0].time {
        return SplatMorphState { high_target_index: 0, low_target_index: None, weight_low: 0.0, weight_high: 0.0 };
    }
    if t >= kf[kf.len() - 1].time {
        t = kf[kf.len() - 1].time;
    }
    let mut i = 0usize;
    while i + 1 < kf.len() {
        if t <= kf[i + 1].time { break; }
        i += 1;
    }
    if i + 1 >= kf.len() { i = kf.len() - 2; }
    let (t0, t1) = (kf[i].time, kf[i + 1].time);
    let alpha = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1.0 };
    SplatMorphState {
        high_target_index: i,
        low_target_index: if i >= 1 { Some(i - 1) } else { None },
        weight_low: 1.0 - alpha,
        weight_high: alpha,
    }
}

/// Map an integer video-frame index to a time in seconds: `frame / fps` when
/// `extras_fps` is present, otherwise index directly into the animation's
/// own keyframe times (clamped).
pub fn splat_frame_to_time(dyn_: &SplatDynamics, frame: i64) -> f32 {
    if let Some(fps) = dyn_.extras_fps {
        return frame as f32 / fps;
    }
    if dyn_.keyframes.is_empty() { return 0.0; }
    let idx = frame.clamp(0, dyn_.keyframes.len() as i64 - 1) as usize;
    dyn_.keyframes[idx].time
}

/// A precomputed per-segment (union of the segment's low+high target sparse
/// indices) delta list, ready to feed a GPU morph-apply pass or CPU
/// evaluation. Segment `i` pairs low=targets[i-1] (or none if i==0) with
/// high=targets[i]. Call once at load time.
#[derive(Default, Clone)]
pub struct SplatMorphSegment {
    pub index: Vec<u32>,
    pub dpos_lo: Vec<[f32; 3]>,
    pub dpos_hi: Vec<[f32; 3]>,
    pub drot_lo: Vec<[f32; 4]>,
    pub drot_hi: Vec<[f32; 4]>,
    pub dsh0_lo: Vec<[f32; 3]>,
    pub dsh0_hi: Vec<[f32; 3]>,
}

pub fn build_splat_morph_segments(dyn_: &SplatDynamics) -> Vec<SplatMorphSegment> {
    use std::collections::HashMap;
    let num_targets = dyn_.targets.len();
    let mut segments = Vec::with_capacity(num_targets);
    for seg in 0..num_targets {
        let lo = if seg >= 1 { Some(&dyn_.targets[seg - 1]) } else { None };
        let hi = &dyn_.targets[seg];

        let mut union_idx: Vec<u32> = hi.indices.clone();
        if let Some(lo) = lo { union_idx.extend_from_slice(&lo.indices); }
        union_idx.sort_unstable();
        union_idx.dedup();

        let lo_map: HashMap<u32, usize> = lo.map(|l| l.indices.iter().enumerate().map(|(i, &v)| (v, i)).collect()).unwrap_or_default();
        let hi_map: HashMap<u32, usize> = hi.indices.iter().enumerate().map(|(i, &v)| (v, i)).collect();

        let n = union_idx.len();
        let mut s = SplatMorphSegment {
            index: union_idx.clone(),
            dpos_lo: vec![[0.0; 3]; n], dpos_hi: vec![[0.0; 3]; n],
            drot_lo: vec![[0.0; 4]; n], drot_hi: vec![[0.0; 4]; n],
            dsh0_lo: vec![[0.0; 3]; n], dsh0_hi: vec![[0.0; 3]; n],
        };
        for (u, &idx) in union_idx.iter().enumerate() {
            if let (Some(lo), Some(&li)) = (lo, lo_map.get(&idx)) {
                s.dpos_lo[u] = lo.dpos[li];
                s.drot_lo[u] = lo.drot[li];
                s.dsh0_lo[u] = lo.dsh0[li];
            }
            if let Some(&hi_i) = hi_map.get(&idx) {
                s.dpos_hi[u] = hi.dpos[hi_i];
                s.drot_hi[u] = hi.drot[hi_i];
                s.dsh0_hi[u] = hi.dsh0[hi_i];
            }
        }
        segments.push(s);
    }
    segments
}

/// Evaluate the full animation (all splats) at `time_seconds`, generically
/// (loops over whichever target weights are nonzero -- correct for the
/// common <=2-active-keyframe case produced by the reference LINEAR/one-hot
/// sampler, and for arbitrary weight vectors alike). Returns
/// (positions, rotations (renormalized), sh0) as vec4-padded flat arrays
/// matching `GaussianSplatData::positions`/`rotations`'s layout.
pub fn evaluate_splat_dynamics_at(
    dyn_: &SplatDynamics,
    base_positions: &[[f32; 4]],
    base_rotations: &[[f32; 4]],
    base_sh0: &[[f32; 4]],
    time_seconds: f32,
) -> (Vec<[f32; 4]>, Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let mut pos = base_positions.to_vec();
    let mut rot = base_rotations.to_vec();
    let mut sh0 = base_sh0.to_vec();
    let state = evaluate_splat_morph_state(dyn_, time_seconds);
    let mut apply = |target_idx: usize, w: f32| {
        if w == 0.0 { return; }
        let t = &dyn_.targets[target_idx];
        for (k, &idx) in t.indices.iter().enumerate() {
            let i = idx as usize;
            for c in 0..3 { pos[i][c] += w * t.dpos[k][c]; }
            for c in 0..4 { rot[i][c] += w * t.drot[k][c]; }
            for c in 0..3 { sh0[i][c] += w * t.dsh0[k][c]; }
        }
    };
    if let Some(lo) = state.low_target_index { apply(lo, state.weight_low); }
    apply(state.high_target_index, state.weight_high);
    for r in rot.iter_mut() {
        let len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]).sqrt();
        if len > 1e-8 { for c in 0..4 { r[c] /= len; } }
    }
    (pos, rot, sh0)
}

/// Gaussian splat data extracted from KHR_gaussian_splatting glTF extension.
pub struct GaussianSplatData {
    pub positions: Vec<[f32; 4]>,
    pub rotations: Vec<[f32; 4]>,
    pub scales: Vec<[f32; 4]>,
    pub opacities: Vec<f32>,
    pub sh_coefficients: Vec<Vec<[f32; 4]>>,
    pub sh_degree: u32,
    pub num_splats: u32,
    pub has_splats: bool,
    /// True when loaded from KHR_gaussian_splatting extension (opacities are linear [0,1],
    /// need logit conversion for shader compatibility).
    pub khr_format: bool,
    /// KHR_gaussian_splatting extension-object `colorSpace`, when present
    /// ("srgb_rec709_display" or "lin_rec709_display"; defaults to the
    /// spec's implicit sRGB assumption when the extension object is absent).
    pub color_space: String,
    pub kernel: String,
    /// Dynamic (morph-target-animated) splats, when the source glTF's splat
    /// primitive has `targets`. Static assets leave this default
    /// (`has_motion == false`).
    pub dynamics: SplatDynamics,
}

impl Default for GaussianSplatData {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            rotations: Vec::new(),
            scales: Vec::new(),
            opacities: Vec::new(),
            sh_coefficients: Vec::new(),
            sh_degree: 0,
            num_splats: 0,
            has_splats: false,
            khr_format: false,
            color_space: "srgb_rec709_display".to_string(),
            kernel: "ellipse".to_string(),
            dynamics: SplatDynamics::default(),
        }
    }
}

pub struct GltfScene {
    pub meshes: Vec<GltfMesh>,
    pub materials: Vec<GltfMaterial>,
    pub nodes: Vec<GltfNode>,
    pub cameras: Vec<GltfCamera>,
    pub lights: Vec<GltfLight>,
    pub root_nodes: Vec<usize>,
    /// Maps glTF mesh index → (start, count) in `meshes` vec (one entry per primitive).
    pub mesh_primitive_ranges: Vec<(usize, usize)>,
    /// Gaussian splat data from KHR_gaussian_splatting extension (if present).
    pub splat_data: GaussianSplatData,
    /// Top-level `shapes` of the asset (+ shapes of instantiated external assets,
    /// appended after them; `BoundingVolume::shape` indexes this vec).
    pub shapes: Vec<crate::gltf21::GltfShape>,
    /// `uniqueIds` of the top-level asset: uid -> pointer + typed target.
    /// Node targets index `nodes`, mesh targets index `mesh_primitive_ranges`.
    pub unique_ids: std::collections::BTreeMap<String, crate::gltf21::UniqueId>,
    /// Number of `node.externalAsset` instances instantiated directly by this asset.
    pub external_asset_instances: usize,
}

impl GltfScene {
    /// Look up a unique ID (top-level asset namespace).
    pub fn find_unique_id(&self, uid: &str) -> Option<&crate::gltf21::UniqueId> {
        self.unique_ids.get(uid)
    }

    /// Node a unique ID points at, if it names a node.
    pub fn node_by_unique_id(&self, uid: &str) -> Option<&GltfNode> {
        match self.unique_ids.get(uid)?.target {
            crate::gltf21::UidTarget::Node(i) => self.nodes.get(i),
            _ => None,
        }
    }

    /// Conservative world-space AABB of node `i`'s bounding volume (uses the
    /// node's current `world_transform`; run `flatten_scene` first).
    pub fn node_bounding_aabb(&self, i: usize) -> Option<(Vec3, Vec3)> {
        let n = self.nodes.get(i)?;
        let bv = n.bounding_volume.as_ref()?;
        crate::gltf21::bounding_volume_world_aabb(bv, &self.shapes, n.world_transform)
    }
}

pub struct DrawItem {
    pub world_transform: Mat4,
    pub mesh_index: usize,
    pub material_index: usize,
}

pub struct DrawRange {
    pub index_offset: u32,
    pub index_count: u32,
    pub material_index: usize,
}

// ===========================================================================
// Scene traversal
// ===========================================================================

/// Traverse the scene graph and produce a flat draw list sorted by material.
pub fn flatten_scene(scene: &mut GltfScene) -> Vec<DrawItem> {
    let mut items = Vec::new();

    fn traverse(
        scene: &mut GltfScene,
        node_idx: usize,
        parent_world: Mat4,
        parent_visible: bool,
        items: &mut Vec<DrawItem>,
    ) {
        let local = scene.nodes[node_idx].local_transform;
        let world = parent_world * local;
        scene.nodes[node_idx].world_transform = world;

        // Hidden node => whole subtree hidden (transforms are still computed
        // so cameras/lights keep working; cameras are unaffected by visibility).
        let visible = parent_visible && scene.nodes[node_idx].visible;

        let mesh_idx = scene.nodes[node_idx].mesh_index;
        if mesh_idx >= 0 && visible {
            let mi = mesh_idx as usize;
            if mi < scene.mesh_primitive_ranges.len() {
                let (start, count) = scene.mesh_primitive_ranges[mi];
                for pi in start..start + count {
                    items.push(DrawItem {
                        world_transform: world,
                        mesh_index: pi,
                        material_index: scene.meshes[pi].material_index,
                    });
                }
            } else if mi < scene.meshes.len() {
                items.push(DrawItem {
                    world_transform: world,
                    mesh_index: mi,
                    material_index: scene.meshes[mi].material_index,
                });
            }
        }

        let children: Vec<usize> = scene.nodes[node_idx].children.clone();
        for child in children {
            if child < scene.nodes.len() {
                traverse(scene, child, world, visible, items);
            }
        }
    }

    let roots: Vec<usize> = scene.root_nodes.clone();
    for root in roots {
        if root < scene.nodes.len() {
            traverse(scene, root, Mat4::IDENTITY, true, &mut items);
        }
    }

    // A light is visible if no node references it, or any referencing node is
    // effectively visible (own AND all ancestors).
    let mut referenced = vec![false; scene.lights.len()];
    let mut any_visible = vec![false; scene.lights.len()];
    for ni in 0..scene.nodes.len() {
        let li = scene.nodes[ni].light_index;
        if li >= 0 && (li as usize) < scene.lights.len() {
            let mut eff = true;
            let mut cur = ni as i32;
            let mut guard = 0;
            while cur >= 0 && guard <= scene.nodes.len() {
                eff &= scene.nodes[cur as usize].visible;
                cur = scene.nodes[cur as usize].parent;
                guard += 1;
            }
            referenced[li as usize] = true;
            any_visible[li as usize] |= eff;
        }
    }
    for li in 0..scene.lights.len() {
        scene.lights[li].visible = !referenced[li] || any_visible[li];
    }

    // Extract light positions/directions from node world transforms.
    // We iterate by index to avoid simultaneous borrows of nodes and lights.
    for ni in 0..scene.nodes.len() {
        let light_index = scene.nodes[ni].light_index;
        if light_index >= 0 && (light_index as usize) < scene.lights.len() {
            let world = scene.nodes[ni].world_transform;
            let li = light_index as usize;
            // Position from column 3 (w_axis) of world transform
            scene.lights[li].position = Vec3::new(
                world.w_axis.x,
                world.w_axis.y,
                world.w_axis.z,
            );
            // Direction: transform -Z through the rotation part of the world matrix
            let dir = world.transform_vector3(Vec3::new(0.0, 0.0, -1.0));
            scene.lights[li].direction = dir.normalize_or_zero();
        }
    }

    items.sort_by_key(|d| d.material_index);
    items
}

// ===========================================================================
// Loading
// ===========================================================================

/// Decode a glTF image to RGBA u8 pixels using the `image` crate.
fn decode_gltf_image(gltf_image: &gltf::image::Data) -> Option<TextureImage> {
    let (width, height) = (gltf_image.width, gltf_image.height);
    let pixels = &gltf_image.pixels;

    // The gltf crate already decodes images; we just need to ensure RGBA8 format
    let rgba_pixels = match gltf_image.format {
        gltf::image::Format::R8G8B8A8 => {
            // Already RGBA8
            pixels.clone()
        }
        gltf::image::Format::R8G8B8 => {
            // Convert RGB to RGBA
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            for chunk in pixels.chunks(3) {
                rgba.push(chunk[0]);
                rgba.push(chunk[1]);
                rgba.push(chunk[2]);
                rgba.push(255);
            }
            rgba
        }
        gltf::image::Format::R8 => {
            // Grayscale to RGBA
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            for &v in pixels {
                rgba.push(v);
                rgba.push(v);
                rgba.push(v);
                rgba.push(255);
            }
            rgba
        }
        gltf::image::Format::R8G8 => {
            // RG to RGBA (common for normal maps or metallic-roughness)
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            for chunk in pixels.chunks(2) {
                rgba.push(chunk[0]);
                rgba.push(chunk[1]);
                rgba.push(0);
                rgba.push(255);
            }
            rgba
        }
        gltf::image::Format::R16 | gltf::image::Format::R16G16 |
        gltf::image::Format::R16G16B16 | gltf::image::Format::R16G16B16A16 => {
            // 16-bit formats: convert to 8-bit RGBA
            let component_count = match gltf_image.format {
                gltf::image::Format::R16 => 1,
                gltf::image::Format::R16G16 => 2,
                gltf::image::Format::R16G16B16 => 3,
                gltf::image::Format::R16G16B16A16 => 4,
                _ => unreachable!(),
            };
            let mut rgba = Vec::with_capacity((width * height * 4) as usize);
            for pixel_idx in 0..(width * height) as usize {
                let base = pixel_idx * component_count * 2;
                let mut channels = [0u8; 4];
                for c in 0..component_count {
                    let offset = base + c * 2;
                    if offset + 1 < pixels.len() {
                        let val16 = u16::from_le_bytes([pixels[offset], pixels[offset + 1]]);
                        channels[c] = (val16 >> 8) as u8;
                    }
                }
                // Fill missing channels
                if component_count == 1 {
                    channels[1] = channels[0];
                    channels[2] = channels[0];
                }
                if component_count < 4 {
                    channels[3] = 255;
                }
                rgba.extend_from_slice(&channels);
            }
            rgba
        }
        _ => {
            // Unknown format, skip
            return None;
        }
    };

    if rgba_pixels.len() == (width * height * 4) as usize {
        Some(TextureImage {
            pixels: rgba_pixels,
            width,
            height,
        })
    } else {
        None
    }
}

/// Extract a texture image by glTF texture index.
fn extract_texture(
    images: &[gltf::image::Data],
    texture: Option<gltf::Texture>,
) -> Option<TextureImage> {
    let tex = texture?;
    let img_index = tex.source().index();
    if img_index < images.len() {
        decode_gltf_image(&images[img_index])
    } else {
        None
    }
}

/// Import glTF without validation (KHR_gaussian_splatting uses custom attribute
/// names like "KHR_gaussian_splatting:ROTATION" that the gltf crate's strict
/// validation rejects as invalid semantic names).
///
/// The GLB container (v2 and v3), buffers and images are handled by
/// `crate::gltf21`; the `gltf` crate only ever sees the main JSON. Accessors
/// with component types the crate cannot represent (float16/float64/int32/
/// int64/uint64) are promoted to float32 first. Returns the raw JSON as well.
fn import_without_validation(
    file_data: Vec<u8>,
    base: Option<&Path>,
    aliases: &crate::gltf21::Aliases,
    label: &str,
) -> Result<(gltf::Document, Vec<gltf::buffer::Data>, Vec<gltf::image::Data>, JsonValue), String> {
    let mut container = crate::gltf21::Container::from_bytes(file_data)
        .map_err(|e| format!("Failed to parse glTF {}: {}", label, e))?;
    crate::gltf21::validate_21(&container.json)
        .map_err(|e| format!("Invalid glTF 2.1 asset {}: {}", label, e))?;
    crate::gltf21::validate_container_21(&container)
        .map_err(|e| format!("Invalid glTF 2.1 asset {}: {}", label, e))?;
    let mut buffers = crate::gltf21::resolve_buffers(&container, base, aliases)
        .map_err(|e| format!("Failed to load glTF buffers {}: {}", label, e))?;
    let promoted = crate::gltf21::promote_extended_accessors(&mut container.json, &mut buffers);
    if promoted > 0 {
        container.json_patched = true;
    }
    let gltf_data = if container.json_patched {
        gltf::Gltf::from_slice_without_validation(&container.json_bytes())
    } else {
        // Hand the crate the pristine JSON bytes (avoids a re-serialise).
        match &container.glb {
            Some(glb) => {
                let c = glb.chunks.iter().find(|c| c.ty == crate::gltf21::CHUNK_JSON).unwrap();
                gltf::Gltf::from_slice_without_validation(&container.data[c.start..c.start + c.len])
            }
            None => gltf::Gltf::from_slice_without_validation(&container.data),
        }
    }
    .map_err(|e| format!("Failed to parse glTF {}: {}", label, e))?;
    let document = gltf_data.document;
    let images = crate::gltf21::import_images(&container, &buffers, base, aliases);
    Ok((document, buffers, images, container.json))
}

/// Shared state while resolving nested external assets.
#[derive(Default)]
struct ExternalCtx {
    /// Identities of the assets currently being loaded (cycle detection).
    stack: Vec<String>,
    /// Fully loaded nested assets keyed by identity + alias signature.
    cache: std::collections::HashMap<String, std::rc::Rc<GltfScene>>,
}

const MAX_EXTERNAL_DEPTH: usize = 32;

/// Load a .glb or .gltf file (including any external assets it references).
pub fn load_gltf(path: &Path) -> Result<GltfScene, String> {
    let file_data = std::fs::read(path)
        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let mut ctx = ExternalCtx::default();
    ctx.stack.push(
        std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf()).to_string_lossy().into_owned(),
    );
    load_asset(file_data, path.parent(), &crate::gltf21::Aliases::new(), &mut ctx, false, &path.display().to_string())
}

/// Load one asset from memory. `nested` = loaded through `node.externalAsset`:
/// only the default scene's roots are exposed.
fn load_asset(
    file_data: Vec<u8>,
    base: Option<&Path>,
    aliases: &crate::gltf21::Aliases,
    ctx: &mut ExternalCtx,
    nested: bool,
    label: &str,
) -> Result<GltfScene, String> {
    let (document, buffers, images, raw_json) =
        import_without_validation(file_data, base, aliases, label)?;
    let raw_gltf: Option<JsonValue> = Some(raw_json);
    let node_own_visible: Vec<bool> = crate::gltf21::own_node_visibility(raw_gltf.as_ref().unwrap());
    let node_effective_visible = crate::gltf21::effective_node_visibility(raw_gltf.as_ref().unwrap());
    let n_vis_anim = crate::gltf21::count_visibility_animation_channels(raw_gltf.as_ref().unwrap());
    if n_vis_anim > 0 {
        log::warn!(
            "{} animation channel(s) target node visibility; the playground has no node-animation player, so animated visibility is parsed but not applied",
            n_vis_anim
        );
    }

    info!("Loaded glTF: {} images, {} materials", images.len(), document.materials().len());

    let mut scene = GltfScene {
        meshes: Vec::new(),
        materials: Vec::new(),
        nodes: Vec::new(),
        cameras: Vec::new(),
        lights: Vec::new(),
        root_nodes: Vec::new(),
        mesh_primitive_ranges: Vec::new(),
        splat_data: GaussianSplatData::default(),
        shapes: crate::gltf21::parse_shapes(raw_gltf.as_ref().unwrap()),
        unique_ids: crate::gltf21::parse_unique_ids(raw_gltf.as_ref().unwrap()),
        external_asset_instances: 0,
    };

    // --- Materials (with texture extraction) ---
    let all_textures: Vec<gltf::Texture> = document.textures().collect();
    for mat in document.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let bc = pbr.base_color_factor();

        let base_color_image = extract_texture(&images, pbr.base_color_texture().map(|t| t.texture()));
        let base_color_uv_xform = pbr.base_color_texture()
            .and_then(|info| info.texture_transform())
            .map(|t| UvTransform {
                offset: t.offset(),
                scale: t.scale(),
                rotation: t.rotation(),
            })
            .unwrap_or_default();

        let normal_image = extract_texture(&images, mat.normal_texture().map(|t| t.texture()));
        // NormalTexture does not expose texture_transform() directly; use default
        let normal_uv_xform = UvTransform::default();

        let metallic_roughness_image = extract_texture(&images, pbr.metallic_roughness_texture().map(|t| t.texture()));
        let metallic_roughness_uv_xform = pbr.metallic_roughness_texture()
            .and_then(|info| info.texture_transform())
            .map(|t| UvTransform {
                offset: t.offset(),
                scale: t.scale(),
                rotation: t.rotation(),
            })
            .unwrap_or_default();

        let occlusion_image = extract_texture(&images, mat.occlusion_texture().map(|t| t.texture()));
        let emissive_image = extract_texture(&images, mat.emissive_texture().map(|t| t.texture()));

        // --- KHR_materials_* extensions ---
        // Clearcoat: parsed from raw extension JSON (gltf crate v1.4.1 lacks built-in support)
        let (has_clearcoat, clearcoat_factor, clearcoat_roughness_factor,
             clearcoat_image, clearcoat_roughness_image) =
            if let Some(cc_val) = mat.extension_value("KHR_materials_clearcoat") {
                let cc_factor = cc_val.get("clearcoatFactor")
                    .and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let cc_rough = cc_val.get("clearcoatRoughnessFactor")
                    .and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let cc_tex = cc_val.get("clearcoatTexture")
                    .and_then(|t| t.get("index"))
                    .and_then(|v| v.as_u64())
                    .and_then(|idx| all_textures.get(idx as usize))
                    .and_then(|tex| extract_texture(&images, Some(tex.clone())));
                let cc_rough_tex = cc_val.get("clearcoatRoughnessTexture")
                    .and_then(|t| t.get("index"))
                    .and_then(|v| v.as_u64())
                    .and_then(|idx| all_textures.get(idx as usize))
                    .and_then(|tex| extract_texture(&images, Some(tex.clone())));
                (true, cc_factor, cc_rough, cc_tex, cc_rough_tex)
            } else {
                (false, 0.0, 0.0, None, None)
            };

        // Sheen: parsed from raw extension JSON (gltf crate v1.4.1 lacks built-in support)
        let (has_sheen, sheen_color_factor, sheen_roughness_factor, sheen_color_image) =
            if let Some(sh_val) = mat.extension_value("KHR_materials_sheen") {
                let sh_color = if let Some(arr) = sh_val.get("sheenColorFactor").and_then(|v| v.as_array()) {
                    let r = arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                    let g = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                    let b = arr.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                    [r, g, b]
                } else {
                    [0.0, 0.0, 0.0]
                };
                let sh_rough = sh_val.get("sheenRoughnessFactor")
                    .and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let sh_tex = sh_val.get("sheenColorTexture")
                    .and_then(|t| t.get("index"))
                    .and_then(|v| v.as_u64())
                    .and_then(|idx| all_textures.get(idx as usize))
                    .and_then(|tex| extract_texture(&images, Some(tex.clone())));
                (true, sh_color, sh_rough, sh_tex)
            } else {
                (false, [0.0, 0.0, 0.0], 0.0, None)
            };

        // Transmission: uses gltf crate's built-in API
        let (has_transmission, transmission_factor, transmission_image) =
            if let Some(tr) = mat.transmission() {
                let tr_tex = tr.transmission_texture().and_then(|t| {
                    extract_texture(&images, Some(t.texture()))
                });
                (true, tr.transmission_factor(), tr_tex)
            } else {
                (false, 0.0, None)
            };

        let ior = mat.ior().unwrap_or(1.5);
        // Core glTF 2.1 `emissiveStrength` (gated on minVersion) and
        // KHR_materials_emissive_strength map to the same value.
        let emissive_strength = mat
            .index()
            .and_then(|i| raw_gltf.as_ref().and_then(|j| crate::gltf21::core_emissive_strength(j, i)))
            .or_else(|| mat.emissive_strength())
            .unwrap_or(1.0);
        let is_unlit = mat.unlit();

        let mat_name = mat.name().unwrap_or("unnamed").to_string();
        info!(
            "Material '{}': base_color={}, normal={}, metallic_roughness={}, occlusion={}, emissive={}",
            mat_name,
            base_color_image.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.width, i.height)),
            normal_image.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.width, i.height)),
            metallic_roughness_image.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.width, i.height)),
            occlusion_image.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.width, i.height)),
            emissive_image.as_ref().map_or("none".to_string(), |i| format!("{}x{}", i.width, i.height)),
        );

        scene.materials.push(GltfMaterial {
            name: mat_name,
            base_color: bc,
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: mat.emissive_factor(),
            alpha_mode: match mat.alpha_mode() {
                gltf::material::AlphaMode::Opaque => "OPAQUE",
                gltf::material::AlphaMode::Mask => "MASK",
                gltf::material::AlphaMode::Blend => "BLEND",
            }
            .to_string(),
            alpha_cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            double_sided: mat.double_sided(),
            base_color_image,
            normal_image,
            metallic_roughness_image,
            occlusion_image,
            emissive_image,
            has_clearcoat,
            clearcoat_factor,
            clearcoat_roughness_factor,
            clearcoat_image,
            clearcoat_roughness_image,
            has_sheen,
            sheen_color_factor,
            sheen_roughness_factor,
            sheen_color_image,
            has_transmission,
            transmission_factor,
            transmission_image,
            ior,
            emissive_strength,
            is_unlit,
            base_color_uv_xform,
            normal_uv_xform,
            metallic_roughness_uv_xform,
            custom_float_properties: std::collections::BTreeMap::new(),
            custom_vec4_properties: std::collections::BTreeMap::new(),
        });

        // Load custom properties from glTF extras
        if let Some(raw_extras) = mat.extras().as_ref() {
            if let Ok(extras_json) = serde_json::from_str::<serde_json::Value>(raw_extras.get()) {
                if let Some(lux_props) = extras_json.get("lux_properties").and_then(|v| v.as_object()) {
                    let current_mat = scene.materials.last_mut().unwrap();
                    for (key, val) in lux_props {
                        if let Some(f) = val.as_f64() {
                            current_mat.custom_float_properties.insert(key.clone(), f as f32);
                        }
                    }
                }
            }
        }
    }
    if scene.materials.is_empty() {
        scene.materials.push(GltfMaterial::default());
    }

    // --- Meshes ---
    for mesh in document.meshes() {
        let prim_start = scene.meshes.len();
        for prim in mesh.primitives() {
            // Skip POINTS primitives (splats) — they are handled separately below
            if prim.mode() == gltf::mesh::Mode::Points {
                continue;
            }
            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));

            // Vertex attributes: the gltf crate's typed readers only accept
            // float accessors (and normalised-int texcoords), so quantized
            // attributes (glTF 2.1 / KHR_mesh_quantization) go through
            // `gltf21::read_accessor_floats`, which converts int8/uint8/
            // int16/uint16 (normalised or by value) to f32.
            let read_vec = |sem: gltf::Semantic, n: usize| -> Vec<f32> {
                prim.get(&sem)
                    .and_then(|acc| crate::gltf21::read_accessor_floats(&acc, &buffers))
                    .filter(|(_, c)| *c >= n)
                    .map(|(v, c)| {
                        if c == n { v } else {
                            v.chunks(c).flat_map(|ch| ch[..n].iter().copied()).collect()
                        }
                    })
                    .unwrap_or_default()
            };

            let positions: Vec<[f32; 3]> = read_vec(gltf::Semantic::Positions, 3)
                .chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

            if positions.is_empty() {
                continue;
            }

            let normals: Vec<[f32; 3]> = read_vec(gltf::Semantic::Normals, 3)
                .chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();

            // The vertex format has a single UV set. Use the set the material
            // references (its base-colour texture, else the first textured
            // slot); if the primitive lacks that set (TEXCOORD_n gaps are legal
            // in 2.1) fall back to the lowest set present. Never assumes set 0.
            let wanted_set = {
                let m = prim.material();
                let pbr = m.pbr_metallic_roughness();
                pbr.base_color_texture().map(|t| t.tex_coord())
                    .or_else(|| m.normal_texture().map(|t| t.tex_coord()))
                    .or_else(|| pbr.metallic_roughness_texture().map(|t| t.tex_coord()))
                    .or_else(|| m.emissive_texture().map(|t| t.tex_coord()))
                    .or_else(|| m.occlusion_texture().map(|t| t.tex_coord()))
                    .unwrap_or(0)
            };
            let uv_set = if prim.get(&gltf::Semantic::TexCoords(wanted_set)).is_some() {
                Some(wanted_set)
            } else {
                (0..8u32).find(|&s| prim.get(&gltf::Semantic::TexCoords(s)).is_some())
            };
            let texcoords: Vec<[f32; 2]> = uv_set
                .map(|s| read_vec(gltf::Semantic::TexCoords(s), 2))
                .unwrap_or_default()
                .chunks_exact(2).map(|c| [c[0], c[1]]).collect();

            let tangents: Vec<[f32; 4]> = read_vec(gltf::Semantic::Tangents, 4)
                .chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();

            let has_tangents = !tangents.is_empty();

            let mut vertices = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                vertices.push(GltfVertex {
                    position: positions[i],
                    normal: if i < normals.len() {
                        normals[i]
                    } else {
                        [0.0, 1.0, 0.0]
                    },
                    uv: if i < texcoords.len() {
                        texcoords[i]
                    } else {
                        [0.0, 0.0]
                    },
                    tangent: if i < tangents.len() {
                        tangents[i]
                    } else {
                        [1.0, 0.0, 0.0, 1.0]
                    },
                });
            }

            let indices: Vec<u32> = reader
                .read_indices()
                .map(|iter| iter.into_u32().collect())
                .unwrap_or_else(|| (0..vertices.len() as u32).collect());

            let mat_idx = prim.material().index().unwrap_or(0);

            scene.meshes.push(GltfMesh {
                name: mesh.name().unwrap_or("unnamed").to_string(),
                vertex_stride: std::mem::size_of::<GltfVertex>(),
                vertices,
                indices,
                material_index: mat_idx,
                has_tangents,
            });
        }
        scene.mesh_primitive_ranges.push((prim_start, scene.meshes.len() - prim_start));
    }

    // --- KHR_gaussian_splatting ---
    // Scan primitives for POINTS mode with the KHR_gaussian_splatting extension.
    // The extension stores splat attributes (position, rotation, scale, opacity, SH)
    // as regular glTF accessors referenced from the primitive's extension JSON.
    // Supports multi-primitive merging: accumulates ALL splat primitives across all meshes,
    // with zero-padding for SH degree mismatches between primitives.

    // Per-primitive metadata for deferred node transform application
    struct SplatPrimInfo {
        mesh_index: usize,    // glTF mesh index this primitive belongs to
        start_splat: usize,   // index of first splat in accumulated arrays
        splat_count: usize,   // number of splats in this primitive
    }
    let mut splat_prim_infos: Vec<SplatPrimInfo> = Vec::new();
    let mut global_max_sh_degree: u32 = 0;

    // Helper: read a float accessor by index from the buffer data.
    // Accessors of any (supported) component type, normalised/quantized values
    // converted to f32 (float16/float64/int32 were promoted to float32 at import).
    let read_accessor_f32 = |acc_idx: usize| -> Vec<f32> {
        document
            .accessors()
            .nth(acc_idx)
            .and_then(|accessor| crate::gltf21::read_accessor_floats(&accessor, &buffers))
            .map(|(v, _)| v)
            .unwrap_or_default()
    };

    // Read a (possibly sparse) accessor as compact (index, value) pairs,
    // without materializing a full dense array. Morph target deltas are
    // typically sparse with **no bufferView** (dense base implicitly all
    // zero) -- `read_accessor_f32` above returns empty for those (it only
    // handles the `accessor.view()` case), so dynamic-splat parsing needs
    // this dedicated sparse-aware reader. The gltf crate exposes
    // `accessor.sparse()` directly (no custom JSON scanning needed here,
    // unlike the KHR_gaussian_splatting extension object itself).
    let read_sparse_accessor_f32 = |acc_idx: usize| -> (Vec<u32>, Vec<f32>) {
        let Some(accessor) = document.accessors().nth(acc_idx) else {
            return (Vec::new(), Vec::new());
        };
        let comp_count = match accessor.dimensions() {
            gltf::accessor::Dimensions::Scalar => 1,
            gltf::accessor::Dimensions::Vec2 => 2,
            gltf::accessor::Dimensions::Vec3 => 3,
            gltf::accessor::Dimensions::Vec4 => 4,
            _ => 1,
        };
        if let Some(sparse) = accessor.sparse() {
            let count = sparse.count();
            let indices_acc = sparse.indices();
            let idx_view = indices_acc.view();
            let idx_buf = &buffers[idx_view.buffer().index()];
            let idx_offset = idx_view.offset() + indices_acc.offset();
            let idx_comp_size = indices_acc.index_type().size();
            let mut indices = Vec::with_capacity(count);
            for i in 0..count {
                let off = idx_offset + i * idx_comp_size;
                let v: u32 = match idx_comp_size {
                    1 => idx_buf[off] as u32,
                    2 => u16::from_le_bytes([idx_buf[off], idx_buf[off + 1]]) as u32,
                    4 => u32::from_le_bytes([
                        idx_buf[off], idx_buf[off + 1], idx_buf[off + 2], idx_buf[off + 3],
                    ]),
                    _ => 0,
                };
                indices.push(v);
            }

            let values_acc = sparse.values();
            let val_view = values_acc.view();
            let val_buf = &buffers[val_view.buffer().index()];
            let val_offset = val_view.offset() + values_acc.offset();
            let mut values = Vec::with_capacity(count * comp_count);
            for i in 0..count {
                for c in 0..comp_count {
                    let off = val_offset + (i * comp_count + c) * 4;
                    if off + 4 <= val_buf.len() {
                        values.push(f32::from_le_bytes([
                            val_buf[off], val_buf[off + 1], val_buf[off + 2], val_buf[off + 3],
                        ]));
                    } else {
                        values.push(0.0);
                    }
                }
            }
            (indices, values)
        } else {
            // Dense target (valid glTF, just less common): every index is "touched".
            let dense = read_accessor_f32(acc_idx);
            let n = (dense.len() / comp_count.max(1)) as u32;
            ((0..n).collect(), dense)
        }
    };

    for (mi, mesh) in document.meshes().enumerate() {
        // Splats on invisible nodes are skipped: if every node referencing this
        // mesh is effectively hidden, do not load its splat primitives.
        {
            let owners: Vec<usize> = document.nodes()
                .filter(|n| n.mesh().map(|m| m.index()) == Some(mi))
                .map(|n| n.index())
                .collect();
            if !owners.is_empty()
                && owners.iter().all(|&ni| !node_effective_visible.get(ni).copied().unwrap_or(true))
            {
                continue;
            }
        }
        for prim in mesh.primitives() {
            // glTF mode 0 = POINTS
            if prim.mode() != gltf::mesh::Mode::Points {
                continue;
            }

            // Detect gaussian splatting attributes, supporting three layouts:
            //   1. Ratified: KHR_gaussian_splatting:ROTATION etc. living directly in
            //      primitive.attributes (read via raw JSON below, since the gltf
            //      crate's Semantic enum can't represent custom namespaced attribute
            //      names and silently drops them from Primitive::attributes()).
            //   2. Legacy pre-ratification draft: ROTATION/SCALE/OPACITY nested,
            //      unprefixed, under extensions.KHR_gaussian_splatting.attributes.
            //   3. Internal lux fixture convention: _ROTATION/_SCALE/_OPACITY in
            //      primitive.attributes — already shader-native (logit opacity,
            //      log-space scale), even when a redundant extension object with
            //      the same (legacy-style) nested attributes is also present.
            let raw_attrs: Option<&JsonValue> = raw_gltf.as_ref()
                .and_then(|j| j.get("meshes"))
                .and_then(|m| m.get(mi))
                .and_then(|m| m.get("primitives"))
                .and_then(|p| p.get(prim.index()))
                .and_then(|p| p.get("attributes"));

            let find_raw_attr = |suffix: &str| -> Option<u64> {
                raw_attrs
                    .and_then(|a| a.as_object())
                    .and_then(|obj| obj.get(&format!("KHR_gaussian_splatting:{}", suffix)))
                    .and_then(|v| v.as_u64())
            };
            let find_internal_attr = |suffix: &str| -> Option<u64> {
                raw_attrs
                    .and_then(|a| a.as_object())
                    .and_then(|obj| obj.get(&format!("_{}", suffix)))
                    .and_then(|v| v.as_u64())
            };

            let ext_opt = prim.extension_value("KHR_gaussian_splatting").cloned();
            let legacy_ext_attrs = ext_opt.as_ref().and_then(|e| e.get("attributes")).cloned();
            let find_legacy_attr = |suffix: &str| -> Option<u64> {
                legacy_ext_attrs.as_ref()
                    .and_then(|a| a.get(suffix))
                    .and_then(|v| v.as_u64())
            };

            let has_ratified_rotation = find_raw_attr("ROTATION").is_some();
            let has_ratified_scale = find_raw_attr("SCALE").is_some();
            let has_internal_rotation = find_internal_attr("ROTATION").is_some();
            let has_internal_scale = find_internal_attr("SCALE").is_some();
            let has_internal_attrs =
                has_internal_rotation || has_internal_scale || find_internal_attr("OPACITY").is_some();
            let has_legacy_rotation = find_legacy_attr("ROTATION").is_some();
            let has_legacy_scale = find_legacy_attr("SCALE").is_some();

            let has_rotation = has_ratified_rotation || has_internal_rotation || has_legacy_rotation;
            let has_scale = has_ratified_scale || has_internal_scale || has_legacy_scale;
            if !has_rotation && !has_scale {
                continue;
            }

            let is_ratified = has_ratified_rotation || has_ratified_scale;
            let is_legacy_nested_only = !is_ratified && !has_internal_attrs
                && (has_legacy_rotation || has_legacy_scale);

            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));

            // Read positions from the standard POSITION attribute (vec3 -> pad to vec4)
            let prim_positions: Vec<[f32; 4]> = reader
                .read_positions()
                .map(|iter| iter.map(|p| [p[0], p[1], p[2], 1.0]).collect())
                .unwrap_or_default();

            let prim_num_splats = prim_positions.len() as u32;
            if prim_num_splats == 0 {
                continue;
            }

            if scene.splat_data.has_splats {
                info!(
                    "Merging additional splat primitive from mesh: {}",
                    mesh.name().unwrap_or("unnamed")
                );
            } else {
                info!(
                    "Detected KHR_gaussian_splatting primitive in mesh: {}{}",
                    mesh.name().unwrap_or("unnamed"),
                    if is_legacy_nested_only { " (legacy pre-ratification draft layout)" } else { "" }
                );
            }

            // KHR format (opacities linear [0,1], need logit conversion for shader
            // compatibility) applies to the ratified and legacy-nested layouts, but
            // NOT lux's internal shader-native fixture convention — even when a
            // (historically unused, redundant) extension object is also present.
            if is_ratified || is_legacy_nested_only {
                scene.splat_data.khr_format = true;
            }
            if let Some(ext) = &ext_opt {
                if let Some(cs) = ext.get("colorSpace").and_then(|v| v.as_str()) {
                    scene.splat_data.color_space = cs.to_string();
                }
                if let Some(k) = ext.get("kernel").and_then(|v| v.as_str()) {
                    scene.splat_data.kernel = k.to_string();
                }
            }

            let resolve_idx = |suffix: &str| -> Option<u64> {
                find_raw_attr(suffix)
                    .or_else(|| find_internal_attr(suffix))
                    .or_else(|| find_legacy_attr(suffix))
            };

            // Parse rotation accessor (vec4 quaternions)
            let prim_rotations: Vec<[f32; 4]> = resolve_idx("ROTATION")
                .map(|idx| {
                    let raw = read_accessor_f32(idx as usize);
                    raw.chunks(4)
                        .map(|c| [
                            c.first().copied().unwrap_or(0.0),
                            c.get(1).copied().unwrap_or(0.0),
                            c.get(2).copied().unwrap_or(0.0),
                            c.get(3).copied().unwrap_or(1.0),
                        ])
                        .collect()
                })
                .unwrap_or_else(|| vec![[0.0, 0.0, 0.0, 1.0]; prim_num_splats as usize]);

            // Parse scale accessor (vec3 -> pad to vec4)
            let prim_scales: Vec<[f32; 4]> = resolve_idx("SCALE")
                .map(|idx| {
                    let raw = read_accessor_f32(idx as usize);
                    raw.chunks(3)
                        .map(|c| [
                            c.first().copied().unwrap_or(1.0),
                            c.get(1).copied().unwrap_or(1.0),
                            c.get(2).copied().unwrap_or(1.0),
                            0.0,
                        ])
                        .collect()
                })
                .unwrap_or_else(|| vec![[1.0, 1.0, 1.0, 0.0]; prim_num_splats as usize]);

            // Parse opacity accessor (scalar)
            let prim_opacities: Vec<f32> = resolve_idx("OPACITY")
                .map(|idx| read_accessor_f32(idx as usize))
                .unwrap_or_else(|| vec![1.0; prim_num_splats as usize]);

            // Parse spherical harmonics coefficients
            // Extension format: "sh": [{"coefficients": <idx_or_array>, "degree": <N>}, ...]
            //
            // Two sub-formats for "coefficients":
            //   1. Single accessor index (legacy): flat scalar array with all coeffs for degree
            //   2. Array of accessor indices (KHR conformant): one VEC3 accessor per coefficient
            //
            // The shader expects individual coefficient buffers (one per SH basis function).
            // Degree 0: 1 coeff  -> buffer index 0
            // Degree 1: 3 coeffs -> buffer indices 1,2,3
            // Degree 2: 5 coeffs -> buffer indices 4,5,6,7,8
            // Degree 3: 7 coeffs -> buffer indices 9,10,11,12,13,14,15
            let mut prim_sh_degree = 0u32;
            let mut prim_sh_coefficients: Vec<Vec<[f32; 4]>> = Vec::new();
            let coeff_base: [usize; 4] = [0, 1, 4, 9];

            // Ratified layout: KHR_gaussian_splatting:SH_DEGREE_<D>_COEF_<C> lives
            // directly in primitive.attributes, one VEC3 accessor per coefficient.
            if let Some(obj) = raw_attrs.and_then(|a| a.as_object()) {
                let prefix = "KHR_gaussian_splatting:SH_DEGREE_";
                for (name, val) in obj {
                    let Some(rest) = name.strip_prefix(prefix) else { continue };
                    let Some((deg_str, coef_str)) = rest.split_once("_COEF_") else { continue };
                    let (Ok(degree), Ok(coef_idx), Some(acc_idx)) =
                        (deg_str.parse::<usize>(), coef_str.parse::<usize>(), val.as_u64())
                    else { continue };
                    if degree > 3 {
                        continue;
                    }
                    let idx = coeff_base[degree] + coef_idx;
                    if idx >= prim_sh_coefficients.len() {
                        prim_sh_coefficients.resize(idx + 1, Vec::new());
                    }
                    let raw = read_accessor_f32(acc_idx as usize);
                    prim_sh_coefficients[idx] = raw.chunks(3)
                        .map(|c| [
                            c.first().copied().unwrap_or(0.0),
                            c.get(1).copied().unwrap_or(0.0),
                            c.get(2).copied().unwrap_or(0.0),
                            0.0,
                        ])
                        .collect();
                    if degree as u32 > prim_sh_degree {
                        prim_sh_degree = degree as u32;
                    }
                }
            }

            // Legacy pre-ratification draft layout: "sh": [{"coefficients": <idx_or_array>,
            // "degree": <N>}, ...] nested under the extension object. Only consulted when
            // the ratified attributes above found nothing.
            if prim_sh_coefficients.is_empty() { if let Some(sh_arr) = ext_opt.as_ref().and_then(|e| e.get("sh")).and_then(|v| v.as_array()) {
                for sh_entry in sh_arr {
                    let degree = sh_entry.get("degree")
                        .and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                    if degree > prim_sh_degree {
                        prim_sh_degree = degree;
                    }
                    let coefficients_val = sh_entry.get("coefficients");

                    // Check if coefficients is an array of accessor indices (KHR conformant)
                    if let Some(acc_arr) = coefficients_val.and_then(|v| v.as_array()) {
                        // KHR conformant: each element is an accessor index for one VEC3 coefficient
                        let base_idx = coeff_base[degree as usize];
                        let total_coeffs = base_idx + acc_arr.len();
                        if total_coeffs > prim_sh_coefficients.len() {
                            prim_sh_coefficients.resize(total_coeffs, Vec::new());
                        }
                        for (ci, acc_val) in acc_arr.iter().enumerate() {
                            if let Some(acc_idx) = acc_val.as_u64() {
                                let raw = read_accessor_f32(acc_idx as usize);
                                prim_sh_coefficients[base_idx + ci] = raw.chunks(3)
                                    .map(|c| [
                                        c.first().copied().unwrap_or(0.0),
                                        c.get(1).copied().unwrap_or(0.0),
                                        c.get(2).copied().unwrap_or(0.0),
                                        0.0,
                                    ])
                                    .collect();
                            }
                        }
                    } else if let Some(acc_idx) = coefficients_val.and_then(|v| v.as_u64()) {
                        // Legacy format: single accessor with all coefficients for this degree
                        let raw = read_accessor_f32(acc_idx as usize);
                        let n = prim_num_splats as usize;
                        let num_coeffs = (2 * degree + 1) as usize;
                        let floats_per_splat = num_coeffs * 3;

                        if degree == 0 {
                            let base_idx = coeff_base[0];
                            if base_idx >= prim_sh_coefficients.len() {
                                prim_sh_coefficients.resize(base_idx + 1, Vec::new());
                            }
                            prim_sh_coefficients[base_idx] = raw.chunks(3)
                                .map(|c| [
                                    c.first().copied().unwrap_or(0.0),
                                    c.get(1).copied().unwrap_or(0.0),
                                    c.get(2).copied().unwrap_or(0.0),
                                    0.0,
                                ])
                                .collect();
                        } else {
                            let base_idx = coeff_base[degree as usize];
                            let total_coeffs = base_idx + num_coeffs;
                            if total_coeffs > prim_sh_coefficients.len() {
                                prim_sh_coefficients.resize(total_coeffs, Vec::new());
                            }
                            for ci in 0..num_coeffs {
                                prim_sh_coefficients[base_idx + ci] = Vec::with_capacity(n);
                            }
                            for si in 0..n {
                                let splat_offset = si * floats_per_splat;
                                for ci in 0..num_coeffs {
                                    let off = splat_offset + ci * 3;
                                    prim_sh_coefficients[base_idx + ci].push([
                                        raw.get(off).copied().unwrap_or(0.0),
                                        raw.get(off + 1).copied().unwrap_or(0.0),
                                        raw.get(off + 2).copied().unwrap_or(0.0),
                                        0.0,
                                    ]);
                                }
                            }
                        }
                    }
                }
            } }

            // Update global max SH degree
            if prim_sh_degree > global_max_sh_degree {
                global_max_sh_degree = prim_sh_degree;
            }

            // Record per-primitive metadata for node transform application
            let this_start_splat = scene.splat_data.num_splats as usize;
            splat_prim_infos.push(SplatPrimInfo {
                mesh_index: mi,
                start_splat: this_start_splat,
                splat_count: prim_num_splats as usize,
            });

            // --- Dynamic splats: morph targets (see docs/lux-4d-spec.md) ---
            // Only the first primitive carrying `targets` populates
            // scene.splat_data.dynamics; multi-primitive dynamic scenes are
            // not yet supported end-to-end (documented limitation).
            let raw_targets: Option<&Vec<JsonValue>> = raw_gltf.as_ref()
                .and_then(|j| j.get("meshes"))
                .and_then(|m| m.get(mi))
                .and_then(|m| m.get("primitives"))
                .and_then(|p| p.get(prim.index()))
                .and_then(|p| p.get("targets"))
                .and_then(|t| t.as_array());

            if let Some(targets_json) = raw_targets {
                if !targets_json.is_empty() && !scene.splat_data.dynamics.has_motion {
                    scene.splat_data.dynamics.has_motion = true;

                    for tgt in targets_json {
                        let get_idx = |suffix: &str| -> Option<u64> {
                            tgt.get(suffix).and_then(|v| v.as_u64())
                        };
                        let pos_idx = tgt.get("POSITION").and_then(|v| v.as_u64());
                        let rot_idx = tgt.get("KHR_gaussian_splatting:ROTATION").and_then(|v| v.as_u64())
                            .or_else(|| get_idx("_ROTATION"));
                        let sh_idx = tgt.get("KHR_gaussian_splatting:SH_DEGREE_0_COEF_0").and_then(|v| v.as_u64());

                        let (pi, pv) = pos_idx.map(|i| read_sparse_accessor_f32(i as usize)).unwrap_or_default();
                        let (ri, rv) = rot_idx.map(|i| read_sparse_accessor_f32(i as usize)).unwrap_or_default();
                        let (si, sv) = sh_idx.map(|i| read_sparse_accessor_f32(i as usize)).unwrap_or_default();

                        use std::collections::BTreeSet;
                        let mut union_idx: BTreeSet<u32> = BTreeSet::new();
                        union_idx.extend(pi.iter().copied());
                        union_idx.extend(ri.iter().copied());
                        union_idx.extend(si.iter().copied());

                        use std::collections::HashMap;
                        let pmap: HashMap<u32, usize> = pi.iter().enumerate().map(|(i, &v)| (v, i)).collect();
                        let rmap: HashMap<u32, usize> = ri.iter().enumerate().map(|(i, &v)| (v, i)).collect();
                        let smap: HashMap<u32, usize> = si.iter().enumerate().map(|(i, &v)| (v, i)).collect();

                        let mut morph_target = SplatMorphTarget::default();
                        for &local_idx in &union_idx {
                            // Offset by this primitive's start_splat so indices are
                            // valid into the scene-level (concatenated) arrays.
                            morph_target.indices.push(local_idx + this_start_splat as u32);
                            morph_target.dpos.push(pmap.get(&local_idx).map(|&i| {
                                [pv[i * 3], pv[i * 3 + 1], pv[i * 3 + 2]]
                            }).unwrap_or([0.0; 3]));
                            morph_target.drot.push(rmap.get(&local_idx).map(|&i| {
                                [rv[i * 4], rv[i * 4 + 1], rv[i * 4 + 2], rv[i * 4 + 3]]
                            }).unwrap_or([0.0; 4]));
                            morph_target.dsh0.push(smap.get(&local_idx).map(|&i| {
                                [sv[i * 3], sv[i * 3 + 1], sv[i * 3 + 2]]
                            }).unwrap_or([0.0; 3]));
                        }
                        scene.splat_data.dynamics.targets.push(morph_target);
                    }

                    // --- node.weights (initial pose) + animation (LINEAR
                    // sampler on the node's `weights` path). ---
                    let num_targets = scene.splat_data.dynamics.targets.len();
                    let mut got_animation = false;
                    // Find the node(s) referencing this mesh.
                    let owner_node_indices: Vec<usize> = document.nodes()
                        .filter(|n| n.mesh().map(|m| m.index()) == Some(mi))
                        .map(|n| n.index())
                        .collect();

                    'anim_search: for anim in document.animations() {
                        for channel in anim.channels() {
                            if channel.target().property() != gltf::animation::Property::MorphTargetWeights {
                                continue;
                            }
                            if !owner_node_indices.contains(&channel.target().node().index()) {
                                continue;
                            }
                            let sampler = channel.sampler();
                            let input_idx = sampler.input().index();
                            let output_idx = sampler.output().index();
                            let times = read_accessor_f32(input_idx);
                            let weights_flat = read_accessor_f32(output_idx);
                            if num_targets == 0 || times.is_empty()
                                || weights_flat.len() != times.len() * num_targets {
                                continue;
                            }
                            scene.splat_data.dynamics.keyframes = times.iter().enumerate().map(|(ki, &t)| {
                                SplatKeyframe {
                                    time: t,
                                    weights: weights_flat[ki * num_targets..(ki + 1) * num_targets].to_vec(),
                                }
                            }).collect();
                            got_animation = true;
                            info!(
                                "Dynamic splats: {} keyframes, {} morph targets, LINEAR interpolation",
                                times.len(), num_targets
                            );
                            break 'anim_search;
                        }
                    }
                    if !got_animation {
                        log::warn!("Dynamic splat primitive has morph targets but no weights animation was found; motion will be disabled.");
                        scene.splat_data.dynamics.has_motion = false;
                    }

                    // --- mesh.extras.MOBILEDLSS_dynamic_splats (informative) ---
                    if let Some(conv) = raw_gltf.as_ref()
                        .and_then(|j| j.get("meshes"))
                        .and_then(|m| m.get(mi))
                        .and_then(|m| m.get("extras"))
                        .and_then(|e| e.get("MOBILEDLSS_dynamic_splats"))
                    {
                        if let Some(fps) = conv.get("fps").and_then(|v| v.as_f64()) {
                            scene.splat_data.dynamics.extras_fps = Some(fps as f32);
                        }
                        if let Some(kfs) = conv.get("keyframes").and_then(|v| v.as_array()) {
                            scene.splat_data.dynamics.extras_frames =
                                kfs.iter().filter_map(|v| v.as_i64()).collect();
                        }
                        if let Some(rb) = conv.get("rotationBlend").and_then(|v| v.as_str()) {
                            scene.splat_data.dynamics.rotation_blend = rb.to_string();
                        }
                    }
                }
            }

            // Append positions, rotations, scales, opacities to scene-level arrays
            scene.splat_data.positions.extend_from_slice(&prim_positions);
            scene.splat_data.rotations.extend_from_slice(&prim_rotations);
            scene.splat_data.scales.extend_from_slice(&prim_scales);
            scene.splat_data.opacities.extend_from_slice(&prim_opacities);

            // Append SH coefficients with zero-padding for missing higher degrees
            // Ensure scene-level sh_coefficients has enough degree slots
            if prim_sh_coefficients.len() > scene.splat_data.sh_coefficients.len() {
                let old_size = scene.splat_data.sh_coefficients.len();
                scene.splat_data.sh_coefficients.resize_with(
                    prim_sh_coefficients.len(), Vec::new,
                );
                // Zero-fill new degree arrays for previously accumulated splats
                for d in old_size..prim_sh_coefficients.len() {
                    if !prim_sh_coefficients[d].is_empty() && prim_num_splats > 0 {
                        let floats_per_splat = prim_sh_coefficients[d].len() / prim_num_splats as usize;
                        scene.splat_data.sh_coefficients[d] =
                            vec![[0.0f32; 4]; scene.splat_data.num_splats as usize * floats_per_splat];
                    }
                }
            }
            // Append this primitive's SH data for each degree
            for d in 0..prim_sh_coefficients.len() {
                scene.splat_data.sh_coefficients[d]
                    .extend_from_slice(&prim_sh_coefficients[d]);
            }
            // For degrees that exist at the scene level but not in this primitive, zero-pad
            for d in prim_sh_coefficients.len()..scene.splat_data.sh_coefficients.len() {
                if !scene.splat_data.sh_coefficients[d].is_empty()
                    && scene.splat_data.num_splats > 0
                {
                    let floats_per_splat = scene.splat_data.sh_coefficients[d].len()
                        / scene.splat_data.num_splats as usize;
                    let padding = vec![[0.0f32; 4]; prim_num_splats as usize * floats_per_splat];
                    scene.splat_data.sh_coefficients[d].extend_from_slice(&padding);
                }
            }

            scene.splat_data.num_splats += prim_num_splats;
            scene.splat_data.has_splats = true;

            info!(
                "Gaussian splats (cumulative): {} splats, primitive SH degree {}",
                scene.splat_data.num_splats, prim_sh_degree
            );
        }
    }

    // Finalize global SH degree and apply KHR opacity logit conversion
    if scene.splat_data.has_splats {
        scene.splat_data.sh_degree = global_max_sh_degree;

        // Convert KHR linear opacity to logit space for shader compatibility.
        // The compute shader applies sigmoid() to opacity, so we store logit-space values.
        // Only for KHR format; internal format (_SCALE, _OPACITY) already stores raw values.
        //
        // SCALE is trickier: the *ratified* KHR_gaussian_splatting spec requires SCALE to
        // be linear ("Scale values are linear and MUST NOT be negative"), but the
        // currently-published Khronos conformance test assets predate an April-2026
        // editorial pass and still store log-space values (matching the pre-ratification
        // draft and raw 3DGS training convention) — including negative values, invalid
        // under the ratified rule. Since both encodings are seen in the wild for the exact
        // same attribute location, auto-detect: any negative value means the data is
        // already log-space (leave as-is, since the shader applies exp()); all-non-negative,
        // boundedly-small values are treated as ratified linear scale and converted to
        // log-space here to match the shader's exp()-based reconstruction.
        if scene.splat_data.khr_format {
            // Convert linear opacity [0,1] to logit: ln(p / (1 - p))
            for opacity in &mut scene.splat_data.opacities {
                let p = opacity.clamp(1e-6, 1.0 - 1e-6);
                *opacity = (p / (1.0 - p)).ln();
            }
            info!(
                "Converted KHR linear opacity to logit for {} splats",
                scene.splat_data.opacities.len()
            );

            let scale_looks_linear = !scene.splat_data.scales.is_empty()
                && scene.splat_data.scales.iter()
                    .all(|s| s[0] >= 0.0 && s[0] < 20.0 && s[1] >= 0.0 && s[1] < 20.0 && s[2] >= 0.0 && s[2] < 20.0);
            if scale_looks_linear {
                for s in &mut scene.splat_data.scales {
                    s[0] = s[0].max(1e-12).ln();
                    s[1] = s[1].max(1e-12).ln();
                    s[2] = s[2].max(1e-12).ln();
                }
                info!(
                    "Converted ratified linear KHR SCALE to log-space for {} splats",
                    scene.splat_data.num_splats
                );
            } else {
                info!("KHR SCALE already log-space (legacy/conformance layout)");
            }
        }

        info!(
            "Total gaussian splats: {}, max SH degree {}",
            scene.splat_data.num_splats, scene.splat_data.sh_degree
        );
    }

    // --- Nodes ---
    for node in document.nodes() {
        let (t, r, s) = node.transform().decomposed();
        let translation = Mat4::from_translation(Vec3::from(t));
        let rotation = Mat4::from_quat(Quat::from_array(r));
        let scale = Mat4::from_scale(Vec3::from(s));
        let local_transform = translation * rotation * scale;

        let children: Vec<usize> = node.children().map(|c| c.index()).collect();
        let mesh_index = node.mesh().map(|m| m.index() as i32).unwrap_or(-1);
        let camera_index = node.camera().map(|c| c.index() as i32).unwrap_or(-1);

        // Set light index from node extension (KHR_lights_punctual)
        let light_index = node.light().map(|l| l.index() as i32).unwrap_or(-1);

        scene.nodes.push(GltfNode {
            name: node.name().unwrap_or("unnamed").to_string(),
            local_transform,
            world_transform: Mat4::IDENTITY,
            mesh_index,
            camera_index,
            light_index,
            children,
            parent: -1,
            visible: node_own_visible.get(node.index()).copied().unwrap_or(true),
            bounding_volume: raw_gltf.as_ref().and_then(|j| j.get("nodes")).and_then(|n| n.get(node.index())).and_then(crate::gltf21::parse_bounding_volume),
        });
    }

    // Set parents
    for i in 0..scene.nodes.len() {
        let children = scene.nodes[i].children.clone();
        for &child in &children {
            if child < scene.nodes.len() {
                scene.nodes[child].parent = i as i32;
            }
        }
    }

    // Root nodes
    // Nested (external) assets attach only their default scene's roots;
    // without a default scene nothing is attached (spec "External Assets").
    let root_scene = if nested {
        document.default_scene()
    } else {
        document.default_scene().or_else(|| document.scenes().next())
    };
    if let Some(gltf_scene) = root_scene {
        scene.root_nodes = gltf_scene.nodes().map(|n| n.index()).collect();
    }

    // --- Apply node transforms to splat data ---
    // Now that nodes are loaded and parent relationships are set, compute world
    // transforms and apply them to splat positions, rotations, and scales.
    if scene.splat_data.has_splats && !splat_prim_infos.is_empty() {
        // First compute world transforms for all nodes (top-down BFS from roots)
        fn compute_world(nodes: &mut [GltfNode], node_idx: usize, parent_world: Mat4) {
            let world = parent_world * nodes[node_idx].local_transform;
            nodes[node_idx].world_transform = world;
            let children = nodes[node_idx].children.clone();
            for child in children {
                if child < nodes.len() {
                    compute_world(nodes, child, world);
                }
            }
        }
        for &root in &scene.root_nodes {
            if root < scene.nodes.len() {
                compute_world(&mut scene.nodes, root, Mat4::IDENTITY);
            }
        }

        // Build mapping: glTF mesh index -> node world transform
        // (use the first node referencing each mesh)
        let mut mesh_to_world: std::collections::HashMap<usize, Mat4> =
            std::collections::HashMap::new();
        for node in &scene.nodes {
            if node.mesh_index >= 0 {
                let mi = node.mesh_index as usize;
                mesh_to_world.entry(mi).or_insert(node.world_transform);
            }
        }

        // Apply transforms to each splat primitive's data
        for prim_info in &splat_prim_infos {
            let world = match mesh_to_world.get(&prim_info.mesh_index) {
                Some(m) => *m,
                None => continue,
            };

            // Check if transform is identity (skip if so)
            let cols = world.to_cols_array();
            let identity_cols = Mat4::IDENTITY.to_cols_array();
            let is_identity = cols.iter().zip(identity_cols.iter())
                .all(|(a, b)| (a - b).abs() < 1e-6);
            if is_identity {
                continue;
            }

            info!(
                "Applying node transform to splat range [{}, {})",
                prim_info.start_splat,
                prim_info.start_splat + prim_info.splat_count
            );

            // Extract rotation matrix (upper-left 3x3) and scale from world matrix
            let col0 = Vec3::new(world.x_axis.x, world.x_axis.y, world.x_axis.z);
            let col1 = Vec3::new(world.y_axis.x, world.y_axis.y, world.y_axis.z);
            let col2 = Vec3::new(world.z_axis.x, world.z_axis.y, world.z_axis.z);
            let sx = col0.length();
            let sy = col1.length();
            let sz = col2.length();
            let uniform_scale = (sx * sy * sz).cbrt(); // geometric mean

            // Normalize rotation matrix (remove scale)
            let r0 = if sx > 1e-6 { col0 / sx } else { col0 };
            let r1 = if sy > 1e-6 { col1 / sy } else { col1 };
            let r2 = if sz > 1e-6 { col2 / sz } else { col2 };

            // Convert rotation matrix to quaternion (Shepperd's method)
            let trace = r0.x + r1.y + r2.z;
            let node_quat: [f32; 4]; // [x, y, z, w]
            if trace > 0.0 {
                let s = 0.5 / (trace + 1.0f32).sqrt();
                let w = 0.25 / s;
                let x = (r1.z - r2.y) * s;
                let y = (r2.x - r0.z) * s;
                let z = (r0.y - r1.x) * s;
                node_quat = [x, y, z, w];
            } else if r0.x > r1.y && r0.x > r2.z {
                let s = 2.0 * (1.0 + r0.x - r1.y - r2.z).sqrt();
                let w = (r1.z - r2.y) / s;
                let x = 0.25 * s;
                let y = (r1.x + r0.y) / s;
                let z = (r2.x + r0.z) / s;
                node_quat = [x, y, z, w];
            } else if r1.y > r2.z {
                let s = 2.0 * (1.0 + r1.y - r0.x - r2.z).sqrt();
                let w = (r2.x - r0.z) / s;
                let x = (r1.x + r0.y) / s;
                let y = 0.25 * s;
                let z = (r2.y + r1.z) / s;
                node_quat = [x, y, z, w];
            } else {
                let s = 2.0 * (1.0 + r2.z - r0.x - r1.y).sqrt();
                let w = (r0.y - r1.x) / s;
                let x = (r2.x + r0.z) / s;
                let y = (r2.y + r1.z) / s;
                let z = 0.25 * s;
                node_quat = [x, y, z, w];
            }
            // Normalize quaternion
            let qlen = (node_quat[0] * node_quat[0]
                + node_quat[1] * node_quat[1]
                + node_quat[2] * node_quat[2]
                + node_quat[3] * node_quat[3])
                .sqrt();
            let nq = if qlen > 1e-6 {
                [
                    node_quat[0] / qlen,
                    node_quat[1] / qlen,
                    node_quat[2] / qlen,
                    node_quat[3] / qlen,
                ]
            } else {
                node_quat
            };

            let end_splat = prim_info.start_splat + prim_info.splat_count;

            // Apply to positions: worldPos = world * vec4(pos, 1.0)
            for si in prim_info.start_splat..end_splat {
                if si >= scene.splat_data.positions.len() { break; }
                let pos = scene.splat_data.positions[si];
                let p = glam::Vec4::new(pos[0], pos[1], pos[2], 1.0);
                let wp = world * p;
                scene.splat_data.positions[si] = [wp.x, wp.y, wp.z, 1.0];
            }

            // Apply to rotations: q_combined = q_node * q_splat (Hamilton product)
            for si in prim_info.start_splat..end_splat {
                if si >= scene.splat_data.rotations.len() { break; }
                let q = scene.splat_data.rotations[si];
                let qx = q[0]; let qy = q[1]; let qz = q[2]; let qw = q[3];
                scene.splat_data.rotations[si] = [
                    nq[3] * qx + nq[0] * qw + nq[1] * qz - nq[2] * qy,
                    nq[3] * qy - nq[0] * qz + nq[1] * qw + nq[2] * qx,
                    nq[3] * qz + nq[0] * qy - nq[1] * qx + nq[2] * qw,
                    nq[3] * qw - nq[0] * qx - nq[1] * qy - nq[2] * qz,
                ];
            }

            // Apply to scales: log_scale + log(uniform_scale)
            let log_scale = uniform_scale.ln();
            for si in prim_info.start_splat..end_splat {
                if si >= scene.splat_data.scales.len() { break; }
                scene.splat_data.scales[si][0] += log_scale;
                scene.splat_data.scales[si][1] += log_scale;
                scene.splat_data.scales[si][2] += log_scale;
            }
        }
    }

    // --- Cameras ---
    for cam in document.cameras() {
        let gcam = match cam.projection() {
            gltf::camera::Projection::Perspective(p) => GltfCamera {
                name: cam.name().unwrap_or("camera").to_string(),
                camera_type: "perspective".to_string(),
                fov_y: p.yfov(),
                aspect: p.aspect_ratio().unwrap_or(1.0),
                near: p.znear(),
                far: p.zfar().unwrap_or(1000.0),
                position: Vec3::ZERO,
                direction: Vec3::NEG_Z,
            },
            gltf::camera::Projection::Orthographic(o) => GltfCamera {
                name: cam.name().unwrap_or("camera").to_string(),
                camera_type: "orthographic".to_string(),
                fov_y: 0.0,
                aspect: o.xmag() / o.ymag(),
                near: o.znear(),
                far: o.zfar(),
                position: Vec3::ZERO,
                direction: Vec3::NEG_Z,
            },
        };
        scene.cameras.push(gcam);
    }

    // --- Lights (KHR_lights_punctual) ---
    if let Some(lights) = document.lights() {
        for light in lights {
            let glight = GltfLight {
                name: light.name().unwrap_or("light").to_string(),
                light_type: match light.kind() {
                    gltf::khr_lights_punctual::Kind::Directional => "directional",
                    gltf::khr_lights_punctual::Kind::Point => "point",
                    gltf::khr_lights_punctual::Kind::Spot { .. } => "spot",
                }
                .to_string(),
                color: light.color(),
                intensity: light.intensity(),
                range: light.range().unwrap_or(0.0),
                inner_cone_angle: match light.kind() {
                    gltf::khr_lights_punctual::Kind::Spot {
                        inner_cone_angle, ..
                    } => inner_cone_angle,
                    _ => 0.0,
                },
                outer_cone_angle: match light.kind() {
                    gltf::khr_lights_punctual::Kind::Spot {
                        outer_cone_angle, ..
                    } => outer_cone_angle,
                    _ => std::f32::consts::FRAC_PI_4,
                },
                position: Vec3::ZERO,
                direction: Vec3::NEG_Z,
                visible: true,
            };
            scene.lights.push(glight);
        }
    }

    // --- External assets (files / externalAssets / node.externalAsset) ---
    instantiate_external_assets(&mut scene, raw_gltf.as_ref().unwrap(), &buffers, base, aliases, ctx)?;

    Ok(scene)
}

/// Instantiate every `node.externalAsset` of `scene` (an asset described by
/// `json`/`buffers`): each referencing node gets distinct node copies (plus
/// per-instance lights/cameras) of the nested asset's default-scene roots as
/// children. Geometry, materials and shapes of a nested asset are merged once
/// per parent and shared by all its instances (draw items reference the same
/// mesh index).
fn instantiate_external_assets(
    scene: &mut GltfScene,
    json: &JsonValue,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    aliases: &crate::gltf21::Aliases,
    ctx: &mut ExternalCtx,
) -> Result<(), String> {
    use std::collections::HashMap;
    struct Offs { mesh: usize, gmesh: usize, mat: usize, shape: usize }
    let top_nodes = scene.nodes.len();
    let mut merged: HashMap<String, Offs> = HashMap::new();

    for ni in 0..top_nodes {
        let Some(ea) = json["nodes"][ni].get("externalAsset").and_then(|v| v.as_u64()) else { continue };
        let file_idx = json["externalAssets"][ea as usize]["file"].as_u64().unwrap_or(0) as usize;
        let src = crate::gltf21::resolve_file(json, buffers, base, aliases, file_idx)?;
        if ctx.stack.contains(&src.identity) {
            return Err(format!("external asset cycle detected at files[{}] ({})", file_idx, src.identity));
        }
        if ctx.stack.len() >= MAX_EXTERNAL_DEPTH {
            return Err(format!("external asset nesting deeper than {} (cycle?)", MAX_EXTERNAL_DEPTH));
        }
        let child_aliases = crate::gltf21::resolve_aliases(json, buffers, base, aliases, file_idx)?;
        let key = format!("{}|{}", src.identity, crate::gltf21::aliases_signature(&child_aliases));
        let child: std::rc::Rc<GltfScene> = if let Some(c) = ctx.cache.get(&key) {
            c.clone()
        } else {
            ctx.stack.push(src.identity.clone());
            let label = format!("(external asset files[{}])", file_idx);
            let r = load_asset(src.bytes, src.base.as_deref(), &child_aliases, ctx, true, &label);
            ctx.stack.pop();
            let rc = std::rc::Rc::new(r?);
            ctx.cache.insert(key.clone(), rc.clone());
            rc
        };
        if child.splat_data.has_splats {
            log::warn!("external asset files[{}] contains Gaussian splats; nested splats are not instantiated", file_idx);
        }

        // Merge shared data once per unique nested asset.
        if !merged.contains_key(&key) {
            let o = Offs {
                mesh: scene.meshes.len(),
                gmesh: scene.mesh_primitive_ranges.len(),
                mat: scene.materials.len(),
                shape: scene.shapes.len(),
            };
            for m in &child.meshes {
                let mut m = m.clone();
                m.material_index += o.mat;
                scene.meshes.push(m);
            }
            for &(st, c) in &child.mesh_primitive_ranges {
                scene.mesh_primitive_ranges.push((st + o.mesh, c));
            }
            scene.materials.extend(child.materials.iter().cloned());
            for sh in &child.shapes {
                let mut sh = sh.clone();
                match &mut sh.kind {
                    crate::gltf21::ShapeKind::Mesh { mesh } | crate::gltf21::ShapeKind::ConvexMesh { mesh } => *mesh += o.gmesh,
                    _ => {}
                }
                scene.shapes.push(sh);
            }
            merged.insert(key.clone(), o);
        }
        let o = &merged[&key];

        // Copy the subtree(s) below the default scene's roots.
        let mut order: Vec<usize> = Vec::new();
        let mut seen = vec![false; child.nodes.len()];
        let mut stack: Vec<usize> = child.root_nodes.iter().rev().copied().collect();
        while let Some(i) = stack.pop() {
            if i >= child.nodes.len() || seen[i] {
                continue;
            }
            seen[i] = true;
            order.push(i);
            for &c in child.nodes[i].children.iter().rev() {
                stack.push(c);
            }
        }
        let first = scene.nodes.len();
        let mut remap: HashMap<usize, usize> = HashMap::new();
        for (k, &i) in order.iter().enumerate() {
            remap.insert(i, first + k);
        }
        for &i in &order {
            let mut n = child.nodes[i].clone();
            if n.mesh_index >= 0 {
                n.mesh_index += o.gmesh as i32;
            }
            if n.light_index >= 0 {
                n.light_index = match child.lights.get(n.light_index as usize) {
                    Some(l) => {
                        scene.lights.push(l.clone());
                        (scene.lights.len() - 1) as i32
                    }
                    None => -1,
                };
            }
            if n.camera_index >= 0 {
                n.camera_index = match child.cameras.get(n.camera_index as usize) {
                    Some(c) => {
                        scene.cameras.push(c.clone());
                        (scene.cameras.len() - 1) as i32
                    }
                    None => -1,
                };
            }
            if let Some(bv) = n.bounding_volume.as_mut() {
                bv.shape += o.shape;
            }
            n.children = n.children.iter().filter_map(|c| remap.get(c).copied()).collect();
            n.parent = if child.root_nodes.contains(&i) {
                ni as i32
            } else {
                remap.get(&(n.parent.max(0) as usize)).map(|&p| p as i32).unwrap_or(ni as i32)
            };
            scene.nodes.push(n);
        }
        for &r in &child.root_nodes {
            if let Some(&nr) = remap.get(&r) {
                scene.nodes[ni].children.push(nr);
            }
        }
        scene.external_asset_instances += 1;
    }
    Ok(())
}

#[cfg(test)]
mod khr_gaussian_splatting_layout_tests {
    use super::*;
    use std::path::PathBuf;

    fn asset(name: &str) -> PathBuf {
        // Tests run with CWD = playground_rust/, assets live in ../tests/assets/
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("tests")
            .join("assets")
            .join(name)
    }

    /// Ratified layout (regenerated tools/generate_test_splats.py output): SCALE and
    /// OPACITY are written linear per the ratified spec, and must be auto-detected and
    /// converted back to the shader-native log/logit space used internally.
    #[test]
    fn loads_ratified_layout_test_splats() {
        let scene = load_gltf(&asset("test_splats.glb")).expect("load test_splats.glb");
        assert!(scene.splat_data.has_splats);
        assert_eq!(scene.splat_data.num_splats, 1000);
        assert!(scene.splat_data.khr_format);
        assert_eq!(scene.splat_data.color_space, "srgb_rec709_display");
        assert_eq!(scene.splat_data.kernel, "ellipse");
        // linear_scale = 0.02 -> log-space ~= ln(0.02) ~= -3.912
        for s in &scene.splat_data.scales {
            assert!((s[0] - (0.02f32).ln()).abs() < 1e-4);
        }
    }

    /// Legacy pre-ratification draft layout (POSITION-only in primitive.attributes,
    /// ROTATION/SCALE/OPACITY nested under extensions.KHR_gaussian_splatting.attributes) —
    /// the fallback path this migration must keep working.
    #[test]
    fn loads_legacy_nested_layout() {
        let scene = load_gltf(&asset("legacy_layout_splats.glb"))
            .expect("load legacy_layout_splats.glb");
        assert!(scene.splat_data.has_splats);
        assert_eq!(scene.splat_data.num_splats, 5);
        assert!(scene.splat_data.khr_format);
    }

    /// Lux's internal hand-authored fixture convention (_ROTATION/_SCALE/_OPACITY) must
    /// NOT be treated as KHR format, even though these fixtures also carry a (redundant,
    /// historically unused) extension object — regression coverage for the double-convert
    /// bug this migration must avoid introducing.
    #[test]
    fn internal_fixture_convention_is_not_khr_format() {
        let scene = load_gltf(&asset("luigi.glb")).expect("load luigi.glb");
        assert!(scene.splat_data.has_splats);
        assert_eq!(scene.splat_data.num_splats, 14526);
        assert!(!scene.splat_data.khr_format);
    }

    /// Official Khronos conformance asset: predates the April-2026 editorial pass, so
    /// SCALE is still log-space (can be negative) and colorSpace is the older
    /// "BT.709-sRGB" string rather than "srgb_rec709_display" — must still load.
    #[test]
    fn loads_khr_conformance_asset() {
        let path = asset("khr_splat_conformance/Scales.glb");
        if !path.exists() {
            eprintln!("skipping: {} not present (run tools/download_khr_splat_tests.py)", path.display());
            return;
        }
        let scene = load_gltf(&path).expect("load Scales.glb");
        assert!(scene.splat_data.has_splats);
        assert_eq!(scene.splat_data.num_splats, 90);
        assert!(scene.splat_data.khr_format);
        assert_eq!(scene.splat_data.color_space, "BT.709-sRGB");
        // Log-space scale data (has negative values) must be left untouched.
        assert!(scene.splat_data.scales.iter().any(|s| s[0] < 0.0));
    }
}

/// Dynamic (4D) Gaussian splats: morph-target keyframe animation parsing and
/// evaluation. See docs/lux-4d-spec.md, tests/test_dynamic_splats.py (the
/// analogous Python coverage), and
/// mobiledlss/gltf/dyn_splat_gltf.py (reference writer for the test asset).
#[cfg(test)]
mod dynamic_splats_tests {
    use super::*;
    use std::path::PathBuf;

    fn dynamic_asset() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("tests")
            .join("assets")
            .join("dynamic_splats_synthetic.glb")
    }

    fn load_dynamic() -> Option<GltfScene> {
        let path = dynamic_asset();
        if !path.exists() {
            eprintln!(
                "skipping: {} not present (see docs/lux-4d-spec.md's writer call)",
                path.display()
            );
            return None;
        }
        Some(load_gltf(&path).expect("load dynamic_splats_synthetic.glb"))
    }

    #[test]
    fn detects_motion_and_parses_targets() {
        let Some(scene) = load_dynamic() else { return };
        let dyn_ = &scene.splat_data.dynamics;
        assert!(dyn_.has_motion);
        assert_eq!(scene.splat_data.num_splats, 400);
        // stride=2 over 9 frames -> keyframes [0,2,4,6,8] -> 4 targets
        assert_eq!(dyn_.targets.len(), 4);
        assert_eq!(dyn_.keyframes.len(), 5);
        for t in &dyn_.targets {
            assert!(!t.indices.is_empty() && t.indices.len() <= 60);
            assert_eq!(t.indices.len(), t.dpos.len());
            assert_eq!(t.indices.len(), t.drot.len());
            assert_eq!(t.indices.len(), t.dsh0.len());
        }
    }

    #[test]
    fn static_assets_have_no_motion() {
        for name in ["test_splats.glb", "luigi.glb"] {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("tests").join("assets").join(name);
            let scene = load_gltf(&path).unwrap_or_else(|e| panic!("load {name}: {e}"));
            assert!(!scene.splat_data.dynamics.has_motion, "{name} should not be detected as dynamic");
        }
    }

    #[test]
    fn keyframes_are_one_hot() {
        let Some(scene) = load_dynamic() else { return };
        let kf = &scene.splat_data.dynamics.keyframes;
        assert!(kf[0].weights.iter().all(|&w| w == 0.0));
        for (i, k) in kf.iter().enumerate().skip(1) {
            let nonzero: Vec<usize> = k.weights.iter().enumerate().filter(|(_, &w)| w != 0.0).map(|(j, _)| j).collect();
            assert_eq!(nonzero, vec![i - 1]);
            assert_eq!(k.weights[i - 1], 1.0);
        }
    }

    #[test]
    fn extras_parsed() {
        let Some(scene) = load_dynamic() else { return };
        let dyn_ = &scene.splat_data.dynamics;
        assert_eq!(dyn_.extras_fps, Some(30.0));
        assert_eq!(dyn_.extras_frames, vec![0, 2, 4, 6, 8]);
        assert_eq!(splat_frame_to_time(dyn_, 4), 4.0 / 30.0);
    }

    #[test]
    fn evaluate_at_keyframe_reproduces_dense_frame() {
        let Some(scene) = load_dynamic() else { return };
        let dyn_ = &scene.splat_data.dynamics;
        let base_sh0: Vec<[f32; 4]> = scene.splat_data.sh_coefficients[0].clone();

        for (k, tgt) in dyn_.targets.iter().enumerate() {
            let t = dyn_.keyframes[k + 1].time;
            let (pos, rot, sh0) = evaluate_splat_dynamics_at(
                dyn_, &scene.splat_data.positions, &scene.splat_data.rotations, &base_sh0, t,
            );
            for (i, &idx) in tgt.indices.iter().enumerate() {
                let idx = idx as usize;
                let expect_pos = [
                    scene.splat_data.positions[idx][0] + tgt.dpos[i][0],
                    scene.splat_data.positions[idx][1] + tgt.dpos[i][1],
                    scene.splat_data.positions[idx][2] + tgt.dpos[i][2],
                ];
                assert!((pos[idx][0] - expect_pos[0]).abs() < 1e-6);
                assert!((pos[idx][1] - expect_pos[1]).abs() < 1e-6);
                assert!((pos[idx][2] - expect_pos[2]).abs() < 1e-6);

                let raw = [
                    scene.splat_data.rotations[idx][0] + tgt.drot[i][0],
                    scene.splat_data.rotations[idx][1] + tgt.drot[i][1],
                    scene.splat_data.rotations[idx][2] + tgt.drot[i][2],
                    scene.splat_data.rotations[idx][3] + tgt.drot[i][3],
                ];
                let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
                for c in 0..4 {
                    assert!((rot[idx][c] - raw[c] / len).abs() < 1e-6);
                }
                let expect_sh0 = [
                    base_sh0[idx][0] + tgt.dsh0[i][0],
                    base_sh0[idx][1] + tgt.dsh0[i][1],
                    base_sh0[idx][2] + tgt.dsh0[i][2],
                ];
                assert!((sh0[idx][0] - expect_sh0[0]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn mid_keyframe_equals_lerp() {
        let Some(scene) = load_dynamic() else { return };
        let dyn_ = &scene.splat_data.dynamics;
        let base_sh0: Vec<[f32; 4]> = scene.splat_data.sh_coefficients[0].clone();
        let base_pos = &scene.splat_data.positions;
        let base_rot = &scene.splat_data.rotations;

        let t0 = dyn_.keyframes[1].time;
        let t1 = dyn_.keyframes[2].time;
        let tm = 0.5 * (t0 + t1);

        let (p0, r0, s0) = evaluate_splat_dynamics_at(dyn_, base_pos, base_rot, &base_sh0, t0);
        let (p1, r1, s1) = evaluate_splat_dynamics_at(dyn_, base_pos, base_rot, &base_sh0, t1);
        let (pm, rm, sm) = evaluate_splat_dynamics_at(dyn_, base_pos, base_rot, &base_sh0, tm);

        for i in 0..scene.splat_data.num_splats as usize {
            for c in 0..3 {
                let expect = 0.5 * p0[i][c] + 0.5 * p1[i][c];
                assert!((pm[i][c] - expect).abs() < 1e-5, "position mismatch at splat {i}");
                let expect_sh = 0.5 * s0[i][c] + 0.5 * s1[i][c];
                assert!((sm[i][c] - expect_sh).abs() < 1e-5, "sh0 mismatch at splat {i}");
            }
            let mut raw = [0.0f32; 4];
            for c in 0..4 { raw[c] = 0.5 * r0[i][c] + 0.5 * r1[i][c]; }
            let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2] + raw[3] * raw[3]).sqrt();
            for c in 0..4 {
                let expect = if len > 1e-8 { raw[c] / len } else { raw[c] };
                assert!((rm[i][c] - expect).abs() < 1e-5, "rotation mismatch at splat {i}");
            }
        }
    }

    #[test]
    fn segments_match_targets() {
        let Some(scene) = load_dynamic() else { return };
        let dyn_ = &scene.splat_data.dynamics;
        let segments = build_splat_morph_segments(dyn_);
        assert_eq!(segments.len(), dyn_.targets.len());
        for (i, seg) in segments.iter().enumerate() {
            // Segment i's union must contain every index in targets[i] (the "high" side).
            for &idx in &dyn_.targets[i].indices {
                assert!(seg.index.contains(&idx));
            }
        }
    }
}

#[cfg(test)]
mod gltf21_loader_tests {
    use super::*;
    use serde_json::json;

    fn build_v3(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let j = serde_json::to_vec(json).unwrap();
        let mut body = Vec::new();
        let mut chunk = |ty: u32, p: &[u8], last: bool| {
            body.extend_from_slice(&ty.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes());
            body.extend_from_slice(&(p.len() as u64).to_le_bytes());
            body.extend_from_slice(p);
            while !last && body.len() % 8 != 0 { body.push(0); }
        };
        chunk(crate::gltf21::CHUNK_JSON, &j, false);
        chunk(crate::gltf21::CHUNK_BIN, bin, true);
        let mut o = b"glTF".to_vec();
        o.extend_from_slice(&3u32.to_le_bytes());
        o.extend_from_slice(&((16 + body.len()) as u64).to_le_bytes());
        o.extend(body);
        o
    }

    #[test]
    fn loads_glbv3_with_gltf21_features() {
        // WebP image (lossless) generated in-test.
        let mut webp = Vec::new();
        image::codecs::webp::WebPEncoder::new_lossless(&mut webp)
            .encode(&[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 9, 9, 9, 255], 2, 2, image::ExtendedColorType::Rgba8)
            .unwrap();
        let mut bin = vec![0u8, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]; // 3x VEC3 i8 (by value) + pad -> 12 bytes
        bin.extend_from_slice(&[0, 0, 255, 0, 0, 255]); // 3x VEC2 u8 normalized TEXCOORD_1 -> 6 bytes
        bin.extend_from_slice(&[0, 0]);
        let webp_off = bin.len();
        bin.extend_from_slice(&webp);
        let j = json!({
            "asset": {"version": "2.0", "minVersion": "2.1"},
            "scene": 0, "scenes": [{"nodes": [0, 1]}],
            "nodes": [{"mesh": 0, "visible": false}, {"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_1": 1}, "material": 0}]}],
            "materials": [{"emissiveStrength": 3.5,
                "pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "texCoord": 1}}}],
            "textures": [{"source": 0}],
            "images": [{"bufferView": 2, "mimeType": "image/webp"}],
            "buffers": [{"byteLength": bin.len(), "chunk": 1}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": 9},
                {"buffer": 0, "byteOffset": 12, "byteLength": 6},
                {"buffer": 0, "byteOffset": webp_off, "byteLength": webp.len()}],
            "accessors": [
                {"bufferView": 0, "componentType": 5120, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5121, "normalized": true, "count": 3, "type": "VEC2"}]
        });
        let path = std::env::temp_dir().join(format!("lux_gltf21_{}.glb", std::process::id()));
        std::fs::write(&path, build_v3(&j, &bin)).unwrap();
        let mut scene = load_gltf(&path).expect("GLBv3 should load");
        let _ = std::fs::remove_file(&path);

        // Quantized i8 positions converted by value.
        let m = &scene.meshes[0];
        assert_eq!(m.vertices[1].position, [1.0, 0.0, 0.0]);
        assert_eq!(m.vertices[2].position, [0.0, 1.0, 0.0]);
        // TEXCOORD_1 without TEXCOORD_0 is used (material references texCoord 1).
        assert_eq!(m.vertices[1].uv, [1.0, 0.0]);
        assert_eq!(m.vertices[2].uv, [0.0, 1.0]);
        // Core emissiveStrength mapped.
        assert_eq!(scene.materials[0].emissive_strength, 3.5);
        // WebP decoded (2x2), not the magenta placeholder.
        let img = scene.materials[0].base_color_image.as_ref().expect("webp texture");
        assert_eq!((img.width, img.height), (2, 2));
        // Node 0 hidden -> only node 1 draws.
        assert!(!scene.nodes[0].visible && scene.nodes[1].visible);
        assert_eq!(flatten_scene(&mut scene).len(), 1);
    }

    #[test]
    fn lights_on_invisible_nodes_are_suppressed() {
        let j = json!({
            "asset": {"version": "2.0", "minVersion": "2.1"},
            "extensionsUsed": ["KHR_lights_punctual"],
            "extensions": {"KHR_lights_punctual": {"lights": [
                {"type": "point"}, {"type": "point"}, {"type": "point"}]}},
            "scene": 0, "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                {"visible": false, "children": [1]},
                {"extensions": {"KHR_lights_punctual": {"light": 0}}},
                {"extensions": {"KHR_lights_punctual": {"light": 1}}}]
        });
        let path = std::env::temp_dir().join(format!("lux_gltf21_light_{}.gltf", std::process::id()));
        std::fs::write(&path, serde_json::to_vec(&j).unwrap()).unwrap();
        let mut scene = load_gltf(&path).expect("load");
        let _ = std::fs::remove_file(&path);
        flatten_scene(&mut scene);
        assert!(!scene.lights[0].visible, "child of hidden node");
        assert!(scene.lights[1].visible);
        assert!(scene.lights[2].visible, "unreferenced light stays visible");
        let mut sm = crate::scene_manager::SceneManager::new();
        sm.populate_lights_from_gltf(&scene.lights);
        assert_eq!(sm.lights.len(), 2);
    }
}
