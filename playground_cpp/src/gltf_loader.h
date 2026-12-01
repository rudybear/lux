#pragma once
/**
 * glTF 2.0 scene loader for the C++/Vulkan playground.
 *
 * Uses cgltf (header-only, fetched at build time or vendored in deps/).
 * Produces GPU-ready interleaved vertex data matching Lux PBR vertex layout:
 *   position(vec3) + normal(vec3) + uv(vec2) + tangent(vec4) = 48 bytes per vertex.
 */

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <string>
#include <vector>
#include <array>
#include <unordered_map>
#include <cstdint>
#include <cmath>

// ===========================================================================
// Data structures
// ===========================================================================

struct GltfVertex {
    glm::vec3 position;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 tangent{0.0f, 0.0f, 0.0f, 1.0f};  // tangent with handedness
};
static_assert(sizeof(GltfVertex) == 48, "GltfVertex must be 48 bytes");

struct GltfMesh {
    std::string name;
    std::vector<GltfVertex> vertices;
    std::vector<uint32_t> indices;
    int materialIndex = 0;
    bool hasTangents = false;
    uint32_t vertexStride = sizeof(GltfVertex);
};

struct GltfTextureData {
    std::vector<uint8_t> pixels;   // Decoded RGBA uint8 pixel data
    int width = 0;
    int height = 0;
    bool valid() const { return !pixels.empty() && width > 0 && height > 0; }
};

struct UVTransform {
    glm::vec2 offset{0.0f};
    glm::vec2 scale{1.0f};
    float rotation = 0.0f;
};

struct GltfMaterial {
    std::string name;
    glm::vec4 baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    float metallic = 0.0f;
    float roughness = 1.0f;
    glm::vec3 emissive{0.0f};
    std::string alphaMode = "OPAQUE";
    float alphaCutoff = 0.5f;
    bool doubleSided = false;

    // --- KHR_materials_* extension fields ---
    bool hasClearcoat = false;
    float clearcoatFactor = 0.0f;
    float clearcoatRoughnessFactor = 0.0f;
    GltfTextureData clearcoat_tex;
    GltfTextureData clearcoat_roughness_tex;

    bool hasSheen = false;
    glm::vec3 sheenColorFactor{0.0f};
    float sheenRoughnessFactor = 0.0f;
    GltfTextureData sheen_color_tex;

    bool hasTransmission = false;
    float transmissionFactor = 0.0f;
    GltfTextureData transmission_tex;

    float ior = 1.5f;
    float emissiveStrength = 1.0f;
    bool isUnlit = false;

    // Decoded texture image data (RGBA8) extracted from GLB
    GltfTextureData base_color_tex;
    GltfTextureData normal_tex;
    GltfTextureData metallic_roughness_tex;
    GltfTextureData occlusion_tex;
    GltfTextureData emissive_tex;

    // KHR_texture_transform
    UVTransform base_color_uv_xform;
    UVTransform normal_uv_xform;
    UVTransform metallic_roughness_uv_xform;

    // Custom properties from glTF extras (for extended bindless structs)
    std::unordered_map<std::string, float> custom_float_properties;
    std::unordered_map<std::string, std::array<float, 4>> custom_vec_properties;
};

// glTF 2.1 shape (top-level `shapes`). Dimensions use the spec defaults when absent.
struct GltfShape {
    std::string name;
    std::string type;                 // box, sphere, capsule, cylinder, plane, mesh, convexMesh, or custom
    glm::vec3 boxSize{1.0f};
    float radius = 0.5f;              // sphere
    float height = 1.0f;              // capsule (default 1) / cylinder (default 2)
    float radiusTop = 0.5f, radiusBottom = 0.5f;
    float sizeX = 0.0f, sizeZ = 0.0f; // plane; 0 = infinite
    int mesh = -1;                    // glTF mesh index (mesh / convexMesh)
};

// glTF 2.1 node.boundingVolume: a box/sphere shape with its own TRS, applied before the node's transform.
struct GltfBoundingVolume {
    int shape = -1;                   // index into GltfScene::shapes
    glm::vec3 translation{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};
    glm::mat4 localMatrix() const {
        return glm::translate(glm::mat4(1.0f), translation) * glm::mat4_cast(rotation) *
               glm::scale(glm::mat4(1.0f), scale);
    }
};

// glTF 2.1 unique ID (top-level `uniqueIds`): a JSON pointer, split into collection/index when it
// has the form /<collection>/<index> (e.g. /nodes/3); otherwise collection is empty.
struct GltfUniqueId {
    std::string pointer;
    std::string collection;
    int index = -1;
};

struct GltfNode {
    std::string name;
    glm::mat4 localTransform{1.0f};
    glm::mat4 worldTransform{1.0f};
    int meshIndex = -1;
    int cameraIndex = -1;
    int lightIndex = -1;
    std::vector<int> children;
    int parent = -1;
    // Own visibility (glTF 2.1 core `visible` [gated on asset.minVersion >= 2.1]
    // AND KHR_node_visibility). Effective visibility = own && all ancestors.
    // Hides the node's meshes (and its subtree's); cameras/lights are unaffected.
    bool visible = true;
    // glTF 2.1: bounding volume of this node (index into GltfScene::shapes), if any.
    bool hasBoundingVolume = false;
    GltfBoundingVolume boundingVolume;
    // glTF 2.1: index into the owning asset's externalAssets (-1 if none). The nested asset's
    // default-scene roots were attached to `children` at load time (distinct copy per node).
    int externalAsset = -1;
    // True for nodes copied from an external asset instance.
    bool fromExternalAsset = false;
};

// glTF 2.1 animation channel targeting a node's `visible` (STEP, uint8 output).
struct VisibilityTrack {
    int node = -1;
    std::vector<float> times;
    std::vector<uint8_t> values;  // nonzero = visible
};

struct GltfCamera {
    std::string name;
    std::string type = "perspective";
    float fovY = glm::radians(60.0f);
    float aspect = 1.0f;
    float zNear = 0.01f;
    float zFar = 1000.0f;
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
};

struct GltfLight {
    std::string name;
    std::string type = "directional";  // directional, point, spot
    glm::vec3 color{1.0f};
    float intensity = 1.0f;
    float range = 0.0f;  // 0 = infinite
    float innerConeAngle = 0.0f;
    float outerConeAngle = 0.7854f;  // pi/4
    glm::vec3 position{0.0f};
    glm::vec3 direction{0.0f, 0.0f, -1.0f};
    // false when every node carrying this light is effectively invisible (glTF 2.1 /
    // KHR_node_visibility); recomputed by flattenScene(). Consumers must skip !visible.
    bool visible = true;
};

// ---------------------------------------------------------------------------
// Dynamic (4D) Gaussian splats: morph-target keyframe animation.
// See docs/lux-4d-spec.md and mobiledlss/gltf/dyn_splat_gltf.py (reference
// writer/reader for the MOBILEDLSS_dynamic_splats convention).
// ---------------------------------------------------------------------------

// One sparse morph target: deltas from the base attributes at `indices`.
// Parallel arrays; indices.size() == dpos.size()/3 == drot.size()/4 == dsh0.size()/3.
struct SplatMorphTarget {
    std::vector<uint32_t> indices;  // global indices into the base splat arrays
    std::vector<float> dpos;        // flat vec3 per sparse entry
    std::vector<float> drot;        // flat vec4 per sparse entry
    std::vector<float> dsh0;        // flat vec3 per sparse entry
};

// One animation keyframe: a time (seconds) and the per-target weight vector
// at that time (as authored -- typically one-hot, weights[0] is all-zero).
struct SplatKeyframe {
    float time = 0.0f;
    std::vector<float> weights;  // length == targets.size()
};

struct SplatDynamics {
    bool has_motion = false;
    std::vector<SplatMorphTarget> targets;    // length K (one per non-base keyframe)
    std::vector<SplatKeyframe> keyframes;     // length K+1, keyframes[0] = base (all-zero weights)
    // mesh.extras.MOBILEDLSS_dynamic_splats, when present (informative --
    // the animation above is authoritative for interpolation semantics).
    std::vector<int> extrasFrames;   // video-frame index per keyframe, parallel to `keyframes`
    bool hasExtrasFps = false;
    float extrasFps = 30.0f;
    std::string rotationBlend = "lerp_renormalize";
};

// Result of evaluating the animation at a point in time: which segment
// (interval between two adjacent keyframes) is active, and the blend
// weights for its low/high target. `hasLow` is false only for the first
// segment, where the "low" side is the (all-zero-delta) base frame.
struct SplatMorphState {
    int highTargetIndex = 0;   // valid index into dynamics.targets
    int lowTargetIndex = -1;   // valid index into dynamics.targets, or -1
    float weightLow = 0.0f;
    float weightHigh = 1.0f;
};

struct GaussianSplatData {
    std::vector<float> positions;    // xyz packed as vec4 (w=1)
    std::vector<float> rotations;    // xyzw quaternion per splat
    std::vector<float> scales;       // log-space xyz per splat
    std::vector<float> opacities;    // logit-space per splat
    // Per-gaussian foreground/actor coverage flag, 0.0/1.0, length == num_splats.
    // Sourced from the custom `_FOREGROUND` vertex attribute (SCALAR, UNSIGNED_BYTE
    // normalized, 255 = foreground) when the primitive has one; else falls back to
    // "gaussian has any morph-target delta" (dynamics.targets[*].indices union);
    // else all-zero. See docs/lux-4d-spec.md and splat_expander.py's
    // `foreground_coverage` config flag (packs this into out_depth's .g channel).
    std::vector<float> foreground;
    std::vector<std::vector<float>> sh_coefficients; // per-degree SH coefficients
    uint32_t sh_degree = 0;
    uint32_t num_splats = 0;
    bool has_splats = false;
    bool khr_format = false;  // true when loaded from KHR_gaussian_splatting attributes
    // KHR_gaussian_splatting extension-object metadata (ratified spec), when present.
    // "srgb_rec709_display" (default assumption) or "lin_rec709_display"; the extension
    // is optional, and the field defaults to the spec's implicit sRGB assumption when absent.
    std::string color_space = "srgb_rec709_display";
    std::string kernel = "ellipse";
    // Dynamic (morph-target-animated) splats, when the source glTF's splat
    // primitive has `targets`. Static assets leave this default-constructed
    // (has_motion == false).
    SplatDynamics dynamics;
};

/**
 * Evaluate the animation at `timeSeconds`, clamped to the keyframe range.
 * Returns which target(s) are active and their blend weights.
 */
SplatMorphState evaluateSplatMorphState(const SplatDynamics& dyn, float timeSeconds);

/**
 * Map an integer video-frame index to a time in seconds: `frame / fps` when
 * `mesh.extras.MOBILEDLSS_dynamic_splats.fps` is present, otherwise index
 * directly into the animation's own keyframe times (clamped).
 */
float splatFrameToTime(const SplatDynamics& dyn, int frame);

// A precomputed per-segment (union of the segment's low+high target sparse
// indices) delta list, ready to upload as the morph-apply compute shader's
// `morph_index` / `morph_delta_*_lo` / `morph_delta_*_hi` GPU buffers. See
// SPECIFICATION.md 12.8 and docs/language-reference.md.
struct SplatMorphSegment {
    std::vector<uint32_t> index;      // merged, de-duplicated indices
    std::vector<float> dposLo, dposHi;   // flat vec3 per merged entry (0 where absent)
    std::vector<float> drotLo, drotHi;   // flat vec4 per merged entry
    std::vector<float> dsh0Lo, dsh0Hi;   // flat vec3 per merged entry
};

/**
 * Build the K precomputed per-segment merged delta lists from `dyn.targets`
 * (segment i pairs low=targets[i-1] (or none if i==0) with high=targets[i]).
 * Call once at load time; segments don't depend on animation time.
 */
std::vector<SplatMorphSegment> buildSplatMorphSegments(const SplatDynamics& dyn);

struct GltfScene {
    std::vector<GltfMesh> meshes;
    std::vector<GltfMaterial> materials;
    std::vector<GltfNode> nodes;
    std::vector<GltfCamera> cameras;
    std::vector<GltfLight> lights;
    std::vector<int> rootNodes;
    // Maps glTF mesh index -> (start, count) in meshes vec (one entry per primitive)
    std::vector<std::pair<size_t, size_t>> meshPrimitiveRanges;
    // KHR_gaussian_splatting data (populated when extension is present)
    GaussianSplatData splat_data;
    // asset.minVersion >= 2.1 (enables 2.1 core features without extensions)
    bool gltf21 = false;
    // glTF 2.1 `visible` animation channels (call applyVisibilityAnimation per frame)
    std::vector<VisibilityTrack> visibilityTracks;
    // glTF 2.1 shapes and bounding volumes (node.boundingVolume -> shapes[]).
    std::vector<GltfShape> shapes;
    // glTF 2.1 uniqueIds of this (top-level) asset: uid -> pointer. Nested assets have their own namespace.
    std::unordered_map<std::string, GltfUniqueId> uniqueIds;
    // node index -> uid (first uid pointing at that node), for UI display.
    std::unordered_map<int, std::string> nodeUniqueIds;
    // glTF 2.1 external assets: number of node copies instantiated from nested assets (recursively
    // counted at each level), and number of distinct nested files loaded.
    int externalAssetInstances = 0;
    int externalAssetsLoaded = 0;
};

/// Look up a uid. Returns nullptr when absent.
const GltfUniqueId* findUniqueId(const GltfScene& scene, const std::string& uid);
/// Node index for a uid of the form /nodes/N, else -1.
int findNodeByUniqueId(const GltfScene& scene, const std::string& uid);

/// World-space axis-aligned bounds of a node's boundingVolume (box/sphere; conservative under
/// non-uniform scale/skew). Uses the node's worldTransform (call flattenScene first). False if the
/// node has no usable box/sphere bounding volume.
bool gltfBoundingVolumeWorldAABB(const GltfScene& scene, int nodeIndex, glm::vec3& outMin, glm::vec3& outMax);

/// World-space line list (pairs of points) outlining the node's bounding volume (box edges / three
/// sphere rings), for debug overlays. Empty if no usable bounding volume.
std::vector<glm::vec3> gltfBoundingVolumeWireframe(const GltfScene& scene, int nodeIndex);

struct DrawItem {
    glm::mat4 worldTransform;
    int meshIndex;
    int materialIndex;
};

struct DrawRange {
    uint32_t indexOffset;
    uint32_t indexCount;
    int materialIndex;
};

// ===========================================================================
// API
// ===========================================================================

/**
 * Load a .glb or .gltf file.
 * Requires cgltf.h to be available in the include path.
 */
GltfScene loadGltf(const std::string& path);

/**
 * Load from an in-memory .glb (GLBv2 or GLBv3) or .gltf JSON blob. `basePath`
 * is used to resolve external buffer URIs (may be empty). Throws on failure.
 */
GltfScene loadGltfFromMemory(const uint8_t* data, size_t size, const std::string& basePath = "");

/** True if the node and all its ancestors are visible. */
bool isNodeEffectivelyVisible(const GltfScene& scene, int nodeIndex);

/** Evaluate STEP `visible` animation tracks at `timeSeconds` and write GltfNode::visible. */
void applyVisibilityAnimation(GltfScene& scene, float timeSeconds);

/**
 * Traverse the scene graph and produce a flat draw list sorted by material.
 */
std::vector<DrawItem> flattenScene(GltfScene& scene);
