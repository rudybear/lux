#pragma once
/**
 * glTF 2.1 (draft) pre-pass helpers for the C++ loader.
 *
 * cgltf (vendored, unmodified) only understands GLBv2 and glTF 2.0 core.
 * This module is deliberately independent of cgltf:
 *   - GLBv3 container parsing (u64 lengths, chunk encoding, multiple chunks)
 *   - asset.minVersion comparison
 *   - a tiny JSON reader used to pull 2.1 core properties out of the raw JSON
 *     (buffer.chunk, node.visible, KHR_node_visibility, material.emissiveStrength,
 *      animation channels targeting `visible`).
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// --- version ---------------------------------------------------------------

/// Parse "major.minor" (further components ignored). Returns false if malformed.
bool gltf21ParseVersion(const std::string& s, int& major, int& minor);
/// True if `minVersion` string is >= 2.1 (numeric compare: "2.10" > "2.1", "2.0" is not).
bool gltf21VersionAtLeast21(const std::string& minVersion);

// --- GLB containers --------------------------------------------------------

struct Gltf21Chunk {
    uint32_t type = 0;
    uint32_t encoding = 0;   // 0 = plain. GLBv2 chunks are always 0.
    size_t   offset = 0;     // payload offset into Gltf21Glb::blob
    size_t   length = 0;     // payload length (padding excluded)
};

struct Gltf21Glb {
    std::vector<uint8_t> blob;          // whole file
    std::vector<Gltf21Chunk> chunks;    // in file order (chunk index == position)
    int mainJson = -1;                  // index of first JSON chunk
    std::string error;                  // set on failure
};

constexpr uint32_t kGlbChunkJson = 0x4E4F534Au;
constexpr uint32_t kGlbChunkBin  = 0x004E4942u;

/// Returns the GLB version (2 or 3) if the blob starts with the glTF magic, else 0.
int gltf21GlbVersion(const uint8_t* data, size_t size);

/// Parse a GLBv3 blob (takes ownership). Refuses: bad lengths, MSB set in u64 lengths,
/// no JSON chunk, main JSON chunk with unknown chunkEncoding. Unknown encodings on other
/// chunks are accepted here and refused when a buffer uses the chunk.
bool gltf21ParseGlbV3(std::vector<uint8_t>&& blob, Gltf21Glb& out);

// --- JSON-derived 2.1 metadata ----------------------------------------------

struct Gltf21VisibilityChannel {
    int node = -1;
    int inputAccessor = -1;    // sampler.input  (float times)
    int outputAccessor = -1;   // sampler.output (uint8 SCALAR, nonzero = visible)
    bool step = true;
};

struct Gltf21File {
    std::string uri;                 // empty if bufferView is used
    int bufferView = -1;
    std::string mimeType;
    std::vector<std::pair<std::string, int>> aliases;   // alias string -> index into files
};

struct Gltf21Shape {
    std::string name;
    std::string type;                // box, sphere, capsule, cylinder, plane, mesh, convexMesh, or custom
    float size[3] = {1, 1, 1};       // box
    float radius = 0.5f;             // sphere
    float height = -1.0f;            // capsule/cylinder (<0: type default)
    float radiusTop = 0.5f, radiusBottom = 0.5f;
    float sizeX = 0.0f, sizeZ = 0.0f;  // plane; 0 = infinite
    int mesh = -1;                   // mesh / convexMesh
};

struct Gltf21BoundingVolume {
    int shape = -1;
    float translation[3] = {0, 0, 0};
    float rotation[4] = {0, 0, 0, 1};   // xyzw
    float scale[3] = {1, 1, 1};
};

struct Gltf21Meta {
    std::string minVersion;              // empty if absent
    bool atLeast21 = false;
    // per buffer: explicit `chunk` index (-1 if absent), and whether `uri` is present
    std::vector<int>  bufferChunk;
    std::vector<bool> bufferHasUri;
    // per node: -1 unset, 0 false, 1 true
    std::vector<signed char> nodeVisibleCore;   // node.visible (only meaningful if atLeast21)
    std::vector<signed char> nodeVisibleKhr;    // extensions.KHR_node_visibility.visible
    // per material: core emissiveStrength, <0 if unset
    std::vector<float> materialEmissiveStrength;
    std::vector<Gltf21VisibilityChannel> visibilityChannels;  // core `visible` target path

    // --- phase 2 ---
    std::vector<int> accessorComponentType;     // raw JSON componentType per accessor (cgltf drops 5124/5130/5131/5134/5135)
    std::vector<int> nodeExternalAsset;         // per node, -1 if none
    std::vector<Gltf21File> files;
    std::vector<int> externalAssetFile;         // externalAssets[i].file
    std::vector<Gltf21Shape> shapes;
    std::vector<signed char> nodeHasBoundingVolume;
    std::vector<Gltf21BoundingVolume> nodeBoundingVolume;
    std::vector<std::pair<std::string, std::string>> uniqueIds;  // uid -> JSON pointer (file order)
    // Non-empty when the document violates a loader-enforced rule (uid chars, unresolved
    // uid pointers, node with both externalAsset and mesh). Loaders must refuse the asset.
    std::string error;
};

/// Resolve an RFC 6901 pointer string against the glTF JSON (true if it points at an element).
bool gltf21PointerResolves(const char* json, size_t size, const std::string& pointer);

/// Parse the glTF JSON text. Returns false only on malformed JSON.
bool gltf21ParseMeta(const char* json, size_t size, Gltf21Meta& out);
