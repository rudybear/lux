// Standalone glTF 2.1 loader test: builds GLB blobs in memory and runs them
// through loadGltfFromMemory. No GPU needed.
#include "gltf_loader.h"
#include "gltf21.h"
#include <cstdio>
#include <cstring>
#include <functional>
#ifdef LUX_HAVE_WEBP
#include <webp/encode.h>
#endif

static int g_fail = 0, g_pass = 0;
#define CHECK(c) do { if (c) ++g_pass; else { ++g_fail; std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); } } while (0)
static bool near(float a, float b, float e = 1e-4f) { return std::fabs(a - b) <= e; }

static void put32(std::vector<uint8_t>& v, uint32_t x) { for (int i = 0; i < 4; i++) v.push_back((x >> (8 * i)) & 255); }
static void put64(std::vector<uint8_t>& v, uint64_t x) { for (int i = 0; i < 8; i++) v.push_back((x >> (8 * i)) & 255); }
static void pad8(std::vector<uint8_t>& v) { while (v.size() % 8) v.push_back(0); }

struct Ch { uint32_t type; uint32_t enc; std::vector<uint8_t> data; };
static std::vector<uint8_t> glb3(const std::vector<Ch>& chs) {
    std::vector<uint8_t> v;
    put32(v, 0x46546C67); put32(v, 3); put64(v, 0);
    for (auto& c : chs) {
        pad8(v);
        put32(v, c.type); put32(v, c.enc); put64(v, c.data.size());
        v.insert(v.end(), c.data.begin(), c.data.end());
    }
    uint64_t total = v.size();
    for (int i = 0; i < 8; i++) v[8 + i] = (total >> (8 * i)) & 255;
    return v;
}
static std::vector<uint8_t> glb2(const std::string& json, const std::vector<uint8_t>& bin) {
    std::string j = json; while (j.size() % 4) j += ' ';
    std::vector<uint8_t> b = bin; while (b.size() % 4) b.push_back(0);
    std::vector<uint8_t> v;
    put32(v, 0x46546C67); put32(v, 2); put32(v, uint32_t(12 + 8 + j.size() + 8 + b.size()));
    put32(v, uint32_t(j.size())); put32(v, kGlbChunkJson); v.insert(v.end(), j.begin(), j.end());
    put32(v, uint32_t(b.size())); put32(v, kGlbChunkBin); v.insert(v.end(), b.begin(), b.end());
    return v;
}
static std::vector<uint8_t> bytes(const std::string& s) { return {s.begin(), s.end()}; }

template <class T> static void app(std::vector<uint8_t>& b, T v) {
    uint8_t t[sizeof(T)]; std::memcpy(t, &v, sizeof(T)); b.insert(b.end(), t, t + sizeof(T));
}
static GltfScene load(const std::vector<uint8_t>& b) { return loadGltfFromMemory(b.data(), b.size(), ""); }
static bool throws(const std::vector<uint8_t>& b) { try { load(b); } catch (const std::exception&) { return true; } return false; }

// Triangle, float positions. Binary: 3 * vec3 float = 36 bytes + 3 u16 indices (pad to 40 -> 42)
static std::vector<uint8_t> triBin() {
    std::vector<uint8_t> b;
    float p[9] = {0,0,0, 1,0,0, 0,1,0};
    for (float f : p) app(b, f);
    for (uint16_t i : {0, 1, 2}) app(b, i);
    return b;
}
static const char* kTriBody =
    R"("meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
    R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
    R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],)"
    R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)";

static std::string tri(const std::string& minV, const std::string& bufferExtra, const std::string& nodes,
                       const std::string& extra = "") {
    std::string asset = R"("asset":{"version":"2.0")" + (minV.empty() ? "" : R"(,"minVersion":")" + minV + "\"") + "},";
    return "{" + asset + kTriBody + R"("buffers":[{"byteLength":42)" + bufferExtra + "}]," + nodes +
           R"("scenes":[{"nodes":[0]}],"scene":0)" + extra + "}";
}

int main() {
    // ---- version helper ----
    CHECK(gltf21VersionAtLeast21("2.1"));
    CHECK(gltf21VersionAtLeast21("2.10"));
    CHECK(gltf21VersionAtLeast21("3.0"));
    CHECK(!gltf21VersionAtLeast21("2.0"));
    CHECK(!gltf21VersionAtLeast21("2"));
    CHECK(!gltf21VersionAtLeast21("garbage"));
    CHECK(!gltf21VersionAtLeast21(""));

    // ---- GLBv3: explicit chunk, non-JSON chunk before JSON, extra JSON chunk ----
    {
        auto json = tri("2.1", R"(,"chunk":3)", R"("nodes":[{"mesh":0}],)");
        auto g = glb3({{0x12345678, 0, {1,2,3}}, {kGlbChunkJson, 0, bytes(json)},
                       {kGlbChunkJson, 0, bytes("{}")}, {kGlbChunkBin, 0, triBin()}});
        auto s = load(g);
        CHECK(s.meshes.size() == 1);
        CHECK(s.meshes[0].vertices.size() == 3);
        CHECK(near(s.meshes[0].vertices[1].position.x, 1.0f));
        CHECK(s.meshes[0].indices.size() == 3 && s.meshes[0].indices[2] == 2);
        CHECK(s.gltf21);
    }
    // ---- GLBv3: implicit buffer 0 -> BIN at chunk index 1; length not multiple of 4/8 ----
    {
        auto json = tri("", "", R"("nodes":[{"mesh":0}],)");
        auto g = glb3({{kGlbChunkJson, 0, bytes(json)}, {kGlbChunkBin, 0, triBin()}});
        auto s = load(g);
        CHECK(s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3);
        CHECK(!s.gltf21);
        // implicit but chunk 1 isn't BIN -> refuse
        auto g2 = glb3({{kGlbChunkJson, 0, bytes(json)}, {0xABCDEF01, 0, triBin()}});
        CHECK(throws(g2));
        auto g3 = glb3({{kGlbChunkJson, 0, bytes(json)}});
        CHECK(throws(g3));
    }
    // ---- chunkEncoding refusal ----
    {
        auto json = tri("2.1", R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)");
        CHECK(throws(glb3({{kGlbChunkJson, 7, bytes(json)}, {kGlbChunkBin, 0, triBin()}})));       // main JSON
        CHECK(throws(glb3({{kGlbChunkJson, 0, bytes(json)}, {kGlbChunkBin, 5, triBin()}})));       // used chunk
        auto json2 = tri("2.1", R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)");
        CHECK(!throws(glb3({{kGlbChunkJson, 0, bytes(json2)}, {kGlbChunkBin, 0, triBin()}, {kGlbChunkBin, 9, {1}}}))); // unused
    }
    // ---- malformed GLBv3 lengths ----
    {
        auto json = tri("2.1", R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)");
        auto g = glb3({{kGlbChunkJson, 0, bytes(json)}, {kGlbChunkBin, 0, triBin()}});
        auto bad = g; bad[15] |= 0x80;                       // MSB of total length
        CHECK(throws(bad));
        bad = g; bad.resize(bad.size() - 4);                 // declared length > file
        CHECK(throws(bad));
        bad = g; bad[16 + 8 + 7] |= 0x80;                    // MSB of first chunkLength
        CHECK(throws(bad));
        // chunk shorter than buffer.byteLength
        auto json3 = tri("2.1", R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)");
        auto bin = triBin(); bin.resize(20);
        CHECK(throws(glb3({{kGlbChunkJson, 0, bytes(json3)}, {kGlbChunkBin, 0, bin}})));
    }
    // ---- GLBv2 unchanged ----
    {
        auto s = load(glb2(tri("", "", R"("nodes":[{"mesh":0}],)"), triBin()));
        CHECK(s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3);
        // plain .gltf JSON with data URI
        CHECK(throws(bytes("not gltf")));
    }

    // ---- node visibility ----
    auto drawsFor = [&](const std::string& minV, const std::string& nodes) {
        auto s = load(glb3({{kGlbChunkJson, 0, bytes(tri(minV, R"(,"chunk":1)", nodes))}, {kGlbChunkBin, 0, triBin()}}));
        return flattenScene(s).size();
    };
    CHECK(drawsFor("2.1", R"("nodes":[{"mesh":0,"visible":false}],)") == 0);
    CHECK(drawsFor("2.0", R"("nodes":[{"mesh":0,"visible":false}],)") == 1);   // gated
    CHECK(drawsFor("", R"("nodes":[{"mesh":0,"visible":false}],)") == 1);      // gated
    CHECK(drawsFor("2.10", R"("nodes":[{"mesh":0,"visible":false}],)") == 0);
    CHECK(drawsFor("2.1", R"("nodes":[{"mesh":0,"visible":true}],)") == 1);
    CHECK(drawsFor("", R"("extensionsUsed":[],"nodes":[{"mesh":0,"extensions":{"KHR_node_visibility":{"visible":false}}}],)") == 0);
    // ancestors: parent hidden, child has mesh
    CHECK(drawsFor("2.1", R"("nodes":[{"visible":false,"children":[1]},{"mesh":0,"visible":true}],)") == 0);
    CHECK(drawsFor("2.1", R"("nodes":[{"children":[1]},{"mesh":0}],)") == 1);
    CHECK(drawsFor("", R"("nodes":[{"extensions":{"KHR_node_visibility":{"visible":false}},"children":[1]},{"mesh":0}],)") == 0);

    // ---- lights on invisible nodes ----
    {
        const char* L = R"("extensions":{"KHR_lights_punctual":{"lights":[{"type":"point"},{"type":"point"}]}},)";
        auto lightVis = [&](const std::string& minV, const std::string& nodes) {
            auto s = load(glb3({{kGlbChunkJson, 0, bytes(tri(minV, R"(,"chunk":1)", nodes + L))}, {kGlbChunkBin, 0, triBin()}}));
            flattenScene(s);
            std::string r;
            for (auto& l : s.lights) r += l.visible ? '1' : '0';
            return r;
        };
        CHECK(lightVis("2.1", R"("nodes":[{"extensions":{"KHR_lights_punctual":{"light":0}}}],)") == "11"); // light 1 unattached: stays visible
        CHECK(lightVis("2.1", R"("nodes":[{"visible":false,"extensions":{"KHR_lights_punctual":{"light":0}}}],)") == "01");
        CHECK(lightVis("2.0", R"("nodes":[{"visible":false,"extensions":{"KHR_lights_punctual":{"light":0}}}],)") == "11"); // gated
        CHECK(lightVis("", R"("nodes":[{"extensions":{"KHR_node_visibility":{"visible":false},"KHR_lights_punctual":{"light":0}}}],)") == "01");
        // ancestor invisible
        CHECK(lightVis("2.1", R"("nodes":[{"visible":false,"children":[1]},{"extensions":{"KHR_lights_punctual":{"light":0}}}],)") == "01");
    }
    // ---- visible animation (STEP, uint8) ----
    {
        std::vector<uint8_t> bin = triBin();            // 42 bytes
        bin.push_back(0); bin.push_back(0);             // pad to 44
        app(bin, 0.0f); app(bin, 1.0f); app(bin, 2.0f); // times @44..56
        bin.push_back(1); bin.push_back(0); bin.push_back(1); // values @56..59
        std::string json =
            R"({"asset":{"version":"2.0","minVersion":"2.1"},)" + std::string(kTriBody).substr(0, std::strlen(kTriBody) - 2) +
            R"(,{"buffer":0,"byteOffset":44,"byteLength":12},{"buffer":0,"byteOffset":56,"byteLength":3}],)"
            R"("buffers":[{"byteLength":59,"chunk":1}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0,)"
            R"("animations":[{"samplers":[{"input":2,"output":3,"interpolation":"STEP"}],"channels":[{"sampler":0,"target":{"node":0,"path":"visible"}}]}]})";
        // accessors need 2 more entries: splice into the accessor array
        auto pos = json.find(R"("type":"SCALAR"}],)");
        json.insert(pos + std::strlen(R"("type":"SCALAR"})"),
                    R"(,{"bufferView":2,"componentType":5126,"count":3,"type":"SCALAR","min":[0],"max":[2]},)"
                    R"({"bufferView":3,"componentType":5121,"count":3,"type":"SCALAR"})");
        auto s = load(glb3({{kGlbChunkJson, 0, bytes(json)}, {kGlbChunkBin, 0, bin}}));
        CHECK(s.visibilityTracks.size() == 1);
        if (!s.visibilityTracks.empty()) {
            applyVisibilityAnimation(s, 0.5f);  CHECK(flattenScene(s).size() == 1);
            applyVisibilityAnimation(s, 1.5f);  CHECK(flattenScene(s).size() == 0);
            applyVisibilityAnimation(s, 2.5f);  CHECK(flattenScene(s).size() == 1);
        }
    }

    // ---- emissive strength ----
    {
        auto mat = [&](const std::string& minV, const std::string& m) {
            std::string j = tri(minV, R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)", R"(,"materials":[)" + m + "]");
            return load(glb3({{kGlbChunkJson, 0, bytes(j)}, {kGlbChunkBin, 0, triBin()}}));
        };
        CHECK(near(mat("2.1", R"({"emissiveStrength":4.5})").materials[0].emissiveStrength, 4.5f));
        CHECK(near(mat("2.0", R"({"emissiveStrength":4.5})").materials[0].emissiveStrength, 1.0f));  // gated
        CHECK(near(mat("", R"({"extensions":{"KHR_materials_emissive_strength":{"emissiveStrength":3}}})")
                       .materials[0].emissiveStrength, 3.0f));
        CHECK(near(mat("2.1", R"({})").materials[0].emissiveStrength, 1.0f));
    }

    // ---- quantization + texcoord gap ----
    {
        // positions int16 non-normalized (by value), normals int8 normalized (incl. -128), UV_1 uint8 normalized
        std::vector<uint8_t> b;
        int16_t pos[9] = {0,0,0, 2,0,0, 0,3,0};          // 18 bytes
        for (auto p : pos) app(b, p);
        while (b.size() % 4) b.push_back(0);             // 20
        size_t nOff = b.size();
        int8_t nrm[12] = {-128,0,127,0, 0,127,0,0, 0,-127,0,0};  // 3 * (3 bytes + 1 pad)
        for (auto n : nrm) app(b, n);                    // 12 bytes, stride 4
        size_t uvOff = b.size();
        uint8_t uv[8] = {255,0, 0,255, 51,0, 0,0};       // 3 * 2 bytes padded to stride 2 -> 6
        for (int i = 0; i < 6; i++) app(b, uv[i]);
        size_t idxOff = (b.size() + 1) & ~size_t(1);
        while (b.size() < idxOff) b.push_back(0);
        for (uint16_t i : {0, 1, 2}) app(b, i);
        std::string j =
            R"({"asset":{"version":"2.0","minVersion":"2.1"},"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_1":2},"indices":3,"material":0}]}],)"
            R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0,"texCoord":1}}}],)"
            R"("textures":[{"source":0}],"images":[{"bufferView":4,"mimeType":"image/png"}],)"
            R"("accessors":[{"bufferView":0,"componentType":5122,"count":3,"type":"VEC3"},)"
            R"({"bufferView":1,"componentType":5120,"normalized":true,"count":3,"type":"VEC3"},)"
            R"({"bufferView":2,"componentType":5121,"normalized":true,"count":3,"type":"VEC2"},)"
            R"({"bufferView":3,"componentType":5123,"count":3,"type":"SCALAR"}],)"
            R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":18},{"buffer":0,"byteOffset":)" + std::to_string(nOff) + R"(,"byteLength":12,"byteStride":4},)"
            R"({"buffer":0,"byteOffset":)" + std::to_string(uvOff) + R"(,"byteLength":6},{"buffer":0,"byteOffset":)" + std::to_string(idxOff) + R"(,"byteLength":6},)"
            R"({"buffer":0,"byteOffset":0,"byteLength":4}],)"
            R"("buffers":[{"byteLength":)" + std::to_string(b.size()) + R"(,"chunk":1}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0})";
        auto s = load(glb3({{kGlbChunkJson, 0, bytes(j)}, {kGlbChunkBin, 0, b}}));
        CHECK(s.meshes.size() == 1);
        if (!s.meshes.empty()) {
            auto& v = s.meshes[0].vertices;
            CHECK(v.size() == 3);
            CHECK(near(v[1].position.x, 2.0f) && near(v[2].position.y, 3.0f));
            CHECK(near(v[0].normal.x, -1.0f));                 // max(-128/127,-1)
            CHECK(near(v[0].normal.z, 1.0f));
            CHECK(near(v[2].normal.y, -1.0f));
            // TEXCOORD_0 absent, material samples set 1 -> use set 1 (no zero-fill / crash)
            CHECK(near(v[0].uv.x, 1.0f) && near(v[0].uv.y, 0.0f));
            CHECK(near(v[1].uv.y, 1.0f));
            CHECK(near(v[2].uv.x, 0.2f));
        }
    }

    // ---- WebP image without EXT_texture_webp (minVersion 2.1) ----
    {
        std::vector<uint8_t> webp;
#ifdef LUX_HAVE_WEBP
        uint8_t rgba[4 * 4 * 4];
        for (int i = 0; i < 16; i++) { rgba[i*4] = 200; rgba[i*4+1] = 10; rgba[i*4+2] = 30; rgba[i*4+3] = 255; }
        uint8_t* out = nullptr;
        size_t n = WebPEncodeLosslessRGBA(rgba, 4, 4, 16, &out);
        webp.assign(out, out + n); WebPFree(out);
#else
        webp = bytes("RIFF\x04\0\0\0WEBPxxxx");
#endif
        std::vector<uint8_t> b = triBin();
        while (b.size() % 4) b.push_back(0);
        size_t webpOff = b.size();
        b.insert(b.end(), webp.begin(), webp.end());
        std::string j = tri("2.1", R"(,"chunk":1)", R"("nodes":[{"mesh":0}],)",
            R"(,"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],"textures":[{"source":0}],)"
            R"("images":[{"bufferView":2,"mimeType":"image/webp"}])");
        // append bufferView 2 and fix buffer length
        auto bvEnd = j.find("],\"buffers\"");
        j.insert(bvEnd, R"(,{"buffer":0,"byteOffset":)" + std::to_string(webpOff) + R"(,"byteLength":)" + std::to_string(webp.size()) + "}");
        auto bl = j.find("\"byteLength\":42,"); j.replace(bl, 16, "\"byteLength\":" + std::to_string(b.size()) + ",");
        // primitive references material 0
        auto pa = j.find(R"("indices":1)"); j.replace(pa, 11, R"("indices":1,"material":0)");
        auto s = load(glb3({{kGlbChunkJson, 0, bytes(j)}, {kGlbChunkBin, 0, b}}));
        CHECK(s.materials.size() == 1);
#ifdef LUX_HAVE_WEBP
        CHECK(s.materials[0].base_color_tex.width == 4 && s.materials[0].base_color_tex.height == 4);
        CHECK(!s.materials[0].base_color_tex.pixels.empty() && s.materials[0].base_color_tex.pixels[0] == 200);
#else
        CHECK(s.materials[0].base_color_tex.pixels.empty());   // warning + empty placeholder
#endif
    }

    std::printf("gltf21_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
