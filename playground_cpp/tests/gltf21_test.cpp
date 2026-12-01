// Standalone glTF 2.1 loader test: builds GLB blobs in memory and runs them
// through loadGltfFromMemory. No GPU needed.
#include "gltf_loader.h"
#include "gltf21.h"
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <sstream>
#include <map>
#include <filesystem>
#include <string>
#include <algorithm>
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

// ===========================================================================
// Shared fixture conformance (tests/fixtures/gltf-2.1/manifest.json)
// ===========================================================================
#ifdef LUX_GLTF21_FIXTURE_DIR
namespace tj {
struct V {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false; double n = 0; std::string s;
    std::vector<V> a; std::vector<std::pair<std::string, V>> o;
    const V* get(const std::string& k) const { for (auto& kv : o) if (kv.first == k) return &kv.second; return nullptr; }
    double num(double d = 0) const { return t == Num ? n : d; }
    size_t size() const { return a.size(); }
    const V& operator[](size_t i) const { return a[i]; }
};
struct P {
    const std::string& s; size_t i = 0;
    void ws() { while (i < s.size() && std::isspace((unsigned char)s[i])) ++i; }
    std::string str() {
        std::string r; ++i;
        while (s[i] != '"') {
            if (s[i] == '\\') {
                ++i;
                if (s[i] == 'u') { unsigned cp = std::stoul(s.substr(i + 1, 4), nullptr, 16); i += 4;
                    if (cp < 0x80) r += char(cp);
                    else if (cp < 0x800) { r += char(0xC0 | (cp >> 6)); r += char(0x80 | (cp & 63)); }
                    else { r += char(0xE0 | (cp >> 12)); r += char(0x80 | ((cp >> 6) & 63)); r += char(0x80 | (cp & 63)); } }
                else r += (s[i] == 'n' ? '\n' : s[i]);
                ++i;
            } else r += s[i++];
        }
        ++i; return r;
    }
    V val() {
        ws(); V v;
        if (s[i] == '{') { v.t = V::Obj; ++i; ws(); if (s[i] == '}') { ++i; return v; }
            for (;;) { ws(); std::string k = str(); ws(); ++i; v.o.emplace_back(k, val()); ws(); if (s[i++] == '}') break; } }
        else if (s[i] == '[') { v.t = V::Arr; ++i; ws(); if (s[i] == ']') { ++i; return v; }
            for (;;) { v.a.push_back(val()); ws(); if (s[i++] == ']') break; } }
        else if (s[i] == '"') { v.t = V::Str; v.s = str(); }
        else if (s.compare(i, 4, "true") == 0) { v.t = V::Bool; v.b = true; i += 4; }
        else if (s.compare(i, 5, "false") == 0) { v.t = V::Bool; i += 5; }
        else if (s.compare(i, 4, "null") == 0) { i += 4; }
        else { size_t e; v.t = V::Num; v.n = std::stod(s.substr(i), &e); i += e; }
        return v;
    }
};
inline V parse(const std::string& text) { P p{text}; return p.val(); }
}

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); return ss.str();
}

static bool sceneGraphMatches(const GltfScene& sc, int node, const tj::V& exp) {
    if (node < 0 || node >= (int)sc.nodes.size()) return false;
    const auto& n = sc.nodes[node];
    if (auto* nm = exp.get("name"); nm && nm->s != n.name) { std::printf("  graph: name '%s' != '%s'\n", n.name.c_str(), nm->s.c_str()); return false; }
    if (auto* m = exp.get("mesh")) {
        if (n.meshIndex < 0 || n.meshIndex >= (int)sc.meshPrimitiveRanges.size()) return false;
        auto [st, cnt] = sc.meshPrimitiveRanges[n.meshIndex];
        if (cnt == 0 || (double)sc.meshes[st].vertices.size() != m->get("vertexCount")->num()) return false;
    }
    const tj::V* kids = exp.get("children");
    size_t want = kids ? kids->size() : 0;
    if (n.children.size() != want) { std::printf("  graph: '%s' has %zu children, want %zu\n", n.name.c_str(), n.children.size(), want); return false; }
    for (size_t i = 0; i < want; i++) if (!sceneGraphMatches(sc, n.children[i], (*kids)[i])) return false;
    return true;
}

static void runFixtureConformance() {
    const std::string dir = LUX_GLTF21_FIXTURE_DIR;
    auto manifest = tj::parse(slurp(dir + "/manifest.json"));
    const tj::V* files = manifest.get("files");
    CHECK(files && files->size() > 20);
    int validN = 0, invalidN = 0;
    for (const auto& entry : files->a) {
        const std::string file = entry.get("file")->s;
        const bool valid = entry.get("valid")->b;
        const tj::V* exp = entry.get("expect");
        // Support files that are not standalone assets (raw .bin, or valid only via a parent's alias).
        if (file.size() > 4 && file.compare(file.size() - 4, 4, ".bin") == 0) continue;
        if (exp && exp->get("note")) continue;
        const std::string path = dir + "/" + file;
        std::printf("fixture %s (%s)\n", file.c_str(), valid ? "valid" : "invalid");
        GltfScene sc;
        bool threw = false; std::string what;
        try { sc = loadGltf(path); } catch (const std::exception& e) { threw = true; what = e.what(); }
        if (!valid) {
            ++invalidN;
            CHECK(threw);
            const tj::V* sub = exp ? exp->get("errorSubstring") : nullptr;
            if (sub) {
                bool found = what.find(sub->s) != std::string::npos;
                if (!found) std::printf("  error '%s' lacks '%s'\n", what.c_str(), sub->s.c_str());
                CHECK(found);
            }
            continue;
        }
        ++validN;
        if (threw) std::printf("  unexpected error: %s\n", what.c_str());
        CHECK(!threw);
        if (threw || !exp) continue;

        // container-level (GLBv3) expectations
        if (auto* gv = exp->get("glbVersion")) {
            std::string raw = slurp(path);
            CHECK(gltf21GlbVersion((const uint8_t*)raw.data(), raw.size()) == (int)gv->num());
            if ((int)gv->num() == 3) {
                Gltf21Glb g;
                CHECK(gltf21ParseGlbV3(std::vector<uint8_t>(raw.begin(), raw.end()), g));
                if (auto* cc = exp->get("chunkCount")) CHECK(g.chunks.size() == (size_t)cc->num());
                if (auto* mj = exp->get("mainJsonChunkIndex")) CHECK(g.mainJson == (int)mj->num());
                if (auto* cs = exp->get("chunks")) {
                    CHECK(cs->size() == g.chunks.size());
                    for (size_t i = 0; i < cs->size() && i < g.chunks.size(); i++) {
                        const auto& c = (*cs)[i]; const auto& gc = g.chunks[i];
                        const std::string t = c.get("type")->s;
                        if (t == "JSON") CHECK(gc.type == kGlbChunkJson);
                        else if (t == "BIN") CHECK(gc.type == kGlbChunkBin);
                        if (auto* en = c.get("encoding")) CHECK(gc.encoding == (uint32_t)en->num());
                        if (auto* ln = c.get("length")) CHECK(gc.length == (size_t)ln->num());
                    }
                }
            }
        }
        if (auto* ms = exp->get("meshes")) {
            // fixtures with one mesh per entry: top-level primitives in order
            for (size_t i = 0; i < ms->size(); i++) {
                const auto& me = (*ms)[i];
                if (i >= sc.meshPrimitiveRanges.size() || sc.meshPrimitiveRanges[i].second == 0) { CHECK(false); continue; }
                const GltfMesh& m = sc.meshes[sc.meshPrimitiveRanges[i].first];
                if (auto* vc = me.get("vertexCount")) CHECK(m.vertices.size() == (size_t)vc->num());
                if (auto* ic = me.get("indexCount")) CHECK(m.indices.size() == (size_t)ic->num());
                if (auto* dec = me.get("decoded")) {
                    float tol = (float)me.get("tolerance")->num(1e-4);
                    auto cmp = [&](const char* key, auto get) {
                        if (auto* arr = dec->get(key))
                            for (size_t v = 0; v < arr->size() && v < m.vertices.size(); v++)
                                for (size_t c = 0; c < (*arr)[v].size(); c++)
                                    CHECK(near(get(m.vertices[v], c), (float)(*arr)[v][c].num(), tol));
                    };
                    cmp("POSITION", [](const GltfVertex& x, size_t c) { return x.position[c]; });
                    cmp("NORMAL", [](const GltfVertex& x, size_t c) { return x.normal[c]; });
                    cmp("TEXCOORD_0", [](const GltfVertex& x, size_t c) { return x.uv[c]; });
                }
            }
        }
        if (auto* nv = exp->get("nodeVisibility"))
            for (auto& kv : nv->o) CHECK(isNodeEffectivelyVisible(sc, std::stoi(kv.first)) == kv.second.b);
        if (exp->get("animationIgnored")) CHECK(sc.visibilityTracks.empty());
        if (auto* an = exp->get("animation")) {
            CHECK(sc.visibilityTracks.size() == 1);
            if (!sc.visibilityTracks.empty()) {
                const auto& tr = sc.visibilityTracks[0]; const tj::V* sm = an->get("samples");
                CHECK(tr.times.size() == sm->size());
                for (size_t i = 0; i < sm->size() && i < tr.times.size(); i++) {
                    CHECK(near(tr.times[i], (float)(*sm)[i].get("time")->num()));
                    CHECK((tr.values[i] != 0) == (*sm)[i].get("visible")->b);
                }
            }
        }
        if (auto* mt = exp->get("materials"))
            for (auto& kv : mt->o) {
                size_t mi = std::stoul(kv.first);
                CHECK(mi < sc.materials.size());
                if (mi >= sc.materials.size()) continue;
                const auto& m = sc.materials[mi];
                if (auto* es = kv.second.get("emissiveStrength")) CHECK(near(m.emissiveStrength, (float)es->num()));
                if (auto* ee = kv.second.get("effectiveEmissive"))
                    for (size_t c = 0; c < 3; c++) CHECK(near(m.emissive[c] * m.emissiveStrength, (float)(*ee)[c].num()));
            }
        if (auto* st = exp->get("shapeTypes")) {
            CHECK(sc.shapes.size() == st->size());
            for (size_t i = 0; i < st->size() && i < sc.shapes.size(); i++) CHECK(sc.shapes[i].type == (*st)[i].s);
            // spec defaults / values from the fixture
            if (sc.shapes.size() >= 5) {
                CHECK(near(sc.shapes[0].boxSize.z, 3.0f));
                CHECK(near(sc.shapes[1].radius, 0.5f));
                CHECK(near(sc.shapes[2].radiusTop, 0.25f) && near(sc.shapes[2].height, 1.0f));
                CHECK(near(sc.shapes[3].height, 2.0f));
                CHECK(near(sc.shapes[4].sizeX, 4.0f));
            }
        }
        if (auto* bv = exp->get("boundingVolumes"))
            for (auto& kv : bv->o) {
                size_t ni = std::stoul(kv.first);
                CHECK(ni < sc.nodes.size() && sc.nodes[ni].hasBoundingVolume);
                if (ni >= sc.nodes.size() || !sc.nodes[ni].hasBoundingVolume) continue;
                int si = sc.nodes[ni].boundingVolume.shape;
                CHECK(si == (int)kv.second.get("shape")->num());
                CHECK(si >= 0 && si < (int)sc.shapes.size() && sc.shapes[si].type == kv.second.get("type")->s);
            }
        if (auto* u = exp->get("uniqueIds"))
            for (auto& kv : u->o) {
                const GltfUniqueId* id = findUniqueId(sc, kv.first);
                CHECK(id && id->pointer == kv.second.s);
            }
        if (auto* g = exp->get("sceneGraph")) {
            CHECK(sc.rootNodes.size() == 1);
            if (!sc.rootNodes.empty()) CHECK(sceneGraphMatches(sc, sc.rootNodes[0], *g));
        }
        if (auto* ei = exp->get("externalAssetInstances")) CHECK(sc.externalAssetInstances == (int)ei->num());
        if (auto* im = exp->get("images")) {
#ifdef LUX_HAVE_WEBP
            const auto& img = (*im)[0];
            const auto& tex = sc.materials[0].base_color_tex;
            CHECK(tex.width == (int)img.get("width")->num() && tex.height == (int)img.get("height")->num());
            const tj::V* tx = img.get("texels");
            for (size_t i = 0; tex.valid() && i < tx->size(); i++)
                for (size_t c = 0; c < 4; c++) CHECK(tex.pixels[i * 4 + c] == (uint8_t)(*tx)[i][c].num());
#else
            std::printf("  (webp texels not decoded: built without libwebp)\n");
#endif
        }
    }
    std::printf("fixtures: %d valid, %d invalid\n", validN, invalidN);
}
#endif

// ===========================================================================
// Phase 2: component types, external assets, bounding volumes (synthetic)
// ===========================================================================
static std::string b64(const std::vector<uint8_t>& d) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < d.size(); i += 3) {
        uint32_t v = d[i] << 16 | (i + 1 < d.size() ? d[i + 1] << 8 : 0) | (i + 2 < d.size() ? d[i + 2] : 0);
        o += T[v >> 18 & 63]; o += T[v >> 12 & 63];
        o += i + 1 < d.size() ? T[v >> 6 & 63] : '='; o += i + 2 < d.size() ? T[v & 63] : '=';
    }
    return o;
}
static std::string dataUri(const std::string& mime, const std::vector<uint8_t>& d) { return "data:" + mime + ";base64," + b64(d); }
static std::string dataUri(const std::string& mime, const std::string& s) { return dataUri(mime, bytes(s)); }

static GltfScene loadStr(const std::string& json, const std::string& base = "") {
    return loadGltfFromMemory(reinterpret_cast<const uint8_t*>(json.data()), json.size(), base);
}

// One triangle whose POSITION accessor uses the given raw componentType + payload (3 x VEC3).
static std::string posDoc(int comp, const std::vector<uint8_t>& payload) {
    return R"({"asset":{"version":"2.1","minVersion":"2.1"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)"
           R"("meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],)"
           R"("accessors":[{"bufferView":0,"componentType":)" + std::to_string(comp) + R"(,"count":3,"type":"VEC3"}],)"
           R"("bufferViews":[{"buffer":0,"byteLength":)" + std::to_string(payload.size()) + R"(}],)"
           R"("buffers":[{"byteLength":)" + std::to_string(payload.size()) + R"(,"uri":")" + dataUri("application/octet-stream", payload) + R"("}]})";
}

static void runPhase2() {
    // ---- new accessor component types ----
    {
        std::vector<uint8_t> h;                       // float16: 1, -2, 0.5, 0, 0.25, 65504, 3, 0, -0.125
        for (uint16_t v : {0x3C00, 0xC000, 0x3800, 0x0000, 0x3400, 0x7BFF, 0x4200, 0x0000, 0xB000}) app(h, v);
        auto s = loadStr(posDoc(5131, h));
        CHECK(s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3);
        if (s.meshes.size() == 1) {
            auto& v = s.meshes[0].vertices;
            CHECK(near(v[0].position.x, 1.0f) && near(v[0].position.y, -2.0f) && near(v[0].position.z, 0.5f));
            CHECK(near(v[1].position.y, 0.25f) && near(v[1].position.z, 65504.0f, 1.0f));
            CHECK(near(v[2].position.x, 3.0f) && near(v[2].position.z, -0.125f));
        }
        std::vector<uint8_t> d;
        for (double x : {1.5, -2.25, 1e10, 0.0, 4.0, 5.0, 6.0, 7.0, 8.0}) app(d, x);
        s = loadStr(posDoc(5130, d));
        CHECK(s.meshes.size() == 1 && near(s.meshes[0].vertices[0].position.y, -2.25f) && near(s.meshes[0].vertices[0].position.z, 1e10f, 1e4f));
        std::vector<uint8_t> i32;
        for (int32_t x : {1, -2, 300000, 0, 0, 0, 7, 8, 9}) app(i32, x);
        s = loadStr(posDoc(5124, i32));
        CHECK(s.meshes.size() == 1 && near(s.meshes[0].vertices[0].position.y, -2.0f) && near(s.meshes[0].vertices[0].position.z, 300000.0f, 1.0f));
        std::vector<uint8_t> i64, u64;
        for (int64_t x : {1, -2, 3, 0, 0, 0, 0, 0, 0}) app(i64, x);
        for (uint64_t x : {1, 2, 3, 4, 5, 6, 7, 8, 9}) app(u64, x);
        s = loadStr(posDoc(5134, i64));
        CHECK(s.meshes.size() == 1 && near(s.meshes[0].vertices[0].position.y, -2.0f));
        s = loadStr(posDoc(5135, u64));
        CHECK(s.meshes.size() == 1 && near(s.meshes[0].vertices[2].position.z, 9.0f));
    }

    // ---- float16 POSITION + NORMAL + TEXCOORD_0 + TANGENT on one mesh primitive ----
    {
        std::vector<uint8_t> h;
        auto push = [&](std::initializer_list<uint16_t> l) { for (uint16_t v : l) app(h, v); };
        push({0x0000,0x0000,0x0000, 0x3C00,0x0000,0x0000, 0x0000,0x3C00,0x0000});            // POS (18B)
        push({0x0000,0x0000,0x3C00, 0x0000,0x0000,0x3C00, 0x0000,0x0000,0x3C00});            // NRM (18B)
        push({0x0000,0x0000, 0x3C00,0x0000, 0x0000,0x3800});                                  // UV  (12B)
        push({0x3C00,0x0000,0x0000,0x3C00, 0x3C00,0x0000,0x0000,0x3C00, 0x3C00,0x0000,0x0000,0x3C00}); // TAN (24B)
        std::string doc = std::string(R"({"asset":{"version":"2.1","minVersion":"2.1"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],)")
            + R"("meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"TANGENT":3}}]}],)"
            + R"("accessors":[{"bufferView":0,"componentType":5131,"count":3,"type":"VEC3"},{"bufferView":1,"componentType":5131,"count":3,"type":"VEC3"},)"
            + R"({"bufferView":2,"componentType":5131,"count":3,"type":"VEC2"},{"bufferView":3,"componentType":5131,"count":3,"type":"VEC4"}],)"
            + R"("bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":18},{"buffer":0,"byteOffset":18,"byteLength":18},{"buffer":0,"byteOffset":36,"byteLength":12},{"buffer":0,"byteOffset":48,"byteLength":24}],)"
            + R"("buffers":[{"byteLength":72,"uri":")" + dataUri("application/octet-stream", h) + R"("}]})";
        auto s = loadStr(doc);
        CHECK(s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3 && s.meshes[0].hasTangents);
        if (s.meshes.size() == 1 && s.meshes[0].vertices.size() == 3) {
            auto& v = s.meshes[0].vertices;
            CHECK(near(v[1].position.x, 1.0f) && near(v[0].normal.z, 1.0f));
            CHECK(near(v[2].uv.y, 0.5f));
            CHECK(near(v[0].tangent.x, 1.0f) && near(v[0].tangent.w, 1.0f));
        }
    }

    // ---- external assets: instancing, composition, visibility, lights, sharing ----
    {
        // Child: root node with a mesh child at +x and a point light; translation on root.
        std::vector<uint8_t> tb = triBin();
        const std::string tri3 = dataUri("application/octet-stream", tb);
        auto childDoc = [&](bool withScene) {
            return std::string(R"({"asset":{"version":"2.1","minVersion":"2.1"},)") + (withScene ? R"("scene":0,"scenes":[{"nodes":[0]}],)" : "") +
                R"("extensionsUsed":["KHR_lights_punctual"],"extensions":{"KHR_lights_punctual":{"lights":[{"type":"point","name":"cl"}]}},)"
                R"("nodes":[{"name":"CRoot","translation":[0,5,0],"children":[1,2]},{"name":"CMesh","mesh":0,"translation":[1,0,0]},)"
                R"({"name":"CLight","extensions":{"KHR_lights_punctual":{"light":0}}}],)" +
                kTriBody + R"("buffers":[{"byteLength":42,"uri":")" + tri3 + R"("}]})";
        };
        auto parentDoc = [&](bool childScene, const std::string& extraNodes = "") {
            std::string file = dataUri("model/gltf+json", childDoc(childScene));
            return R"({"asset":{"version":"2.1","minVersion":"2.1"},"scene":0,"scenes":[{"nodes":[0]}],)"
                   R"("files":[{"uri":")" + file + R"(","mimeType":"model/gltf+json"}],"externalAssets":[{"file":0}],)"
                   R"("nodes":[{"name":"P","children":[1,2,3]},{"name":"I1","externalAsset":0,"translation":[10,0,0]},)"
                   R"({"name":"I2","externalAsset":0,"translation":[0,0,20],"visible":)" + std::string(extraNodes.empty() ? "true" : extraNodes) + R"(},)"
                   R"({"name":"I3","externalAsset":0,"translation":[0,-3,0]}]})";
        };
        auto s = loadStr(parentDoc(true));
        CHECK(s.externalAssetInstances == 3);
        CHECK(s.externalAssetsLoaded == 1);          // one file, loaded once
        CHECK(s.meshes.size() == 1);                 // geometry shared across the 3 instances
        CHECK(s.lights.size() == 3);                 // per-instance light copies
        CHECK(s.nodes.size() == 4 + 3 * 3);          // 3 distinct node copies per instance
        auto draws = flattenScene(s);
        CHECK(draws.size() == 3);
        std::vector<glm::vec3> pos;
        for (auto& d : draws) pos.push_back(glm::vec3(d.worldTransform[3]));
        auto has = [&](glm::vec3 p) { for (auto& q : pos) if (glm::length(q - p) < 1e-4f) return true; return false; };
        CHECK(has({11, 5, 0}) && has({1, 5, 20}) && has({1, 2, 0}));   // instance TRS composes with nested root TRS
        CHECK(s.lights[0].position != s.lights[1].position);
        // Hidden instance: its mesh and its light copy are suppressed; the others stay.
        auto h = loadStr(parentDoc(true, "false"));
        CHECK(flattenScene(h).size() == 2);
        int vis = 0; for (auto& l : h.lights) vis += l.visible; CHECK(vis == 2);
        // Asset without a default scene: valid, attaches nothing.
        auto e = loadStr(parentDoc(false));
        CHECK(e.nodes.size() == 4 && flattenScene(e).empty() && e.lights.empty());
    }

    // ---- external assets: cycles / depth ----
    {
        namespace fs = std::filesystem;
        fs::path dir = fs::temp_directory_path() / "lux_gltf21_cycle";
        fs::create_directories(dir);
        auto mk = [&](const char* name, const char* other) {
            std::ofstream f(dir / name);
            f << R"({"asset":{"version":"2.1","minVersion":"2.1"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"externalAsset":0}],)"
                 R"("files":[{"uri":")" << other << R"(","mimeType":"model/gltf+json"}],"externalAssets":[{"file":0}]})";
        };
        mk("a.gltf", "b.gltf"); mk("b.gltf", "a.gltf"); mk("self.gltf", "self.gltf");
        auto cyc = [&](const char* n) {
            try { loadGltf((dir / n).string()); } catch (const std::exception& e) { return std::string(e.what()).find("cycle") != std::string::npos; }
            return false;
        };
        CHECK(cyc("a.gltf"));
        CHECK(cyc("self.gltf"));
        std::error_code ec; fs::remove_all(dir, ec);
    }

    // ---- bounding volumes ----
    {
        auto s = loadGltf(std::string(LUX_GLTF21_FIXTURE_DIR) + "/shapes-bounding-volumes.gltf");
        flattenScene(s);
        glm::vec3 mn, mx;
        CHECK(gltfBoundingVolumeWorldAABB(s, 0, mn, mx));
        CHECK(near(mn.x, -0.5f) && near(mn.y, -0.5f) && near(mn.z, -1.5f));      // box 1x2x3 at (0,0.5,0)
        CHECK(near(mx.x, 0.5f) && near(mx.y, 1.5f) && near(mx.z, 1.5f));
        CHECK(gltfBoundingVolumeWireframe(s, 0).size() == 24);
        glm::vec3 smn, smx;
        CHECK(gltfBoundingVolumeWorldAABB(s, 1, smn, smx));
        // sphere r=0.5, bv scale (1,2,1) rot 45deg about Z, node scale 2 rot 90deg about Y at x=3: conservative & contains the center
        glm::vec3 c = glm::vec3((s.nodes[1].worldTransform * s.nodes[1].boundingVolume.localMatrix())[3]);
        CHECK(smn.x <= c.x && c.x <= smx.x && smx.y > smn.y && smx.z > smn.z);
        CHECK(!gltfBoundingVolumeWorldAABB(s, 5, smn, smx));
        CHECK(gltfBoundingVolumeWireframe(s, 1).size() == 192);
    }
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

#ifdef LUX_GLTF21_FIXTURE_DIR
    runFixtureConformance();
    runPhase2();
#endif

    std::printf("gltf21_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
