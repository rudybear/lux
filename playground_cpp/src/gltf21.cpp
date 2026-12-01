#include "gltf21.h"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>

// ===========================================================================
// Version
// ===========================================================================

bool gltf21ParseVersion(const std::string& s, int& major, int& minor) {
    size_t i = 0;
    auto num = [&](int& out) {
        size_t st = i;
        long v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + (s[i] - '0');
            if (v > 1000000) v = 1000000;
            ++i;
        }
        out = static_cast<int>(v);
        return i > st;
    };
    if (!num(major)) return false;
    minor = 0;
    if (i < s.size() && s[i] == '.') {
        ++i;
        if (!num(minor)) return false;
    }
    return true;
}

bool gltf21VersionAtLeast21(const std::string& minVersion) {
    int ma = 0, mi = 0;
    if (!gltf21ParseVersion(minVersion, ma, mi)) return false;
    return ma > 2 || (ma == 2 && mi >= 1);
}

// ===========================================================================
// GLB
// ===========================================================================

static uint32_t rdU32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static uint64_t rdU64(const uint8_t* p) {
    return uint64_t(rdU32(p)) | (uint64_t(rdU32(p + 4)) << 32);
}

int gltf21GlbVersion(const uint8_t* d, size_t n) {
    if (n < 12 || rdU32(d) != 0x46546C67u) return 0;
    uint32_t v = rdU32(d + 4);
    return (v == 2 || v == 3) ? static_cast<int>(v) : 0;
}

bool gltf21ParseGlbV3(std::vector<uint8_t>&& blob, Gltf21Glb& out) {
    out = Gltf21Glb{};
    out.blob = std::move(blob);
    const uint8_t* d = out.blob.data();
    const size_t n = out.blob.size();
    if (gltf21GlbVersion(d, n) != 3) { out.error = "not a GLBv3 file"; return false; }
    if (n < 16) { out.error = "GLBv3 header truncated"; return false; }
    uint64_t total = rdU64(d + 8);
    if (total >> 63) { out.error = "GLBv3 length has MSB set"; return false; }
    if (total > n) { out.error = "GLBv3 declared length exceeds file size"; return false; }
    if (total < 16) { out.error = "GLBv3 declared length too small"; return false; }
    size_t end = static_cast<size_t>(total);
    size_t pos = 16;  // 8-byte aligned by construction
    while (pos < end) {
        if (end - pos < 16) { out.error = "GLBv3 chunk header truncated"; return false; }
        Gltf21Chunk c;
        c.type = rdU32(d + pos);
        c.encoding = rdU32(d + pos + 4);
        uint64_t len = rdU64(d + pos + 8);
        if (len >> 63) { out.error = "GLBv3 chunkLength has MSB set"; return false; }
        if (len > end - pos - 16) { out.error = "GLBv3 chunk exceeds file length"; return false; }
        c.offset = pos + 16;
        c.length = static_cast<size_t>(len);
        out.chunks.push_back(c);
        if (c.type == kGlbChunkJson && out.mainJson < 0) out.mainJson = static_cast<int>(out.chunks.size() - 1);
        pos = (c.offset + c.length + 7) & ~size_t(7);
    }
    if (out.mainJson < 0) { out.error = "GLBv3 has no JSON chunk"; return false; }
    if (out.chunks[out.mainJson].encoding != 0) {
        out.error = "GLBv3 main JSON chunk has unknown chunk encoding (chunkEncoding != 0)";
        return false;
    }
    return true;
}

// ===========================================================================
// Minimal JSON DOM
// ===========================================================================

namespace {

struct JV {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<JV> a;
    std::vector<std::pair<std::string, JV>> o;
    const JV* get(const char* k) const {
        if (t != Obj) return nullptr;
        for (auto& kv : o) if (kv.first == k) return &kv.second;
        return nullptr;
    }
};

struct JP {
    const char* p; const char* e; int depth = 0;
    void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p; }
    bool str(std::string& out) {
        if (p >= e || *p != '"') return false;
        ++p;
        while (p < e && *p != '"') {
            if (*p == '\\') {
                ++p; if (p >= e) return false;
                switch (*p) {
                    case 'n': out += '\n'; break; case 't': out += '\t'; break;
                    case 'r': out += '\r'; break; case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        if (e - p < 5) return false;
                        auto hex4 = [&](const char* q, unsigned& v) {
                            v = 0;
                            for (int i = 0; i < 4; i++) {
                                char ch = q[i]; v <<= 4;
                                if (ch >= '0' && ch <= '9') v |= ch - '0';
                                else if (ch >= 'a' && ch <= 'f') v |= ch - 'a' + 10;
                                else if (ch >= 'A' && ch <= 'F') v |= ch - 'A' + 10;
                                else return false;
                            }
                            return true;
                        };
                        unsigned cp = 0;
                        if (!hex4(p + 1, cp)) return false;
                        p += 4;
                        if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 7 && p[1] == '\\' && p[2] == 'u') {
                            unsigned lo = 0;
                            if (hex4(p + 3, lo) && lo >= 0xDC00 && lo < 0xE000) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                p += 6;
                            }
                        }
                        if (cp < 0x80) out += static_cast<char>(cp);
                        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 63)); }
                        else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 63)); out += static_cast<char>(0x80 | (cp & 63)); }
                        else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 63)); out += static_cast<char>(0x80 | ((cp >> 6) & 63)); out += static_cast<char>(0x80 | (cp & 63)); }
                        break;
                    }
                    default: out += *p;
                }
                ++p;
            } else out += *p++;
        }
        if (p >= e) return false;
        ++p;
        return true;
    }
    bool val(JV& v) {
        ws();
        if (p >= e || depth > 200) return false;
        char c = *p;
        if (c == '{') {
            ++p; ++depth; v.t = JV::Obj; ws();
            if (p < e && *p == '}') { ++p; --depth; return true; }
            for (;;) {
                ws(); std::string k; if (!str(k)) return false;
                ws(); if (p >= e || *p != ':') return false; ++p;
                JV c2; if (!val(c2)) return false;
                v.o.emplace_back(std::move(k), std::move(c2));
                ws(); if (p >= e) return false;
                if (*p == ',') { ++p; continue; }
                if (*p == '}') { ++p; break; }
                return false;
            }
            --depth; return true;
        }
        if (c == '[') {
            ++p; ++depth; v.t = JV::Arr; ws();
            if (p < e && *p == ']') { ++p; --depth; return true; }
            for (;;) {
                JV c2; if (!val(c2)) return false;
                v.a.push_back(std::move(c2));
                ws(); if (p >= e) return false;
                if (*p == ',') { ++p; continue; }
                if (*p == ']') { ++p; break; }
                return false;
            }
            --depth; return true;
        }
        if (c == '"') { v.t = JV::Str; return str(v.s); }
        if (e - p >= 4 && !strncmp(p, "true", 4)) { v.t = JV::Bool; v.b = true; p += 4; return true; }
        if (e - p >= 5 && !strncmp(p, "false", 5)) { v.t = JV::Bool; v.b = false; p += 5; return true; }
        if (e - p >= 4 && !strncmp(p, "null", 4)) { v.t = JV::Null; p += 4; return true; }
        char* endp = nullptr;
        std::string tmp(p, std::min<size_t>(e - p, 64));
        double d = std::strtod(tmp.c_str(), &endp);
        if (endp == tmp.c_str()) return false;
        v.t = JV::Num; v.n = d; p += (endp - tmp.c_str());
        return true;
    }
};

int jint(const JV* v, int def) { return (v && v->t == JV::Num) ? static_cast<int>(v->n) : def; }
float jflt(const JV* v, float def) { return (v && v->t == JV::Num) ? static_cast<float>(v->n) : def; }
void jfloats(const JV* v, float* out, size_t n) {
    if (!v || v->t != JV::Arr) return;
    for (size_t i = 0; i < n && i < v->a.size(); i++) if (v->a[i].t == JV::Num) out[i] = static_cast<float>(v->a[i].n);
}

// RFC 6901 pointer resolution against a JV tree.
bool resolvePointer(const JV& root, const std::string& ptr) {
    if (ptr.empty() || ptr[0] != '/') return false;
    const JV* cur = &root;
    size_t i = 1;
    while (i <= ptr.size()) {
        size_t j = ptr.find('/', i);
        if (j == std::string::npos) j = ptr.size();
        std::string seg = ptr.substr(i, j - i), key;
        for (size_t k = 0; k < seg.size(); k++) {
            if (seg[k] == '~') {
                if (k + 1 < seg.size() && seg[k + 1] == '0') { key += '~'; k++; }
                else if (k + 1 < seg.size() && seg[k + 1] == '1') { key += '/'; k++; }
                else return false;
            } else key += seg[k];
        }
        if (cur->t == JV::Arr) {
            if (key.empty() || key.size() > 9 || (key.size() > 1 && key[0] == '0')) return false;
            for (char ch : key) if (!std::isdigit(static_cast<unsigned char>(ch))) return false;
            size_t idx = std::stoul(key);
            if (idx >= cur->a.size()) return false;
            cur = &cur->a[idx];
        } else if (cur->t == JV::Obj) {
            cur = cur->get(key.c_str());
            if (!cur) return false;
        } else return false;
        i = j + 1;
    }
    return true;
}

// Forbidden unique-ID characters (spec "Unique IDs"): " # * , . : | ? @ < > { } [ ] / \ % and controls.
bool uidHasForbidden(const std::string& s) {
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x20 || c == 0x7F) return true;
        if (c == 0xC2 && i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) >= 0x80 &&
            static_cast<unsigned char>(s[i + 1]) <= 0x9F) return true;
        if (std::strchr("\"#*,.:|?@<>{}[]/\\%", c) && c != 0) return true;
    }
    return false;
}

} // namespace

bool gltf21ParseMeta(const char* json, size_t size, Gltf21Meta& m) {
    m = Gltf21Meta{};
    JV root;
    JP jp{json, json + size};
    if (!jp.val(root) || root.t != JV::Obj) return false;
    jp.ws();

    if (auto* asset = root.get("asset")) {
        if (auto* mv = asset->get("minVersion"); mv && mv->t == JV::Str) {
            m.minVersion = mv->s;
            m.atLeast21 = gltf21VersionAtLeast21(mv->s);
        }
    }
    if (auto* bufs = root.get("buffers"); bufs && bufs->t == JV::Arr) {
        for (auto& b : bufs->a) {
            m.bufferChunk.push_back(jint(b.get("chunk"), -1));
            m.bufferHasUri.push_back(b.get("uri") != nullptr);
        }
    }
    if (auto* nodes = root.get("nodes"); nodes && nodes->t == JV::Arr) {
        for (auto& n : nodes->a) {
            signed char core = -1, khr = -1;
            if (auto* v = n.get("visible"); v && v->t == JV::Bool) core = v->b ? 1 : 0;
            if (auto* ex = n.get("extensions"))
                if (auto* nv = ex->get("KHR_node_visibility"))
                    if (auto* v = nv->get("visible"); v && v->t == JV::Bool) khr = v->b ? 1 : 0;
            m.nodeVisibleCore.push_back(core);
            m.nodeVisibleKhr.push_back(khr);
        }
    }
    if (auto* mats = root.get("materials"); mats && mats->t == JV::Arr) {
        for (auto& mt : mats->a) {
            float es = -1.0f;
            if (auto* v = mt.get("emissiveStrength"); v && v->t == JV::Num) es = static_cast<float>(v->n);
            m.materialEmissiveStrength.push_back(es);
        }
    }
    if (auto* anims = root.get("animations"); anims && anims->t == JV::Arr) {
        for (auto& an : anims->a) {
            auto* chans = an.get("channels");
            auto* samps = an.get("samplers");
            if (!chans || chans->t != JV::Arr || !samps || samps->t != JV::Arr) continue;
            for (auto& ch : chans->a) {
                auto* tg = ch.get("target");
                if (!tg) continue;
                auto* path = tg->get("path");
                if (!path || path->t != JV::Str || path->s != "visible") continue;
                int si = jint(ch.get("sampler"), -1);
                if (si < 0 || si >= static_cast<int>(samps->a.size())) continue;
                const JV& sm = samps->a[si];
                Gltf21VisibilityChannel vc;
                vc.node = jint(tg->get("node"), -1);
                vc.inputAccessor = jint(sm.get("input"), -1);
                vc.outputAccessor = jint(sm.get("output"), -1);
                auto* interp = sm.get("interpolation");
                vc.step = !interp || interp->t != JV::Str || interp->s == "STEP";
                if (vc.node >= 0 && vc.inputAccessor >= 0 && vc.outputAccessor >= 0 && vc.step)
                    m.visibilityChannels.push_back(vc);
            }
        }
    }

    // ---- phase 2: accessors, external assets, shapes, bounding volumes, uniqueIds ----
    if (auto* accs = root.get("accessors"); accs && accs->t == JV::Arr)
        for (auto& a : accs->a) m.accessorComponentType.push_back(jint(a.get("componentType"), 0));

    if (auto* files = root.get("files"); files && files->t == JV::Arr) {
        for (auto& f : files->a) {
            Gltf21File gf;
            if (auto* u = f.get("uri"); u && u->t == JV::Str) gf.uri = u->s;
            gf.bufferView = jint(f.get("bufferView"), -1);
            if (auto* mt = f.get("mimeType"); mt && mt->t == JV::Str) gf.mimeType = mt->s;
            if (auto* al = f.get("aliases"); al && al->t == JV::Arr)
                for (auto& a : al->a)
                    if (auto* s = a.get("alias"); s && s->t == JV::Str)
                        gf.aliases.emplace_back(s->s, jint(a.get("file"), -1));
            m.files.push_back(std::move(gf));
        }
    }
    if (auto* eas = root.get("externalAssets"); eas && eas->t == JV::Arr)
        for (auto& ea : eas->a) m.externalAssetFile.push_back(jint(ea.get("file"), -1));

    if (auto* shapes = root.get("shapes"); shapes && shapes->t == JV::Arr) {
        for (auto& sh : shapes->a) {
            Gltf21Shape s;
            if (auto* n = sh.get("name"); n && n->t == JV::Str) s.name = n->s;
            if (auto* t = sh.get("type"); t && t->t == JV::Str) s.type = t->s;
            const JV* sub = s.type.empty() ? nullptr : sh.get(s.type.c_str());
            if (s.type == "box") jfloats(sub ? sub->get("size") : nullptr, s.size, 3);
            else if (s.type == "sphere") s.radius = jflt(sub ? sub->get("radius") : nullptr, 0.5f);
            else if (s.type == "capsule" || s.type == "cylinder") {
                s.height = jflt(sub ? sub->get("height") : nullptr, s.type == "capsule" ? 1.0f : 2.0f);
                s.radiusTop = jflt(sub ? sub->get("radiusTop") : nullptr, 0.5f);
                s.radiusBottom = jflt(sub ? sub->get("radiusBottom") : nullptr, 0.5f);
            } else if (s.type == "plane") {
                s.sizeX = jflt(sub ? sub->get("sizeX") : nullptr, 0.0f);
                s.sizeZ = jflt(sub ? sub->get("sizeZ") : nullptr, 0.0f);
            } else if (s.type == "mesh" || s.type == "convexMesh") s.mesh = jint(sub ? sub->get("mesh") : nullptr, -1);
            m.shapes.push_back(std::move(s));
        }
    }

    if (auto* nodes = root.get("nodes"); nodes && nodes->t == JV::Arr) {
        for (size_t ni = 0; ni < nodes->a.size(); ni++) {
            auto& n = nodes->a[ni];
            int ea = jint(n.get("externalAsset"), -1);
            m.nodeExternalAsset.push_back(ea);
            if (ea >= 0 && n.get("mesh") && m.error.empty())
                m.error = "node " + std::to_string(ni) + ": a node must not define both externalAsset and mesh";
            Gltf21BoundingVolume bv;
            const JV* b = n.get("boundingVolume");
            if (b && b->t == JV::Obj) {
                bv.shape = jint(b->get("shape"), -1);
                jfloats(b->get("translation"), bv.translation, 3);
                jfloats(b->get("rotation"), bv.rotation, 4);
                jfloats(b->get("scale"), bv.scale, 3);
            }
            m.nodeHasBoundingVolume.push_back(b && b->t == JV::Obj ? 1 : 0);
            m.nodeBoundingVolume.push_back(bv);
        }
    }

    if (auto* uids = root.get("uniqueIds"); uids && uids->t == JV::Obj) {
        for (auto& kv : uids->o) {
            const std::string& key = kv.first;
            std::string ptr;
            if (auto* p = kv.second.get("pointer"); p && p->t == JV::Str) ptr = p->s;
            if (m.error.empty()) {
                if (key.empty()) m.error = "unique ID must not be an empty string";
                else if (uidHasForbidden(key)) m.error = "unique ID \"" + key + "\" contains a forbidden character";
                else if (ptr.empty()) m.error = "unique ID \"" + key + "\": pointer is missing or empty and does not resolve";
                else if (ptr == "/uniqueIds" || ptr.rfind("/uniqueIds/", 0) == 0)
                    m.error = "unique ID \"" + key + "\": pointer into uniqueIds does not resolve to an element of the asset";
                else if (!resolvePointer(root, ptr))
                    m.error = "unique ID \"" + key + "\": pointer \"" + ptr + "\" does not resolve to an element of the asset";
            }
            m.uniqueIds.emplace_back(key, ptr);
        }
    }
    return true;
}

bool gltf21PointerResolves(const char* json, size_t size, const std::string& pointer) {
    JV root;
    JP jp{json, json + size};
    return jp.val(root) && resolvePointer(root, pointer);
}
