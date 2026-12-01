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
        out.error = "GLBv3 main JSON chunk has unknown chunkEncoding";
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
                    case 'u': if (e - p < 5) return false; out += '?'; p += 4; break;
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
    return true;
}
