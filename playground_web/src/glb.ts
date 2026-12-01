/**
 * Pure (WebGPU-free) glTF/GLB helpers: GLBv2/GLBv3 container parsing, buffer
 * resolution, accessor decoding (incl. quantized -> float), glTF 2.1 gating,
 * node visibility. Kept separate from gltf-loader.ts so it can run under node.
 */

export interface GLBChunk {
  type: number;
  encoding: number;
  data: Uint8Array;
}

export interface GLBContainer {
  version: number;
  chunks: GLBChunk[];
  /** Parsed main JSON (first JSON chunk). */
  json: Record<string, any>;
}

export const CHUNK_JSON = 0x4E4F534A;
export const CHUNK_BIN = 0x004E4942;

// --------------------------------------------------------------------------
// Version gating
// --------------------------------------------------------------------------

/** Parse "major.minor" into numeric parts; invalid -> [2, 0]. */
export function parseVersion(v: unknown): [number, number] {
  if (typeof v !== 'string') return [2, 0];
  const m = /^(\d+)\.(\d+)/.exec(v);
  if (!m) return [2, 0];
  return [parseInt(m[1], 10), parseInt(m[2], 10)];
}

/** True when asset.minVersion >= 2.1 (numeric compare: "2.10" > "2.1"). */
export function minVersionAtLeast21(gltf: Record<string, any>): boolean {
  const [maj, min] = parseVersion(gltf.asset?.minVersion);
  return maj > 2 || (maj === 2 && min >= 1);
}

// --------------------------------------------------------------------------
// GLB container
// --------------------------------------------------------------------------

export function parseGLBContainer(buffer: ArrayBuffer): GLBContainer {
  const view = new DataView(buffer);
  if (buffer.byteLength < 12) throw new Error('Not a GLB file');
  if (view.getUint32(0, true) !== 0x46546C67) throw new Error('Not a GLB file');
  const version = view.getUint32(4, true);
  if (version !== 2 && version !== 3) throw new Error(`Unsupported GLB version: ${version}`);

  const chunks: GLBChunk[] = [];
  const u8 = new Uint8Array(buffer);

  if (version === 2) {
    let off = 12;
    while (off + 8 <= buffer.byteLength) {
      const len = view.getUint32(off, true);
      const type = view.getUint32(off + 4, true);
      if (off + 8 + len > buffer.byteLength) throw new Error('GLB chunk exceeds file length');
      chunks.push({ type, encoding: 0, data: u8.subarray(off + 8, off + 8 + len) });
      off += 8 + len;
    }
  } else {
    // GLBv3: u64 total length at 8; chunks: u32 type, u32 encoding, u64 length; 8-byte aligned.
    if (buffer.byteLength < 16) throw new Error('Truncated GLBv3 header');
    const total = view.getBigUint64(8, true);
    if (total >> 63n) throw new Error('GLBv3 length has MSB set');
    let off = 16;
    while (off + 16 <= buffer.byteLength) {
      const type = view.getUint32(off, true);
      const encoding = view.getUint32(off + 4, true);
      const lenBig = view.getBigUint64(off + 8, true);
      if (lenBig >> 63n) throw new Error('GLBv3 chunkLength has MSB set');
      if (lenBig > BigInt(buffer.byteLength - off - 16)) throw new Error('GLB chunk exceeds file length');
      const len = Number(lenBig);
      chunks.push({ type, encoding, data: u8.subarray(off + 16, off + 16 + len) });
      off = (off + 16 + len + 7) & ~7;
    }
  }

  const mainIdx = chunks.findIndex((c) => c.type === CHUNK_JSON);
  if (mainIdx < 0) throw new Error('GLB has no JSON chunk');
  if (version === 2 && mainIdx !== 0) throw new Error('Expected JSON chunk');
  if (chunks[mainIdx].encoding !== 0) {
    throw new Error(`Main JSON chunk has unknown chunkEncoding 0x${chunks[mainIdx].encoding.toString(16)}`);
  }
  const json = JSON.parse(new TextDecoder().decode(chunks[mainIdx].data));
  return { version, chunks, json };
}

/**
 * Resolve each glTF buffer to its bytes (undefined when unavailable, e.g. external uri).
 * Honors buffer.chunk (glTF 2.1) and the implicit-BIN rule for buffer 0.
 * Chunks with unknown encoding throw only when a buffer actually uses them.
 */
export function resolveBuffers(c: GLBContainer): Array<Uint8Array | undefined> {
  const bufs = (c.json.buffers ?? []) as Array<{ uri?: string; chunk?: number; byteLength?: number }>;
  return bufs.map((b, i) => {
    if (b.chunk !== undefined) {
      const ch = c.chunks[b.chunk];
      if (!ch) throw new Error(`buffer ${i} references missing GLB chunk ${b.chunk}`);
      if (ch.encoding !== 0) throw new Error(`buffer ${i} uses chunk ${b.chunk} with unknown chunkEncoding 0x${ch.encoding.toString(16)}`);
      return ch.data;
    }
    if (b.uri !== undefined) return decodeDataUri(b.uri);
    if (i === 0) {
      const ch = c.chunks[1];
      if (ch && ch.type === CHUNK_BIN) {
        if (ch.encoding !== 0) throw new Error(`buffer 0 uses BIN chunk with unknown chunkEncoding 0x${ch.encoding.toString(16)}`);
        return ch.data;
      }
    }
    return undefined;
  });
}

function decodeDataUri(uri: string): Uint8Array | undefined {
  const m = /^data:[^,]*;base64,(.*)$/s.exec(uri);
  if (!m) return undefined;
  const s = atob(m[1]);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

// --------------------------------------------------------------------------
// Accessors
// --------------------------------------------------------------------------

export const COMPONENT_SIZES: Record<number, number> = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
export const TYPE_COUNTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

export interface GltfCtx {
  json: Record<string, any>;
  buffers: Array<Uint8Array | undefined>;
}

/** Bytes of a bufferView (a view, not a copy). */
export function bufferViewBytes(ctx: GltfCtx, bvIdx: number): Uint8Array {
  const bv = ctx.json.bufferViews?.[bvIdx];
  if (!bv) throw new Error(`Invalid bufferView ${bvIdx}`);
  const buf = ctx.buffers[bv.buffer];
  if (!buf) throw new Error(`bufferView ${bvIdx}: buffer ${bv.buffer} has no available data`);
  const off = bv.byteOffset ?? 0;
  return buf.subarray(off, off + bv.byteLength);
}

function readComponent(dv: DataView, off: number, ct: number, normalized: boolean): number {
  switch (ct) {
    case 5126: return dv.getFloat32(off, true);
    case 5120: { const v = dv.getInt8(off); return normalized ? Math.max(v / 127, -1) : v; }
    case 5121: { const v = dv.getUint8(off); return normalized ? v / 255 : v; }
    case 5122: { const v = dv.getInt16(off, true); return normalized ? Math.max(v / 32767, -1) : v; }
    case 5123: { const v = dv.getUint16(off, true); return normalized ? v / 65535 : v; }
    case 5125: return dv.getUint32(off, true);
    default: throw new Error(`Unsupported componentType ${ct}`);
  }
}

/**
 * Decode an accessor to a tightly packed Float32Array (count * components).
 * Handles byteStride and quantized int types (normalized per glTF formulas,
 * or converted by value when not normalized). Accessors without bufferView -> zeros.
 */
export function readAccessorFloat(ctx: GltfCtx, accIdx: number): Float32Array {
  const acc = ctx.json.accessors?.[accIdx];
  if (!acc) throw new Error(`Invalid accessor ${accIdx}`);
  const nc = TYPE_COUNTS[acc.type] ?? 1;
  const out = new Float32Array(acc.count * nc);
  if (acc.bufferView === undefined) return out;
  const bytes = bufferViewBytes(ctx, acc.bufferView);
  const csz = COMPONENT_SIZES[acc.componentType] ?? 4;
  const stride = ctx.json.bufferViews[acc.bufferView].byteStride || nc * csz;
  const base = acc.byteOffset ?? 0;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const norm = !!acc.normalized;
  for (let i = 0; i < acc.count; i++) {
    for (let c = 0; c < nc; c++) {
      out[i * nc + c] = readComponent(dv, base + i * stride + c * csz, acc.componentType, norm);
    }
  }
  return out;
}

/** Decode an index accessor to Uint32Array. */
export function readIndices(ctx: GltfCtx, accIdx: number): Uint32Array {
  const acc = ctx.json.accessors[accIdx];
  const out = new Uint32Array(acc.count);
  if (acc.bufferView === undefined) return out;
  const bytes = bufferViewBytes(ctx, acc.bufferView);
  const csz = COMPONENT_SIZES[acc.componentType] ?? 4;
  const stride = ctx.json.bufferViews[acc.bufferView].byteStride || csz;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < acc.count; i++) {
    out[i] = readComponent(dv, (acc.byteOffset ?? 0) + i * stride, acc.componentType, false);
  }
  return out;
}

// --------------------------------------------------------------------------
// Gated glTF 2.1 properties
// --------------------------------------------------------------------------

/** Own visibility of a node: core `visible` (gated on minVersion>=2.1) and KHR_node_visibility. */
export function nodeOwnVisible(gltf: Record<string, any>, node: Record<string, any>): boolean {
  if (minVersionAtLeast21(gltf) && node.visible === false) return false;
  const ext = node.extensions?.KHR_node_visibility;
  if (ext && ext.visible === false) return false;
  return true;
}

/** Effective visibility per node index: own && all ancestors. */
export function computeEffectiveVisibility(gltf: Record<string, any>): boolean[] {
  const nodes = (gltf.nodes ?? []) as Array<Record<string, any>>;
  const vis = new Array<boolean>(nodes.length).fill(true);
  const walk = (i: number, parentVisible: boolean, depth: number) => {
    if (depth > nodes.length) return; // cycle guard
    const v = parentVisible && nodeOwnVisible(gltf, nodes[i]);
    vis[i] = v;
    for (const ci of (nodes[i].children ?? []) as number[]) if (nodes[ci]) walk(ci, v, depth + 1);
  };
  const sceneIdx = gltf.scene ?? 0;
  for (const r of (gltf.scenes?.[sceneIdx]?.nodes ?? []) as number[]) if (nodes[r]) walk(r, true, 0);
  return vis;
}

/**
 * Per-light-index visibility for KHR_lights_punctual: a light is suppressed when it is
 * referenced by at least one node and every referencing node is effectively invisible.
 * Lights referenced by no node are kept (existing behaviour: lights are global here).
 */
export function computeLightVisibility(gltf: Record<string, any>, nodeVisible: boolean[]): boolean[] {
  const count = (gltf.extensions?.KHR_lights_punctual?.lights ?? []).length as number;
  const referenced = new Array<boolean>(count).fill(false);
  const anyVisible = new Array<boolean>(count).fill(false);
  ((gltf.nodes ?? []) as Array<Record<string, any>>).forEach((n, ni) => {
    const li = n.extensions?.KHR_lights_punctual?.light;
    if (typeof li !== 'number' || li < 0 || li >= count) return;
    referenced[li] = true;
    if (nodeVisible[ni] !== false) anyVisible[li] = true;
  });
  return referenced.map((r, i) => !r || anyVisible[i]);
}

/** Emissive strength: KHR_materials_emissive_strength, or core `emissiveStrength` when gated in. */
export function materialEmissiveStrength(gltf: Record<string, any>, mat: Record<string, any>): number {
  const ext = mat.extensions?.KHR_materials_emissive_strength;
  if (ext && typeof ext.emissiveStrength === 'number') return ext.emissiveStrength;
  if (minVersionAtLeast21(gltf) && typeof mat.emissiveStrength === 'number') return mat.emissiveStrength;
  return 1.0;
}

/** Resolve a texture's image index: core source, EXT_texture_webp, or any extension `source`. */
export function textureSource(tex: Record<string, any> | undefined): number | undefined {
  if (!tex) return undefined;
  const webp = tex.extensions?.EXT_texture_webp?.source;
  if (typeof webp === 'number') return webp;
  if (typeof tex.source === 'number') return tex.source;
  for (const e of Object.values(tex.extensions ?? {}) as any[]) {
    if (e && typeof e.source === 'number') return e.source;
  }
  return undefined;
}

/**
 * Choose which TEXCOORD_n feeds the single UV slot of the vertex layout:
 * preferred set (from the material's baseColor texCoord) if present, else
 * TEXCOORD_0, else the lowest-numbered set present (gaps allowed in 2.1).
 */
export function pickUVAttribute(attrs: Record<string, number>, preferredSet = 0): string | undefined {
  if (attrs[`TEXCOORD_${preferredSet}`] !== undefined) return `TEXCOORD_${preferredSet}`;
  if (attrs.TEXCOORD_0 !== undefined) return 'TEXCOORD_0';
  const sets = Object.keys(attrs)
    .map((k) => /^TEXCOORD_(\d+)$/.exec(k))
    .filter((m): m is RegExpExecArray => !!m)
    .map((m) => parseInt(m[1], 10))
    .sort((a, b) => a - b);
  return sets.length ? `TEXCOORD_${sets[0]}` : undefined;
}
