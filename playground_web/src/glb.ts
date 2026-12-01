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
  /** Index (into `chunks`) of the main JSON chunk (first JSON chunk). */
  mainJsonIndex: number;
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
    throw new Error(`Main JSON chunk has unknown chunk encoding 0x${chunks[mainIdx].encoding.toString(16)}; refusing file`);
  }
  const json = JSON.parse(new TextDecoder().decode(chunks[mainIdx].data));
  return { version, chunks, json, mainJsonIndex: mainIdx };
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
      if (ch.encoding !== 0) throw new Error(`buffer ${i} uses chunk ${b.chunk} with unknown chunk encoding 0x${ch.encoding.toString(16)}`);
      return ch.data;
    }
    if (b.uri !== undefined) return decodeDataUri(b.uri);
    if (i === 0) {
      const ch = c.chunks[1];
      if (ch && ch.type === CHUNK_BIN) {
        if (ch.encoding !== 0) throw new Error(`buffer 0 uses BIN chunk with unknown chunk encoding 0x${ch.encoding.toString(16)}`);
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

export const COMPONENT_SIZES: Record<number, number> = {
  5120: 1, 5121: 1, 5122: 2, 5123: 2, 5124: 4, 5125: 4, 5126: 4,
  5130: 8, 5131: 2, 5134: 8, 5135: 8, // glTF 2.1: float64, float16, int64, uint64
};

/** IEEE-754 binary16 -> number. */
export function halfToFloat(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
}

const warned64 = new Set<number>();
function warn64(ct: number): void {
  if (warned64.has(ct)) return;
  warned64.add(ct);
  console.warn(`accessor componentType ${ct} (${ct === 5134 ? 'int64' : 'uint64'}) decoded to float32: precision above 2^24 is lost`);
}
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
    case 5124: return dv.getInt32(off, true);
    case 5125: return dv.getUint32(off, true);
    case 5130: return dv.getFloat64(off, true);
    case 5131: return halfToFloat(dv.getUint16(off, true));
    case 5134: warn64(ct); return Number(dv.getBigInt64(off, true));
    case 5135: warn64(ct); return Number(dv.getBigUint64(off, true));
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

// --------------------------------------------------------------------------
// glTF 2.1: validation (uniqueIds, external assets, shapes, bounding volumes)
// --------------------------------------------------------------------------

const UID_FORBIDDEN = /["#*,.:|?@<>{}\[\]/\\%\u0000-\u001f\u007f-\u009f]/;
const isObj = (v: unknown): v is Record<string, any> => typeof v === 'object' && v !== null && !Array.isArray(v);
const isIndex = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0;
const arr = (v: unknown): any[] => (Array.isArray(v) ? v : []);
const GLTF_MIME = ['model/gltf+json', 'model/gltf-binary'];

/** Resolve an RFC 6901 JSON pointer; { found:false } when it does not resolve. */
export function resolveJsonPointer(root: any, pointer: string): { found: boolean; value?: any } {
  if (pointer === '') return { found: true, value: root };
  if (!pointer.startsWith('/')) return { found: false };
  let cur = root;
  for (const raw of pointer.slice(1).split('/')) {
    if (/~(?![01])/.test(raw)) return { found: false };
    const key = raw.replace(/~1/g, '/').replace(/~0/g, '~');
    if (Array.isArray(cur)) {
      if (!/^(0|[1-9][0-9]*)$/.test(key) || Number(key) >= cur.length) return { found: false };
      cur = cur[Number(key)];
    } else if (isObj(cur) && Object.prototype.hasOwnProperty.call(cur, key)) {
      cur = cur[key];
    } else {
      return { found: false };
    }
  }
  return { found: true, value: cur };
}

/** Structural errors that make an asset unloadable. Returns messages (empty when fine). */
export function validateAsset21(json: Record<string, any>): string[] {
  const errs: string[] = [];
  if (json.uniqueIds !== undefined) {
    if (!isObj(json.uniqueIds)) errs.push('uniqueIds must be an object');
    else {
      for (const [key, entry] of Object.entries(json.uniqueIds)) {
        if (key === '') errs.push('Unique IDs must not be empty strings');
        else if (UID_FORBIDDEN.test(key)) errs.push(`Unique ID ${JSON.stringify(key)} contains a forbidden character`);
        if (!isObj(entry) || typeof (entry as any).pointer !== 'string') {
          errs.push(`Unique ID ${JSON.stringify(key)} must be an object with a string pointer`);
          continue;
        }
        const p: string = (entry as any).pointer;
        if (p === '') errs.push(`Unique ID ${JSON.stringify(key)} pointer must not be an empty string (does not resolve to an element)`);
        else if (p === '/uniqueIds' || p.startsWith('/uniqueIds/')) errs.push(`Unique ID ${JSON.stringify(key)} pointer must not point into uniqueIds (does not resolve to an element)`);
        else if (!resolveJsonPointer(json, p).found) errs.push(`Unique ID ${JSON.stringify(key)} pointer ${JSON.stringify(p)} does not resolve to an element of the asset`);
      }
    }
  }
  const files = arr(json.files);
  files.forEach((f, i) => {
    if (!isObj(f)) { errs.push(`files[${i}] must be an object`); return; }
    if (typeof f.mimeType !== 'string' || f.mimeType === '') errs.push(`files[${i}].mimeType is required`);
    if ((f.uri !== undefined) === (f.bufferView !== undefined)) errs.push(`files[${i}] must define exactly one of uri or bufferView`);
    if (f.bufferView !== undefined && !(isIndex(f.bufferView) && f.bufferView < arr(json.bufferViews).length)) errs.push(`files[${i}].bufferView does not reference an existing bufferView`);
    arr(f.aliases).forEach((a, ai) => {
      if (!isObj(a) || typeof a.alias !== 'string' || !isIndex(a.file) || a.file >= files.length) errs.push(`files[${i}].aliases[${ai}] needs a string alias and a valid file index`);
    });
  });
  const eas = arr(json.externalAssets);
  eas.forEach((ea, i) => {
    if (!isObj(ea) || !isIndex(ea.file) || ea.file >= files.length) { errs.push(`externalAssets[${i}].file must reference an existing file`); return; }
    if (!GLTF_MIME.includes(files[ea.file]?.mimeType)) errs.push(`externalAssets[${i}] file must have mimeType model/gltf+json or model/gltf-binary`);
  });
  const shapes = arr(json.shapes);
  arr(json.nodes).forEach((n, i) => {
    if (!isObj(n)) return;
    if (n.externalAsset !== undefined) {
      if (!(isIndex(n.externalAsset) && n.externalAsset < eas.length)) errs.push(`nodes[${i}].externalAsset does not reference an existing externalAssets entry`);
      if (n.mesh !== undefined) errs.push(`nodes[${i}]: a node must not define both externalAsset and mesh`);
    }
    if (n.boundingVolume !== undefined) {
      const bv = n.boundingVolume;
      if (!isObj(bv) || !isIndex(bv.shape) || bv.shape >= shapes.length) errs.push(`nodes[${i}].boundingVolume.shape must reference an existing shape`);
      else if (shapes[bv.shape]?.type !== 'box' && shapes[bv.shape]?.type !== 'sphere') errs.push(`nodes[${i}].boundingVolume.shape must be of type box or sphere`);
    }
  });
  return errs;
}

// --------------------------------------------------------------------------
// Small column-major mat4 helpers (Float64, dependency-free)
// --------------------------------------------------------------------------

export type Mat4 = Float64Array;
export function mat4Identity(): Mat4 { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; }
export function mat4Mul(a: ArrayLike<number>, b: ArrayLike<number>): Mat4 {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
export function mat4FromTRS(t: number[] = [0, 0, 0], q: number[] = [0, 0, 0, 1], s: number[] = [1, 1, 1]): Mat4 {
  const [x, y, z, w] = q;
  const m = new Float64Array(16);
  m[0] = (1 - 2 * (y * y + z * z)) * s[0]; m[1] = 2 * (x * y + z * w) * s[0]; m[2] = 2 * (x * z - y * w) * s[0];
  m[4] = 2 * (x * y - z * w) * s[1]; m[5] = (1 - 2 * (x * x + z * z)) * s[1]; m[6] = 2 * (y * z + x * w) * s[1];
  m[8] = 2 * (x * z + y * w) * s[2]; m[9] = 2 * (y * z - x * w) * s[2]; m[10] = (1 - 2 * (x * x + y * y)) * s[2];
  m[12] = t[0]; m[13] = t[1]; m[14] = t[2]; m[15] = 1;
  return m;
}
export function nodeLocalMatrix(node: Record<string, any>): Mat4 {
  if (Array.isArray(node.matrix)) return Float64Array.from(node.matrix);
  return mat4FromTRS(node.translation, node.rotation, node.scale);
}

// --------------------------------------------------------------------------
// Asset loading: external files, aliases, external assets, cycle detection
// --------------------------------------------------------------------------

export interface ResolvedFile {
  bytes: Uint8Array;
  /** Base URL for relative URIs inside this file. */
  base?: string;
  /** Identity for cycle detection / caching. */
  key: string;
}
export type AliasMap = Map<string, () => Promise<ResolvedFile | undefined>>;

export interface LoadOptions {
  base?: string;
  /** Fetch absolute URL bytes (undefined when missing). Without it, external URIs are unavailable. */
  readUri?: (url: string) => Promise<Uint8Array | undefined>;
  aliases?: AliasMap;
  key?: string;
  _stack?: string[];
  _cache?: Map<string, LoadedAsset>;
}

export interface LoadedAsset {
  id: number;
  key: string;
  json: Record<string, any>;
  container?: GLBContainer;
  ctx: GltfCtx;
  base?: string;
  /** Loaded asset per `externalAssets` index (only those referenced by nodes). */
  externals: Array<LoadedAsset | undefined>;
  /** uid -> pointer + resolved JSON element. */
  uniqueIds: Map<string, { pointer: string; object: any }>;
  fetchUri(uri: string): Promise<ResolvedFile | undefined>;
}

let nextAssetId = 0;
const MAX_EXTERNAL_DEPTH = 32;

function fnv(bytes: Uint8Array): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) { h ^= bytes[i]; h = Math.imul(h, 0x01000193) >>> 0; }
  return `${bytes.length}:${h.toString(16)}`;
}

function resolveUrl(uri: string, base?: string): string | undefined {
  try { return base ? new URL(uri, base).href : new URL(uri).href; } catch { return undefined; }
}

function toArrayBuffer(b: Uint8Array): ArrayBuffer {
  return b.byteOffset === 0 && b.byteLength === b.buffer.byteLength ? (b.buffer as ArrayBuffer) : (b.slice().buffer as ArrayBuffer);
}

/**
 * Load a glTF/GLB asset (bytes) and, recursively, the external assets nodes reference.
 * Buffers with external URIs are fetched through opts.readUri; aliases apply to this asset only.
 */
export async function loadAsset(data: ArrayBuffer | Uint8Array, opts: LoadOptions = {}): Promise<LoadedAsset> {
  const bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  let container: GLBContainer | undefined;
  let json: Record<string, any>;
  if (bytes.length >= 4 && bytes[0] === 0x67 && bytes[1] === 0x6c && bytes[2] === 0x54 && bytes[3] === 0x46) {
    container = parseGLBContainer(toArrayBuffer(bytes));
    json = container.json;
  } else {
    try { json = JSON.parse(new TextDecoder().decode(bytes)); } catch (e) { throw new Error(`Invalid glTF JSON: ${(e as Error).message}`); }
  }
  if (!isObj(json)) throw new Error('Invalid glTF: root must be an object');
  const errs = validateAsset21(json);
  if (errs.length) throw new Error(`Invalid glTF 2.1 asset: ${errs.join('; ')}`);

  const key = opts.key ?? `embedded:${fnv(bytes)}`;
  const stack = opts._stack ?? [];
  if (stack.includes(key)) throw new Error(`External asset cycle detected: ${[...stack, key].join(' -> ')}`);
  if (stack.length >= MAX_EXTERNAL_DEPTH) throw new Error('External asset nesting too deep (possible cycle)');
  const cache = opts._cache ?? new Map<string, LoadedAsset>();
  const newStack = [...stack, key];

  const fetchUri = async (uri: string): Promise<ResolvedFile | undefined> => {
    if (uri.startsWith('data:')) {
      const b = decodeDataUri(uri);
      return b ? { bytes: b, base: opts.base, key: `embedded:${fnv(b)}` } : undefined;
    }
    const al = opts.aliases?.get(uri);
    if (al) return al();
    const url = resolveUrl(uri, opts.base);
    if (!url || !opts.readUri) return undefined;
    const b = await opts.readUri(url);
    return b ? { bytes: b, base: url, key: url } : undefined;
  };

  const buffers = await resolveBuffersAsync(json, container, async (uri) => (await fetchUri(uri))?.bytes);
  const asset: LoadedAsset = {
    id: nextAssetId++, key, json, container,
    ctx: { json, buffers }, base: opts.base, externals: [], uniqueIds: new Map(), fetchUri,
  };

  for (const [uid, entry] of Object.entries(json.uniqueIds ?? {}) as Array<[string, any]>) {
    asset.uniqueIds.set(uid, { pointer: entry.pointer, object: resolveJsonPointer(json, entry.pointer).value });
  }

  // External assets referenced by nodes
  const used = new Set<number>();
  for (const n of arr(json.nodes)) if (isIndex(n?.externalAsset)) used.add(n.externalAsset);
  for (const ei of used) {
    const ea = json.externalAssets[ei];
    const file = json.files[ea.file];
    const resolved = await loadFileEntity(asset, ea.file);
    if (!resolved) throw new Error(`External asset ${ei}: file ${ea.file} (${file.uri ?? 'bufferView ' + file.bufferView}) could not be loaded`);
    if (newStack.includes(resolved.key)) throw new Error(`External asset cycle detected: ${[...newStack, resolved.key].join(' -> ')}`);
    const aliases: AliasMap = new Map();
    for (const a of arr(file.aliases)) aliases.set(a.alias, () => loadFileEntity(asset, a.file));
    const cacheKey = aliases.size === 0 ? resolved.key : undefined;
    let child = cacheKey ? cache.get(cacheKey) : undefined;
    if (!child) {
      child = await loadAsset(resolved.bytes, {
        base: resolved.base, readUri: opts.readUri, aliases, key: resolved.key, _stack: newStack, _cache: cache,
      });
      if (cacheKey) cache.set(cacheKey, child);
    }
    asset.externals[ei] = child;
  }
  return asset;
}

async function loadFileEntity(asset: LoadedAsset, fileIdx: number): Promise<ResolvedFile | undefined> {
  const f = asset.json.files[fileIdx];
  if (f.bufferView !== undefined) {
    const b = bufferViewBytes(asset.ctx, f.bufferView);
    return { bytes: b, base: asset.base, key: `embedded:${fnv(b)}` };
  }
  return asset.fetchUri(f.uri);
}

/** Async buffer resolution: chunks, data URIs, external URIs (via fetchBytes), implicit BIN. */
export async function resolveBuffersAsync(
  json: Record<string, any>,
  container: GLBContainer | undefined,
  fetchBytes: (uri: string) => Promise<Uint8Array | undefined>,
): Promise<Array<Uint8Array | undefined>> {
  const bufs = arr(json.buffers) as Array<{ uri?: string; chunk?: number }>;
  const out: Array<Uint8Array | undefined> = [];
  for (let i = 0; i < bufs.length; i++) {
    const b = bufs[i];
    if (b.chunk !== undefined) {
      if (!container) throw new Error(`buffer ${i} references chunk ${b.chunk} but the file is not a GLB`);
      const ch = container.chunks[b.chunk];
      if (!ch) throw new Error(`buffer ${i} references missing GLB chunk ${b.chunk}`);
      if (ch.encoding !== 0) throw new Error(`buffer ${i} uses chunk ${b.chunk} with unknown chunk encoding 0x${ch.encoding.toString(16)}`);
      out.push(ch.data);
    } else if (b.uri !== undefined) {
      const data = await fetchBytes(b.uri);
      if (!data) console.warn(`buffer ${i}: uri ${b.uri.slice(0, 64)} could not be loaded`);
      out.push(data);
    } else if (i === 0 && container) {
      const ch = container.chunks[1];
      if (ch && ch.type === CHUNK_BIN) {
        if (ch.encoding !== 0) throw new Error(`buffer 0 uses BIN chunk with unknown chunk encoding 0x${ch.encoding.toString(16)}`);
        out.push(ch.data);
      } else out.push(undefined);
    } else out.push(undefined);
  }
  return out;
}

/** Bytes of image `imageIndex` (bufferView, data URI, alias or relative URI). */
export async function readImageBytes(asset: LoadedAsset, imageIndex: number): Promise<{ bytes: Uint8Array; mimeType?: string } | undefined> {
  const img = asset.json.images?.[imageIndex];
  if (!img) return undefined;
  if (img.bufferView !== undefined) return { bytes: bufferViewBytes(asset.ctx, img.bufferView).slice(), mimeType: img.mimeType };
  if (typeof img.uri === 'string') {
    const f = await asset.fetchUri(img.uri);
    return f ? { bytes: f.bytes, mimeType: img.mimeType } : undefined;
  }
  return undefined;
}

// --------------------------------------------------------------------------
// Scene instantiation (external assets expand into nested default-scene roots)
// --------------------------------------------------------------------------

export interface InstNode {
  asset: LoadedAsset;
  index: number;
  node: Record<string, any>;
  parent: InstNode | null;
  children: InstNode[];
  world: Mat4;
  /** Effective visibility: own AND all ancestors (across external asset boundaries). */
  visible: boolean;
  /** Number of external-asset boundaries above this node (0 = top-level asset). */
  nestLevel: number;
}

function defaultSceneRoots(asset: LoadedAsset, nested: boolean): number[] {
  const j = asset.json;
  const scenes = arr(j.scenes);
  if (nested) {
    // strictly the default scene; no scenes / no default scene => nothing to attach
    if (!isIndex(j.scene) || !isObj(scenes[j.scene])) return [];
    return arr(scenes[j.scene].nodes);
  }
  return arr(scenes[j.scene ?? 0]?.nodes);
}

/** Build the instantiated node tree of the top-level asset's default scene. */
export function instantiateScene(root: LoadedAsset): InstNode[] {
  const roots: InstNode[] = [];
  const build = (asset: LoadedAsset, idx: number, parent: InstNode | null, nest: number, depth: number, out: InstNode[]) => {
    const nodes = arr(asset.json.nodes);
    const node = nodes[idx];
    if (!node || depth > nodes.length) return;
    const local = nodeLocalMatrix(node);
    const inst: InstNode = {
      asset, index: idx, node, parent, children: [],
      world: parent ? mat4Mul(parent.world, local) : local,
      visible: (parent ? parent.visible : true) && nodeOwnVisible(asset.json, node),
      nestLevel: nest,
    };
    out.push(inst);
    for (const ci of arr(node.children)) build(asset, ci, inst, nest, depth + 1, inst.children);
    if (isIndex(node.externalAsset)) {
      const child = asset.externals[node.externalAsset];
      if (child) for (const ri of defaultSceneRoots(child, true)) build(child, ri, inst, nest + 1, 0, inst.children);
    }
  };
  for (const ri of defaultSceneRoots(root, false)) build(root, ri, null, 0, 0, roots);
  return roots;
}

/** Depth-first visit of an instantiated tree. */
export function walkInstances(roots: InstNode[], cb: (n: InstNode) => void): void {
  const rec = (n: InstNode) => { cb(n); n.children.forEach(rec); };
  roots.forEach(rec);
}

/** Every unique loaded asset reachable from `root` (root first). */
export function collectAssets(root: LoadedAsset): LoadedAsset[] {
  const seen = new Set<LoadedAsset>();
  const out: LoadedAsset[] = [];
  const rec = (a: LoadedAsset) => { if (seen.has(a)) return; seen.add(a); out.push(a); a.externals.forEach((e) => e && rec(e)); };
  rec(root);
  return out;
}

// --------------------------------------------------------------------------
// Bounding volumes
// --------------------------------------------------------------------------

export interface BoundingVolumeInstance {
  nodeName: string;
  assetId: number;
  shapeIndex: number;
  type: 'box' | 'sphere';
  /** Shape-local half extents for box (size/2) or [r,r,r] for sphere. */
  halfExtents: [number, number, number];
  /** Shape-local -> world: node world * bounding volume TRS. */
  matrix: Mat4;
  /** Conservative world-space AABB. */
  aabbMin: [number, number, number];
  aabbMax: [number, number, number];
  visible: boolean;
}

/** Conservative world AABB of a box/sphere shape under an arbitrary affine matrix (skew/non-uniform scale safe). */
export function shapeWorldAABB(type: 'box' | 'sphere', half: [number, number, number], m: ArrayLike<number>): { min: [number, number, number]; max: [number, number, number] } {
  const min: [number, number, number] = [0, 0, 0];
  const max: [number, number, number] = [0, 0, 0];
  for (let r = 0; r < 3; r++) {
    let e: number;
    if (type === 'box') {
      e = Math.abs(m[0 * 4 + r]) * half[0] + Math.abs(m[1 * 4 + r]) * half[1] + Math.abs(m[2 * 4 + r]) * half[2];
    } else {
      // ellipsoid image of a sphere: exact AABB half extent = rad * |row_r|
      e = half[0] * Math.hypot(m[0 * 4 + r], m[1 * 4 + r], m[2 * 4 + r]);
    }
    min[r] = m[12 + r] - e;
    max[r] = m[12 + r] + e;
  }
  return { min, max };
}

export function collectBoundingVolumes(roots: InstNode[]): BoundingVolumeInstance[] {
  const out: BoundingVolumeInstance[] = [];
  walkInstances(roots, (n) => {
    const bv = n.node.boundingVolume;
    if (!bv) return;
    const shape = n.asset.json.shapes?.[bv.shape];
    if (!shape || (shape.type !== 'box' && shape.type !== 'sphere')) return;
    const matrix = mat4Mul(n.world, mat4FromTRS(bv.translation, bv.rotation, bv.scale));
    let half: [number, number, number];
    if (shape.type === 'box') {
      const s = shape.box?.size ?? [1, 1, 1];
      half = [s[0] / 2, s[1] / 2, s[2] / 2];
    } else {
      const r = shape.sphere?.radius ?? 0.5;
      half = [r, r, r];
    }
    const { min, max } = shapeWorldAABB(shape.type, half, matrix);
    out.push({
      nodeName: n.node.name ?? `node_${n.index}`, assetId: n.asset.id, shapeIndex: bv.shape, type: shape.type,
      halfExtents: half, matrix, aabbMin: min, aabbMax: max, visible: n.visible,
    });
  });
  return out;
}

/** World-space line list (pairs of xyz) outlining a bounding volume: 12 box edges or 3 sphere rings. */
export function boundingVolumeLines(bv: BoundingVolumeInstance, ringSegments = 24): Float32Array {
  const pts: number[] = [];
  const m = bv.matrix;
  const tx = (x: number, y: number, z: number) => [
    m[0] * x + m[4] * y + m[8] * z + m[12],
    m[1] * x + m[5] * y + m[9] * z + m[13],
    m[2] * x + m[6] * y + m[10] * z + m[14],
  ];
  const [hx, hy, hz] = bv.halfExtents;
  if (bv.type === 'box') {
    const c = (i: number) => tx(i & 1 ? hx : -hx, i & 2 ? hy : -hy, i & 4 ? hz : -hz);
    for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) pts.push(...c(i), ...c(i | bit));
  } else {
    const r = hx;
    for (let axis = 0; axis < 3; axis++) {
      for (let s = 0; s < ringSegments; s++) {
        const a0 = (s / ringSegments) * Math.PI * 2, a1 = ((s + 1) / ringSegments) * Math.PI * 2;
        const p = (a: number) => {
          const c = Math.cos(a) * r, sn = Math.sin(a) * r;
          return axis === 0 ? tx(0, c, sn) : axis === 1 ? tx(c, 0, sn) : tx(c, sn, 0);
        };
        pts.push(...p(a0), ...p(a1));
      }
    }
  }
  return new Float32Array(pts);
}

// --------------------------------------------------------------------------
// Visibility animation (STEP, uint8 SCALAR); parse only
// --------------------------------------------------------------------------

export interface VisibilityAnimation { node: number; times: Float32Array; values: boolean[] }

export function parseVisibilityAnimations(ctx: GltfCtx): VisibilityAnimation[] {
  const gated = minVersionAtLeast21(ctx.json);
  const out: VisibilityAnimation[] = [];
  for (const anim of arr(ctx.json.animations)) {
    for (const ch of arr(anim.channels)) {
      const tgt = ch.target ?? {};
      let node = tgt.node;
      if (tgt.path === 'pointer') {
        const m = /^\/nodes\/(\d+)\/(?:extensions\/KHR_node_visibility\/)?visible$/.exec(tgt.extensions?.KHR_animation_pointer?.pointer ?? '');
        if (!m) continue;
        node = parseInt(m[1], 10);
      } else if (!(gated && tgt.path === 'visible')) continue;
      const smp = arr(anim.samplers)[ch.sampler];
      if (!smp || node === undefined) continue;
      if ((smp.interpolation ?? 'LINEAR') !== 'STEP') { console.warn('visible animation sampler must use STEP; channel ignored'); continue; }
      out.push({
        node,
        times: readAccessorFloat(ctx, smp.input),
        values: Array.from(readAccessorFloat(ctx, smp.output), (v) => v !== 0),
      });
    }
  }
  return out;
}
