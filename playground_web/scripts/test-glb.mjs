// Node test for src/glb.ts (loader parsing logic). Run: npm run test:glb
import { build } from 'esbuild';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'node_modules/.cache-glbtest.mjs');
await build({ entryPoints: [path.join(root, 'src/glb.ts')], bundle: true, format: 'esm', outfile: out, platform: 'node', logLevel: 'error' });
const G = await import(out);

const enc = (o) => new TextEncoder().encode(JSON.stringify(o));
const pad = (n, a) => (n + a - 1) & ~(a - 1);

function glb2(json, bin) {
  let j = enc(json); const jl = pad(j.length, 4); const jp = new Uint8Array(jl).fill(0x20); jp.set(j);
  const bl = bin ? pad(bin.length, 4) : 0;
  const total = 12 + 8 + jl + (bin ? 8 + bl : 0);
  const b = new Uint8Array(total); const dv = new DataView(b.buffer);
  dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 2, true); dv.setUint32(8, total, true);
  dv.setUint32(12, jl, true); dv.setUint32(16, 0x4E4F534A, true); b.set(jp, 20);
  if (bin) { const o = 20 + jl; dv.setUint32(o, bl, true); dv.setUint32(o + 4, 0x004E4942, true); b.set(bin, o + 8); }
  return b.buffer;
}
// chunks: [{type, enc, data}]
function glb3(chunks) {
  let total = 16; for (const c of chunks) total = pad(total + 16 + c.data.length, 8);
  const lastEnd = (() => { let t = 16; chunks.forEach((c, i) => { t += 16 + c.data.length; if (i < chunks.length - 1) t = pad(t, 8); }); return t; })();
  const b = new Uint8Array(lastEnd); const dv = new DataView(b.buffer);
  dv.setUint32(0, 0x46546C67, true); dv.setUint32(4, 3, true); dv.setBigUint64(8, BigInt(lastEnd), true);
  let o = 16;
  for (const c of chunks) {
    dv.setUint32(o, c.type, true); dv.setUint32(o + 4, c.enc ?? 0, true); dv.setBigUint64(o + 8, BigInt(c.data.length), true);
    b.set(c.data, o + 16); o = pad(o + 16 + c.data.length, 8);
  }
  return b.buffer;
}
const JSONT = 0x4E4F534A, BINT = 0x004E4942;
const f32 = (a) => new Uint8Array(new Float32Array(a).buffer);
let n = 0; const t = (name, fn) => { fn(); n++; console.log('ok', name); };

t('GLBv2 json+bin', () => {
  const c = G.parseGLBContainer(glb2({ asset: { version: '2.0' }, buffers: [{ byteLength: 8 }] }, f32([1, 2])));
  assert.equal(c.version, 2);
  const bufs = G.resolveBuffers(c);
  assert.equal(new Float32Array(bufs[0].slice().buffer)[1], 2);
});
t('GLBv3 multi-chunk with padding, BIN-first, buffer.chunk + implicit buffer 0', () => {
  const json = { asset: { version: '2.0', minVersion: '2.1' }, buffers: [{ byteLength: 12 }, { byteLength: 5, chunk: 3 }, { byteLength: 4, chunk: 0 }] };
  // chunk0: odd-length unknown-type BIN-ish chunk precedes JSON (non-JSON before main JSON)
  const c0 = { type: 0x00424F4E, data: new Uint8Array([9, 9, 9]) };
  const jb = enc(json); // odd-ish length -> needs padding
  const chunks = [c0, { type: JSONT, data: jb }, { type: BINT, data: f32([1, 2, 3]) }, { type: BINT, data: new Uint8Array([1, 2, 3, 4, 5]) }];
  const c = G.parseGLBContainer(glb3(chunks));
  assert.equal(c.version, 3); assert.equal(c.chunks.length, 4);
  assert.deepEqual(Array.from(c.chunks[3].data), [1, 2, 3, 4, 5]);
  const bufs = G.resolveBuffers(c);
  // implicit buffer 0 requires BIN at chunk index 1 (here JSON) -> undefined
  assert.equal(bufs[0], undefined);
  assert.deepEqual(Array.from(bufs[1]), [1, 2, 3, 4, 5]);
  assert.deepEqual(Array.from(bufs[2]), [9, 9, 9]);
});
t('GLBv3 implicit buffer 0 -> BIN at chunk 1', () => {
  const json = { asset: { version: '2.0' }, buffers: [{ byteLength: 12 }] };
  const c = G.parseGLBContainer(glb3([{ type: JSONT, data: enc(json) }, { type: BINT, data: f32([1, 2, 3]) }]));
  assert.equal(G.resolveBuffers(c)[0].length, 12);
});
t('unknown encoding: main JSON refused', () => {
  assert.throws(() => G.parseGLBContainer(glb3([{ type: JSONT, enc: 1, data: enc({ asset: { version: '2.0' } }) }])), /unknown chunkEncoding/);
});
t('unknown encoding: other chunk refused only when used', () => {
  const json = { asset: { version: '2.0' }, buffers: [{ byteLength: 4, chunk: 1 }] };
  const c = G.parseGLBContainer(glb3([{ type: JSONT, data: enc(json) }, { type: BINT, enc: 7, data: new Uint8Array(4) }]));
  assert.throws(() => G.resolveBuffers(c), /unknown chunkEncoding/);
  const c2 = G.parseGLBContainer(glb3([{ type: JSONT, data: enc({ asset: { version: '2.0' } }) }, { type: BINT, enc: 7, data: new Uint8Array(4) }]));
  assert.deepEqual(G.resolveBuffers(c2), []);
});
t('bad version / MSB length refused', () => {
  const b = glb2({ asset: { version: '2.0' } }); new DataView(b).setUint32(4, 4, true);
  assert.throws(() => G.parseGLBContainer(b), /Unsupported GLB version/);
  const b3 = glb3([{ type: JSONT, data: enc({ asset: { version: '2.0' } }) }]);
  new DataView(b3).setBigUint64(8, 1n << 63n, true);
  assert.throws(() => G.parseGLBContainer(b3), /MSB/);
});
t('minVersion gating', () => {
  const m = (v) => G.minVersionAtLeast21({ asset: { version: '2.0', minVersion: v } });
  assert.equal(m('2.1'), true); assert.equal(m('2.10'), true); assert.equal(m('3.0'), true);
  assert.equal(m('2.0'), false); assert.equal(m(undefined), false); assert.equal(m('bogus'), false);
  assert.equal(G.minVersionAtLeast21({ asset: { version: '2.0' } }), false);
});
t('visibility: core gated, KHR ext, ancestors', () => {
  const mk = (minVersion) => ({
    asset: { version: '2.0', minVersion }, scenes: [{ nodes: [0] }],
    nodes: [{ children: [1, 2, 3] }, { visible: false, children: [4] }, { extensions: { KHR_node_visibility: { visible: false } } }, {}, {}],
  });
  assert.deepEqual(G.computeEffectiveVisibility(mk('2.1')), [true, false, false, true, false]);
  // core `visible` ignored when not gated; KHR extension still honored
  assert.deepEqual(G.computeEffectiveVisibility(mk(undefined)), [true, true, false, true, true]);
});
t('emissiveStrength: core gated, ext always', () => {
  const g = (mv) => ({ asset: { version: '2.0', minVersion: mv } });
  assert.equal(G.materialEmissiveStrength(g('2.1'), { emissiveStrength: 3 }), 3);
  assert.equal(G.materialEmissiveStrength(g('2.0'), { emissiveStrength: 3 }), 1);
  assert.equal(G.materialEmissiveStrength(g('2.0'), { extensions: { KHR_materials_emissive_strength: { emissiveStrength: 5 } } }), 5);
  assert.equal(G.materialEmissiveStrength(g('2.1'), {}), 1);
});
function accCtx(bytes, acc, bv = {}) {
  return { json: { accessors: [acc], bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bytes.length, ...bv }] }, buffers: [bytes] };
}
t('quantized -> float (normalized and by value)', () => {
  const i8 = new Uint8Array(new Int8Array([127, -127, -128, 0]).buffer);
  let r = G.readAccessorFloat(accCtx(i8, { bufferView: 0, componentType: 5120, count: 4, type: 'SCALAR', normalized: true }), 0);
  assert.ok(Math.abs(r[0] - 1) < 1e-6 && Math.abs(r[1] + 1) < 1e-6 && r[2] === -1 && r[3] === 0);
  r = G.readAccessorFloat(accCtx(i8, { bufferView: 0, componentType: 5120, count: 4, type: 'SCALAR' }), 0);
  assert.deepEqual(Array.from(r), [127, -127, -128, 0]);
  const u8 = new Uint8Array([0, 255, 51]);
  r = G.readAccessorFloat(accCtx(u8, { bufferView: 0, componentType: 5121, count: 3, type: 'SCALAR', normalized: true }), 0);
  assert.ok(r[0] === 0 && r[1] === 1 && Math.abs(r[2] - 0.2) < 1e-6);
  const i16 = new Uint8Array(new Int16Array([32767, -32768, 100, 200]).buffer);
  r = G.readAccessorFloat(accCtx(i16, { bufferView: 0, componentType: 5122, count: 2, type: 'VEC2', normalized: true }), 0);
  assert.ok(r[0] === 1 && r[1] === -1);
  r = G.readAccessorFloat(accCtx(i16, { bufferView: 0, componentType: 5122, count: 2, type: 'VEC2' }), 0);
  assert.deepEqual(Array.from(r), [32767, -32768, 100, 200]);
  const u16 = new Uint8Array(new Uint16Array([65535, 0]).buffer);
  r = G.readAccessorFloat(accCtx(u16, { bufferView: 0, componentType: 5123, count: 2, type: 'SCALAR', normalized: true }), 0);
  assert.deepEqual(Array.from(r), [1, 0]);
});
t('byteStride + byteOffset honored', () => {
  const u16 = new Uint8Array(new Uint16Array([1, 2, 99, 3, 4, 99]).buffer);
  const r = G.readAccessorFloat(accCtx(u16, { bufferView: 0, componentType: 5123, count: 2, type: 'VEC2' }, { byteStride: 6 }), 0);
  assert.deepEqual(Array.from(r), [1, 2, 3, 4]);
});
t('texcoord gaps', () => {
  assert.equal(G.pickUVAttribute({ POSITION: 0, TEXCOORD_1: 3 }), 'TEXCOORD_1');
  assert.equal(G.pickUVAttribute({ TEXCOORD_0: 1, TEXCOORD_1: 3 }, 1), 'TEXCOORD_1');
  assert.equal(G.pickUVAttribute({ TEXCOORD_0: 1, TEXCOORD_2: 3 }), 'TEXCOORD_0');
  assert.equal(G.pickUVAttribute({ TEXCOORD_3: 1, TEXCOORD_2: 3 }), 'TEXCOORD_2');
  assert.equal(G.pickUVAttribute({ POSITION: 0 }), undefined);
});
t('WebP texture source resolution (no extension gating)', () => {
  assert.equal(G.textureSource({ extensions: { EXT_texture_webp: { source: 2 } }, source: 1 }), 2);
  assert.equal(G.textureSource({ source: 1 }), 1);
  assert.equal(G.textureSource({ extensions: { EXT_other: { source: 4 } } }), 4);
});
t('lights on invisible nodes suppressed', () => {
  const gltf = {
    asset: { version: '2.0', minVersion: '2.1' }, scene: 0, scenes: [{ nodes: [0, 3] }],
    extensions: { KHR_lights_punctual: { lights: [{ type: 'point' }, { type: 'point' }, { type: 'point' }, { type: 'point' }] } },
    nodes: [
      { visible: false, children: [1], extensions: { KHR_lights_punctual: { light: 0 } } },
      { extensions: { KHR_lights_punctual: { light: 1 } } },
      { extensions: { KHR_lights_punctual: { light: 3 } } },
      { extensions: { KHR_node_visibility: { visible: true }, KHR_lights_punctual: { light: 3 } } },
    ],
  };
  const nv = G.computeEffectiveVisibility(gltf);
  // light 0 own-hidden, light 1 hidden by ancestor, light 2 unreferenced (kept), light 3 has a visible node
  assert.deepEqual(G.computeLightVisibility(gltf, nv), [false, false, true, true]);
  gltf.asset.minVersion = '2.0'; // core `visible` not gated
  assert.deepEqual(G.computeLightVisibility(gltf, G.computeEffectiveVisibility(gltf)), [true, true, true, true]);
});
console.log(`${n} tests passed`);
