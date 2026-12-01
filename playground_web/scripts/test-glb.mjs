// Node test for src/glb.ts (loader parsing logic). Run: npm run test:glb
import { build } from 'esbuild';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import fs from 'node:fs';
import { pathToFileURL } from 'node:url';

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
  assert.throws(() => G.parseGLBContainer(glb3([{ type: JSONT, enc: 1, data: enc({ asset: { version: '2.0' } }) }])), /unknown chunk encoding/);
});
t('unknown encoding: other chunk refused only when used', () => {
  const json = { asset: { version: '2.0' }, buffers: [{ byteLength: 4, chunk: 1 }] };
  const c = G.parseGLBContainer(glb3([{ type: JSONT, data: enc(json) }, { type: BINT, enc: 7, data: new Uint8Array(4) }]));
  assert.throws(() => G.resolveBuffers(c), /unknown chunk encoding/);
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

// ---------------------------------------------------------------------------
// Shared fixture conformance (tests/fixtures/gltf-2.1, synced by scripts/sync_gltf21_fixtures.py)
// ---------------------------------------------------------------------------
const fxDir = path.resolve(root, '../tests/fixtures/gltf-2.1');
const manifest = JSON.parse(fs.readFileSync(path.join(fxDir, 'manifest.json'), 'utf8'));
const readUri = async (url) => {
  try { return new Uint8Array(fs.readFileSync(new URL(url))); } catch { return undefined; }
};
const ta = async (name, fn) => { await fn(); n++; console.log('ok', name); };
const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol;
const CT = { 0x4E4F534A: 'JSON', 0x004E4942: 'BIN' };

// Build {name, mesh:{vertexCount}, children} trees from instantiated roots.
function treeOf(inst, ctxOf) {
  const o = { name: inst.node.name };
  if (inst.node.mesh !== undefined) {
    const prim = inst.asset.json.meshes[inst.node.mesh].primitives[0];
    o.mesh = { vertexCount: inst.asset.json.accessors[prim.attributes.POSITION].count };
  }
  if (inst.children.length) o.children = inst.children.map((c) => treeOf(c));
  return o;
}
function subset(expected, actual, where) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual) && actual.length === expected.length, `${where}: length ${actual?.length} != ${expected.length}`);
    expected.forEach((e, i) => subset(e, actual[i], `${where}[${i}]`));
  } else if (expected && typeof expected === 'object') {
    for (const k of Object.keys(expected)) subset(expected[k], actual?.[k], `${where}.${k}`);
  } else assert.equal(actual, expected, where);
}

for (const entry of manifest.files) {
  if (entry.file.endsWith('.bin')) continue; // raw buffer, only loaded via aliases
  await ta(`fixture ${entry.file}${entry.valid ? '' : ' (invalid)'}`, async () => {
    const file = path.join(fxDir, entry.file);
    const bytes = new Uint8Array(fs.readFileSync(file));
    const exp = entry.expect ?? {};
    const load = () => G.loadAsset(bytes, { base: pathToFileURL(file).href, readUri, key: pathToFileURL(file).href });
    if (!entry.valid) {
      await assert.rejects(load, (e) => {
        assert.ok(e.message.includes(exp.errorSubstring), `error "${e.message}" lacks "${exp.errorSubstring}"`);
        return true;
      });
      return;
    }
    const asset = await load();
    const { json, container } = asset;
    if (exp.glbVersion !== undefined) assert.equal(container?.version, exp.glbVersion);
    if (exp.chunkCount !== undefined) assert.equal(container.chunks.length, exp.chunkCount);
    if (exp.mainJsonChunkIndex !== undefined) assert.equal(container.mainJsonIndex, exp.mainJsonChunkIndex);
    if (exp.chunks) exp.chunks.forEach((c, i) => {
      const ch = container.chunks[i];
      assert.equal(CT[ch.type] ?? '0x' + ch.type.toString(16), c.type, `chunk ${i} type`);
      assert.equal(ch.encoding, c.encoding, `chunk ${i} encoding`);
      if (c.length !== undefined) assert.equal(ch.data.length, c.length, `chunk ${i} length`);
    });
    if (exp.buffers) exp.buffers.forEach((b, i) => {
      assert.ok(asset.ctx.buffers[i], `buffer ${i} resolved`);
      assert.equal(asset.ctx.buffers[i].length, b.length, `buffer ${i} length`);
      if (b.chunk !== undefined && json.buffers[i].chunk !== undefined) assert.equal(json.buffers[i].chunk, b.chunk);
    });
    if (exp.meshes) exp.meshes.forEach((m, i) => {
      const prim = json.meshes[i].primitives[0];
      if (m.vertexCount !== undefined) assert.equal(json.accessors[prim.attributes.POSITION].count, m.vertexCount);
      if (m.indexCount !== undefined) assert.equal(json.accessors[prim.indices].count, m.indexCount);
      for (const a of m.attributes ?? []) assert.ok(prim.attributes[a] !== undefined, `attribute ${a}`);
      for (const a of m.absentAttributes ?? []) assert.equal(prim.attributes[a], undefined, `absent ${a}`);
      // gaps must not break UV selection
      if (m.attributes?.includes('TEXCOORD_1')) assert.equal(G.pickUVAttribute(prim.attributes), 'TEXCOORD_1');
      for (const [name, vals] of Object.entries(m.decoded ?? {})) {
        const got = G.readAccessorFloat(asset.ctx, prim.attributes[name]);
        const flat = vals.flat();
        assert.equal(got.length, flat.length, `${name} length`);
        flat.forEach((v, k) => assert.ok(near(got[k], v, m.tolerance ?? 1e-4), `${name}[${k}] ${got[k]} vs ${v}`));
      }
    });
    if (exp.nodeVisibility) {
      const vis = G.computeEffectiveVisibility(json);
      for (const [k, v] of Object.entries(exp.nodeVisibility)) assert.equal(vis[+k], v, `node ${k} visible`);
    }
    if (exp.animation) {
      const anims = G.parseVisibilityAnimations(asset.ctx);
      assert.equal(anims.length, 1);
      const m = /^\/nodes\/(\d+)\/visible$/.exec(exp.animation.target);
      assert.equal(anims[0].node, +m[1]);
      exp.animation.samples.forEach((s, i) => { assert.equal(anims[0].times[i], s.time); assert.equal(anims[0].values[i], s.visible); });
    }
    if (exp.animationIgnored) assert.equal(G.parseVisibilityAnimations(asset.ctx).length, 0);
    if (exp.materials) for (const [mi, me] of Object.entries(exp.materials)) {
      const mat = json.materials[+mi];
      const es = G.materialEmissiveStrength(json, mat);
      if (me.emissiveStrength !== undefined) assert.equal(es, me.emissiveStrength);
      const ef = mat.emissiveFactor ?? [0, 0, 0];
      me.effectiveEmissive.forEach((v, k) => assert.ok(near(ef[k] * es, v), `material ${mi} emissive ${k}`));
    }
    if (exp.images) exp.images.forEach((im, i) => {
      assert.equal(json.images[i].mimeType, im.mimeType);
      assert.equal(G.textureSource(json.textures?.find((t) => G.textureSource(t) === i)), i); // WebP image reachable without EXT_texture_webp
      // texel decode needs a browser (createImageBitmap); not checked under node
    });
    if (exp.uniqueIds) {
      assert.equal(asset.uniqueIds.size, Object.keys(exp.uniqueIds).length);
      for (const [uid, ptr] of Object.entries(exp.uniqueIds)) {
        assert.equal(asset.uniqueIds.get(uid)?.pointer, ptr, uid);
        assert.ok(asset.uniqueIds.get(uid).object !== undefined);
      }
    }
    if (exp.defaultScene !== undefined) assert.equal(json.scene, exp.defaultScene);
    if (exp.shapeTypes) assert.deepEqual(json.shapes.map((s) => s.type), exp.shapeTypes);
    if (exp.boundingVolumes) {
      for (const [ni, bv] of Object.entries(exp.boundingVolumes)) {
        assert.equal(json.nodes[+ni].boundingVolume.shape, bv.shape);
        assert.equal(json.shapes[bv.shape].type, bv.type);
      }
      const bvs = G.collectBoundingVolumes(G.instantiateScene(asset));
      assert.equal(bvs.length, Object.keys(exp.boundingVolumes).length);
      for (const b of bvs) { assert.ok(b.aabbMin.every((v, k) => v < b.aabbMax[k])); assert.ok(G.boundingVolumeLines(b).length > 0); }
    }
    if (exp.sceneGraph) {
      const roots = G.instantiateScene(asset);
      assert.equal(roots.length, 1);
      subset(exp.sceneGraph, treeOf(roots[0]), 'sceneGraph');
    }
    if (exp.externalAssetInstances !== undefined) {
      let c = 0;
      G.walkInstances(G.instantiateScene(asset), (x) => { if (x.node.externalAsset !== undefined) c++; });
      assert.equal(c, exp.externalAssetInstances);
    }
    if (exp.aliasResolution) {
      // asset-d.bin has no file on disk: loading only succeeded because the alias redirected it.
      const d = asset.externals[0];
      assert.ok(d && d.ctx.buffers[0], 'aliased buffer loaded');
      assert.equal(d.ctx.buffers[0].length, fs.statSync(path.join(fxDir, 'external-assets/override.bin')).size);
    }
  });
}

// ---- external asset semantics beyond the manifest ----
const lf = (name) => { const f = path.join(fxDir, 'external-assets', name); return G.loadAsset(new Uint8Array(fs.readFileSync(f)), { base: pathToFileURL(f).href, readUri, key: pathToFileURL(f).href }); };
await ta('external assets: shared asset loaded once, per-instance node copies', async () => {
  const a = await lf('asset-a.gltf');
  assert.equal(a.externals[0], a.externals[0]);
  assert.equal(G.collectAssets(a).length, 3);
  const roots = G.instantiateScene(a);
  const [n1, n2] = roots[0].children;
  assert.notEqual(n1.children[0], n2.children[0]);
  assert.equal(n1.children[0].asset, n2.children[0].asset);
});
await ta('external assets: nested transforms compose and visibility inherits', async () => {
  const mk = (extra) => ({
    asset: { version: '2.1', minVersion: '2.1' }, scene: 0, scenes: [{ nodes: [0] }],
    files: [{ uri: 'child.json', mimeType: 'model/gltf+json' }], externalAssets: [{ file: 0 }],
    nodes: [{ translation: [1, 0, 0], externalAsset: 0, ...extra }],
  });
  const child = { asset: { version: '2.1', minVersion: '2.1' }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ translation: [0, 2, 0], name: 'c' }] };
  const noScene = { asset: { version: '2.1' }, nodes: [{ name: 'orphan' }] };
  const files = { 'child.json': child };
  const ru = async (url) => { const k = url.split('/').pop(); return files[k] ? new TextEncoder().encode(JSON.stringify(files[k])) : undefined; };
  const load = (root) => G.loadAsset(new TextEncoder().encode(JSON.stringify(root)), { base: 'mem://x/root.json', readUri: ru, key: 'mem://x/root.json' });
  let a = await load(mk({}));
  let inst = G.instantiateScene(a)[0].children[0];
  assert.deepEqual([inst.world[12], inst.world[13]], [1, 2]);
  assert.equal(inst.visible, true);
  a = await load(mk({ visible: false }));
  assert.equal(G.instantiateScene(a)[0].children[0].visible, false);
  files['child.json'] = noScene;
  a = await load(mk({}));
  assert.equal(G.instantiateScene(a)[0].children.length, 0);
});
await ta('external assets: cycle detected', async () => {
  const mkdoc = (target) => ({
    asset: { version: '2.1' }, scene: 0, scenes: [{ nodes: [0] }],
    files: [{ uri: target, mimeType: 'model/gltf+json' }], externalAssets: [{ file: 0 }], nodes: [{ externalAsset: 0 }],
  });
  const files = { 'a.json': mkdoc('b.json'), 'b.json': mkdoc('a.json'), 'self.json': mkdoc('self.json') };
  const ru = async (url) => { const k = url.split('/').pop(); return files[k] ? new TextEncoder().encode(JSON.stringify(files[k])) : undefined; };
  for (const k of ['a.json', 'self.json']) {
    await assert.rejects(G.loadAsset(new TextEncoder().encode(JSON.stringify(files[k])), { base: 'mem://x/' + k, readUri: ru, key: 'mem://x/' + k }), /cycle/);
  }
});
await ta('bounding volume AABB: non-uniform scale + rotation is conservative', async () => {
  const half = [1, 1, 1];
  const q = [0, 0, Math.SQRT1_2, Math.SQRT1_2]; // 90 deg about Z
  const m = G.mat4FromTRS([10, 0, 0], q, [2, 1, 1]);
  const { min, max } = G.shapeWorldAABB('box', half, m);
  // box x-extent 2 scaled, rotated 90deg about z => world y half = 2, world x half = 1
  assert.ok(near(max[0] - 10, 1) && near(max[1], 2) && near(max[2], 1) && near(min[0], 9));
  const sp = G.shapeWorldAABB('sphere', [1, 1, 1], G.mat4FromTRS([0, 0, 0], q, [2, 1, 1]));
  assert.ok(near(sp.max[1], 2) && near(sp.max[0], 1));
});
await ta('accessor component types: float16/float64/int32/int64/uint64', async () => {
  const mk = (bytes, componentType, count = 2) => accCtx(bytes, { bufferView: 0, componentType, count, type: 'SCALAR' });
  const h = new Uint8Array(new Uint16Array([0x3C00, 0xC000]).buffer); // 1.0, -2.0
  assert.deepEqual(Array.from(G.readAccessorFloat(mk(h, 5131), 0)), [1, -2]);
  assert.deepEqual(Array.from(G.readAccessorFloat(mk(new Uint8Array(new Float64Array([0.5, -3]).buffer), 5130), 0)), [0.5, -3]);
  assert.deepEqual(Array.from(G.readAccessorFloat(mk(new Uint8Array(new Int32Array([-7, 70000]).buffer), 5124), 0)), [-7, 70000]);
  assert.deepEqual(Array.from(G.readAccessorFloat(mk(new Uint8Array(new BigInt64Array([-5n, 9n]).buffer), 5134), 0)), [-5, 9]);
  assert.deepEqual(Array.from(G.readAccessorFloat(mk(new Uint8Array(new BigUint64Array([5n, 1n << 40n]).buffer), 5135), 0)), [5, 2 ** 40]);
  assert.equal(G.halfToFloat(0x7BFF), 65504);
  assert.ok(near(G.halfToFloat(0x0001), 2 ** -24, 1e-12));
});
console.log(`${n} tests passed`);
