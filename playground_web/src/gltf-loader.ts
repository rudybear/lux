/**
 * Minimal glTF/GLB loader for WebGPU.
 *
 * Supports: GLB binary container, meshes (positions, normals, UVs, tangents, indices),
 * PBR metallic-roughness materials, textures, node transforms, KHR_lights_punctual.
 */

import { mat4, quat } from 'gl-matrix';
import {
  loadAsset, collectAssets, instantiateScene, walkInstances, collectBoundingVolumes, readImageBytes,
  readAccessorFloat, readIndices, computeEffectiveVisibility, computeLightVisibility, materialEmissiveStrength,
  textureSource, pickUVAttribute, TYPE_COUNTS, type GltfCtx, type LoadedAsset,
} from './glb';
import type { Scene, Mesh, Material, Light, SceneNode, DrawRange, SplatData } from './scene';

// --------------------------------------------------------------------------
// GLB binary container parsing
// --------------------------------------------------------------------------

// --------------------------------------------------------------------------
// Texture loading
// --------------------------------------------------------------------------

async function loadTexture(
  device: GPUDevice,
  imageIndex: number,
  asset: LoadedAsset,
): Promise<GPUTexture> {
  // Any image format the browser can decode via createImageBitmap works (PNG/JPEG/WebP);
  // no extension gating (EXT_texture_webp is not required for WebP).
  // Sources: bufferView, data URI, relative URI (or alias) resolved against the asset's base.
  const img = await readImageBytes(asset, imageIndex);
  if (!img) throw new Error(`Image ${imageIndex} could not be loaded (external URI unavailable)`);
  const blob = new Blob([img.bytes as BlobPart], { type: img.mimeType ?? 'image/png' });

  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });

  const texture = device.createTexture({
    size: [bitmap.width, bitmap.height],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });

  device.queue.copyExternalImageToTexture(
    { source: bitmap },
    { texture },
    [bitmap.width, bitmap.height],
  );

  return texture;
}

// --------------------------------------------------------------------------
// Node transform
// --------------------------------------------------------------------------

function nodeTransform(node: Record<string, unknown>): Float32Array {
  if (node.matrix) {
    return new Float32Array(node.matrix as number[]);
  }

  const out = mat4.create();
  const t = (node.translation as number[]) ?? [0, 0, 0];
  const r = (node.rotation as number[]) ?? [0, 0, 0, 1];
  const s = (node.scale as number[]) ?? [1, 1, 1];

  mat4.fromRotationTranslationScale(
    out,
    quat.fromValues(r[0], r[1], r[2], r[3]),
    [t[0], t[1], t[2]],
    [s[0], s[1], s[2]],
  );

  return out as Float32Array;
}

// --------------------------------------------------------------------------
// Main loader
// --------------------------------------------------------------------------

async function browserReadUri(url: string): Promise<Uint8Array | undefined> {
  try {
    const r = await fetch(url);
    return r.ok ? new Uint8Array(await r.arrayBuffer()) : undefined;
  } catch {
    return undefined;
  }
}

export async function loadGLB(
  device: GPUDevice,
  url: string,
): Promise<Scene> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to load ${url}`);
  const buffer = await response.arrayBuffer();
  return parseGLBScene(device, buffer, new URL(url, globalThis.location?.href ?? 'http://localhost/').href);
}

/** `baseUrl` (optional) lets relative buffer/image/external-asset URIs resolve. */
export async function loadGLBFromBuffer(
  device: GPUDevice,
  buffer: ArrayBuffer,
  baseUrl?: string,
): Promise<Scene> {
  return parseGLBScene(device, buffer, baseUrl);
}

interface AssetGpu {
  materials: Material[];
  meshes: Mesh[];
  /** glTF material index per primitive (-1 = none), parallel to meshes[]. */
  primitiveMaterialIndices: number[];
  /** glTF mesh index -> range of entries in meshes[]. */
  ranges: Array<{ start: number; count: number }>;
  /** Local-space AABB per primitive, parallel to meshes[]. */
  aabbs: Array<{ min: [number, number, number]; max: [number, number, number] }>;
  materialBase: number;
  meshBase: number;
}

/** Create GPU resources of one asset once; every instance of the asset shares them. */
async function buildAssetGpu(
  device: GPUDevice,
  asset: LoadedAsset,
  defaultSampler: GPUSampler,
  materialBase: number,
  meshBase: number,
): Promise<AssetGpu> {
  const gltf = asset.json;
  const ctx: GltfCtx = asset.ctx;
  const accessors = (gltf.accessors ?? []) as Array<{ count: number; type: string }>;
  const gltfMeshes = (gltf.meshes ?? []) as Array<{ primitives: Array<Record<string, unknown>> }>;
  const gltfMaterials = (gltf.materials ?? []) as Array<Record<string, unknown>>;
  const gltfTextures = (gltf.textures ?? []) as Array<Record<string, any>>;

  const textureCache = new Map<number, GPUTexture>();
  async function getTexture(index: number): Promise<GPUTexture> {
    if (textureCache.has(index)) return textureCache.get(index)!;
    const texDef = gltfTextures[index];
    const src = textureSource(texDef);
    if (src !== undefined) {
      const tex = await loadTexture(device, src, asset);
      textureCache.set(index, tex);
      return tex;
    }
    throw new Error(`Invalid texture index: ${index}`);
  }

  // Parse materials
  const materials: Material[] = [];
  for (let matIdx = 0; matIdx < gltfMaterials.length; matIdx++) {
    const mat = gltfMaterials[matIdx];
    const pbr = (mat.pbrMetallicRoughness ?? {}) as Record<string, unknown>;
    const bc = (pbr.baseColorFactor as number[]) ?? [1, 1, 1, 1];
    const texMap = new Map<string, GPUTextureView>();

    // Load base color texture
    const bct = pbr.baseColorTexture as { index?: number } | undefined;
    if (bct?.index !== undefined) {
      const tex = await getTexture(bct.index);
      texMap.set('baseColor', tex.createView());
    }

    // Load normal texture
    const nt = mat.normalTexture as { index?: number } | undefined;
    if (nt?.index !== undefined) {
      const tex = await getTexture(nt.index);
      texMap.set('normal', tex.createView());
    }

    // Load metallic-roughness texture
    const mrt = pbr.metallicRoughnessTexture as { index?: number } | undefined;
    if (mrt?.index !== undefined) {
      const tex = await getTexture(mrt.index);
      texMap.set('metallicRoughness', tex.createView());
    }

    // Load emissive texture
    const et = mat.emissiveTexture as { index?: number } | undefined;
    if (et?.index !== undefined) {
      const tex = await getTexture(et.index);
      texMap.set('emissive', tex.createView());
    }

    const emf = (mat.emissiveFactor as number[]) ?? [0, 0, 0];

    // Parse material extensions
    const exts = (mat.extensions ?? {}) as Record<string, Record<string, unknown>>;

    // KHR_materials_clearcoat
    const clearcoatExt = exts.KHR_materials_clearcoat;
    const hasClearcoat = clearcoatExt !== undefined;
    const clearcoatFactor = hasClearcoat ? (clearcoatExt.clearcoatFactor as number) ?? 0.0 : 0.0;
    const clearcoatRoughnessFactor = hasClearcoat ? (clearcoatExt.clearcoatRoughnessFactor as number) ?? 0.0 : 0.0;

    // KHR_materials_sheen
    const sheenExt = exts.KHR_materials_sheen;
    const hasSheen = sheenExt !== undefined;
    const sheenColor = hasSheen ? (sheenExt.sheenColorFactor as number[]) ?? [0, 0, 0] : [0, 0, 0];
    const sheenRoughnessFactor = hasSheen ? (sheenExt.sheenRoughnessFactor as number) ?? 0.0 : 0.0;

    // KHR_materials_transmission
    const transmissionExt = exts.KHR_materials_transmission;
    const hasTransmission = transmissionExt !== undefined;
    const transmissionFactor = hasTransmission ? (transmissionExt.transmissionFactor as number) ?? 0.0 : 0.0;

    // KHR_materials_ior
    const iorExt = exts.KHR_materials_ior;
    const ior = iorExt ? (iorExt.ior as number) ?? 1.5 : 1.5;

    // KHR_materials_emissive_strength
    // (also core `emissiveStrength` when asset.minVersion >= 2.1)
    const emissiveStrength = materialEmissiveStrength(gltf, mat);

    // KHR_materials_unlit
    const isUnlit = exts.KHR_materials_unlit !== undefined;

    materials.push({
      baseColor: [bc[0], bc[1], bc[2], bc[3]],
      metallic: (pbr.metallicFactor as number) ?? 1.0,
      roughness: (pbr.roughnessFactor as number) ?? 1.0,
      emissive: [emf[0], emf[1], emf[2]],
      textures: texMap,
      sampler: defaultSampler,
      alphaMode: (mat.alphaMode as Material['alphaMode']) ?? 'OPAQUE',
      alphaCutoff: (mat.alphaCutoff as number) ?? 0.5,
      doubleSided: (mat.doubleSided as boolean) ?? false,
      ior,
      emissiveStrength,
      isUnlit,
      hasClearcoat,
      clearcoatFactor,
      clearcoatRoughnessFactor,
      hasSheen,
      sheenColorFactor: [sheenColor[0], sheenColor[1], sheenColor[2]],
      sheenRoughnessFactor,
      hasTransmission,
      transmissionFactor,
      materialIndex: materialBase + matIdx,
    });
  }

  // Parse meshes
  // Track per-primitive material indices and position data for bounds/draw ranges
  const meshes: Mesh[] = [];
  const primitiveMaterialIndices: number[] = [];  // parallel to meshes[]
  const aabbs: Array<{ min: [number, number, number]; max: [number, number, number] }> = [];

  for (const gm of gltfMeshes) {
    for (const prim of gm.primitives) {
      const attrs = prim.attributes as Record<string, number>;

      // Track which material this primitive uses
      const primMatIdx = (prim.material as number) ?? -1;
      primitiveMaterialIndices.push(primMatIdx);

      // Interleave: position(3) + normal(3) + uv(2) + tangent(4) = 12 floats = 48 bytes
      const posAccess = accessors[attrs.POSITION];
      const posData = readAccessorFloat(ctx, attrs.POSITION);
      const vertCount = posAccess.count;

      // Local AABB of this primitive
      const boundsMin: [number, number, number] = [Infinity, Infinity, Infinity];
      const boundsMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < vertCount; i++) {
        const x = posData[i * 3 + 0];
        const y = posData[i * 3 + 1];
        const z = posData[i * 3 + 2];
        if (x < boundsMin[0]) boundsMin[0] = x;
        if (y < boundsMin[1]) boundsMin[1] = y;
        if (z < boundsMin[2]) boundsMin[2] = z;
        if (x > boundsMax[0]) boundsMax[0] = x;
        if (y > boundsMax[1]) boundsMax[1] = y;
        if (z > boundsMax[2]) boundsMax[2] = z;
      }

      let norData: Float32Array | null = null;
      if (attrs.NORMAL !== undefined) {
        norData = readAccessorFloat(ctx, attrs.NORMAL);
      }

      // Single UV slot in the vertex layout: prefer the base-color texCoord set, else
      // TEXCOORD_0, else lowest present set (glTF 2.1 allows gaps, e.g. TEXCOORD_1 only).
      const primMat = primMatIdx >= 0 ? gltfMaterials[primMatIdx] : undefined;
      const prefSet = ((primMat?.pbrMetallicRoughness as any)?.baseColorTexture?.texCoord as number | undefined) ?? 0;
      const uvName = pickUVAttribute(attrs, prefSet);
      let uvData: Float32Array | null = null;
      if (uvName !== undefined) {
        uvData = readAccessorFloat(ctx, attrs[uvName]);
      }

      let tanData: Float32Array | null = null;
      if (attrs.TANGENT !== undefined) {
        tanData = readAccessorFloat(ctx, attrs.TANGENT);
      }

      // Interleave
      const stride = 12; // 3+3+2+4 floats
      const interleavedData = new Float32Array(vertCount * stride);
      for (let i = 0; i < vertCount; i++) {
        interleavedData[i * stride + 0] = posData[i * 3 + 0];
        interleavedData[i * stride + 1] = posData[i * 3 + 1];
        interleavedData[i * stride + 2] = posData[i * 3 + 2];
        interleavedData[i * stride + 3] = norData ? norData[i * 3 + 0] : 0;
        interleavedData[i * stride + 4] = norData ? norData[i * 3 + 1] : 1;
        interleavedData[i * stride + 5] = norData ? norData[i * 3 + 2] : 0;
        interleavedData[i * stride + 6] = uvData ? uvData[i * 2 + 0] : 0;
        interleavedData[i * stride + 7] = uvData ? uvData[i * 2 + 1] : 0;
        interleavedData[i * stride + 8] = tanData ? tanData[i * 4 + 0] : 1;
        interleavedData[i * stride + 9] = tanData ? tanData[i * 4 + 1] : 0;
        interleavedData[i * stride + 10] = tanData ? tanData[i * 4 + 2] : 0;
        interleavedData[i * stride + 11] = tanData ? tanData[i * 4 + 3] : 1;
      }

      const vertexBuffer = device.createBuffer({
        size: interleavedData.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(vertexBuffer, 0, interleavedData);

      // Index buffer
      let indexBuffer: GPUBuffer | null = null;
      let indexCount = 0;
      if (prim.indices !== undefined) {
        const uint32Data = readIndices(ctx, prim.indices as number);

        indexCount = uint32Data.length;
        indexBuffer = device.createBuffer({
          size: uint32Data.byteLength,
          usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(indexBuffer, 0, uint32Data.buffer, uint32Data.byteOffset, uint32Data.byteLength);
      }

      aabbs.push({ min: boundsMin, max: boundsMax });
      meshes.push({
        vertexBuffer,
        indexBuffer,
        indexCount,
        vertexCount: vertCount,
        vertexStride: stride * 4,
      });
    }
  }

  const ranges: Array<{ start: number; count: number }> = [];
  let flatIdx = 0;
  for (const gm of gltfMeshes) {
    ranges.push({ start: flatIdx, count: gm.primitives.length });
    flatIdx += gm.primitives.length;
  }
  return { materials, meshes, primitiveMaterialIndices, ranges, aabbs, materialBase, meshBase };
}

async function parseGLBScene(
  device: GPUDevice,
  buffer: ArrayBuffer,
  baseUrl?: string,
): Promise<Scene> {
  // Root asset + (recursively) every external asset nodes reference (glTF 2.1).
  const rootAsset = await loadAsset(buffer, { base: baseUrl, readUri: browserReadUri, key: baseUrl });
  const gltf = rootAsset.json;
  const ctx: GltfCtx = rootAsset.ctx;
  const accessors = (gltf.accessors ?? []) as Array<{ count: number; type: string }>;
  const nodeVisible = computeEffectiveVisibility(gltf);
  const gltfMeshes = (gltf.meshes ?? []) as Array<{ primitives: Array<Record<string, unknown>> }>;
  const gltfNodes = (gltf.nodes ?? []) as Array<Record<string, unknown>>;

  // Default sampler
  const defaultSampler = device.createSampler({
    magFilter: 'linear',
    minFilter: 'linear',
    mipmapFilter: 'linear',
    addressModeU: 'repeat',
    addressModeV: 'repeat',
  });

  // GPU resources: one set per unique asset; meshes/materials are merged into flat scene arrays.
  const materials: Material[] = [];
  const meshes: Mesh[] = [];
  const gpuByAsset = new Map<number, AssetGpu>();
  for (const asset of collectAssets(rootAsset)) {
    const g = await buildAssetGpu(device, asset, defaultSampler, materials.length, meshes.length);
    gpuByAsset.set(asset.id, g);
    materials.push(...g.materials);
    meshes.push(...g.meshes);
  }
  const rootGpu = gpuByAsset.get(rootAsset.id)!;
  const primitiveMaterialIndices = rootGpu.primitiveMaterialIndices;

  // Scene bounds: root meshes untransformed (as before); nested instances added below, transformed.
  const boundsMin: [number, number, number] = [Infinity, Infinity, Infinity];
  const boundsMax: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const bb of rootGpu.aabbs) {
    for (let k = 0; k < 3; k++) {
      if (bb.min[k] < boundsMin[k]) boundsMin[k] = bb.min[k];
      if (bb.max[k] > boundsMax[k]) boundsMax[k] = bb.max[k];
    }
  }

  // Parse lights (KHR_lights_punctual)
  const lights: Light[] = [];
  const extensions = gltf.extensions as Record<string, unknown> | undefined;
  if (extensions?.KHR_lights_punctual) {
    const khrLights = (extensions.KHR_lights_punctual as Record<string, unknown>).lights as Array<Record<string, unknown>>;
    const lightVisible = computeLightVisibility(gltf, nodeVisible);
    for (const [li, l] of (khrLights ?? []).entries()) {
      // Lights on effectively-invisible nodes are not rendered (Visibility section).
      if (!lightVisible[li]) continue;
      const color = (l.color as number[]) ?? [1, 1, 1];
      lights.push({
        type: (l.type as Light['type']) ?? 'directional',
        color: [color[0], color[1], color[2]],
        intensity: (l.intensity as number) ?? 1.0,
        position: [0, 0, 0],
        direction: [0, -1, 0],
        range: (l.range as number) ?? 0,
        innerCone: 0,
        outerCone: Math.PI / 4,
      });
    }
  }

  // Build a mapping from glTF mesh index to the range of entries in meshes[]
  // (each glTF mesh may have multiple primitives, each becoming one Mesh entry)
  const meshPrimitiveRanges: Array<{ start: number; count: number }> = [];
  let flatIdx = 0;
  for (const gm of gltfMeshes) {
    const count = gm.primitives.length;
    meshPrimitiveRanges.push({ start: flatIdx, count });
    flatIdx += count;
  }

  // Build scene graph
  const nodes: SceneNode[] = [];
  for (const gn of gltfNodes) {
    const node: SceneNode = {
      transform: nodeTransform(gn),
      children: [],
    };
    if (gn.mesh !== undefined) {
      const meshIdx = gn.mesh as number;
      // Point to first primitive mesh (backward compat)
      const range = meshPrimitiveRanges[meshIdx];
      node.mesh = meshes[range.start];
      // Material from first primitive
      const gm = gltfMeshes[meshIdx];
      const matIdx = gm.primitives[0]?.material as number | undefined;
      if (matIdx !== undefined && matIdx < materials.length) {
        node.material = materials[matIdx];
      }
    }
    nodes.push(node);
  }

  // Wire up children
  for (let i = 0; i < gltfNodes.length; i++) {
    const children = gltfNodes[i].children as number[] | undefined;
    if (children) {
      for (const ci of children) {
        if (ci < nodes.length) nodes[i].children.push(nodes[ci]);
      }
    }
  }

  // Root nodes from scene
  const sceneIdx = (gltf.scene as number) ?? 0;
  const scenes = gltf.scenes as Array<{ nodes?: number[] }>;
  const rootNodeIndices = scenes?.[sceneIdx]?.nodes ?? [];
  const rootNodes = rootNodeIndices.map((i: number) => nodes[i]).filter(Boolean);

  // Instantiate the node tree (external assets expand into per-node copies of the nested
  // default scene roots) and build draw ranges. Hidden subtrees keep transforms but draw nothing.
  const drawRanges: DrawRange[] = [];
  const instRoots = instantiateScene(rootAsset);
  let externalAssetInstances = 0;
  walkInstances(instRoots, (inst) => {
    if (inst.node.externalAsset !== undefined) externalAssetInstances++;
    const g = gpuByAsset.get(inst.asset.id)!;
    const nested = inst.nestLevel > 0;
    const worldF32 = new Float32Array(inst.world);

    // Lights of nested assets: one per visible instance (root lights are handled above).
    const lightIdx = (inst.node.extensions as any)?.KHR_lights_punctual?.light;
    if (nested && typeof lightIdx === 'number' && inst.visible) {
      const l = (inst.asset.json.extensions?.KHR_lights_punctual?.lights ?? [])[lightIdx];
      if (l) {
        const w = inst.world;
        const color = (l.color as number[]) ?? [1, 1, 1];
        const dir = [-w[8], -w[9], -w[10]];
        const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
        lights.push({
          type: l.type ?? 'directional',
          color: [color[0], color[1], color[2]],
          intensity: l.intensity ?? 1.0,
          position: [w[12], w[13], w[14]],
          direction: [dir[0] / dl, dir[1] / dl, dir[2] / dl],
          range: l.range ?? 0,
          innerCone: l.spot?.innerConeAngle ?? 0,
          outerCone: l.spot?.outerConeAngle ?? Math.PI / 4,
        });
      }
    }

    if (inst.node.mesh === undefined || !inst.visible) return;
    const gm = (inst.asset.json.meshes ?? [])[inst.node.mesh as number];
    const range = g.ranges[inst.node.mesh as number];
    if (!gm || !range) return;
    for (let p = 0; p < gm.primitives.length; p++) {
      const meshEntry = g.meshes[range.start + p];
      const primMatIdx = g.primitiveMaterialIndices[range.start + p];
      drawRanges.push({
        indexOffset: 0,
        indexCount: meshEntry.indexCount,
        vertexOffset: 0,
        vertexCount: meshEntry.vertexCount,
        // root keeps the historic "no material -> 0"; nested assets use -1 (default material)
        materialIndex: primMatIdx >= 0 ? g.materialBase + primMatIdx : (nested ? -1 : 0),
        worldTransform: worldF32,
        meshIndex: g.meshBase + range.start + p,
      });
      if (nested) {
        const bb = g.aabbs[range.start + p];
        for (let c = 0; c < 8; c++) {
          const x = c & 1 ? bb.max[0] : bb.min[0], y = c & 2 ? bb.max[1] : bb.min[1], z = c & 4 ? bb.max[2] : bb.min[2];
          if (!isFinite(x + y + z)) continue;
          const wx = inst.world[0] * x + inst.world[4] * y + inst.world[8] * z + inst.world[12];
          const wy = inst.world[1] * x + inst.world[5] * y + inst.world[9] * z + inst.world[13];
          const wz = inst.world[2] * x + inst.world[6] * y + inst.world[10] * z + inst.world[14];
          const w3 = [wx, wy, wz];
          for (let k = 0; k < 3; k++) { if (w3[k] < boundsMin[k]) boundsMin[k] = w3[k]; if (w3[k] > boundsMax[k]) boundsMax[k] = w3[k]; }
        }
      }
    }
  });

  // Clamp bounds if no geometry was loaded
  if (boundsMin[0] === Infinity) {
    boundsMin[0] = boundsMin[1] = boundsMin[2] = 0;
    boundsMax[0] = boundsMax[1] = boundsMax[2] = 0;
  }

  // Bounding volumes (box/sphere, node world * volume TRS) with conservative world AABBs.
  // No frustum culling exists in this renderer; they are exposed for tools/overlay.
  const boundingVolumes = collectBoundingVolumes(instRoots);

  // Compute totals
  let totalVertices = 0;
  let totalTriangles = 0;
  for (const m of meshes) {
    totalVertices += m.vertexCount;
    totalTriangles += m.indexCount > 0 ? Math.floor(m.indexCount / 3) : Math.floor(m.vertexCount / 3);
  }

  // --------------------------------------------------------------------------
  // Detect KHR_gaussian_splatting primitives and extract splat data
  // --------------------------------------------------------------------------
  let splatData: SplatData | undefined;

  // A splat mesh is skipped when every node referencing it is hidden.
  const meshRefs = new Map<number, boolean>(); // mesh index -> any visible referencing node
  gltfNodes.forEach((gn, ni) => {
    if (gn.mesh === undefined) return;
    const mi = gn.mesh as number;
    meshRefs.set(mi, (meshRefs.get(mi) ?? false) || nodeVisible[ni]);
  });

  for (let gmIdx = 0; gmIdx < gltfMeshes.length; gmIdx++) {
    const gm = gltfMeshes[gmIdx];
    if (meshRefs.has(gmIdx) && !meshRefs.get(gmIdx)) continue;
    for (const prim of gm.primitives) {
      const primExts = (prim.extensions ?? {}) as Record<string, Record<string, unknown>>;
      const khrSplat = primExts.KHR_gaussian_splatting;
      if (!khrSplat) continue;

      // Found a Gaussian splatting primitive
      const attrs = prim.attributes as Record<string, number>;

      // Positions (standard glTF POSITION attribute)
      const posAccess = accessors[attrs.POSITION];
      const positions = readAccessorFloat(ctx, attrs.POSITION);
      const numSplats = posAccess.count;

      // Update bounds from splat positions
      for (let i = 0; i < numSplats; i++) {
        const x = positions[i * 3 + 0];
        const y = positions[i * 3 + 1];
        const z = positions[i * 3 + 2];
        if (x < boundsMin[0]) boundsMin[0] = x;
        if (y < boundsMin[1]) boundsMin[1] = y;
        if (z < boundsMin[2]) boundsMin[2] = z;
        if (x > boundsMax[0]) boundsMax[0] = x;
        if (y > boundsMax[1]) boundsMax[1] = y;
        if (z > boundsMax[2]) boundsMax[2] = z;
      }

      // Helper to find a splat attribute by trying KHR-prefixed and legacy names
      function getSplatAttr(khrName: string, legacyName: string): Float32Array | null {
        // Try KHR-prefixed attribute in the extension's attributes dict
        const khrAttrs = (khrSplat!.attributes ?? {}) as Record<string, number>;
        if (khrAttrs[khrName] !== undefined) {
          return readAccessorFloat(ctx, khrAttrs[khrName]);
        }
        // Try legacy attribute names directly in primitive attributes
        if (attrs[legacyName] !== undefined) {
          return readAccessorFloat(ctx, attrs[legacyName]);
        }
        return null;
      }

      // Rotations: vec4 quaternion
      const rawRotations = getSplatAttr('ROTATION', '_ROTATION');
      const rotations = rawRotations ?? new Float32Array(numSplats * 4);
      if (!rawRotations) {
        // Default: identity quaternion (w=1)
        for (let i = 0; i < numSplats; i++) rotations[i * 4 + 3] = 1.0;
      }

      // Scales: vec3 — KHR format is linear, convert to log-space for shader
      const rawScales = getSplatAttr('SCALE', '_SCALE');
      const scales = new Float32Array(numSplats * 3);
      if (rawScales) {
        // Check if this is legacy format (already in log-space) by looking for negative values
        // KHR format: linear positive values, convert to log
        // Legacy format: already log-space, may have negative values
        let hasNegative = false;
        for (let i = 0; i < rawScales.length; i++) {
          if (rawScales[i] < 0) { hasNegative = true; break; }
        }
        if (hasNegative) {
          // Legacy format — already in log-space
          scales.set(rawScales);
        } else {
          // KHR format — convert linear to log-space
          for (let i = 0; i < rawScales.length; i++) {
            scales[i] = Math.log(Math.max(rawScales[i], 1e-8));
          }
        }
      }

      // Opacity: scalar — KHR format is linear [0,1], convert to logit for shader
      const rawOpacity = getSplatAttr('OPACITY', '_OPACITY');
      const opacities = new Float32Array(numSplats);
      if (rawOpacity) {
        // Check if legacy format (already logit-space) by looking for values outside [0,1]
        let outsideRange = false;
        for (let i = 0; i < rawOpacity.length; i++) {
          if (rawOpacity[i] < -0.01 || rawOpacity[i] > 1.01) { outsideRange = true; break; }
        }
        if (outsideRange) {
          // Legacy format — already logit-space
          opacities.set(rawOpacity);
        } else {
          // KHR format — convert linear [0,1] to logit
          for (let i = 0; i < numSplats; i++) {
            const p = Math.max(1e-6, Math.min(1 - 1e-6, rawOpacity[i]));
            opacities[i] = Math.log(p / (1 - p));
          }
        }
      }

      // SH coefficients
      const shCoeffs: Float32Array[] = [];
      const khrAttrs = (khrSplat.attributes ?? {}) as Record<string, number>;

      // Degree 0: try COLOR_0, legacy _SH_0, or KHR SH_DEGREE_0_COEF_0
      let shDegree = 0;
      const dc0AccIdx = attrs.COLOR_0 ?? attrs._SH_0 ?? khrAttrs.SH_DEGREE_0_COEF_0;
      if (dc0AccIdx !== undefined) {
        const colorAccess = accessors[dc0AccIdx];
        const rawColor = readAccessorFloat(ctx, dc0AccIdx);
        const components = TYPE_COUNTS[colorAccess.type] ?? 3;
        const dc = new Float32Array(numSplats * 3);
        for (let i = 0; i < numSplats; i++) {
          dc[i * 3 + 0] = rawColor[i * components + 0];
          dc[i * 3 + 1] = rawColor[i * components + 1];
          dc[i * 3 + 2] = rawColor[i * components + 2];
        }
        shCoeffs.push(dc);
      }

      // Higher SH degrees: look for KHR SH_DEGREE_N_COEF_M or legacy _SH_N attributes
      for (let degree = 1; degree <= 3; degree++) {
        const numCoeffs = 2 * degree + 1;
        let foundAny = false;
        const degreeData = new Float32Array(numSplats * numCoeffs * 3);

        // Try KHR format first
        for (let m = 0; m < numCoeffs; m++) {
          const attrName = `SH_DEGREE_${degree}_COEF_${m}`;
          if (khrAttrs[attrName] !== undefined) {
            foundAny = true;
            const coeffData = readAccessorFloat(ctx, khrAttrs[attrName]);
            for (let i = 0; i < numSplats; i++) {
              const baseIdx = (i * numCoeffs + m) * 3;
              degreeData[baseIdx + 0] = coeffData[i * 3 + 0];
              degreeData[baseIdx + 1] = coeffData[i * 3 + 1];
              degreeData[baseIdx + 2] = coeffData[i * 3 + 2];
            }
          }
        }

        // Try legacy _SH_N format (flat vec3 per coefficient per splat)
        if (!foundAny) {
          // Legacy: _SH_1 through _SH_15 for degree 1-3 coefficients
          // Degree 1 uses _SH_1.._SH_3, degree 2 uses _SH_4.._SH_8, degree 3 uses _SH_9.._SH_15
          const startIdx = degree === 1 ? 1 : degree === 2 ? 4 : 9;
          for (let m = 0; m < numCoeffs; m++) {
            const legacyName = `_SH_${startIdx + m}`;
            if (attrs[legacyName] !== undefined) {
              foundAny = true;
              const coeffData = readAccessorFloat(ctx, attrs[legacyName]);
              for (let i = 0; i < numSplats; i++) {
                const baseIdx = (i * numCoeffs + m) * 3;
                degreeData[baseIdx + 0] = coeffData[i * 3 + 0];
                degreeData[baseIdx + 1] = coeffData[i * 3 + 1];
                degreeData[baseIdx + 2] = coeffData[i * 3 + 2];
              }
            }
          }
        }

        if (foundAny) {
          shCoeffs.push(degreeData);
          shDegree = degree;
        } else {
          break; // No more SH degrees
        }
      }

      splatData = {
        positions,
        scales,
        rotations,
        opacities,
        shCoeffs,
        numSplats,
        shDegree,
      };

      console.log(`Extracted ${numSplats} Gaussian splats (SH degree ${shDegree})`);
      break; // Only extract from first splatting primitive
    }
    if (splatData) break;
  }

  return {
    nodes: rootNodes,
    meshes,
    materials,
    lights,
    boundsMin,
    boundsMax,
    drawRanges,
    totalVertices,
    totalTriangles,
    splatData,
    shapes: (gltf.shapes ?? []) as Array<Record<string, any>>,
    boundingVolumes,
    uniqueIds: rootAsset.uniqueIds,
    externalAssetInstances,
  };
}
