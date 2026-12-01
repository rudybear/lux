/**
 * Debug wireframe overlay for glTF 2.1 node bounding volumes (box / sphere).
 * Drawn inside the main render pass (depth-tested, no depth writes) as a line list.
 */

import { boundingVolumeLines, type BoundingVolumeInstance } from './glb';

const WGSL = /* wgsl */ `
struct U { vp: mat4x4<f32>, color: vec4<f32> };
@group(0) @binding(0) var<uniform> u: U;
@vertex fn vs(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return u.vp * vec4<f32>(p, 1.0); }
@fragment fn fs() -> @location(0) vec4<f32> { return u.color; }
`;

export class BoundsOverlay {
  enabled = false;
  private _pipeline: GPURenderPipeline;
  private _uniform: GPUBuffer;
  private _bindGroup: GPUBindGroup;
  private _vertices: GPUBuffer | null = null;
  private _vertexCount = 0;

  constructor(private _device: GPUDevice, format: GPUTextureFormat) {
    const module = _device.createShaderModule({ code: WGSL });
    this._pipeline = _device.createRenderPipeline({
      layout: 'auto',
      vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      fragment: { module, entryPoint: 'fs', targets: [{ format }] },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });
    this._uniform = _device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this._bindGroup = _device.createBindGroup({ layout: this._pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this._uniform } }] });
  }

  /** Replace the displayed volumes (hidden instances are skipped). */
  setVolumes(volumes: BoundingVolumeInstance[]): void {
    this._vertices?.destroy();
    this._vertices = null;
    const parts = volumes.filter((v) => v.visible).map((v) => boundingVolumeLines(v));
    const total = parts.reduce((n, p) => n + p.length, 0);
    this._vertexCount = total / 3;
    if (total === 0) return;
    const data = new Float32Array(total);
    let o = 0;
    for (const p of parts) { data.set(p, o); o += p.length; }
    this._vertices = this._device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this._device.queue.writeBuffer(this._vertices, 0, data);
  }

  draw(pass: GPURenderPassEncoder, viewProj: Float32Array): void {
    if (!this.enabled || !this._vertices || this._vertexCount === 0) return;
    const u = new Float32Array(20);
    u.set(viewProj, 0);
    u.set([0.1, 1.0, 0.3, 1.0], 16);
    this._device.queue.writeBuffer(this._uniform, 0, u);
    pass.setPipeline(this._pipeline);
    pass.setBindGroup(0, this._bindGroup);
    pass.setVertexBuffer(0, this._vertices);
    pass.draw(this._vertexCount);
  }
}
