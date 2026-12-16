// Native WebGPU + WGSL Zero-Texture Ray-Traced Voxel Renderer
// Uses GPU Storage Buffer of live destructible voxels for real per-pixel 3D DDA shadows & GI!

import skyWgsl from '../shaders/sky.wgsl?raw';
import voxelWgsl from '../shaders/voxel.wgsl?raw';
import debrisWgsl from '../shaders/debris.wgsl?raw';
import linesWgsl from '../shaders/lines.wgsl?raw';

import { mat4Invert, mat4LookAt, mat4Multiply, mat4Perspective } from './math';
import {
  buildOverlayLines,
  createUnitCubeGeometry,
  type RenderFrameInput,
  type StrataRenderer,
} from './rendererTypes';
import { DEBUG_RENDER_MODE_INDEX } from './settings';
import type { ChunkMeshResult, FarBlockMeshResult } from './workerPool';

interface ChunkGpuBuffer {
  buffer: GPUBuffer | null;
  vertexCount: number;
  capacityBytes: number;
  cx: number;
  cy: number;
  cz: number;
}

interface FarBlockGpuBuffer {
  buffer: GPUBuffer | null;
  vertexCount: number;
  capacityBytes: number;
  bx: number;
  bz: number;
  tier: number;
}

const MAX_LINE_VERTS = 4096;

export class WebGpuStrataRenderer implements StrataRenderer {
  public readonly backend = 'WebGPU (WGSL Ray-Traced)' as const;
  public readonly gpuLabel: string;
  public readonly isSoftware: boolean;
  public readonly needsCpuShadowBake = false;

  private canvas: HTMLCanvasElement;
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format: GPUTextureFormat;
  private depthTexture: GPUTexture | null = null;
  private width = 1;
  private height = 1;

  // Uniforms & Voxel Grid Storage Buffer
  private frameUniformBuffer: GPUBuffer;
  private skyUniformBuffer: GPUBuffer;
  private voxelStorageBuffer: GPUBuffer;

  // Pipelines & BindGroups
  private skyPipeline: GPURenderPipeline;
  private skyBindGroup: GPUBindGroup;
  private voxelPipeline: GPURenderPipeline;
  private voxelBindGroup: GPUBindGroup;
  private debrisPipeline: GPURenderPipeline;
  private debrisBindGroup: GPUBindGroup;
  private linesPipeline: GPURenderPipeline;
  private linesBindGroup: GPUBindGroup;

  // Geometry Buffers
  private chunks: ChunkGpuBuffer[];
  private farBlocks = new Map<string, FarBlockGpuBuffer>();
  private unitCubeBuffer: GPUBuffer;
  private debrisInstanceBuffer: GPUBuffer;
  private lineVertexBuffer: GPUBuffer;

  // Pre-allocated scratch buffers (Zero GC in render loop)
  private projMat = new Float32Array(16);
  private viewMat = new Float32Array(16);
  private vpMat = new Float32Array(16);
  private invVpMat = new Float32Array(16);
  private frameUniformData = new Float32Array(36); // 144 bytes
  private skyUniformData = new Float32Array(24);   // 96 bytes
  private lineScratch = new Float32Array(MAX_LINE_VERTS * 7);

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    gpuLabel: string,
    isSoftware: boolean,
  ) {
    this.canvas = canvas;
    this.device = device;
    this.context = context;
    this.format = format;
    this.gpuLabel = gpuLabel;
    this.isSoftware = isSoftware;

    this.chunks = Array.from({ length: 576 }, () => ({
      buffer: null,
      vertexCount: 0,
      capacityBytes: 0,
      cx: 0,
      cy: 0,
      cz: 0,
    }));

    // 1. Uniform & Storage buffers
    this.frameUniformBuffer = device.createBuffer({
      size: 144,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.skyUniformBuffer = device.createBuffer({
      size: 96,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    // 256 * 288 * 256 = 18,874,368 bytes (10cm micro-voxel grid, exact multiple of 4 bytes)
    this.voxelStorageBuffer = device.createBuffer({
      size: 256 * 288 * 256,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // 2. Unit cube & dynamic debris/line buffers
    const cubeData = createUnitCubeGeometry();
    this.unitCubeBuffer = device.createBuffer({
      size: cubeData.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this.unitCubeBuffer, 0, cubeData.buffer, cubeData.byteOffset, cubeData.byteLength);

    this.debrisInstanceBuffer = device.createBuffer({
      size: (512 + 1024) * 16 * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.lineVertexBuffer = device.createBuffer({
      size: MAX_LINE_VERTS * 7 * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });

    // 3. Sky Pipeline
    const skyMod = device.createShaderModule({ code: skyWgsl });
    this.skyPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: skyMod, entryPoint: 'vs_main' },
      fragment: {
        module: skyMod,
        entryPoint: 'fs_main',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: false,
        depthCompare: 'always',
      },
    });
    this.skyBindGroup = device.createBindGroup({
      layout: this.skyPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.skyUniformBuffer } }],
    });

    // 4. Voxel Ray-Traced Pipeline (zero textures!)
    const voxelMod = device.createShaderModule({ code: voxelWgsl });
    this.voxelPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: voxelMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 48, // 12 floats = 3 x vec4<f32>
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x4' },
              { shaderLocation: 1, offset: 16, format: 'float32x4' },
              { shaderLocation: 2, offset: 32, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: voxelMod,
        entryPoint: 'fs_main',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });
    this.voxelBindGroup = device.createBindGroup({
      layout: this.voxelPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameUniformBuffer } },
        { binding: 1, resource: { buffer: this.voxelStorageBuffer } },
      ],
    });

    // 5. Instanced Debris Pipeline
    const debrisMod = device.createShaderModule({ code: debrisWgsl });
    this.debrisPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: debrisMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 24,
            stepMode: 'vertex',
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x3' },
            ],
          },
          {
            arrayStride: 64, // 16 floats per instance
            stepMode: 'instance',
            attributes: [
              { shaderLocation: 2, offset: 0, format: 'float32x4' },
              { shaderLocation: 3, offset: 16, format: 'float32x4' },
              { shaderLocation: 4, offset: 32, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: debrisMod,
        entryPoint: 'fs_main',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });
    this.debrisBindGroup = device.createBindGroup({
      layout: this.debrisPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.frameUniformBuffer } }],
    });

    // 6. 3D Wireframe / Acoustic Ray Line Pipeline
    const linesMod = device.createShaderModule({ code: linesWgsl });
    this.linesPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: linesMod,
        entryPoint: 'vs_main',
        buffers: [
          {
            arrayStride: 28,
            attributes: [
              { shaderLocation: 0, offset: 0, format: 'float32x3' },
              { shaderLocation: 1, offset: 12, format: 'float32x4' },
            ],
          },
        ],
      },
      fragment: {
        module: linesMod,
        entryPoint: 'fs_main',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'line-list' },
      depthStencil: {
        format: 'depth24plus',
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      },
    });
    this.linesBindGroup = device.createBindGroup({
      layout: this.linesPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.frameUniformBuffer } }],
    });
  }

  public static async tryCreate(canvas: HTMLCanvasElement): Promise<WebGpuStrataRenderer | null> {
    const gpu = (navigator as unknown as { gpu?: GPU }).gpu;
    if (!gpu) return null;

    try {
      const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) return null;
      const info = adapter.info;
      const parts = [info?.vendor, info?.architecture, info?.device, info?.description]
        .filter((s): s is string => Boolean(s && s.trim()));
      const gpuLabel = parts.join(' ').trim() || 'WebGPU Adapter';
      const isSoftware =
        Boolean(adapter.isFallbackAdapter) ||
        /swiftshader|llvmpipe|softpipe|basic render|software/i.test(gpuLabel);
      const device = await adapter.requestDevice();
      const context = canvas.getContext('webgpu') as GPUCanvasContext | null;
      if (!context) return null;
      const format = gpu.getPreferredCanvasFormat();
      context.configure({
        device,
        format,
        alphaMode: 'opaque',
      });
      return new WebGpuStrataRenderer(canvas, device, context, format, gpuLabel, isSoftware);
    } catch {
      return null;
    }
  }

  public resize(cssWidth: number, cssHeight: number, resolutionScale: number): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(2, Math.floor(cssWidth * dpr * resolutionScale));
    const h = Math.max(2, Math.floor(cssHeight * dpr * resolutionScale));
    if (w === this.width && h === this.height && this.depthTexture) {
      return;
    }
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [w, h],
      format: 'depth24plus',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  public uploadVoxelGrid(voxels: Uint8Array): void {
    this.device.queue.writeBuffer(
      this.voxelStorageBuffer,
      0,
      voxels.buffer,
      voxels.byteOffset,
      Math.min(voxels.byteLength, 256 * 288 * 256),
    );
  }

  public uploadChunkMeshes(chunks: ChunkMeshResult[]): void {
    for (const c of chunks) {
      const idx = c.slot;
      if (idx < 0 || idx >= this.chunks.length) continue;
      const slot = this.chunks[idx];
      slot.cx = c.cx;
      slot.cy = c.cy ?? 0;
      slot.cz = c.cz;
      const byteLen = c.data.byteLength;
      slot.vertexCount = c.vertexCount;
      if (byteLen === 0 || c.vertexCount === 0) {
        continue;
      }
      if (!slot.buffer || slot.capacityBytes < byteLen) {
        slot.buffer?.destroy();
        const alloc = Math.max(byteLen, 65536);
        slot.buffer = this.device.createBuffer({
          size: alloc,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        slot.capacityBytes = alloc;
      }
      this.device.queue.writeBuffer(slot.buffer, 0, c.data.buffer, c.data.byteOffset, byteLen);
    }
  }

  public uploadFarBlockMeshes(blocks: FarBlockMeshResult[], keepKeys: Set<string>): void {
    for (const [k, entry] of this.farBlocks) {
      if (!keepKeys.has(k)) {
        entry.buffer?.destroy();
        this.farBlocks.delete(k);
      }
    }
    for (const b of blocks) {
      if (!keepKeys.has(b.key)) continue;
      const byteLen = b.data.byteLength;
      let entry = this.farBlocks.get(b.key);
      if (!entry) {
        entry = { buffer: null, vertexCount: 0, capacityBytes: 0, bx: b.bx, bz: b.bz, tier: b.tier };
        this.farBlocks.set(b.key, entry);
      }
      entry.bx = b.bx;
      entry.bz = b.bz;
      entry.tier = b.tier;
      entry.vertexCount = b.vertexCount;
      if (byteLen === 0 || b.vertexCount === 0) continue;
      if (!entry.buffer || entry.capacityBytes < byteLen) {
        entry.buffer?.destroy();
        const alloc = Math.max(byteLen, 16384);
        entry.buffer = this.device.createBuffer({
          size: alloc,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        });
        entry.capacityBytes = alloc;
      }
      this.device.queue.writeBuffer(entry.buffer, 0, b.data.buffer, b.data.byteOffset, byteLen);
    }
  }

  public render(frame: RenderFrameInput): void {
    if (!this.depthTexture) return;
    const aspect = this.width / Math.max(1, this.height);
    const fovRad = (frame.settings.fov * Math.PI) / 180;

    const viewDist = Math.max(18, frame.settings.viewDistance);
    const farPlane = Math.max(260.0, (viewDist + Math.max(0, frame.eyeY - 20) * 2.0) * 1.45);
    mat4Perspective(this.projMat, fovRad, aspect, 0.12, farPlane, true);
    mat4LookAt(
      this.viewMat,
      frame.eyeX, frame.eyeY, frame.eyeZ,
      frame.targetX, frame.targetY, frame.targetZ,
    );
    mat4Multiply(this.vpMat, this.projMat, this.viewMat);
    mat4Invert(this.invVpMat, this.vpMat);

    const aoStrength = frame.settings.aoStrength;
    const skyDetail = frame.settings.skyDetail;

    // Frame uniforms
    this.frameUniformData.set(this.vpMat, 0);
    this.frameUniformData[16] = frame.eyeX;
    this.frameUniformData[17] = frame.eyeY;
    this.frameUniformData[18] = frame.eyeZ;
    this.frameUniformData[19] = frame.time;
    this.frameUniformData[20] = frame.sunDir[0];
    this.frameUniformData[21] = frame.sunDir[1];
    this.frameUniformData[22] = frame.sunDir[2];
    this.frameUniformData[23] = frame.settings.rtShadowDistance;
    this.frameUniformData[24] = frame.settings.rtShadowSamples;
    this.frameUniformData[25] = frame.settings.rtGiRays;
    this.frameUniformData[26] = aoStrength;
    this.frameUniformData[27] = skyDetail;
    this.frameUniformData[28] = frame.beaconPos[0];
    this.frameUniformData[29] = frame.beaconPos[1];
    this.frameUniformData[30] = frame.beaconPos[2];
    this.frameUniformData[31] = frame.settings.surfaceDetail;
    this.frameUniformData[32] = frame.worldOriginM[0];
    this.frameUniformData[33] = frame.worldOriginM[1];
    this.frameUniformData[34] = DEBUG_RENDER_MODE_INDEX[frame.settings.debugRenderMode] ?? 0;
    this.frameUniformData[35] = viewDist;
    this.device.queue.writeBuffer(this.frameUniformBuffer, 0, this.frameUniformData);

    // Sky uniforms
    this.skyUniformData.set(this.invVpMat, 0);
    this.skyUniformData[16] = frame.sunDir[0];
    this.skyUniformData[17] = frame.sunDir[1];
    this.skyUniformData[18] = frame.sunDir[2];
    this.skyUniformData[19] = skyDetail;
    this.skyUniformData[20] = frame.eyeX;
    this.skyUniformData[21] = frame.eyeY;
    this.skyUniformData[22] = frame.eyeZ;
    this.skyUniformData[23] = frame.time;
    this.device.queue.writeBuffer(this.skyUniformBuffer, 0, this.skyUniformData);

    // Upload active debris + zero-texture voxel particles into combined instanced buffer
    const debrisCount = Math.min(512, frame.debrisCount);
    const particlesCount = Math.min(1024, frame.particlesCount);
    const totalInstances = debrisCount + particlesCount;
    if (debrisCount > 0) {
      this.device.queue.writeBuffer(
        this.debrisInstanceBuffer,
        0,
        frame.debrisData.buffer,
        frame.debrisData.byteOffset,
        debrisCount * 16 * 4,
      );
    }
    if (particlesCount > 0) {
      this.device.queue.writeBuffer(
        this.debrisInstanceBuffer,
        debrisCount * 16 * 4,
        frame.particlesData.buffer,
        frame.particlesData.byteOffset,
        particlesCount * 16 * 4,
      );
    }

    // Build & upload overlay lines (target highlight + beacon + acoustic rays + chunk/city/physics debug)
    const lineVerts = buildOverlayLines(this.lineScratch, {
      targetVoxel: frame.targetVoxel,
      beaconPos: frame.beaconPos,
      audioVisSegments: frame.audioVisSegments,
      showAudioVis: frame.showAudioVis,
      showChunkBounds: frame.showChunkBounds,
      showCityBlocks: frame.showCityBlocks,
      showPhysicsBoxes: frame.showPhysicsBoxes,
      originCx: frame.originCx,
      originCz: frame.originCz,
      chunkLods: frame.chunkLods,
      debrisData: frame.debrisData,
      debrisCount,
    });
    if (lineVerts > 0) {
      this.device.queue.writeBuffer(
        this.lineVertexBuffer,
        0,
        this.lineScratch.buffer,
        this.lineScratch.byteOffset,
        lineVerts * 7 * 4,
      );
    }

    const encoder = this.device.createCommandEncoder();
    const colorView = this.context.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: 0.62, g: 0.76, b: 0.88, a: 1.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    // 1. Procedural Sky Pass
    pass.setPipeline(this.skyPipeline);
    pass.setBindGroup(0, this.skyBindGroup);
    pass.draw(3, 1, 0, 0);

    // 2. Ray-Traced Zero-Texture Voxel 3D Octree Bricks Pass (8x9x8 = 576 bricks, culled by 3D distance!)
    pass.setPipeline(this.voxelPipeline);
    pass.setBindGroup(0, this.voxelBindGroup);
    const nearCullR = viewDist + 8.0;
    for (const c of this.chunks) {
      if (c.buffer && c.vertexCount > 0) {
        const d3 = Math.hypot(
          c.cx * 3.2 + 1.6 - frame.eyeX,
          c.cy * 3.2 + 1.6 - frame.eyeY,
          c.cz * 3.2 + 1.6 - frame.eyeZ,
        );
        if (d3 <= nearCullR) {
          pass.setVertexBuffer(0, c.buffer);
          pass.draw(c.vertexCount, 1, 0, 0);
        }
      }
    }
    // 2b. Far-Horizon Procedural Clipmap Blocks (3 tiers: 32m Mid-High, 32m Far, 64m Ultra-Far out to 640m!)
    if (frame.settings.farHorizonEnabled && this.farBlocks.size > 0) {
      const farCullR = viewDist + 64.0;
      for (const fb of this.farBlocks.values()) {
        if (fb.buffer && fb.vertexCount > 0) {
          const span = fb.tier >= 2 ? 64 : 32;
          const d = Math.hypot(fb.bx * span + span * 0.5 - frame.eyeX, fb.bz * span + span * 0.5 - frame.eyeZ);
          if (d <= farCullR) {
            pass.setVertexBuffer(0, fb.buffer);
            pass.draw(fb.vertexCount, 1, 0, 0);
          }
        }
      }
    }

    // 3. Dynamic Physics Debris & Zero-Texture Particles Pass
    if (totalInstances > 0) {
      pass.setPipeline(this.debrisPipeline);
      pass.setBindGroup(0, this.debrisBindGroup);
      pass.setVertexBuffer(0, this.unitCubeBuffer);
      pass.setVertexBuffer(1, this.debrisInstanceBuffer);
      pass.draw(36, totalInstances, 0, 0);
    }

    // 4. Target Reticle Box & Live Acoustic Ray Visualizer Pass
    if (lineVerts > 0) {
      pass.setPipeline(this.linesPipeline);
      pass.setBindGroup(0, this.linesBindGroup);
      pass.setVertexBuffer(0, this.lineVertexBuffer);
      pass.draw(lineVerts, 1, 0, 0);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  public scheduleNextFrame(cb: () => void): number {
    return requestAnimationFrame(cb);
  }

  public cancelScheduledFrame(handle: number): void {
    cancelAnimationFrame(handle);
  }

  public dispose(): void {
    this.depthTexture?.destroy();
    this.frameUniformBuffer.destroy();
    this.skyUniformBuffer.destroy();
    this.voxelStorageBuffer.destroy();
    this.unitCubeBuffer.destroy();
    this.debrisInstanceBuffer.destroy();
    this.lineVertexBuffer.destroy();
    for (const c of this.chunks) {
      c.buffer?.destroy();
    }
    for (const fb of this.farBlocks.values()) {
      fb.buffer?.destroy();
    }
    this.farBlocks.clear();
    this.device.destroy();
  }
}
