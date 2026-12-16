// Ambient WebGPU TypeScript definitions for strict static compilation

type GPUTextureFormat = string;

interface GPU {
  requestAdapter(options?: { powerPreference?: 'low-power' | 'high-performance' }): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPUAdapterInfo {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

interface GPUAdapter {
  readonly info?: GPUAdapterInfo;
  readonly isFallbackAdapter?: boolean;
  requestDevice(): Promise<GPUDevice>;
}

interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: BufferSource, dataOffset?: number, size?: number): void;
  submit(commandBuffers: GPUCommandBuffer[]): void;
}

interface GPUBuffer {
  destroy(): void;
}

interface GPUTextureView {}

interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}

interface GPUShaderModule {}
interface GPUBindGroupLayout {}
interface GPUBindGroup {}

interface GPURenderPipeline {
  getBindGroupLayout(index: number): GPUBindGroupLayout;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer): void;
  draw(vertexCount: number, instanceCount?: number, firstVertex?: number, firstInstance?: number): void;
  end(): void;
}

interface GPUCommandBuffer {}

interface GPUCommandEncoder {
  beginRenderPass(descriptor: unknown): GPURenderPassEncoder;
  finish(): GPUCommandBuffer;
}

interface GPUDevice {
  queue: GPUQueue;
  createBuffer(descriptor: { size: number; usage: number }): GPUBuffer;
  createTexture(descriptor: { size: [number, number]; format: GPUTextureFormat; usage: number }): GPUTexture;
  createShaderModule(descriptor: { code: string }): GPUShaderModule;
  createRenderPipeline(descriptor: unknown): GPURenderPipeline;
  createBindGroup(descriptor: {
    layout: GPUBindGroupLayout;
    entries: Array<{ binding: number; resource: { buffer: GPUBuffer } }>;
  }): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
  destroy(): void;
}

interface GPUCanvasContext {
  configure(configuration: { device: GPUDevice; format: GPUTextureFormat; alphaMode?: 'opaque' | 'premultiplied' }): void;
  getCurrentTexture(): GPUTexture;
}

declare const GPUBufferUsage: {
  readonly COPY_DST: number;
  readonly VERTEX: number;
  readonly UNIFORM: number;
  readonly STORAGE: number;
};

declare const GPUTextureUsage: {
  readonly RENDER_ATTACHMENT: number;
};
