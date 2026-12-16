// Multithreaded Web Worker executing compiled Rust WASM for parallel chunk meshing & ray-traced acoustics
// Reads live destructible voxel data directly from SharedArrayBuffer when Cross-Origin Isolated!

import type { LodLevel } from '../engine/settings';
import type { StrataWasmExports } from '../engine/wasmBridge';

let wasm: StrataWasmExports | null = null;
let sharedVoxels: Uint8Array | null = null;
let lastSyncedVersion = -1;
let controlAtomics: Int32Array | null = null;

type InitMsg = {
  type: 'init';
  wasmBytes: ArrayBuffer;
  sharedWorldBuffer: SharedArrayBuffer | null;
  controlBuffer: SharedArrayBuffer | null;
  seed: number;
  originCx?: number;
  originCz?: number;
};

type SyncSnapshotMsg = {
  type: 'sync_snapshot';
  voxels: Uint8Array;
  seed: number;
  originCx?: number;
  originCz?: number;
};

type MeshJobMsg = {
  type: 'mesh_chunks';
  jobId: number;
  chunks: Array<{ cx: number; cy?: number; cz: number; slot: number; lod: LodLevel }>;
  sunX: number;
  sunY: number;
  sunZ: number;
  bakeRtShadows: boolean;
  shadowMaxDist: number;
  terrainSmooth?: number;
  seed: number;
};

type FarBlocksJobMsg = {
  type: 'mesh_far_blocks';
  jobId: number;
  blocks: Array<{ key: string; bx: number; bz: number; tier: 0 | 1 | 2 }>;
  seed: number;
};

type AudioTraceMsg = {
  type: 'trace_audio';
  jobId: number;
  lx: number; ly: number; lz: number;
  yaw: number;
  sx: number; sy: number; sz: number;
  rayCount: number;
  maxBounces: number;
};

type WorkerInMsg = InitMsg | SyncSnapshotMsg | MeshJobMsg | FarBlocksJobMsg | AudioTraceMsg;

function ensureWorldSynced(seed?: number) {
  if (!wasm) return;
  if (typeof seed === 'number') {
    wasm.set_world_seed(seed);
  }
  if (sharedVoxels && controlAtomics) {
    const version = Atomics.load(controlAtomics, 0);
    if (version !== lastSyncedVersion) {
      const originCx = Atomics.load(controlAtomics, 1);
      const originCz = Atomics.load(controlAtomics, 2);
      wasm.set_world_origin(originCx, originCz);
      const ptr = wasm.get_world_ptr();
      const len = wasm.get_world_len();
      const dst = new Uint8Array(wasm.memory.buffer, ptr, len);
      dst.set(sharedVoxels);
      lastSyncedVersion = version;
    }
  }
}

self.onmessage = async (ev: MessageEvent<WorkerInMsg>) => {
  const msg = ev.data;

  if (msg.type === 'init') {
    const { instance } = await WebAssembly.instantiate(msg.wasmBytes, {});
    wasm = instance.exports as unknown as StrataWasmExports;
    wasm.init_world(msg.seed);
    if (typeof msg.originCx === 'number' && typeof msg.originCz === 'number') {
      wasm.set_world_origin(msg.originCx, msg.originCz);
    }
    if (msg.sharedWorldBuffer && msg.controlBuffer) {
      sharedVoxels = new Uint8Array(msg.sharedWorldBuffer);
      controlAtomics = new Int32Array(msg.controlBuffer);
      lastSyncedVersion = -1;
      ensureWorldSynced(msg.seed);
    }
    self.postMessage({ type: 'ready' });
    return;
  }

  if (!wasm) return;

  if (msg.type === 'sync_snapshot') {
    wasm.set_world_seed(msg.seed);
    if (typeof msg.originCx === 'number' && typeof msg.originCz === 'number') {
      wasm.set_world_origin(msg.originCx, msg.originCz);
    }
    const ptr = wasm.get_world_ptr();
    const len = wasm.get_world_len();
    const dst = new Uint8Array(wasm.memory.buffer, ptr, len);
    dst.set(msg.voxels.subarray(0, len));
    return;
  }

  if (msg.type === 'mesh_chunks') {
    ensureWorldSynced(msg.seed);
    const results: Array<{ cx: number; cy?: number; cz: number; slot: number; lod: LodLevel; vertexCount: number; data: Float32Array }> = [];
    const transferables: ArrayBuffer[] = [];

    for (const c of msg.chunks) {
      const lod = c.lod ?? 0;
      const smooth = typeof msg.terrainSmooth === 'number' ? msg.terrainSmooth : 1.0;
      const vertCount =
        typeof c.cy === 'number'
          ? wasm.mesh_brick_hybrid(
              c.cx,
              c.cy,
              c.cz,
              lod,
              smooth,
              msg.sunX,
              msg.sunY,
              msg.sunZ,
              msg.bakeRtShadows ? 1 : 0,
              msg.shadowMaxDist,
            )
          : wasm.mesh_chunk_hybrid(
              c.cx,
              c.cz,
              lod,
              smooth,
              msg.sunX,
              msg.sunY,
              msg.sunZ,
              msg.bakeRtShadows ? 1 : 0,
              msg.shadowMaxDist,
            );
      const floatLen = wasm.get_mesh_float_len();
      const ptr = wasm.get_mesh_ptr();
      const view = new Float32Array(wasm.memory.buffer, ptr, floatLen);
      const copy = new Float32Array(floatLen);
      copy.set(view);
      results.push({ cx: c.cx, cy: c.cy, cz: c.cz, slot: c.slot, lod, vertexCount: vertCount, data: copy });
      transferables.push(copy.buffer);
    }

    (self as unknown as Worker).postMessage(
      { type: 'mesh_result', jobId: msg.jobId, results },
      transferables,
    );
    return;
  }

  if (msg.type === 'mesh_far_blocks') {
    wasm.set_world_seed(msg.seed);
    const results: Array<{ key: string; bx: number; bz: number; tier: 0 | 1 | 2; vertexCount: number; data: Float32Array }> = [];
    const transferables: ArrayBuffer[] = [];
    for (const b of msg.blocks) {
      const tier = b.tier ?? 1;
      const vertCount = wasm.mesh_far_block_lod(b.bx, b.bz, tier);
      const floatLen = wasm.get_mesh_float_len();
      const ptr = wasm.get_mesh_ptr();
      const view = new Float32Array(wasm.memory.buffer, ptr, floatLen);
      const copy = new Float32Array(floatLen);
      copy.set(view);
      results.push({ key: b.key, bx: b.bx, bz: b.bz, tier, vertexCount: vertCount, data: copy });
      transferables.push(copy.buffer);
    }
    (self as unknown as Worker).postMessage(
      { type: 'far_result', jobId: msg.jobId, results },
      transferables,
    );
    return;
  }

  if (msg.type === 'trace_audio') {
    ensureWorldSynced();
    const metricsLen = wasm.trace_audio_rays(
      msg.lx, msg.ly, msg.lz,
      msg.yaw,
      msg.sx, msg.sy, msg.sz,
      msg.rayCount,
      msg.maxBounces,
    );
    const mPtr = wasm.get_audio_metrics_ptr();
    const metrics = new Float32Array(metricsLen);
    metrics.set(new Float32Array(wasm.memory.buffer, mPtr, metricsLen));

    const visCount = Math.floor(metrics[26] || 0);
    const visLen = visCount * 8;
    const vPtr = wasm.get_audio_vis_ptr();
    const visSegments = new Float32Array(visLen);
    if (visLen > 0) {
      visSegments.set(new Float32Array(wasm.memory.buffer, vPtr, visLen));
    }

    (self as unknown as Worker).postMessage(
      { type: 'audio_result', jobId: msg.jobId, metrics, visSegments },
      [metrics.buffer, visSegments.buffer],
    );
  }
};
