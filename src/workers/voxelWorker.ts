// Multithreaded Web Worker executing compiled Rust WASM for parallel chunk meshing & ray-traced acoustics
// Reads live destructible voxel data directly from SharedArrayBuffer when Cross-Origin Isolated!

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
};

type SyncSnapshotMsg = {
  type: 'sync_snapshot';
  voxels: Uint8Array;
  seed: number;
};

type MeshJobMsg = {
  type: 'mesh_chunks';
  jobId: number;
  chunks: Array<{ cx: number; cz: number }>;
  sunX: number;
  sunY: number;
  sunZ: number;
  bakeRtShadows: boolean;
  shadowMaxDist: number;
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

type WorkerInMsg = InitMsg | SyncSnapshotMsg | MeshJobMsg | AudioTraceMsg;

function ensureWorldSynced(seed?: number) {
  if (!wasm) return;
  if (typeof seed === 'number') {
    wasm.set_world_seed(seed);
  }
  if (sharedVoxels && controlAtomics) {
    const version = Atomics.load(controlAtomics, 0);
    if (version !== lastSyncedVersion) {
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
    const ptr = wasm.get_world_ptr();
    const len = wasm.get_world_len();
    const dst = new Uint8Array(wasm.memory.buffer, ptr, len);
    dst.set(msg.voxels.subarray(0, len));
    return;
  }

  if (msg.type === 'mesh_chunks') {
    ensureWorldSynced(msg.seed);
    const results: Array<{ cx: number; cz: number; vertexCount: number; data: Float32Array }> = [];
    const transferables: ArrayBuffer[] = [];

    for (const c of msg.chunks) {
      const vertCount = wasm.mesh_chunk(
        c.cx,
        c.cz,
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
      results.push({ cx: c.cx, cz: c.cz, vertexCount: vertCount, data: copy });
      transferables.push(copy.buffer);
    }

    (self as unknown as Worker).postMessage(
      { type: 'mesh_result', jobId: msg.jobId, results },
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
