// Multithreaded Web Worker Pool backed by SharedArrayBuffer (with seamless fallback when non-isolated)

import type { LodLevel } from './settings';

export interface ChunkMeshJob {
  cx: number;
  cy?: number;
  cz: number;
  slot: number;
  lod: LodLevel;
}

export interface ChunkMeshResult {
  cx: number;
  cy?: number;
  cz: number;
  slot: number;
  lod: LodLevel;
  vertexCount: number;
  data: Float32Array;
}

export interface FarBlockMeshJob {
  key: string;
  bx: number;
  bz: number;
  tier: 0 | 1 | 2;
}

export interface FarBlockMeshResult {
  key: string;
  bx: number;
  bz: number;
  tier: 0 | 1 | 2;
  vertexCount: number;
  data: Float32Array;
}

export interface AudioTraceResult {
  metrics: Float32Array;
  visSegments: Float32Array;
}

export class VoxelWorkerPool {
  private workers: Worker[] = [];
  private wasmBytes: ArrayBuffer;
  private worldLen: number;
  private seed: number;
  private originCx = -3;
  private originCz = -3;
  public readonly usingSharedArrayBuffer: boolean;
  private sharedWorldBuffer: SharedArrayBuffer | null = null;
  private sharedWorldView: Uint8Array | null = null;
  private controlBuffer: SharedArrayBuffer | null = null;
  private controlAtomics: Int32Array | null = null;

  private nextJobId = 1;
  private pendingMesh = new Map<number, (res: ChunkMeshResult[]) => void>();
  private pendingFar = new Map<number, (res: FarBlockMeshResult[]) => void>();
  private pendingAudio = new Map<number, (res: AudioTraceResult) => void>();
  private rrCursor = 0;

  constructor(wasmBytes: ArrayBuffer, worldLen: number, seed: number) {
    this.wasmBytes = wasmBytes;
    this.worldLen = worldLen;
    this.seed = seed;
    this.usingSharedArrayBuffer =
      typeof SharedArrayBuffer !== 'undefined' &&
      typeof self !== 'undefined' &&
      Boolean((self as unknown as { crossOriginIsolated?: boolean }).crossOriginIsolated);

    if (this.usingSharedArrayBuffer) {
      this.sharedWorldBuffer = new SharedArrayBuffer(worldLen);
      this.sharedWorldView = new Uint8Array(this.sharedWorldBuffer);
      this.controlBuffer = new SharedArrayBuffer(64);
      this.controlAtomics = new Int32Array(this.controlBuffer);
    }
  }

  public get threadCount(): number {
    return this.workers.length;
  }

  public async setThreadCount(
    count: number,
    currentVoxels: Uint8Array,
    seed: number,
    originCx = -3,
    originCz = -3,
  ): Promise<void> {
    const target = Math.max(1, Math.min(8, Math.floor(count)));
    this.seed = seed;
    this.originCx = originCx;
    this.originCz = originCz;
    this.syncWorld(currentVoxels, seed, originCx, originCz);

    if (this.workers.length === target) {
      return;
    }

    // Tear down excess workers
    while (this.workers.length > target) {
      const w = this.workers.pop();
      w?.terminate();
    }

    // Spawn additional workers
    const readyPromises: Promise<void>[] = [];
    while (this.workers.length < target) {
      const worker = new Worker(new URL('../workers/voxelWorker.ts', import.meta.url), {
        type: 'module',
      });
      const ready = new Promise<void>((resolve) => {
        const onMsg = (ev: MessageEvent) => {
          const data = ev.data;
          if (data.type === 'ready') {
            resolve();
            return;
          }
          if (data.type === 'mesh_result') {
            const cb = this.pendingMesh.get(data.jobId);
            if (cb) {
              this.pendingMesh.delete(data.jobId);
              cb(data.results);
            }
          } else if (data.type === 'far_result') {
            const cb = this.pendingFar.get(data.jobId);
            if (cb) {
              this.pendingFar.delete(data.jobId);
              cb(data.results);
            }
          } else if (data.type === 'audio_result') {
            const cb = this.pendingAudio.get(data.jobId);
            if (cb) {
              this.pendingAudio.delete(data.jobId);
              cb({ metrics: data.metrics, visSegments: data.visSegments });
            }
          }
        };
        worker.onmessage = onMsg;
      });

      worker.postMessage({
        type: 'init',
        wasmBytes: this.wasmBytes,
        sharedWorldBuffer: this.sharedWorldBuffer,
        controlBuffer: this.controlBuffer,
        seed: this.seed,
        originCx: this.originCx,
        originCz: this.originCz,
      });

      if (!this.usingSharedArrayBuffer) {
        const snap = new Uint8Array(currentVoxels);
        worker.postMessage(
          { type: 'sync_snapshot', voxels: snap, seed: this.seed, originCx: this.originCx, originCz: this.originCz },
          [snap.buffer],
        );
      }

      this.workers.push(worker);
      readyPromises.push(ready);
    }

    await Promise.all(readyPromises);
  }

  public syncWorld(voxels: Uint8Array, seed: number, originCx = this.originCx, originCz = this.originCz): void {
    this.seed = seed;
    this.originCx = originCx;
    this.originCz = originCz;
    if (this.usingSharedArrayBuffer && this.sharedWorldView && this.controlAtomics) {
      this.sharedWorldView.set(voxels.subarray(0, this.worldLen));
      Atomics.store(this.controlAtomics, 1, originCx);
      Atomics.store(this.controlAtomics, 2, originCz);
      Atomics.add(this.controlAtomics, 0, 1);
    } else {
      for (const w of this.workers) {
        const snap = new Uint8Array(voxels);
        w.postMessage({ type: 'sync_snapshot', voxels: snap, seed, originCx, originCz }, [snap.buffer]);
      }
    }
  }

  public async meshChunksParallel(
    chunks: ChunkMeshJob[],
    sunX: number,
    sunY: number,
    sunZ: number,
    bakeRtShadows: boolean,
    shadowMaxDist: number,
    terrainSmooth = 1.0,
  ): Promise<ChunkMeshResult[]> {
    if (chunks.length === 0 || this.workers.length === 0) {
      return [];
    }

    const n = Math.min(this.workers.length, chunks.length);
    const buckets: ChunkMeshJob[][] = Array.from({ length: n }, () => []);
    for (let i = 0; i < chunks.length; i++) {
      buckets[i % n].push(chunks[i]);
    }

    const promises = buckets.map((bucket, idx) => {
      const worker = this.workers[(this.rrCursor + idx) % this.workers.length];
      const jobId = this.nextJobId++;
      return new Promise<ChunkMeshResult[]>((resolve) => {
        this.pendingMesh.set(jobId, resolve);
        worker.postMessage({
          type: 'mesh_chunks',
          jobId,
          chunks: bucket,
          sunX,
          sunY,
          sunZ,
          bakeRtShadows,
          shadowMaxDist,
          terrainSmooth,
          seed: this.seed,
        });
      });
    });

    this.rrCursor = (this.rrCursor + n) % this.workers.length;
    const nested = await Promise.all(promises);
    return nested.flat();
  }

  public async meshFarBlocksParallel(blocks: FarBlockMeshJob[]): Promise<FarBlockMeshResult[]> {
    if (blocks.length === 0 || this.workers.length === 0) {
      return [];
    }
    const n = Math.min(this.workers.length, blocks.length);
    const buckets: FarBlockMeshJob[][] = Array.from({ length: n }, () => []);
    for (let i = 0; i < blocks.length; i++) {
      buckets[i % n].push(blocks[i]);
    }
    const promises = buckets.map((bucket, idx) => {
      const worker = this.workers[(this.rrCursor + idx) % this.workers.length];
      const jobId = this.nextJobId++;
      return new Promise<FarBlockMeshResult[]>((resolve) => {
        this.pendingFar.set(jobId, resolve);
        worker.postMessage({
          type: 'mesh_far_blocks',
          jobId,
          blocks: bucket,
          seed: this.seed,
        });
      });
    });
    this.rrCursor = (this.rrCursor + n) % this.workers.length;
    const nested = await Promise.all(promises);
    return nested.flat();
  }

  public traceAudioAsync(
    lx: number, ly: number, lz: number,
    yaw: number,
    sx: number, sy: number, sz: number,
    rayCount: number,
    maxBounces: number,
  ): Promise<AudioTraceResult> {
    const worker = this.workers[this.workers.length - 1];
    const jobId = this.nextJobId++;
    return new Promise<AudioTraceResult>((resolve) => {
      this.pendingAudio.set(jobId, resolve);
      worker.postMessage({
        type: 'trace_audio',
        jobId,
        lx, ly, lz,
        yaw,
        sx, sy, sz,
        rayCount,
        maxBounces,
      });
    });
  }

  public dispose(): void {
    for (const w of this.workers) {
      w.terminate();
    }
    this.workers = [];
    this.pendingMesh.clear();
    this.pendingFar.clear();
    this.pendingAudio.clear();
  }
}
