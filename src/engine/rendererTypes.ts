import type { EngineSettings } from './settings';
import type { ChunkMeshResult, FarBlockMeshResult } from './workerPool';

export type RendererBackend = 'WebGPU (WGSL Ray-Traced)' | 'WebGL2 (Vertex-RT Fallback)';

export interface RenderFrameInput {
  eyeX: number;
  eyeY: number;
  eyeZ: number;
  targetX: number;
  targetY: number;
  targetZ: number;
  time: number;
  settings: EngineSettings;
  sunDir: [number, number, number];
  beaconPos: [number, number, number];
  worldOriginM: [number, number];
  originCx: number;
  originCz: number;
  chunkLods: Uint8Array;
  debrisData: Float32Array;
  debrisCount: number;
  particlesData: Float32Array;
  particlesCount: number;
  targetVoxel: [number, number, number] | null;
  audioVisSegments: Float32Array | null;
  showAudioVis: boolean;
  showChunkBounds: boolean;
  showCityBlocks: boolean;
  showPhysicsBoxes: boolean;
}

export interface StrataRenderer {
  readonly backend: RendererBackend;
  readonly gpuLabel: string;
  readonly isSoftware: boolean;
  readonly needsCpuShadowBake: boolean;
  resize(cssWidth: number, cssHeight: number, resolutionScale: number): void;
  uploadVoxelGrid(voxels: Uint8Array): void;
  uploadChunkMeshes(chunks: ChunkMeshResult[]): void;
  uploadFarBlockMeshes(blocks: FarBlockMeshResult[], keepKeys: Set<string>): void;
  render(frame: RenderFrameInput): void;
  scheduleNextFrame(cb: () => void): number;
  cancelScheduledFrame(handle: number): void;
  dispose(): void;
}

// Unit cube (centered at origin, half-extent 0.5) for instanced rigid-body voxel debris
// 36 vertices x 6 floats [px, py, pz, nx, ny, nz]
export function createUnitCubeGeometry(): Float32Array {
  const faces: Array<{ n: [number, number, number]; v: Array<[number, number, number]> }> = [
    { n: [1, 0, 0], v: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
    { n: [-1, 0, 0], v: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, 1, 0], v: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
    { n: [0, -1, 0], v: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
    { n: [0, 0, 1], v: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    { n: [0, 0, -1], v: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
  ];
  const out = new Float32Array(36 * 6);
  let p = 0;
  const idx = [0, 1, 2, 0, 2, 3];
  for (const f of faces) {
    for (const i of idx) {
      out[p++] = f.v[i][0];
      out[p++] = f.v[i][1];
      out[p++] = f.v[i][2];
      out[p++] = f.n[0];
      out[p++] = f.n[1];
      out[p++] = f.n[2];
    }
  }
  return out;
}

export interface OverlayLineOptions {
  targetVoxel: [number, number, number] | null;
  beaconPos: [number, number, number];
  audioVisSegments: Float32Array | null;
  showAudioVis: boolean;
  showChunkBounds: boolean;
  showCityBlocks: boolean;
  showPhysicsBoxes: boolean;
  originCx: number;
  originCz: number;
  chunkLods: Uint8Array;
  debrisData: Float32Array;
  debrisCount: number;
}

// Build line vertices [x, y, z, r, g, b, a] for target voxel highlight, acoustic rays, chunk/LOD grid, city blocks & physics boxes
export function buildOverlayLines(
  out: Float32Array,
  opts: OverlayLineOptions,
): number {
  let cursor = 0;
  const maxVerts = Math.floor(out.length / 7);

  const pushSeg = (
    x0: number, y0: number, z0: number,
    x1: number, y1: number, z1: number,
    r: number, g: number, b: number, a: number,
  ) => {
    if (cursor + 2 > maxVerts) return;
    let o = cursor * 7;
    out[o++] = x0; out[o++] = y0; out[o++] = z0;
    out[o++] = r; out[o++] = g; out[o++] = b; out[o++] = a;
    out[o++] = x1; out[o++] = y1; out[o++] = z1;
    out[o++] = r; out[o++] = g; out[o++] = b; out[o++] = a;
    cursor += 2;
  };

  const pushBox = (
    x0: number, y0: number, z0: number,
    x1: number, y1: number, z1: number,
    r: number, g: number, b: number, a: number,
  ) => {
    pushSeg(x0, y0, z0, x1, y0, z0, r, g, b, a);
    pushSeg(x1, y0, z0, x1, y0, z1, r, g, b, a);
    pushSeg(x1, y0, z1, x0, y0, z1, r, g, b, a);
    pushSeg(x0, y0, z1, x0, y0, z0, r, g, b, a);
    pushSeg(x0, y1, z0, x1, y1, z0, r, g, b, a);
    pushSeg(x1, y1, z0, x1, y1, z1, r, g, b, a);
    pushSeg(x1, y1, z1, x0, y1, z1, r, g, b, a);
    pushSeg(x0, y1, z1, x0, y1, z0, r, g, b, a);
    pushSeg(x0, y0, z0, x0, y1, z0, r, g, b, a);
    pushSeg(x1, y0, z0, x1, y1, z0, r, g, b, a);
    pushSeg(x1, y0, z1, x1, y1, z1, r, g, b, a);
    pushSeg(x0, y0, z1, x0, y1, z1, r, g, b, a);
  };

  // 1. Target 10cm micro-voxel wireframe highlight (0.1m scale)
  if (opts.targetVoxel) {
    const s = 0.1;
    const pad = 0.006;
    pushBox(
      opts.targetVoxel[0] * s - pad,
      opts.targetVoxel[1] * s - pad,
      opts.targetVoxel[2] * s - pad,
      (opts.targetVoxel[0] + 1) * s + pad,
      (opts.targetVoxel[1] + 1) * s + pad,
      (opts.targetVoxel[2] + 1) * s + pad,
      1.0, 0.94, 0.78, 0.92,
    );
  }

  // 2. Acoustic beacon diamond marker
  {
    const [bx, by, bz] = opts.beaconPos;
    const s = 0.42;
    const r = 1.0, g = 0.72, b = 0.25, a = 0.95;
    pushSeg(bx - s, by, bz, bx, by + s, bz, r, g, b, a);
    pushSeg(bx + s, by, bz, bx, by + s, bz, r, g, b, a);
    pushSeg(bx, by, bz - s, bx, by + s, bz, r, g, b, a);
    pushSeg(bx, by, bz + s, bx, by + s, bz, r, g, b, a);
    pushSeg(bx - s, by, bz, bx, by - s, bz, r, g, b, a);
    pushSeg(bx + s, by, bz, bx, by - s, bz, r, g, b, a);
    pushSeg(bx, by, bz - s, bx, by - s, bz, r, g, b, a);
    pushSeg(bx, by, bz + s, bx, by - s, bz, r, g, b, a);
  }

  // 3. Live Rust 3D DDA Acoustic Ray-Traced Bounce Paths
  if (opts.showAudioVis && opts.audioVisSegments && opts.audioVisSegments.length >= 8) {
    const segCount = Math.floor(opts.audioVisSegments.length / 8);
    for (let i = 0; i < segCount; i++) {
      const o = i * 8;
      const energy = opts.audioVisSegments[o + 6];
      const bounce = opts.audioVisSegments[o + 7];
      const r = bounce < 0.5 ? 1.0 : 0.25;
      const g = bounce < 0.5 ? 0.78 : 0.88;
      const b = bounce < 0.5 ? 0.30 : 0.92;
      const a = Math.max(0.2, Math.min(0.9, energy));
      pushSeg(
        opts.audioVisSegments[o], opts.audioVisSegments[o + 1], opts.audioVisSegments[o + 2],
        opts.audioVisSegments[o + 3], opts.audioVisSegments[o + 4], opts.audioVisSegments[o + 5],
        r, g, b, a,
      );
    }
  }

  // 4. Streaming 3.2m Chunk & 6-Tier Vertex LOD Bounds (color-coded: LOD0=green .. LOD5=magenta)
  if (opts.showChunkBounds) {
    const lodColors: Array<[number, number, number]> = [
      [0.24, 0.94, 0.54], // LOD 0 (10 cm)
      [0.32, 0.80, 0.98], // LOD 1 (20 cm)
      [0.58, 0.68, 0.98], // LOD 2 (40 cm)
      [0.98, 0.78, 0.24], // LOD 3 (80 cm)
      [0.96, 0.44, 0.26], // LOD 4 (1.6 m)
      [0.90, 0.30, 0.72], // LOD 5 (3.2 m)
    ];
    const yBase = 8.4;
    const yTop = 26.0;
    for (let dz = 0; dz < 8; dz++) {
      for (let dx = 0; dx < 8; dx++) {
        const cx = opts.originCx + dx;
        const cz = opts.originCz + dz;
        const sx = ((cx % 8) + 8) % 8;
        const sz = ((cz % 8) + 8) % 8;
        // Sample surface-level 3D octree brick (cy = 2 -> 6.4..9.6m) and upper brick (cy = 5 -> 16..19.2m)
        const lodLow = Math.min(5, opts.chunkLods[sx + sz * 8 + 2 * 64] ?? 0);
        const lodHigh = Math.min(5, opts.chunkLods[sx + sz * 8 + 5 * 64] ?? lodLow);
        const [r, g, b] = lodColors[lodLow];
        const [rh, gh, bh] = lodColors[lodHigh];
        const x0 = cx * 3.2 + 0.03;
        const z0 = cz * 3.2 + 0.03;
        const x1 = (cx + 1) * 3.2 - 0.03;
        const z1 = (cz + 1) * 3.2 - 0.03;
        pushSeg(x0, yBase, z0, x1, yBase, z0, r, g, b, 0.85);
        pushSeg(x1, yBase, z0, x1, yBase, z1, r, g, b, 0.85);
        pushSeg(x1, yBase, z1, x0, yBase, z1, r, g, b, 0.85);
        pushSeg(x0, yBase, z1, x0, yBase, z0, r, g, b, 0.85);
        // Upper 3D octree layer ring at y = 16.0m showing independent altitude LOD!
        pushSeg(x0, 16.0, z0, x1, 16.0, z0, rh, gh, bh, 0.50);
        pushSeg(x0, 16.0, z0, x0, 16.0, z1, rh, gh, bh, 0.50);
        pushSeg(x0, yBase, z0, x0, yTop, z0, r, g, b, 0.24);
      }
    }
    // Outer 25.6m x 25.6m active 10cm streaming portal frame
    const wx0 = opts.originCx * 3.2;
    const wz0 = opts.originCz * 3.2;
    const wx1 = wx0 + 25.6;
    const wz1 = wz0 + 25.6;
    pushSeg(wx0, yTop, wz0, wx1, yTop, wz0, 1.0, 0.96, 0.85, 0.75);
    pushSeg(wx1, yTop, wz0, wx1, yTop, wz1, 1.0, 0.96, 0.85, 0.75);
    pushSeg(wx1, yTop, wz1, wx0, yTop, wz1, 1.0, 0.96, 0.85, 0.75);
    pushSeg(wx0, yTop, wz1, wx0, yTop, wz0, 1.0, 0.96, 0.85, 0.75);
  }

  // 5. Procedural 32m x 32m City Block Grid Overlay
  if (opts.showCityBlocks) {
    const bx0 = Math.floor((opts.originCx * 3.2) / 32) - 1;
    const bz0 = Math.floor((opts.originCz * 3.2) / 32) - 1;
    const yGrid = 8.65;
    for (let bz = bz0; bz <= bz0 + 3; bz++) {
      for (let bx = bx0; bx <= bx0 + 3; bx++) {
        const x0 = bx * 32;
        const z0 = bz * 32;
        const x1 = x0 + 32;
        const z1 = z0 + 32;
        // Magenta-amber block boundary & road corridor inner edge (4m road)
        pushSeg(x0, yGrid, z0, x1, yGrid, z0, 0.92, 0.45, 0.95, 0.85);
        pushSeg(x0, yGrid, z0, x0, yGrid, z1, 0.92, 0.45, 0.95, 0.85);
        pushSeg(x0 + 4, yGrid, z0 + 4, x1, yGrid, z0 + 4, 0.95, 0.82, 0.35, 0.45);
        pushSeg(x0 + 4, yGrid, z0 + 4, x0 + 4, yGrid, z1, 0.95, 0.82, 0.35, 0.45);
      }
    }
  }

  // 6. Active Rigid-Body Physics Debris Bounding Boxes & Velocity Vectors
  if (opts.showPhysicsBoxes && opts.debrisCount > 0) {
    const cap = Math.min(opts.debrisCount, 96);
    for (let i = 0; i < cap; i++) {
      const o = i * 16;
      const x = opts.debrisData[o];
      const y = opts.debrisData[o + 1];
      const z = opts.debrisData[o + 2];
      const hs = Math.max(0.045, opts.debrisData[o + 3] * 0.55);
      const vx = opts.debrisData[o + 12];
      const vy = opts.debrisData[o + 13];
      const vz = opts.debrisData[o + 14];
      pushBox(x - hs, y - hs, z - hs, x + hs, y + hs, z + hs, 0.25, 0.95, 0.88, 0.85);
      // Velocity vector ray (scaled 0.18s ahead)
      pushSeg(x, y, z, x + vx * 0.18, y + vy * 0.18, z + vz * 0.18, 1.0, 0.45, 0.25, 0.92);
    }
  }

  return cursor;
}
