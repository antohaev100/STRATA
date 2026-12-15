import type { EngineSettings } from './settings';
import type { ChunkMeshResult } from './workerPool';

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
  debrisData: Float32Array;
  debrisCount: number;
  targetVoxel: [number, number, number] | null;
  audioVisSegments: Float32Array | null;
  showAudioVis: boolean;
}

export interface StrataRenderer {
  readonly backend: RendererBackend;
  readonly isSoftware: boolean;
  readonly needsCpuShadowBake: boolean;
  resize(cssWidth: number, cssHeight: number, resolutionScale: number): void;
  uploadVoxelGrid(voxels: Uint8Array): void;
  uploadChunkMeshes(chunks: ChunkMeshResult[]): void;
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

// Build line vertices [x, y, z, r, g, b, a] for target voxel highlight box + acoustic rays
export function buildOverlayLines(
  out: Float32Array,
  targetVoxel: [number, number, number] | null,
  beaconPos: [number, number, number],
  audioVisSegments: Float32Array | null,
  showAudioVis: boolean,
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

  // Target voxel wireframe highlight
  if (targetVoxel) {
    const pad = 0.015;
    const x0 = targetVoxel[0] - pad;
    const y0 = targetVoxel[1] - pad;
    const z0 = targetVoxel[2] - pad;
    const x1 = targetVoxel[0] + 1 + pad;
    const y1 = targetVoxel[1] + 1 + pad;
    const z1 = targetVoxel[2] + 1 + pad;
    const r = 1.0, g = 0.94, b = 0.78, a = 0.92;
    // Bottom square
    pushSeg(x0, y0, z0, x1, y0, z0, r, g, b, a);
    pushSeg(x1, y0, z0, x1, y0, z1, r, g, b, a);
    pushSeg(x1, y0, z1, x0, y0, z1, r, g, b, a);
    pushSeg(x0, y0, z1, x0, y0, z0, r, g, b, a);
    // Top square
    pushSeg(x0, y1, z0, x1, y1, z0, r, g, b, a);
    pushSeg(x1, y1, z0, x1, y1, z1, r, g, b, a);
    pushSeg(x1, y1, z1, x0, y1, z1, r, g, b, a);
    pushSeg(x0, y1, z1, x0, y1, z0, r, g, b, a);
    // Pillars
    pushSeg(x0, y0, z0, x0, y1, z0, r, g, b, a);
    pushSeg(x1, y0, z0, x1, y1, z0, r, g, b, a);
    pushSeg(x1, y0, z1, x1, y1, z1, r, g, b, a);
    pushSeg(x0, y0, z1, x0, y1, z1, r, g, b, a);
  }

  // Acoustic beacon diamond marker
  {
    const bx = beaconPos[0], by = beaconPos[1], bz = beaconPos[2], s = 0.42;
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

  // Live Rust 3D DDA Acoustic Ray-Traced Bounce Paths
  if (showAudioVis && audioVisSegments && audioVisSegments.length >= 8) {
    const segCount = Math.floor(audioVisSegments.length / 8);
    for (let i = 0; i < segCount; i++) {
      const o = i * 8;
      const energy = audioVisSegments[o + 6];
      const bounce = audioVisSegments[o + 7];
      // First bounce = warm amber, later bounces = cool turquoise acoustic echo
      const r = bounce < 0.5 ? 1.0 : 0.25;
      const g = bounce < 0.5 ? 0.78 : 0.88;
      const b = bounce < 0.5 ? 0.30 : 0.92;
      const a = Math.max(0.2, Math.min(0.9, energy));
      pushSeg(
        audioVisSegments[o], audioVisSegments[o + 1], audioVisSegments[o + 2],
        audioVisSegments[o + 3], audioVisSegments[o + 4], audioVisSegments[o + 5],
        r, g, b, a,
      );
    }
  }

  return cursor;
}
