// TypeScript bridge wrapping our compiled Rust WebAssembly binary (public/strata_engine.wasm)

export interface StrataWasmExports {
  memory: WebAssembly.Memory;
  init_world: (seed: number) => number;
  get_world_ptr: () => number;
  get_world_len: () => number;
  set_world_seed: (seed: number) => void;
  get_origin_cx: () => number;
  get_origin_cz: () => number;
  set_world_origin: (cx: number, cz: number) => void;
  mesh_chunk: (
    cx: number,
    cz: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    bakeRtShadows: number,
    shadowMaxDist: number,
  ) => number;
  mesh_chunk_lod: (
    cx: number,
    cz: number,
    lod: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    bakeRtShadows: number,
    shadowMaxDist: number,
  ) => number;
  mesh_chunk_hybrid: (
    cx: number,
    cz: number,
    lod: number,
    terrainSmooth: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    bakeRtShadows: number,
    shadowMaxDist: number,
  ) => number;
  mesh_brick_hybrid: (
    cx: number,
    cy: number,
    cz: number,
    lod: number,
    terrainSmooth: number,
    sunX: number,
    sunY: number,
    sunZ: number,
    bakeRtShadows: number,
    shadowMaxDist: number,
  ) => number;
  mesh_far_block: (bx: number, bz: number) => number;
  mesh_far_block_lod: (bx: number, bz: number, tier: number) => number;
  sample_voxel_at: (x: number, y: number, z: number) => number;
  get_mesh_ptr: () => number;
  get_mesh_float_len: () => number;
  raycast_view: (
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number,
    maxDist: number,
  ) => number;
  get_raycast_ptr: () => number;
  edit_voxel: (x: number, y: number, z: number, mat: number) => number;
  detonate_at: (x: number, y: number, z: number, radius: number) => number;
  launch_boulder: (
    ox: number, oy: number, oz: number,
    dx: number, dy: number, dz: number,
    speed: number,
  ) => void;
  set_debris_cap: (cap: number) => void;
  set_particle_budget: (cap: number) => void;
  get_particles_ptr: () => number;
  get_particles_count: () => number;
  set_player_look: (yaw: number, pitch: number) => void;
  set_fly_mode: (enabled: number) => void;
  set_beacon_pos: (x: number, y: number, z: number) => void;
  step_simulation: (
    dt: number,
    moveFwd: number,
    moveRight: number,
    moveUp: number,
    jumpPressed: number,
    sprint: number,
  ) => number;
  get_player_ptr: () => number;
  get_debris_ptr: () => number;
  get_debris_count: () => number;
  get_impact_events_ptr: () => number;
  get_impact_events_count: () => number;
  take_dirty_chunk_mask_lo: () => number;
  take_dirty_chunk_mask_hi: () => number;
  trace_audio_rays: (
    lx: number, ly: number, lz: number,
    yaw: number,
    sx: number, sy: number, sz: number,
    rayCount: number,
    maxBounces: number,
  ) => number;
  get_audio_metrics_ptr: () => number;
  get_audio_vis_ptr: () => number;
  get_beacon_ptr: () => number;
}

export async function loadStrataWasm(wasmUrl = './strata_engine.wasm'): Promise<{
  exports: StrataWasmExports;
  wasmBytes: ArrayBuffer;
}> {
  const resp = await fetch(wasmUrl);
  if (!resp.ok) {
    throw new Error(`Failed to fetch Rust WASM module (${resp.status})`);
  }
  const wasmBytes = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  return {
    exports: instance.exports as unknown as StrataWasmExports,
    wasmBytes,
  };
}
