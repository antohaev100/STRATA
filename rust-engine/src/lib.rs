// Strata Rust -> WebAssembly (wasm32-unknown-unknown) Engine Entrypoint.
// Zero external dependencies; clean flat C-ABI exports usable from both Main Thread and SharedArrayBuffer Web Workers.

mod audio_rt;
mod mesher;
mod physics;
mod world;

use audio_rt::{AcousticSolver, AUDIO_METRICS_LEN};
use mesher::{
    mesh_brick_hybrid_into, mesh_chunk_hybrid_into, mesh_chunk_into, mesh_chunk_lod_into,
    mesh_far_block_into, mesh_far_block_lod_into,
};
use physics::{PhysicsWorld, MAX_PARTICLES};
use world::{
    is_solid, raycast_dda, World, MAT_AIR, MAT_BEDROCK, MAT_SLATE, VOXEL_SCALE, WORLD_VOL,
};

struct EngineState {
    world: World,
    physics: PhysicsWorld,
    audio: AcousticSolver,
    mesh_scratch: Vec<f32>,
    raycast_out: [f32; 8],
    player_out: [f32; 10],
}

static mut ENGINE: Option<EngineState> = None;

#[allow(static_mut_refs)]
fn state() -> &'static mut EngineState {
    unsafe {
        if ENGINE.is_none() {
            ENGINE = Some(EngineState {
                world: World::new(),
                physics: PhysicsWorld::new(),
                audio: AcousticSolver::new(),
                mesh_scratch: Vec::with_capacity(65536),
                raycast_out: [0.0; 8],
                player_out: [0.0; 10],
            });
        }
        ENGINE.as_mut().unwrap()
    }
}

#[no_mangle]
pub extern "C" fn init_world(seed: u32) -> u32 {
    let s = state();
    s.world.generate(seed);
    s.physics.reset(&s.world);
    s.world.total_solid
}

/// Sync raw voxel bytes copied from a SharedArrayBuffer into this worker's WASM world memory
#[no_mangle]
pub extern "C" fn get_world_ptr() -> *mut u8 {
    state().world.voxels.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn get_world_len() -> u32 {
    WORLD_VOL as u32
}

#[no_mangle]
pub extern "C" fn set_world_seed(seed: u32) {
    state().world.seed = seed;
}

#[no_mangle]
pub extern "C" fn get_origin_cx() -> i32 {
    state().world.origin_cx
}

#[no_mangle]
pub extern "C" fn get_origin_cz() -> i32 {
    state().world.origin_cz
}

#[no_mangle]
pub extern "C" fn set_world_origin(cx: i32, cz: i32) {
    let s = state();
    s.world.origin_cx = cx;
    s.world.origin_cz = cz;
}

#[no_mangle]
pub extern "C" fn mesh_chunk(
    cx: i32,
    cz: i32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: u32,
    shadow_max_dist: f32,
) -> u32 {
    let s = state();
    mesh_chunk_into(
        &s.world,
        cx,
        cz,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows != 0,
        shadow_max_dist,
        &mut s.mesh_scratch,
    ) as u32
}

#[no_mangle]
pub extern "C" fn mesh_chunk_lod(
    cx: i32,
    cz: i32,
    lod: u32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: u32,
    shadow_max_dist: f32,
) -> u32 {
    let s = state();
    mesh_chunk_lod_into(
        &s.world,
        cx,
        cz,
        lod,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows != 0,
        shadow_max_dist,
        &mut s.mesh_scratch,
    ) as u32
}

#[no_mangle]
pub extern "C" fn mesh_chunk_hybrid(
    cx: i32,
    cz: i32,
    lod: u32,
    terrain_smooth: f32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: u32,
    shadow_max_dist: f32,
) -> u32 {
    let s = state();
    mesh_chunk_hybrid_into(
        &s.world,
        cx,
        cz,
        lod,
        terrain_smooth,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows != 0,
        shadow_max_dist,
        &mut s.mesh_scratch,
    ) as u32
}

#[no_mangle]
pub extern "C" fn mesh_brick_hybrid(
    cx: i32,
    cy: i32,
    cz: i32,
    lod: u32,
    terrain_smooth: f32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: u32,
    shadow_max_dist: f32,
) -> u32 {
    let s = state();
    mesh_brick_hybrid_into(
        &s.world,
        cx,
        cy,
        cz,
        lod,
        terrain_smooth,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows != 0,
        shadow_max_dist,
        &mut s.mesh_scratch,
    ) as u32
}

#[no_mangle]
pub extern "C" fn mesh_far_block(bx: i32, bz: i32) -> u32 {
    let s = state();
    mesh_far_block_into(&s.world, bx, bz, &mut s.mesh_scratch) as u32
}

#[no_mangle]
pub extern "C" fn mesh_far_block_lod(bx: i32, bz: i32, tier: u32) -> u32 {
    let s = state();
    mesh_far_block_lod_into(&s.world, bx, bz, tier, &mut s.mesh_scratch) as u32
}

#[no_mangle]
pub extern "C" fn sample_voxel_at(x: i32, y: i32, z: i32) -> u32 {
    state().world.get(x, y, z) as u32
}

#[no_mangle]
pub extern "C" fn get_mesh_ptr() -> *const f32 {
    state().mesh_scratch.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_mesh_float_len() -> u32 {
    state().mesh_scratch.len() as u32
}

#[no_mangle]
pub extern "C" fn raycast_view(
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    max_dist: f32,
) -> u32 {
    let s = state();
    let (hit, hx, hy, hz, nx, ny, nz, dist) = raycast_dda(&s.world, ox, oy, oz, dx, dy, dz, max_dist, true);
    s.raycast_out = [
        if hit { 1.0 } else { 0.0 },
        hx as f32, hy as f32, hz as f32,
        nx as f32, ny as f32, nz as f32,
        dist,
    ];
    if hit { 1 } else { 0 }
}

#[no_mangle]
pub extern "C" fn get_raycast_ptr() -> *const f32 {
    state().raycast_out.as_ptr()
}

#[no_mangle]
pub extern "C" fn edit_voxel(x: i32, y: i32, z: i32, mat: u32) -> u32 {
    let s = state();
    if y <= 0 || !s.world.in_bounds(x, y, z) {
        return 0;
    }
    let prev = s.world.get(x, y, z);
    let m = (mat & 15) as u8;
    if prev == MAT_BEDROCK {
        return 0;
    }
    if prev == m {
        return 0;
    }
    s.world.set_edited(x, y, z, m);
    s.physics.mark_chunk_dirty(x, z);

    if m == MAT_AIR && is_solid(prev) {
        s.world.destroyed_count += 1;
        let wx = (x as f32 + 0.5) * VOXEL_SCALE;
        let wy = (y as f32 + 0.5) * VOXEL_SCALE;
        let wz = (z as f32 + 0.5) * VOXEL_SCALE;
        // Spawn true 10cm micro-voxel chisel shards (half_size = 0.045 -> 9cm)
        for _ in 0..3 {
            let vx = wx - s.physics.player.x;
            let vz = wz - s.physics.player.z;
            let d = (vx * vx + vz * vz).sqrt().max(0.5);
            s.physics.spawn_debris(
                wx, wy, wz,
                -(vx / d) * 1.8,
                2.4,
                -(vz / d) * 1.8,
                prev,
                0.045,
                false,
                s.world.seed,
            );
        }
        let neighbors = [
            [x + 1, y, z], [x - 1, y, z], [x, y + 1, z], [x, y - 1, z], [x, y, z + 1], [x, y, z - 1],
        ];
        s.physics.collapse_unsupported(&mut s.world, &neighbors);
        s.physics.spawn_burst_at(wx, wy, wz, 8, prev, false);
    } else if m != MAT_AIR {
        s.world.placed_count += 1;
        s.physics.spawn_burst_at(
            (x as f32 + 0.5) * VOXEL_SCALE,
            (y as f32 + 0.5) * VOXEL_SCALE,
            (z as f32 + 0.5) * VOXEL_SCALE,
            6, m, m == 12,
        );
    }
    1
}

#[no_mangle]
pub extern "C" fn detonate_at(x: f32, y: f32, z: f32, radius: f32) -> u32 {
    let s = state();
    s.physics.detonate(&mut s.world, x, y, z, radius)
}

#[no_mangle]
pub extern "C" fn launch_boulder(
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    speed: f32,
) {
    let s = state();
    s.physics.spawn_debris(
        ox, oy, oz,
        dx * speed, dy * speed + 2.2, dz * speed,
        MAT_SLATE,
        0.36,
        true,
        s.world.seed,
    );
}

#[no_mangle]
pub extern "C" fn set_debris_cap(cap: u32) {
    state().physics.max_active = (cap as usize).clamp(16, 512);
}

#[no_mangle]
pub extern "C" fn set_particle_budget(cap: u32) {
    state().physics.particle_budget = (cap as usize).min(MAX_PARTICLES);
}

#[no_mangle]
pub extern "C" fn get_particles_ptr() -> *const f32 {
    state().physics.particle_export_buf.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_particles_count() -> u32 {
    state().physics.active_particle_count as u32
}

#[no_mangle]
pub extern "C" fn set_player_look(yaw: f32, pitch: f32) {
    let s = state();
    s.physics.player.yaw = yaw;
    s.physics.player.pitch = pitch.clamp(-1.48, 1.48);
}

#[no_mangle]
pub extern "C" fn set_fly_mode(enabled: u32) {
    let s = state();
    s.physics.player.fly_mode = enabled != 0;
    s.physics.player.vy = 0.0;
}

#[no_mangle]
pub extern "C" fn set_beacon_pos(x: f32, y: f32, z: f32) {
    state().world.beacon_pos = [x, y, z];
}

#[no_mangle]
pub extern "C" fn step_simulation(
    dt: f32,
    move_fwd: f32,
    move_right: f32,
    move_up: f32,
    jump_pressed: u32,
    sprint: u32,
) -> u32 {
    let s = state();
    let clamped_dt = dt.clamp(0.001, 0.05);
    s.physics.step_player(
        &mut s.world,
        clamped_dt,
        move_fwd,
        move_right,
        move_up,
        jump_pressed != 0,
        sprint != 0,
    );
    s.physics.step_debris(&mut s.world, clamped_dt);
    s.physics.step_particles(&s.world, clamped_dt);

    let p = &s.physics.player;
    s.player_out = [
        p.x,
        p.y + 1.56, // Eye height
        p.z,
        p.vx,
        p.vy,
        p.vz,
        if p.grounded { 1.0 } else { 0.0 },
        p.walk_dist,
        s.world.destroyed_count as f32,
        s.world.placed_count as f32,
    ];
    s.physics.active_count as u32
}

#[no_mangle]
pub extern "C" fn get_player_ptr() -> *const f32 {
    state().player_out.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_debris_ptr() -> *const f32 {
    state().physics.export_buf.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_debris_count() -> u32 {
    state().physics.active_count as u32
}

#[no_mangle]
pub extern "C" fn get_impact_events_ptr() -> *const f32 {
    state().physics.impact_events.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_impact_events_count() -> u32 {
    (state().physics.impact_events.len() / 5) as u32
}

#[no_mangle]
pub extern "C" fn take_dirty_chunk_mask_lo() -> u32 {
    (state().physics.dirty_chunk_mask & 0xffff_ffff) as u32
}

#[no_mangle]
pub extern "C" fn take_dirty_chunk_mask_hi() -> u32 {
    let hi = (state().physics.dirty_chunk_mask >> 32) as u32;
    state().physics.dirty_chunk_mask = 0;
    hi
}

#[no_mangle]
pub extern "C" fn trace_audio_rays(
    lx: f32, ly: f32, lz: f32,
    yaw: f32,
    sx: f32, sy: f32, sz: f32,
    ray_count: u32,
    max_bounces: u32,
) -> u32 {
    let s = state();
    s.audio.trace(
        &s.world,
        lx, ly, lz,
        yaw,
        sx, sy, sz,
        ray_count as usize,
        max_bounces as usize,
    );
    AUDIO_METRICS_LEN as u32
}

#[no_mangle]
pub extern "C" fn get_audio_metrics_ptr() -> *const f32 {
    state().audio.metrics.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_audio_vis_ptr() -> *const f32 {
    state().audio.vis_segments.as_ptr()
}

#[no_mangle]
pub extern "C" fn get_beacon_ptr() -> *const f32 {
    state().world.beacon_pos.as_ptr()
}
