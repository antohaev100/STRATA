// Realistic voxel debris rigid-body physics, projectile boulders, structural collapse BFS, and player kinematics.

use crate::world::{
    hash_3i, hash_u32, idx, in_bounds, is_solid, World, MATERIALS, MAT_AIR, MAT_BEDROCK,
    MAT_SLATE, MAT_WATER, WORLD_VOL,
};

pub const MAX_DEBRIS: usize = 512;
pub const DEBRIS_STRIDE: usize = 16; // floats per debris instance exported to renderer

#[derive(Copy, Clone)]
pub struct DebrisBody {
    pub active: bool,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub rx: f32,
    pub ry: f32,
    pub rz: f32,
    pub avx: f32,
    pub avy: f32,
    pub avz: f32,
    pub half_size: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub mat: u8,
    pub life: f32,
    pub is_boulder: bool,
    pub impact_energy: f32,
}

impl DebrisBody {
    fn empty() -> Self {
        Self {
            active: false,
            x: 0.0, y: 0.0, z: 0.0,
            vx: 0.0, vy: 0.0, vz: 0.0,
            rx: 0.0, ry: 0.0, rz: 0.0,
            avx: 0.0, avy: 0.0, avz: 0.0,
            half_size: 0.35,
            r: 0.7, g: 0.7, b: 0.7,
            mat: MAT_SLATE,
            life: 0.0,
            is_boulder: false,
            impact_energy: 0.0,
        }
    }
}

pub struct PlayerState {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub vx: f32,
    pub vy: f32,
    pub vz: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub grounded: bool,
    pub coyote_timer: f32,
    pub jump_buffer: f32,
    pub fly_mode: bool,
    pub walk_dist: f32,
}

impl PlayerState {
    pub fn new() -> Self {
        Self {
            x: 48.0,
            y: 16.0,
            z: 21.0,
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            yaw: 0.0, // Looking toward +Z (bridge, tower, villa)
            pitch: -0.06,
            grounded: false,
            coyote_timer: 0.0,
            jump_buffer: 0.0,
            fly_mode: false,
            walk_dist: 0.0,
        }
    }
}

pub struct PhysicsWorld {
    pub bodies: Vec<DebrisBody>,
    pub cursor: usize,
    pub max_active: usize,
    pub active_count: usize,
    pub rng_state: u32,
    pub player: PlayerState,
    // Packed export buffer: [x, y, z, scale, rx, ry, rz, mat, r, g, b, impact, vx, vy, vz, life]
    pub export_buf: Vec<f32>,
    // Track recent impact sound events: [x, y, z, intensity, mat]
    pub impact_events: Vec<f32>,
    // Track chunks dirtied by boulder collisions (bitmask of 36 chunks)
    pub dirty_chunk_mask: u64,
    // Reusable BFS visited timestamp array
    visit_stamp: Vec<u32>,
    stamp_counter: u32,
    bfs_queue: Vec<[i32; 3]>,
    bfs_cluster: Vec<[i32; 3]>,
}

impl PhysicsWorld {
    pub fn new() -> Self {
        Self {
            bodies: vec![DebrisBody::empty(); MAX_DEBRIS],
            cursor: 0,
            max_active: 256,
            active_count: 0,
            rng_state: 123456789,
            player: PlayerState::new(),
            export_buf: vec![0.0; MAX_DEBRIS * DEBRIS_STRIDE],
            impact_events: Vec::with_capacity(64),
            dirty_chunk_mask: 0,
            visit_stamp: vec![0; WORLD_VOL],
            stamp_counter: 1,
            bfs_queue: Vec::with_capacity(256),
            bfs_cluster: Vec::with_capacity(256),
        }
    }

    pub fn reset(&mut self, world: &World) {
        for b in &mut self.bodies {
            b.active = false;
        }
        self.active_count = 0;
        self.impact_events.clear();
        self.dirty_chunk_mask = 0;

        let ground_y = world.surface_height(48, 21) as f32 + 1.05;
        self.player = PlayerState::new();
        self.player.x = 48.5;
        self.player.y = ground_y;
        self.player.z = 21.5;
        self.player.yaw = 0.0;
        self.player.pitch = -0.04;
    }

    fn rand_f32(&mut self) -> f32 {
        self.rng_state = hash_u32(self.rng_state.wrapping_add(0x9e37_79b9));
        (self.rng_state & 0x00ff_ffff) as f32 / 16_777_215.0
    }

    pub fn spawn_debris(
        &mut self,
        x: f32, y: f32, z: f32,
        vx: f32, vy: f32, vz: f32,
        mat: u8,
        half_size: f32,
        is_boulder: bool,
        world_seed: u32,
    ) {
        let cap = self.max_active.clamp(16, MAX_DEBRIS);
        let slot = self.cursor % cap;
        self.cursor = (self.cursor + 1) % cap;

        let props = MATERIALS[(mat & 15) as usize];
        let j = (hash_3i(x as i32, y as i32, z as i32, world_seed) - 0.5) * props.jitter * 1.5;
        let avx = (self.rand_f32() - 0.5) * 9.0;
        let avy = (self.rand_f32() - 0.5) * 9.0;
        let avz = (self.rand_f32() - 0.5) * 9.0;

        self.bodies[slot] = DebrisBody {
            active: true,
            x, y, z,
            vx, vy, vz,
            rx: self.rand_f32() * 6.28,
            ry: self.rand_f32() * 6.28,
            rz: self.rand_f32() * 6.28,
            avx, avy, avz,
            half_size,
            r: (props.r + j).clamp(0.04, 1.0),
            g: (props.g + j * 0.85).clamp(0.04, 1.0),
            b: (props.b + j * 0.7).clamp(0.04, 1.0),
            mat,
            life: if is_boulder { 18.0 } else { 10.0 + self.rand_f32() * 6.0 },
            is_boulder,
            impact_energy: 0.0,
        };
    }

    pub fn mark_chunk_dirty(&mut self, vx: i32, vz: i32) {
        let cx = (vx / 16).clamp(0, 5) as u32;
        let cz = (vz / 16).clamp(0, 5) as u32;
        self.dirty_chunk_mask |= 1u64 << (cx + cz * 6);
        // Also mark adjacent chunks if on border for AO/face culling
        if vx % 16 == 0 && cx > 0 {
            self.dirty_chunk_mask |= 1u64 << ((cx - 1) + cz * 6);
        }
        if vx % 16 == 15 && cx < 5 {
            self.dirty_chunk_mask |= 1u64 << ((cx + 1) + cz * 6);
        }
        if vz % 16 == 0 && cz > 0 {
            self.dirty_chunk_mask |= 1u64 << (cx + (cz - 1) * 6);
        }
        if vz % 16 == 15 && cz < 5 {
            self.dirty_chunk_mask |= 1u64 << (cx + (cz + 1) * 6);
        }
    }

    /// Detonate spherical explosion at (cx, cy, cz), launching voxel debris and running structural collapse!
    pub fn detonate(&mut self, world: &mut World, cx: f32, cy: f32, cz: f32, radius: f32) -> u32 {
        let r_ceil = radius.ceil() as i32;
        let ix = cx.floor() as i32;
        let iy = cy.floor() as i32;
        let iz = cz.floor() as i32;
        let mut destroyed = 0u32;
        let mut border_seeds: Vec<[i32; 3]> = Vec::new();

        for dy in -r_ceil..=r_ceil {
            for dz in -r_ceil..=r_ceil {
                for dx in -r_ceil..=r_ceil {
                    let vx = ix + dx;
                    let vy = iy + dy;
                    let vz = iz + dz;
                    if vy <= 0 || !in_bounds(vx, vy, vz) {
                        continue;
                    }
                    let dist = ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
                    if dist <= radius {
                        let mat = world.get(vx, vy, vz);
                        if mat != MAT_AIR && mat != MAT_BEDROCK && mat != MAT_WATER {
                            world.set(vx, vy, vz, MAT_AIR);
                            world.destroyed_count += 1;
                            destroyed += 1;
                            self.mark_chunk_dirty(vx, vz);

                            // Spawn physical debris chunks with blast impulse
                            if destroyed % 2 == 1 || radius < 2.2 {
                                let inv_d = 1.0 / dist.max(0.4);
                                let spd = (7.5 + (radius - dist) * 3.8).min(18.0);
                                let jx = (self.rand_f32() - 0.5) * 3.0;
                                let jy = 2.5 + self.rand_f32() * 4.5;
                                let jz = (self.rand_f32() - 0.5) * 3.0;
                                let hs = 0.32 + self.rand_f32() * 0.16;
                                self.spawn_debris(
                                    vx as f32 + 0.5,
                                    vy as f32 + 0.5,
                                    vz as f32 + 0.5,
                                    dx as f32 * inv_d * spd + jx,
                                    dy as f32 * inv_d * spd + jy,
                                    dz as f32 * inv_d * spd + jz,
                                    mat,
                                    hs,
                                    false,
                                    world.seed,
                                );
                            }
                        }
                    } else if dist <= radius + 1.35 {
                        if is_solid(world.get(vx, vy, vz)) {
                            border_seeds.push([vx, vy, vz]);
                        }
                    }
                }
            }
        }

        // Apply blast shockwave to existing debris bodies
        let shock_r = radius * 2.8;
        for b in &mut self.bodies {
            if !b.active { continue; }
            let dx = b.x - cx;
            let dy = b.y - cy;
            let dz = b.z - cz;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d < shock_r && d > 0.05 {
                let falloff = 1.0 - d / shock_r;
                let imp = falloff * 14.0;
                b.vx += (dx / d) * imp;
                b.vy += (dy / d) * imp + falloff * 5.0;
                b.vz += (dz / d) * imp;
            }
        }

        // Check structural integrity of surrounding blocks: detach floating unsupported fragments!
        destroyed += self.collapse_unsupported(world, &border_seeds);
        destroyed
    }

    pub fn collapse_unsupported(&mut self, world: &mut World, seeds: &[[i32; 3]]) -> u32 {
        let mut collapsed = 0u32;
        let max_cluster = 96usize;
        let dirs: [[i32; 3]; 6] = [
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        ];

        // Limit checks per detonation for rock-solid frame times
        let mut checks = 0;
        for &seed in seeds {
            if checks >= 18 {
                break;
            }
            if !in_bounds(seed[0], seed[1], seed[2]) || !is_solid(world.get(seed[0], seed[1], seed[2])) {
                continue;
            }
            if seed[1] <= 1 {
                continue;
            }
            checks += 1;

            self.stamp_counter = self.stamp_counter.wrapping_add(1);
            if self.stamp_counter == 0 {
                self.visit_stamp.fill(0);
                self.stamp_counter = 1;
            }
            let stamp = self.stamp_counter;

            self.bfs_queue.clear();
            self.bfs_cluster.clear();
            self.bfs_queue.push(seed);
            self.visit_stamp[idx(seed[0] as usize, seed[1] as usize, seed[2] as usize)] = stamp;

            let mut grounded = false;
            let mut head = 0usize;

            while head < self.bfs_queue.len() {
                let p = self.bfs_queue[head];
                head += 1;
                self.bfs_cluster.push(p);

                if p[1] <= 1 || self.bfs_cluster.len() >= max_cluster {
                    grounded = true;
                    break;
                }

                for d in &dirs {
                    let nx = p[0] + d[0];
                    let ny = p[1] + d[1];
                    let nz = p[2] + d[2];
                    if !in_bounds(nx, ny, nz) {
                        continue;
                    }
                    let vi = idx(nx as usize, ny as usize, nz as usize);
                    if self.visit_stamp[vi] == stamp {
                        continue;
                    }
                    let m = world.voxels[vi];
                    if is_solid(m) {
                        self.visit_stamp[vi] = stamp;
                        self.bfs_queue.push([nx, ny, nz]);
                    }
                }
            }

            if !grounded && !self.bfs_cluster.is_empty() {
                // Clone out to avoid borrow conflict
                let cluster: Vec<[i32; 3]> = self.bfs_cluster.clone();
                for p in cluster {
                    let mat = world.get(p[0], p[1], p[2]);
                    if mat != MAT_AIR && mat != MAT_BEDROCK {
                        world.set(p[0], p[1], p[2], MAT_AIR);
                        world.destroyed_count += 1;
                        collapsed += 1;
                        self.mark_chunk_dirty(p[0], p[2]);
                        let vx = (self.rand_f32() - 0.5) * 2.2;
                        let vz = (self.rand_f32() - 0.5) * 2.2;
                        self.spawn_debris(
                            p[0] as f32 + 0.5,
                            p[1] as f32 + 0.5,
                            p[2] as f32 + 0.5,
                            vx,
                            -0.6,
                            vz,
                            mat,
                            0.45,
                            false,
                            world.seed,
                        );
                    }
                }
            }
        }

        collapsed
    }

    pub fn step_debris(&mut self, world: &mut World, dt: f32) {
        self.impact_events.clear();
        let gravity = -24.5f32;
        let cap = self.max_active.clamp(16, MAX_DEBRIS);
        let mut active_count = 0usize;

        // Collect boulder smash points to avoid borrow splitting issues
        let mut boulder_smashes: Vec<(f32, f32, f32, f32)> = Vec::new();

        for i in 0..MAX_DEBRIS {
            let b = &mut self.bodies[i];
            if !b.active {
                continue;
            }
            if i >= cap {
                b.active = false;
                continue;
            }
            b.life -= dt;
            if b.life <= 0.0 || b.y < -5.0 {
                b.active = false;
                continue;
            }

            // Buoyancy in water vs gravity in air
            let in_water = world.get(b.x.floor() as i32, b.y.floor() as i32, b.z.floor() as i32) == MAT_WATER;
            if in_water {
                b.vy += (gravity * 0.25 + 6.5) * dt;
                let drag = (1.0 - 3.2 * dt).max(0.2);
                b.vx *= drag;
                b.vy *= drag;
                b.vz *= drag;
            } else {
                b.vy += gravity * dt;
                let air_drag = (1.0 - 0.12 * dt).max(0.9);
                b.vx *= air_drag;
                b.vz *= air_drag;
            }

            let hs = b.half_size;
            let rest = MATERIALS[(b.mat & 15) as usize].restitution;
            let mut hit_speed = 0.0f32;

            // Axis-separated swept collision against voxel grid
            let nx = b.x + b.vx * dt;
            let test_x = if b.vx > 0.0 { (nx + hs).floor() as i32 } else { (nx - hs).floor() as i32 };
            if is_solid(world.get(test_x, b.y.floor() as i32, b.z.floor() as i32)) {
                hit_speed = hit_speed.max(b.vx.abs());
                if b.is_boulder && b.vx.abs() > 7.5 {
                    boulder_smashes.push((test_x as f32 + 0.5, b.y, b.z, 1.9));
                    b.vx *= 0.55;
                } else {
                    b.vx = -b.vx * rest;
                    b.avx *= 0.7;
                }
            } else {
                b.x = nx;
            }

            let nz = b.z + b.vz * dt;
            let test_z = if b.vz > 0.0 { (nz + hs).floor() as i32 } else { (nz - hs).floor() as i32 };
            if is_solid(world.get(b.x.floor() as i32, b.y.floor() as i32, test_z)) {
                hit_speed = hit_speed.max(b.vz.abs());
                if b.is_boulder && b.vz.abs() > 7.5 {
                    boulder_smashes.push((b.x, b.y, test_z as f32 + 0.5, 1.9));
                    b.vz *= 0.55;
                } else {
                    b.vz = -b.vz * rest;
                    b.avz *= 0.7;
                }
            } else {
                b.z = nz;
            }

            let ny = b.y + b.vy * dt;
            let test_y = if b.vy > 0.0 { (ny + hs).floor() as i32 } else { (ny - hs).floor() as i32 };
            if is_solid(world.get(b.x.floor() as i32, test_y, b.z.floor() as i32)) {
                hit_speed = hit_speed.max(b.vy.abs());
                if b.is_boulder && b.vy.abs() > 9.5 {
                    boulder_smashes.push((b.x, test_y as f32 + 0.5, b.z, 2.0));
                    b.vy = -b.vy * 0.38;
                } else {
                    if b.vy < 0.0 {
                        b.y = (test_y + 1) as f32 + hs;
                        // Ground friction & spin settle
                        let fric = (1.0 - 8.0 * dt).max(0.0);
                        b.vx *= fric;
                        b.vz *= fric;
                        b.avx *= fric;
                        b.avy *= fric;
                        b.avz *= fric;
                    }
                    if b.vy.abs() < 1.2 {
                        b.vy = 0.0;
                    } else {
                        b.vy = -b.vy * rest;
                    }
                }
            } else {
                b.y = ny;
            }

            b.rx += b.avx * dt;
            b.ry += b.avy * dt;
            b.rz += b.avz * dt;
            b.impact_energy = (b.impact_energy - dt * 3.0).max(0.0);

            if hit_speed > 3.8 && self.impact_events.len() < 40 {
                b.impact_energy = (hit_speed / 16.0).min(1.0);
                self.impact_events.push(b.x);
                self.impact_events.push(b.y);
                self.impact_events.push(b.z);
                self.impact_events.push(b.impact_energy);
                self.impact_events.push(b.mat as f32);
            }

            // Pack into export buffer for GPU instanced rendering
            let base = active_count * DEBRIS_STRIDE;
            self.export_buf[base] = b.x;
            self.export_buf[base + 1] = b.y;
            self.export_buf[base + 2] = b.z;
            self.export_buf[base + 3] = b.half_size * 2.0;
            self.export_buf[base + 4] = b.rx;
            self.export_buf[base + 5] = b.ry;
            self.export_buf[base + 6] = b.rz;
            self.export_buf[base + 7] = b.mat as f32;
            self.export_buf[base + 8] = b.r;
            self.export_buf[base + 9] = b.g;
            self.export_buf[base + 10] = b.b;
            self.export_buf[base + 11] = b.impact_energy;
            self.export_buf[base + 12] = b.vx;
            self.export_buf[base + 13] = b.vy;
            self.export_buf[base + 14] = b.vz;
            self.export_buf[base + 15] = b.life;
            active_count += 1;
        }

        self.active_count = active_count;

        // Process boulder terrain smashes
        for (sx, sy, sz, sr) in boulder_smashes {
            self.detonate(world, sx, sy, sz, sr);
        }
    }

    fn player_collides(world: &World, x: f32, y: f32, z: f32) -> bool {
        let r = 0.30f32;
        let h = 1.72f32;
        let min_x = (x - r).floor() as i32;
        let max_x = (x + r).floor() as i32;
        let min_y = y.floor() as i32;
        let max_y = (y + h).floor() as i32;
        let min_z = (z - r).floor() as i32;
        let max_z = (z + r).floor() as i32;

        for vy in min_y..=max_y {
            for vz in min_z..=max_z {
                for vx in min_x..=max_x {
                    if !in_bounds(vx, vy, vz) {
                        if vx < 1 || vx >= 95 || vz < 1 || vz >= 95 || vy < 1 {
                            return true;
                        }
                        continue;
                    }
                    if is_solid(world.get(vx, vy, vz)) {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn step_player(
        &mut self,
        world: &World,
        dt: f32,
        move_fwd: f32,
        move_right: f32,
        move_up: f32,
        jump_pressed: bool,
        sprint: bool,
    ) {
        let p = &mut self.player;
        let sin_y = p.yaw.sin();
        let cos_y = p.yaw.cos();

        // Forward is (sin(yaw), 0, cos(yaw)); Right is (-cos(yaw), 0, sin(yaw))
        let mut wish_x = sin_y * move_fwd - cos_y * move_right;
        let mut wish_z = cos_y * move_fwd + sin_y * move_right;
        let len = (wish_x * wish_x + wish_z * wish_z).sqrt();
        if len > 1e-4 {
            wish_x /= len;
            wish_z /= len;
        }

        let max_speed = if p.fly_mode {
            if sprint { 22.0 } else { 13.0 }
        } else if sprint {
            10.2
        } else {
            6.8
        };

        if p.fly_mode {
            let accel = 14.0;
            p.vx += (wish_x * max_speed - p.vx) * (accel * dt).min(1.0);
            p.vz += (wish_z * max_speed - p.vz) * (accel * dt).min(1.0);
            p.vy += (move_up * max_speed - p.vy) * (accel * dt).min(1.0);
            p.x = (p.x + p.vx * dt).clamp(2.0, 94.0);
            p.y = (p.y + p.vy * dt).clamp(2.0, 46.0);
            p.z = (p.z + p.vz * dt).clamp(2.0, 94.0);
            p.grounded = false;
            return;
        }

        let accel = if p.grounded { 16.0 } else { 4.8 };
        p.vx += (wish_x * max_speed - p.vx) * (accel * dt).min(1.0);
        p.vz += (wish_z * max_speed - p.vz) * (accel * dt).min(1.0);

        if jump_pressed {
            p.jump_buffer = 0.12;
        } else {
            p.jump_buffer = (p.jump_buffer - dt).max(0.0);
        }

        if p.grounded {
            p.coyote_timer = 0.11;
        } else {
            p.coyote_timer = (p.coyote_timer - dt).max(0.0);
        }

        let in_water = world.get(p.x.floor() as i32, (p.y + 0.5).floor() as i32, p.z.floor() as i32) == MAT_WATER;
        if in_water {
            p.vy += (-8.0 + if jump_pressed || move_up > 0.0 { 16.0 } else { 0.0 }) * dt;
            p.vy = p.vy.clamp(-5.0, 6.0);
        } else {
            if p.jump_buffer > 0.0 && p.coyote_timer > 0.0 {
                p.vy = 9.4;
                p.grounded = false;
                p.coyote_timer = 0.0;
                p.jump_buffer = 0.0;
            }
            p.vy += -24.0 * dt;
        }

        // X axis with 1-voxel auto step-up
        let nx = p.x + p.vx * dt;
        if !Self::player_collides(world, nx, p.y, p.z) {
            p.x = nx;
        } else if p.grounded && !Self::player_collides(world, nx, p.y + 1.05, p.z) {
            p.x = nx;
            p.y += 1.02;
        } else {
            p.vx = 0.0;
        }

        // Z axis with 1-voxel auto step-up
        let nz = p.z + p.vz * dt;
        if !Self::player_collides(world, p.x, p.y, nz) {
            p.z = nz;
        } else if p.grounded && !Self::player_collides(world, p.x, p.y + 1.05, nz) {
            p.z = nz;
            p.y += 1.02;
        } else {
            p.vz = 0.0;
        }

        // Y axis
        let ny = p.y + p.vy * dt;
        if !Self::player_collides(world, p.x, ny, p.z) {
            p.y = ny;
            p.grounded = false;
        } else {
            if p.vy < 0.0 {
                p.y = ny.floor() + 1.001;
                p.grounded = true;
            }
            p.vy = 0.0;
        }

        if p.grounded {
            let horiz_spd = (p.vx * p.vx + p.vz * p.vz).sqrt();
            p.walk_dist += horiz_spd * dt;
        }
    }
}
