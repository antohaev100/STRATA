// Realistic voxel debris rigid-body physics, projectile boulders, structural collapse BFS, and player kinematics.

use crate::world::{
    hash_3i, hash_u32, is_solid, local_idx, toroidal_slot, World, CHUNK_SIZE, INV_VOXEL_SCALE,
    MATERIALS, MAT_AIR, MAT_BEDROCK, MAT_FLOWER, MAT_FOLIAGE_OAK, MAT_FOLIAGE_PINE, MAT_SLATE,
    MAT_WATER, VOXEL_SCALE, WORLD_VOL, WORLD_X, WORLD_Y, WORLD_Z,
};

pub const MAX_DEBRIS: usize = 512;
pub const MAX_PARTICLES: usize = 1024;
pub const DEBRIS_STRIDE: usize = 16; // floats per debris/particle instance exported to renderer

#[derive(Copy, Clone)]
pub struct Particle {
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
    pub size: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub glow: f32,
    pub life: f32,
    pub max_life: f32,
    pub gravity: f32,
    pub is_ambient: bool,
}

impl Particle {
    fn empty() -> Self {
        Self {
            active: false,
            x: 0.0, y: 0.0, z: 0.0,
            vx: 0.0, vy: 0.0, vz: 0.0,
            rx: 0.0, ry: 0.0, rz: 0.0,
            size: 0.12,
            r: 0.9, g: 0.85, b: 0.72,
            glow: 0.0,
            life: 0.0,
            max_life: 1.0,
            gravity: -9.8,
            is_ambient: false,
        }
    }
}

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
    // Zero-texture voxel particles (sparks, dust, ambient valley motes)
    pub particles: Vec<Particle>,
    pub particle_cursor: usize,
    pub particle_budget: usize,
    pub active_particle_count: usize,
    pub particle_export_buf: Vec<f32>,
    pub ambient_accum: f32,
    // Track recent impact sound events: [x, y, z, intensity, mat]
    pub impact_events: Vec<f32>,
    // Track chunks dirtied by boulder collisions (bitmask of 64 chunks = 8x8)
    pub dirty_chunk_mask: u64,
    // Reusable BFS visited timestamp array (u8 saves 56 MB at 10cm resolution!)
    visit_stamp: Vec<u8>,
    stamp_counter: u8,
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
            particles: vec![Particle::empty(); MAX_PARTICLES],
            particle_cursor: 0,
            particle_budget: 512,
            active_particle_count: 0,
            particle_export_buf: vec![0.0; MAX_PARTICLES * DEBRIS_STRIDE],
            ambient_accum: 0.0,
            impact_events: Vec::with_capacity(64),
            dirty_chunk_mask: 0,
            visit_stamp: vec![0u8; WORLD_VOL],
            stamp_counter: 1,
            bfs_cluster: Vec::with_capacity(8192),
        }
    }

    pub fn reset(&mut self, world: &World) {
        for b in &mut self.bodies {
            b.active = false;
        }
        for p in &mut self.particles {
            p.active = false;
        }
        self.active_count = 0;
        self.active_particle_count = 0;
        self.ambient_accum = 0.0;
        self.impact_events.clear();
        self.dirty_chunk_mask = 0;

        let sx = world.spawn_pos[0];
        let sz = world.spawn_pos[2];
        let ground_y = (world.surface_height(
            (sx * INV_VOXEL_SCALE) as i32,
            (sz * INV_VOXEL_SCALE) as i32,
        ) + 1) as f32 * VOXEL_SCALE + 0.12;
        self.player = PlayerState::new();
        self.player.x = sx;
        self.player.y = ground_y.max(world.spawn_pos[1]);
        self.player.z = sz;
        // Aim toward the heart of the valley (bridge / tower / villa)
        let dx = world.beacon_pos[0] - sx;
        let dz = world.beacon_pos[2] - sz;
        self.player.yaw = dx.atan2(dz);
        self.player.pitch = -0.05;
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
        let cap = self.max_active.clamp(128, MAX_DEBRIS);
        let slot = if is_boulder {
            // Gameplay boulders NEVER get dropped or blocked by quality caps: prefer inactive slot, else non-boulder slot
            (0..MAX_DEBRIS)
                .find(|&i| !self.bodies[i].active)
                .or_else(|| (0..MAX_DEBRIS).find(|&i| !self.bodies[i].is_boulder))
                .unwrap_or(0)
        } else {
            // Decorative rubble NEVER overwrites an active gameplay boulder!
            let mut chosen = self.cursor % cap;
            for _ in 0..cap {
                let candidate = self.cursor % cap;
                self.cursor = (self.cursor + 1) % cap;
                if !(self.bodies[candidate].active && self.bodies[candidate].is_boulder) {
                    chosen = candidate;
                    break;
                }
            }
            if self.bodies[chosen].active && self.bodies[chosen].is_boulder {
                return;
            }
            chosen
        };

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
        let cx = vx.div_euclid(CHUNK_SIZE as i32);
        let cz = vz.div_euclid(CHUNK_SIZE as i32);
        self.dirty_chunk_mask |= 1u64 << toroidal_slot(cx, cz);
        // Also mark adjacent chunks if within 2 sub-voxels of border (for Surface Nets halo!)
        let lx = vx.rem_euclid(CHUNK_SIZE as i32);
        let lz = vz.rem_euclid(CHUNK_SIZE as i32);
        if lx <= 1 {
            self.dirty_chunk_mask |= 1u64 << toroidal_slot(cx - 1, cz);
        }
        if lx >= (CHUNK_SIZE as i32 - 2) {
            self.dirty_chunk_mask |= 1u64 << toroidal_slot(cx + 1, cz);
        }
        if lz <= 1 {
            self.dirty_chunk_mask |= 1u64 << toroidal_slot(cx, cz - 1);
        }
        if lz >= (CHUNK_SIZE as i32 - 2) {
            self.dirty_chunk_mask |= 1u64 << toroidal_slot(cx, cz + 1);
        }
    }

    /// Detonate spherical explosion at (cx_m, cy_m, cz_m) with radius_m in METERS!
    pub fn detonate(&mut self, world: &mut World, cx: f32, cy: f32, cz: f32, radius: f32) -> u32 {
        let r_vox = radius * INV_VOXEL_SCALE;
        let r_ceil = r_vox.ceil() as i32;
        let ix = (cx * INV_VOXEL_SCALE).floor() as i32;
        let iy = (cy * INV_VOXEL_SCALE).floor() as i32;
        let iz = (cz * INV_VOXEL_SCALE).floor() as i32;
        let mut destroyed = 0u32;
        let mut border_seeds: Vec<[i32; 3]> = Vec::new();

        for dy in -r_ceil..=r_ceil {
            for dz in -r_ceil..=r_ceil {
                for dx in -r_ceil..=r_ceil {
                    let vx = ix + dx;
                    let vy = iy + dy;
                    let vz = iz + dz;
                    if vy <= 1 || !world.in_bounds(vx, vy, vz) {
                        continue;
                    }
                    let dist = ((dx * dx + dy * dy + dz * dz) as f32).sqrt();
                    if dist <= r_vox {
                        let mat = world.get(vx, vy, vz);
                        if mat != MAT_AIR && mat != MAT_BEDROCK && mat != MAT_WATER {
                            world.set_edited(vx, vy, vz, MAT_AIR);
                            world.destroyed_count += 1;
                            destroyed += 1;
                            self.mark_chunk_dirty(vx, vz);

                            // Spawn fine-scale 10cm-20cm physical debris chunks with blast impulse
                            if destroyed % 45 == 1 || r_vox < 6.0 {
                                let inv_d = 1.0 / dist.max(0.5);
                                let spd = (6.0 + (r_vox - dist) * 0.55).min(18.0);
                                let jx = (self.rand_f32() - 0.5) * 3.0;
                                let jy = 2.5 + self.rand_f32() * 4.5;
                                let jz = (self.rand_f32() - 0.5) * 3.0;
                                let hs = 0.05 + self.rand_f32() * 0.05;
                                self.spawn_debris(
                                    (vx as f32 + 0.5) * VOXEL_SCALE,
                                    (vy as f32 + 0.5) * VOXEL_SCALE,
                                    (vz as f32 + 0.5) * VOXEL_SCALE,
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
                    } else if dist <= r_vox + 1.5 {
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

        // Check structural integrity of surrounding blocks:
        // 1. Detach completely disconnected floating structures
        destroyed += self.collapse_unsupported(world, &border_seeds);
        // 2. Check realistic load-bearing & center-of-mass overturning failure on undermined buildings
        let cut_y = ((cy * INV_VOXEL_SCALE).floor() as i32).max(4);
        destroyed += self.collapse_cantilever_overload(world, &border_seeds, cut_y);
        destroyed += self.collapse_cantilever_overload(world, &border_seeds, cut_y + 2);

        // Spawn fiery explosion sparks & dust cloud particles scaled by particle_budget
        if destroyed > 0 && self.particle_budget > 0 {
            let quality = (self.particle_budget as f32 / MAX_PARTICLES as f32).clamp(0.0, 1.0);
            let spark_count = ((18.0 + radius * 14.0) * quality).round() as usize;
            let dust_count = ((20.0 + radius * 12.0) * quality).round() as usize;
            for _ in 0..spark_count {
                let px = cx + (self.rand_f32() - 0.5) * radius * 0.7;
                let py = cy + (self.rand_f32() - 0.5) * radius * 0.7;
                let pz = cz + (self.rand_f32() - 0.5) * radius * 0.7;
                let vx = (self.rand_f32() - 0.5) * 16.0;
                let vy = 3.5 + self.rand_f32() * 11.5;
                let vz = (self.rand_f32() - 0.5) * 16.0;
                let size = 0.03 + self.rand_f32() * 0.04;
                let life = 0.45 + self.rand_f32() * 0.75;
                self.spawn_particle(px, py, pz, vx, vy, vz, size, 1.0, 0.74, 0.28, 1.6, life, -16.0, false);
            }
            for _ in 0..dust_count {
                let px = cx + (self.rand_f32() - 0.5) * radius;
                let py = cy + (self.rand_f32() - 0.5) * radius;
                let pz = cz + (self.rand_f32() - 0.5) * radius;
                let vx = (self.rand_f32() - 0.5) * 6.5;
                let vy = 1.2 + self.rand_f32() * 4.2;
                let vz = (self.rand_f32() - 0.5) * 6.5;
                let size = 0.06 + self.rand_f32() * 0.09;
                let life = 1.0 + self.rand_f32() * 1.4;
                let shade = 0.64 + self.rand_f32() * 0.22;
                self.spawn_particle(
                    px, py, pz, vx, vy, vz, size,
                    shade, shade * 0.94, shade * 0.84,
                    0.0, life, -1.4, false,
                );
            }
        }
        destroyed
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_particle(
        &mut self,
        x: f32, y: f32, z: f32,
        vx: f32, vy: f32, vz: f32,
        size: f32,
        r: f32, g: f32, b: f32,
        glow: f32,
        life: f32,
        gravity: f32,
        is_ambient: bool,
    ) {
        let cap = self.particle_budget.min(MAX_PARTICLES);
        if cap == 0 {
            return;
        }
        let slot = self.particle_cursor % cap;
        self.particle_cursor = (self.particle_cursor + 1) % cap;
        let rx = self.rand_f32() * 6.28;
        let ry = self.rand_f32() * 6.28;
        let rz = self.rand_f32() * 6.28;
        self.particles[slot] = Particle {
            active: true,
            x, y, z,
            vx, vy, vz,
            rx, ry, rz,
            size,
            r, g, b,
            glow,
            life,
            max_life: life.max(0.05),
            gravity,
            is_ambient,
        };
    }

    pub fn spawn_burst_at(&mut self, x: f32, y: f32, z: f32, base_count: usize, mat: u8, glowing: bool) {
        if self.particle_budget == 0 {
            return;
        }
        let quality = (self.particle_budget as f32 / MAX_PARTICLES as f32).clamp(0.0, 1.0);
        let count = ((base_count as f32) * quality).ceil() as usize;
        let props = MATERIALS[(mat & 15) as usize];
        for _ in 0..count {
            let px = x + (self.rand_f32() - 0.5) * 0.18;
            let py = y + (self.rand_f32() - 0.5) * 0.18;
            let pz = z + (self.rand_f32() - 0.5) * 0.18;
            let vx = (self.rand_f32() - 0.5) * 3.8;
            let vy = 0.9 + self.rand_f32() * 3.2;
            let vz = (self.rand_f32() - 0.5) * 3.8;
            let size = 0.025 + self.rand_f32() * 0.035;
            let life = 0.5 + self.rand_f32() * 0.7;
            self.spawn_particle(
                px, py, pz, vx, vy, vz, size,
                if glowing { 1.0 } else { props.r.max(0.25) },
                if glowing { 0.80 } else { props.g.max(0.25) },
                if glowing { 0.35 } else { props.b.max(0.25) },
                if glowing { 1.3 } else { 0.0 },
                life,
                -11.0,
                false,
            );
        }
    }

    pub fn step_particles(&mut self, world: &World, dt: f32) {
        let cap = self.particle_budget.min(MAX_PARTICLES);
        if cap == 0 {
            self.active_particle_count = 0;
            return;
        }

        // Maintain ambient sunlit dust motes / fireflies proportional to particle budget
        let target_ambient = (cap as f32 * 0.28).min(240.0);
        self.ambient_accum += dt * (target_ambient * 0.32);
        let to_spawn = (self.ambient_accum.floor() as usize).min(8);
        if to_spawn > 0 {
            self.ambient_accum -= to_spawn as f32;
            let px = self.player.x;
            let pz = self.player.z;
            for _ in 0..to_spawn {
                let ax = px + (self.rand_f32() - 0.5) * 44.0;
                let az = pz + (self.rand_f32() - 0.5) * 44.0;
                let surf = world.surface_height(
                    (ax * INV_VOXEL_SCALE) as i32,
                    (az * INV_VOXEL_SCALE) as i32,
                ) as f32 * VOXEL_SCALE;
                let ay = (surf + 0.8 + self.rand_f32() * 14.0).max(2.0);
                if world.get(
                    (ax * INV_VOXEL_SCALE) as i32,
                    (ay * INV_VOXEL_SCALE) as i32,
                    (az * INV_VOXEL_SCALE) as i32,
                ) == MAT_AIR {
                    let near_water = surf <= 9.0;
                    let vx = (self.rand_f32() - 0.5) * 0.55;
                    let vy = 0.12 + (self.rand_f32() - 0.5) * 0.25;
                    let vz = (self.rand_f32() - 0.5) * 0.55;
                    let size = 0.025 + self.rand_f32() * 0.025;
                    let life = 3.5 + self.rand_f32() * 3.5;
                    self.spawn_particle(
                        ax, ay, az, vx, vy, vz, size,
                        if near_water { 0.72 } else { 1.0 },
                        if near_water { 0.92 } else { 0.93 },
                        if near_water { 0.98 } else { 0.68 },
                        if near_water { 0.55 } else { 0.95 },
                        life,
                        0.0,
                        true,
                    );
                }
            }
        }

        let mut active_count = 0usize;
        for i in 0..MAX_PARTICLES {
            let p = &mut self.particles[i];
            if !p.active {
                continue;
            }
            if i >= cap {
                p.active = false;
                continue;
            }
            p.life -= dt;
            if p.life <= 0.0 || p.y < 0.0 {
                p.active = false;
                continue;
            }

            if p.is_ambient {
                p.vx += (p.ry.sin() * 0.25) * dt;
                p.vz += (p.rx.cos() * 0.25) * dt;
                p.vx = p.vx.clamp(-0.7, 0.7);
                p.vz = p.vz.clamp(-0.7, 0.7);
            } else {
                p.vy += p.gravity * dt;
                let drag = (1.0 - 1.6 * dt).max(0.5);
                p.vx *= drag;
                p.vz *= drag;
            }

            p.x += p.vx * dt;
            p.y += p.vy * dt;
            p.z += p.vz * dt;
            p.rx += 2.2 * dt;
            p.ry += 1.7 * dt;

            let t = (p.life / p.max_life).clamp(0.0, 1.0);
            let fade_scale = if p.is_ambient {
                (t * 3.0).min(1.0) * ((1.0 - t) * 3.0).min(1.0)
            } else {
                t
            };
            let scale = (p.size * fade_scale).max(0.01);

            let base = active_count * DEBRIS_STRIDE;
            self.particle_export_buf[base] = p.x;
            self.particle_export_buf[base + 1] = p.y;
            self.particle_export_buf[base + 2] = p.z;
            self.particle_export_buf[base + 3] = scale;
            self.particle_export_buf[base + 4] = p.rx;
            self.particle_export_buf[base + 5] = p.ry;
            self.particle_export_buf[base + 6] = p.rz;
            self.particle_export_buf[base + 7] = 12.0;
            self.particle_export_buf[base + 8] = p.r;
            self.particle_export_buf[base + 9] = p.g;
            self.particle_export_buf[base + 10] = p.b;
            self.particle_export_buf[base + 11] = p.glow * fade_scale;
            self.particle_export_buf[base + 12] = p.vx;
            self.particle_export_buf[base + 13] = p.vy;
            self.particle_export_buf[base + 14] = p.vz;
            self.particle_export_buf[base + 15] = p.life;
            active_count += 1;
        }
        self.active_particle_count = active_count;
    }

    pub fn collapse_unsupported(&mut self, world: &mut World, seeds: &[[i32; 3]]) -> u32 {
        let mut collapsed = 0u32;
        // Large enough to collapse an entire 10cm micro-voxel Skyscraper, House, or Warehouse
        let max_cluster = 260_000usize;
        // Prioritize downward neighbor FIRST so grounded components hit y<=2 in microseconds
        let dirs: [[i32; 3]; 6] = [
            [0, -1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1], [0, 1, 0],
        ];

        // Sort seeds top-down (highest Y first) so floating roofs/towers are always evaluated first
        let mut sorted_seeds: Vec<[i32; 3]> = seeds.to_vec();
        sorted_seeds.sort_unstable_by(|a, b| b[1].cmp(&a[1]));

        // Reserve one stamp value for known-grounded voxels across this entire collapse pass
        self.stamp_counter = self.stamp_counter.wrapping_add(1);
        if self.stamp_counter == 0 {
            self.visit_stamp.fill(0);
            self.stamp_counter = 1;
        }
        let grounded_mark = self.stamp_counter;

        // 96-bucket lowest-Y-first radix queue for 0.5m sub-voxel grid: dives straight down to ground if supported
        let mut buckets: Vec<Vec<[i32; 3]>> = (0..WORLD_Y).map(|_| Vec::new()).collect();

        let mut checks = 0;
        for seed in sorted_seeds {
            if checks >= 24 {
                break;
            }
            let Some((slx, sly, slz)) = world.to_local(seed[0], seed[1], seed[2]) else {
                continue;
            };
            if !is_solid(world.get(seed[0], seed[1], seed[2])) {
                continue;
            }
            if seed[1] <= 2 {
                continue;
            }
            let seed_vi = local_idx(slx, sly, slz);
            if self.visit_stamp[seed_vi] == grounded_mark {
                continue;
            }
            checks += 1;

            self.stamp_counter = self.stamp_counter.wrapping_add(1);
            if self.stamp_counter == 0 || self.stamp_counter == grounded_mark {
                self.visit_stamp.fill(0);
                self.stamp_counter = 2;
            }
            let stamp = self.stamp_counter;

            for b in &mut buckets {
                b.clear();
            }
            self.bfs_cluster.clear();

            let sy = (seed[1] as usize).min(WORLD_Y - 1);
            buckets[sy].push(seed);
            let mut min_y = sy;
            self.visit_stamp[seed_vi] = stamp;

            let mut grounded = false;

            'search: loop {
                while min_y < WORLD_Y && buckets[min_y].is_empty() {
                    min_y += 1;
                }
                if min_y >= WORLD_Y {
                    break;
                }
                let p = buckets[min_y].pop().unwrap();
                self.bfs_cluster.push(p);

                if p[1] <= 2 || self.bfs_cluster.len() >= max_cluster {
                    grounded = true;
                    break 'search;
                }

                for d in &dirs {
                    let nx = p[0] + d[0];
                    let ny = p[1] + d[1];
                    let nz = p[2] + d[2];
                    let Some((nlx, nly, nlz)) = world.to_local(nx, ny, nz) else {
                        continue;
                    };
                    let vi = local_idx(nlx, nly, nlz);
                    let st = self.visit_stamp[vi];
                    if st == grounded_mark {
                        grounded = true;
                        break 'search;
                    }
                    if st == stamp {
                        continue;
                    }
                    let m = world.voxels[vi];
                    if is_solid(m) {
                        if ny <= 2 || m == MAT_BEDROCK {
                            grounded = true;
                            break 'search;
                        }
                        self.visit_stamp[vi] = stamp;
                        let by = (ny as usize).min(WORLD_Y - 1);
                        buckets[by].push([nx, ny, nz]);
                        if by < min_y {
                            min_y = by;
                        }
                    }
                }
            }

            if grounded {
                for p in &self.bfs_cluster {
                    if let Some((lx, ly, lz)) = world.to_local(p[0], p[1], p[2]) {
                        self.visit_stamp[local_idx(lx, ly, lz)] = grounded_mark;
                    }
                }
            } else if !self.bfs_cluster.is_empty() {
                let cluster: Vec<[i32; 3]> = self.bfs_cluster.clone();
                let count = cluster.len();

                let mut sum_x = 0.0f32;
                let mut sum_y = 0.0f32;
                let mut sum_z = 0.0f32;
                let mut cluster_min_y = WORLD_Y as f32;
                for p in &cluster {
                    sum_x += p[0] as f32;
                    sum_y += p[1] as f32;
                    sum_z += p[2] as f32;
                    if (p[1] as f32) < cluster_min_y {
                        cluster_min_y = p[1] as f32;
                    }
                }
                let inv_n = 1.0 / (count as f32);
                let com_x_m = sum_x * inv_n * VOXEL_SCALE;
                let com_y_m = sum_y * inv_n * VOXEL_SCALE;
                let com_z_m = sum_z * inv_n * VOXEL_SCALE;
                let min_y_m = cluster_min_y * VOXEL_SCALE;

                let tilt_angle = self.rand_f32() * 6.283185;
                let tilt_x = tilt_angle.cos();
                let tilt_z = tilt_angle.sin();

                let spawn_budget = ((self.max_active * 3) / 4).clamp(24, MAX_DEBRIS);
                let stride = (count / spawn_budget).max(1);
                let large_collapse = count > 120;

                for (i, p) in cluster.iter().enumerate() {
                    let mat = world.get(p[0], p[1], p[2]);
                    if mat != MAT_AIR && mat != MAT_BEDROCK {
                        world.set_edited(p[0], p[1], p[2], MAT_AIR);
                        world.destroyed_count += 1;
                        collapsed += 1;
                        self.mark_chunk_dirty(p[0], p[2]);

                        if i % stride == 0 {
                            let wx = (p[0] as f32 + 0.5) * VOXEL_SCALE;
                            let wy = (p[1] as f32 + 0.5) * VOXEL_SCALE;
                            let wz = (p[2] as f32 + 0.5) * VOXEL_SCALE;
                            let rel_h = (wy - min_y_m).max(0.0);
                            let out_x = (wx - com_x_m) * 0.14;
                            let out_z = (wz - com_z_m) * 0.14;
                            let vx = out_x + tilt_x * rel_h * 0.18 + (self.rand_f32() - 0.5) * 1.8;
                            let vz = out_z + tilt_z * rel_h * 0.18 + (self.rand_f32() - 0.5) * 1.8;
                            let vy = -0.8 - self.rand_f32() * 1.4;
                            let hs = if large_collapse {
                                0.05 + self.rand_f32() * 0.07
                            } else {
                                0.05
                            };
                            self.spawn_debris(wx, wy, wz, vx, vy, vz, mat, hs, false, world.seed);
                        }
                    }
                }

                self.emit_collapse_dust(com_x_m, com_y_m, com_z_m, min_y_m, count / 4 + 1, tilt_x, tilt_z);
            }
        }

        collapsed
    }

    fn emit_collapse_dust(
        &mut self,
        com_x: f32,
        com_y: f32,
        com_z: f32,
        cluster_min_y: f32,
        count: usize,
        tilt_x: f32,
        tilt_z: f32,
    ) {
        if self.particle_budget == 0 {
            return;
        }
        let quality = (self.particle_budget as f32 / MAX_PARTICLES as f32).clamp(0.0, 1.0);
        let dust_n = (((count as f32).sqrt() * 2.4).min(48.0) * quality).round() as usize;
        for _ in 0..dust_n {
            let px = com_x + (self.rand_f32() - 0.5) * 6.0;
            let py = cluster_min_y + self.rand_f32() * ((com_y - cluster_min_y) * 1.6 + 1.5);
            let pz = com_z + (self.rand_f32() - 0.5) * 6.0;
            let vx = (self.rand_f32() - 0.5) * 4.5 + tilt_x * 1.4;
            let vy = 0.6 + self.rand_f32() * 2.5;
            let vz = (self.rand_f32() - 0.5) * 4.5 + tilt_z * 1.4;
            let size = 0.07 + self.rand_f32() * 0.11;
            let life = 1.4 + self.rand_f32() * 1.6;
            let shade = 0.68 + self.rand_f32() * 0.20;
            self.spawn_particle(
                px, py, pz, vx, vy, vz, size,
                shade, shade * 0.94, shade * 0.85,
                0.0, life, -0.8, false,
            );
        }
    }

    /// Realistic structural load-bearing & center-of-mass overturning check at a horizontal cut plane.
    /// If a building's base has been undermined so its remaining supports are overloaded (heavy_mass / support > 38)
    /// OR its center of mass hangs outside its remaining base footprint (> 1.15 voxels), the building topples into the crater!
    pub fn collapse_cantilever_overload(
        &mut self,
        world: &mut World,
        seeds: &[[i32; 3]],
        cut_y: i32,
    ) -> u32 {
        if cut_y < 4 || cut_y >= (WORLD_Y as i32 - 6) {
            return 0;
        }
        let dirs: [[i32; 3]; 6] = [
            [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        ];
        let max_upper = 260_000usize;
        let mut collapsed = 0u32;

        let mut upper_seeds: Vec<[i32; 3]> = seeds
            .iter()
            .copied()
            .filter(|p| p[1] > cut_y && world.in_bounds(p[0], p[1], p[2]))
            .collect();
        upper_seeds.sort_unstable_by(|a, b| b[1].cmp(&a[1]));

        self.stamp_counter = self.stamp_counter.wrapping_add(1);
        if self.stamp_counter == 0 {
            self.visit_stamp.fill(0);
            self.stamp_counter = 1;
        }
        let pass_stamp = self.stamp_counter;

        let mut queue: Vec<[i32; 3]> = Vec::with_capacity(1024);
        let mut upper_cluster: Vec<[i32; 3]> = Vec::with_capacity(1024);
        let mut checked_components = 0usize;

        for seed in upper_seeds {
            if checked_components >= 4 {
                break;
            }
            let Some((slx, sly, slz)) = world.to_local(seed[0], seed[1], seed[2]) else {
                continue;
            };
            if !is_solid(world.get(seed[0], seed[1], seed[2])) {
                continue;
            }
            let svi = local_idx(slx, sly, slz);
            if self.visit_stamp[svi] == pass_stamp {
                continue;
            }
            checked_components += 1;

            queue.clear();
            upper_cluster.clear();
            queue.push(seed);
            self.visit_stamp[svi] = pass_stamp;

            let mut head = 0usize;
            let mut too_large_or_terrain = false;
            let mut heavy_mass = 0usize;
            let mut sum_x = 0.0f32;
            let mut sum_y = 0.0f32;
            let mut sum_z = 0.0f32;

            let mut support_count = 0usize;
            let mut sup_min_x = i32::MAX;
            let mut sup_max_x = i32::MIN;
            let mut sup_min_z = i32::MAX;
            let mut sup_max_z = i32::MIN;
            let mut sup_sum_x = 0.0f32;
            let mut sup_sum_z = 0.0f32;

            while head < queue.len() {
                let p = queue[head];
                head += 1;
                upper_cluster.push(p);

                let Some((plx, _, plz)) = world.to_local(p[0], p[1], p[2]) else {
                    too_large_or_terrain = true;
                    break;
                };
                if upper_cluster.len() > max_upper
                    || plx <= 4
                    || plx >= (WORLD_X - 5)
                    || plz <= 4
                    || plz >= (WORLD_Z - 5)
                {
                    too_large_or_terrain = true;
                    break;
                }

                let m = world.get(p[0], p[1], p[2]);
                if m != MAT_FOLIAGE_OAK && m != MAT_FOLIAGE_PINE && m != MAT_FLOWER {
                    heavy_mass += 1;
                    sum_x += p[0] as f32;
                    sum_y += p[1] as f32;
                    sum_z += p[2] as f32;
                }

                if p[1] == cut_y + 1 && is_solid(world.get(p[0], cut_y, p[2])) {
                    support_count += 1;
                    if p[0] < sup_min_x { sup_min_x = p[0]; }
                    if p[0] > sup_max_x { sup_max_x = p[0]; }
                    if p[2] < sup_min_z { sup_min_z = p[2]; }
                    if p[2] > sup_max_z { sup_max_z = p[2]; }
                    sup_sum_x += p[0] as f32;
                    sup_sum_z += p[2] as f32;
                }

                for d in &dirs {
                    let nx = p[0] + d[0];
                    let ny = p[1] + d[1];
                    let nz = p[2] + d[2];
                    if ny <= cut_y {
                        continue;
                    }
                    let Some((nlx, nly, nlz)) = world.to_local(nx, ny, nz) else {
                        continue;
                    };
                    let vi = local_idx(nlx, nly, nlz);
                    if self.visit_stamp[vi] == pass_stamp {
                        continue;
                    }
                    if is_solid(world.voxels[vi]) {
                        self.visit_stamp[vi] = pass_stamp;
                        queue.push([nx, ny, nz]);
                    }
                }
            }

            if too_large_or_terrain || heavy_mass < 500 || support_count == 0 {
                continue;
            }

            let inv_m = 1.0 / (heavy_mass as f32);
            let com_x = sum_x * inv_m;
            let com_y = sum_y * inv_m;
            let com_z = sum_z * inv_m;

            let load_ratio = heavy_mass as f32 / (support_count as f32);
            let overhang_x = (sup_min_x as f32 - com_x).max(com_x - sup_max_x as f32).max(0.0);
            let overhang_z = (sup_min_z as f32 - com_z).max(com_z - sup_max_z as f32).max(0.0);
            let overhang_m = overhang_x.hypot(overhang_z) * VOXEL_SCALE;

            // Scale-invariant physical load height in meters (intact 18m skyscraper ~20m; 75% undermined ~80m!)
            let load_height_m = load_ratio * VOXEL_SCALE;
            let overloaded = load_height_m > 42.0;
            let tipping = overhang_m > 1.05;

            if overloaded || tipping {
                let sup_cx = sup_sum_x / (support_count as f32);
                let sup_cz = sup_sum_z / (support_count as f32);
                let mut tx = com_x - sup_cx;
                let mut tz = com_z - sup_cz;
                let tlen = tx.hypot(tz);
                if tlen > 0.1 {
                    tx /= tlen;
                    tz /= tlen;
                } else {
                    let a = self.rand_f32() * 6.283185;
                    tx = a.cos();
                    tz = a.sin();
                }

                let count = upper_cluster.len();
                let spawn_budget = ((self.max_active * 3) / 4).clamp(24, MAX_DEBRIS);
                let stride = (count / spawn_budget).max(1);
                let min_y_m = (cut_y + 1) as f32 * VOXEL_SCALE;

                for (i, p) in upper_cluster.iter().enumerate() {
                    let mat = world.get(p[0], p[1], p[2]);
                    if mat != MAT_AIR && mat != MAT_BEDROCK {
                        world.set_edited(p[0], p[1], p[2], MAT_AIR);
                        world.destroyed_count += 1;
                        collapsed += 1;
                        self.mark_chunk_dirty(p[0], p[2]);

                        if i % stride == 0 {
                            let wx = (p[0] as f32 + 0.5) * VOXEL_SCALE;
                            let wy = (p[1] as f32 + 0.5) * VOXEL_SCALE;
                            let wz = (p[2] as f32 + 0.5) * VOXEL_SCALE;
                            let rel_h = (wy - min_y_m).max(0.0);
                            let vx = tx * (1.2 + rel_h * 0.24) + (self.rand_f32() - 0.5) * 2.0;
                            let vz = tz * (1.2 + rel_h * 0.24) + (self.rand_f32() - 0.5) * 2.0;
                            let vy = -1.0 - self.rand_f32() * 1.5;
                            let hs = 0.05 + self.rand_f32() * 0.07;
                            self.spawn_debris(wx, wy, wz, vx, vy, vz, mat, hs, false, world.seed);
                        }
                    }
                }

                self.emit_collapse_dust(
                    com_x * VOXEL_SCALE,
                    com_y * VOXEL_SCALE,
                    com_z * VOXEL_SCALE,
                    min_y_m,
                    count / 4 + 1,
                    tx,
                    tz,
                );
            }
        }

        collapsed
    }

    pub fn step_debris(&mut self, world: &mut World, dt: f32) {
        self.impact_events.clear();
        let gravity = -24.5f32;
        let cap = self.max_active.clamp(128, MAX_DEBRIS);
        let mut active_count = 0usize;

        // Collect boulder smash points to avoid borrow splitting issues
        let mut boulder_smashes: Vec<(f32, f32, f32, f32)> = Vec::new();

        for i in 0..MAX_DEBRIS {
            let b = &mut self.bodies[i];
            if !b.active {
                continue;
            }
            // NEVER cull active gameplay boulders when quality/debrisCap scales down!
            if i >= cap && !b.is_boulder {
                b.active = false;
                continue;
            }
            b.life -= dt;
            if b.life <= 0.0 || b.y < -5.0 {
                b.active = false;
                continue;
            }

            // Buoyancy in water vs gravity in air (meter coords -> sub-voxel grid)
            let in_water = world.get(
                (b.x * INV_VOXEL_SCALE).floor() as i32,
                (b.y * INV_VOXEL_SCALE).floor() as i32,
                (b.z * INV_VOXEL_SCALE).floor() as i32,
            ) == MAT_WATER;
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

            // Axis-separated swept collision against 0.5m sub-voxel grid
            let nx = b.x + b.vx * dt;
            let test_x = if b.vx > 0.0 {
                ((nx + hs) * INV_VOXEL_SCALE).floor() as i32
            } else {
                ((nx - hs) * INV_VOXEL_SCALE).floor() as i32
            };
            if is_solid(world.get(
                test_x,
                (b.y * INV_VOXEL_SCALE).floor() as i32,
                (b.z * INV_VOXEL_SCALE).floor() as i32,
            )) {
                hit_speed = hit_speed.max(b.vx.abs());
                if b.is_boulder && b.vx.abs() > 7.5 {
                    boulder_smashes.push(((test_x as f32 + 0.5) * VOXEL_SCALE, b.y, b.z, 1.9));
                    b.vx *= 0.55;
                } else {
                    b.vx = -b.vx * rest;
                    b.avx *= 0.7;
                }
            } else {
                b.x = nx;
            }

            let nz = b.z + b.vz * dt;
            let test_z = if b.vz > 0.0 {
                ((nz + hs) * INV_VOXEL_SCALE).floor() as i32
            } else {
                ((nz - hs) * INV_VOXEL_SCALE).floor() as i32
            };
            if is_solid(world.get(
                (b.x * INV_VOXEL_SCALE).floor() as i32,
                (b.y * INV_VOXEL_SCALE).floor() as i32,
                test_z,
            )) {
                hit_speed = hit_speed.max(b.vz.abs());
                if b.is_boulder && b.vz.abs() > 7.5 {
                    boulder_smashes.push((b.x, b.y, (test_z as f32 + 0.5) * VOXEL_SCALE, 1.9));
                    b.vz *= 0.55;
                } else {
                    b.vz = -b.vz * rest;
                    b.avz *= 0.7;
                }
            } else {
                b.z = nz;
            }

            let ny = b.y + b.vy * dt;
            let test_y = if b.vy > 0.0 {
                ((ny + hs) * INV_VOXEL_SCALE).floor() as i32
            } else {
                ((ny - hs) * INV_VOXEL_SCALE).floor() as i32
            };
            if is_solid(world.get(
                (b.x * INV_VOXEL_SCALE).floor() as i32,
                test_y,
                (b.z * INV_VOXEL_SCALE).floor() as i32,
            )) {
                hit_speed = hit_speed.max(b.vy.abs());
                if b.is_boulder && b.vy.abs() > 9.5 {
                    boulder_smashes.push((b.x, (test_y as f32 + 0.5) * VOXEL_SCALE, b.z, 2.0));
                    b.vy = -b.vy * 0.38;
                } else {
                    if b.vy < 0.0 {
                        b.y = (test_y + 1) as f32 * VOXEL_SCALE + hs;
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

        // Spawn tiny dust puffs for strongest debris impacts
        let imp_count = (self.impact_events.len() / 5).min(3);
        let mut imp_bursts: [(f32, f32, f32, u8); 3] = [(0.0, 0.0, 0.0, 3); 3];
        for k in 0..imp_count {
            imp_bursts[k] = (
                self.impact_events[k * 5],
                self.impact_events[k * 5 + 1],
                self.impact_events[k * 5 + 2],
                self.impact_events[k * 5 + 4] as u8,
            );
        }
        for k in 0..imp_count {
            let (ix, iy, iz, imat) = imp_bursts[k];
            self.spawn_burst_at(ix, iy, iz, 4, imat, false);
        }
    }

    fn player_collides(world: &World, x: f32, y: f32, z: f32) -> bool {
        let r = 0.28f32;
        let h = 1.72f32;
        let min_x = ((x - r) * INV_VOXEL_SCALE).floor() as i32;
        let max_x = ((x + r) * INV_VOXEL_SCALE).floor() as i32;
        let min_y = (y * INV_VOXEL_SCALE).floor() as i32;
        let max_y = ((y + h) * INV_VOXEL_SCALE).floor() as i32;
        let min_z = ((z - r) * INV_VOXEL_SCALE).floor() as i32;
        let max_z = ((z + r) * INV_VOXEL_SCALE).floor() as i32;

        for vy in min_y..=max_y {
            for vz in min_z..=max_z {
                for vx in min_x..=max_x {
                    if vy < 2 {
                        return true;
                    }
                    if !world.in_bounds(vx, vy, vz) {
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
        world: &mut World,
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
            p.x += p.vx * dt;
            p.y = (p.y + p.vy * dt).max(2.0);
            p.z += p.vz * dt;
            p.grounded = false;
            let px = p.x;
            let pz = p.z;
            let desired_ocx = (px / 3.2).floor() as i32 - 4;
            let desired_ocz = (pz / 3.2).floor() as i32 - 4;
            if desired_ocx != world.origin_cx || desired_ocz != world.origin_cz {
                self.dirty_chunk_mask |= world.shift_origin(desired_ocx, desired_ocz);
            }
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

        let in_water = world.get(
            (p.x * INV_VOXEL_SCALE).floor() as i32,
            ((p.y + 0.5) * INV_VOXEL_SCALE).floor() as i32,
            (p.z * INV_VOXEL_SCALE).floor() as i32,
        ) == MAT_WATER;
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

        // X axis with smooth 0.25m curb / 0.55m / 1.05m auto step-up
        let nx = p.x + p.vx * dt;
        if !Self::player_collides(world, nx, p.y, p.z) {
            p.x = nx;
        } else if p.grounded && !Self::player_collides(world, nx, p.y + 0.25, p.z) {
            p.x = nx;
            p.y += 0.22;
        } else if p.grounded && !Self::player_collides(world, nx, p.y + 0.55, p.z) {
            p.x = nx;
            p.y += 0.52;
        } else if p.grounded && !Self::player_collides(world, nx, p.y + 1.05, p.z) {
            p.x = nx;
            p.y += 1.02;
        } else {
            p.vx = 0.0;
        }

        // Z axis with smooth 0.25m curb / 0.55m / 1.05m auto step-up
        let nz = p.z + p.vz * dt;
        if !Self::player_collides(world, p.x, p.y, nz) {
            p.z = nz;
        } else if p.grounded && !Self::player_collides(world, p.x, p.y + 0.25, nz) {
            p.z = nz;
            p.y += 0.22;
        } else if p.grounded && !Self::player_collides(world, p.x, p.y + 0.55, nz) {
            p.z = nz;
            p.y += 0.52;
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
                p.y = ((ny * INV_VOXEL_SCALE).floor() + 1.0) * VOXEL_SCALE + 0.001;
                p.grounded = true;
            }
            p.vy = 0.0;
        }

        if p.grounded {
            let horiz_spd = (p.vx * p.vx + p.vz * p.vz).sqrt();
            p.walk_dist += horiz_spd * dt;
        }

        // Stream infinite 10cm world chunks as the player crosses 3.2m chunk boundaries
        let px = p.x;
        let pz = p.z;
        let desired_ocx = (px / 3.2).floor() as i32 - 4;
        let desired_ocz = (pz / 3.2).floor() as i32 - 4;
        if desired_ocx != world.origin_cx || desired_ocz != world.origin_cz {
            self.dirty_chunk_mask |= world.shift_origin(desired_ocx, desired_ocz);
        }
    }
}
