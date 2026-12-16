// Material catalog and infinite streaming micro-voxel world (256 x 288 x 256 sliding window at 0.1m / 10cm per voxel!)
// 8 x 8 = 64 toroidal chunks of 32 x 288 x 32 (3.2m x 28.8m x 3.2m each = 25.6m x 28.8m x 25.6m active 10cm window).
// Procedurally generates infinite cities (Downtown, Commercial, Residential, Park), outer city (Suburbs, Industrial),
// and wild/rural biomes (Dense Woods, Farmland, Highlands, Countryside) with zero hard boundaries anywhere!

use std::collections::HashMap;

pub const WORLD_X: usize = 256; // 25.6m active 10cm window
pub const WORLD_Y: usize = 288; // 28.8m vertical height at 10cm precision
pub const WORLD_Z: usize = 256; // 25.6m active 10cm window
pub const WORLD_VOL: usize = WORLD_X * WORLD_Y * WORLD_Z; // 18,874,368 bytes (~18.0 MB)

pub const CHUNK_SIZE: usize = 32; // 32 * 0.1m = 3.2m physical chunk (power of 2 -> 6 exact LODs: 10cm..3.2m!)
pub const CHUNKS_X: usize = WORLD_X / CHUNK_SIZE; // 8
pub const CHUNKS_Z: usize = WORLD_Z / CHUNK_SIZE; // 8
#[allow(dead_code)]
pub const NUM_CHUNKS: usize = CHUNKS_X * CHUNKS_Z; // 64 (exact fit in u64 dirty mask!)

pub const VOXEL_SCALE: f32 = 0.1; // 10 centimeters per voxel!
pub const INV_VOXEL_SCALE: f32 = 10.0;

pub const MAT_AIR: u8 = 0;
pub const MAT_GRASS: u8 = 1;
pub const MAT_DIRT: u8 = 2;
pub const MAT_LIMESTONE: u8 = 3;   // Sidewalks, curbs, concrete, stone facades
pub const MAT_SLATE: u8 = 4;       // Asphalt roads, dark roofs, car tires, steel
pub const MAT_TERRACOTTA: u8 = 5;  // Brick houses, red roofs, red cars, barns
pub const MAT_TIMBER: u8 = 6;      // Tree trunks, timber trim, benches, fences
pub const MAT_PLASTER: u8 = 7;     // White/cream stucco houses, road markings, vans
pub const MAT_FOLIAGE_OAK: u8 = 8; // Park, suburban & woods oak trees
pub const MAT_FOLIAGE_PINE: u8 = 9;// Cypress / alpine pine trees
pub const MAT_WATER: u8 = 10;      // Park fountains, ponds, rivers
pub const MAT_SAND: u8 = 11;       // Riverbanks, park paths, hay bales
pub const MAT_LANTERN: u8 = 12;    // Streetlights, car headlights, warm windows (Emissive)
pub const MAT_COPPER: u8 = 13;     // Skyscraper glass/teal facades, teal cars, domes
pub const MAT_FLOWER: u8 = 14;     // Park flowerbeds, yellow road stripes, taxis
pub const MAT_BEDROCK: u8 = 15;

#[derive(Copy, Clone)]
pub struct MaterialProps {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub jitter: f32,
    pub absorption: f32,
    pub restitution: f32,
    #[allow(dead_code)]
    pub emissive: bool,
    pub solid: bool,
}

pub const MATERIALS: [MaterialProps; 16] = [
    MaterialProps { r: 0.0, g: 0.0, b: 0.0, jitter: 0.0, absorption: 0.0, restitution: 0.0, emissive: false, solid: false },
    MaterialProps { r: 0.34, g: 0.56, b: 0.23, jitter: 0.050, absorption: 0.62, restitution: 0.25, emissive: false, solid: true },
    MaterialProps { r: 0.42, g: 0.30, b: 0.20, jitter: 0.045, absorption: 0.55, restitution: 0.20, emissive: false, solid: true },
    MaterialProps { r: 0.78, g: 0.75, b: 0.69, jitter: 0.036, absorption: 0.07, restitution: 0.45, emissive: false, solid: true },
    MaterialProps { r: 0.25, g: 0.27, b: 0.31, jitter: 0.028, absorption: 0.06, restitution: 0.50, emissive: false, solid: true },
    MaterialProps { r: 0.76, g: 0.34, b: 0.23, jitter: 0.048, absorption: 0.14, restitution: 0.42, emissive: false, solid: true },
    MaterialProps { r: 0.44, g: 0.29, b: 0.17, jitter: 0.042, absorption: 0.26, restitution: 0.38, emissive: false, solid: true },
    MaterialProps { r: 0.90, g: 0.87, b: 0.80, jitter: 0.026, absorption: 0.12, restitution: 0.40, emissive: false, solid: true },
    MaterialProps { r: 0.25, g: 0.49, b: 0.20, jitter: 0.060, absorption: 0.76, restitution: 0.18, emissive: false, solid: true },
    MaterialProps { r: 0.14, g: 0.33, b: 0.22, jitter: 0.048, absorption: 0.72, restitution: 0.18, emissive: false, solid: true },
    MaterialProps { r: 0.16, g: 0.52, b: 0.68, jitter: 0.030, absorption: 0.05, restitution: 0.10, emissive: false, solid: false },
    MaterialProps { r: 0.79, g: 0.73, b: 0.56, jitter: 0.038, absorption: 0.48, restitution: 0.22, emissive: false, solid: true },
    MaterialProps { r: 1.00, g: 0.78, b: 0.32, jitter: 0.020, absorption: 0.18, restitution: 0.45, emissive: true, solid: true },
    MaterialProps { r: 0.28, g: 0.54, b: 0.62, jitter: 0.032, absorption: 0.04, restitution: 0.60, emissive: false, solid: true },
    MaterialProps { r: 0.92, g: 0.68, b: 0.18, jitter: 0.055, absorption: 0.50, restitution: 0.20, emissive: false, solid: true },
    MaterialProps { r: 0.22, g: 0.24, b: 0.27, jitter: 0.030, absorption: 0.05, restitution: 0.55, emissive: false, solid: true },
];

#[inline]
pub fn local_idx(lx: usize, ly: usize, lz: usize) -> usize {
    lx + lz * WORLD_X + ly * (WORLD_X * WORLD_Z)
}

#[inline]
pub fn is_solid(mat: u8) -> bool {
    MATERIALS[(mat & 15) as usize].solid
}

#[inline]
pub fn is_opaque(mat: u8) -> bool {
    mat != MAT_AIR && mat != MAT_WATER
}

/// Maps any signed global chunk coordinate `(cx, cz)` to a toroidal GPU slot `0..63`.
#[inline]
pub fn toroidal_slot(cx: i32, cz: i32) -> usize {
    let sx = cx.rem_euclid(CHUNKS_X as i32) as usize;
    let sz = cz.rem_euclid(CHUNKS_Z as i32) as usize;
    sx + sz * CHUNKS_X
}

#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

#[inline]
pub fn hash_3i(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(374761393)
            ^ (y as u32).wrapping_mul(668265263)
            ^ (z as u32).wrapping_mul(2147483647)
            ^ seed.wrapping_mul(1274126177),
    );
    (h & 0x00ff_ffff) as f32 / 16777215.0
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_2d(x: f32, z: f32, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iz = z.floor() as i32;
    let fx = smoothstep(x - ix as f32);
    let fz = smoothstep(z - iz as f32);

    let v00 = hash_3i(ix, 0, iz, seed);
    let v10 = hash_3i(ix + 1, 0, iz, seed);
    let v01 = hash_3i(ix, 0, iz + 1, seed);
    let v11 = hash_3i(ix + 1, 0, iz + 1, seed);

    let a = v00 + (v10 - v00) * fx;
    let b = v01 + (v11 - v01) * fx;
    a + (b - a) * fz
}

fn fbm_2d(x: f32, z: f32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    for i in 0..4 {
        sum += value_noise_2d(x * freq, z * freq, seed.wrapping_add(i * 97)) * amp;
        freq *= 2.04;
        amp *= 0.48;
    }
    sum
}

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum DistrictKind {
    Downtown,
    Commercial,
    Residential,
    Park,
    Suburbs,
    Industrial,
    Woods,
    Farmland,
    Highlands,
    Countryside,
}

#[inline]
pub fn is_urban_district(d: DistrictKind) -> bool {
    matches!(
        d,
        DistrictKind::Downtown
            | DistrictKind::Commercial
            | DistrictKind::Residential
            | DistrictKind::Park
            | DistrictKind::Suburbs
            | DistrictKind::Industrial
    )
}

// Each city block is 320 x 320 micro-voxels = 32.0m x 32.0m (10 x 10 chunks of 3.2m)
pub const BLOCK_V: i32 = 320;
pub const CITY_GRADE_Y: i32 = 80; // 8.0m city street elevation (leaves 20.8m vertical space above street!)
pub const WATER_LEVEL_Y: i32 = 60; // 6.0m river/water elevation

pub struct World {
    pub voxels: Vec<u8>,
    pub seed: u32,
    pub origin_cx: i32,
    pub origin_cz: i32,
    pub total_solid: u32,
    pub destroyed_count: u32,
    pub placed_count: u32,
    pub beacon_pos: [f32; 3], // global meters
    pub spawn_pos: [f32; 3],  // global meters
    // Sparse global edit persistence so destroyed craters & built blocks survive infinite streaming!
    pub edits: HashMap<(i32, i32, i32), u8>,
}

impl World {
    pub fn new() -> Self {
        Self {
            voxels: vec![MAT_AIR; WORLD_VOL],
            seed: 42,
            origin_cx: -4,
            origin_cz: -4,
            total_solid: 0,
            destroyed_count: 0,
            placed_count: 0,
            beacon_pos: [-8.0, 10.5, 12.0],
            spawn_pos: [4.5, 9.5, -10.5],
            edits: HashMap::new(),
        }
    }

    #[inline]
    pub fn in_bounds(&self, gx: i32, gy: i32, gz: i32) -> bool {
        let lx = gx - self.origin_cx * CHUNK_SIZE as i32;
        let lz = gz - self.origin_cz * CHUNK_SIZE as i32;
        lx >= 0 && lx < WORLD_X as i32 && gy >= 0 && gy < WORLD_Y as i32 && lz >= 0 && lz < WORLD_Z as i32
    }

    #[inline]
    pub fn to_local(&self, gx: i32, gy: i32, gz: i32) -> Option<(usize, usize, usize)> {
        let lx = gx - self.origin_cx * CHUNK_SIZE as i32;
        let lz = gz - self.origin_cz * CHUNK_SIZE as i32;
        if lx >= 0 && lx < WORLD_X as i32 && gy >= 0 && gy < WORLD_Y as i32 && lz >= 0 && lz < WORLD_Z as i32 {
            Some((lx as usize, gy as usize, lz as usize))
        } else {
            None
        }
    }

    #[inline]
    pub fn get(&self, gx: i32, gy: i32, gz: i32) -> u8 {
        if let Some((lx, ly, lz)) = self.to_local(gx, gy, gz) {
            self.voxels[local_idx(lx, ly, lz)]
        } else {
            MAT_AIR
        }
    }

    #[inline]
    pub fn set(&mut self, gx: i32, gy: i32, gz: i32, mat: u8) {
        if let Some((lx, ly, lz)) = self.to_local(gx, gy, gz) {
            let i = local_idx(lx, ly, lz);
            let prev = self.voxels[i];
            self.voxels[i] = mat;
            if prev == MAT_AIR && mat != MAT_AIR {
                self.total_solid = self.total_solid.saturating_add(1);
            } else if prev != MAT_AIR && mat == MAT_AIR {
                self.total_solid = self.total_solid.saturating_sub(1);
            }
        }
    }

    #[inline]
    pub fn set_edited(&mut self, gx: i32, gy: i32, gz: i32, mat: u8) {
        self.set(gx, gy, gz, mat);
        self.edits.insert((gx, gy, gz), mat);
    }

    pub fn surface_height(&self, gx: i32, gz: i32) -> i32 {
        for y in (1..WORLD_Y as i32).rev() {
            let m = self.get(gx, y, gz);
            if is_solid(m) || m == MAT_WATER {
                return y;
            }
        }
        1
    }

    pub fn block_urbanity(bx: i32, bz: i32, seed: u32) -> f32 {
        let macro_n = fbm_2d(bx as f32 * 0.14 + 7.3, bz as f32 * 0.14 - 4.1, seed.wrapping_add(19));
        let d_start = ((bx as f32).hypot(bz as f32) / 2.6).min(1.0);
        let start_boost = (1.0 - smoothstep(d_start)) * 0.42;
        (macro_n + start_boost).clamp(0.0, 1.0)
    }

    pub fn classify_block(bx: i32, bz: i32, seed: u32) -> DistrictKind {
        let rot = (hash_u32(seed.wrapping_mul(31)) & 3) as usize;
        const CENTRAL_BLOCKS: [(i32, i32); 4] = [(0, 0), (-1, 0), (-1, -1), (0, -1)];
        const CENTRAL_KINDS: [DistrictKind; 4] = [
            DistrictKind::Park,
            DistrictKind::Downtown,
            DistrictKind::Commercial,
            DistrictKind::Residential,
        ];
        for i in 0..4 {
            let (cbx, cbz) = CENTRAL_BLOCKS[(i + rot) & 3];
            if bx == cbx && bz == cbz {
                return CENTRAL_KINDS[i];
            }
        }

        let u = Self::block_urbanity(bx, bz, seed);
        let h = hash_3i(bx, 13, bz, seed.wrapping_add(503));
        if u > 0.64 {
            if h < 0.18 {
                DistrictKind::Park
            } else if h < 0.66 {
                DistrictKind::Downtown
            } else {
                DistrictKind::Commercial
            }
        } else if u > 0.46 {
            if h < 0.20 {
                DistrictKind::Park
            } else if h < 0.46 {
                DistrictKind::Commercial
            } else {
                DistrictKind::Residential
            }
        } else if u > 0.30 {
            if h < 0.14 {
                DistrictKind::Park
            } else if h < 0.48 {
                DistrictKind::Industrial
            } else {
                DistrictKind::Suburbs
            }
        } else {
            let forest_n = fbm_2d(bx as f32 * 0.22 - 5.1, bz as f32 * 0.22 + 9.4, seed.wrapping_add(911));
            let mtn_n = fbm_2d(bx as f32 * 0.17 + 13.7, bz as f32 * 0.17 - 8.2, seed.wrapping_add(1301));
            if mtn_n > 0.64 {
                DistrictKind::Highlands
            } else if forest_n > 0.48 {
                DistrictKind::Woods
            } else if h < 0.46 {
                DistrictKind::Farmland
            } else {
                DistrictKind::Countryside
            }
        }
    }

    pub fn terrain_height_at(&self, gx: i32, gz: i32) -> i32 {
        let fx = gx as f32 * VOXEL_SCALE;
        let fz = gz as f32 * VOXEL_SCALE;
        let bx = gx.div_euclid(BLOCK_V);
        let bz = gz.div_euclid(BLOCK_V);

        let u = Self::block_urbanity(bx, bz, self.seed);
        let urban_flat = smoothstep(((u - 0.22) / 0.14).clamp(0.0, 1.0));

        let n = fbm_2d(fx * 0.024, fz * 0.024, self.seed);
        let detail = fbm_2d(fx * 0.085, fz * 0.085, self.seed.wrapping_add(313));
        let mut country_h = 62.0 + n * 75.0 + detail * 16.0;

        let mtn_n = fbm_2d(fx * 0.0055 + 13.7, fz * 0.0055 - 8.2, self.seed.wrapping_add(1301));
        if mtn_n > 0.56 {
            let mt = smoothstep(((mtn_n - 0.56) / 0.24).clamp(0.0, 1.0));
            country_h += mt * 95.0;
        }

        let river_wave = fbm_2d(fx * 0.012 + 3.0, fz * 0.012 - 2.0, self.seed.wrapping_add(777));
        let river_band = (river_wave - 0.5).abs();
        if river_band < 0.055 {
            let t = 1.0 - smoothstep(river_band / 0.055);
            country_h -= t * 44.0;
        }

        let h = country_h * (1.0 - urban_flat) + (CITY_GRADE_Y as f32) * urban_flat;
        (h.round() as i32).clamp(16, (WORLD_Y - 40) as i32)
    }

    pub fn generate(&mut self, seed: u32) {
        self.seed = seed;
        self.voxels.fill(MAT_AIR);
        self.edits.clear();
        self.total_solid = 0;
        self.destroyed_count = 0;
        self.placed_count = 0;

        // Place initial acoustic beacon inside the primary Downtown landmark tower (placed near the intersection!)
        let rot = (hash_u32(seed.wrapping_mul(31)) & 3) as usize;
        const CENTRAL_BLOCKS: [(i32, i32); 4] = [(0, 0), (-1, 0), (-1, -1), (0, -1)];
        let (dt_bx, dt_bz) = CENTRAL_BLOCKS[(1 + rot) & 3];

        // Center the 25.6m x 25.6m 10cm active window around the Downtown landmark tower + central avenue
        let tower_gx = dt_bx * BLOCK_V + 120; // 12.0m inside block
        let tower_gz = dt_bz * BLOCK_V + 120;
        let tower_cx_m = tower_gx as f32 * VOXEL_SCALE;
        let tower_cz_m = tower_gz as f32 * VOXEL_SCALE;
        self.beacon_pos = [tower_cx_m, (CITY_GRADE_Y as f32) * VOXEL_SCALE + 2.5, tower_cz_m];

        // Spawn on the avenue right in front of the Downtown tower & Park intersection!
        let sx_m = tower_cx_m - 6.0;
        let sz_m = tower_cz_m - 7.5;
        self.origin_cx = (tower_cx_m / 3.2).floor() as i32 - 4;
        self.origin_cz = (tower_cz_m / 3.2).floor() as i32 - 4;

        for cz in self.origin_cz..(self.origin_cz + CHUNKS_Z as i32) {
            for cx in self.origin_cx..(self.origin_cx + CHUNKS_X as i32) {
                self.generate_chunk(cx, cz);
            }
        }

        let ground_v = self.surface_height(
            (sx_m * INV_VOXEL_SCALE) as i32,
            (sz_m * INV_VOXEL_SCALE) as i32,
        );
        self.spawn_pos = [sx_m, (ground_v + 1) as f32 * VOXEL_SCALE + 0.12, sz_m];
    }

    /// Ultra-fast in-place shift using row-wise `copy_within` (WASM `memory.copy`)!
    pub fn shift_origin(&mut self, new_origin_cx: i32, new_origin_cz: i32) -> u64 {
        let dcx = new_origin_cx - self.origin_cx;
        let dcz = new_origin_cz - self.origin_cz;
        if dcx == 0 && dcz == 0 {
            return 0;
        }

        let old_origin_cx = self.origin_cx;
        let old_origin_cz = self.origin_cz;
        let mut dirty_mask = 0u64;

        if dcx.abs() >= CHUNKS_X as i32 || dcz.abs() >= CHUNKS_Z as i32 {
            self.origin_cx = new_origin_cx;
            self.origin_cz = new_origin_cz;
            self.voxels.fill(MAT_AIR);
            self.total_solid = 0;
            for cz in self.origin_cz..(self.origin_cz + CHUNKS_Z as i32) {
                for cx in self.origin_cx..(self.origin_cx + CHUNKS_X as i32) {
                    self.generate_chunk(cx, cz);
                    dirty_mask |= 1u64 << toroidal_slot(cx, cz);
                }
            }
            return dirty_mask;
        }

        let shift_x = dcx * CHUNK_SIZE as i32;
        let shift_z = dcz * CHUNK_SIZE as i32;
        let wz = WORLD_Z as i32;

        let z_fwd = shift_z >= 0;
        for y in 0..WORLD_Y {
            let y_off = y * WORLD_X * WORLD_Z;
            for zi in 0..WORLD_Z {
                let nz = if z_fwd { zi as i32 } else { (WORLD_Z - 1 - zi) as i32 };
                let oz = nz + shift_z;
                let nz_off = y_off + (nz as usize) * WORLD_X;
                if oz < 0 || oz >= wz {
                    self.voxels[nz_off..nz_off + WORLD_X].fill(MAT_AIR);
                    continue;
                }
                let oz_off = y_off + (oz as usize) * WORLD_X;
                if shift_x == 0 {
                    self.voxels.copy_within(oz_off..oz_off + WORLD_X, nz_off);
                } else if shift_x > 0 {
                    let s = shift_x as usize;
                    let keep = WORLD_X - s;
                    self.voxels.copy_within(oz_off + s..oz_off + WORLD_X, nz_off);
                    self.voxels[nz_off + keep..nz_off + WORLD_X].fill(MAT_AIR);
                } else {
                    let s = (-shift_x) as usize;
                    let keep = WORLD_X - s;
                    self.voxels.copy_within(oz_off..oz_off + keep, nz_off + s);
                    self.voxels[nz_off..nz_off + s].fill(MAT_AIR);
                }
            }
        }

        self.origin_cx = new_origin_cx;
        self.origin_cz = new_origin_cz;

        for cz in self.origin_cz..(self.origin_cz + CHUNKS_Z as i32) {
            for cx in self.origin_cx..(self.origin_cx + CHUNKS_X as i32) {
                let was_loaded = cx >= old_origin_cx
                    && cx < old_origin_cx + CHUNKS_X as i32
                    && cz >= old_origin_cz
                    && cz < old_origin_cz + CHUNKS_Z as i32;
                if !was_loaded {
                    self.generate_chunk(cx, cz);
                    dirty_mask |= 1u64 << toroidal_slot(cx, cz);
                    for &(nx, nz) in &[(cx - 1, cz), (cx + 1, cz), (cx, cz - 1), (cx, cz + 1)] {
                        if nx >= self.origin_cx
                            && nx < self.origin_cx + CHUNKS_X as i32
                            && nz >= self.origin_cz
                            && nz < self.origin_cz + CHUNKS_Z as i32
                        {
                            dirty_mask |= 1u64 << toroidal_slot(nx, nz);
                        }
                    }
                }
            }
        }

        dirty_mask
    }

    /// Deterministically generates one 32 x 288 x 32 (3.2m x 28.8m x 3.2m) 10cm micro-voxel chunk.
    pub fn generate_chunk(&mut self, world_cx: i32, world_cz: i32) {
        let gx0 = world_cx * CHUNK_SIZE as i32;
        let gz0 = world_cz * CHUNK_SIZE as i32;
        let gx1 = gx0 + CHUNK_SIZE as i32;
        let gz1 = gz0 + CHUNK_SIZE as i32;

        // 1. Base ground, roads, sidewalks, rivers & organic terrain
        for gz in gz0..gz1 {
            let bz = gz.div_euclid(BLOCK_V);
            let lbz = gz.rem_euclid(BLOCK_V);
            for gx in gx0..gx1 {
                let bx = gx.div_euclid(BLOCK_V);
                let lbx = gx.rem_euclid(BLOCK_V);
                let district = Self::classify_block(bx, bz, self.seed);
                let is_urban = is_urban_district(district);
                let hi = if is_urban {
                    // Crisp 20cm raised sidewalk curb above asphalt road!
                    let on_road = lbx < 40 || lbz < 40;
                    if on_road { CITY_GRADE_Y } else { CITY_GRADE_Y + 2 }
                } else {
                    self.terrain_height_at(gx, gz)
                };

                let Some((lx, _, lz)) = self.to_local(gx, 0, gz) else {
                    continue;
                };
                self.voxels[local_idx(lx, 0, lz)] = MAT_BEDROCK;
                self.voxels[local_idx(lx, 1, lz)] = MAT_BEDROCK;
                let top_mat = if is_urban {
                    Self::urban_surface_mat(bx, bz, lbx, lbz, district)
                } else if hi <= WATER_LEVEL_Y + 6 {
                    MAT_SAND
                } else if district == DistrictKind::Highlands && hi >= 120 {
                    if hi >= 165 { MAT_SLATE } else { MAT_LIMESTONE }
                } else if district == DistrictKind::Farmland && lbx >= 36 && lbx < 284 && lbz >= 36 && lbz < 284 {
                    if (lbx / 12) % 2 == 0 { MAT_DIRT } else if (bx + bz) & 1 == 0 { MAT_GRASS } else { MAT_SAND }
                } else if hi >= 150 {
                    MAT_LIMESTONE
                } else {
                    MAT_GRASS
                };

                let dirt_bottom = (hi - 14).max(2);
                for y in 2..hi {
                    let m = if y >= dirt_bottom && hi < 145 {
                        if !is_urban && hi <= WATER_LEVEL_Y + 6 { MAT_SAND } else { MAT_DIRT }
                    } else if y < 28 {
                        MAT_SLATE
                    } else {
                        MAT_LIMESTONE
                    };
                    self.voxels[local_idx(lx, y as usize, lz)] = m;
                }
                self.voxels[local_idx(lx, hi as usize, lz)] = top_mat;
                self.total_solid = self.total_solid.saturating_add(hi as u32 + 1);

                if !is_urban && hi < WATER_LEVEL_Y {
                    for y in (hi + 1)..=WATER_LEVEL_Y {
                        self.voxels[local_idx(lx, y as usize, lz)] = MAT_WATER;
                    }
                }
            }
        }

        // 2. Populate overlapping 32m x 32m city/biome blocks using clipped 10cm builders
        let bx0 = gx0.div_euclid(BLOCK_V);
        let bz0 = gz0.div_euclid(BLOCK_V);
        let bx1 = (gx1 - 1).div_euclid(BLOCK_V);
        let bz1 = (gz1 - 1).div_euclid(BLOCK_V);

        for bz in bz0..=bz1 {
            for bx in bx0..=bx1 {
                let district = Self::classify_block(bx, bz, self.seed);
                self.populate_block_into_chunk(bx, bz, district, gx0, gz0, gx1, gz1);
            }
        }

        // 3. Re-apply any persistent player edits inside this chunk
        if !self.edits.is_empty() {
            let mut to_apply: Vec<((i32, i32, i32), u8)> = Vec::new();
            for (&(ex, ey, ez), &m) in &self.edits {
                if ex >= gx0 && ex < gx1 && ez >= gz0 && ez < gz1 {
                    to_apply.push(((ex, ey, ez), m));
                }
            }
            for ((ex, ey, ez), m) in to_apply {
                self.set(ex, ey, ez, m);
            }
        }
    }

    #[inline]
    pub fn urban_surface_mat(_bx: i32, _bz: i32, lbx: i32, lbz: i32, district: DistrictKind) -> u8 {
        // 4.0m wide two-lane asphalt road along [0..40)
        let on_x_road = lbx < 40;
        let on_z_road = lbz < 40;
        if on_x_road || on_z_road {
            // Crisp 40cm white crosswalk bars near intersections
            if on_x_road && !on_z_road && ((lbz >= 44 && lbz <= 56) || (lbz >= 304 && lbz <= 316)) && ((lbx / 4) % 2 == 1) {
                return MAT_PLASTER;
            }
            if on_z_road && !on_x_road && ((lbx >= 44 && lbx <= 56) || (lbx >= 304 && lbx <= 316)) && ((lbz / 4) % 2 == 1) {
                return MAT_PLASTER;
            }
            // Crisp 20cm dashed yellow centerline
            if on_x_road && !on_z_road && (lbx == 19 || lbx == 20) && (lbz % 30 < 14) && lbz >= 60 && lbz <= 298 {
                return MAT_FLOWER;
            }
            if on_z_road && !on_x_road && (lbz == 19 || lbz == 20) && (lbx % 30 < 14) && lbx >= 60 && lbx <= 298 {
                return MAT_FLOWER;
            }
            return MAT_SLATE;
        }
        // 1.5m wide limestone sidewalk ring: [40..55) and [305..320)
        let on_sidewalk = lbx < 55 || lbx >= 305 || lbz < 55 || lbz >= 305;
        if on_sidewalk {
            return MAT_LIMESTONE;
        }
        match district {
            DistrictKind::Park => {
                if (lbx >= 170 && lbx <= 188) || (lbz >= 170 && lbz <= 188) {
                    MAT_SAND
                } else {
                    MAT_GRASS
                }
            }
            DistrictKind::Residential | DistrictKind::Suburbs => MAT_GRASS,
            DistrictKind::Downtown | DistrictKind::Commercial | DistrictKind::Industrial => MAT_LIMESTONE,
            DistrictKind::Woods | DistrictKind::Farmland | DistrictKind::Highlands | DistrictKind::Countryside => MAT_GRASS,
        }
    }

    #[inline]
    fn set_in_chunk(&mut self, gx: i32, gy: i32, gz: i32, mat: u8, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        if gx >= gx0 && gx < gx1 && gz >= gz0 && gz < gz1 && gy > 1 && gy < WORLD_Y as i32 {
            self.set(gx, gy, gz, mat);
        }
    }

    /// Ultra-fast clipped solid box fill in 10cm voxel coords `[x0..x1, y0..y1, z0..z1)`.
    #[allow(clippy::too_many_arguments)]
    fn fill_box_in_chunk(
        &mut self,
        x0: i32, y0: i32, z0: i32,
        x1: i32, y1: i32, z1: i32,
        mat: u8,
        gx0: i32, gz0: i32, gx1: i32, gz1: i32,
    ) {
        let cx0 = x0.max(gx0);
        let cx1 = x1.min(gx1);
        let cz0 = z0.max(gz0);
        let cz1 = z1.min(gz1);
        let cy0 = y0.max(2);
        let cy1 = y1.min(WORLD_Y as i32);
        if cx0 >= cx1 || cz0 >= cz1 || cy0 >= cy1 {
            return;
        }
        let lx0 = (cx0 - self.origin_cx * CHUNK_SIZE as i32) as usize;
        let lx1 = (cx1 - self.origin_cx * CHUNK_SIZE as i32) as usize;
        let lz0 = (cz0 - self.origin_cz * CHUNK_SIZE as i32) as usize;
        let lz1 = (cz1 - self.origin_cz * CHUNK_SIZE as i32) as usize;
        for y in cy0..cy1 {
            let y_off = (y as usize) * WORLD_X * WORLD_Z;
            for lz in lz0..lz1 {
                let row = y_off + lz * WORLD_X;
                self.voxels[row + lx0..row + lx1].fill(mat);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_block_into_chunk(
        &mut self,
        bx: i32,
        bz: i32,
        district: DistrictKind,
        gx0: i32,
        gz0: i32,
        gx1: i32,
        gz1: i32,
    ) {
        let ox = bx * BLOCK_V;
        let oz = bz * BLOCK_V;
        let bseed = hash_u32(
            (bx as u32).wrapping_mul(73856093)
                ^ (bz as u32).wrapping_mul(19349663)
                ^ self.seed.wrapping_mul(83492791),
        );

        if !is_urban_district(district) {
            match district {
                DistrictKind::Woods => self.populate_woods_block(bx, bz, bseed, gx0, gz0, gx1, gz1),
                DistrictKind::Farmland => self.populate_farmland_block(bx, bz, bseed, gx0, gz0, gx1, gz1),
                DistrictKind::Highlands => self.populate_highlands_block(bx, bz, bseed, gx0, gz0, gx1, gz1),
                _ => self.populate_countryside_block(bx, bz, bseed, gx0, gz0, gx1, gz1),
            }
            return;
        }

        let road_y = CITY_GRADE_Y;
        let walk_y = CITY_GRADE_Y + 2;

        // 1. Slender 20cm streetlamps on the 4 sidewalk corners
        for &(lx, lz) in &[(44, 44), (310, 44), (44, 310), (310, 310)] {
            self.build_streetlamp(ox + lx, walk_y, oz + lz, gx0, gz0, gx1, gz1);
        }

        // 2. Detailed 10cm Procedural Cars along both roads!
        let car_palette = [MAT_TERRACOTTA, MAT_COPPER, MAT_PLASTER, MAT_FLOWER, MAT_SLATE];
        if (bseed & 3) != 0 {
            let car_z = 85 + ((bseed >> 2) % 140) as i32;
            let lane_x = if (bseed & 4) == 0 { 4 } else { 22 };
            let col = car_palette[((bseed >> 5) as usize) % car_palette.len()];
            let is_van = ((bseed >> 8) & 3) == 0;
            self.build_car(ox + lane_x, road_y + 1, oz + car_z, false, col, is_van, gx0, gz0, gx1, gz1);
        }
        if ((bseed >> 3) & 3) != 0 {
            let car_x = 85 + ((bseed >> 6) % 140) as i32;
            let lane_z = if (bseed & 8) == 0 { 4 } else { 22 };
            let col = car_palette[((bseed >> 10) as usize) % car_palette.len()];
            let is_van = ((bseed >> 12) & 3) == 0;
            self.build_car(ox + car_x, road_y + 1, oz + lane_z, true, col, is_van, gx0, gz0, gx1, gz1);
        }

        // 3. District-specific 10cm buildings, parks & outer-city landmarks
        match district {
            DistrictKind::Park => {
                self.build_city_park(ox, walk_y, oz, bseed, gx0, gz0, gx1, gz1);
            }
            DistrictKind::Downtown => {
                let h1 = 135 + (bseed % 50) as i32; // 13.5m..18.5m tall!
                let h2 = 95 + ((bseed >> 4) % 48) as i32; // 9.5m..14.3m tall!
                let style1 = (bseed >> 7) % 3;
                let style2 = (bseed >> 9) % 3;
                // Primary tower centered at (ox + 120, oz + 120) -> 80 x 80 (8m x 8m footprint!)
                self.build_skyscraper(ox + 80, walk_y, oz + 80, 80, 80, h1, style1, gx0, gz0, gx1, gz1);
                self.build_skyscraper(ox + 190, walk_y, oz + 185, 95, 95, h2, style2, gx0, gz0, gx1, gz1);
                self.build_oak_tree(ox + 235, walk_y + 1, oz + 115, bseed ^ 11, gx0, gz0, gx1, gz1);
                self.build_bench(ox + 100, walk_y + 1, oz + 225, true, gx0, gz0, gx1, gz1);
            }
            DistrictKind::Commercial => {
                let h1 = 72 + (bseed % 40) as i32;
                let h2 = 64 + ((bseed >> 4) % 36) as i32;
                let h3 = 82 + ((bseed >> 8) % 44) as i32;
                self.build_commercial_building(ox + 65, walk_y, oz + 65, 100, 85, h1, bseed, gx0, gz0, gx1, gz1);
                self.build_commercial_building(ox + 185, walk_y, oz + 65, 105, 85, h2, bseed.wrapping_add(17), gx0, gz0, gx1, gz1);
                self.build_commercial_building(ox + 65, walk_y, oz + 175, 225, 105, h3, bseed.wrapping_add(31), gx0, gz0, gx1, gz1);
            }
            DistrictKind::Residential => {
                let lots: [(i32, i32, u32); 4] = [
                    (68, 68, bseed),
                    (190, 68, bseed.wrapping_add(101)),
                    (68, 190, bseed.wrapping_add(202)),
                    (190, 190, bseed.wrapping_add(303)),
                ];
                for &(lx, lz, lseed) in &lots {
                    self.build_house(ox + lx, walk_y, oz + lz, lseed % 4, lseed, gx0, gz0, gx1, gz1);
                }
            }
            DistrictKind::Suburbs => {
                self.build_house(ox + 72, walk_y, oz + 72, bseed % 4, bseed, gx0, gz0, gx1, gz1);
                self.build_house(ox + 185, walk_y, oz + 185, (bseed >> 3) % 4, bseed.wrapping_add(149), gx0, gz0, gx1, gz1);
                // Crisp 10cm picket fence rails
                self.fill_box_in_chunk(ox + 65, walk_y + 1, oz + 170, ox + 295, walk_y + 8, oz + 172, MAT_TIMBER, gx0, gz0, gx1, gz1);
                self.fill_box_in_chunk(ox + 170, walk_y + 1, oz + 65, ox + 172, walk_y + 8, oz + 295, MAT_TIMBER, gx0, gz0, gx1, gz1);
                self.build_oak_tree(ox + 235, walk_y + 1, oz + 115, bseed ^ 41, gx0, gz0, gx1, gz1);
                self.build_oak_tree(ox + 115, walk_y + 1, oz + 235, bseed ^ 73, gx0, gz0, gx1, gz1);
            }
            DistrictKind::Industrial => {
                self.build_industrial_block(ox, walk_y, oz, bseed, gx0, gz0, gx1, gz1);
            }
            DistrictKind::Woods | DistrictKind::Farmland | DistrictKind::Highlands | DistrictKind::Countryside => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_streetlamp(&mut self, gx: i32, base_y: i32, gz: i32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        self.fill_box_in_chunk(gx, base_y + 1, gz, gx + 2, base_y + 42, gz + 2, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(gx - 1, base_y + 42, gz - 1, gx + 3, base_y + 46, gz + 3, MAT_LANTERN, gx0, gz0, gx1, gz1);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bench(&mut self, gx: i32, y: i32, gz: i32, along_x: bool, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        if along_x {
            // Legs, seat planks & backrest at 10cm detail!
            self.fill_box_in_chunk(gx, y, gz, gx + 2, y + 4, gz + 5, MAT_SLATE, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx + 16, y, gz, gx + 18, y + 4, gz + 5, MAT_SLATE, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx, y + 4, gz, gx + 18, y + 5, gz + 5, MAT_TIMBER, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx, y + 5, gz, gx + 18, y + 10, gz + 1, MAT_TIMBER, gx0, gz0, gx1, gz1);
        } else {
            self.fill_box_in_chunk(gx, y, gz, gx + 5, y + 4, gz + 2, MAT_SLATE, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx, y, gz + 16, gx + 5, y + 4, gz + 18, MAT_SLATE, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx, y + 4, gz, gx + 5, y + 5, gz + 18, MAT_TIMBER, gx0, gz0, gx1, gz1);
            self.fill_box_in_chunk(gx, y + 5, gz, gx + 1, y + 10, gz + 18, MAT_TIMBER, gx0, gz0, gx1, gz1);
        }
    }

    /// Detailed 10cm Procedural Car (3.8m x 1.6m x 1.5m = 38 x 16 x 15 voxels) with wheels, bumpers, headlights & cabin!
    #[allow(clippy::too_many_arguments)]
    fn build_car(
        &mut self,
        gx: i32, y: i32, gz: i32,
        along_x: bool,
        body_mat: u8,
        is_van: bool,
        gx0: i32, gz0: i32, gx1: i32, gz1: i32,
    ) {
        let len: i32 = if is_van { 42 } else { 36 };
        let wid: i32 = 16;
        // Bounding check before doing any work
        let (bx1, bz1) = if along_x { (gx + len, gz + wid) } else { (gx + wid, gz + len) };
        if bx1 <= gx0 || gx >= gx1 || bz1 <= gz0 || gz >= gz1 {
            return;
        }

        let place = |w: &mut Self, l0: i32, y0: i32, w0: i32, l1: i32, y1: i32, w1: i32, m: u8| {
            if along_x {
                w.fill_box_in_chunk(gx + l0, y + y0, gz + w0, gx + l1, y + y1, gz + w1, m, gx0, gz0, gx1, gz1);
            } else {
                w.fill_box_in_chunk(gx + w0, y + y0, gz + l0, gx + w1, y + y1, gz + l1, m, gx0, gz0, gx1, gz1);
            }
        };

        // 4 rubber tires (60cm tall x 30cm wide)
        place(self, 5, 0, 0, 11, 5, 3, MAT_SLATE);
        place(self, 5, 0, wid - 3, 11, 5, wid, MAT_SLATE);
        place(self, len - 11, 0, 0, len - 5, 5, 3, MAT_SLATE);
        place(self, len - 11, 0, wid - 3, len - 5, 5, wid, MAT_SLATE);

        // Chassis & lower body
        place(self, 1, 2, 1, len - 1, 8, wid - 1, body_mat);
        // Front & rear dark bumpers
        place(self, 0, 2, 1, 1, 5, wid - 1, MAT_SLATE);
        place(self, len - 1, 2, 1, len, 5, wid - 1, MAT_SLATE);
        // Glowing amber headlights & red taillights
        place(self, 0, 5, 2, 1, 7, 5, MAT_LANTERN);
        place(self, 0, 5, wid - 5, 1, 7, wid - 2, MAT_LANTERN);
        place(self, len - 1, 5, 2, len, 7, 5, MAT_TERRACOTTA);
        place(self, len - 1, 5, wid - 5, len, 7, wid - 2, MAT_TERRACOTTA);

        // Upper cabin (glass windows + painted roof)
        let cab_start = if is_van { 6 } else { 10 };
        let cab_end = if is_van { len - 2 } else { len - 8 };
        let cab_h = if is_van { 17 } else { 14 };
        place(self, cab_start, 8, 2, cab_end, cab_h - 1, wid - 2, MAT_COPPER);
        place(self, cab_start + 1, cab_h - 1, 2, cab_end - 1, cab_h, wid - 2, body_mat);
    }

    /// 10cm City Park with tiered stone fountain, water basin, gazebo, benches, flowerbeds & trees!
    #[allow(clippy::too_many_arguments)]
    fn build_city_park(&mut self, ox: i32, base_y: i32, oz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        let fcx = ox + 180;
        let fcz = oz + 180;
        // Circular-ish stone fountain rim & sparkling water basin (3.6m diameter)
        self.fill_box_in_chunk(fcx - 18, base_y + 1, fcz - 18, fcx + 18, base_y + 6, fcz + 18, MAT_LIMESTONE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(fcx - 15, base_y + 2, fcz - 15, fcx + 15, base_y + 6, fcz + 15, MAT_WATER, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(fcx - 3, base_y + 1, fcz - 3, fcx + 3, base_y + 18, fcz + 3, MAT_LIMESTONE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(fcx - 1, base_y + 18, fcz - 1, fcx + 1, base_y + 25, fcz + 1, MAT_WATER, gx0, gz0, gx1, gz1);

        // Flowerbeds
        for &(dx, dz) in &[(-42, -42), (32, -42), (-42, 32), (32, 32)] {
            self.fill_box_in_chunk(fcx + dx, base_y + 1, fcz + dz, fcx + dx + 12, base_y + 3, fcz + dz + 12, MAT_FLOWER, gx0, gz0, gx1, gz1);
        }

        // Benches
        self.build_bench(fcx - 45, base_y + 1, fcz - 24, true, gx0, gz0, gx1, gz1);
        self.build_bench(fcx + 28, base_y + 1, fcz + 22, true, gx0, gz0, gx1, gz1);

        // Park Gazebo in one quadrant
        let gzx = ox + 100;
        let gzz = oz + 100;
        self.fill_box_in_chunk(gzx - 16, base_y + 1, gzz - 16, gzx + 16, base_y + 3, gzz + 16, MAT_LIMESTONE, gx0, gz0, gx1, gz1);
        for &(px, pz) in &[(-14, -14), (12, -14), (-14, 12), (12, 12)] {
            self.fill_box_in_chunk(gzx + px, base_y + 3, gzz + pz, gzx + px + 2, base_y + 26, gzz + pz + 2, MAT_TIMBER, gx0, gz0, gx1, gz1);
        }
        self.fill_box_in_chunk(gzx - 18, base_y + 26, gzz - 18, gzx + 18, base_y + 29, gzz + 18, MAT_TERRACOTTA, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(gzx - 10, base_y + 29, gzz - 10, gzx + 10, base_y + 34, gzz + 10, MAT_TERRACOTTA, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(gzx - 2, base_y + 24, gzz - 2, gzx + 2, base_y + 26, gzz + 2, MAT_LANTERN, gx0, gz0, gx1, gz1);

        // Lush park trees
        for &(tx, tz, is_pine, s) in &[
            (250, 95, false, 1u32),
            (100, 250, true, 2),
            (250, 250, false, 3),
            (215, 225, true, 4),
        ] {
            if is_pine {
                self.build_cypress_tree(ox + tx, base_y + 1, oz + tz, bseed ^ s, gx0, gz0, gx1, gz1);
            } else {
                self.build_oak_tree(ox + tx, base_y + 1, oz + tz, bseed ^ s, gx0, gz0, gx1, gz1);
            }
        }
    }

    /// 10cm Downtown Skyscraper with crisp 30cm structural pillars, floor slabs, recessed glass curtain walls & spire!
    #[allow(clippy::too_many_arguments)]
    fn build_skyscraper(
        &mut self,
        x0: i32, base_y: i32, z0: i32,
        w: i32, d: i32, h: i32,
        style: u32,
        gx0: i32, gz0: i32, gx1: i32, gz1: i32,
    ) {
        if x0 + w <= gx0 || x0 >= gx1 || z0 + d <= gz0 || z0 >= gz1 {
            return;
        }
        let wall_mat = match style {
            0 => MAT_SLATE,
            1 => MAT_LIMESTONE,
            _ => MAT_PLASTER,
        };
        let glass_mat = MAT_COPPER;
        let floor_h = 30; // 3.0m per story!

        // Clipped exterior walls (30cm thick = 3 voxels)
        let cx0 = x0.max(gx0);
        let cx1 = (x0 + w).min(gx1);
        let cz0 = z0.max(gz0);
        let cz1 = (z0 + d).min(gz1);
        let top_y = (base_y + h).min(WORLD_Y as i32 - 2);

        for y in (base_y + 1)..=top_y {
            let dy = y - base_y;
            let in_floor = dy % floor_h;
            let is_slab = in_floor <= 2 || dy >= h - 3;
            for gz in cz0..cz1 {
                let dz = gz - z0;
                for gx in cx0..cx1 {
                    let dx = gx - x0;
                    let on_wall = dx < 3 || dx >= w - 3 || dz < 3 || dz >= d - 3;
                    if !on_wall {
                        // Interior floor slab every 3m
                        if in_floor == 0 && dy > 0 && dy < h {
                            self.set(gx, y, gz, MAT_LIMESTONE);
                        }
                        continue;
                    }
                    // Wide lobby entrance on front
                    if dz < 3 && dx >= w / 2 - 12 && dx <= w / 2 + 12 && dy <= 26 {
                        continue;
                    }
                    let is_corner = (dx < 5 || dx >= w - 5) && (dz < 5 || dz >= d - 5);
                    let is_mullion = (dx % 12 < 3) || (dz % 12 < 3);
                    let m = if is_corner || is_slab || is_mullion {
                        wall_mat
                    } else if in_floor >= 6 && in_floor <= 22 {
                        glass_mat
                    } else {
                        wall_mat
                    };
                    self.set(gx, y, gz, m);
                }
            }
        }

        // Roof deck, penthouse & antenna spire
        self.fill_box_in_chunk(x0, top_y, z0, x0 + w, top_y + 3, z0 + d, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(x0 + 18, top_y + 3, z0 + 18, x0 + w - 18, top_y + 16, z0 + d - 18, wall_mat, gx0, gz0, gx1, gz1);
        let mx = x0 + w / 2;
        let mz = z0 + d / 2;
        self.fill_box_in_chunk(mx - 1, top_y + 16, mz - 1, mx + 1, (top_y + 32).min(WORLD_Y as i32 - 3), mz + 1, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.set_in_chunk(mx, (top_y + 32).min(WORLD_Y as i32 - 2), mz, MAT_LANTERN, gx0, gz0, gx1, gz1);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_commercial_building(
        &mut self,
        x0: i32, base_y: i32, z0: i32,
        w: i32, d: i32, h: i32,
        seed: u32,
        gx0: i32, gz0: i32, gx1: i32, gz1: i32,
    ) {
        if x0 + w <= gx0 || x0 >= gx1 || z0 + d <= gz0 || z0 >= gz1 {
            return;
        }
        let wall_mat = match seed % 3 {
            0 => MAT_TERRACOTTA,
            1 => MAT_PLASTER,
            _ => MAT_LIMESTONE,
        };
        let awning_mat = if (seed & 4) == 0 { MAT_COPPER } else { MAT_TERRACOTTA };
        let top_y = (base_y + h).min(WORLD_Y as i32 - 2);
        let cx0 = x0.max(gx0);
        let cx1 = (x0 + w).min(gx1);
        let cz0 = z0.max(gz0);
        let cz1 = (z0 + d).min(gz1);

        for y in (base_y + 1)..=top_y {
            let dy = y - base_y;
            for gz in cz0..cz1 {
                let dz = gz - z0;
                for gx in cx0..cx1 {
                    let dx = gx - x0;
                    let on_wall = dx < 2 || dx >= w - 2 || dz < 2 || dz >= d - 2;
                    if !on_wall { continue; }
                    if dz < 2 && dx >= w / 2 - 8 && dx <= w / 2 + 8 && dy <= 22 { continue; }
                    let is_win = dy >= 8 && dy <= h - 8 && (dy % 28 >= 6 && dy % 28 <= 20) && ((dx % 16 >= 4 && dx % 16 <= 12) || (dz % 16 >= 4 && dz % 16 <= 12));
                    let m = if is_win { MAT_COPPER } else { wall_mat };
                    self.set(gx, y, gz, m);
                }
            }
        }
        // Roof & colorful storefront awning
        self.fill_box_in_chunk(x0, top_y, z0, x0 + w, top_y + 3, z0 + d, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(x0 + 4, base_y + 24, z0 - 6, x0 + w - 4, base_y + 26, z0, awning_mat, gx0, gz0, gx1, gz1);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_house(
        &mut self,
        x0: i32, base_y: i32, z0: i32,
        style: u32,
        seed: u32,
        gx0: i32, gz0: i32, gx1: i32, gz1: i32,
    ) {
        let w = 84; // 8.4m wide
        let d = 80; // 8.0m deep
        let h = if style == 1 { 62 } else { 44 }; // 4.4m..6.2m wall height
        if x0 + w <= gx0 || x0 >= gx1 || z0 + d <= gz0 || z0 >= gz1 {
            return;
        }
        let wall_mat = match style {
            0 => MAT_PLASTER,
            1 => MAT_TERRACOTTA,
            2 => MAT_LIMESTONE,
            _ => MAT_TIMBER,
        };
        let roof_mat = if (seed & 1) == 0 { MAT_TERRACOTTA } else { MAT_SLATE };
        let cx0 = x0.max(gx0);
        let cx1 = (x0 + w).min(gx1);
        let cz0 = z0.max(gz0);
        let cz1 = (z0 + d).min(gz1);

        for y in (base_y + 1)..=(base_y + h) {
            let dy = y - base_y;
            for gz in cz0..cz1 {
                let dz = gz - z0;
                for gx in cx0..cx1 {
                    let dx = gx - x0;
                    let on_wall = dx < 2 || dx >= w - 2 || dz < 2 || dz >= d - 2;
                    if !on_wall { continue; }
                    if dz < 2 && dx >= w / 2 - 6 && dx <= w / 2 + 6 && dy <= 21 { continue; }
                    let is_win = (dy >= 10 && dy <= 22 || dy >= 36 && dy <= 48)
                        && ((dx >= 12 && dx <= 24) || (dx >= w - 24 && dx <= w - 12) || (dz >= 20 && dz <= 36) || (dz >= d - 36 && dz <= d - 20));
                    let m = if is_win {
                        if (seed & 2) == 0 { MAT_COPPER } else { MAT_LANTERN }
                    } else {
                        wall_mat
                    };
                    self.set(gx, y, gz, m);
                }
            }
        }
        // Pitched or modern flat roof
        if style == 2 {
            self.fill_box_in_chunk(x0 - 3, base_y + h + 1, z0 - 3, x0 + w + 3, base_y + h + 5, z0 + d + 3, MAT_SLATE, gx0, gz0, gx1, gz1);
        } else {
            for step in 0..22 {
                let inset = step * 2;
                if inset * 2 >= w || inset * 2 >= d { break; }
                self.fill_box_in_chunk(
                    x0 - 2 + inset, base_y + h + 1 + step, z0 - 2 + inset / 2,
                    x0 + w + 2 - inset, base_y + h + 2 + step, z0 + d + 2 - inset / 2,
                    roof_mat, gx0, gz0, gx1, gz1,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_industrial_block(&mut self, ox: i32, base_y: i32, oz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        // 1. Large Warehouse (14m x 11m = 140 x 110)
        let wx = ox + 65;
        let wz = oz + 65;
        let w = 140;
        let d = 110;
        let h = 68 + (bseed % 26) as i32;
        if wx + w > gx0 && wx < gx1 && wz + d > gz0 && wz < gz1 {
            let cx0 = wx.max(gx0);
            let cx1 = (wx + w).min(gx1);
            let cz0 = wz.max(gz0);
            let cz1 = (wz + d).min(gz1);
            for y in (base_y + 1)..=(base_y + h) {
                let dy = y - base_y;
                for gz in cz0..cz1 {
                    let dz = gz - wz;
                    for gx in cx0..cx1 {
                        let dx = gx - wx;
                        if !(dx < 3 || dx >= w - 3 || dz < 3 || dz >= d - 3) { continue; }
                        if dz < 3 && dx >= 48 && dx <= 88 && dy <= 34 { continue; }
                        let win = dy >= h - 18 && dy <= h - 8 && ((dx + dz) % 16 > 4);
                        self.set(gx, y, gz, if win { MAT_COPPER } else if dy <= 18 { MAT_SLATE } else { MAT_LIMESTONE });
                    }
                }
            }
            self.fill_box_in_chunk(wx, base_y + h + 1, wz, wx + w, base_y + h + 5, wz + d, MAT_SLATE, gx0, gz0, gx1, gz1);
        }

        // 2. Silo & Tall Smokestack
        self.fill_box_in_chunk(ox + 225, base_y + 1, oz + 85, ox + 275, base_y + 98, oz + 135, MAT_PLASTER, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(ox + 225, base_y + 98, oz + 85, ox + 275, base_y + 102, oz + 135, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(ox + 240, base_y + 1, oz + 240, ox + 254, base_y + 145, oz + 254, MAT_SLATE, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(ox + 240, base_y + 145, oz + 240, ox + 254, base_y + 152, oz + 254, MAT_TERRACOTTA, gx0, gz0, gx1, gz1);
        self.fill_box_in_chunk(ox + 244, base_y + 152, oz + 244, ox + 250, base_y + 156, oz + 250, MAT_LANTERN, gx0, gz0, gx1, gz1);

        // 3. Shipping Containers
        let cont_colors = [MAT_TERRACOTTA, MAT_COPPER, MAT_FLOWER, MAT_SLATE];
        for ci in 0..3 {
            let cx = ox + 70 + ci * 48;
            let cz = oz + 210;
            let cmat = cont_colors[((bseed as usize) + ci as usize) % cont_colors.len()];
            self.fill_box_in_chunk(cx, base_y + 1, cz, cx + 28, base_y + 25, cz + 60, cmat, gx0, gz0, gx1, gz1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_countryside_block(&mut self, bx: i32, bz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        let ox = bx * BLOCK_V;
        let oz = bz * BLOCK_V;
        for i in 0..9u32 {
            let tx = ox + 30 + ((hash_u32(bseed.wrapping_add(i * 37)) % 260) as i32);
            let tz = oz + 30 + ((hash_u32(bseed.wrapping_add(i * 71 + 13)) % 260) as i32);
            let ty = self.terrain_height_at(tx, tz);
            if ty <= WATER_LEVEL_Y + 6 || ty > 190 { continue; }
            if i % 2 == 0 {
                self.build_oak_tree(tx, ty + 1, tz, bseed.wrapping_add(i), gx0, gz0, gx1, gz1);
            } else {
                self.build_cypress_tree(tx, ty + 1, tz, bseed.wrapping_add(i), gx0, gz0, gx1, gz1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_woods_block(&mut self, bx: i32, bz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        let ox = bx * BLOCK_V;
        let oz = bz * BLOCK_V;
        for i in 0..16u32 {
            let tx = ox + 20 + ((hash_u32(bseed.wrapping_add(i * 43 + 7)) % 280) as i32);
            let tz = oz + 20 + ((hash_u32(bseed.wrapping_add(i * 89 + 19)) % 280) as i32);
            let ty = self.terrain_height_at(tx, tz);
            if ty <= WATER_LEVEL_Y + 4 || ty > 200 { continue; }
            if i % 3 == 0 {
                self.build_oak_tree(tx, ty + 1, tz, bseed.wrapping_add(i * 17), gx0, gz0, gx1, gz1);
            } else {
                self.build_cypress_tree(tx, ty + 1, tz, bseed.wrapping_add(i * 23), gx0, gz0, gx1, gz1);
            }
        }
        // Fallen logs
        for i in 0..4u32 {
            let lx = ox + 40 + ((hash_u32(bseed.wrapping_add(i * 131)) % 220) as i32);
            let lz = oz + 40 + ((hash_u32(bseed.wrapping_add(i * 197)) % 220) as i32);
            let ly = self.terrain_height_at(lx, lz);
            if ly > WATER_LEVEL_Y + 6 {
                self.fill_box_in_chunk(lx, ly + 1, lz, lx + 32, ly + 4, lz + 4, MAT_TIMBER, gx0, gz0, gx1, gz1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_farmland_block(&mut self, bx: i32, bz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        let ox = bx * BLOCK_V;
        let oz = bz * BLOCK_V;
        if (bseed & 1) == 0 {
            let bx0 = ox + 80;
            let bz0 = oz + 80;
            let by = self.terrain_height_at(bx0 + 35, bz0 + 40);
            if by > WATER_LEVEL_Y + 8 && by < 165 {
                self.fill_box_in_chunk(bx0, by - 10, bz0, bx0 + 70, by + 1, bz0 + 80, MAT_LIMESTONE, gx0, gz0, gx1, gz1);
                self.fill_box_in_chunk(bx0, by + 1, bz0, bx0 + 70, by + 48, bz0 + 80, MAT_TERRACOTTA, gx0, gz0, gx1, gz1);
                self.fill_box_in_chunk(bx0 + 3, by + 1, bz0 + 3, bx0 + 67, by + 46, bz0 + 77, MAT_AIR, gx0, gz0, gx1, gz1);
                self.fill_box_in_chunk(bx0 + 24, by + 1, bz0, bx0 + 46, by + 30, bz0 + 4, MAT_AIR, gx0, gz0, gx1, gz1);
                self.fill_box_in_chunk(bx0 - 2, by + 48, bz0 - 2, bx0 + 72, by + 56, bz0 + 82, MAT_TIMBER, gx0, gz0, gx1, gz1);
            }
        }
        for i in 0..4i32 {
            let tx = ox + 20 + i * 80;
            let tz = oz + 20;
            let ty = self.terrain_height_at(tx, tz);
            if ty > WATER_LEVEL_Y + 6 {
                self.build_oak_tree(tx, ty + 1, tz, bseed.wrapping_add(i as u32 * 29), gx0, gz0, gx1, gz1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_highlands_block(&mut self, bx: i32, bz: i32, bseed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        let ox = bx * BLOCK_V;
        let oz = bz * BLOCK_V;
        for i in 0..10u32 {
            let tx = ox + 30 + ((hash_u32(bseed.wrapping_add(i * 53)) % 260) as i32);
            let tz = oz + 30 + ((hash_u32(bseed.wrapping_add(i * 97)) % 260) as i32);
            let ty = self.terrain_height_at(tx, tz);
            if ty > WATER_LEVEL_Y + 8 && ty < 185 {
                self.build_cypress_tree(tx, ty + 1, tz, bseed.wrapping_add(i * 19), gx0, gz0, gx1, gz1);
            }
        }
    }

    /// Slender 10cm Oak Tree (30cm trunk = 3x3 voxels, organic 4.5m canopy)
    #[allow(clippy::too_many_arguments)]
    fn build_oak_tree(&mut self, x: i32, y: i32, z: i32, seed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        if x + 24 <= gx0 || x - 24 >= gx1 || z + 24 <= gz0 || z - 24 >= gz1 {
            return;
        }
        let trunk_h = 34 + (hash_u32(seed) % 18) as i32; // 3.4m..5.2m trunk
        self.fill_box_in_chunk(x - 1, y, z - 1, x + 2, y + trunk_h, z + 2, MAT_TIMBER, gx0, gz0, gx1, gz1);
        let cy = y + trunk_h;
        let r_max = 18i32;
        let cx0 = (x - r_max).max(gx0);
        let cx1 = (x + r_max).min(gx1);
        let cz0 = (z - r_max).max(gz0);
        let cz1 = (z + r_max).min(gz1);
        for dy in -8..=14 {
            let gy = cy + dy;
            if gy < 2 || gy >= WORLD_Y as i32 { continue; }
            for gz in cz0..cz1 {
                let dz = gz - z;
                for gx in cx0..cx1 {
                    let dx = gx - x;
                    if dx * dx + dz * dz + (dy * dy * 2) <= 290 {
                        if hash_3i(gx / 2, gy / 2, gz / 2, seed) > 0.22 {
                            self.set(gx, gy, gz, MAT_FOLIAGE_OAK);
                        }
                    }
                }
            }
        }
    }

    /// Tall 10cm Pine / Cypress Tree (20cm trunk, tapered 7m conifer spire)
    #[allow(clippy::too_many_arguments)]
    fn build_cypress_tree(&mut self, x: i32, y: i32, z: i32, seed: u32, gx0: i32, gz0: i32, gx1: i32, gz1: i32) {
        if x + 16 <= gx0 || x - 16 >= gx1 || z + 16 <= gz0 || z - 16 >= gz1 {
            return;
        }
        let h = 58 + (hash_u32(seed) % 24) as i32;
        self.fill_box_in_chunk(x - 1, y, z - 1, x + 1, y + h - 8, z + 1, MAT_TIMBER, gx0, gz0, gx1, gz1);
        for dy in 14..=h {
            let gy = y + dy;
            if gy >= WORLD_Y as i32 { break; }
            let frac = (dy - 14) as f32 / (h - 14).max(1) as f32;
            let r = ((1.0 - frac) * 14.0).round() as i32;
            let cx0 = (x - r).max(gx0);
            let cx1 = (x + r + 1).min(gx1);
            let cz0 = (z - r).max(gz0);
            let cz1 = (z + r + 1).min(gz1);
            for gz in cz0..cz1 {
                let dz = gz - z;
                for gx in cx0..cx1 {
                    let dx = gx - x;
                    if dx * dx + dz * dz <= r * r + 2 {
                        if hash_3i(gx / 2, gy / 2, gz / 2, seed) > 0.14 {
                            self.set(gx, gy, gz, MAT_FOLIAGE_PINE);
                        }
                    }
                }
            }
        }
    }
}

/// 3D DDA voxel raycast taking origin & max_dist in GLOBAL METERS and returning:
/// (hit, global_10cm_voxel_hx, hy, hz, nx, ny, nz, dist_meters)
pub fn raycast_dda(
    world: &World,
    ox_m: f32, oy_m: f32, oz_m: f32,
    dx: f32, dy: f32, dz: f32,
    max_dist_m: f32,
    ignore_water: bool,
) -> (bool, i32, i32, i32, i32, i32, i32, f32) {
    let ox = ox_m * INV_VOXEL_SCALE;
    let oy = oy_m * INV_VOXEL_SCALE;
    let oz = oz_m * INV_VOXEL_SCALE;
    let max_dist = max_dist_m * INV_VOXEL_SCALE;

    let mut x = ox.floor() as i32;
    let mut y = oy.floor() as i32;
    let mut z = oz.floor() as i32;

    let step_x = if dx > 0.0 { 1 } else if dx < 0.0 { -1 } else { 0 };
    let step_y = if dy > 0.0 { 1 } else if dy < 0.0 { -1 } else { 0 };
    let step_z = if dz > 0.0 { 1 } else if dz < 0.0 { -1 } else { 0 };

    let t_delta_x = if dx.abs() > 1e-6 { (1.0 / dx).abs() } else { 1e30 };
    let t_delta_y = if dy.abs() > 1e-6 { (1.0 / dy).abs() } else { 1e30 };
    let t_delta_z = if dz.abs() > 1e-6 { (1.0 / dz).abs() } else { 1e30 };

    let mut t_max_x = if dx > 0.0 {
        ((x as f32 + 1.0) - ox) * t_delta_x
    } else if dx < 0.0 {
        (ox - x as f32) * t_delta_x
    } else {
        1e30
    };
    let mut t_max_y = if dy > 0.0 {
        ((y as f32 + 1.0) - oy) * t_delta_y
    } else if dy < 0.0 {
        (oy - y as f32) * t_delta_y
    } else {
        1e30
    };
    let mut t_max_z = if dz > 0.0 {
        ((z as f32 + 1.0) - oz) * t_delta_z
    } else if dz < 0.0 {
        (oz - z as f32) * t_delta_z
    } else {
        1e30
    };

    let mut nx = 0i32;
    let mut ny = 0i32;
    let mut nz = 0i32;
    let mut dist = 0.0f32;

    for _ in 0..420 {
        if dist > max_dist {
            break;
        }
        if world.in_bounds(x, y, z) {
            let m = world.get(x, y, z);
            if m != MAT_AIR && (!ignore_water || m != MAT_WATER) {
                return (true, x, y, z, nx, ny, nz, dist * VOXEL_SCALE);
            }
        } else if dist > 6.0 {
            break;
        }

        if t_max_x < t_max_y {
            if t_max_x < t_max_z {
                x += step_x;
                dist = t_max_x;
                t_max_x += t_delta_x;
                nx = -step_x; ny = 0; nz = 0;
            } else {
                z += step_z;
                dist = t_max_z;
                t_max_z += t_delta_z;
                nx = 0; ny = 0; nz = -step_z;
            }
        } else if t_max_y < t_max_z {
            y += step_y;
            dist = t_max_y;
            t_max_y += t_delta_y;
            nx = 0; ny = -step_y; nz = 0;
        } else {
            z += step_z;
            dist = t_max_z;
            t_max_z += t_delta_z;
            nx = 0; ny = 0; nz = -step_z;
        }
    }

    (false, 0, 0, 0, 0, 0, 0, max_dist_m)
}
