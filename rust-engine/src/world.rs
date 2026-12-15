// Material catalog and world voxel storage (96 x 48 x 96)

pub const WORLD_X: usize = 96;
pub const WORLD_Y: usize = 48;
pub const WORLD_Z: usize = 96;
pub const WORLD_VOL: usize = WORLD_X * WORLD_Y * WORLD_Z;

pub const CHUNK_SIZE: usize = 16;
pub const CHUNKS_X: usize = WORLD_X / CHUNK_SIZE; // 6
pub const CHUNKS_Z: usize = WORLD_Z / CHUNK_SIZE; // 6
pub const NUM_CHUNKS: usize = CHUNKS_X * CHUNKS_Z; // 36

pub const MAT_AIR: u8 = 0;
pub const MAT_GRASS: u8 = 1;
pub const MAT_DIRT: u8 = 2;
pub const MAT_LIMESTONE: u8 = 3;
pub const MAT_SLATE: u8 = 4;
pub const MAT_TERRACOTTA: u8 = 5;
pub const MAT_TIMBER: u8 = 6;
pub const MAT_PLASTER: u8 = 7;
pub const MAT_FOLIAGE_OAK: u8 = 8;
pub const MAT_FOLIAGE_PINE: u8 = 9;
pub const MAT_WATER: u8 = 10;
pub const MAT_SAND: u8 = 11;
pub const MAT_LANTERN: u8 = 12;
pub const MAT_COPPER: u8 = 13;
pub const MAT_FLOWER: u8 = 14;
pub const MAT_BEDROCK: u8 = 15;

#[derive(Copy, Clone)]
pub struct MaterialProps {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub jitter: f32,
    pub absorption: f32, // Acoustic energy absorbed on bounce (0..1)
    pub restitution: f32,
    pub emissive: bool,
    pub solid: bool,
}

pub const MATERIALS: [MaterialProps; 16] = [
    // 0: Air
    MaterialProps { r: 0.0, g: 0.0, b: 0.0, jitter: 0.0, absorption: 0.0, restitution: 0.0, emissive: false, solid: false },
    // 1: Grass - sunlit alpine meadow
    MaterialProps { r: 0.36, g: 0.56, b: 0.23, jitter: 0.055, absorption: 0.62, restitution: 0.25, emissive: false, solid: true },
    // 2: Dirt / Loam
    MaterialProps { r: 0.42, g: 0.30, b: 0.20, jitter: 0.045, absorption: 0.55, restitution: 0.20, emissive: false, solid: true },
    // 3: Limestone - warm Mediterranean sandstone/limestone
    MaterialProps { r: 0.78, g: 0.73, b: 0.63, jitter: 0.048, absorption: 0.07, restitution: 0.45, emissive: false, solid: true },
    // 4: Slate - cool architectural blue-grey stone
    MaterialProps { r: 0.36, g: 0.40, b: 0.45, jitter: 0.042, absorption: 0.06, restitution: 0.50, emissive: false, solid: true },
    // 5: Terracotta - warm baked roof clay
    MaterialProps { r: 0.76, g: 0.36, b: 0.23, jitter: 0.055, absorption: 0.14, restitution: 0.42, emissive: false, solid: true },
    // 6: Oak Timber
    MaterialProps { r: 0.44, g: 0.29, b: 0.17, jitter: 0.045, absorption: 0.26, restitution: 0.38, emissive: false, solid: true },
    // 7: Warm Plaster / Stucco
    MaterialProps { r: 0.89, g: 0.85, b: 0.76, jitter: 0.032, absorption: 0.12, restitution: 0.40, emissive: false, solid: true },
    // 8: Oak Foliage
    MaterialProps { r: 0.25, g: 0.49, b: 0.20, jitter: 0.065, absorption: 0.76, restitution: 0.18, emissive: false, solid: true },
    // 9: Pine / Cypress Foliage
    MaterialProps { r: 0.14, g: 0.33, b: 0.22, jitter: 0.050, absorption: 0.72, restitution: 0.18, emissive: false, solid: true },
    // 10: Water
    MaterialProps { r: 0.16, g: 0.52, b: 0.68, jitter: 0.030, absorption: 0.05, restitution: 0.10, emissive: false, solid: false },
    // 11: Sand / Riverbed Gravel
    MaterialProps { r: 0.79, g: 0.72, b: 0.54, jitter: 0.040, absorption: 0.48, restitution: 0.22, emissive: false, solid: true },
    // 12: Amber Lantern (Emissive)
    MaterialProps { r: 1.00, g: 0.74, b: 0.26, jitter: 0.025, absorption: 0.18, restitution: 0.45, emissive: true, solid: true },
    // 13: Weathered Copper / Bronze
    MaterialProps { r: 0.27, g: 0.56, b: 0.50, jitter: 0.040, absorption: 0.04, restitution: 0.60, emissive: false, solid: true },
    // 14: Wildflower Blossom
    MaterialProps { r: 0.88, g: 0.52, b: 0.22, jitter: 0.120, absorption: 0.70, restitution: 0.15, emissive: false, solid: true },
    // 15: Bedrock
    MaterialProps { r: 0.22, g: 0.24, b: 0.27, jitter: 0.030, absorption: 0.05, restitution: 0.55, emissive: false, solid: true },
];

#[inline]
pub fn idx(x: usize, y: usize, z: usize) -> usize {
    x + z * WORLD_X + y * (WORLD_X * WORLD_Z)
}

#[inline]
pub fn in_bounds(x: i32, y: i32, z: i32) -> bool {
    x >= 0 && x < WORLD_X as i32 && y >= 0 && y < WORLD_Y as i32 && z >= 0 && z < WORLD_Z as i32
}

#[inline]
pub fn is_solid(mat: u8) -> bool {
    let m = (mat & 15) as usize;
    MATERIALS[m].solid
}

#[inline]
pub fn is_opaque(mat: u8) -> bool {
    mat != MAT_AIR && mat != MAT_WATER
}

#[inline]
pub fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline]
pub fn hash_3i(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(374_761_393)
            ^ (y as u32).wrapping_mul(668_265_263)
            ^ (z as u32).wrapping_mul(2_147_483_647)
            ^ seed.wrapping_mul(1_274_126_177),
    );
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn smoothstep(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

fn value_noise_2d(x: f32, z: f32, seed: u32) -> f32 {
    let xi = x.floor() as i32;
    let zi = z.floor() as i32;
    let fx = smoothstep(x - xi as f32);
    let fz = smoothstep(z - zi as f32);

    let a = hash_3i(xi, 0, zi, seed);
    let b = hash_3i(xi + 1, 0, zi, seed);
    let c = hash_3i(xi, 0, zi + 1, seed);
    let d = hash_3i(xi + 1, 0, zi + 1, seed);

    let ab = a + (b - a) * fx;
    let cd = c + (d - c) * fx;
    ab + (cd - ab) * fz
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

pub struct World {
    pub voxels: Vec<u8>,
    pub seed: u32,
    pub total_solid: u32,
    pub destroyed_count: u32,
    pub placed_count: u32,
    pub beacon_pos: [f32; 3],
}

impl World {
    pub fn new() -> Self {
        Self {
            voxels: vec![MAT_AIR; WORLD_VOL],
            seed: 42,
            total_solid: 0,
            destroyed_count: 0,
            placed_count: 0,
            beacon_pos: [48.0, 18.0, 48.0],
        }
    }

    #[inline]
    pub fn get(&self, x: i32, y: i32, z: i32) -> u8 {
        if !in_bounds(x, y, z) {
            return MAT_AIR;
        }
        self.voxels[idx(x as usize, y as usize, z as usize)]
    }

    #[inline]
    pub fn set(&mut self, x: i32, y: i32, z: i32, mat: u8) {
        if !in_bounds(x, y, z) {
            return;
        }
        let i = idx(x as usize, y as usize, z as usize);
        let prev = self.voxels[i];
        if prev == mat {
            return;
        }
        if is_solid(prev) && !is_solid(mat) {
            self.total_solid = self.total_solid.saturating_sub(1);
        } else if !is_solid(prev) && is_solid(mat) {
            self.total_solid += 1;
        }
        self.voxels[i] = mat;
    }

    pub fn surface_height(&self, x: i32, z: i32) -> i32 {
        for y in (1..WORLD_Y as i32).rev() {
            let m = self.get(x, y, z);
            if is_solid(m) || m == MAT_WATER {
                return y;
            }
        }
        1
    }

    pub fn generate(&mut self, seed: u32) {
        self.seed = seed;
        self.voxels.fill(MAT_AIR);
        self.total_solid = 0;
        self.destroyed_count = 0;
        self.placed_count = 0;

        let water_level: i32 = 8;
        let mut heights = vec![0i32; WORLD_X * WORLD_Z];

        // 1. Procedural terrain with river valley, central village plateau, and cliff amphitheater
        for z in 0..WORLD_Z {
            for x in 0..WORLD_X {
                let fx = x as f32;
                let fz = z as f32;

                // Winding river path along Z
                let river_center = 48.0 + ((fz * 0.065) + (seed as f32 * 0.13)).sin() * 9.5;
                let river_dist = (fx - river_center).abs();

                // Base rolling hills
                let n = fbm_2d(fx * 0.028, fz * 0.028, seed);
                let detail = fbm_2d(fx * 0.085, fz * 0.085, seed.wrapping_add(313));
                let mut h = 9.0 + n * 11.0 + detail * 2.5;

                // Gently flatten courtyard zone around (32, 46) and tower hill around (64, 46)
                let d_house = ((fx - 31.0).hypot(fz - 46.0) / 11.0).min(1.0);
                let house_blend = 1.0 - smoothstep(d_house);
                h = h * (1.0 - house_blend) + 12.0 * house_blend;

                let d_tower = ((fx - 66.0).hypot(fz - 46.0) / 10.0).min(1.0);
                let tower_blend = 1.0 - smoothstep(d_tower);
                h = h * (1.0 - tower_blend) + 15.0 * tower_blend;

                // Elevated scenic overlook terrace at spawn (48, 21) looking across the river valley
                let d_spawn = ((fx - 48.0).hypot(fz - 21.0) / 9.5).min(1.0);
                let spawn_blend = 1.0 - smoothstep(d_spawn);
                h = h * (1.0 - spawn_blend) + 15.0 * spawn_blend;

                // Keep central sightline corridor from spawn (48,21) to bridge (48,44) gently lowered
                if fz > 24.0 && fz < 43.0 && (fx - 48.0).abs() < 9.0 {
                    let t_corr = 1.0 - ((fx - 48.0).abs() / 9.0);
                    h = h.min(13.0 - t_corr * 2.0);
                }

                // Outer scenic limestone ridges framing the horizon
                let dx_edge = (fx - 48.0).abs() / 48.0;
                let dz_edge = (fz - 48.0).abs() / 48.0;
                let edge = dx_edge.max(dz_edge);
                if edge > 0.72 {
                    let t = smoothstep(((edge - 0.72) / 0.28).min(1.0));
                    h += t * (9.0 + n * 8.0);
                }

                // Carve river valley
                if river_dist < 8.5 {
                    let t = 1.0 - smoothstep((river_dist / 8.5).min(1.0));
                    h -= t * 8.5;
                }

                let hi = (h.round() as i32).clamp(3, (WORLD_Y - 12) as i32);
                heights[x + z * WORLD_X] = hi;

                // Fill terrain column
                self.set(x as i32, 0, z as i32, MAT_BEDROCK);
                for y in 1..=hi {
                    let mat = if y == hi {
                        if hi <= water_level + 1 {
                            MAT_SAND
                        } else if hi >= 21 {
                            MAT_LIMESTONE
                        } else {
                            MAT_GRASS
                        }
                    } else if y >= hi - 2 && hi < 20 {
                        if hi <= water_level + 1 { MAT_SAND } else { MAT_DIRT }
                    } else if y < 6 {
                        MAT_SLATE
                    } else {
                        MAT_LIMESTONE
                    };
                    self.set(x as i32, y, z as i32, mat);
                }

                // Water fill
                if hi < water_level {
                    for y in (hi + 1)..=water_level {
                        self.set(x as i32, y, z as i32, MAT_WATER);
                    }
                }
            }
        }

        // 2. Arched Stone Bridge across the river at z = 46..50
        self.build_arched_bridge(39, 57, 46, water_level + 4);

        // 3. Stone Watchtower on the eastern plateau (66, 46) — tall landmark visible from spawn!
        let tower_base = heights[66 + 46 * WORLD_X];
        self.build_watchtower(66, tower_base, 46);

        // 4. Timber-framed Mediterranean Courtyard Villa on western meadow (31, 46)
        let villa_base = heights[31 + 46 * WORLD_X];
        self.build_courtyard_villa(25, villa_base, 41);

        // 5. Ruined Stone Aqueduct & Colonnade along northern ridge (z = 68)
        let aq_base = heights[48 + 69 * WORLD_X].max(13);
        self.build_aqueduct(34, aq_base, 69, 28);

        // 6. Small Market Pavilion & Cobblestone Plaza near (44, 32)
        let plaza_base = heights[36 + 30 * WORLD_X];
        self.build_pavilion(34, plaza_base, 28);

        // 7. Procedural Vegetation (Oak trees, Cypress pines, bushes, wildflowers)
        self.generate_vegetation(seed, water_level);

        // Set default acoustic beacon inside the watchtower doorway/courtyard
        self.beacon_pos = [66.5, (tower_base + 5) as f32, 46.5];
    }

    fn build_arched_bridge(&mut self, x0: i32, x1: i32, z_center: i32, deck_y: i32) {
        let mid_x = (x0 + x1) as f32 * 0.5;
        let half_span = ((x1 - x0) as f32 * 0.5).max(1.0);

        for x in x0..=x1 {
            let nx = ((x as f32 - mid_x) / half_span).clamp(-1.0, 1.0);
            let arch_lift = ((1.0 - nx * nx) * 2.4).round() as i32;
            let cur_y = deck_y + arch_lift;

            for dz in -2..=2 {
                let z = z_center + dz;
                // Bridge deck
                self.set(x, cur_y, z, MAT_LIMESTONE);
                self.set(x, cur_y - 1, z, MAT_SLATE);

                // Clear space above bridge
                for cy in (cur_y + 1)..=(cur_y + 6) {
                    self.set(x, cy, z, MAT_AIR);
                }

                // Parapet walls with crenels and lanterns at midspan
                if dz.abs() == 2 {
                    self.set(x, cur_y + 1, z, MAT_LIMESTONE);
                    if (x - x0) % 4 == 0 {
                        self.set(x, cur_y + 2, z, MAT_SLATE);
                    }
                    if x == (x0 + x1) / 2 {
                        self.set(x, cur_y + 2, z, MAT_LIMESTONE);
                        self.set(x, cur_y + 3, z, MAT_LANTERN);
                    }
                }

                // Abutment piers at ends
                if (x <= x0 + 2 || x >= x1 - 2) && dz.abs() <= 2 {
                    for py in 2..(cur_y - 1) {
                        self.set(x, py, z, MAT_SLATE);
                    }
                }
            }
        }
    }

    fn build_watchtower(&mut self, cx: i32, base_y: i32, cz: i32) {
        let radius: i32 = 5;
        let height: i32 = 19;

        // Solid foundation leveling
        for dz in -(radius + 1)..=(radius + 1) {
            for dx in -(radius + 1)..=(radius + 1) {
                if dx * dx + dz * dz <= (radius + 1) * (radius + 1) {
                    for y in (base_y - 4).max(1)..=base_y {
                        self.set(cx + dx, y, cz + dz, MAT_SLATE);
                    }
                }
            }
        }

        // Hollow cylindrical tower walls (great acoustic reverb chamber!)
        for dy in 1..=height {
            let y = base_y + dy;
            for dz in -radius..=radius {
                for dx in -radius..=radius {
                    let r2 = dx * dx + dz * dz;
                    if r2 <= radius * radius && r2 >= (radius - 1) * (radius - 1) - 1 {
                        // Arched entrance facing west (toward bridge) & south (toward spawn)
                        let west_door = dx < -2 && dz.abs() <= 1 && dy <= 4;
                        let south_window = dz < -2 && dx.abs() <= 1 && (dy == 9 || dy == 10 || dy == 14 || dy == 15);
                        let east_window = dx > 2 && dz.abs() <= 1 && (dy == 9 || dy == 10);
                        let north_window = dz > 2 && dx.abs() <= 1 && (dy == 9 || dy == 10);
                        if west_door || south_window || east_window || north_window {
                            self.set(cx + dx, y, cz + dz, MAT_AIR);
                        } else {
                            let mat = if dy % 5 == 0 || dy == 1 {
                                MAT_SLATE
                            } else {
                                MAT_LIMESTONE
                            };
                            self.set(cx + dx, y, cz + dz, mat);
                        }
                    } else if r2 < (radius - 1) * (radius - 1) - 1 {
                        // Interior floor levels
                        if dy == 7 || dy == 13 {
                            // Leave central stairwell cutout
                            if dx.abs() <= 1 && dz.abs() <= 1 {
                                self.set(cx + dx, y, cz + dz, MAT_AIR);
                            } else {
                                self.set(cx + dx, y, cz + dz, MAT_TIMBER);
                            }
                        } else if dy == height {
                            self.set(cx + dx, y, cz + dz, MAT_SLATE);
                        } else {
                            self.set(cx + dx, y, cz + dz, MAT_AIR);
                        }
                    }
                }
            }
        }

        // Battlement crown & copper spirelet with glowing amber beacon
        let top_y = base_y + height;
        for dz in -(radius + 1)..=(radius + 1) {
            for dx in -(radius + 1)..=(radius + 1) {
                let r2 = dx * dx + dz * dz;
                if r2 <= (radius + 1) * (radius + 1) && r2 >= radius * radius - 2 {
                    self.set(cx + dx, top_y, cz + dz, MAT_LIMESTONE);
                    self.set(cx + dx, top_y + 1, cz + dz, MAT_LIMESTONE);
                    if (dx + dz).abs() % 2 == 0 {
                        self.set(cx + dx, top_y + 2, cz + dz, MAT_SLATE);
                    }
                }
            }
        }

        // Beacon brazier pedestal + warm glowstone core + copper roof canopy
        for dx in -1..=1 {
            for dz in -1..=1 {
                self.set(cx + dx, top_y + 1, cz + dz, MAT_SLATE);
                if dx.abs() == 1 && dz.abs() == 1 {
                    for py in 2..=4 {
                        self.set(cx + dx, top_y + py, cz + dz, MAT_COPPER);
                    }
                }
                self.set(cx + dx, top_y + 5, cz + dz, MAT_COPPER);
            }
        }
        self.set(cx, top_y + 2, cz, MAT_LANTERN);
        self.set(cx, top_y + 3, cz, MAT_LANTERN);
        self.set(cx, top_y + 6, cz, MAT_COPPER);
        self.set(cx, top_y + 7, cz, MAT_COPPER);

        // Interior ground-floor lantern
        self.set(cx, base_y + 2, cz, MAT_LANTERN);
    }

    fn build_courtyard_villa(&mut self, x0: i32, base_y: i32, z0: i32) {
        let w: i32 = 11;
        let d: i32 = 9;
        let h: i32 = 7;

        // Stone plinth foundation
        for dz in 0..=d {
            for dx in 0..=w {
                for y in (base_y - 3).max(1)..=base_y {
                    self.set(x0 + dx, y, z0 + dz, MAT_SLATE);
                }
            }
        }

        // Walls with timber framing & warm plaster infill
        for dy in 1..=h {
            let y = base_y + dy;
            for dz in 0..=d {
                for dx in 0..=w {
                    let on_x = dx == 0 || dx == w;
                    let on_z = dz == 0 || dz == d;
                    if on_x || on_z {
                        let is_corner = on_x && on_z;
                        let is_beam = dy == h || dy == 4 || (dx % 4 == 0 && on_z) || (dz % 4 == 0 && on_x);
                        // Door facing east (toward bridge) and south (toward spawn)
                        let east_door = dx == w && (dz == 4 || dz == 5) && dy <= 3;
                        let south_door = dz == 0 && (dx == 5 || dx == 6) && dy <= 3;
                        // Windows
                        let win_n = dz == d && (dx == 3 || dx == 7) && (dy == 2 || dy == 3 || dy == 5);
                        let win_w = dx == 0 && (dz == 3 || dz == 6) && (dy == 2 || dy == 3);
                        let win_s = dz == 0 && (dx == 2 || dx == 9) && (dy == 2 || dy == 3);

                        if east_door || south_door || win_n || win_w || win_s {
                            self.set(x0 + dx, y, z0 + dz, MAT_AIR);
                        } else if is_corner || is_beam {
                            self.set(x0 + dx, y, z0 + dz, MAT_TIMBER);
                        } else if dy == 1 {
                            self.set(x0 + dx, y, z0 + dz, MAT_LIMESTONE);
                        } else {
                            self.set(x0 + dx, y, z0 + dz, MAT_PLASTER);
                        }
                    } else {
                        self.set(x0 + dx, y, z0 + dz, MAT_AIR);
                    }
                }
            }
        }

        // Warm interior hearth lantern & table
        self.set(x0 + 5, base_y + 1, z0 + 5, MAT_TIMBER);
        self.set(x0 + 5, base_y + 2, z0 + 5, MAT_LANTERN);

        // Pitched terracotta tile roof with generous eaves
        for step in 0..=5 {
            let ry = base_y + h + 1 + step;
            let z_min = z0 - 1 + step;
            let z_max = z0 + d + 1 - step;
            if z_min > z_max {
                break;
            }
            for dx in -1..=(w + 1) {
                for z in z_min..=z_max {
                    let is_slope = z == z_min || z == z_max || step == 5;
                    if is_slope {
                        self.set(x0 + dx, ry, z, MAT_TERRACOTTA);
                    } else if dx == 0 || dx == w {
                        self.set(x0 + dx, ry, z, MAT_PLASTER);
                    }
                }
            }
        }
    }

    fn build_aqueduct(&mut self, x0: i32, base_y: i32, z0: i32, len: i32) {
        let arch_h = 9;
        for dx in 0..len {
            let x = x0 + dx;
            let phase = dx % 7;
            // Ruined break near the end for dramatic silhouette
            if dx > len - 5 && dx % 2 == 0 {
                continue;
            }
            for dz in -1..=1 {
                let z = z0 + dz;
                // Pillars
                if phase == 0 || phase == 1 {
                    for y in (base_y - 5).max(1)..=(base_y + arch_h) {
                        self.set(x, y, z, if y % 4 == 0 { MAT_SLATE } else { MAT_LIMESTONE });
                    }
                } else {
                    // Upper arch curve
                    let arch_clear = if phase == 4 { arch_h - 1 } else if phase == 3 || phase == 5 { arch_h - 2 } else { arch_h - 3 };
                    for y in (base_y + arch_clear)..=(base_y + arch_h) {
                        self.set(x, y, z, MAT_LIMESTONE);
                    }
                }
                // Channel trough on top
                if dz.abs() == 1 {
                    self.set(x, base_y + arch_h + 1, z, MAT_SLATE);
                } else {
                    self.set(x, base_y + arch_h + 1, z, MAT_WATER);
                }
            }
        }
    }

    fn build_pavilion(&mut self, x0: i32, base_y: i32, z0: i32) {
        // Open timber market pavilion with 4 corner pillars (fun to demolish!)
        for dx in 0..=6 {
            for dz in 0..=6 {
                for y in (base_y - 2).max(1)..=base_y {
                    self.set(x0 + dx, y, z0 + dz, MAT_LIMESTONE);
                }
                for dy in 1..=5 {
                    self.set(x0 + dx, base_y + dy, z0 + dz, MAT_AIR);
                }
            }
        }
        // 4 pillars
        for &(px, pz) in &[(0, 0), (6, 0), (0, 6), (6, 6)] {
            for dy in 1..=5 {
                self.set(x0 + px, base_y + dy, z0 + pz, MAT_TIMBER);
            }
        }
        // Roof & hanging lantern
        for dx in -1..=7 {
            for dz in -1..=7 {
                let edge = dx == -1 || dx == 7 || dz == -1 || dz == 7;
                self.set(x0 + dx, base_y + 5, z0 + dz, if edge { MAT_TIMBER } else { MAT_TERRACOTTA });
            }
        }
        for dx in 1..=5 {
            for dz in 1..=5 {
                self.set(x0 + dx, base_y + 6, z0 + dz, MAT_TERRACOTTA);
            }
        }
        self.set(x0 + 3, base_y + 4, z0 + 3, MAT_LANTERN);
    }

    fn generate_vegetation(&mut self, seed: u32, water_level: i32) {
        // Place ~55 varied oak & cypress trees outside buildings/river/spawn
        for i in 0..90 {
            let rx = (hash_3i(i, 11, 3, seed) * (WORLD_X as f32 - 14.0)) as i32 + 7;
            let rz = (hash_3i(i, 29, 7, seed) * (WORLD_Z as f32 - 14.0)) as i32 + 7;

            // Keep clear of spawn, bridge, villa, watchtower, aqueduct, pavilion
            if (rx - 48).abs() < 8 && (rz - 22).abs() < 8 { continue; }
            if rx >= 22 && rx <= 39 && rz >= 38 && rz <= 53 { continue; }
            if rx >= 58 && rx <= 74 && rz >= 38 && rz <= 54 { continue; }
            if rx >= 38 && rx <= 58 && rz >= 42 && rz <= 51 { continue; }
            if rx >= 32 && rx <= 64 && rz >= 65 && rz <= 73 { continue; }
            if rx >= 32 && rx <= 42 && rz >= 26 && rz <= 36 { continue; }

            let y = self.surface_height(rx, rz);
            if y <= water_level + 1 || y > 26 { continue; }
            if self.get(rx, y, rz) != MAT_GRASS { continue; }

            let kind = hash_3i(rx, y, rz, seed.wrapping_add(77));
            if kind < 0.48 {
                self.plant_oak(rx, y + 1, rz, seed.wrapping_add(i as u32));
            } else if kind < 0.85 {
                self.plant_cypress(rx, y + 1, rz, seed.wrapping_add(i as u32));
            } else {
                // Shrub + wildflowers
                self.set(rx, y + 1, rz, MAT_FOLIAGE_OAK);
                self.set(rx + 1, y + 1, rz, MAT_FOLIAGE_OAK);
                self.set(rx, y + 2, rz, MAT_FOLIAGE_OAK);
                self.set(rx - 1, y + 1, rz + 1, MAT_FLOWER);
            }
        }

        // Scatter subtle wildflower accents on sunny grass
        for z in 6..(WORLD_Z as i32 - 6) {
            for x in 6..(WORLD_X as i32 - 6) {
                let h = hash_3i(x, 19, z, seed.wrapping_add(991));
                if h > 0.992 {
                    let y = self.surface_height(x, z);
                    if self.get(x, y, z) == MAT_GRASS && self.get(x, y + 1, z) == MAT_AIR {
                        self.set(x, y + 1, z, MAT_FLOWER);
                    }
                }
            }
        }
    }

    fn plant_oak(&mut self, x: i32, y: i32, z: i32, seed: u32) {
        let trunk_h = 4 + (hash_u32(seed) % 3) as i32;
        for dy in 0..trunk_h {
            self.set(x, y + dy, z, MAT_TIMBER);
        }
        let cy = y + trunk_h;
        for dy in -1..=2 {
            let r: i32 = if dy == 2 { 1 } else if dy == 1 { 2 } else { 3 };
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dz * dz <= r * r + 1 {
                        if hash_3i(x + dx, cy + dy, z + dz, seed) > 0.14 {
                            if self.get(x + dx, cy + dy, z + dz) == MAT_AIR {
                                self.set(x + dx, cy + dy, z + dz, MAT_FOLIAGE_OAK);
                            }
                        }
                    }
                }
            }
        }
    }

    fn plant_cypress(&mut self, x: i32, y: i32, z: i32, seed: u32) {
        let h = 7 + (hash_u32(seed) % 4) as i32;
        for dy in 0..(h - 1) {
            self.set(x, y + dy, z, MAT_TIMBER);
        }
        for dy in 2..=h {
            let r: i32 = if dy >= h - 1 { 0 } else if dy >= h - 3 { 1 } else if dy <= 4 { 2 } else { 1 };
            for dz in -r..=r {
                for dx in -r..=r {
                    if dx.abs() + dz.abs() <= r + 1 {
                        if self.get(x + dx, y + dy, z + dz) == MAT_AIR {
                            self.set(x + dx, y + dy, z + dz, MAT_FOLIAGE_PINE);
                        }
                    }
                }
            }
        }
    }
}

/// 3D DDA voxel raycast returning (hit, hx, hy, hz, nx, ny, nz, dist)
pub fn raycast_dda(
    world: &World,
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    max_dist: f32,
    ignore_water: bool,
) -> (bool, i32, i32, i32, i32, i32, i32, f32) {
    let mut x = ox.floor() as i32;
    let mut y = oy.floor() as i32;
    let mut z = oz.floor() as i32;

    let step_x = if dx > 0.0 { 1 } else if dx < 0.0 { -1 } else { 0 };
    let step_y = if dy > 0.0 { 1 } else if dy < 0.0 { -1 } else { 0 };
    let step_z = if dz > 0.0 { 1 } else if dz < 0.0 { -1 } else { 0 };

    let t_delta_x = if dx.abs() > 1e-6 { (1.0 / dx).abs() } else { 1e9 };
    let t_delta_y = if dy.abs() > 1e-6 { (1.0 / dy).abs() } else { 1e9 };
    let t_delta_z = if dz.abs() > 1e-6 { (1.0 / dz).abs() } else { 1e9 };

    let mut t_max_x = if step_x > 0 { ((x + 1) as f32 - ox) * t_delta_x } else if step_x < 0 { (ox - x as f32) * t_delta_x } else { 1e9 };
    let mut t_max_y = if step_y > 0 { ((y + 1) as f32 - oy) * t_delta_y } else if step_y < 0 { (oy - y as f32) * t_delta_y } else { 1e9 };
    let mut t_max_z = if step_z > 0 { ((z + 1) as f32 - oz) * t_delta_z } else if step_z < 0 { (oz - z as f32) * t_delta_z } else { 1e9 };

    let mut nx = 0;
    let mut ny = 0;
    let mut nz = 0;
    let mut t = 0.0f32;

    for _ in 0..240 {
        if t > max_dist {
            break;
        }
        if in_bounds(x, y, z) {
            let m = world.get(x, y, z);
            let hit = if ignore_water { is_solid(m) } else { m != MAT_AIR };
            if hit && t > 0.001 {
                return (true, x, y, z, nx, ny, nz, t);
            }
        }
        if t_max_x < t_max_y {
            if t_max_x < t_max_z {
                x += step_x;
                t = t_max_x;
                t_max_x += t_delta_x;
                nx = -step_x; ny = 0; nz = 0;
            } else {
                z += step_z;
                t = t_max_z;
                t_max_z += t_delta_z;
                nx = 0; ny = 0; nz = -step_z;
            }
        } else if t_max_y < t_max_z {
            y += step_y;
            t = t_max_y;
            t_max_y += t_delta_y;
            nx = 0; ny = -step_y; nz = 0;
        } else {
            z += step_z;
            t = t_max_z;
            t_max_z += t_delta_z;
            nx = 0; ny = 0; nz = -step_z;
        }
    }

    (false, 0, 0, 0, 0, 0, 0, max_dist)
}
