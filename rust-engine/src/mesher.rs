// Face-culled vertex-color voxel mesher with per-vertex AO and optional CPU DDA ray-traced sun/GI lighting.
// ZERO textures: outputs 12 floats (48 bytes) per vertex:
// [px, py, pz, ao, nx, ny, nz, mat_id, r, g, b, rt_sun_vis]

use crate::world::{
    hash_3i, is_opaque, is_urban_district, raycast_dda, DistrictKind, World, BLOCK_V, CHUNK_SIZE,
    CITY_GRADE_Y, MATERIALS, MAT_AIR, MAT_BEDROCK, MAT_COPPER, MAT_DIRT, MAT_FLOWER, MAT_FOLIAGE_OAK,
    MAT_FOLIAGE_PINE, MAT_GRASS, MAT_LANTERN, MAT_LIMESTONE, MAT_PLASTER, MAT_SAND, MAT_SLATE,
    MAT_TERRACOTTA, MAT_TIMBER, MAT_WATER, VOXEL_SCALE, WATER_LEVEL_Y, WORLD_Y,
};

#[inline]
pub fn is_organic_terrain(mat: u8) -> bool {
    matches!(mat, MAT_GRASS | MAT_DIRT | MAT_SAND | MAT_BEDROCK)
}

#[allow(dead_code)]
pub const FLOATS_PER_VERTEX: usize = 12;

#[derive(Copy, Clone)]
struct FaceDef {
    normal: [i32; 3],
    // 4 corner offsets in unit cube (CCW when viewed from outside)
    corners: [[f32; 3]; 4],
    // Tangent vectors for AO neighbor lookup
    u: [i32; 3],
    v: [i32; 3],
    // Sign of u, v per corner
    uv_signs: [[i32; 2]; 4],
}

const FACES: [FaceDef; 6] = [
    // +X
    FaceDef {
        normal: [1, 0, 0],
        corners: [[1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]],
        u: [0, 0, 1],
        v: [0, 1, 0],
        uv_signs: [[1, -1], [-1, -1], [-1, 1], [1, 1]],
    },
    // -X
    FaceDef {
        normal: [-1, 0, 0],
        corners: [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0]],
        u: [0, 0, 1],
        v: [0, 1, 0],
        uv_signs: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    },
    // +Y (Top)
    FaceDef {
        normal: [0, 1, 0],
        corners: [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        u: [1, 0, 0],
        v: [0, 0, 1],
        uv_signs: [[-1, 1], [1, 1], [1, -1], [-1, -1]],
    },
    // -Y (Bottom)
    FaceDef {
        normal: [0, -1, 0],
        corners: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        u: [1, 0, 0],
        v: [0, 0, 1],
        uv_signs: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    },
    // +Z
    FaceDef {
        normal: [0, 0, 1],
        corners: [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]],
        u: [1, 0, 0],
        v: [0, 1, 0],
        uv_signs: [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    },
    // -Z
    FaceDef {
        normal: [0, 0, -1],
        corners: [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        u: [1, 0, 0],
        v: [0, 1, 0],
        uv_signs: [[1, -1], [-1, -1], [-1, 1], [1, 1]],
    },
];

#[inline]
fn vertex_ao(side1: bool, side2: bool, corner: bool) -> f32 {
    let occ = if side1 && side2 {
        3
    } else {
        (side1 as u8) + (side2 as u8) + (corner as u8)
    };
    match occ {
        0 => 1.0,
        1 => 0.78,
        2 => 0.56,
        _ => 0.36,
    }
}

pub fn mesh_chunk_into(
    world: &World,
    cx: i32,
    cz: i32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    out_verts.clear();

    let x0 = cx * CHUNK_SIZE as i32;
    let z0 = cz * CHUNK_SIZE as i32;
    let x1 = x0 + CHUNK_SIZE as i32;
    let z1 = z0 + CHUNK_SIZE as i32;

    let mut vert_count = 0usize;

    for y in 0..WORLD_Y as i32 {
        for z in z0..z1 {
            for x in x0..x1 {
                let mat = world.get(x, y, z);
                if mat == MAT_AIR {
                    continue;
                }
                let is_water = mat == MAT_WATER;
                let props = MATERIALS[(mat & 15) as usize];

                // Deterministic natural per-voxel vertex color variation (zero textures!)
                let j1 = (hash_3i(x, y, z, world.seed) - 0.5) * 2.0 * props.jitter;
                let j2 = (hash_3i(x + 17, y - 9, z + 31, world.seed) - 0.5) * props.jitter * 0.7;
                let r = (props.r + j1).clamp(0.02, 1.0);
                let g = (props.g + j1 * 0.85 + j2).clamp(0.02, 1.0);
                let b = (props.b + j1 * 0.7 - j2 * 0.6).clamp(0.02, 1.0);

                for face in &FACES {
                    let nx = face.normal[0];
                    let ny = face.normal[1];
                    let nz = face.normal[2];
                    let neighbor = world.get(x + nx, y + ny, z + nz);

                    // Cull hidden faces
                    if is_water {
                        // Only render top water surface against air
                        if ny != 1 || neighbor != MAT_AIR {
                            continue;
                        }
                    } else if is_opaque(neighbor) {
                        continue;
                    }

                    // Compute 4 corner AO values
                    let mut aos = [1.0f32; 4];
                    if !is_water && mat != MAT_LANTERN {
                        for ci in 0..4 {
                            let su = face.uv_signs[ci][0];
                            let sv = face.uv_signs[ci][1];
                            let bx = x + nx;
                            let by = y + ny;
                            let bz = z + nz;

                            let s1 = is_opaque(world.get(
                                bx + face.u[0] * su,
                                by + face.u[1] * su,
                                bz + face.u[2] * su,
                            ));
                            let s2 = is_opaque(world.get(
                                bx + face.v[0] * sv,
                                by + face.v[1] * sv,
                                bz + face.v[2] * sv,
                            ));
                            let cr = is_opaque(world.get(
                                bx + face.u[0] * su + face.v[0] * sv,
                                by + face.u[1] * su + face.v[1] * sv,
                                bz + face.u[2] * su + face.v[2] * sv,
                            ));
                            aos[ci] = vertex_ao(s1, s2, cr);
                        }
                    }

                    // Optional CPU DDA ray-traced sun shadow & sky openness for fallback renderer
                    let mut rt_sun = 1.0f32;
                    if bake_rt_shadows {
                        let ndotl = nx as f32 * sun_x + ny as f32 * sun_y + nz as f32 * sun_z;
                        if ndotl <= 0.01 {
                            rt_sun = 0.0;
                        } else {
                            let ox = (x as f32 + 0.5) * VOXEL_SCALE + nx as f32 * 0.28;
                            let oy = (y as f32 + 0.5) * VOXEL_SCALE + ny as f32 * 0.28;
                            let oz = (z as f32 + 0.5) * VOXEL_SCALE + nz as f32 * 0.28;
                            let (hit, _, _, _, _, _, _, _) = raycast_dda(
                                world,
                                ox,
                                oy,
                                oz,
                                sun_x,
                                sun_y,
                                sun_z,
                                shadow_max_dist,
                                true,
                            );
                            rt_sun = if hit { 0.0 } else { 1.0 };
                        }
                    }

                    // Slight water surface recess for crisp shoreline framing
                    let y_offset = if is_water { -0.09 } else { 0.0 };

                    // Flip quad diagonal when AO anisotropy warrants smoother interpolation
                    let indices: [usize; 6] = if aos[0] + aos[2] > aos[1] + aos[3] {
                        [0, 1, 2, 0, 2, 3]
                    } else {
                        [1, 2, 3, 1, 3, 0]
                    };

                    for &ci in &indices {
                        let c = face.corners[ci];
                        out_verts.push((x as f32 + c[0]) * VOXEL_SCALE);
                        out_verts.push((y as f32 + c[1]) * VOXEL_SCALE + y_offset);
                        out_verts.push((z as f32 + c[2]) * VOXEL_SCALE);
                        out_verts.push(aos[ci]);

                        out_verts.push(nx as f32);
                        out_verts.push(ny as f32);
                        out_verts.push(nz as f32);
                        out_verts.push(mat as f32);

                        out_verts.push(r);
                        out_verts.push(g);
                        out_verts.push(b);
                        out_verts.push(rt_sun);
                        vert_count += 1;
                    }
                }
            }
        }
    }

    vert_count
}

#[inline]
fn lod_step(lod: u32) -> i32 {
    match lod {
        0 => 1,  // 10 cm (0.1m) ultra-fine micro-voxels
        1 => 2,  // 20 cm (0.2m) fine
        2 => 4,  // 40 cm (0.4m) standard
        3 => 8,  // 80 cm (0.8m) medium
        4 => 16, // 1.6 m coarse
        _ => 32, // 3.2 m macro
    }
}

#[inline]
fn sample_macro_voxel(world: &World, gx: i32, gy: i32, gz: i32, step: i32) -> u8 {
    let bx = gx * step;
    let by = gy * step;
    let bz = gz * step;
    if !world.in_bounds(bx, by, bz) {
        return MAT_AIR;
    }
    if step == 1 {
        return world.get(bx, by, bz);
    }

    let stride = if step >= 8 { 2 } else { 1 };
    let mut best_solid: u8 = MAT_AIR;
    let mut best_solid_y: i32 = -1;
    let mut has_water = false;

    let mut dy = step - 1;
    while dy >= 0 {
        let y = by + dy;
        if y < WORLD_Y as i32 {
            let mut dz = 0;
            while dz < step {
                let z = bz + dz;
                let mut dx = 0;
                while dx < step {
                    let x = bx + dx;
                    let m = world.get(x, y, z);
                    if m != MAT_AIR {
                        if m == MAT_WATER {
                            has_water = true;
                        } else if y > best_solid_y || (y == best_solid_y && m == MAT_LANTERN) {
                            best_solid = m;
                            best_solid_y = y;
                        }
                    }
                    dx += stride;
                }
                dz += stride;
            }
            if best_solid != MAT_AIR {
                break;
            }
        }
        dy -= stride;
    }

    if best_solid != MAT_AIR {
        best_solid
    } else if has_water {
        MAT_WATER
    } else {
        MAT_AIR
    }
}

#[allow(clippy::too_many_arguments)]
fn push_greedy_quad(
    out_verts: &mut Vec<f32>,
    corners: [[f32; 3]; 4],
    nx: f32,
    ny: f32,
    nz: f32,
    mat: u8,
    r: f32,
    g: f32,
    b: f32,
    ao: f32,
    rt_sun: f32,
) -> usize {
    let indices: [usize; 6] = [0, 1, 2, 0, 2, 3];
    for &ci in &indices {
        let c = corners[ci];
        out_verts.push(c[0]);
        out_verts.push(c[1]);
        out_verts.push(c[2]);
        out_verts.push(ao);

        out_verts.push(nx);
        out_verts.push(ny);
        out_verts.push(nz);
        out_verts.push(mat as f32);

        out_verts.push(r);
        out_verts.push(g);
        out_verts.push(b);
        out_verts.push(rt_sun);
    }
    6
}

/// Multi-level Vertex LOD mesher:
/// - lod 0: Full 1x1x1 per-voxel detail with per-vertex AO and per-voxel jitter
/// - lod 1: 1x1x1 greedy-merged coplanar faces (~50-65% vertex reduction, identical silhouette)
/// - lod 2: 2x2x2 downsampled macro-voxels + greedy face merging (~80% vertex reduction)
/// - lod 3: 4x4x4 coarse silhouette + greedy face merging (~94% vertex reduction)
#[allow(clippy::too_many_arguments)]
pub fn mesh_chunk_lod_into(
    world: &World,
    cx: i32,
    cz: i32,
    lod: u32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    if lod == 0 {
        return mesh_chunk_into(
            world,
            cx,
            cz,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    }

    out_verts.clear();

    let step: i32 = lod_step(lod);
    let step_f = step as f32 * VOXEL_SCALE;
    let dim_xz = (CHUNK_SIZE as i32) / step;
    let dim_y = (WORLD_Y as i32) / step;

    let gx0 = (cx * CHUNK_SIZE as i32).div_euclid(step);
    let gz0 = (cz * CHUNK_SIZE as i32).div_euclid(step);

    // Cache chunk macro-voxels in compact local grid (max 16*48*16 = 12288 bytes)
    let mut local = vec![MAT_AIR; (dim_xz * dim_y * dim_xz) as usize];
    for gy in 0..dim_y {
        for lz in 0..dim_xz {
            for lx in 0..dim_xz {
                let m = sample_macro_voxel(world, gx0 + lx, gy, gz0 + lz, step);
                local[(lx + lz * dim_xz + gy * dim_xz * dim_xz) as usize] = m;
            }
        }
    }

    let get_cell = |lx: i32, ly: i32, lz: i32| -> u8 {
        if lx >= 0 && lx < dim_xz && ly >= 0 && ly < dim_y && lz >= 0 && lz < dim_xz {
            local[(lx + lz * dim_xz + ly * dim_xz * dim_xz) as usize]
        } else {
            sample_macro_voxel(world, gx0 + lx, ly, gz0 + lz, step)
        }
    };

    let mut vert_count = 0usize;
    let mut mask = vec![0u8; (dim_xz * dim_y).max(dim_xz * dim_xz) as usize];

    // Greedy mesh each of the 6 cardinal face directions:
    // 0: +X, 1: -X, 2: +Y, 3: -Y, 4: +Z, 5: -Z
    let face_normals: [[i32; 3]; 6] = [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ];

    for (face_idx, normal) in face_normals.iter().enumerate() {
        let nx = normal[0];
        let ny = normal[1];
        let nz = normal[2];

        let (slice_len, u_len, v_len) = match face_idx {
            0 | 1 => (dim_xz, dim_xz, dim_y), // slice = X, u = Z, v = Y
            2 | 3 => (dim_y, dim_xz, dim_xz), // slice = Y, u = X, v = Z
            _ => (dim_xz, dim_xz, dim_y),     // slice = Z, u = X, v = Y
        };

        for s in 0..slice_len {
            let slice_area = (u_len * v_len) as usize;
            for item in mask.iter_mut().take(slice_area) {
                *item = 0;
            }

            // Fill 2D visibility mask for this slice
            for v in 0..v_len {
                for u in 0..u_len {
                    let (lx, ly, lz) = match face_idx {
                        0 | 1 => (s, v, u),
                        2 | 3 => (u, s, v),
                        _ => (u, v, s),
                    };
                    let mat = get_cell(lx, ly, lz);
                    if mat == MAT_AIR {
                        continue;
                    }
                    let neighbor = get_cell(lx + nx, ly + ny, lz + nz);
                    if mat == MAT_WATER {
                        if ny != 1 || neighbor != MAT_AIR {
                            continue;
                        }
                    } else if is_opaque(neighbor) {
                        continue;
                    }
                    mask[(u + v * u_len) as usize] = mat;
                }
            }

            // Greedy merge maximal rectangles of identical material
            for v in 0..v_len {
                let mut u = 0;
                while u < u_len {
                    let mat = mask[(u + v * u_len) as usize];
                    if mat == 0 {
                        u += 1;
                        continue;
                    }

                    // Expand width along u
                    let mut w = 1;
                    while u + w < u_len && mask[(u + w + v * u_len) as usize] == mat {
                        w += 1;
                    }

                    // Expand height along v
                    let mut h = 1;
                    'expand_h: while v + h < v_len {
                        for k in 0..w {
                            if mask[(u + k + (v + h) * u_len) as usize] != mat {
                                break 'expand_h;
                            }
                        }
                        h += 1;
                    }

                    // Clear consumed rectangle from mask
                    for dv in 0..h {
                        for du in 0..w {
                            mask[(u + du + (v + dv) * u_len) as usize] = 0;
                        }
                    }

                    // Compute world-space corners with exact CCW outward winding
                    let wx0 = (gx0 * step) as f32 * VOXEL_SCALE;
                    let wz0 = (gz0 * step) as f32 * VOXEL_SCALE;
                    let y_offset = if mat == MAT_WATER { -0.09 } else { 0.0 };

                    let corners: [[f32; 3]; 4] = match face_idx {
                        0 => {
                            // +X
                            let x = wx0 + (s + 1) as f32 * step_f;
                            let z_min = wz0 + u as f32 * step_f;
                            let z_max = wz0 + (u + w) as f32 * step_f;
                            let y_min = v as f32 * step_f;
                            let y_max = (v + h) as f32 * step_f;
                            [[x, y_min, z_max], [x, y_min, z_min], [x, y_max, z_min], [x, y_max, z_max]]
                        }
                        1 => {
                            // -X
                            let x = wx0 + s as f32 * step_f;
                            let z_min = wz0 + u as f32 * step_f;
                            let z_max = wz0 + (u + w) as f32 * step_f;
                            let y_min = v as f32 * step_f;
                            let y_max = (v + h) as f32 * step_f;
                            [[x, y_min, z_min], [x, y_min, z_max], [x, y_max, z_max], [x, y_max, z_min]]
                        }
                        2 => {
                            // +Y
                            let y = (s + 1) as f32 * step_f + y_offset;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let z_min = wz0 + v as f32 * step_f;
                            let z_max = wz0 + (v + h) as f32 * step_f;
                            [[x_min, y, z_max], [x_max, y, z_max], [x_max, y, z_min], [x_min, y, z_min]]
                        }
                        3 => {
                            // -Y
                            let y = s as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let z_min = wz0 + v as f32 * step_f;
                            let z_max = wz0 + (v + h) as f32 * step_f;
                            [[x_min, y, z_min], [x_max, y, z_min], [x_max, y, z_max], [x_min, y, z_max]]
                        }
                        4 => {
                            // +Z
                            let z = wz0 + (s + 1) as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let y_min = v as f32 * step_f;
                            let y_max = (v + h) as f32 * step_f;
                            [[x_min, y_min, z], [x_max, y_min, z], [x_max, y_max, z], [x_min, y_max, z]]
                        }
                        _ => {
                            // -Z
                            let z = wz0 + s as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let y_min = v as f32 * step_f;
                            let y_max = (v + h) as f32 * step_f;
                            [[x_max, y_min, z], [x_min, y_min, z], [x_min, y_max, z], [x_max, y_max, z]]
                        }
                    };

                    let props = MATERIALS[(mat & 15) as usize];
                    let cx_m = (corners[0][0] + corners[2][0]) * 0.5;
                    let cy_m = (corners[0][1] + corners[2][1]) * 0.5;
                    let cz_m = (corners[0][2] + corners[2][2]) * 0.5;
                    let j = (hash_3i(cx_m as i32, cy_m as i32, cz_m as i32, world.seed) - 0.5)
                        * props.jitter
                        * 0.85;
                    let r = (props.r + j).clamp(0.02, 1.0);
                    let g = (props.g + j * 0.85).clamp(0.02, 1.0);
                    let b = (props.b + j * 0.7).clamp(0.02, 1.0);

                    // Slight directional AO approximation for greedy LOD quads
                    let ao = if mat == MAT_WATER || mat == MAT_LANTERN {
                        1.0
                    } else if ny > 0 {
                        0.96
                    } else if ny < 0 {
                        0.72
                    } else {
                        0.88
                    };

                    let mut rt_sun = 1.0f32;
                    if bake_rt_shadows {
                        let ndotl = nx as f32 * sun_x + ny as f32 * sun_y + nz as f32 * sun_z;
                        if ndotl <= 0.01 {
                            rt_sun = 0.0;
                        } else {
                            let (hit, _, _, _, _, _, _, _) = raycast_dda(
                                world,
                                cx_m + nx as f32 * 0.55,
                                cy_m + ny as f32 * 0.55,
                                cz_m + nz as f32 * 0.55,
                                sun_x,
                                sun_y,
                                sun_z,
                                shadow_max_dist,
                                true,
                            );
                            rt_sun = if hit { 0.0 } else { 1.0 };
                        }
                    }

                    vert_count += push_greedy_quad(
                        out_verts,
                        corners,
                        nx as f32,
                        ny as f32,
                        nz as f32,
                        mat,
                        r,
                        g,
                        b,
                        ao,
                        rt_sun,
                    );

                    u += w;
                }
            }
        }
    }

    vert_count
}

#[derive(Copy, Clone)]
struct DualVert {
    valid: bool,
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    r: f32,
    g: f32,
    b: f32,
    ao: f32,
    mat: u8,
}

impl DualVert {
    const EMPTY: Self = Self {
        valid: false,
        px: 0.0, py: 0.0, pz: 0.0,
        nx: 0.0, ny: 1.0, nz: 0.0,
        r: 0.36, g: 0.56, b: 0.23,
        ao: 1.0,
        mat: MAT_GRASS,
    };
}

/// Appends Surface Nets smooth organic terrain for a chunk (seamless across all chunk boundaries!).
/// Natural terrain (Grass, Dirt, Sand, Bedrock) gets smooth sloped hills & smooth gradient normals,
/// while crisp architectural structures remain razor-sharp.
#[allow(clippy::too_many_arguments)]
fn append_organic_surface_nets(
    world: &World,
    cx: i32,
    cy_opt: Option<i32>,
    cz: i32,
    lod: u32,
    terrain_smooth: f32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    let step: i32 = lod_step(lod);
    let step_f = step as f32 * VOXEL_SCALE;
    let dim_xz = (CHUNK_SIZE as i32) / step;
    let (gy0, dim_y) = match cy_opt {
        Some(cy) => ((cy * CHUNK_SIZE as i32).div_euclid(step), (CHUNK_SIZE as i32) / step),
        None => (0, (WORLD_Y as i32) / step),
    };
    let gx0 = (cx * CHUNK_SIZE as i32).div_euclid(step);
    let gz0 = (cz * CHUNK_SIZE as i32).div_euclid(step);

    // Pad dual cells by 1 on negative & positive sides so quads along 3D brick borders stitch seamlessly
    let dx_len = (dim_xz + 2) as usize;
    let dy_len = (dim_y + 2) as usize;
    let dz_len = (dim_xz + 2) as usize;

    // Sample macro-voxels with 2-cell halo for density & gradient normals
    let sx_len = (dim_xz + 4) as usize;
    let sy_len = (dim_y + 4) as usize;
    let sz_len = (dim_xz + 4) as usize;
    let mut grid = vec![MAT_AIR; sx_len * sy_len * sz_len];

    let s_idx = |lx: i32, ly: i32, lz: i32| -> usize {
        (lx + 2) as usize + (lz + 2) as usize * sx_len + (ly + 2) as usize * sx_len * sz_len
    };

    for ly in -2..=(dim_y + 1) {
        for lz in -2..=(dim_xz + 1) {
            for lx in -2..=(dim_xz + 1) {
                let m = sample_macro_voxel(world, gx0 + lx, gy0 + ly, gz0 + lz, step);
                grid[s_idx(lx, ly, lz)] = m;
            }
        }
    }

    let get_m = |lx: i32, ly: i32, lz: i32| -> u8 {
        grid[s_idx(
            lx.clamp(-2, dim_xz + 1),
            ly.clamp(-2, dim_y + 1),
            lz.clamp(-2, dim_xz + 1),
        )]
    };
    let is_sol = |lx: i32, ly: i32, lz: i32| -> bool {
        is_opaque(grid[s_idx(
            lx.clamp(-2, dim_xz + 1),
            ly.clamp(-2, dim_y + 1),
            lz.clamp(-2, dim_xz + 1),
        )])
    };

    // 12 edges of a unit cube for Surface Nets edge crossing averaging
    const CUBE_CORNERS: [[i32; 3]; 8] = [
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ];
    const CUBE_EDGES: [[usize; 2]; 12] = [
        [0, 1], [2, 3], [4, 5], [6, 7],
        [0, 2], [1, 3], [4, 6], [5, 7],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ];

    let mut duals = vec![DualVert::EMPTY; dx_len * dy_len * dz_len];
    let d_idx = |lx: i32, ly: i32, lz: i32| -> usize {
        (lx + 1) as usize + (lz + 1) as usize * dx_len + (ly + 1) as usize * dx_len * dz_len
    };

    let smooth = terrain_smooth.clamp(0.0, 1.0);

    for ly in -1..=dim_y {
        for lz in -1..=dim_xz {
            for lx in -1..=dim_xz {
                let mut mask = 0u8;
                let mut has_organic = false;
                let mut corner_mats = [MAT_AIR; 8];

                for (ci, c) in CUBE_CORNERS.iter().enumerate() {
                    let m = get_m(lx + c[0], ly + c[1], lz + c[2]);
                    corner_mats[ci] = m;
                    if is_opaque(m) {
                        mask |= 1u8 << ci;
                        if is_organic_terrain(m) {
                            has_organic = true;
                        }
                    }
                }

                if mask == 0 || mask == 255 || !has_organic {
                    continue;
                }

                // Average sign-changing edge midpoints inside this dual cell
                let mut sx = 0.0f32;
                let mut sy = 0.0f32;
                let mut sz = 0.0f32;
                let mut crossings = 0.0f32;

                for &[c0, c1] in &CUBE_EDGES {
                    let s0 = (mask & (1u8 << c0)) != 0;
                    let s1 = (mask & (1u8 << c1)) != 0;
                    if s0 != s1 {
                        let p0 = CUBE_CORNERS[c0];
                        let p1 = CUBE_CORNERS[c1];
                        sx += (p0[0] + p1[0]) as f32 * 0.5;
                        sy += (p0[1] + p1[1]) as f32 * 0.5;
                        sz += (p0[2] + p1[2]) as f32 * 0.5;
                        crossings += 1.0;
                    }
                }

                if crossings <= 0.0 {
                    continue;
                }

                // Continuous blend between cell center (blocky) and Surface Net crossing average (smooth organic)
                let avg_x = sx / crossings;
                let avg_y = sy / crossings;
                let avg_z = sz / crossings;
                let bx = 0.5 + (avg_x - 0.5) * smooth;
                let by = 0.5 + (avg_y - 0.5) * smooth;
                let bz = 0.5 + (avg_z - 0.5) * smooth;

                let px = ((gx0 + lx) as f32 + 0.5 + bx) * step_f;
                let py = ((gy0 + ly) as f32 + 0.5 + by) * step_f;
                let pz = ((gz0 + lz) as f32 + 0.5 + bz) * step_f;

                // Smooth 3D occupancy gradient normal (deterministic across chunk seams!)
                let mut gnx = 0.0f32;
                let mut gny = 0.0f32;
                let mut gnz = 0.0f32;
                for c in &CUBE_CORNERS {
                    let cx_i = lx + c[0];
                    let cy_i = ly + c[1];
                    let cz_i = lz + c[2];
                    let dx_g = (is_sol(cx_i - 1, cy_i, cz_i) as i32 - is_sol(cx_i + 1, cy_i, cz_i) as i32) as f32;
                    let dy_g = (is_sol(cx_i, cy_i - 1, cz_i) as i32 - is_sol(cx_i, cy_i + 1, cz_i) as i32) as f32;
                    let dz_g = (is_sol(cx_i, cy_i, cz_i - 1) as i32 - is_sol(cx_i, cy_i, cz_i + 1) as i32) as f32;
                    gnx += dx_g;
                    gny += dy_g;
                    gnz += dz_g;
                }
                let glen = (gnx * gnx + gny * gny + gnz * gnz).sqrt();
                let (nx, ny, nz) = if glen > 1e-4 {
                    (gnx / glen, gny / glen, gnz / glen)
                } else {
                    (0.0, 1.0, 0.0)
                };

                // Blend vertex colors across solid organic corners for natural transitions (grass <-> dirt <-> sand)
                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut w_sum = 0.0f32;
                let mut dom_mat = MAT_GRASS;
                let mut dom_prio = 0u8;
                let mut solid_corners = 0u32;

                for &m in &corner_mats {
                    if !is_opaque(m) {
                        continue;
                    }
                    solid_corners += 1;
                    if is_organic_terrain(m) {
                        let props = MATERIALS[(m & 15) as usize];
                        let w = if m == MAT_GRASS { 1.35 } else { 1.0 };
                        r_sum += props.r * w;
                        g_sum += props.g * w;
                        b_sum += props.b * w;
                        w_sum += w;
                        let prio = match m {
                            MAT_GRASS => 3,
                            MAT_SAND => 2,
                            MAT_DIRT => 1,
                            _ => 0,
                        };
                        if prio >= dom_prio {
                            dom_prio = prio;
                            dom_mat = m;
                        }
                    }
                }

                let j = (hash_3i(gx0 + lx, ly, gz0 + lz, world.seed) - 0.5) * 0.055;
                let (r, g, b) = if w_sum > 0.0 {
                    (
                        (r_sum / w_sum + j).clamp(0.02, 1.0),
                        (g_sum / w_sum + j * 0.85).clamp(0.02, 1.0),
                        (b_sum / w_sum + j * 0.7).clamp(0.02, 1.0),
                    )
                } else {
                    (0.36, 0.56, 0.23)
                };

                // Local concavity AO from solid corner density (crevices darker, ridges brighter)
                let ao = match solid_corners {
                    0..=3 => 1.0,
                    4 => 0.94,
                    5 => 0.84,
                    6 => 0.72,
                    _ => 0.58,
                };

                duals[d_idx(lx, ly, lz)] = DualVert {
                    valid: true,
                    px, py, pz,
                    nx, ny, nz,
                    r, g, b,
                    ao,
                    mat: dom_mat,
                };
            }
        }
    }

    let mut vert_count = 0usize;

    let mut emit_quad = |q: [DualVert; 4], flip: bool, face_n: [f32; 3]| {
        if !q[0].valid || !q[1].valid || !q[2].valid || !q[3].valid {
            return;
        }
        let indices: [usize; 6] = if flip {
            [0, 2, 1, 0, 3, 2]
        } else {
            [0, 1, 2, 0, 2, 3]
        };

        let mut rt_sun = 1.0f32;
        if bake_rt_shadows {
            let cx_m = (q[0].px + q[1].px + q[2].px + q[3].px) * 0.25;
            let cy_m = (q[0].py + q[1].py + q[2].py + q[3].py) * 0.25;
            let cz_m = (q[0].pz + q[1].pz + q[2].pz + q[3].pz) * 0.25;
            let avg_nx = q[0].nx + q[1].nx + q[2].nx + q[3].nx;
            let avg_ny = q[0].ny + q[1].ny + q[2].ny + q[3].ny;
            let avg_nz = q[0].nz + q[1].nz + q[2].nz + q[3].nz;
            let ndotl = avg_nx * sun_x + avg_ny * sun_y + avg_nz * sun_z;
            if ndotl <= 0.01 {
                rt_sun = 0.0;
            } else {
                let len = (avg_nx * avg_nx + avg_ny * avg_ny + avg_nz * avg_nz).sqrt().max(1e-4);
                let (hit, _, _, _, _, _, _, _) = raycast_dda(
                    world,
                    cx_m + (avg_nx / len) * 0.55,
                    cy_m + (avg_ny / len) * 0.55,
                    cz_m + (avg_nz / len) * 0.55,
                    sun_x,
                    sun_y,
                    sun_z,
                    shadow_max_dist,
                    true,
                );
                rt_sun = if hit { 0.0 } else { 1.0 };
            }
        }

        for &ci in &indices {
            let v = q[ci];
            // Smoothly interpolate between flat face normal and smooth gradient normal by terrain_smooth
            let bnx = face_n[0] + (v.nx - face_n[0]) * smooth;
            let bny = face_n[1] + (v.ny - face_n[1]) * smooth;
            let bnz = face_n[2] + (v.nz - face_n[2]) * smooth;
            let blen = (bnx * bnx + bny * bny + bnz * bnz).sqrt().max(1e-4);

            out_verts.push(v.px);
            out_verts.push(v.py);
            out_verts.push(v.pz);
            out_verts.push(v.ao);

            out_verts.push(bnx / blen);
            out_verts.push(bny / blen);
            out_verts.push(bnz / blen);
            out_verts.push(v.mat as f32);

            out_verts.push(v.r);
            out_verts.push(v.g);
            out_verts.push(v.b);
            out_verts.push(rt_sun);
            vert_count += 1;
        }
    };

    // Emit one Surface Net quad per sign-changing organic terrain edge owned by this 3D brick/chunk
    let ly_start = if cy_opt.is_some() { 0 } else { 1 };
    for ly in ly_start..dim_y {
        for lz in 0..dim_xz {
            for lx in 0..dim_xz {
                let m0 = get_m(lx, ly, lz);
                let s0 = is_opaque(m0);

                // +X edge: (lx, ly, lz) -> (lx + 1, ly, lz)
                let mx = get_m(lx + 1, ly, lz);
                let sx = is_opaque(mx);
                if s0 != sx && (is_organic_terrain(m0) || is_organic_terrain(mx)) {
                    let q = [
                        duals[d_idx(lx, ly - 1, lz - 1)],
                        duals[d_idx(lx, ly, lz - 1)],
                        duals[d_idx(lx, ly, lz)],
                        duals[d_idx(lx, ly - 1, lz)],
                    ];
                    let fn_dir = if s0 { [1.0, 0.0, 0.0] } else { [-1.0, 0.0, 0.0] };
                    emit_quad(q, !s0, fn_dir);
                }

                // +Y edge: (lx, ly, lz) -> (lx, ly + 1, lz)
                if cy_opt.is_some() || ly + 1 < dim_y {
                    let my = get_m(lx, ly + 1, lz);
                    let sy = is_opaque(my);
                    if s0 != sy && (is_organic_terrain(m0) || is_organic_terrain(my)) {
                        let q = [
                            duals[d_idx(lx - 1, ly, lz - 1)],
                            duals[d_idx(lx - 1, ly, lz)],
                            duals[d_idx(lx, ly, lz)],
                            duals[d_idx(lx, ly, lz - 1)],
                        ];
                        let fn_dir = if s0 { [0.0, 1.0, 0.0] } else { [0.0, -1.0, 0.0] };
                        emit_quad(q, !s0, fn_dir);
                    }
                }

                // +Z edge: (lx, ly, lz) -> (lx, ly, lz + 1)
                let mz = get_m(lx, ly, lz + 1);
                let sz = is_opaque(mz);
                if s0 != sz && (is_organic_terrain(m0) || is_organic_terrain(mz)) {
                    let q = [
                        duals[d_idx(lx - 1, ly - 1, lz)],
                        duals[d_idx(lx, ly - 1, lz)],
                        duals[d_idx(lx, ly, lz)],
                        duals[d_idx(lx - 1, ly, lz)],
                    ];
                    let fn_dir = if s0 { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] };
                    emit_quad(q, !s0, fn_dir);
                }
            }
        }
    }

    vert_count
}

/// Hybrid chunk mesher:
/// - When `terrain_smooth < 0.04`: uses pure cubic/greedy LOD meshing for maximum raw speed.
/// - When `terrain_smooth >= 0.04`: meshes organic terrain (Grass, Dirt, Sand, Bedrock) with
///   watertight Surface Nets smooth geometry + smooth gradient normals, while keeping architectural
///   structures, trees, and water crisp and exact!
#[allow(clippy::too_many_arguments)]
pub fn mesh_chunk_hybrid_into(
    world: &World,
    cx: i32,
    cz: i32,
    lod: u32,
    terrain_smooth: f32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    if terrain_smooth < 0.04 {
        return mesh_chunk_lod_into(
            world,
            cx,
            cz,
            lod,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    }

    out_verts.clear();
    let mut vert_count = 0usize;

    // 1. Crisp architectural structures, foliage & water (skip organic terrain which Surface Nets handles)
    if lod == 0 {
        vert_count += append_cubic_non_organic_lod0(
            world,
            cx,
            None,
            cz,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    } else {
        vert_count += append_greedy_non_organic(
            world,
            cx,
            None,
            cz,
            lod,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    }

    // 2. Smooth organic terrain via Surface Nets (grass, dirt, sand, bedrock)
    vert_count += append_organic_surface_nets(
        world,
        cx,
        None,
        cz,
        lod,
        terrain_smooth,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows,
        shadow_max_dist,
        out_verts,
    );

    vert_count
}

/// 3D Octree Leaf Brick Mesher: meshes one 32 x 32 x 32 (3.2m x 3.2m x 3.2m) 3D cubic brick `(cx, cy, cz)`
/// at its own independent 3D-distance LOD `0..5` (10cm -> 3.2m), skipping empty sky & solid underground bricks!
#[allow(clippy::too_many_arguments)]
pub fn mesh_brick_hybrid_into(
    world: &World,
    cx: i32,
    cy: i32,
    cz: i32,
    lod: u32,
    terrain_smooth: f32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    out_verts.clear();
    let x0 = cx * CHUNK_SIZE as i32;
    let y0 = cy * CHUNK_SIZE as i32;
    let z0 = cz * CHUNK_SIZE as i32;
    if y0 < 0 || y0 >= WORLD_Y as i32 || !world.in_bounds(x0, y0, z0) {
        return 0;
    }

    // Fast-path check: skip completely empty sky bricks & completely buried underground bricks
    let mut any_non_air = false;
    let mut any_air_or_water = false;
    for y in (y0 - 1).max(0)..(y0 + CHUNK_SIZE as i32 + 1).min(WORLD_Y as i32) {
        for z in (z0 - 1)..(z0 + CHUNK_SIZE as i32 + 1) {
            for x in (x0 - 1)..(x0 + CHUNK_SIZE as i32 + 1) {
                let m = world.get(x, y, z);
                if m == MAT_AIR || m == MAT_WATER {
                    any_air_or_water = true;
                }
                if m != MAT_AIR {
                    any_non_air = true;
                }
                if any_non_air && any_air_or_water {
                    break;
                }
            }
            if any_non_air && any_air_or_water {
                break;
            }
        }
        if any_non_air && any_air_or_water {
            break;
        }
    }
    if !any_non_air || !any_air_or_water {
        return 0;
    }

    let mut vert_count = 0usize;
    if lod == 0 && terrain_smooth >= 0.04 {
        vert_count += append_cubic_non_organic_lod0(
            world,
            cx,
            Some(cy),
            cz,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    } else if terrain_smooth < 0.04 && lod == 0 {
        vert_count += append_cubic_non_organic_lod0(
            world,
            cx,
            Some(cy),
            cz,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
        vert_count += append_organic_surface_nets(
            world,
            cx,
            Some(cy),
            cz,
            lod,
            0.0,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
        return vert_count;
    } else {
        vert_count += append_greedy_non_organic(
            world,
            cx,
            Some(cy),
            cz,
            lod,
            sun_x,
            sun_y,
            sun_z,
            bake_rt_shadows,
            shadow_max_dist,
            out_verts,
        );
    }

    vert_count += append_organic_surface_nets(
        world,
        cx,
        Some(cy),
        cz,
        lod,
        terrain_smooth,
        sun_x,
        sun_y,
        sun_z,
        bake_rt_shadows,
        shadow_max_dist,
        out_verts,
    );

    vert_count
}

#[allow(clippy::too_many_arguments)]
fn append_cubic_non_organic_lod0(
    world: &World,
    cx: i32,
    cy_opt: Option<i32>,
    cz: i32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    let x0 = cx * CHUNK_SIZE as i32;
    let z0 = cz * CHUNK_SIZE as i32;
    let x1 = x0 + CHUNK_SIZE as i32;
    let z1 = z0 + CHUNK_SIZE as i32;
    let (y0, y1) = match cy_opt {
        Some(cy) => (cy * CHUNK_SIZE as i32, ((cy + 1) * CHUNK_SIZE as i32).min(WORLD_Y as i32)),
        None => (0, WORLD_Y as i32),
    };
    let mut vert_count = 0usize;

    for y in y0..y1 {
        for z in z0..z1 {
            for x in x0..x1 {
                let mat = world.get(x, y, z);
                if mat == MAT_AIR || is_organic_terrain(mat) {
                    continue;
                }
                let is_water = mat == MAT_WATER;
                let props = MATERIALS[(mat & 15) as usize];
                let j1 = (hash_3i(x, y, z, world.seed) - 0.5) * 2.0 * props.jitter;
                let j2 = (hash_3i(x + 17, y - 9, z + 31, world.seed) - 0.5) * props.jitter * 0.7;
                let r = (props.r + j1).clamp(0.02, 1.0);
                let g = (props.g + j1 * 0.85 + j2).clamp(0.02, 1.0);
                let b = (props.b + j1 * 0.7 - j2 * 0.6).clamp(0.02, 1.0);

                for face in &FACES {
                    let nx = face.normal[0];
                    let ny = face.normal[1];
                    let nz = face.normal[2];
                    let neighbor = world.get(x + nx, y + ny, z + nz);

                    if is_water {
                        if ny != 1 || neighbor != MAT_AIR {
                            continue;
                        }
                    } else if is_opaque(neighbor) && !is_organic_terrain(neighbor) {
                        // Keep faces touching organic terrain so smooth slopes never leave a gap against foundations
                        continue;
                    }

                    let mut aos = [1.0f32; 4];
                    if !is_water && mat != MAT_LANTERN {
                        for ci in 0..4 {
                            let su = face.uv_signs[ci][0];
                            let sv = face.uv_signs[ci][1];
                            let bx = x + nx;
                            let by = y + ny;
                            let bz = z + nz;
                            let s1 = is_opaque(world.get(bx + face.u[0] * su, by + face.u[1] * su, bz + face.u[2] * su));
                            let s2 = is_opaque(world.get(bx + face.v[0] * sv, by + face.v[1] * sv, bz + face.v[2] * sv));
                            let cr = is_opaque(world.get(
                                bx + face.u[0] * su + face.v[0] * sv,
                                by + face.u[1] * su + face.v[1] * sv,
                                bz + face.u[2] * su + face.v[2] * sv,
                            ));
                            aos[ci] = vertex_ao(s1, s2, cr);
                        }
                    }

                    let mut rt_sun = 1.0f32;
                    if bake_rt_shadows {
                        let ndotl = nx as f32 * sun_x + ny as f32 * sun_y + nz as f32 * sun_z;
                        if ndotl <= 0.01 {
                            rt_sun = 0.0;
                        } else {
                            let (hit, _, _, _, _, _, _, _) = raycast_dda(
                                world,
                                (x as f32 + 0.5) * VOXEL_SCALE + nx as f32 * 0.28,
                                (y as f32 + 0.5) * VOXEL_SCALE + ny as f32 * 0.28,
                                (z as f32 + 0.5) * VOXEL_SCALE + nz as f32 * 0.28,
                                sun_x, sun_y, sun_z,
                                shadow_max_dist, true,
                            );
                            rt_sun = if hit { 0.0 } else { 1.0 };
                        }
                    }

                    let y_offset = if is_water { -0.09 } else { 0.0 };
                    let indices: [usize; 6] = if aos[0] + aos[2] > aos[1] + aos[3] {
                        [0, 1, 2, 0, 2, 3]
                    } else {
                        [1, 2, 3, 1, 3, 0]
                    };

                    for &ci in &indices {
                        let c = face.corners[ci];
                        out_verts.push((x as f32 + c[0]) * VOXEL_SCALE);
                        out_verts.push((y as f32 + c[1]) * VOXEL_SCALE + y_offset);
                        out_verts.push((z as f32 + c[2]) * VOXEL_SCALE);
                        out_verts.push(aos[ci]);
                        out_verts.push(nx as f32);
                        out_verts.push(ny as f32);
                        out_verts.push(nz as f32);
                        out_verts.push(mat as f32);
                        out_verts.push(r);
                        out_verts.push(g);
                        out_verts.push(b);
                        out_verts.push(rt_sun);
                        vert_count += 1;
                    }
                }
            }
        }
    }
    vert_count
}

#[allow(clippy::too_many_arguments)]
fn append_greedy_non_organic(
    world: &World,
    cx: i32,
    cy_opt: Option<i32>,
    cz: i32,
    lod: u32,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    let step: i32 = lod_step(lod);
    let step_f = step as f32 * VOXEL_SCALE;
    let dim_xz = (CHUNK_SIZE as i32) / step;
    let (gy0, dim_y) = match cy_opt {
        Some(cy) => ((cy * CHUNK_SIZE as i32).div_euclid(step), (CHUNK_SIZE as i32) / step),
        None => (0, (WORLD_Y as i32) / step),
    };
    let gx0 = (cx * CHUNK_SIZE as i32).div_euclid(step);
    let gz0 = (cz * CHUNK_SIZE as i32).div_euclid(step);

    let mut local = vec![MAT_AIR; (dim_xz * dim_y * dim_xz) as usize];
    for ly in 0..dim_y {
        for lz in 0..dim_xz {
            for lx in 0..dim_xz {
                local[(lx + lz * dim_xz + ly * dim_xz * dim_xz) as usize] =
                    sample_macro_voxel(world, gx0 + lx, gy0 + ly, gz0 + lz, step);
            }
        }
    }

    let get_cell = |lx: i32, ly: i32, lz: i32| -> u8 {
        if lx >= 0 && lx < dim_xz && ly >= 0 && ly < dim_y && lz >= 0 && lz < dim_xz {
            local[(lx + lz * dim_xz + ly * dim_xz * dim_xz) as usize]
        } else {
            sample_macro_voxel(world, gx0 + lx, gy0 + ly, gz0 + lz, step)
        }
    };

    let mut vert_count = 0usize;
    let mut mask = vec![0u8; (dim_xz * dim_y).max(dim_xz * dim_xz) as usize];
    let face_normals: [[i32; 3]; 6] = [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    ];

    for (face_idx, normal) in face_normals.iter().enumerate() {
        let nx = normal[0];
        let ny = normal[1];
        let nz = normal[2];
        let (slice_len, u_len, v_len) = match face_idx {
            0 | 1 => (dim_xz, dim_xz, dim_y),
            2 | 3 => (dim_y, dim_xz, dim_xz),
            _ => (dim_xz, dim_xz, dim_y),
        };

        for s in 0..slice_len {
            let slice_area = (u_len * v_len) as usize;
            for item in mask.iter_mut().take(slice_area) {
                *item = 0;
            }
            for v in 0..v_len {
                for u in 0..u_len {
                    let (lx, ly, lz) = match face_idx {
                        0 | 1 => (s, v, u),
                        2 | 3 => (u, s, v),
                        _ => (u, v, s),
                    };
                    let mat = get_cell(lx, ly, lz);
                    if mat == MAT_AIR || is_organic_terrain(mat) {
                        continue;
                    }
                    let neighbor = get_cell(lx + nx, ly + ny, lz + nz);
                    if mat == MAT_WATER {
                        if ny != 1 || neighbor != MAT_AIR {
                            continue;
                        }
                    } else if is_opaque(neighbor) && !is_organic_terrain(neighbor) {
                        continue;
                    }
                    mask[(u + v * u_len) as usize] = mat;
                }
            }

            for v in 0..v_len {
                let mut u = 0;
                while u < u_len {
                    let mat = mask[(u + v * u_len) as usize];
                    if mat == 0 {
                        u += 1;
                        continue;
                    }
                    let mut w = 1;
                    while u + w < u_len && mask[(u + w + v * u_len) as usize] == mat {
                        w += 1;
                    }
                    let mut h = 1;
                    'expand_h: while v + h < v_len {
                        for k in 0..w {
                            if mask[(u + k + (v + h) * u_len) as usize] != mat {
                                break 'expand_h;
                            }
                        }
                        h += 1;
                    }
                    for dv in 0..h {
                        for du in 0..w {
                            mask[(u + du + (v + dv) * u_len) as usize] = 0;
                        }
                    }

                    let wx0 = (gx0 * step) as f32 * VOXEL_SCALE;
                    let wy0 = (gy0 * step) as f32 * VOXEL_SCALE;
                    let wz0 = (gz0 * step) as f32 * VOXEL_SCALE;
                    let y_offset = if mat == MAT_WATER { -0.09 } else { 0.0 };
                    let corners: [[f32; 3]; 4] = match face_idx {
                        0 => {
                            let x = wx0 + (s + 1) as f32 * step_f;
                            let z_min = wz0 + u as f32 * step_f;
                            let z_max = wz0 + (u + w) as f32 * step_f;
                            let y_min = wy0 + v as f32 * step_f;
                            let y_max = wy0 + (v + h) as f32 * step_f;
                            [[x, y_min, z_max], [x, y_min, z_min], [x, y_max, z_min], [x, y_max, z_max]]
                        }
                        1 => {
                            let x = wx0 + s as f32 * step_f;
                            let z_min = wz0 + u as f32 * step_f;
                            let z_max = wz0 + (u + w) as f32 * step_f;
                            let y_min = wy0 + v as f32 * step_f;
                            let y_max = wy0 + (v + h) as f32 * step_f;
                            [[x, y_min, z_min], [x, y_min, z_max], [x, y_max, z_max], [x, y_max, z_min]]
                        }
                        2 => {
                            let y = wy0 + (s + 1) as f32 * step_f + y_offset;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let z_min = wz0 + v as f32 * step_f;
                            let z_max = wz0 + (v + h) as f32 * step_f;
                            [[x_min, y, z_max], [x_max, y, z_max], [x_max, y, z_min], [x_min, y, z_min]]
                        }
                        3 => {
                            let y = wy0 + s as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let z_min = wz0 + v as f32 * step_f;
                            let z_max = wz0 + (v + h) as f32 * step_f;
                            [[x_min, y, z_min], [x_max, y, z_min], [x_max, y, z_max], [x_min, y, z_max]]
                        }
                        4 => {
                            let z = wz0 + (s + 1) as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let y_min = wy0 + v as f32 * step_f;
                            let y_max = wy0 + (v + h) as f32 * step_f;
                            [[x_min, y_min, z], [x_max, y_min, z], [x_max, y_max, z], [x_min, y_max, z]]
                        }
                        _ => {
                            let z = wz0 + s as f32 * step_f;
                            let x_min = wx0 + u as f32 * step_f;
                            let x_max = wx0 + (u + w) as f32 * step_f;
                            let y_min = wy0 + v as f32 * step_f;
                            let y_max = wy0 + (v + h) as f32 * step_f;
                            [[x_max, y_min, z], [x_min, y_min, z], [x_min, y_max, z], [x_max, y_max, z]]
                        }
                    };

                    let props = MATERIALS[(mat & 15) as usize];
                    let cx_m = (corners[0][0] + corners[2][0]) * 0.5;
                    let cy_m = (corners[0][1] + corners[2][1]) * 0.5;
                    let cz_m = (corners[0][2] + corners[2][2]) * 0.5;
                    let j = (hash_3i(cx_m as i32, cy_m as i32, cz_m as i32, world.seed) - 0.5) * props.jitter * 0.85;
                    let r = (props.r + j).clamp(0.02, 1.0);
                    let g = (props.g + j * 0.85).clamp(0.02, 1.0);
                    let b = (props.b + j * 0.7).clamp(0.02, 1.0);
                    let ao = if mat == MAT_WATER || mat == MAT_LANTERN { 1.0 } else if ny > 0 { 0.96 } else if ny < 0 { 0.72 } else { 0.88 };

                    let mut rt_sun = 1.0f32;
                    if bake_rt_shadows {
                        let ndotl = nx as f32 * sun_x + ny as f32 * sun_y + nz as f32 * sun_z;
                        if ndotl <= 0.01 {
                            rt_sun = 0.0;
                        } else {
                            let (hit, _, _, _, _, _, _, _) = raycast_dda(
                                world,
                                cx_m + nx as f32 * 0.55,
                                cy_m + ny as f32 * 0.55,
                                cz_m + nz as f32 * 0.55,
                                sun_x, sun_y, sun_z,
                                shadow_max_dist, true,
                            );
                            rt_sun = if hit { 0.0 } else { 1.0 };
                        }
                    }

                    vert_count += push_greedy_quad(out_verts, corners, nx as f32, ny as f32, nz as f32, mat, r, g, b, ao, rt_sun);
                    u += w;
                }
            }
        }
    }
    vert_count
}

#[inline]
fn far_hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846ca68b);
    x ^= x >> 16;
    x
}

#[allow(clippy::too_many_arguments)]
fn push_far_box(
    out_verts: &mut Vec<f32>,
    x0: f32, y0: f32, z0: f32,
    x1: f32, y1: f32, z1: f32,
    mat: u8,
    seed: u32,
) -> usize {
    if y1 <= y0 || x1 <= x0 || z1 <= z0 {
        return 0;
    }
    let props = MATERIALS[(mat & 15) as usize];
    let j = (hash_3i(x0 as i32, y1 as i32, z0 as i32, seed) - 0.5) * props.jitter * 0.7;
    let r = (props.r + j).clamp(0.02, 1.0);
    let g = (props.g + j * 0.85).clamp(0.02, 1.0);
    let b = (props.b + j * 0.7).clamp(0.02, 1.0);

    // Tag far-horizon clipmap vertices with bit 7 (mat | 128) so shaders discard them inside the active 10cm portal!
    let far_mat = mat | 128;
    let mut vc = 0usize;
    // +Y top
    vc += push_greedy_quad(
        out_verts,
        [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]],
        0.0, 1.0, 0.0, far_mat, r, g, b, 0.96, 1.0,
    );
    // +X
    vc += push_greedy_quad(
        out_verts,
        [[x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1]],
        1.0, 0.0, 0.0, far_mat, r, g, b, 0.88, 1.0,
    );
    // -X
    vc += push_greedy_quad(
        out_verts,
        [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
        -1.0, 0.0, 0.0, far_mat, r, g, b, 0.86, 1.0,
    );
    // +Z
    vc += push_greedy_quad(
        out_verts,
        [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
        0.0, 0.0, 1.0, far_mat, r, g, b, 0.88, 1.0,
    );
    // -Z
    vc += push_greedy_quad(
        out_verts,
        [[x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0]],
        0.0, 0.0, -1.0, far_mat, r, g, b, 0.86, 1.0,
    );
    vc
}

/// Emits a smooth-shaded continuous heightfield mesh for a non-urban tile `[wx0..wx0+size_m, wz0..wz0+size_m]`
/// with smooth gradient normals so terrain transitions seamlessly from Surface Nets out to 640m!
#[allow(clippy::too_many_arguments)]
fn push_smooth_far_terrain(
    world: &World,
    out_verts: &mut Vec<f32>,
    wx0: f32,
    wz0: f32,
    size_m: f32,
    cells: usize,
    district: DistrictKind,
) -> usize {
    let step_m = size_m / (cells as f32);
    let n = cells + 1;
    let mut h_grid = vec![0.0f32; n * n];
    let mut m_grid = vec![MAT_GRASS; n * n];

    for iz in 0..n {
        let wz = wz0 + iz as f32 * step_m;
        let gz = (wz * 10.0).round() as i32;
        for ix in 0..n {
            let wx = wx0 + ix as f32 * step_m;
            let gx = (wx * 10.0).round() as i32;
            let hi = world.terrain_height_at(gx, gz);
            h_grid[ix + iz * n] = (hi as f32) * VOXEL_SCALE;
            m_grid[ix + iz * n] = if hi <= WATER_LEVEL_Y + 6 {
                MAT_SAND
            } else if district == DistrictKind::Highlands && hi >= 120 {
                if hi >= 165 { MAT_SLATE } else { MAT_LIMESTONE }
            } else if district == DistrictKind::Farmland {
                if ((ix + iz) & 1) == 0 { MAT_DIRT } else { MAT_GRASS }
            } else if hi >= 150 {
                MAT_LIMESTONE
            } else {
                MAT_GRASS
            };
        }
    }

    let water_m = (WATER_LEVEL_Y as f32) * VOXEL_SCALE;
    let mut vc = 0usize;

    let sample_h = |ix: i32, iz: i32| -> f32 {
        let cx = ix.clamp(0, (n - 1) as i32) as usize;
        let cz = iz.clamp(0, (n - 1) as i32) as usize;
        h_grid[cx + cz * n]
    };

    let push_v = |out: &mut Vec<f32>, x: f32, y: f32, z: f32, nx: f32, ny: f32, nz: f32, mat: u8, r: f32, g: f32, b: f32| {
        out.push(x);
        out.push(y);
        out.push(z);
        out.push(0.96);
        out.push(nx);
        out.push(ny);
        out.push(nz);
        out.push((mat | 128) as f32);
        out.push(r);
        out.push(g);
        out.push(b);
        out.push(1.0);
    };

    let normal_at = |ix: i32, iz: i32| -> [f32; 3] {
        let dhdx = (sample_h(ix + 1, iz) - sample_h(ix - 1, iz)) / (2.0 * step_m);
        let dhdz = (sample_h(ix, iz + 1) - sample_h(ix, iz - 1)) / (2.0 * step_m);
        let nx = -dhdx;
        let ny = 1.0f32;
        let nz = -dhdz;
        let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
        [nx * inv, ny * inv, nz * inv]
    };

    for iz in 0..cells {
        for ix in 0..cells {
            let x0 = wx0 + ix as f32 * step_m;
            let x1 = x0 + step_m;
            let z0 = wz0 + iz as f32 * step_m;
            let z1 = z0 + step_m;

            let h00 = h_grid[ix + iz * n];
            let h10 = h_grid[(ix + 1) + iz * n];
            let h11 = h_grid[(ix + 1) + (iz + 1) * n];
            let h01 = h_grid[ix + (iz + 1) * n];

            let n00 = normal_at(ix as i32, iz as i32);
            let n10 = normal_at(ix as i32 + 1, iz as i32);
            let n11 = normal_at(ix as i32 + 1, iz as i32 + 1);
            let n01 = normal_at(ix as i32, iz as i32 + 1);

            let mat = m_grid[ix + iz * n];
            let props = MATERIALS[(mat & 15) as usize];
            let j = (hash_3i(x0 as i32, h00 as i32, z0 as i32, world.seed) - 0.5) * props.jitter * 0.65;
            let r = (props.r + j).clamp(0.02, 1.0);
            let g = (props.g + j * 0.85).clamp(0.02, 1.0);
            let b = (props.b + j * 0.7).clamp(0.02, 1.0);

            // CCW upward-facing quad: (x0,z1) -> (x1,z1) -> (x1,z0) and (x0,z1) -> (x1,z0) -> (x0,z0)
            push_v(out_verts, x0, h01, z1, n01[0], n01[1], n01[2], mat, r, g, b);
            push_v(out_verts, x1, h11, z1, n11[0], n11[1], n11[2], mat, r, g, b);
            push_v(out_verts, x1, h10, z0, n10[0], n10[1], n10[2], mat, r, g, b);

            push_v(out_verts, x0, h01, z1, n01[0], n01[1], n01[2], mat, r, g, b);
            push_v(out_verts, x1, h10, z0, n10[0], n10[1], n10[2], mat, r, g, b);
            push_v(out_verts, x0, h00, z0, n00[0], n00[1], n00[2], mat, r, g, b);
            vc += 6;

            // Water surface if any corner dips below river level
            if h00 < water_m || h10 < water_m || h11 < water_m || h01 < water_m {
                let wp = MATERIALS[MAT_WATER as usize];
                vc += push_greedy_quad(
                    out_verts,
                    [[x0, water_m, z1], [x1, water_m, z1], [x1, water_m, z0], [x0, water_m, z0]],
                    0.0, 1.0, 0.0, MAT_WATER | 128, wp.r, wp.g, wp.b, 1.0, 1.0,
                );
            }
        }
    }

    vc
}

/// Emits a realistic multi-tier rounded oak crown or tapered pine spire (no giant single square cubes!).
#[allow(clippy::too_many_arguments)]
fn push_far_tree(
    out_verts: &mut Vec<f32>,
    cx: f32,
    gy: f32,
    cz: f32,
    is_pine: bool,
    detail_tier: u32,
    seed: u32,
) -> usize {
    let mut vc = 0usize;
    if is_pine {
        if detail_tier <= 1 {
            vc += push_far_box(out_verts, cx - 0.18, gy, cz - 0.18, cx + 0.18, gy + 2.4, cz + 0.18, MAT_TIMBER, seed);
            vc += push_far_box(out_verts, cx - 1.7, gy + 1.8, cz - 1.7, cx + 1.7, gy + 3.8, cz + 1.7, MAT_FOLIAGE_PINE, seed);
            vc += push_far_box(out_verts, cx - 1.25, gy + 3.8, cz - 1.25, cx + 1.25, gy + 5.8, cz + 1.25, MAT_FOLIAGE_PINE, seed ^ 3);
            vc += push_far_box(out_verts, cx - 0.75, gy + 5.8, cz - 0.75, cx + 0.75, gy + 7.5, cz + 0.75, MAT_FOLIAGE_PINE, seed ^ 7);
            if detail_tier == 0 {
                vc += push_far_box(out_verts, cx - 0.35, gy + 7.5, cz - 0.35, cx + 0.35, gy + 8.7, cz + 0.35, MAT_FOLIAGE_PINE, seed ^ 11);
            }
        } else {
            vc += push_far_box(out_verts, cx - 1.6, gy + 1.6, cz - 1.6, cx + 1.6, gy + 4.8, cz + 1.6, MAT_FOLIAGE_PINE, seed);
            vc += push_far_box(out_verts, cx - 0.85, gy + 4.8, cz - 0.85, cx + 0.85, gy + 8.2, cz + 0.85, MAT_FOLIAGE_PINE, seed ^ 5);
        }
    } else if detail_tier <= 1 {
        // Multi-tier rounded oak crown (trunk + lower wide + mid widest + rounded top)
        vc += push_far_box(out_verts, cx - 0.22, gy, cz - 0.22, cx + 0.22, gy + 3.4, cz + 0.22, MAT_TIMBER, seed);
        vc += push_far_box(out_verts, cx - 1.8, gy + 2.8, cz - 1.8, cx + 1.8, gy + 4.1, cz + 1.8, MAT_FOLIAGE_OAK, seed);
        vc += push_far_box(out_verts, cx - 2.2, gy + 4.1, cz - 2.2, cx + 2.2, gy + 5.8, cz + 2.2, MAT_FOLIAGE_OAK, seed ^ 3);
        vc += push_far_box(out_verts, cx - 1.4, gy + 5.8, cz - 1.4, cx + 1.4, gy + 6.9, cz + 1.4, MAT_FOLIAGE_OAK, seed ^ 7);
    } else {
        vc += push_far_box(out_verts, cx - 2.0, gy + 2.4, cz - 2.0, cx + 2.0, gy + 5.4, cz + 2.0, MAT_FOLIAGE_OAK, seed);
        vc += push_far_box(out_verts, cx - 1.2, gy + 5.4, cz - 1.2, cx + 1.2, gy + 6.7, cz + 1.2, MAT_FOLIAGE_OAK, seed ^ 5);
    }
    vc
}

/// Appends one 32m x 32m procedural block at `detail_tier` (0 = Full Architectural Detail w/ windows, cars,
/// dashed roads, rounded trees & 2m smooth terrain; 1 = Mid-Far w/ window bands, rounded trees & 4m smooth terrain;
/// 2 = Ultra-Far massing w/ 8m smooth terrain).
fn append_far_block_at_tier(world: &World, bx: i32, bz: i32, detail_tier: u32, out_verts: &mut Vec<f32>) -> usize {
    let district = World::classify_block(bx, bz, world.seed);
    let bseed = far_hash_u32(
        (bx as u32).wrapping_mul(73856093)
            ^ (bz as u32).wrapping_mul(19349663)
            ^ world.seed.wrapping_mul(83492791),
    );
    let wx0 = (bx * 32) as f32;
    let wz0 = (bz * 32) as f32;
    let mut vc = 0usize;

    if is_urban_district(district) {
        let gy = ((CITY_GRADE_Y + 2) as f32) * VOXEL_SCALE; // 8.2m sidewalk
        let road_y = (CITY_GRADE_Y as f32) * VOXEL_SCALE; // 8.0m road
        let base_skirt = 4.0f32;
        vc += push_far_box(out_verts, wx0, base_skirt, wz0, wx0 + 4.0, road_y, wz0 + 32.0, MAT_SLATE, world.seed);
        vc += push_far_box(out_verts, wx0 + 4.0, base_skirt, wz0, wx0 + 32.0, road_y, wz0 + 4.0, MAT_SLATE, world.seed);
        let pad_mat = match district {
            DistrictKind::Park | DistrictKind::Suburbs | DistrictKind::Residential => MAT_GRASS,
            _ => MAT_LIMESTONE,
        };
        if detail_tier == 0 {
            // Dashed yellow road centerlines & white crosswalk accents
            for d in 0..4 {
                let s = 7.5 + d as f32 * 5.8;
                vc += push_far_box(out_verts, wx0 + 1.85, road_y, wz0 + s, wx0 + 2.15, road_y + 0.04, wz0 + s + 2.6, MAT_FLOWER, bseed);
                vc += push_far_box(out_verts, wx0 + s, road_y, wz0 + 1.85, wx0 + s + 2.6, road_y + 0.04, wz0 + 2.15, MAT_FLOWER, bseed);
            }
            // Crisp limestone sidewalk ring + interior pad + parked cars + streetlamps!
            vc += push_far_box(out_verts, wx0 + 4.0, base_skirt, wz0 + 4.0, wx0 + 32.0, gy, wz0 + 5.5, MAT_LIMESTONE, world.seed);
            vc += push_far_box(out_verts, wx0 + 4.0, base_skirt, wz0 + 30.5, wx0 + 32.0, gy, wz0 + 32.0, MAT_LIMESTONE, world.seed);
            vc += push_far_box(out_verts, wx0 + 4.0, base_skirt, wz0 + 5.5, wx0 + 5.5, gy, wz0 + 30.5, MAT_LIMESTONE, world.seed);
            vc += push_far_box(out_verts, wx0 + 30.5, base_skirt, wz0 + 5.5, wx0 + 32.0, gy, wz0 + 30.5, MAT_LIMESTONE, world.seed);
            vc += push_far_box(out_verts, wx0 + 5.5, base_skirt, wz0 + 5.5, wx0 + 30.5, gy, wz0 + 30.5, pad_mat, world.seed);
            for &(lx, lz) in &[(4.4f32, 4.4f32), (31.0, 4.4), (4.4, 31.0), (31.0, 31.0)] {
                vc += push_far_box(out_verts, wx0 + lx, gy, wz0 + lz, wx0 + lx + 0.25, gy + 4.2, wz0 + lz + 0.25, MAT_SLATE, bseed);
                vc += push_far_box(out_verts, wx0 + lx - 0.1, gy + 4.2, wz0 + lz - 0.1, wx0 + lx + 0.35, gy + 4.6, wz0 + lz + 0.35, MAT_LANTERN, bseed);
            }
            let car_palette = [MAT_TERRACOTTA, MAT_COPPER, MAT_PLASTER, MAT_FLOWER, MAT_SLATE];
            if (bseed & 3) != 0 {
                let cz = 8.5 + ((bseed >> 2) % 140) as f32 * 0.1;
                let lx = if (bseed & 4) == 0 { 0.4 } else { 2.2 };
                let col = car_palette[((bseed >> 5) as usize) % car_palette.len()];
                vc += push_far_box(out_verts, wx0 + lx, road_y, wz0 + cz, wx0 + lx + 1.6, road_y + 0.9, wz0 + cz + 3.6, col, bseed);
                vc += push_far_box(out_verts, wx0 + lx + 0.2, road_y + 0.9, wz0 + cz + 0.8, wx0 + lx + 1.4, road_y + 1.45, wz0 + cz + 2.8, MAT_COPPER, bseed);
            }
        } else {
            vc += push_far_box(out_verts, wx0 + 4.0, base_skirt, wz0 + 4.0, wx0 + 32.0, gy, wz0 + 32.0, pad_mat, world.seed);
        }

        match district {
            DistrictKind::Downtown => {
                let h1 = (135 + (bseed % 50) as i32) as f32 * VOXEL_SCALE;
                let h2 = (95 + ((bseed >> 4) % 48) as i32) as f32 * VOXEL_SCALE;
                let wall1 = match (bseed >> 7) % 3 { 0 => MAT_SLATE, 1 => MAT_LIMESTONE, _ => MAT_PLASTER };
                let wall2 = match (bseed >> 9) % 3 { 0 => MAT_SLATE, 1 => MAT_LIMESTONE, _ => MAT_PLASTER };

                if detail_tier <= 1 {
                    let band_h = if detail_tier == 0 { 3.0f32 } else { 4.8f32 };
                    for &(x0, z0, x1, z1, h, wall, s) in &[
                        (8.0f32, 8.0f32, 16.0f32, 16.0f32, h1, wall1, bseed),
                        (19.0, 18.5, 28.5, 28.0, h2, wall2, bseed ^ 3),
                    ] {
                        let stories = (h / band_h).floor().max(1.0) as i32;
                        for st in 0..stories {
                            let sy0 = gy + st as f32 * band_h;
                            let sy1 = (sy0 + band_h).min(gy + h);
                            let mid0 = sy0 + band_h * 0.28;
                            let mid1 = (sy0 + band_h * 0.78).min(sy1);
                            vc += push_far_box(out_verts, wx0 + x0, sy0, wz0 + z0, wx0 + x1, mid0, wz0 + z1, wall, s);
                            vc += push_far_box(out_verts, wx0 + x0 + 0.1, mid0, wz0 + z0 + 0.1, wx0 + x1 - 0.1, mid1, wz0 + z1 - 0.1, MAT_COPPER, s);
                            vc += push_far_box(out_verts, wx0 + x0, mid1, wz0 + z0, wx0 + x1, sy1, wz0 + z1, wall, s);
                        }
                        vc += push_far_box(out_verts, wx0 + x0, gy + h, wz0 + z0, wx0 + x1, gy + h + 0.4, wz0 + z1, MAT_SLATE, s);
                        vc += push_far_box(out_verts, wx0 + x0 + 1.8, gy + h + 0.4, wz0 + z0 + 1.8, wx0 + x1 - 1.8, gy + h + 1.7, wz0 + z1 - 1.8, wall, s);
                        if detail_tier == 0 {
                            let mx = (x0 + x1) * 0.5;
                            let mz = (z0 + z1) * 0.5;
                            vc += push_far_box(out_verts, wx0 + mx - 0.15, gy + h + 1.7, wz0 + mz - 0.15, wx0 + mx + 0.15, gy + h + 3.2, wz0 + mz + 0.15, MAT_SLATE, s);
                        }
                    }
                    if detail_tier == 0 {
                        vc += push_far_tree(out_verts, wx0 + 23.5, gy, wz0 + 11.5, false, detail_tier, bseed ^ 11);
                    }
                } else {
                    vc += push_far_box(out_verts, wx0 + 8.0, gy, wz0 + 8.0, wx0 + 16.0, gy + h1, wz0 + 16.0, wall1, bseed);
                    vc += push_far_box(out_verts, wx0 + 8.0, gy + h1, wz0 + 8.0, wx0 + 16.0, gy + h1 + 0.5, wz0 + 16.0, MAT_SLATE, bseed);
                    vc += push_far_box(out_verts, wx0 + 19.0, gy, wz0 + 18.5, wx0 + 28.5, gy + h2, wz0 + 28.0, wall2, bseed ^ 3);
                }
            }
            DistrictKind::Commercial => {
                let h1 = (72 + (bseed % 40) as i32) as f32 * VOXEL_SCALE;
                let h2 = (64 + ((bseed >> 4) % 36) as i32) as f32 * VOXEL_SCALE;
                let h3 = (82 + ((bseed >> 8) % 44) as i32) as f32 * VOXEL_SCALE;
                for &(x0, z0, x1, z1, h, wall, s) in &[
                    (6.5f32, 6.5f32, 16.5f32, 15.0f32, h1, MAT_TERRACOTTA, bseed),
                    (18.5, 6.5, 29.0, 15.0, h2, MAT_PLASTER, bseed ^ 5),
                    (6.5, 17.5, 29.0, 28.0, h3, MAT_LIMESTONE, bseed ^ 9),
                ] {
                    if detail_tier <= 1 {
                        // Storefront & upper-story glass window bands + dark roof cornice!
                        let floors = (h / 3.0).floor().max(1.0) as i32;
                        for fl in 0..floors {
                            let fy0 = gy + fl as f32 * 3.0;
                            let fy1 = (fy0 + 3.0).min(gy + h);
                            vc += push_far_box(out_verts, wx0 + x0, fy0, wz0 + z0, wx0 + x1, fy0 + 0.9, wz0 + z1, wall, s);
                            vc += push_far_box(out_verts, wx0 + x0 + 0.08, fy0 + 0.9, wz0 + z0 + 0.08, wx0 + x1 - 0.08, (fy0 + 2.2).min(fy1), wz0 + z1 - 0.08, MAT_COPPER, s);
                            vc += push_far_box(out_verts, wx0 + x0, (fy0 + 2.2).min(fy1), wz0 + z0, wx0 + x1, fy1, wz0 + z1, wall, s);
                        }
                        vc += push_far_box(out_verts, wx0 + x0 - 0.1, gy + h, wz0 + z0 - 0.1, wx0 + x1 + 0.1, gy + h + 0.4, wz0 + z1 + 0.1, MAT_SLATE, s);
                    } else {
                        vc += push_far_box(out_verts, wx0 + x0, gy, wz0 + z0, wx0 + x1, gy + h, wz0 + z1, wall, s);
                        vc += push_far_box(out_verts, wx0 + x0, gy + h, wz0 + z0, wx0 + x1, gy + h + 0.4, wz0 + z1, MAT_SLATE, s);
                    }
                }
                if detail_tier == 0 {
                    vc += push_far_box(out_verts, wx0 + 6.8, gy + 2.4, wz0 + 5.9, wx0 + 16.2, gy + 2.7, wz0 + 6.5, MAT_COPPER, bseed);
                    vc += push_far_box(out_verts, wx0 + 18.8, gy + 2.4, wz0 + 5.9, wx0 + 28.6, gy + 2.7, wz0 + 6.5, MAT_TERRACOTTA, bseed);
                }
            }
            DistrictKind::Residential => {
                for &(lx, lz, i) in &[(6.8f32, 6.8f32, 0u32), (19.0, 6.8, 1), (6.8, 19.0, 2), (19.0, 19.0, 3)] {
                    let wall = if (bseed + i) & 1 == 0 { MAT_PLASTER } else { MAT_TERRACOTTA };
                    let roof = if (bseed + i) % 3 == 0 { MAT_SLATE } else { MAT_TERRACOTTA };
                    let win = if (bseed + i) & 2 == 0 { MAT_COPPER } else { MAT_LANTERN };
                    if detail_tier <= 1 {
                        // Lower wall + window band + upper wall + 3-step pitched roof!
                        vc += push_far_box(out_verts, wx0 + lx, gy, wz0 + lz, wx0 + lx + 8.4, gy + 1.3, wz0 + lz + 8.0, wall, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx + 0.06, gy + 1.3, wz0 + lz + 0.06, wx0 + lx + 8.34, gy + 2.5, wz0 + lz + 7.94, win, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx, gy + 2.5, wz0 + lz, wx0 + lx + 8.4, gy + 4.5, wz0 + lz + 8.0, wall, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx - 0.2, gy + 4.5, wz0 + lz - 0.2, wx0 + lx + 8.6, gy + 5.3, wz0 + lz + 8.2, roof, bseed + i + 7);
                        vc += push_far_box(out_verts, wx0 + lx + 1.0, gy + 5.3, wz0 + lz + 0.6, wx0 + lx + 7.4, gy + 6.1, wz0 + lz + 7.4, roof, bseed + i + 11);
                        vc += push_far_box(out_verts, wx0 + lx + 2.2, gy + 6.1, wz0 + lz + 1.4, wx0 + lx + 6.2, gy + 6.8, wz0 + lz + 6.6, roof, bseed + i + 13);
                    } else {
                        vc += push_far_box(out_verts, wx0 + lx, gy, wz0 + lz, wx0 + lx + 8.4, gy + 4.5, wz0 + lz + 8.0, wall, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx + 0.6, gy + 4.5, wz0 + lz + 0.6, wx0 + lx + 7.8, gy + 6.4, wz0 + lz + 7.4, roof, bseed + i + 7);
                    }
                }
            }
            DistrictKind::Suburbs => {
                for &(lx, lz, i) in &[(7.2f32, 7.2f32, 0u32), (18.5, 18.5, 1)] {
                    if detail_tier <= 1 {
                        vc += push_far_box(out_verts, wx0 + lx, gy, wz0 + lz, wx0 + lx + 8.4, gy + 1.3, wz0 + lz + 8.0, MAT_PLASTER, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx + 0.06, gy + 1.3, wz0 + lz + 0.06, wx0 + lx + 8.34, gy + 2.5, wz0 + lz + 7.94, MAT_COPPER, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx, gy + 2.5, wz0 + lz, wx0 + lx + 8.4, gy + 4.5, wz0 + lz + 8.0, MAT_PLASTER, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx - 0.2, gy + 4.5, wz0 + lz - 0.2, wx0 + lx + 8.6, gy + 5.5, wz0 + lz + 8.2, MAT_TERRACOTTA, bseed + i + 3);
                        vc += push_far_box(out_verts, wx0 + lx + 1.2, gy + 5.5, wz0 + lz + 0.8, wx0 + lx + 7.2, gy + 6.6, wz0 + lz + 7.2, MAT_TERRACOTTA, bseed + i + 7);
                    } else {
                        vc += push_far_box(out_verts, wx0 + lx, gy, wz0 + lz, wx0 + lx + 8.4, gy + 4.5, wz0 + lz + 8.0, MAT_PLASTER, bseed + i);
                        vc += push_far_box(out_verts, wx0 + lx + 0.8, gy + 4.5, wz0 + lz + 0.8, wx0 + lx + 7.6, gy + 6.5, wz0 + lz + 7.2, MAT_TERRACOTTA, bseed + i + 3);
                    }
                }
                vc += push_far_tree(out_verts, wx0 + 23.5, gy, wz0 + 11.5, false, detail_tier, bseed);
                vc += push_far_tree(out_verts, wx0 + 11.5, gy, wz0 + 23.5, false, detail_tier, bseed ^ 11);
            }
            DistrictKind::Industrial => {
                let wh = (68 + (bseed % 26) as i32) as f32 * VOXEL_SCALE;
                if detail_tier <= 1 {
                    vc += push_far_box(out_verts, wx0 + 6.5, gy, wz0 + 6.5, wx0 + 20.5, gy + 1.8, wz0 + 17.5, MAT_SLATE, bseed);
                    vc += push_far_box(out_verts, wx0 + 6.5, gy + 1.8, wz0 + 6.5, wx0 + 20.5, gy + wh - 1.6, wz0 + 17.5, MAT_LIMESTONE, bseed);
                    vc += push_far_box(out_verts, wx0 + 6.55, gy + wh - 1.6, wz0 + 6.55, wx0 + 20.45, gy + wh - 0.6, wz0 + 17.45, MAT_COPPER, bseed);
                    vc += push_far_box(out_verts, wx0 + 6.5, gy + wh - 0.6, wz0 + 6.5, wx0 + 20.5, gy + wh + 0.6, wz0 + 17.5, MAT_SLATE, bseed);
                } else {
                    vc += push_far_box(out_verts, wx0 + 6.5, gy, wz0 + 6.5, wx0 + 20.5, gy + wh, wz0 + 17.5, MAT_LIMESTONE, bseed);
                    vc += push_far_box(out_verts, wx0 + 6.5, gy + wh, wz0 + 6.5, wx0 + 20.5, gy + wh + 0.8, wz0 + 17.5, MAT_SLATE, bseed);
                }
                vc += push_far_box(out_verts, wx0 + 22.5, gy, wz0 + 8.5, wx0 + 27.5, gy + 10.0, wz0 + 13.5, MAT_PLASTER, bseed);
                vc += push_far_box(out_verts, wx0 + 24.0, gy, wz0 + 24.0, wx0 + 25.4, gy + 15.2, wz0 + 25.4, MAT_SLATE, bseed);
                if detail_tier < 2 {
                    vc += push_far_box(out_verts, wx0 + 7.0, gy, wz0 + 21.0, wx0 + 9.8, gy + 2.5, wz0 + 27.0, MAT_TERRACOTTA, bseed);
                    vc += push_far_box(out_verts, wx0 + 11.8, gy, wz0 + 21.0, wx0 + 14.6, gy + 2.5, wz0 + 27.0, MAT_COPPER, bseed);
                }
            }
            DistrictKind::Park => {
                vc += push_far_box(out_verts, wx0 + 16.2, gy, wz0 + 16.2, wx0 + 19.8, gy + 0.8, wz0 + 19.8, MAT_WATER, bseed);
                for &(tx, tz, is_pine, s) in &[
                    (11.0f32, 11.0f32, false, 1u32),
                    (25.0, 11.0, true, 2),
                    (11.0, 25.0, true, 3),
                    (25.0, 25.0, false, 4),
                ] {
                    vc += push_far_tree(out_verts, wx0 + tx, gy, wz0 + tz, is_pine, detail_tier, bseed ^ s);
                }
            }
            _ => {}
        }
        return vc;
    }

    // Wilderness / Rural biomes: SMOOTH continuous sloped heightfield matching Surface Nets!
    let cells = match detail_tier {
        0 => 16, // 2m smooth sloped terrain
        1 => 8,  // 4m smooth sloped terrain
        _ => 4,  // 8m smooth sloped terrain
    };
    vc += push_smooth_far_terrain(world, out_verts, wx0, wz0, 32.0, cells, district);

    let ox_v = bx * BLOCK_V;
    let oz_v = bz * BLOCK_V;
    let tree_count = match (district, detail_tier) {
        (DistrictKind::Woods, 0) => 11u32,
        (DistrictKind::Woods, 1) => 7,
        (DistrictKind::Woods, _) => 4,
        (DistrictKind::Highlands, 0) => 7,
        (DistrictKind::Highlands, _) => 3,
        (DistrictKind::Farmland, _) => 2,
        (_, 0) => 5,
        _ => 2,
    };

    if district == DistrictKind::Farmland && (bseed & 1) == 0 {
        let by = world.terrain_height_at(ox_v + 115, oz_v + 120);
        if by > WATER_LEVEL_Y + 8 {
            let ym = (by as f32) * VOXEL_SCALE;
            vc += push_far_box(out_verts, wx0 + 8.0, ym, wz0 + 8.0, wx0 + 15.0, ym + 4.8, wz0 + 16.0, MAT_TERRACOTTA, bseed);
            vc += push_far_box(out_verts, wx0 + 7.8, ym + 4.8, wz0 + 7.8, wx0 + 15.2, ym + 5.8, wz0 + 16.2, MAT_TIMBER, bseed);
        }
    }

    for i in 0..tree_count {
        let lx = 3.0 + ((far_hash_u32(bseed.wrapping_add(i * 43)) % 24) as f32);
        let lz = 3.0 + ((far_hash_u32(bseed.wrapping_add(i * 89 + 7)) % 24) as f32);
        let ty = world.terrain_height_at(ox_v + (lx * 10.0) as i32, oz_v + (lz * 10.0) as i32);
        if ty > WATER_LEVEL_Y + 5 && ty < 190 {
            let ym = (ty as f32) * VOXEL_SCALE;
            let is_pine = district == DistrictKind::Highlands || (district == DistrictKind::Woods && i % 3 != 0);
            vc += push_far_tree(out_verts, wx0 + lx, ym, wz0 + lz, is_pine, detail_tier, bseed + i);
        }
    }

    vc
}

/// Multi-tier Far-Horizon LOD mesher:
/// - tier 0: 32m x 32m Mid-High detail (2m smooth terrain, window bands, sidewalks, cars, streetlamps)
/// - tier 1: 32m x 32m Far detail (4m smooth terrain, clean architectural massing)
/// - tier 2: 64m x 64m Ultra-Far super-block (merges 2x2 blocks -> enables 640m panoramic view distance!)
pub fn mesh_far_block_lod_into(world: &World, bx: i32, bz: i32, tier: u32, out_verts: &mut Vec<f32>) -> usize {
    out_verts.clear();
    if tier >= 2 {
        let mut total = 0usize;
        for dz in 0..2 {
            for dx in 0..2 {
                total += append_far_block_at_tier(world, bx * 2 + dx, bz * 2 + dz, 2, out_verts);
            }
        }
        return total;
    }
    append_far_block_at_tier(world, bx, bz, tier, out_verts)
}

pub fn mesh_far_block_into(world: &World, bx: i32, bz: i32, out_verts: &mut Vec<f32>) -> usize {
    mesh_far_block_lod_into(world, bx, bz, 1, out_verts)
}
