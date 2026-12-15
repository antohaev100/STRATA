// Face-culled vertex-color voxel mesher with per-vertex AO and optional CPU DDA ray-traced sun/GI lighting.
// ZERO textures: outputs 12 floats (48 bytes) per vertex:
// [px, py, pz, ao, nx, ny, nz, mat_id, r, g, b, rt_sun_vis]

use crate::world::{
    hash_3i, is_opaque, raycast_dda, World, CHUNK_SIZE, MATERIALS, MAT_AIR, MAT_LANTERN, MAT_WATER,
    WORLD_Y,
};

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
    cx: usize,
    cz: usize,
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    bake_rt_shadows: bool,
    shadow_max_dist: f32,
    out_verts: &mut Vec<f32>,
) -> usize {
    out_verts.clear();

    let x0 = (cx * CHUNK_SIZE) as i32;
    let z0 = (cz * CHUNK_SIZE) as i32;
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
                            let ox = x as f32 + 0.5 + nx as f32 * 0.52;
                            let oy = y as f32 + 0.5 + ny as f32 * 0.52;
                            let oz = z as f32 + 0.5 + nz as f32 * 0.52;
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
                    let y_offset = if is_water { -0.14 } else { 0.0 };

                    // Flip quad diagonal when AO anisotropy warrants smoother interpolation
                    let indices: [usize; 6] = if aos[0] + aos[2] > aos[1] + aos[3] {
                        [0, 1, 2, 0, 2, 3]
                    } else {
                        [1, 2, 3, 1, 3, 0]
                    };

                    for &ci in &indices {
                        let c = face.corners[ci];
                        out_verts.push(x as f32 + c[0]);
                        out_verts.push(y as f32 + c[1] + y_offset);
                        out_verts.push(z as f32 + c[2]);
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
