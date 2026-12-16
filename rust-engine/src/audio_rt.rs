// Real 3D DDA Ray-Traced Acoustic Solver in Rust/WASM.
// Traces acoustic rays through the live destructible voxel world, computing:
// - Direct path occlusion & low-pass cutoff (knocking a hole in a wall opens the sound!)
// - Early reflection stereo delay taps (wall bounce distance, pan, and absorption)
// - Room enclosure, mean free path, RT60 late reverb decay, and sky escape ratio
// - Exported 3D ray segments for optional in-world Acoustic Ray Visualizer

use crate::world::{is_solid, raycast_dda, World, INV_VOXEL_SCALE, MATERIALS, MAT_AIR};

pub const MAX_VIS_SEGMENTS: usize = 160;
// Each segment: [x0, y0, z0, x1, y1, z1, energy, bounce]
pub const VIS_STRIDE: usize = 8;

// Output metrics layout (28 floats):
// [0] direct_gain (0..1)
// [1] direct_lpf_hz (350..20000)
// [2] direct_pan (-1..1)
// [3] rt60_seconds (0.12..3.2)
// [4] reverb_wet (0.04..0.85)
// [5] enclosure_ratio (0..1, 1=fully enclosed stone room, 0=open sky)
// [6] avg_absorption (0..1)
// [7] mean_free_path (meters/voxels)
// [8..26] 6 early reflection taps x 3 floats: (delay_s, gain, pan)
// [26] vis_segment_count
// [27] traced_ray_count
pub const AUDIO_METRICS_LEN: usize = 28;

const SPEED_OF_SOUND: f32 = 343.0; // m/s (1 voxel ~ 1 meter)

pub struct AcousticSolver {
    pub metrics: [f32; AUDIO_METRICS_LEN],
    pub vis_segments: Vec<f32>,
}

impl AcousticSolver {
    pub fn new() -> Self {
        Self {
            metrics: [0.0; AUDIO_METRICS_LEN],
            vis_segments: vec![0.0; MAX_VIS_SEGMENTS * VIS_STRIDE],
        }
    }

    pub fn trace(
        &mut self,
        world: &World,
        lx: f32, ly: f32, lz: f32,
        yaw: f32,
        sx: f32, sy: f32, sz: f32,
        ray_count: usize,
        max_bounces: usize,
    ) {
        let rays = ray_count.clamp(8, 256);
        let bounces = max_bounces.clamp(1, 6);

        // Listener right vector (same convention as player: fwd=(sin,0,cos), right=(-cos,0,sin))
        let rx_vec = -yaw.cos();
        let rz_vec = yaw.sin();

        // 1. Direct Path Line-of-Sight & Wall Occlusion Probe
        let to_sx = sx - lx;
        let to_sy = sy - ly;
        let to_sz = sz - lz;
        let dist = (to_sx * to_sx + to_sy * to_sy + to_sz * to_sz).sqrt().max(0.1);
        let ddx = to_sx / dist;
        let ddy = to_sy / dist;
        let ddz = to_sz / dist;

        let direct_pan = (ddx * rx_vec + ddz * rz_vec).clamp(-1.0, 1.0);

        // March along direct path counting solid occluder sub-voxels (scaled to meter thickness)
        let steps = (dist * 2.5).ceil().min(180.0) as i32;
        let mut solid_hits = 0.0f32;
        let mut total_abs = 0.0f32;
        for s in 1..steps {
            let t = (s as f32 / steps as f32) * dist;
            let px = ((lx + ddx * t) * INV_VOXEL_SCALE).floor() as i32;
            let py = ((ly + ddy * t) * INV_VOXEL_SCALE).floor() as i32;
            let pz = ((lz + ddz * t) * INV_VOXEL_SCALE).floor() as i32;
            let m = world.get(px, py, pz);
            if is_solid(m) {
                solid_hits += 0.5;
                total_abs += MATERIALS[(m & 15) as usize].absorption * 0.5;
            }
        }

        let dist_atten = 1.0 / (1.0 + dist * dist * 0.008);
        let occl_atten = (-solid_hits * 0.28).exp();
        let direct_gain = (dist_atten * occl_atten).clamp(0.02, 1.0);
        let direct_lpf = if solid_hits < 0.5 {
            18500.0
        } else {
            (18500.0 * (-solid_hits * 0.52 - total_abs * 0.4).exp()).clamp(380.0, 14000.0)
        };

        // 2. Multi-Bounce Fibonacci Sphere Acoustic Ray Tracing from Listener & Source
        let golden_angle = 2.3999632f32;
        let mut sky_escapes = 0.0f32;
        let mut total_path_len = 0.0f32;
        let mut total_hits = 0.0f32;
        let mut absorption_sum = 0.0f32;
        let mut returned_energy = 0.0f32;

        // 6 Early reflection delay bins (covering 8ms .. 120ms)
        let mut tap_energy = [0.0f32; 6];
        let mut tap_delay = [0.018f32, 0.032, 0.048, 0.068, 0.092, 0.118];
        let mut tap_pan_sum = [0.0f32; 6];

        let mut vis_count = 0usize;
        let vis_stride_ray = (rays / 28).max(1);

        let mut upper_rays = 0.0f32;
        let mut upper_escapes = 0.0f32;

        for i in 0..rays {
            let y_dir = 1.0 - (2.0 * (i as f32 + 0.5)) / (rays as f32);
            let r_xy = (1.0 - y_dir * y_dir).max(0.0).sqrt();
            let theta = golden_angle * i as f32;
            let mut dir_x = theta.cos() * r_xy;
            let mut dir_y = y_dir;
            let mut dir_z = theta.sin() * r_xy;
            let is_upper = y_dir > -0.15;
            if is_upper {
                upper_rays += 1.0;
            }

            let mut ox = lx;
            let mut oy = ly;
            let mut oz = lz;
            let mut energy = 1.0f32;
            let mut cum_dist = 0.0f32;
            let record_vis = (i % vis_stride_ray == 0) && vis_count < MAX_VIS_SEGMENTS;

            for b in 0..bounces {
                let (hit, hx, hy, hz, nx, ny, nz, hit_t) = raycast_dda(
                    world,
                    ox,
                    oy,
                    oz,
                    dir_x,
                    dir_y,
                    dir_z,
                    46.0,
                    true,
                );

                if !hit {
                    if b == 0 {
                        sky_escapes += 1.0;
                        if is_upper {
                            upper_escapes += 1.0;
                        }
                    } else {
                        sky_escapes += 0.35 * energy;
                        if is_upper && b == 1 {
                            upper_escapes += 0.25 * energy;
                        }
                    }
                    if record_vis && vis_count < MAX_VIS_SEGMENTS {
                        let base = vis_count * VIS_STRIDE;
                        let ex = ox + dir_x * 16.0;
                        let ey = oy + dir_y * 16.0;
                        let ez = oz + dir_z * 16.0;
                        self.vis_segments[base] = ox;
                        self.vis_segments[base + 1] = oy;
                        self.vis_segments[base + 2] = oz;
                        self.vis_segments[base + 3] = ex;
                        self.vis_segments[base + 4] = ey;
                        self.vis_segments[base + 5] = ez;
                        self.vis_segments[base + 6] = energy * 0.35;
                        self.vis_segments[base + 7] = b as f32;
                        vis_count += 1;
                    }
                    break;
                }

                let px = ox + dir_x * hit_t;
                let py = oy + dir_y * hit_t;
                let pz = oz + dir_z * hit_t;
                cum_dist += hit_t;
                total_path_len += hit_t;
                total_hits += 1.0;

                let mat = world.get(hx, hy, hz);
                let abs = if mat == MAT_AIR { 0.3 } else { MATERIALS[(mat & 15) as usize].absorption };
                absorption_sum += abs;

                if record_vis && vis_count < MAX_VIS_SEGMENTS {
                    let base = vis_count * VIS_STRIDE;
                    self.vis_segments[base] = ox;
                    self.vis_segments[base + 1] = oy;
                    self.vis_segments[base + 2] = oz;
                    self.vis_segments[base + 3] = px;
                    self.vis_segments[base + 4] = py;
                    self.vis_segments[base + 5] = pz;
                    self.vis_segments[base + 6] = energy;
                    self.vis_segments[base + 7] = b as f32;
                    vis_count += 1;
                }

                // Energy remaining after material absorption
                energy *= (1.0 - abs) * 0.90;
                returned_energy += energy;

                // Record early reflection tap by total acoustic path time
                let delay_s = (cum_dist * 1.45) / SPEED_OF_SOUND;
                let bin = ((delay_s / 0.13) * 6.0).floor().clamp(0.0, 5.0) as usize;
                let pan = (dir_x * rx_vec + dir_z * rz_vec).clamp(-1.0, 1.0);
                tap_energy[bin] += energy;
                tap_delay[bin] = tap_delay[bin] * 0.8 + delay_s.clamp(0.008, 0.15) * 0.2;
                tap_pan_sum[bin] += pan * energy;

                // Specular reflection off voxel face normal
                let fnx = nx as f32;
                let fny = ny as f32;
                let fnz = nz as f32;
                let dot = dir_x * fnx + dir_y * fny + dir_z * fnz;
                dir_x -= 2.0 * dot * fnx;
                dir_y -= 2.0 * dot * fny;
                dir_z -= 2.0 * dot * fnz;

                ox = px + fnx * 0.06;
                oy = py + fny * 0.06;
                oz = pz + fnz * 0.06;

                if energy < 0.04 {
                    break;
                }
            }
        }

        let _ = sky_escapes;
        let enclosure = (1.0 - (upper_escapes / upper_rays.max(1.0)).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let avg_abs = if total_hits > 0.5 {
            (absorption_sum / total_hits).clamp(0.05, 0.92)
        } else {
            0.75
        };
        let mfp = if total_hits > 0.5 {
            (total_path_len / total_hits).clamp(1.5, 42.0)
        } else {
            32.0
        };

        // Physically grounded RT60 estimation: open sky escapes rapidly (dry ~0.16-0.35s),
        // while enclosed low-absorption stone chambers build rich reverberation (~1.4-2.6s).
        let clamped_mfp = mfp.min(18.0);
        let eff_abs = (avg_abs * 0.7 + (1.0 - enclosure) * 0.85).clamp(0.08, 1.0);
        let rt60 = (0.14 + (0.161 * clamped_mfp * enclosure * (0.65 + enclosure * 1.15)) / eff_abs)
            .clamp(0.14, 2.8);
        let reverb_wet = ((returned_energy / (rays as f32 * bounces as f32)) * 1.65 * (0.15 + enclosure * 0.95))
            .clamp(0.03, 0.78);

        self.metrics[0] = direct_gain;
        self.metrics[1] = direct_lpf;
        self.metrics[2] = direct_pan;
        self.metrics[3] = rt60;
        self.metrics[4] = reverb_wet;
        self.metrics[5] = enclosure;
        self.metrics[6] = avg_abs;
        self.metrics[7] = mfp;

        let norm_tap = 1.0 / (rays as f32 * 0.35).max(1.0);
        for k in 0..6 {
            let g = (tap_energy[k] * norm_tap).clamp(0.0, 0.65);
            let p = if tap_energy[k] > 1e-4 {
                (tap_pan_sum[k] / tap_energy[k]).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.metrics[8 + k * 3] = tap_delay[k];
            self.metrics[8 + k * 3 + 1] = g;
            self.metrics[8 + k * 3 + 2] = p;
        }
        self.metrics[26] = vis_count as f32;
        self.metrics[27] = rays as f32;
    }
}
