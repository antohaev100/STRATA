// Instanced Rigid-Body Voxel Debris Shader (WGSL) — Zero Textures

struct FrameUniforms {
  viewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,
  sunDir: vec4<f32>,
  rtParams: vec4<f32>,
  beaconPos: vec4<f32>,
  worldOrigin: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;

struct VsIn {
  @location(0) localPos: vec3<f32>,
  @location(1) localNorm: vec3<f32>,
  // Per-instance attributes (matching Rust DEBRIS_STRIDE = 16 floats -> 3 vec4s used)
  @location(2) instPosScale: vec4<f32>,  // xyz = pos, w = size
  @location(3) instRotMat: vec4<f32>,    // xyz = euler rx,ry,rz, w = mat
  @location(4) instColorImp: vec4<f32>,  // rgb = color, w = impact flash
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) impact: f32,
};

fn rotXYZ(v: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
  let cx = cos(r.x); let sx = sin(r.x);
  let cy = cos(r.y); let sy = sin(r.y);
  let cz = cos(r.z); let sz = sin(r.z);

  let p1 = vec3<f32>(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
  let p2 = vec3<f32>(p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy);
  return vec3<f32>(p2.x * cz - p2.y * sz, p2.x * sz + p2.y * cz, p2.z);
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
  let rotatedPos = rotXYZ(v.localPos * v.instPosScale.w, v.instRotMat.xyz);
  let rotatedNorm = normalize(rotXYZ(v.localNorm, v.instRotMat.xyz));
  let wp = v.instPosScale.xyz + rotatedPos;

  var out: VsOut;
  out.clipPos = u.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.normal = rotatedNorm;
  out.color = v.instColorImp.rgb;
  out.impact = v.instColorImp.w;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let N = normalize(in.normal);
  let sunDir = normalize(u.sunDir.xyz);
  let ndotl = max(dot(N, sunDir), 0.0);
  let sky = mix(vec3<f32>(0.20, 0.18, 0.16), vec3<f32>(0.42, 0.60, 0.85), N.y * 0.5 + 0.5);
  let linCol = pow(max(in.color, vec3<f32>(0.001)), vec3<f32>(2.2));
  var col = linCol * (sky * 0.65 + vec3<f32>(1.15, 1.02, 0.88) * ndotl * 2.15);
  col += vec3<f32>(1.0, 0.65, 0.25) * in.impact * 0.6;
  let mapped = pow(acesToneMap(col * 1.05), vec3<f32>(1.0 / 2.2));
  return vec4<f32>(mapped, 1.0);
}
