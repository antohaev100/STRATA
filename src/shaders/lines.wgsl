// 3D Line Overlay Shader (WGSL) — Target Voxel Wireframe & Live Acoustic Ray Visualizer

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
  @location(0) pos: vec3<f32>,
  @location(1) color: vec4<f32>,
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
  var out: VsOut;
  out.clipPos = u.viewProj * vec4<f32>(v.pos, 1.0);
  out.color = v.color;
  return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  return in.color;
}
