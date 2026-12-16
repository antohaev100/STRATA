// Procedural Atmospheric Rayleigh/Mie Sky Shader (WGSL) — Zero Textures

struct SkyUniforms {
  invViewProj: mat4x4<f32>,
  sunDir: vec4<f32>,    // xyz = normalized sun direction, w = physicalQuality (0 or 1)
  cameraPos: vec4<f32>, // xyz = cam pos, w = time
};

@group(0) @binding(0) var<uniform> u: SkyUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.9999, 1.0);
  out.ndc = p;
  return out;
}

fn acesToneMap(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let clip = vec4<f32>(in.ndc, 1.0, 1.0);
  let worldH = u.invViewProj * clip;
  let worldPos = worldH.xyz / worldH.w;
  let rayDir = normalize(worldPos - u.cameraPos.xyz);

  let sunDir = normalize(u.sunDir.xyz);
  let sunEl = clamp(sunDir.y, 0.05, 1.0);
  let up = clamp(rayDir.y, 0.0, 1.0);

  // Mediterranean sunlit sky gradient with warm horizon haze
  let zenithDay = vec3<f32>(0.18, 0.44, 0.78);
  let zenithGolden = vec3<f32>(0.14, 0.25, 0.52);
  let horizonDay = vec3<f32>(0.76, 0.85, 0.92);
  let horizonGolden = vec3<f32>(0.96, 0.68, 0.46);

  let goldenBlend = smoothstep(0.55, 0.15, sunEl);
  let zenith = mix(zenithDay, zenithGolden, goldenBlend);
  let horizon = mix(horizonDay, horizonGolden, goldenBlend);

  var sky = mix(horizon, zenith, pow(up, 0.52));

  // Mie scattering halo + solar disc
  let sunDot = max(dot(rayDir, sunDir), 0.0);
  let mieGlow = pow(sunDot, 10.0) * mix(0.28, 0.65, goldenBlend);
  let sunDisc = smoothstep(0.9985, 0.9996, sunDot) * 3.8;
  let sunTint = mix(vec3<f32>(1.0, 0.96, 0.86), vec3<f32>(1.0, 0.72, 0.40), goldenBlend);
  sky += sunTint * (mieGlow + sunDisc);

  // Continuous procedural high-altitude cirrus bands scaled by skyDetail (0.0 .. 1.0)
  let skyDetail = clamp(u.sunDir.w, 0.0, 1.0);
  if (skyDetail > 0.05 && rayDir.y > 0.04) {
    let cloudUV = rayDir.xz / (rayDir.y + 0.18) * 1.4 + vec2<f32>(u.cameraPos.w * 0.008, u.cameraPos.w * 0.003);
    let w1 = sin(cloudUV.x * 1.7 + sin(cloudUV.y * 1.3)) * 0.5 + 0.5;
    let w2 = select(0.5, sin(cloudUV.x * 3.9 - cloudUV.y * 2.7) * 0.5 + 0.5, skyDetail > 0.35);
    let cirrus = smoothstep(0.62, 0.92, w1 * 0.65 + w2 * 0.35) * smoothstep(0.04, 0.24, rayDir.y) * (0.24 * skyDetail);
    sky = mix(sky, mix(vec3<f32>(0.98, 0.97, 0.95), sunTint, 0.35), cirrus);
  }

  // Below horizon soft valley mist
  if (rayDir.y < 0.0) {
    let groundFog = mix(horizon * 0.88, vec3<f32>(0.36, 0.41, 0.44), clamp(-rayDir.y * 3.0, 0.0, 1.0));
    sky = groundFog;
  }

  let mapped = acesToneMap(sky * 1.05);
  let gamma = pow(mapped, vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
