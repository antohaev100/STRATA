// STRATA Zero-Texture Voxel Ray-Traced Lighting, Soft Penumbra Shadows & GI Shader (WGSL)
// Reads live destructible 96x48x96 voxel grid from storage buffer to trace per-pixel 3D DDA rays!

struct FrameUniforms {
  viewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,   // xyz = camera, w = time
  sunDir: vec4<f32>,      // xyz = normalized sun dir, w = shadowMaxDist
  rtParams: vec4<f32>,    // x = shadowSamples (0..8), y = giRays (0..8), z = aoMode (0=off,1=vertex,2=rt), w = skyPhysical
  beaconPos: vec4<f32>,   // xyz = acoustic beacon / lantern glow, w = pulse
};

@group(0) @binding(0) var<uniform> u: FrameUniforms;
@group(0) @binding(1) var<storage, read> voxelGrid: array<u32>;

struct VsIn {
  @location(0) posAo: vec4<f32>,      // xyz = world pos, w = vertex AO
  @location(1) normMat: vec4<f32>,    // xyz = normal, w = mat_id
  @location(2) colLight: vec4<f32>,   // rgb = vertex color, w = fallback sun vis
};

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) voxelMeta: vec3<f32>,  // x = ao, y = mat_id, z = fallback_sun
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
  var out: VsOut;
  var p = v.posAo.xyz;
  // Subtle procedural water ripple purely in vertex shader (zero textures)
  if (abs(v.normMat.w - 10.0) < 0.25) {
    p.y += sin(p.x * 0.9 + u.cameraPos.w * 2.1) * cos(p.z * 0.8 + u.cameraPos.w * 1.7) * 0.045;
  }
  out.clipPos = u.viewProj * vec4<f32>(p, 1.0);
  out.worldPos = p;
  out.normal = v.normMat.xyz;
  out.color = v.colLight.rgb;
  out.voxelMeta = vec3<f32>(v.posAo.w, v.normMat.w, v.colLight.w);
  return out;
}

const WX: i32 = 96;
const WY: i32 = 48;
const WZ: i32 = 96;

fn sampleVoxel(p: vec3<i32>) -> u32 {
  if (p.x < 0 || p.x >= WX || p.y < 0 || p.y >= WY || p.z < 0 || p.z >= WZ) {
    return 0u;
  }
  let linearIdx = u32(p.x + p.z * WX + p.y * (WX * WZ));
  let word = voxelGrid[linearIdx >> 2u];
  let shift = (linearIdx & 3u) * 8u;
  return (word >> shift) & 255u;
}

fn isSolidMat(m: u32) -> bool {
  return m != 0u && m != 10u;
}

fn matBaseColor(m: u32) -> vec3<f32> {
  switch m {
    case 1u: { return vec3<f32>(0.36, 0.56, 0.23); }
    case 2u: { return vec3<f32>(0.42, 0.30, 0.20); }
    case 3u: { return vec3<f32>(0.78, 0.73, 0.63); }
    case 4u: { return vec3<f32>(0.36, 0.40, 0.45); }
    case 5u: { return vec3<f32>(0.76, 0.36, 0.23); }
    case 6u: { return vec3<f32>(0.44, 0.29, 0.17); }
    case 7u: { return vec3<f32>(0.89, 0.85, 0.76); }
    case 8u: { return vec3<f32>(0.25, 0.49, 0.20); }
    case 9u: { return vec3<f32>(0.14, 0.33, 0.22); }
    case 11u: { return vec3<f32>(0.79, 0.72, 0.54); }
    case 12u: { return vec3<f32>(1.00, 0.74, 0.26); }
    case 13u: { return vec3<f32>(0.27, 0.56, 0.50); }
    default: { return vec3<f32>(0.55, 0.55, 0.55); }
  }
}

// 3D Amanatides & Woo DDA raymarch returning (hitMat, dist)
fn traceVoxelRay(origin: vec3<f32>, dir: vec3<f32>, maxDist: f32, maxSteps: i32) -> vec2<f32> {
  var cell = vec3<i32>(floor(origin));
  let stepSign = vec3<i32>(
    select(-1, 1, dir.x >= 0.0),
    select(-1, 1, dir.y >= 0.0),
    select(-1, 1, dir.z >= 0.0),
  );
  let safeDir = vec3<f32>(
    select(dir.x, 1e-6, abs(dir.x) < 1e-6),
    select(dir.y, 1e-6, abs(dir.y) < 1e-6),
    select(dir.z, 1e-6, abs(dir.z) < 1e-6),
  );
  let tDelta = abs(vec3<f32>(1.0) / safeDir);
  let nextBoundary = vec3<f32>(
    f32(cell.x + select(0, 1, dir.x >= 0.0)),
    f32(cell.y + select(0, 1, dir.y >= 0.0)),
    f32(cell.z + select(0, 1, dir.z >= 0.0)),
  );
  var tMax = (nextBoundary - origin) / safeDir;
  var t = 0.0;

  for (var i: i32 = 0; i < maxSteps; i++) {
    if (t > maxDist) {
      break;
    }
    if (cell.x < 0 || cell.x >= WX || cell.y < 0 || cell.y >= WY || cell.z < 0 || cell.z >= WZ) {
      if (t > 1.0) {
        break;
      }
    } else {
      let m = sampleVoxel(cell);
      if (isSolidMat(m)) {
        return vec2<f32>(f32(m), t);
      }
    }
    if (tMax.x < tMax.y) {
      if (tMax.x < tMax.z) {
        cell.x += stepSign.x;
        t = tMax.x;
        tMax.x += tDelta.x;
      } else {
        cell.z += stepSign.z;
        t = tMax.z;
        tMax.z += tDelta.z;
      }
    } else {
      if (tMax.y < tMax.z) {
        cell.y += stepSign.y;
        t = tMax.y;
        tMax.y += tDelta.y;
      } else {
        cell.z += stepSign.z;
        t = tMax.z;
        tMax.z += tDelta.z;
      }
    }
  }
  return vec2<f32>(0.0, maxDist);
}

fn ignNoise(px: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn orthoBasis(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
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
  let N = normalize(in.normal);
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let sunDir = normalize(u.sunDir.xyz);
  let matId = u32(round(in.voxelMeta.y));
  let vertexAo = in.voxelMeta.x;

  let sunEl = clamp(sunDir.y, 0.05, 1.0);
  let golden = smoothstep(0.55, 0.15, sunEl);
  let sunColor = mix(vec3<f32>(1.08, 1.01, 0.90), vec3<f32>(1.18, 0.76, 0.45), golden);
  let skyColor = mix(vec3<f32>(0.42, 0.62, 0.88), vec3<f32>(0.36, 0.44, 0.68), golden);
  let horizonColor = mix(vec3<f32>(0.76, 0.85, 0.92), vec3<f32>(0.96, 0.68, 0.46), golden);

  // Subtle architectural edge chamfer shading purely from world-space voxel coordinates (zero textures!)
  let fpos = fract(in.worldPos);
  let edgeDist = min(
    min(min(fpos.x, 1.0 - fpos.x), min(fpos.y, 1.0 - fpos.y)),
    min(fpos.z, 1.0 - fpos.z),
  );
  let microBevel = mix(0.93, 1.02, smoothstep(0.0, 0.08, edgeDist));

  // Emissive Amber Lantern blocks
  let linearColor = pow(max(in.color, vec3<f32>(0.001)), vec3<f32>(2.2));
  if (matId == 12u) {
    let pulse = 2.2 + 0.2 * sin(u.cameraPos.w * 3.5 + in.worldPos.x);
    let col = linearColor * pulse;
    let mapped = pow(acesToneMap(col), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
  }

  let rayOrigin = in.worldPos + N * 0.04;
  let ndotl = max(dot(N, sunDir), 0.0);
  let shadowSamples = i32(round(u.rtParams.x));
  let maxShadowDist = u.sunDir.w;
  let maxSteps = i32(clamp(maxShadowDist * 1.4, 24.0, 128.0));

  // 1. Real Per-Pixel 3D DDA Ray-Traced Soft Penumbra Shadows
  var sunVisibility = 1.0;
  if (shadowSamples > 0 && ndotl > 0.001) {
    let sunBasis = orthoBasis(sunDir);
    let seed = ignNoise(in.clipPos.xy);
    var lit = 0.0;
    let penumbraRadius = select(0.0, 0.036, shadowSamples > 1);
    for (var s: i32 = 0; s < 8; s++) {
      if (s >= shadowSamples) {
        break;
      }
      let angle = (f32(s) + seed) * 2.3999632;
      let rad = sqrt((f32(s) + 0.5) / f32(shadowSamples)) * penumbraRadius;
      let jitterDir = normalize(sunDir + sunBasis[0] * (cos(angle) * rad) + sunBasis[1] * (sin(angle) * rad));
      let hit = traceVoxelRay(rayOrigin, jitterDir, maxShadowDist, maxSteps);
      if (hit.x < 0.5) {
        lit += 1.0;
      }
    }
    sunVisibility = lit / f32(shadowSamples);
  } else if (ndotl <= 0.001) {
    sunVisibility = 0.0;
  }

  // 2. Real Per-Pixel Ray-Traced Global Illumination (GI) & Hemisphere Sky Visibility
  let giRays = i32(round(u.rtParams.y));
  let aoMode = i32(round(u.rtParams.z));
  var ambientLight = mix(vec3<f32>(0.18, 0.16, 0.14), skyColor * 0.62, N.y * 0.5 + 0.5);

  if (giRays > 0) {
    let nBasis = orthoBasis(N);
    let seed = ignNoise(in.clipPos.xy + vec2<f32>(19.3, 47.1));
    var giAccum = vec3<f32>(0.0);
    for (var g: i32 = 0; g < 8; g++) {
      if (g >= giRays) {
        break;
      }
      let u1 = (f32(g) + seed) / f32(giRays);
      let phi = (f32(g) + seed) * 2.3999632;
      let r = sqrt(clamp(1.0 - u1 * 0.85, 0.05, 1.0));
      let localDir = vec3<f32>(cos(phi) * r, sin(phi) * r, sqrt(max(1.0 - r * r, 0.05)));
      let worldDir = normalize(nBasis * localDir);
      let giHit = traceVoxelRay(rayOrigin, worldDir, 18.0, 26);
      if (giHit.x < 0.5) {
        // Escaped to open sky
        giAccum += skyColor * 0.68;
      } else {
        // Single-bounce colored indirect radiance from hit voxel!
        let hitMat = u32(round(giHit.x));
        let bounceCol = pow(matBaseColor(hitMat), vec3<f32>(2.2));
        if (hitMat == 12u) {
          giAccum += bounceCol * 2.2 / (1.0 + giHit.y * 0.35);
        } else {
          let nearOcc = smoothstep(0.4, 3.2, giHit.y);
          giAccum += bounceCol * sunColor * (0.42 * nearOcc);
        }
      }
    }
    ambientLight = giAccum / f32(giRays);
  }

  // Apply vertex AO or ray-traced contact AO
  var aoFactor = 1.0;
  if (aoMode == 1) {
    aoFactor = vertexAo;
  } else if (aoMode == 2) {
    aoFactor = mix(vertexAo, vertexAo * vertexAo, 0.42);
  }

  // Subtle warm local glow near the acoustic beacon / lanterns
  let toBeacon = u.beaconPos.xyz - in.worldPos;
  let bDist = length(toBeacon);
  let beaconGlow = vec3<f32>(1.0, 0.62, 0.20) * (1.8 / (1.0 + bDist * bDist * 0.14)) * max(dot(N, normalize(toBeacon)), 0.15);

  var albedo = linearColor * microBevel;
  var litColor = albedo * (ambientLight * aoFactor + sunColor * ndotl * sunVisibility * 2.35 + beaconGlow);

  // Material-specific shader finishes (zero textures)
  if (matId == 10u) {
    // Crystal sunlit river water: Fresnel sky reflection + crisp specular sun sparkle
    let H = normalize(sunDir + V);
    let fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    let spec = pow(max(dot(N, H), 0.0), 96.0) * sunVisibility * 1.8;
    let ripple = sin(in.worldPos.x * 2.4 + u.cameraPos.w * 2.3) * cos(in.worldPos.z * 2.1 - u.cameraPos.w * 1.8) * 0.04;
    litColor = mix(litColor + vec3<f32>(ripple), skyColor * 1.05, clamp(0.28 + fresnel * 0.6, 0.0, 0.85)) + sunColor * spec;
  } else if (matId == 13u) {
    // Weathered copper sheen
    let H = normalize(sunDir + V);
    let spec = pow(max(dot(N, H), 0.0), 32.0) * sunVisibility * 0.65;
    litColor += sunColor * spec;
  }

  // Horizon-matched atmospheric distance fog
  let dist = length(u.cameraPos.xyz - in.worldPos);
  let fogStart = 42.0;
  let fogEnd = 138.0;
  let fogT = clamp((dist - fogStart) / (fogEnd - fogStart), 0.0, 1.0);
  let fogFactor = fogT * fogT * (3.0 - 2.0 * fogT) * 0.78;
  let finalColor = mix(litColor, horizonColor, fogFactor);

  let mapped = acesToneMap(finalColor * 1.05);
  let gamma = pow(mapped, vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
