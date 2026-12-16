// STRATA Zero-Texture Voxel Ray-Traced Lighting, Soft Penumbra Shadows & GI Shader (WGSL)
// Reads live destructible 192x96x192 sub-voxel grid (0.5m/voxel) from storage buffer for per-pixel 3D DDA rays!

struct FrameUniforms {
  viewProj: mat4x4<f32>,
  cameraPos: vec4<f32>,   // xyz = camera, w = time
  sunDir: vec4<f32>,      // xyz = normalized sun dir, w = shadowMaxDist
  rtParams: vec4<f32>,    // x = shadowSamples (0..8), y = giRays (0..8), z = aoMode (0=off,1=vertex,2=rt), w = skyPhysical
  beaconPos: vec4<f32>,   // xyz = acoustic beacon / lantern glow, w = surfaceDetail
  worldOrigin: vec4<f32>, // xy = streaming active window origin in meters (originCx * 16, originCz * 16)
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

const WX: i32 = 256;
const WY: i32 = 288;
const WZ: i32 = 256;
const VOXEL_SCALE: f32 = 0.1;
const INV_VOXEL_SCALE: f32 = 10.0;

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

// 3D Amanatides & Woo DDA raymarch taking origin & maxDist in METERS, returning (hitMat, dist_meters)
fn traceVoxelRay(originM: vec3<f32>, dir: vec3<f32>, maxDistM: f32, maxSteps: i32) -> vec2<f32> {
  let origin = (originM - vec3<f32>(u.worldOrigin.x, 0.0, u.worldOrigin.y)) * INV_VOXEL_SCALE;
  let maxDist = maxDistM * INV_VOXEL_SCALE;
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
      if (t > 2.0) {
        break;
      }
    } else {
      let m = sampleVoxel(cell);
      if (isSolidMat(m)) {
        return vec2<f32>(f32(m), t * VOXEL_SCALE);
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
  return vec2<f32>(0.0, maxDistM);
}

fn ignNoise(px: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
}

fn hash31(p: vec3<f32>) -> f32 {
  let q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  let q2 = q + dot(q, q.yzx + 33.33);
  return fract((q2.x + q2.y) * q2.z);
}

fn vnoise3(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
  let n100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
  let n010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
  let n110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
  let n001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
  let n101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
  let n011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
  let n111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
  let nx00 = mix(n000, n100, u.x);
  let nx10 = mix(n010, n110, u.x);
  let nx01 = mix(n001, n101, u.x);
  let nx11 = mix(n011, n111, u.x);
  let nxy0 = mix(nx00, nx10, u.y);
  let nxy1 = mix(nx01, nx11, u.y);
  return mix(nxy0, nxy1, u.z);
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
  let geomN = normalize(in.normal);
  let V = normalize(u.cameraPos.xyz - in.worldPos);
  let sunDir = normalize(u.sunDir.xyz);
  let rawMat = u32(round(in.voxelMeta.y));
  let isFarTile = rawMat >= 128u;
  let matId = rawMat & 127u;
  let localWorldPos = in.worldPos - vec3<f32>(u.worldOrigin.x, 0.0, u.worldOrigin.y);
  let inNearWindow =
    localWorldPos.x >= 0.0 && localWorldPos.x < 25.6 &&
    localWorldPos.z >= 0.0 && localWorldPos.z < 25.6;
  if (isFarTile && inNearWindow) {
    discard;
  }
  // Smoothly feather micro-detail & RT shadows over the outer 4m of the 25.6m 10cm portal so there is ZERO visible seam!
  let portalEdge = min(
    min(localWorldPos.x, 25.6 - localWorldPos.x),
    min(localWorldPos.z, 25.6 - localWorldPos.z),
  );
  let portalFade = select(0.0, smoothstep(0.0, 4.2, portalEdge), inNearWindow);
  let vertexAo = in.voxelMeta.x;
  let baseSurfaceDetail = clamp(u.beaconPos.w, 0.0, 1.0);
  let surfaceDetail = baseSurfaceDetail * portalFade;
  let isOrganic = (matId == 1u || matId == 2u || matId == 11u || matId == 15u);

  let sunEl = clamp(sunDir.y, 0.05, 1.0);
  let golden = smoothstep(0.55, 0.15, sunEl);
  let sunColor = mix(vec3<f32>(1.08, 1.01, 0.90), vec3<f32>(1.18, 0.76, 0.45), golden);
  let skyColor = mix(vec3<f32>(0.42, 0.62, 0.88), vec3<f32>(0.36, 0.44, 0.68), golden);
  let horizonColor = mix(vec3<f32>(0.76, 0.85, 0.92), vec3<f32>(0.96, 0.68, 0.46), golden);

  // Subtle architectural edge chamfer shading in sub-voxel space (zero textures!)
  let fpos = fract(in.worldPos * INV_VOXEL_SCALE);
  let edgeDist = min(
    min(min(fpos.x, 1.0 - fpos.x), min(fpos.y, 1.0 - fpos.y)),
    min(fpos.z, 1.0 - fpos.z),
  );
  // Apply micro-bevel shading only to crisp architectural blocks, not smooth organic hills
  let microBevel = select(mix(0.94, 1.02, smoothstep(0.0, 0.08, edgeDist)), 1.0, isOrganic);

  // Emissive Amber Lantern blocks
  var linearColor = pow(max(in.color, vec3<f32>(0.001)), vec3<f32>(2.2));
  if (matId == 12u) {
    let pulse = 2.2 + 0.2 * sin(u.cameraPos.w * 3.5 + in.worldPos.x);
    let col = linearColor * pulse;
    let mapped = pow(acesToneMap(col), vec3<f32>(1.0 / 2.2));
    return vec4<f32>(mapped, 1.0);
  }

  // Continuous procedural surface realism (zero textures!):
  // 1) Neighbor-aware analytical edge beveling on crisp architectural corners
  // 2) Material-specific 3D procedural micro-normals & tonal grain
  // 3) Seamless noise-warped adjacent material blending
  var N = geomN;
  if (surfaceDetail > 0.03 && matId != 10u && inNearWindow) {
    // 1. Procedural 3D micro-normals & natural surface grain
    var nScale = vec3<f32>(5.5, 5.5, 5.5);
    var nAmp = 0.20;
    if (matId == 3u || matId == 4u || matId == 15u) {
      nScale = vec3<f32>(7.2, 7.2, 7.2);
      nAmp = 0.22;
    } else if (matId == 6u) {
      nScale = vec3<f32>(3.0, 14.0, 3.0);
      nAmp = 0.18;
    } else if (matId == 5u || matId == 7u) {
      nScale = vec3<f32>(9.0, 9.0, 9.0);
      nAmp = 0.12;
    } else if (matId == 8u || matId == 9u) {
      nScale = vec3<f32>(6.5, 6.5, 6.5);
      nAmp = 0.26;
    }
    let sp = in.worldPos * nScale;
    let n0 = vnoise3(sp);
    let eps = 0.16;
    let grad = vec3<f32>(
      vnoise3(sp + vec3<f32>(eps, 0.0, 0.0)) - n0,
      vnoise3(sp + vec3<f32>(0.0, eps, 0.0)) - n0,
      vnoise3(sp + vec3<f32>(0.0, 0.0, eps)) - n0,
    );
    // Project gradient onto surface tangent plane so micro-normals never flip away from geomN
    let tangentGrad = grad - geomN * dot(grad, geomN);
    N = normalize(N - tangentGrad * (nAmp * surfaceDetail * 2.2));
    // Subtle natural tonal speckle (moss/stone/grass variation)
    let grainTint = 1.0 + (n0 - 0.5) * (0.14 * surfaceDetail);
    linearColor *= grainTint;

    // 2. Neighbor-aware analytical edge beveling on crisp architectural corners
    if (!isOrganic && surfaceDetail > 0.18) {
      let cell = vec3<i32>(floor((localWorldPos - geomN * 0.03) * INV_VOXEL_SCALE));
      let bw = 0.12 * surfaceDetail;
      let bevelStrength = 0.42 * smoothstep(0.18, 0.75, surfaceDetail);
      var bevelShift = vec3<f32>(0.0);

      if (abs(geomN.x) < 0.5) {
        if (fpos.x < bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(-1, 0, 0)))) {
          bevelShift.x -= (1.0 - fpos.x / bw) * bevelStrength;
        } else if (fpos.x > 1.0 - bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(1, 0, 0)))) {
          bevelShift.x += (1.0 - (1.0 - fpos.x) / bw) * bevelStrength;
        }
      }
      if (abs(geomN.y) < 0.5) {
        if (fpos.y < bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(0, -1, 0)))) {
          bevelShift.y -= (1.0 - fpos.y / bw) * bevelStrength;
        } else if (fpos.y > 1.0 - bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(0, 1, 0)))) {
          bevelShift.y += (1.0 - (1.0 - fpos.y) / bw) * bevelStrength;
        }
      }
      if (abs(geomN.z) < 0.5) {
        if (fpos.z < bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(0, 0, -1)))) {
          bevelShift.z -= (1.0 - fpos.z / bw) * bevelStrength;
        } else if (fpos.z > 1.0 - bw && !isSolidMat(sampleVoxel(cell + vec3<i32>(0, 0, 1)))) {
          bevelShift.z += (1.0 - (1.0 - fpos.z) / bw) * bevelStrength;
        }
      }
      N = normalize(N + bevelShift);
    }

    // 3. Seamless noise-warped adjacent material blending across sub-voxel boundaries
    if (surfaceDetail > 0.35 && (isOrganic || matId == 3u || matId == 4u)) {
      let blendStrength = smoothstep(0.35, 1.0, surfaceDetail);
      let warp = (vnoise3(in.worldPos * 2.6) - 0.5) * 0.35;
      let samplePt = (localWorldPos - geomN * 0.10 + vec3<f32>(warp, warp * 0.6, -warp)) * INV_VOXEL_SCALE;
      let nMat = sampleVoxel(vec3<i32>(floor(samplePt)));
      if (isSolidMat(nMat) && nMat != matId && nMat != 12u) {
        let nCol = pow(matBaseColor(nMat), vec3<f32>(2.2));
        linearColor = mix(linearColor, nCol, 0.38 * blendStrength);
      }
    }
  } else if (baseSurfaceDetail > 0.05 && matId != 10u) {
    // Lightweight single-tap procedural tonal grain on far blocks so near & far materials match seamlessly!
    let nFar = vnoise3(in.worldPos * 1.4);
    linearColor *= 1.0 + (nFar - 0.5) * (0.11 * baseSurfaceDetail);
  }

  let rayOrigin = in.worldPos + geomN * 0.035;
  let ndotl = max(dot(N, sunDir), 0.0);
  let shadowSamplesF = clamp(u.rtParams.x, 0.0, 8.0);
  // Ramp raymarch distance & step count smoothly across 0..1 shadowSamples so turning shadows on has zero GPU cliff
  let effShadowDist = min(u.sunDir.w, 24.0) * clamp(shadowSamplesF, 0.18, 1.0);
  let maxSteps = i32(clamp(effShadowDist * 10.5, 16.0, 260.0));

  // 1. Continuous Per-Pixel 3D DDA Ray-Traced Soft Penumbra Shadows (0.0 .. 8.0 fractional rays)
  var sunVisibility = 1.0;
  if (inNearWindow && shadowSamplesF > 0.02 && ndotl > 0.001) {
    let sunBasis = orthoBasis(sunDir);
    let seed = ignNoise(in.clipPos.xy);
    let baseSamples = i32(floor(shadowSamplesF));
    let fracSamples = fract(shadowSamplesF);
    let numSamples = select(
      min(8, baseSamples + select(0, 1, seed < fracSamples)),
      1,
      shadowSamplesF < 1.0,
    );
    var lit = 0.0;
    let penumbraRadius = clamp((shadowSamplesF - 1.0) / 2.5, 0.0, 1.0) * 0.036;
    for (var s: i32 = 0; s < 8; s++) {
      if (s >= numSamples) {
        break;
      }
      let angle = (f32(s) + seed) * 2.3999632;
      let rad = sqrt((f32(s) + 0.5) / f32(max(numSamples, 1))) * penumbraRadius;
      let jitterDir = normalize(sunDir + sunBasis[0] * (cos(angle) * rad) + sunBasis[1] * (sin(angle) * rad));
      let hit = traceVoxelRay(rayOrigin, jitterDir, effShadowDist, maxSteps);
      if (hit.x < 0.5) {
        lit += 1.0;
      }
    }
    let tracedVis = lit / f32(max(numSamples, 1));
    sunVisibility = mix(1.0, tracedVis, clamp(shadowSamplesF, 0.0, 1.0) * portalFade);
  } else if (ndotl <= 0.001) {
    sunVisibility = 0.0;
  }

  // 2. Continuous Per-Pixel Ray-Traced Global Illumination (0.0 .. 8.0 fractional bounce rays)
  let giRaysF = clamp(u.rtParams.y, 0.0, 8.0);
  let aoStrength = clamp(u.rtParams.z, 0.0, 2.0);
  let hemiAmbient = mix(vec3<f32>(0.18, 0.16, 0.14), skyColor * 0.62, N.y * 0.5 + 0.5);
  var ambientLight = hemiAmbient;

  if (inNearWindow && giRaysF > 0.04) {
    let nBasis = orthoBasis(N);
    let seed = ignNoise(in.clipPos.xy + vec2<f32>(19.3, 47.1));
    let baseGi = i32(floor(giRaysF));
    let fracGi = fract(giRaysF);
    let numGi = min(8, baseGi + select(0, 1, seed < fracGi));
    let giDist = clamp(6.0 + giRaysF * 1.6, 6.0, 18.0);
    let giSteps = i32(clamp(giDist * 2.4, 14.0, 48.0));
    if (numGi > 0) {
      var giAccum = vec3<f32>(0.0);
      for (var g: i32 = 0; g < 8; g++) {
        if (g >= numGi) {
          break;
        }
        let u1 = (f32(g) + seed) / f32(numGi);
        let phi = (f32(g) + seed) * 2.3999632;
        let r = sqrt(clamp(1.0 - u1 * 0.85, 0.05, 1.0));
        let localDir = vec3<f32>(cos(phi) * r, sin(phi) * r, sqrt(max(1.0 - r * r, 0.05)));
        let worldDir = normalize(nBasis * localDir);
        let giHit = traceVoxelRay(rayOrigin, worldDir, giDist, giSteps);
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
      let giAvg = giAccum / f32(numGi);
      ambientLight = mix(hemiAmbient, giAvg, clamp(giRaysF, 0.0, 1.0) * portalFade);
    }
  }

  // Continuous ambient occlusion: 0..1 blends vertex AO, 1..2 intensifies contact AO
  var aoFactor = 1.0;
  if (aoStrength <= 1.0) {
    aoFactor = mix(1.0, vertexAo, aoStrength);
  } else {
    aoFactor = mix(vertexAo, vertexAo * vertexAo, (aoStrength - 1.0) * 0.45);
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

  // Horizon-matched atmospheric distance fog scaled dynamically by continuous viewDistance
  let dist = length(u.cameraPos.xyz - in.worldPos);
  let viewDist = max(18.0, u.worldOrigin.w);
  let debugMode = i32(round(u.worldOrigin.z));
  if (debugMode == 1) {
    // Surface Normals (includes Surface Nets smooth organic normals + WGSL bevels/micro-normals)
    return vec4<f32>(clamp(N * 0.5 + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  } else if (debugMode == 2) {
    // Ray-Traced Sun Shadow Visibility
    return vec4<f32>(vec3<f32>(sunVisibility), 1.0);
  } else if (debugMode == 3) {
    // Indirect GI & Sky Bounce Radiance
    return vec4<f32>(pow(acesToneMap(ambientLight * 1.45), vec3<f32>(1.0 / 2.2)), 1.0);
  } else if (debugMode == 4) {
    // Ambient Occlusion Factor
    return vec4<f32>(vec3<f32>(clamp(aoFactor, 0.0, 1.0)), 1.0);
  } else if (debugMode == 5) {
    // Material ID Heatmap
    let h = fract(f32(matId) * 0.61803399);
    let mCol = clamp(abs(fract(vec3<f32>(h, h + 0.333, h + 0.667)) * 6.0 - 3.0) - 1.0, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(mCol * (0.55 + 0.45 * ndotl), 1.0);
  } else if (debugMode == 6) {
    // Linear Camera Depth (0..viewDistance)
    let d = 1.0 - clamp(dist / viewDist, 0.0, 1.0);
    return vec4<f32>(vec3<f32>(d), 1.0);
  }

  let altBoost = max(0.0, u.cameraPos.y - 24.0) * 1.6;
  let effViewDist = viewDist + altBoost;
  let fogStart = effViewDist * 0.50;
  let fogEnd = effViewDist * 1.08;
  let fogT = clamp((dist - fogStart) / max(4.0, fogEnd - fogStart), 0.0, 1.0);
  let fogFactor = fogT * fogT * (3.0 - 2.0 * fogT) * 0.92;
  let finalColor = mix(litColor, horizonColor, fogFactor);

  let mapped = acesToneMap(finalColor * 1.05);
  let gamma = pow(mapped, vec3<f32>(1.0 / 2.2));
  return vec4<f32>(gamma, 1.0);
}
