// Zero-Texture WebGL2 Fallback Renderer (activates only when WebGPU is unavailable, e.g. headless SwiftShader)
// Renders the exact same Rust WASM vertex-color voxel meshes + Rust-baked 3D DDA ray-traced sun shadows!

import { mat4Invert, mat4LookAt, mat4Multiply, mat4Perspective } from './math';
import {
  buildOverlayLines,
  createUnitCubeGeometry,
  type RenderFrameInput,
  type StrataRenderer,
} from './rendererTypes';
import { DEBUG_RENDER_MODE_INDEX } from './settings';
import type { ChunkMeshResult, FarBlockMeshResult } from './workerPool';

const SKY_VS = `#version 300 es
precision highp float;
out vec2 vNdc;
void main() {
  vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vNdc = pos[gl_VertexID];
  gl_Position = vec4(vNdc, 0.9999, 1.0);
}`;

const SKY_FS = `#version 300 es
precision highp float;
in vec2 vNdc;
out vec4 fragColor;
uniform mat4 uInvViewProj;
uniform vec4 uSunDir;
uniform vec4 uCamPos;

vec3 acesToneMap(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec4 wp = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 rayDir = normalize(wp.xyz / wp.w - uCamPos.xyz);
  vec3 sunDir = normalize(uSunDir.xyz);
  float sunEl = clamp(sunDir.y, 0.05, 1.0);
  float golden = smoothstep(0.55, 0.15, sunEl);

  vec3 zenith = mix(vec3(0.18, 0.44, 0.78), vec3(0.14, 0.25, 0.52), golden);
  vec3 horizon = mix(vec3(0.76, 0.85, 0.92), vec3(0.96, 0.68, 0.46), golden);
  vec3 sky = mix(horizon, zenith, pow(clamp(rayDir.y, 0.0, 1.0), 0.52));

  float sunDot = max(dot(rayDir, sunDir), 0.0);
  vec3 sunTint = mix(vec3(1.0, 0.96, 0.86), vec3(1.0, 0.72, 0.40), golden);
  sky += sunTint * (pow(sunDot, 10.0) * mix(0.28, 0.65, golden) + smoothstep(0.9985, 0.9996, sunDot) * 3.8);

  float skyDetail = clamp(uSunDir.w, 0.0, 1.0);
  if (skyDetail > 0.05 && rayDir.y > 0.04) {
    vec2 uv = rayDir.xz / (rayDir.y + 0.18) * 1.4 + vec2(uCamPos.w * 0.008, uCamPos.w * 0.003);
    float w1 = sin(uv.x * 1.7 + sin(uv.y * 1.3)) * 0.5 + 0.5;
    float w2 = skyDetail > 0.35 ? (sin(uv.x * 3.9 - uv.y * 2.7) * 0.5 + 0.5) : 0.5;
    float cirrus = smoothstep(0.62, 0.92, w1 * 0.65 + w2 * 0.35) * smoothstep(0.04, 0.24, rayDir.y) * (0.24 * skyDetail);
    sky = mix(sky, mix(vec3(0.98, 0.97, 0.95), sunTint, 0.35), cirrus);
  }
  if (rayDir.y < 0.0) {
    sky = mix(horizon * 0.88, vec3(0.36, 0.41, 0.44), clamp(-rayDir.y * 3.0, 0.0, 1.0));
  }
  vec3 mapped = pow(acesToneMap(sky * 1.05), vec3(1.0 / 2.2));
  fragColor = vec4(mapped, 1.0);
}`;

const VOXEL_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec4 aPosAo;
layout(location = 1) in vec4 aNormMat;
layout(location = 2) in vec4 aColLight;

uniform mat4 uViewProj;
uniform vec4 uCamPos;

out vec3 vWorldPos;
out vec3 vNormal;
out vec3 vColor;
out vec3 vMeta; // ao, mat_id, rt_sun_vis

void main() {
  vec3 p = aPosAo.xyz;
  if (abs(aNormMat.w - 10.0) < 0.25) {
    p.y += sin(p.x * 0.9 + uCamPos.w * 2.1) * cos(p.z * 0.8 + uCamPos.w * 1.7) * 0.045;
  }
  vWorldPos = p;
  vNormal = aNormMat.xyz;
  vColor = aColLight.rgb;
  vMeta = vec3(aPosAo.w, aNormMat.w, aColLight.w);
  gl_Position = uViewProj * vec4(p, 1.0);
}`;

const VOXEL_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec3 vColor;
in vec3 vMeta;
out vec4 fragColor;

uniform vec4 uCamPos;
uniform vec4 uSunDir;
uniform vec4 uRtParams; // x=shadowSamples, y=giRays, z=aoMode, w=skyPhys
uniform vec4 uBeaconPos;
uniform int uDebugMode;
uniform float uViewDist;
uniform vec2 uWorldOrigin;

vec3 acesToneMap(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uCamPos.xyz - vWorldPos);
  vec3 sunDir = normalize(uSunDir.xyz);
  int rawMat = int(floor(vMeta.y + 0.5));
  bool isFarTile = rawMat >= 128;
  int matId = rawMat - (isFarTile ? 128 : 0);
  vec2 localXZ = vWorldPos.xz - uWorldOrigin;
  bool inNearWindow = localXZ.x >= 0.0 && localXZ.x < 25.6 && localXZ.y >= 0.0 && localXZ.y < 25.6;
  if (isFarTile && inNearWindow) {
    discard;
  }
  float vertexAo = vMeta.x;
  float rtSun = vMeta.z;

  float sunEl = clamp(sunDir.y, 0.05, 1.0);
  float golden = smoothstep(0.55, 0.15, sunEl);
  vec3 sunColor = mix(vec3(1.08, 1.01, 0.90), vec3(1.18, 0.76, 0.45), golden);
  vec3 skyColor = mix(vec3(0.42, 0.62, 0.88), vec3(0.36, 0.44, 0.68), golden);
  vec3 horizonColor = mix(vec3(0.76, 0.85, 0.92), vec3(0.96, 0.68, 0.46), golden);

  // Subtle architectural edge chamfer shading purely from world coordinates (zero textures)
  vec3 fp = fract(vWorldPos);
  float edgeDist = min(min(min(fp.x, 1.0 - fp.x), min(fp.y, 1.0 - fp.y)), min(fp.z, 1.0 - fp.z));
  float microBevel = mix(0.93, 1.02, smoothstep(0.0, 0.08, edgeDist));

  vec3 linearColor = pow(max(vColor, vec3(0.001)), vec3(2.2));
  if (matId == 12) {
    float pulse = 2.2 + 0.2 * sin(uCamPos.w * 3.5 + vWorldPos.x);
    vec3 mapped = pow(acesToneMap(linearColor * pulse), vec3(1.0 / 2.2));
    fragColor = vec4(mapped, 1.0);
    return;
  }

  float ndotl = max(dot(N, sunDir), 0.0);
  float shadowVis = mix(1.0, rtSun, clamp(uRtParams.x, 0.0, 1.0));

  float aoStrength = clamp(uRtParams.z, 0.0, 2.0);
  float aoFactor = (aoStrength <= 1.0)
    ? mix(1.0, vertexAo, aoStrength)
    : mix(vertexAo, vertexAo * vertexAo, (aoStrength - 1.0) * 0.45);

  vec3 groundBounce = mix(vec3(0.18, 0.16, 0.13), vec3(0.24, 0.20, 0.16), clamp(uRtParams.y / 8.0, 0.0, 1.0));
  vec3 ambientLight = mix(groundBounce, skyColor * 0.62, N.y * 0.5 + 0.5);

  vec3 toBeacon = uBeaconPos.xyz - vWorldPos;
  float bDist = length(toBeacon);
  vec3 beaconGlow = vec3(1.0, 0.62, 0.20) * (1.8 / (1.0 + bDist * bDist * 0.14)) * max(dot(N, normalize(toBeacon)), 0.15);

  vec3 litColor = (linearColor * microBevel) * (ambientLight * aoFactor + sunColor * ndotl * shadowVis * 2.35 + beaconGlow);

  if (matId == 10) {
    vec3 H = normalize(sunDir + V);
    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float spec = pow(max(dot(N, H), 0.0), 96.0) * shadowVis * 1.8;
    float ripple = sin(vWorldPos.x * 2.4 + uCamPos.w * 2.3) * cos(vWorldPos.z * 2.1 - uCamPos.w * 1.8) * 0.03;
    litColor = mix(litColor + vec3(ripple), skyColor * 0.85, clamp(0.26 + fresnel * 0.55, 0.0, 0.82)) + sunColor * spec;
  } else if (matId == 13) {
    vec3 H = normalize(sunDir + V);
    litColor += sunColor * pow(max(dot(N, H), 0.0), 32.0) * shadowVis * 0.65;
  }

  float dist = length(uCamPos.xyz - vWorldPos);
  if (uDebugMode == 1) {
    fragColor = vec4(clamp(N * 0.5 + 0.5, 0.0, 1.0), 1.0);
    return;
  } else if (uDebugMode == 2) {
    fragColor = vec4(vec3(shadowVis), 1.0);
    return;
  } else if (uDebugMode == 3) {
    fragColor = vec4(pow(acesToneMap(ambientLight * 1.45), vec3(1.0 / 2.2)), 1.0);
    return;
  } else if (uDebugMode == 4) {
    fragColor = vec4(vec3(clamp(aoFactor, 0.0, 1.0)), 1.0);
    return;
  } else if (uDebugMode == 5) {
    float h = fract(float(matId) * 0.61803399);
    vec3 mCol = clamp(abs(fract(vec3(h, h + 0.333, h + 0.667)) * 6.0 - 3.0) - 1.0, 0.0, 1.0);
    fragColor = vec4(mCol * (0.55 + 0.45 * ndotl), 1.0);
    return;
  } else if (uDebugMode == 6) {
    float d = 1.0 - clamp(dist / max(18.0, uViewDist), 0.0, 1.0);
    fragColor = vec4(vec3(d), 1.0);
    return;
  }
  float vd = max(18.0, uViewDist);
  float fogStart = vd * 0.48;
  float fogEnd = vd * 1.05;
  float fogT = clamp((dist - fogStart) / max(4.0, fogEnd - fogStart), 0.0, 1.0);
  float fogFactor = fogT * fogT * (3.0 - 2.0 * fogT) * 0.90;
  vec3 finalColor = mix(litColor, horizonColor, fogFactor);

  vec3 mapped = pow(acesToneMap(finalColor * 1.05), vec3(1.0 / 2.2));
  fragColor = vec4(mapped, 1.0);
}`;

const DEBRIS_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNorm;
layout(location = 2) in vec4 aInstPosScale;
layout(location = 3) in vec4 aInstRotMat;
layout(location = 4) in vec4 aInstColorImp;

uniform mat4 uViewProj;
out vec3 vNormal;
out vec3 vColor;
out float vImpact;

vec3 rotXYZ(vec3 v, vec3 r) {
  float cx = cos(r.x), sx = sin(r.x);
  float cy = cos(r.y), sy = sin(r.y);
  float cz = cos(r.z), sz = sin(r.z);
  vec3 p1 = vec3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
  vec3 p2 = vec3(p1.x * cy + p1.z * sy, p1.y, -p1.x * sy + p1.z * cy);
  return vec3(p2.x * cz - p2.y * sz, p2.x * sz + p2.y * cz, p2.z);
}

void main() {
  vec3 wp = aInstPosScale.xyz + rotXYZ(aLocalPos * aInstPosScale.w, aInstRotMat.xyz);
  vNormal = normalize(rotXYZ(aLocalNorm, aInstRotMat.xyz));
  vColor = aInstColorImp.rgb;
  vImpact = aInstColorImp.w;
  gl_Position = uViewProj * vec4(wp, 1.0);
}`;

const DEBRIS_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vColor;
in float vImpact;
out vec4 fragColor;
uniform vec4 uSunDir;

vec3 acesToneMap(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 N = normalize(vNormal);
  float ndotl = max(dot(N, normalize(uSunDir.xyz)), 0.0);
  vec3 sky = mix(vec3(0.20, 0.18, 0.16), vec3(0.42, 0.60, 0.85), N.y * 0.5 + 0.5);
  vec3 linCol = pow(max(vColor, vec3(0.001)), vec3(2.2));
  vec3 col = linCol * (sky * 0.65 + vec3(1.15, 1.02, 0.88) * ndotl * 2.15) + vec3(1.0, 0.65, 0.25) * vImpact * 0.6;
  fragColor = vec4(pow(acesToneMap(col * 1.05), vec3(1.0 / 2.2)), 1.0);
}`;

const LINES_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
uniform mat4 uViewProj;
out vec4 vCol;
void main() {
  vCol = aCol;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const LINES_FS = `#version 300 es
precision highp float;
in vec4 vCol;
out vec4 fragColor;
void main() {
  fragColor = vCol;
}`;

interface GlChunkSlot {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  vertexCount: number;
  cx: number;
  cy: number;
  cz: number;
}

interface GlFarSlot {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  vertexCount: number;
  bx: number;
  bz: number;
  tier: number;
}

const MAX_LINE_VERTS = 4096;

function compileProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = gl.createShader(gl.VERTEX_SHADER)!;
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    throw new Error(`VS compile error: ${gl.getShaderInfoLog(vs)}`);
  }
  const fs = gl.createShader(gl.FRAGMENT_SHADER)!;
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    throw new Error(`FS compile error: ${gl.getShaderInfoLog(fs)}`);
  }
  const prog = gl.createProgram()!;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    throw new Error(`Program link error: ${gl.getProgramInfoLog(prog)}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return prog;
}

export class WebGlStrataRenderer implements StrataRenderer {
  public readonly backend = 'WebGL2 (Vertex-RT Fallback)' as const;
  public readonly gpuLabel: string;
  public readonly isSoftware: boolean;
  public readonly needsCpuShadowBake = true;

  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private width = 1;
  private height = 1;

  private skyProg: WebGLProgram;
  private voxelProg: WebGLProgram;
  private debrisProg: WebGLProgram;
  private linesProg: WebGLProgram;

  private skyVao: WebGLVertexArrayObject;
  private chunks: GlChunkSlot[];
  private farBlocks = new Map<string, GlFarSlot>();
  private debrisVao: WebGLVertexArrayObject;
  private debrisInstVbo: WebGLBuffer;
  private debrisCubeVbo: WebGLBuffer;
  private linesVao: WebGLVertexArrayObject;
  private linesVbo: WebGLBuffer;

  private projMat = new Float32Array(16);
  private viewMat = new Float32Array(16);
  private vpMat = new Float32Array(16);
  private invVpMat = new Float32Array(16);
  private lineScratch = new Float32Array(MAX_LINE_VERTS * 7);

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      powerPreference: 'high-performance',
      alpha: false,
      depth: true,
    });
    if (!gl) {
      throw new Error('Neither WebGPU nor WebGL2 is supported by this browser.');
    }
    this.gl = gl;

    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const rendererStr = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    this.gpuLabel = rendererStr || 'WebGL2 Renderer';
    this.isSoftware = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(rendererStr);

    this.skyProg = compileProgram(gl, SKY_VS, SKY_FS);
    this.voxelProg = compileProgram(gl, VOXEL_VS, VOXEL_FS);
    this.debrisProg = compileProgram(gl, DEBRIS_VS, DEBRIS_FS);
    this.linesProg = compileProgram(gl, LINES_VS, LINES_FS);

    this.skyVao = gl.createVertexArray()!;

    // 576 3D octree brick VAOs (8x9x8 toroidal slots)
    this.chunks = Array.from({ length: 576 }, () => {
      const vao = gl.createVertexArray()!;
      const vbo = gl.createBuffer()!;
      gl.bindVertexArray(vao);
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 48, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 48, 16);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 48, 32);
      return { vao, vbo, vertexCount: 0, cx: 0, cy: 0, cz: 0 };
    });

    // Instanced debris VAO
    this.debrisVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.debrisVao);
    this.debrisCubeVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.debrisCubeVbo);
    gl.bufferData(gl.ARRAY_BUFFER, createUnitCubeGeometry(), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);

    this.debrisInstVbo = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.debrisInstVbo);
    gl.bufferData(gl.ARRAY_BUFFER, (512 + 1024) * 16 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 64, 0);
    gl.vertexAttribDivisor(2, 1);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 4, gl.FLOAT, false, 64, 16);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 4, gl.FLOAT, false, 64, 32);
    gl.vertexAttribDivisor(4, 1);

    // Lines VAO
    this.linesVao = gl.createVertexArray()!;
    this.linesVbo = gl.createBuffer()!;
    gl.bindVertexArray(this.linesVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.linesVbo);
    gl.bufferData(gl.ARRAY_BUFFER, MAX_LINE_VERTS * 7 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);
    gl.bindVertexArray(null);
  }

  public resize(cssWidth: number, cssHeight: number, resolutionScale: number): void {
    const dpr = this.isSoftware ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    const scale = this.isSoftware ? Math.min(resolutionScale, 1.0) : resolutionScale;
    const w = Math.max(2, Math.floor(cssWidth * dpr * scale));
    const h = Math.max(2, Math.floor(cssHeight * dpr * scale));
    if (w === this.width && h === this.height) return;
    this.width = w;
    this.height = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.gl.viewport(0, 0, w, h);
  }

  public uploadVoxelGrid(_voxels: Uint8Array): void {
    // WebGL2 fallback uses Rust WASM worker-baked DDA ray-traced sun shadows (zero textures!)
  }

  public uploadChunkMeshes(chunks: ChunkMeshResult[]): void {
    const gl = this.gl;
    for (const c of chunks) {
      const idx = c.slot;
      if (idx < 0 || idx >= this.chunks.length) continue;
      const slot = this.chunks[idx];
      slot.cx = c.cx;
      slot.cy = c.cy ?? 0;
      slot.cz = c.cz;
      slot.vertexCount = c.vertexCount;
      gl.bindBuffer(gl.ARRAY_BUFFER, slot.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, c.data, gl.DYNAMIC_DRAW);
    }
  }

  public uploadFarBlockMeshes(blocks: FarBlockMeshResult[], keepKeys: Set<string>): void {
    const gl = this.gl;
    for (const [k, entry] of this.farBlocks) {
      if (!keepKeys.has(k)) {
        gl.deleteVertexArray(entry.vao);
        gl.deleteBuffer(entry.vbo);
        this.farBlocks.delete(k);
      }
    }
    for (const b of blocks) {
      if (!keepKeys.has(b.key)) continue;
      let entry = this.farBlocks.get(b.key);
      if (!entry) {
        const vao = gl.createVertexArray()!;
        const vbo = gl.createBuffer()!;
        gl.bindVertexArray(vao);
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 48, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 48, 16);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 48, 32);
        gl.bindVertexArray(null);
        entry = { vao, vbo, vertexCount: 0, bx: b.bx, bz: b.bz, tier: b.tier };
        this.farBlocks.set(b.key, entry);
      }
      entry.bx = b.bx;
      entry.bz = b.bz;
      entry.tier = b.tier;
      entry.vertexCount = b.vertexCount;
      gl.bindBuffer(gl.ARRAY_BUFFER, entry.vbo);
      gl.bufferData(gl.ARRAY_BUFFER, b.data, gl.DYNAMIC_DRAW);
    }
  }

  public render(frame: RenderFrameInput): void {
    const gl = this.gl;
    const aspect = this.width / Math.max(1, this.height);
    const fovRad = (frame.settings.fov * Math.PI) / 180;

    const viewDist = Math.max(18, frame.settings.viewDistance);
    const farPlane = Math.max(260.0, (viewDist + Math.max(0, frame.eyeY - 20) * 2.0) * 1.45);
    mat4Perspective(this.projMat, fovRad, aspect, 0.12, farPlane, false);
    mat4LookAt(
      this.viewMat,
      frame.eyeX, frame.eyeY, frame.eyeZ,
      frame.targetX, frame.targetY, frame.targetZ,
    );
    mat4Multiply(this.vpMat, this.projMat, this.viewMat);
    mat4Invert(this.invVpMat, this.vpMat);

    const aoStrength = frame.settings.aoStrength;
    const skyDetail = frame.settings.skyDetail;

    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(0.62, 0.76, 0.88, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Procedural Sky
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.skyProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.skyProg, 'uInvViewProj'), false, this.invVpMat);
    gl.uniform4f(gl.getUniformLocation(this.skyProg, 'uSunDir'), frame.sunDir[0], frame.sunDir[1], frame.sunDir[2], skyDetail);
    gl.uniform4f(gl.getUniformLocation(this.skyProg, 'uCamPos'), frame.eyeX, frame.eyeY, frame.eyeZ, frame.time);
    gl.bindVertexArray(this.skyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 2. Voxel World
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.useProgram(this.voxelProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(this.voxelProg, 'uViewProj'), false, this.vpMat);
    gl.uniform4f(gl.getUniformLocation(this.voxelProg, 'uCamPos'), frame.eyeX, frame.eyeY, frame.eyeZ, frame.time);
    gl.uniform4f(gl.getUniformLocation(this.voxelProg, 'uSunDir'), frame.sunDir[0], frame.sunDir[1], frame.sunDir[2], frame.settings.rtShadowDistance);
    gl.uniform4f(
      gl.getUniformLocation(this.voxelProg, 'uRtParams'),
      frame.settings.rtShadowSamples,
      frame.settings.rtGiRays,
      aoStrength,
      skyDetail,
    );
    gl.uniform4f(
      gl.getUniformLocation(this.voxelProg, 'uBeaconPos'),
      frame.beaconPos[0], frame.beaconPos[1], frame.beaconPos[2], frame.settings.surfaceDetail,
    );
    gl.uniform1i(
      gl.getUniformLocation(this.voxelProg, 'uDebugMode'),
      DEBUG_RENDER_MODE_INDEX[frame.settings.debugRenderMode] ?? 0,
    );
    gl.uniform1f(gl.getUniformLocation(this.voxelProg, 'uViewDist'), viewDist);
    gl.uniform2f(gl.getUniformLocation(this.voxelProg, 'uWorldOrigin'), frame.worldOriginM[0], frame.worldOriginM[1]);

    const nearCullR = viewDist + 8.0;
    for (const c of this.chunks) {
      if (c.vertexCount > 0) {
        const d3 = Math.hypot(
          c.cx * 3.2 + 1.6 - frame.eyeX,
          c.cy * 3.2 + 1.6 - frame.eyeY,
          c.cz * 3.2 + 1.6 - frame.eyeZ,
        );
        if (d3 <= nearCullR) {
          gl.bindVertexArray(c.vao);
          gl.drawArrays(gl.TRIANGLES, 0, c.vertexCount);
        }
      }
    }
    if (frame.settings.farHorizonEnabled && this.farBlocks.size > 0) {
      const farCullR = viewDist + 64.0;
      for (const fb of this.farBlocks.values()) {
        if (fb.vertexCount > 0) {
          const span = fb.tier >= 2 ? 64 : 32;
          const d = Math.hypot(fb.bx * span + span * 0.5 - frame.eyeX, fb.bz * span + span * 0.5 - frame.eyeZ);
          if (d <= farCullR) {
            gl.bindVertexArray(fb.vao);
            gl.drawArrays(gl.TRIANGLES, 0, fb.vertexCount);
          }
        }
      }
    }

    // 3. Instanced Physics Debris & Zero-Texture Particles
    const debrisCount = Math.min(512, frame.debrisCount);
    const particlesCount = Math.min(1024, frame.particlesCount);
    const totalInstances = debrisCount + particlesCount;
    if (totalInstances > 0) {
      gl.useProgram(this.debrisProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.debrisProg, 'uViewProj'), false, this.vpMat);
      gl.uniform4f(gl.getUniformLocation(this.debrisProg, 'uSunDir'), frame.sunDir[0], frame.sunDir[1], frame.sunDir[2], 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.debrisInstVbo);
      if (debrisCount > 0) {
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, frame.debrisData.subarray(0, debrisCount * 16));
      }
      if (particlesCount > 0) {
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          debrisCount * 16 * 4,
          frame.particlesData.subarray(0, particlesCount * 16),
        );
      }
      gl.bindVertexArray(this.debrisVao);
      gl.drawArraysInstanced(gl.TRIANGLES, 0, 36, totalInstances);
    }

    // 4. Overlay Lines (Voxel Highlight + Beacon + Audio Rays + Chunk/City/Physics Debug)
    const lineVerts = buildOverlayLines(this.lineScratch, {
      targetVoxel: frame.targetVoxel,
      beaconPos: frame.beaconPos,
      audioVisSegments: frame.audioVisSegments,
      showAudioVis: frame.showAudioVis,
      showChunkBounds: frame.showChunkBounds,
      showCityBlocks: frame.showCityBlocks,
      showPhysicsBoxes: frame.showPhysicsBoxes,
      originCx: frame.originCx,
      originCz: frame.originCz,
      chunkLods: frame.chunkLods,
      debrisData: frame.debrisData,
      debrisCount,
    });
    if (lineVerts > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(this.linesProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.linesProg, 'uViewProj'), false, this.vpMat);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.linesVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.lineScratch.subarray(0, lineVerts * 7));
      gl.bindVertexArray(this.linesVao);
      gl.drawArrays(gl.LINES, 0, lineVerts);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    gl.bindVertexArray(null);
  }

  public scheduleNextFrame(cb: () => void): number {
    if (!this.isSoftware) {
      return requestAnimationFrame(cb);
    }
    // Software WebGL (SwiftShader) pacing: wait for fenceSync completion then pause 80ms
    const gl = this.gl;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    let timerId = 0;
    const poll = () => {
      const status = sync ? gl.getSyncParameter(sync, gl.SYNC_STATUS) : gl.SIGNALED;
      if (status === gl.UNSIGNALED) {
        timerId = window.setTimeout(poll, 5);
      } else {
        if (sync) gl.deleteSync(sync);
        timerId = window.setTimeout(cb, 80);
      }
    };
    timerId = window.setTimeout(poll, 5);
    return timerId;
  }

  public cancelScheduledFrame(handle: number): void {
    if (this.isSoftware) {
      window.clearTimeout(handle);
    } else {
      cancelAnimationFrame(handle);
    }
  }

  public dispose(): void {
    const gl = this.gl;
    gl.deleteProgram(this.skyProg);
    gl.deleteProgram(this.voxelProg);
    gl.deleteProgram(this.debrisProg);
    gl.deleteProgram(this.linesProg);
    gl.deleteVertexArray(this.skyVao);
    for (const c of this.chunks) {
      gl.deleteVertexArray(c.vao);
      gl.deleteBuffer(c.vbo);
    }
    for (const fb of this.farBlocks.values()) {
      gl.deleteVertexArray(fb.vao);
      gl.deleteBuffer(fb.vbo);
    }
    this.farBlocks.clear();
    gl.deleteVertexArray(this.debrisVao);
    gl.deleteBuffer(this.debrisCubeVbo);
    gl.deleteBuffer(this.debrisInstVbo);
    gl.deleteVertexArray(this.linesVao);
    gl.deleteBuffer(this.linesVbo);
  }
}
