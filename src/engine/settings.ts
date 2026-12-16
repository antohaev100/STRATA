export type QualityMode = 'auto_fps' | 'manual';

export type QualityPresetId =
  | 'extreme_perf'
  | 'low'
  | 'medium'
  | 'high'
  | 'extreme_quality'
  | 'custom';

export type AudioPresetId = 'off' | 'fast' | 'balanced' | 'studio';
export type AoMode = 'off' | 'vertex' | 'raytraced';
export type SkyQuality = 'fast' | 'physical';
export type LodLevel = 0 | 1 | 2 | 3 | 4 | 5;
export type LodCurveMode = 'performance' | 'balanced' | 'quality' | 'ultra_near';
export type DebugRenderMode =
  | 'lit'
  | 'normals'
  | 'shadows'
  | 'gi'
  | 'ao'
  | 'materials'
  | 'depth';

export const DEBUG_RENDER_MODE_INDEX: Record<DebugRenderMode, number> = {
  lit: 0,
  normals: 1,
  shadows: 2,
  gi: 3,
  ao: 4,
  materials: 5,
  depth: 6,
};

export type QualityFeatureKey =
  | 'lighting'
  | 'geometry'
  | 'audio'
  | 'particles'
  | 'resolution';

export type PriorityLevel = 'low' | 'normal' | 'high' | 'max';

export const PRIORITY_WEIGHTS: Record<PriorityLevel, number> = {
  low: 0.35,
  normal: 1.0,
  high: 2.0,
  max: 3.5,
};

export interface QualityPriorities {
  lighting: PriorityLevel;
  geometry: PriorityLevel;
  audio: PriorityLevel;
  particles: PriorityLevel;
  resolution: PriorityLevel;
}

export interface DynamicQualityState {
  masterBudget: number; // 0..1 continuous overall quality scalar
  levels: Record<QualityFeatureKey, number>; // 0..1 continuous per-feature quality
  smoothedFps: number;
  smoothedFrameMs: number;
  targetFrameMs: number;
  status: 'holding' | 'scaling_down' | 'scaling_up' | 'manual';
}

export interface EngineSettings {
  // Mode: Dynamic FPS Target vs Manual Control
  qualityMode: QualityMode;
  targetFps: number; // 24 .. 144 FPS
  priorities: QualityPriorities;
  showFps: boolean; // Toggle FPS readout in HUD

  // Manual / Effective Quality Parameters (all continuous!)
  preset: QualityPresetId;
  resolutionScale: number; // 0.35 .. 1.50 continuous
  viewDistance: number; // 20 .. 640 meters continuous (extreme low -> panoramic 640m horizon)
  lodQuality: number; // 0.0 .. 1.0 continuous vertex LOD detail radius
  minLod: 0 | 1 | 2 | 3; // Finest allowed voxel size: 0=10cm, 1=20cm, 2=40cm, 3=80cm
  maxLod: 1 | 2 | 3 | 4 | 5; // Coarsest allowed near-chunk LOD: 1=20cm .. 5=3.2m
  lodCurve: LodCurveMode; // Distance falloff curve for the 6 LOD rings
  farHorizonEnabled: boolean; // Toggle 320m procedural far-horizon clipmap ring
  terrainSmooth: number; // 0.0 .. 1.0 continuous Surface Nets organic terrain smoothing
  surfaceDetail: number; // 0.0 .. 1.0 continuous WGSL micro-normals, bevels & material blending
  rtShadowSamples: number; // 0.0 .. 8.0 continuous fractional rays/px
  rtGiRays: number; // 0.0 .. 8.0 continuous fractional bounce rays/px
  rtShadowDistance: number; // 14 .. 96 meters continuous
  aoStrength: number; // 0.0 .. 2.0 continuous (0=off, 1=vertex AO, 2=RT contact AO)
  aoMode: AoMode; // derived/convenience mirror
  skyDetail: number; // 0.0 .. 1.0 continuous atmospheric detail
  skyQuality: SkyQuality; // derived/convenience mirror
  particleQuality: number; // 0.0 .. 1.0 continuous particle & debris density
  debrisCap: number; // 24 .. 512 active rigid bodies
  particleBudget: number; // 0 .. 1024 active zero-texture particles

  // World & Camera
  sunElevation: number; // 12 .. 78 degrees
  sunAzimuth: number; // 0 .. 360 degrees
  fov: number; // 55 .. 100 degrees
  workerThreads: number; // 1 .. 8

  // Ray-Traced Audio & Procedural Music
  audioPreset: AudioPresetId;
  audioRayCount: number; // 8 .. 256 continuous
  audioMaxBounces: number; // 1 .. 6
  audioEarlyTaps: number; // 0 .. 6 active early reflection taps
  audioTraceIntervalMs: number; // 120 .. 650 ms
  earlyReflections: boolean;
  dynamicReverb: boolean;
  visualizeAudioRays: boolean;
  masterVolume: number; // 0 .. 1
  sfxVolume: number; // 0 .. 1
  musicEnabled: boolean;
  musicVolume: number; // 0 .. 1
  muted: boolean;

  // Debug Visualizations & Telemetry
  debugRenderMode: DebugRenderMode;
  showChunkBounds: boolean;
  showCityBlocks: boolean;
  showPhysicsBoxes: boolean;
  showDebugHud: boolean;
}

type ManualPresetSlice = Pick<
  EngineSettings,
  | 'resolutionScale'
  | 'viewDistance'
  | 'lodQuality'
  | 'minLod'
  | 'maxLod'
  | 'lodCurve'
  | 'farHorizonEnabled'
  | 'terrainSmooth'
  | 'surfaceDetail'
  | 'rtShadowSamples'
  | 'rtGiRays'
  | 'rtShadowDistance'
  | 'aoStrength'
  | 'aoMode'
  | 'skyDetail'
  | 'skyQuality'
  | 'particleQuality'
  | 'debrisCap'
  | 'particleBudget'
  | 'audioPreset'
  | 'audioRayCount'
  | 'audioMaxBounces'
  | 'audioEarlyTaps'
  | 'audioTraceIntervalMs'
  | 'earlyReflections'
  | 'dynamicReverb'
>;

export const QUALITY_PRESETS: Record<Exclude<QualityPresetId, 'custom'>, ManualPresetSlice> = {
  extreme_perf: {
    resolutionScale: 0.6,
    viewDistance: 32,
    lodQuality: 0.18,
    minLod: 2, // 40cm finest for ultra-fast laptops
    maxLod: 5, // up to 3.2m
    lodCurve: 'performance',
    farHorizonEnabled: false,
    terrainSmooth: 0.0,
    surfaceDetail: 0.0,
    rtShadowSamples: 0,
    rtGiRays: 0,
    rtShadowDistance: 22,
    aoStrength: 0,
    aoMode: 'off',
    skyDetail: 0.1,
    skyQuality: 'fast',
    particleQuality: 0.12,
    debrisCap: 128,
    particleBudget: 96,
    audioPreset: 'fast',
    audioRayCount: 16,
    audioMaxBounces: 1,
    audioEarlyTaps: 2,
    audioTraceIntervalMs: 520,
    earlyReflections: false,
    dynamicReverb: false,
  },
  low: {
    resolutionScale: 0.72,
    viewDistance: 80,
    lodQuality: 0.28,
    minLod: 1, // 20cm finest default on integrated laptop GPUs
    maxLod: 5,
    lodCurve: 'balanced',
    farHorizonEnabled: true,
    terrainSmooth: 0.85,
    surfaceDetail: 0.45,
    rtShadowSamples: 1,
    rtGiRays: 0,
    rtShadowDistance: 34,
    aoStrength: 0.85,
    aoMode: 'vertex',
    skyDetail: 0.35,
    skyQuality: 'fast',
    particleQuality: 0.35,
    debrisCap: 224,
    particleBudget: 280,
    audioPreset: 'fast',
    audioRayCount: 24,
    audioMaxBounces: 2,
    audioEarlyTaps: 3,
    audioTraceIntervalMs: 420,
    earlyReflections: true,
    dynamicReverb: false,
  },
  medium: {
    resolutionScale: 0.95,
    viewDistance: 180,
    lodQuality: 0.68,
    minLod: 0, // True 10cm near camera!
    maxLod: 4,
    lodCurve: 'balanced',
    farHorizonEnabled: true,
    terrainSmooth: 0.95,
    surfaceDetail: 0.75,
    rtShadowSamples: 2,
    rtGiRays: 2,
    rtShadowDistance: 56,
    aoStrength: 1.15,
    aoMode: 'vertex',
    skyDetail: 0.7,
    skyQuality: 'physical',
    particleQuality: 0.62,
    debrisCap: 320,
    particleBudget: 540,
    audioPreset: 'balanced',
    audioRayCount: 64,
    audioMaxBounces: 3,
    audioEarlyTaps: 5,
    audioTraceIntervalMs: 280,
    earlyReflections: true,
    dynamicReverb: true,
  },
  high: {
    resolutionScale: 1.0,
    viewDistance: 320,
    lodQuality: 0.88,
    minLod: 0, // True 10cm!
    maxLod: 3,
    lodCurve: 'quality',
    farHorizonEnabled: true,
    terrainSmooth: 1.0,
    surfaceDetail: 0.92,
    rtShadowSamples: 4,
    rtGiRays: 4,
    rtShadowDistance: 76,
    aoStrength: 1.7,
    aoMode: 'raytraced',
    skyDetail: 0.92,
    skyQuality: 'physical',
    particleQuality: 0.82,
    debrisCap: 416,
    particleBudget: 768,
    audioPreset: 'balanced',
    audioRayCount: 128,
    audioMaxBounces: 4,
    audioEarlyTaps: 6,
    audioTraceIntervalMs: 220,
    earlyReflections: true,
    dynamicReverb: true,
  },
  extreme_quality: {
    resolutionScale: 1.25,
    viewDistance: 640,
    lodQuality: 1.0,
    minLod: 0, // Full 10cm micro-voxels!
    maxLod: 2,
    lodCurve: 'ultra_near',
    farHorizonEnabled: true,
    terrainSmooth: 1.0,
    surfaceDetail: 1.0,
    rtShadowSamples: 8,
    rtGiRays: 8,
    rtShadowDistance: 96,
    aoStrength: 2.0,
    aoMode: 'raytraced',
    skyDetail: 1.0,
    skyQuality: 'physical',
    particleQuality: 1.0,
    debrisCap: 512,
    particleBudget: 1024,
    audioPreset: 'studio',
    audioRayCount: 256,
    audioMaxBounces: 6,
    audioEarlyTaps: 6,
    audioTraceIntervalMs: 140,
    earlyReflections: true,
    dynamicReverb: true,
  },
};

export const AUDIO_PRESETS: Record<
  AudioPresetId,
  Pick<
    EngineSettings,
    'audioRayCount' | 'audioMaxBounces' | 'audioEarlyTaps' | 'audioTraceIntervalMs' | 'earlyReflections' | 'dynamicReverb'
  >
> = {
  off: {
    audioRayCount: 8,
    audioMaxBounces: 1,
    audioEarlyTaps: 0,
    audioTraceIntervalMs: 650,
    earlyReflections: false,
    dynamicReverb: false,
  },
  fast: {
    audioRayCount: 24,
    audioMaxBounces: 2,
    audioEarlyTaps: 3,
    audioTraceIntervalMs: 420,
    earlyReflections: true,
    dynamicReverb: false,
  },
  balanced: {
    audioRayCount: 96,
    audioMaxBounces: 4,
    audioEarlyTaps: 6,
    audioTraceIntervalMs: 240,
    earlyReflections: true,
    dynamicReverb: true,
  },
  studio: {
    audioRayCount: 256,
    audioMaxBounces: 6,
    audioEarlyTaps: 6,
    audioTraceIntervalMs: 140,
    earlyReflections: true,
    dynamicReverb: true,
  },
};

export const DEFAULT_PRIORITIES: QualityPriorities = {
  lighting: 'normal',
  geometry: 'normal',
  audio: 'normal',
  particles: 'normal',
  resolution: 'normal',
};

export interface HardwareProbeInput {
  gpuLabel?: string;
  isSoftware?: boolean;
  hardwareConcurrency?: number;
  deviceMemoryGb?: number;
}

/**
 * Picks a safe, hardware-appropriate starting quality preset based on detected GPU/CPU capabilities.
 * Defaults to 'low' on laptops, integrated GPUs, or when GPU info is masked for privacy.
 */
export function detectHardwareStartingPreset(
  hw: HardwareProbeInput,
): Exclude<QualityPresetId, 'custom'> {
  const gpu = (hw.gpuLabel || '').toLowerCase();
  const cores = hw.hardwareConcurrency || 4;
  const mem = hw.deviceMemoryGb;

  if (hw.isSoftware || /swiftshader|llvmpipe|softpipe|basic render|software/.test(gpu)) {
    return 'extreme_perf';
  }

  // Clearly integrated / mobile / laptop low-power GPUs -> start at 'low'
  if (
    !gpu ||
    /intel|uhd|iris|hd graphics|radeon\(tm\) graphics|vega|adreno|mali|powervr|apple gpu/.test(gpu)
  ) {
    return 'low';
  }

  // High-end discrete desktop GPUs
  if (
    /(rtx\s*(30[6-9]0|40[6-9]0|50[6-9]0)|rx\s*(6[7-9]00|7[7-9]00|90[7-9]0)|m[2-4]\s*(pro|max|ultra))/.test(gpu) &&
    cores >= 8 &&
    (mem === undefined || mem >= 8)
  ) {
    return 'high';
  }

  // Mid-range discrete GPUs
  if (/(nvidia|geforce|rtx|gtx|radeon rx|arc\s*a[57]|m[1-4]\b)/.test(gpu)) {
    return cores >= 6 ? 'medium' : 'low';
  }

  return 'low';
}

export function initialBudgetForPreset(preset: Exclude<QualityPresetId, 'custom'>): number {
  switch (preset) {
    case 'extreme_perf':
      return 0.14;
    case 'low':
      return 0.25;
    case 'medium':
      return 0.55;
    case 'high':
      return 0.78;
    case 'extreme_quality':
      return 0.95;
  }
}

export function createDefaultSettings(
  hardwareConcurrency = 4,
  startingPreset: Exclude<QualityPresetId, 'custom'> = 'low',
): EngineSettings {
  const threads = Math.max(1, Math.min(8, Math.floor(hardwareConcurrency || 4)));
  const base = QUALITY_PRESETS[startingPreset];
  return {
    qualityMode: 'auto_fps',
    targetFps: 60,
    priorities: { ...DEFAULT_PRIORITIES },
    showFps: true,
    preset: startingPreset,
    ...base,
    sunElevation: 38,
    sunAzimuth: 135,
    fov: 72,
    workerThreads: threads,
    visualizeAudioRays: false,
    masterVolume: 0.72,
    sfxVolume: 0.85,
    musicEnabled: true,
    musicVolume: 0.52,
    muted: false,
    debugRenderMode: 'lit',
    showChunkBounds: false,
    showCityBlocks: false,
    showPhysicsBoxes: false,
    showDebugHud: false,
  };
}

/**
 * Smoothly hands off from Dynamic FPS Target mode to Manual Control using the live
 * hardware-calibrated effective settings so FPS never crashes when entering Manual mode.
 */
export function switchToManualFromEffective(
  current: EngineSettings,
  effective: EngineSettings,
): EngineSettings {
  const next: EngineSettings = {
    ...current,
    qualityMode: 'manual',
    resolutionScale: effective.resolutionScale,
    viewDistance: effective.viewDistance,
    lodQuality: effective.lodQuality,
    minLod: effective.minLod,
    maxLod: effective.maxLod,
    lodCurve: effective.lodCurve,
    farHorizonEnabled: effective.farHorizonEnabled,
    terrainSmooth: effective.terrainSmooth,
    surfaceDetail: effective.surfaceDetail,
    rtShadowSamples: effective.rtShadowSamples,
    rtGiRays: effective.rtGiRays,
    rtShadowDistance: effective.rtShadowDistance,
    aoStrength: effective.aoStrength,
    aoMode: effective.aoMode,
    skyDetail: effective.skyDetail,
    skyQuality: effective.skyQuality,
    particleQuality: effective.particleQuality,
    debrisCap: effective.debrisCap,
    particleBudget: effective.particleBudget,
    audioRayCount: effective.audioRayCount,
    audioMaxBounces: effective.audioMaxBounces,
    audioEarlyTaps: effective.audioEarlyTaps,
    audioTraceIntervalMs: effective.audioTraceIntervalMs,
    earlyReflections: effective.earlyReflections,
    dynamicReverb: effective.dynamicReverb,
  };
  next.preset = detectPresetMatch(next);
  return next;
}

export function applyQualityPreset(
  current: EngineSettings,
  preset: Exclude<QualityPresetId, 'custom'>,
): EngineSettings {
  return {
    ...current,
    ...QUALITY_PRESETS[preset],
    qualityMode: 'manual',
    preset,
  };
}

export function applyAudioPreset(
  current: EngineSettings,
  audioPreset: AudioPresetId,
): EngineSettings {
  return {
    ...current,
    ...AUDIO_PRESETS[audioPreset],
    audioPreset,
    preset: 'custom',
  };
}

export function updateSettingField<K extends keyof EngineSettings>(
  current: EngineSettings,
  key: K,
  value: EngineSettings[K],
): EngineSettings {
  const next: EngineSettings = {
    ...current,
    [key]: value,
  };

  // Keep synchronized convenience fields consistent
  if (key === 'aoMode') {
    next.aoStrength = value === 'off' ? 0 : value === 'vertex' ? 1.0 : 1.85;
  } else if (key === 'aoStrength') {
    const s = Number(value);
    next.aoMode = s < 0.08 ? 'off' : s < 1.25 ? 'vertex' : 'raytraced';
  } else if (key === 'skyQuality') {
    next.skyDetail = value === 'physical' ? 1.0 : 0.0;
  } else if (key === 'skyDetail') {
    next.skyQuality = Number(value) >= 0.35 ? 'physical' : 'fast';
  } else if (key === 'minLod') {
    const ml = Number(value) as 0 | 1 | 2 | 3;
    if (next.maxLod < ml + 1) {
      next.maxLod = Math.min(5, ml + 1) as 1 | 2 | 3 | 4 | 5;
    }
  } else if (key === 'maxLod') {
    const mx = Number(value) as 1 | 2 | 3 | 4 | 5;
    if (next.minLod > mx - 1) {
      next.minLod = Math.max(0, mx - 1) as 0 | 1 | 2 | 3;
    }
  } else if (key === 'particleQuality') {
    const q = Math.max(0, Math.min(1, Number(value)));
    next.debrisCap = Math.round(128 + q * (512 - 128));
    next.particleBudget = Math.round(q * 1024);
  }

  const nonPresetFields: ReadonlySet<keyof EngineSettings> = new Set([
    'qualityMode',
    'targetFps',
    'priorities',
    'showFps',
    'sunElevation',
    'sunAzimuth',
    'fov',
    'masterVolume',
    'sfxVolume',
    'musicEnabled',
    'musicVolume',
    'muted',
    'visualizeAudioRays',
    'workerThreads',
    'debugRenderMode',
    'showChunkBounds',
    'showCityBlocks',
    'showPhysicsBoxes',
    'showDebugHud',
  ]);
  if (!nonPresetFields.has(key)) {
    next.preset = detectPresetMatch(next);
  }
  return next;
}

export function detectPresetMatch(settings: EngineSettings): QualityPresetId {
  const keys = Object.keys(QUALITY_PRESETS) as Exclude<QualityPresetId, 'custom'>[];
  for (const k of keys) {
    const p = QUALITY_PRESETS[k];
    if (
      Math.abs(settings.resolutionScale - p.resolutionScale) < 0.02 &&
      Math.abs(settings.viewDistance - p.viewDistance) < 6 &&
      Math.abs(settings.lodQuality - p.lodQuality) < 0.03 &&
      Math.abs(settings.terrainSmooth - p.terrainSmooth) < 0.05 &&
      Math.abs(settings.surfaceDetail - p.surfaceDetail) < 0.05 &&
      Math.abs(settings.rtShadowSamples - p.rtShadowSamples) < 0.1 &&
      Math.abs(settings.rtGiRays - p.rtGiRays) < 0.1 &&
      Math.abs(settings.rtShadowDistance - p.rtShadowDistance) < 2 &&
      Math.abs(settings.aoStrength - p.aoStrength) < 0.15 &&
      Math.abs(settings.skyDetail - p.skyDetail) < 0.15 &&
      Math.abs(settings.particleQuality - p.particleQuality) < 0.05 &&
      settings.debrisCap === p.debrisCap
    ) {
      return k;
    }
  }
  return 'custom';
}

export function computeSunDirection(elevationDeg: number, azimuthDeg: number): [number, number, number] {
  const el = (Math.max(5, Math.min(85, elevationDeg)) * Math.PI) / 180;
  const az = (azimuthDeg * Math.PI) / 180;
  const cosEl = Math.cos(el);
  return [
    Math.sin(az) * cosEl,
    Math.sin(el),
    Math.cos(az) * cosEl,
  ];
}

export function estimateRayBudgetPerFrame(settings: EngineSettings): {
  gpuRaysPerPixel: number;
  audioRaySegments: number;
} {
  const aoRays = settings.aoStrength > 1.25 ? 2 * Math.min(1, settings.aoStrength - 1.0) : 0;
  return {
    gpuRaysPerPixel: Number((settings.rtShadowSamples + settings.rtGiRays + aoRays).toFixed(1)),
    audioRaySegments:
      settings.audioPreset === 'off' ? 0 : Math.round(settings.audioRayCount * settings.audioMaxBounces),
  };
}
