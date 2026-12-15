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

export interface EngineSettings {
  preset: QualityPresetId;
  // Video & Ray-Traced Lighting
  resolutionScale: number; // 0.5 .. 1.5
  rtShadowSamples: 0 | 1 | 2 | 4 | 8;
  rtGiRays: 0 | 2 | 4 | 8;
  rtShadowDistance: number; // 16 .. 96
  aoMode: AoMode;
  skyQuality: SkyQuality;
  debrisCap: number; // 32 .. 512
  sunElevation: number; // 12 .. 78 degrees
  sunAzimuth: number; // 0 .. 360 degrees
  fov: number; // 55 .. 100 degrees
  workerThreads: number; // 1 .. 8
  // Ray-Traced Audio
  audioPreset: AudioPresetId;
  audioRayCount: number; // 8 .. 256
  audioMaxBounces: number; // 1 .. 6
  earlyReflections: boolean;
  dynamicReverb: boolean;
  visualizeAudioRays: boolean;
  masterVolume: number; // 0 .. 1
  muted: boolean;
}

export const QUALITY_PRESETS: Record<
  Exclude<QualityPresetId, 'custom'>,
  Omit<EngineSettings, 'preset' | 'sunElevation' | 'sunAzimuth' | 'fov' | 'workerThreads' | 'visualizeAudioRays' | 'masterVolume' | 'muted'>
> = {
  extreme_perf: {
    resolutionScale: 0.65,
    rtShadowSamples: 0,
    rtGiRays: 0,
    rtShadowDistance: 24,
    aoMode: 'off',
    skyQuality: 'fast',
    debrisCap: 48,
    audioPreset: 'fast',
    audioRayCount: 16,
    audioMaxBounces: 1,
    earlyReflections: false,
    dynamicReverb: false,
  },
  low: {
    resolutionScale: 0.8,
    rtShadowSamples: 1,
    rtGiRays: 0,
    rtShadowDistance: 36,
    aoMode: 'vertex',
    skyQuality: 'fast',
    debrisCap: 112,
    audioPreset: 'fast',
    audioRayCount: 24,
    audioMaxBounces: 2,
    earlyReflections: true,
    dynamicReverb: false,
  },
  medium: {
    resolutionScale: 1.0,
    rtShadowSamples: 2,
    rtGiRays: 2,
    rtShadowDistance: 56,
    aoMode: 'vertex',
    skyQuality: 'physical',
    debrisCap: 224,
    audioPreset: 'balanced',
    audioRayCount: 64,
    audioMaxBounces: 3,
    earlyReflections: true,
    dynamicReverb: true,
  },
  high: {
    resolutionScale: 1.0,
    rtShadowSamples: 4,
    rtGiRays: 4,
    rtShadowDistance: 76,
    aoMode: 'raytraced',
    skyQuality: 'physical',
    debrisCap: 352,
    audioPreset: 'balanced',
    audioRayCount: 128,
    audioMaxBounces: 4,
    earlyReflections: true,
    dynamicReverb: true,
  },
  extreme_quality: {
    resolutionScale: 1.25,
    rtShadowSamples: 8,
    rtGiRays: 8,
    rtShadowDistance: 96,
    aoMode: 'raytraced',
    skyQuality: 'physical',
    debrisCap: 512,
    audioPreset: 'studio',
    audioRayCount: 256,
    audioMaxBounces: 6,
    earlyReflections: true,
    dynamicReverb: true,
  },
};

export const AUDIO_PRESETS: Record<
  AudioPresetId,
  Pick<EngineSettings, 'audioRayCount' | 'audioMaxBounces' | 'earlyReflections' | 'dynamicReverb'>
> = {
  off: { audioRayCount: 8, audioMaxBounces: 1, earlyReflections: false, dynamicReverb: false },
  fast: { audioRayCount: 24, audioMaxBounces: 2, earlyReflections: true, dynamicReverb: false },
  balanced: { audioRayCount: 96, audioMaxBounces: 4, earlyReflections: true, dynamicReverb: true },
  studio: { audioRayCount: 256, audioMaxBounces: 6, earlyReflections: true, dynamicReverb: true },
};

export function createDefaultSettings(hardwareConcurrency = 4): EngineSettings {
  const threads = Math.max(1, Math.min(8, Math.floor(hardwareConcurrency || 4)));
  const base = QUALITY_PRESETS.high;
  return {
    preset: 'high',
    ...base,
    sunElevation: 38,
    sunAzimuth: 135,
    fov: 72,
    workerThreads: threads,
    visualizeAudioRays: false,
    masterVolume: 0.72,
    muted: false,
  };
}

export function applyQualityPreset(
  current: EngineSettings,
  preset: Exclude<QualityPresetId, 'custom'>,
): EngineSettings {
  return {
    ...current,
    ...QUALITY_PRESETS[preset],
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
  if (
    key !== 'sunElevation' &&
    key !== 'sunAzimuth' &&
    key !== 'fov' &&
    key !== 'masterVolume' &&
    key !== 'muted' &&
    key !== 'visualizeAudioRays' &&
    key !== 'workerThreads'
  ) {
    next.preset = detectPresetMatch(next);
  }
  return next;
}

export function detectPresetMatch(settings: EngineSettings): QualityPresetId {
  const keys = Object.keys(QUALITY_PRESETS) as Exclude<QualityPresetId, 'custom'>[];
  for (const k of keys) {
    const p = QUALITY_PRESETS[k];
    if (
      Math.abs(settings.resolutionScale - p.resolutionScale) < 0.01 &&
      settings.rtShadowSamples === p.rtShadowSamples &&
      settings.rtGiRays === p.rtGiRays &&
      settings.rtShadowDistance === p.rtShadowDistance &&
      settings.aoMode === p.aoMode &&
      settings.skyQuality === p.skyQuality &&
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
  const aoRays = settings.aoMode === 'raytraced' ? 2 : 0;
  return {
    gpuRaysPerPixel: settings.rtShadowSamples + settings.rtGiRays + aoRays,
    audioRaySegments:
      settings.audioPreset === 'off' ? 0 : settings.audioRayCount * settings.audioMaxBounces,
  };
}
