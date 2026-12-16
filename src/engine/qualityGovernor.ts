// Continuous FPS-Target Dynamic Quality Governor with Per-Feature Priority Weighting
// Uses strict slew-rate limiting, median-gated overshoot prevention, and a learned adaptive ceiling
// so quality converges smoothly and holds steady at the hardware's sustainable point without sawtooth hunting.

import {
  PRIORITY_WEIGHTS,
  type DynamicQualityState,
  type EngineSettings,
  type LodCurveMode,
  type LodLevel,
  type QualityFeatureKey,
  type QualityPriorities,
} from './settings';

const FEATURE_KEYS: readonly QualityFeatureKey[] = [
  'lighting',
  'geometry',
  'audio',
  'particles',
  'resolution',
];

export function computePriorityWeightedLevels(
  masterBudget: number,
  priorities: QualityPriorities,
): Record<QualityFeatureKey, number> {
  const m = Math.max(0.0, Math.min(1.0, masterBudget));
  let weightSum = 0;
  for (const key of FEATURE_KEYS) {
    weightSum += PRIORITY_WEIGHTS[priorities[key]];
  }
  const meanWeight = weightSum / FEATURE_KEYS.length;

  const levels = {} as Record<QualityFeatureKey, number>;
  for (const key of FEATURE_KEYS) {
    const relWeight = PRIORITY_WEIGHTS[priorities[key]] / meanWeight;
    // Features prioritized above the group mean keep a protected quality floor even under extreme load
    const floor = relWeight > 1.0 ? Math.min(0.62, (relWeight - 1.0) * 0.28) : 0.0;
    if (m <= 0.0001) {
      levels[key] = floor;
    } else if (m >= 0.9999) {
      levels[key] = 1;
    } else {
      // Higher priority -> smaller exponent + protected floor -> stays sharp while lower priorities scale down first
      const curved = Math.pow(m, 1 / relWeight);
      levels[key] = Math.max(0, Math.min(1, floor + (1 - floor) * curved));
    }
  }
  return levels;
}

/**
 * Maps a continuous lodQuality (0..1), chunk distance (meters), and user LOD options into a
 * 6-tier 10cm micro-voxel LOD (0..5):
 *   LOD 0 = 10 cm (0.1m) | LOD 1 = 20 cm (0.2m) | LOD 2 = 40 cm (0.4m)
 *   LOD 3 = 80 cm (0.8m) | LOD 4 = 1.6 m        | LOD 5 = 3.2 m
 */
export function computeChunkLodForDistance(
  distance: number,
  lodQuality: number,
  minLod: 0 | 1 | 2 | 3 = 0,
  maxLod: 1 | 2 | 3 | 4 | 5 = 5,
  lodCurve: LodCurveMode = 'balanced',
): LodLevel {
  const q = Math.max(0, Math.min(1, lodQuality));
  const lo = Math.max(0, Math.min(3, minLod));
  const hi = Math.max(lo, Math.min(5, maxLod));

  if (q >= 0.98 && lodCurve === 'ultra_near') {
    return lo as LodLevel;
  }

  const curveScale =
    lodCurve === 'performance'
      ? 0.65
      : lodCurve === 'quality'
        ? 1.38
        : lodCurve === 'ultra_near'
          ? 1.75
          : 1.0;

  const dEff = distance / curveScale;

  // Immediate foreground chunks (<= 5.5m) stay crisp (<= LOD 1 / 20cm) so camera & 10cm editing never clip
  if (distance <= 5.5) {
    const near = q >= 0.16 ? 0 : 1;
    return Math.max(lo, Math.min(hi, near)) as LodLevel;
  }

  const r0 = Math.max(3.2, 3.2 + q * 6.4); // 10 cm core radius (3.2m..9.6m -> smooth ramp toward portal edge!)
  const r1 = r0 + 2.6 + q * 4.4;           // 20 cm ring
  const r2 = r1 + 3.0 + q * 5.0;           // 40 cm ring
  const r3 = r2 + 3.5 + q * 6.0;           // 80 cm ring
  const r4 = r3 + 4.5 + q * 7.0;           // 1.6 m ring

  let raw: number;
  if (dEff <= r0) raw = 0;
  else if (dEff <= r1) raw = 1;
  else if (dEff <= r2) raw = 2;
  else if (dEff <= r3) raw = 3;
  else if (dEff <= r4) raw = 4;
  else raw = 5;

  return Math.max(lo, Math.min(hi, raw)) as LodLevel;
}

export class DynamicQualityGovernor {
  // Start at a laptop-friendly budget (35%) so integrated GPUs boot smoothly; fast GPUs ramp up cleanly
  private masterBudget = 0.35;
  private smoothedFrameMs = 16.67;
  private recentFrames: [number, number, number] = [16.67, 16.67, 16.67];
  private recentIdx = 0;
  private status: DynamicQualityState['status'] = 'holding';
  private levels: Record<QualityFeatureKey, number> = {
    lighting: 0.35,
    geometry: 0.35,
    audio: 0.35,
    particles: 0.35,
    resolution: 0.35,
  };

  // Stability & anti-oscillation state
  private warmupFrames = 3;
  private transientIgnoreFrames = 0;
  private softCeiling = 1.0;
  private probeCooldownFrames = 0;
  private stableHeadroomFrames = 0;
  private lastDir: -1 | 0 | 1 = 0;
  private peakBeforeDrop = 0.35;
  private reversalCount = 0;
  private lastTargetKey = '';

  public reset(initialBudget = 0.35): void {
    this.masterBudget = Math.max(0, Math.min(1, initialBudget));
    this.smoothedFrameMs = 16.67;
    this.recentFrames = [16.67, 16.67, 16.67];
    this.recentIdx = 0;
    this.status = 'holding';
    this.warmupFrames = 3;
    this.transientIgnoreFrames = 0;
    this.softCeiling = 1.0;
    this.probeCooldownFrames = 0;
    this.stableHeadroomFrames = 0;
    this.lastDir = 0;
    this.peakBeforeDrop = this.masterBudget;
    this.reversalCount = 0;
  }

  /**
   * Call after transient one-shot work (e.g. canvas depth-texture resize or chunk mesh upload)
   * so a 1-frame reallocation hitch does not trigger a panic quality drop.
   */
  public notifyTransientWork(frames = 2): void {
    this.transientIgnoreFrames = Math.max(this.transientIgnoreFrames, frames);
  }

  /**
   * Advances the continuous control loop for one rendered frame.
   * Returns the effective EngineSettings to apply this frame plus live governor telemetry.
   */
  public step(
    rawFrameMs: number,
    userSettings: EngineSettings,
  ): { effective: EngineSettings; state: DynamicQualityState } {
    // If user changed FPS target or feature priorities, immediately clear learned ceiling to seek new equilibrium
    const targetKey = `${userSettings.targetFps}_${userSettings.priorities.lighting}_${userSettings.priorities.geometry}_${userSettings.priorities.audio}_${userSettings.priorities.particles}_${userSettings.priorities.resolution}`;
    if (this.lastTargetKey && this.lastTargetKey !== targetKey) {
      this.softCeiling = 1.0;
      this.probeCooldownFrames = 0;
      this.stableHeadroomFrames = 0;
      this.reversalCount = 0;
      this.lastDir = 0;
    }
    this.lastTargetKey = targetKey;

    const sampleMs = Math.max(2.0, Math.min(250.0, rawFrameMs));
    this.recentFrames[this.recentIdx] = sampleMs;
    this.recentIdx = (this.recentIdx + 1) % 3;

    // Median-of-3 rejects single-frame stalls (screenshot, GC, tab focus) while detecting sustained load immediately
    const a = this.recentFrames[0];
    const b = this.recentFrames[1];
    const c = this.recentFrames[2];
    const medianMs = Math.max(Math.min(a, b), Math.min(Math.max(a, b), c));

    // Smooth EMA that tracks downward recovery quickly once median recovers (prevents tail overshoot)
    const alpha = medianMs < this.smoothedFrameMs ? 0.25 : 0.20;
    this.smoothedFrameMs = this.smoothedFrameMs + alpha * (medianMs - this.smoothedFrameMs);
    const smoothedFps = Math.round(1000 / Math.max(1, this.smoothedFrameMs));
    const targetFrameMs = 1000 / Math.max(20, Math.min(165, userSettings.targetFps));

    if (userSettings.qualityMode === 'manual') {
      this.status = 'manual';
      const manualLevels: Record<QualityFeatureKey, number> = {
        lighting: Math.max(
          0,
          Math.min(1, (userSettings.rtShadowSamples + userSettings.rtGiRays) / 16),
        ),
        geometry: userSettings.lodQuality,
        audio:
          userSettings.audioPreset === 'off'
            ? 0
            : Math.max(0, Math.min(1, (userSettings.audioRayCount - 8) / 248)),
        particles: userSettings.particleQuality,
        resolution: Math.max(0, Math.min(1, (userSettings.resolutionScale - 0.35) / 1.15)),
      };
      this.levels = manualLevels;
      return {
        effective: userSettings,
        state: {
          masterBudget:
            (manualLevels.lighting +
              manualLevels.geometry +
              manualLevels.audio +
              manualLevels.particles +
              manualLevels.resolution) /
            5,
          levels: manualLevels,
          smoothedFps,
          smoothedFrameMs: this.smoothedFrameMs,
          targetFrameMs,
          status: 'manual',
        },
      };
    }

    if (this.warmupFrames > 0) {
      this.warmupFrames--;
    } else if (this.transientIgnoreFrames > 0) {
      this.transientIgnoreFrames--;
    } else {
      if (this.probeCooldownFrames > 0) {
        this.probeCooldownFrames--;
      }

      const upperBand = targetFrameMs * 1.08; // +8% tolerance above target frame time
      const lowerBand = targetFrameMs * 0.88; // -12% headroom before scaling up

      // Gate downward scaling on BOTH smoothed AND live medianMs so we NEVER overshoot past recovery!
      const tooSlow = this.smoothedFrameMs > upperBand && medianMs > targetFrameMs * 1.05;
      const hasHeadroom = this.smoothedFrameMs < lowerBand && medianMs < targetFrameMs * 0.92;

      if (tooSlow) {
        this.stableHeadroomFrames = 0;

        // If we were previously climbing and hit a GPU cliff, learn the sustainable ceiling right below it!
        if (this.lastDir === 1) {
          this.reversalCount = Math.min(6, this.reversalCount + 1);
          const learned = Math.max(0.0, this.peakBeforeDrop - 0.015);
          this.softCeiling = Math.min(this.softCeiling, learned);
          // Exponentially damped cooldown before probing above softCeiling again (1.5s .. 5s)
          this.probeCooldownFrames = Math.min(320, 75 * this.reversalCount);
        }

        // Strict per-frame slew-rate cap (max 1.5% drop/frame -> NEVER slams 25% -> 0% in one go!)
        const errRatio = Math.min(2.0, (medianMs - targetFrameMs) / targetFrameMs);
        const stepDown = Math.min(0.015, 0.0025 + errRatio * 0.006);
        this.masterBudget = Math.max(0.0, this.masterBudget - stepDown);
        // Also pull ceiling down if sustained load persists well below previous ceiling
        if (this.masterBudget < this.softCeiling - 0.04) {
          this.softCeiling = Math.max(0.0, this.masterBudget + 0.02);
        }
        this.lastDir = -1;
        this.status = this.masterBudget > 0.005 ? 'scaling_down' : 'holding';
      } else if (hasHeadroom) {
        this.stableHeadroomFrames++;

        // If scene genuinely became much lighter for > 2s after cooldown, gently relax the ceiling upward
        if (
          this.probeCooldownFrames === 0 &&
          this.stableHeadroomFrames > 90 &&
          medianMs < targetFrameMs * 0.78 &&
          this.softCeiling < 1.0
        ) {
          this.softCeiling = Math.min(1.0, this.softCeiling + 0.0012);
        }

        if (this.masterBudget < this.softCeiling - 0.002) {
          const headroom = Math.min(1.0, (targetFrameMs - medianMs) / targetFrameMs);
          // Smooth, bounded upward ramp (max 0.45% per frame; slower when near learned ceiling)
          const distToCeil = Math.max(0, this.softCeiling - this.masterBudget);
          const baseUp = Math.min(0.0045, 0.0008 + headroom * 0.0036);
          const stepUp = Math.min(baseUp, distToCeil);
          this.masterBudget = Math.min(this.softCeiling, this.masterBudget + stepUp);
          this.peakBeforeDrop = this.masterBudget;
          this.lastDir = 1;
          this.status = this.masterBudget < 0.995 ? 'scaling_up' : 'holding';
        } else {
          // Resting cleanly at the learned stable ceiling!
          this.status = 'holding';
        }
      } else {
        // Inside the stable deadband around target FPS -> hold rock-steady!
        this.stableHeadroomFrames = Math.max(0, this.stableHeadroomFrames - 1);
        this.status = 'holding';
      }
    }

    const levels = computePriorityWeightedLevels(this.masterBudget, userSettings.priorities);
    this.levels = levels;

    const effective = applyDynamicLevelsToSettings(userSettings, levels);

    return {
      effective,
      state: {
        masterBudget: this.masterBudget,
        levels,
        smoothedFps,
        smoothedFrameMs: this.smoothedFrameMs,
        targetFrameMs,
        status: this.status,
      },
    };
  }

  public getState(userSettings: EngineSettings): DynamicQualityState {
    const targetFrameMs = 1000 / Math.max(20, Math.min(165, userSettings.targetFps));
    return {
      masterBudget: this.masterBudget,
      levels: { ...this.levels },
      smoothedFps: Math.round(1000 / Math.max(1, this.smoothedFrameMs)),
      smoothedFrameMs: this.smoothedFrameMs,
      targetFrameMs,
      status: userSettings.qualityMode === 'manual' ? 'manual' : this.status,
    };
  }
}

export function applyDynamicLevelsToSettings(
  base: EngineSettings,
  levels: Record<QualityFeatureKey, number>,
): EngineSettings {
  const qL = levels.lighting;
  const qG = levels.geometry;
  const qA = levels.audio;
  const qP = levels.particles;
  const qR = levels.resolution;

  // Smoothly staged Ray-Traced Lighting & Shadows with zero abrupt low-end GPU cliff:
  // 0.00..0.22: AO + Sky detail ramp cleanly at 0 rays/px
  // 0.22..0.52: 1 shadow ray enters with short DDA step count & distance (10m -> 46m)
  // 0.52..1.00: Soft shadow samples (1 -> 8) + GI bounce rays (0 -> 8) + RT contact AO (1 -> 2)
  const rtShadowSamples =
    qL < 0.22
      ? 0
      : qL < 0.52
        ? Number(((qL - 0.22) / 0.30).toFixed(2))
        : Number((1.0 + Math.pow((qL - 0.52) / 0.48, 1.35) * 7.0).toFixed(2));
  const rtGiRays =
    qL < 0.42
      ? 0
      : Number((Math.pow((qL - 0.42) / 0.58, 1.45) * 8.0).toFixed(2));
  const rtShadowDistance = Math.round(12 + qL * 84);
  const aoStrength = Number((qL * 2.0).toFixed(2));
  const aoMode = aoStrength < 0.08 ? 'off' : aoStrength < 1.25 ? 'vertex' : 'raytraced';
  const skyDetail = Number(qL.toFixed(2));
  const skyQuality = skyDetail >= 0.35 ? 'physical' : 'fast';

  // Continuous Geometry, View Distance (24m..480m) & 6-Tier 10cm LOD + Surface Nets
  const lodQuality = Number(qG.toFixed(3));
  const viewDistance = Math.round(24 + Math.pow(qG, 1.35) * 456);
  const minLod: 0 | 1 | 2 | 3 = qG >= 0.32 ? 0 : qG >= 0.12 ? 1 : 2;
  const maxLod: 1 | 2 | 3 | 4 | 5 = qG >= 0.85 ? 2 : qG >= 0.55 ? 3 : qG >= 0.25 ? 4 : 5;
  const lodCurve: LodCurveMode = qG >= 0.78 ? 'quality' : qG >= 0.22 ? 'balanced' : 'performance';
  const farHorizonEnabled = viewDistance > 28;
  // Keep natural organic terrain smoothing active (0.55..1.0) across normal budgets; drop to pure cubic only at extreme 0% emergency load
  const terrainSmooth = qG < 0.04 ? 0.0 : Number(Math.min(1.0, 0.55 + qG * 0.55).toFixed(2));
  // Continuous WGSL surface detail (procedural micro-normals, neighbor bevels, material blending)
  const surfaceDetail = Number(Math.min(1.0, Math.pow(qL, 0.72)).toFixed(2));

  // Continuous Particles & Generous Physics Debris (never starve physical debris below 128!)
  const particleQuality = Number(qP.toFixed(3));
  const debrisCap = Math.round(128 + qP * (512 - 128));
  const particleBudget = Math.round(qP * 1024);

  // Continuous Render Resolution Scale (0.45 .. 1.25)
  const resolutionScale = Number((0.45 + qR * 0.80).toFixed(2));

  // Continuous Ray-Traced Audio (unless user explicitly turned RT audio Off)
  const audioOff = base.audioPreset === 'off';
  const audioRayCount = audioOff ? 8 : Math.round(8 + Math.pow(qA, 1.35) * 248);
  const audioMaxBounces = audioOff ? 1 : Math.max(1, Math.min(6, Math.round(1 + qA * 5)));
  const audioEarlyTaps = audioOff ? 0 : Math.max(0, Math.min(6, Math.round(qA * 6)));
  const audioTraceIntervalMs = audioOff ? 650 : Math.round(580 - qA * 440);
  const earlyReflections = !audioOff && qA >= 0.12;
  const dynamicReverb = !audioOff && qA >= 0.22;

  return {
    ...base,
    resolutionScale,
    viewDistance,
    lodQuality,
    minLod,
    maxLod,
    lodCurve,
    farHorizonEnabled,
    terrainSmooth,
    surfaceDetail,
    rtShadowSamples,
    rtGiRays,
    rtShadowDistance,
    aoStrength,
    aoMode,
    skyDetail,
    skyQuality,
    particleQuality,
    debrisCap,
    particleBudget,
    audioRayCount,
    audioMaxBounces,
    audioEarlyTaps,
    audioTraceIntervalMs,
    earlyReflections,
    dynamicReverb,
  };
}
