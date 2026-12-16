import React, { useState } from 'react';
import type { HudSnapshot } from '../engine/gameController';
import {
  applyAudioPreset,
  applyQualityPreset,
  estimateRayBudgetPerFrame,
  switchToManualFromEffective,
  updateSettingField,
  type AudioPresetId,
  type DebugRenderMode,
  type EngineSettings,
  type LodCurveMode,
  type PriorityLevel,
  type QualityFeatureKey,
  type QualityPresetId,
} from '../engine/settings';

interface SettingsModalProps {
  settings: EngineSettings;
  hud: HudSnapshot;
  onChange: (next: EngineSettings) => void;
  onTestAcousticPing: () => void;
  onRegenerateWorld: () => void;
  onClose: () => void;
}

const PRESET_OPTIONS: Array<{ id: Exclude<QualityPresetId, 'custom'>; label: string }> = [
  { id: 'extreme_perf', label: 'Extreme Perf' },
  { id: 'low', label: 'Low' },
  { id: 'medium', label: 'Medium' },
  { id: 'high', label: 'High' },
  { id: 'extreme_quality', label: 'Extreme Quality' },
];

const AUDIO_OPTIONS: Array<{ id: AudioPresetId; label: string }> = [
  { id: 'off', label: 'Off' },
  { id: 'fast', label: 'Fast' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'studio', label: 'Studio RT' },
];

const PRIORITY_OPTIONS: Array<{ id: PriorityLevel; label: string }> = [
  { id: 'low', label: 'Low' },
  { id: 'normal', label: 'Normal' },
  { id: 'high', label: 'High' },
  { id: 'max', label: 'Priority' },
];

const MIN_LOD_LABELS = ['10 cm (LOD 0)', '20 cm (LOD 1)', '40 cm (LOD 2)', '80 cm (LOD 3)'] as const;
const MAX_LOD_LABELS = ['', '20 cm', '40 cm', '80 cm', '1.6 m', '3.2 m'] as const;
const LOD_CURVE_OPTIONS: Array<{ id: LodCurveMode; label: string }> = [
  { id: 'performance', label: 'Perf' },
  { id: 'balanced', label: 'Balanced' },
  { id: 'quality', label: 'Quality' },
  { id: 'ultra_near', label: 'Ultra 10cm' },
];

const DEBUG_RENDER_MODES: Array<{ id: DebugRenderMode; label: string; desc: string }> = [
  { id: 'lit', label: 'Standard Lit', desc: 'Full PBR, shadows, GI & fog' },
  { id: 'normals', label: 'Surface Normals', desc: 'Surface Nets + WGSL bevels' },
  { id: 'shadows', label: 'RT Sun Shadows', desc: 'Per-pixel DDA shadow visibility' },
  { id: 'gi', label: 'Indirect GI', desc: 'Bounce radiance & sky ambient' },
  { id: 'ao', label: 'Ambient Occlusion', desc: 'Vertex & contact AO factor' },
  { id: 'materials', label: 'Material IDs', desc: 'High-contrast voxel material map' },
  { id: 'depth', label: 'Linear Depth', desc: 'Camera distance gradient (0–96m)' },
];

const FEATURE_META: Array<{
  key: QualityFeatureKey;
  label: string;
  accent: string;
}> = [
  { key: 'lighting', label: 'Ray-Traced Lighting & Shadows', accent: '#F5B443' },
  { key: 'geometry', label: 'Geometry, View Distance & LOD', accent: '#D96B43' },
  { key: 'audio', label: 'Ray-Traced Audio', accent: '#4FA392' },
  { key: 'particles', label: 'Particles & Physics Debris', accent: '#E09255' },
  { key: 'resolution', label: 'Render Resolution Scale', accent: '#8FA8C9' },
];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  settings,
  hud,
  onChange,
  onTestAcousticPing,
  onRegenerateWorld,
  onClose,
}) => {
  const [tab, setTab] = useState<'video' | 'audio' | 'engine' | 'debug'>('video');
  const eff = hud.effectiveSettings;
  const budget = estimateRayBudgetPerFrame(eff);
  const isAuto = settings.qualityMode === 'auto_fps';

  const setPriority = (key: QualityFeatureKey, level: PriorityLevel) => {
    onChange({
      ...settings,
      priorities: {
        ...settings.priorities,
        [key]: level,
      },
    });
  };

  const describeFeatureLive = (key: QualityFeatureKey): string => {
    switch (key) {
      case 'lighting':
        return `${eff.rtShadowSamples.toFixed(1)} shd · ${eff.rtGiRays.toFixed(1)} GI · detail ${Math.round(eff.surfaceDetail * 100)}%`;
      case 'geometry':
        return `${Math.round(eff.viewDistance)}m view · min ${MIN_LOD_LABELS[eff.minLod].split(' ')[0]}cm · ${(hud.totalVertices / 1000).toFixed(1)}k v`;
      case 'audio':
        return eff.audioPreset === 'off'
          ? 'RT Audio Off'
          : `${eff.audioRayCount} rays · ${eff.audioMaxBounces}b · ${eff.audioEarlyTaps} taps`;
      case 'particles':
        return `${eff.debrisCap} debris · ${eff.particleBudget} particles`;
      case 'resolution':
        return `${Math.round(eff.resolutionScale * 100)}% scale`;
    }
  };

  const statusBadge =
    hud.dynamicQuality.status === 'scaling_down'
      ? { text: 'Scaling Down to Hit Target', cls: 'text-[#F5B443]' }
      : hud.dynamicQuality.status === 'scaling_up'
        ? { text: 'Scaling Up (Headroom)', cls: 'text-[#8ED6C7]' }
        : hud.dynamicQuality.status === 'manual'
          ? { text: 'Manual Override', cls: 'text-[#C7BA9F]' }
          : { text: 'On Target', cls: 'text-[#8ED6C7]' };

  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center p-4 bg-[#100E0C]/76"
      role="dialog"
      aria-modal="true"
      aria-label="Graphics and Audio Settings"
    >
      <div className="w-full max-w-2xl max-h-[90vh] flex flex-col bg-[#1C1916] border border-[#F5EFE6]/18 rounded-lg shadow-[0_24px_60px_rgba(0,0,0,0.65)] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 px-6 py-4 border-b border-[#F5EFE6]/12">
          <div>
            <h2 className="font-display text-xl font-bold text-[#F7F1E7]">
              Graphics, Audio & Dynamic Quality
            </h2>
            <p className="text-xs text-[#C7BA9F] mt-0.5 font-mono-num">
              {hud.fps} FPS · {budget.gpuRaysPerPixel} GPU rays/px · {budget.audioRaySegments} audio ray steps · {(hud.totalVertices / 1000).toFixed(1)}k verts
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <label className="flex items-center gap-2 px-3 py-1.5 rounded bg-[#25211D] border border-[#F5EFE6]/12 text-xs text-[#E7DDD0] cursor-pointer whitespace-nowrap">
              <input
                type="checkbox"
                checked={settings.showFps}
                onChange={(e) => onChange(updateSettingField(settings, 'showFps', e.target.checked))}
                aria-label="Show FPS Counter"
                className="accent-[#4FA392]"
              />
              <span>Show FPS</span>
            </label>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close Settings"
              className="px-3.5 py-2 rounded-md bg-[#2A2521] hover:bg-[#37302B] text-xs font-semibold text-[#F5EFE6] cursor-pointer whitespace-nowrap shrink-0"
            >
              Done
            </button>
          </div>
        </div>

        {/* Quality Control Mode Switch: Dynamic FPS Target vs Manual */}
        <div className="px-6 py-3 bg-[#161311] border-b border-[#F5EFE6]/10">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
            <span className="text-xs font-medium text-[#C7BA9F]">Quality Adjustment Mode</span>
            <span className={`text-xs font-mono-num ${statusBadge.cls}`}>{statusBadge.text}</span>
          </div>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => onChange(updateSettingField(settings, 'qualityMode', 'auto_fps'))}
              className={`px-3 py-2 rounded text-xs font-semibold transition-colors cursor-pointer ${
                isAuto
                  ? 'bg-[#D96B43] text-[#FFF9F2]'
                  : 'bg-[#25211D] text-[#D8CEC0] hover:bg-[#312C27]'
              }`}
            >
              Dynamic FPS Target (Continuous Auto)
            </button>
            <button
              type="button"
              onClick={() =>
                onChange(
                  isAuto
                    ? switchToManualFromEffective(settings, hud.effectiveSettings)
                    : settings,
                )
              }
              className={`px-3 py-2 rounded text-xs font-semibold transition-colors cursor-pointer ${
                !isAuto
                  ? 'bg-[#4FA392] text-[#141210]'
                  : 'bg-[#25211D] text-[#D8CEC0] hover:bg-[#312C27]'
              }`}
            >
              Manual Quality Control
            </button>
          </div>
        </div>

        {/* Section Tabs */}
        <div className="flex items-center gap-1 px-6 pt-2.5 border-b border-[#F5EFE6]/10">
          {([
            ['video', isAuto ? 'FPS Target & Priorities' : 'Video & Manual Quality'],
            ['audio', 'Audio & Procedural Music'],
            ['engine', 'Threads, LOD & World'],
            ['debug', 'Debug & Visuals'],
          ] as const).map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`px-4 py-2.5 text-xs font-semibold border-b-2 transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                tab === id
                  ? 'border-[#D96B43] text-[#FFF9F2]'
                  : 'border-transparent text-[#B8AC99] hover:text-[#F5EFE6]'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Scrollable Controls Body */}
        <div className="flex-1 overflow-y-auto px-6 py-5 space-y-5">
          {tab === 'video' && isAuto && (
            <>
              {/* Target FPS Slider + Master Continuous Budget */}
              <div className="p-4 rounded-md bg-[#161311] border border-[#F5EFE6]/12 space-y-3">
                <div className="flex items-baseline justify-between gap-2">
                  <div>
                    <label htmlFor="fps-target" className="text-sm font-semibold text-[#F7F1E7]">
                      Target Frame Rate
                    </label>
                    <p className="text-[11px] text-[#B8AC99]">
                      Continuously adjusts Vertex LOD, RT lighting/shadows, audio, particles, and resolution.
                    </p>
                  </div>
                  <div className="text-right font-mono-num shrink-0">
                    <span className="text-xl font-bold text-[#F5B443]">{settings.targetFps}</span>
                    <span className="text-xs text-[#C7BA9F] ml-1">FPS</span>
                  </div>
                </div>

                <input
                  id="fps-target"
                  type="range"
                  min={24}
                  max={144}
                  step={1}
                  value={settings.targetFps}
                  onChange={(e) =>
                    onChange(updateSettingField(settings, 'targetFps', Number(e.target.value)))
                  }
                  className="strata-range w-full"
                />

                <div className="flex items-center justify-between text-[11px] font-mono-num text-[#B8AC99]">
                  <span>24 FPS (Max Fidelity)</span>
                  <span>
                    Actual: <strong className="text-[#F7F1E7]">{hud.fps} FPS</strong> (
                    {hud.dynamicQuality.smoothedFrameMs.toFixed(1)} ms) · Budget:{' '}
                    <strong className="text-[#8ED6C7]">
                      {Math.round(hud.dynamicQuality.masterBudget * 100)}%
                    </strong>
                  </span>
                  <span>144 FPS (Max Speed)</span>
                </div>
              </div>

              {/* Per-Feature Priority Options Underneath the FPS Target Slider */}
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[#E7DDD0]">
                      Feature Quality Priorities
                    </h3>
                    <p className="text-[11px] text-[#B8AC99] mt-0.5">
                      Higher-priority features stay sharper while lower-priority features scale down first to maintain your FPS target.
                    </p>
                  </div>
                </div>

                <div className="space-y-2.5">
                  {FEATURE_META.map((feat) => {
                    const currentPriority = settings.priorities[feat.key];
                    const liveLevel = hud.dynamicQuality.levels[feat.key];
                    const pct = Math.round(liveLevel * 100);
                    return (
                      <div
                        key={feat.key}
                        data-testid={`priority-row-${feat.key}`}
                        className="p-3 rounded-md bg-[#231F1B] border border-[#F5EFE6]/10 space-y-2"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <div className="text-xs font-semibold text-[#F7F1E7]">{feat.label}</div>
                            <div className="text-[11px] font-mono-num text-[#C7BA9F]">
                              {describeFeatureLive(feat.key)}
                            </div>
                          </div>
                          <div className="flex items-center gap-1">
                            {PRIORITY_OPTIONS.map((opt) => {
                              const active = currentPriority === opt.id;
                              return (
                                <button
                                  key={opt.id}
                                  type="button"
                                  onClick={() => setPriority(feat.key, opt.id)}
                                  className={`px-2 py-1 rounded text-[11px] font-semibold transition-colors cursor-pointer ${
                                    active
                                      ? 'bg-[#D96B43] text-[#FFF9F2]'
                                      : 'bg-[#171412] text-[#C7BA9F] hover:bg-[#2F2A25]'
                                  }`}
                                >
                                  {opt.label}
                                </button>
                              );
                            })}
                          </div>
                        </div>

                        {/* Live continuous quality meter */}
                        <div className="flex items-center gap-2.5">
                          <div className="flex-1 h-1.5 rounded-full bg-[#14110F] overflow-hidden">
                            <div
                              className="h-full rounded-full transition-all duration-150"
                              style={{
                                width: `${pct}%`,
                                backgroundColor: feat.accent,
                              }}
                            />
                          </div>
                          <span
                            data-testid={`quality-meter-${feat.key}`}
                            className="w-9 text-right text-[11px] font-mono-num text-[#E7DDD0]"
                          >
                            {pct}%
                          </span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Sun & Camera Controls */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-3 border-t border-[#F5EFE6]/10">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sun-el" className="text-[#E7DDD0]">Sun Elevation</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.sunElevation}°</span>
                  </div>
                  <input
                    id="sun-el"
                    type="range"
                    min={12}
                    max={78}
                    step={1}
                    value={settings.sunElevation}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'sunElevation', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sun-az" className="text-[#E7DDD0]">Sun Azimuth</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.sunAzimuth}°</span>
                  </div>
                  <input
                    id="sun-az"
                    type="range"
                    min={0}
                    max={360}
                    step={5}
                    value={settings.sunAzimuth}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'sunAzimuth', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="fov-slider" className="text-[#E7DDD0]">Field of View</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.fov}°</span>
                  </div>
                  <input
                    id="fov-slider"
                    type="range"
                    min={55}
                    max={100}
                    step={1}
                    value={settings.fov}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'fov', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>
            </>
          )}

          {tab === 'video' && !isAuto && (
            <>
              {/* Quick Manual Presets */}
              <div>
                <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                  <span className="text-xs font-medium text-[#C7BA9F]">
                    Manual Quick Presets · Detected baseline:{' '}
                    <strong className="text-[#8ED6C7] capitalize">
                      {hud.detectedPreset.replace('_', ' ')}
                    </strong>
                  </span>
                  {settings.preset === 'custom' && (
                    <span className="text-xs font-mono-num text-[#F5B443]">Custom Manual Profile</span>
                  )}
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5">
                  {PRESET_OPTIONS.map((p) => {
                    const active = settings.preset === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => onChange(applyQualityPreset(settings, p.id))}
                        className={`px-2.5 py-1.5 rounded text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                          active
                            ? 'bg-[#D96B43] text-[#FFF9F2]'
                            : 'bg-[#25211D] text-[#D8CEC0] hover:bg-[#312C27]'
                        }`}
                      >
                        {p.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Continuous View Distance Slider (Extreme Low 20m -> Panoramic 640m Horizon) */}
              <div className="p-3.5 rounded-md bg-[#161311] border border-[#F5EFE6]/12">
                <div className="flex justify-between text-xs mb-1.5">
                  <label htmlFor="view-distance" className="text-[#E7DDD0] font-semibold">
                    View Distance (Continuous Multi-Ring Horizon)
                  </label>
                  <span className="font-mono-num text-[#F5B443] font-semibold">
                    {Math.round(settings.viewDistance)}m{' '}
                    <span className="text-[10.5px] text-[#C7BA9F] font-normal">
                      ({settings.viewDistance <= 40
                        ? 'Extreme Low'
                        : settings.viewDistance <= 110
                          ? 'Near'
                          : settings.viewDistance <= 240
                            ? 'Far'
                            : settings.viewDistance <= 420
                              ? 'Very Far'
                              : 'Extreme Panorama'})
                    </span>
                  </span>
                </div>
                <input
                  id="view-distance"
                  type="range"
                  min={20}
                  max={640}
                  step={4}
                  value={settings.viewDistance}
                  onChange={(e) =>
                    onChange(updateSettingField(settings, 'viewDistance', Number(e.target.value)))
                  }
                  className="strata-range w-full"
                />
                <div className="flex justify-between text-[10.5px] font-mono-num text-[#B8AC99] mt-1">
                  <span>20m (Ultra Fast)</span>
                  <span>180m (City & Woods)</span>
                  <span>640m (Extreme Panorama)</span>
                </div>
              </div>

              {/* Expanded 6-Tier 10cm Micro-Voxel LOD Options */}
              <div className="p-3.5 rounded-md bg-[#231F1B] border border-[#F5EFE6]/10 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#F7F1E7]">
                    10 cm Micro-Voxel LOD Controls (6 Tiers: 10cm → 3.2m)
                  </span>
                  <label className="flex items-center gap-1.5 text-[11px] text-[#E7DDD0] cursor-pointer">
                    <input
                      type="checkbox"
                      checked={settings.farHorizonEnabled}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'farHorizonEnabled', e.target.checked))
                      }
                      className="accent-[#4FA392]"
                    />
                    <span>Far-Horizon Clipmap</span>
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="min-lod" className="text-[#E7DDD0]">Finest Voxel Size</label>
                      <span className="font-mono-num text-[#8ED6C7]">{MIN_LOD_LABELS[settings.minLod]}</span>
                    </div>
                    <input
                      id="min-lod"
                      type="range"
                      min={0}
                      max={3}
                      step={1}
                      value={settings.minLod}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'minLod', Number(e.target.value) as 0 | 1 | 2 | 3))
                      }
                      className="strata-range w-full"
                    />
                  </div>
                  <div>
                    <div className="flex justify-between text-[11px] mb-1">
                      <label htmlFor="max-lod" className="text-[#E7DDD0]">Coarsest Near LOD</label>
                      <span className="font-mono-num text-[#F5B443]">{MAX_LOD_LABELS[settings.maxLod]} (LOD {settings.maxLod})</span>
                    </div>
                    <input
                      id="max-lod"
                      type="range"
                      min={1}
                      max={5}
                      step={1}
                      value={settings.maxLod}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'maxLod', Number(e.target.value) as 1 | 2 | 3 | 4 | 5))
                      }
                      className="strata-range w-full"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px] text-[#C7BA9F]">LOD Distance Falloff Curve</span>
                  <div className="flex items-center gap-1">
                    {LOD_CURVE_OPTIONS.map((c) => (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => onChange(updateSettingField(settings, 'lodCurve', c.id))}
                        className={`px-2 py-1 rounded text-[11px] font-semibold cursor-pointer ${
                          settings.lodCurve === c.id
                            ? 'bg-[#D96B43] text-[#FFF9F2]'
                            : 'bg-[#171412] text-[#C7BA9F] hover:bg-[#2F2A25]'
                        }`}
                      >
                        {c.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Resolution Scale & Geometry Vertex LOD */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="res-scale" className="text-[#E7DDD0] font-medium">
                      Render Resolution Scale
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {Math.round(settings.resolutionScale * 100)}%
                    </span>
                  </div>
                  <input
                    id="res-scale"
                    type="range"
                    min={0.35}
                    max={1.5}
                    step={0.01}
                    value={settings.resolutionScale}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'resolutionScale', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="lod-quality" className="text-[#E7DDD0] font-medium">
                      Geometry Vertex LOD Detail
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {Math.round(settings.lodQuality * 100)}% ({(hud.totalVertices / 1000).toFixed(1)}k v)
                    </span>
                  </div>
                  <input
                    id="lod-quality"
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={settings.lodQuality}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'lodQuality', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Continuous Organic Terrain Smoothing & WGSL Surface Micro-Detail */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="terrain-smooth" className="text-[#E7DDD0] font-medium">
                      Organic Terrain Smoothing (Surface Nets)
                    </label>
                    <span className="font-mono-num text-[#8ED6C7]">
                      {settings.terrainSmooth < 0.04
                        ? 'Cubic'
                        : `${Math.round(settings.terrainSmooth * 100)}%`}
                    </span>
                  </div>
                  <input
                    id="terrain-smooth"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.terrainSmooth}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'terrainSmooth', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="surface-detail" className="text-[#E7DDD0] font-medium">
                      Surface Micro-Detail, Bevels & Blending
                    </label>
                    <span className="font-mono-num text-[#8ED6C7]">
                      {Math.round(settings.surfaceDetail * 100)}%
                    </span>
                  </div>
                  <input
                    id="surface-detail"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.surfaceDetail}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'surfaceDetail', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Continuous Ray-Traced Shadows & GI Rays */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="rt-shadows" className="text-[#E7DDD0] font-medium">
                      Ray-Traced Sun Shadows
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {settings.rtShadowSamples < 0.05
                        ? 'Off'
                        : `${settings.rtShadowSamples.toFixed(1)} rays/px`}
                    </span>
                  </div>
                  <input
                    id="rt-shadows"
                    type="range"
                    min={0}
                    max={8}
                    step={0.1}
                    value={settings.rtShadowSamples}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'rtShadowSamples', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="rt-gi" className="text-[#E7DDD0] font-medium">
                      Ray-Traced Global Illumination
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {settings.rtGiRays < 0.05
                        ? 'Off'
                        : `${settings.rtGiRays.toFixed(1)} rays/px`}
                    </span>
                  </div>
                  <input
                    id="rt-gi"
                    type="range"
                    min={0}
                    max={8}
                    step={0.1}
                    value={settings.rtGiRays}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'rtGiRays', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Continuous AO Strength & Sky Detail */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="ao-strength" className="text-[#E7DDD0] font-medium">
                      Ambient Occlusion Strength
                    </label>
                    <span className="font-mono-num text-[#8ED6C7]">
                      {settings.aoStrength < 0.08
                        ? 'Off'
                        : settings.aoStrength < 1.2
                          ? `Vertex ${Math.round(settings.aoStrength * 100)}%`
                          : `RT Contact ${Math.round(settings.aoStrength * 50)}%`}
                    </span>
                  </div>
                  <input
                    id="ao-strength"
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={settings.aoStrength}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'aoStrength', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sky-detail" className="text-[#E7DDD0] font-medium">
                      Atmospheric Sky Detail
                    </label>
                    <span className="font-mono-num text-[#8ED6C7]">
                      {Math.round(settings.skyDetail * 100)}%
                    </span>
                  </div>
                  <input
                    id="sky-detail"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.skyDetail}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'skyDetail', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Shadow Distance & Particle/Debris Quality */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="shadow-dist" className="text-[#E7DDD0] font-medium">
                      Shadow Ray Distance
                    </label>
                    <span className="font-mono-num text-[#F5B443]">{settings.rtShadowDistance}m</span>
                  </div>
                  <input
                    id="shadow-dist"
                    type="range"
                    min={14}
                    max={96}
                    step={2}
                    value={settings.rtShadowDistance}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'rtShadowDistance', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="particle-quality" className="text-[#E7DDD0] font-medium">
                      Particles & Physics Debris
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {Math.round(settings.particleQuality * 100)}% ({settings.debrisCap}d / {settings.particleBudget}p)
                    </span>
                  </div>
                  <input
                    id="particle-quality"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.particleQuality}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'particleQuality', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Dynamic Sun Elevation, Azimuth, FOV */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-[#F5EFE6]/10">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sun-el-m" className="text-[#E7DDD0]">Sun Elevation</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.sunElevation}°</span>
                  </div>
                  <input
                    id="sun-el-m"
                    type="range"
                    min={12}
                    max={78}
                    step={1}
                    value={settings.sunElevation}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'sunElevation', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sun-az-m" className="text-[#E7DDD0]">Sun Azimuth</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.sunAzimuth}°</span>
                  </div>
                  <input
                    id="sun-az-m"
                    type="range"
                    min={0}
                    max={360}
                    step={5}
                    value={settings.sunAzimuth}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'sunAzimuth', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="fov-slider-m" className="text-[#E7DDD0]">Field of View</label>
                    <span className="font-mono-num text-[#C7BA9F]">{settings.fov}°</span>
                  </div>
                  <input
                    id="fov-slider-m"
                    type="range"
                    min={55}
                    max={100}
                    step={1}
                    value={settings.fov}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'fov', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>
            </>
          )}

          {tab === 'audio' && (
            <>
              {/* Volume Mixers */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="master-vol" className="text-[#E7DDD0] font-medium">
                      Master Volume
                    </label>
                    <span className="font-mono-num text-[#F5B443]">
                      {settings.muted ? 'Muted' : `${Math.round(settings.masterVolume * 100)}%`}
                    </span>
                  </div>
                  <input
                    id="master-vol"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.masterVolume}
                    onChange={(e) =>
                      onChange({ ...settings, masterVolume: Number(e.target.value), muted: false })
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="sfx-vol" className="text-[#E7DDD0] font-medium">
                      SFX & Acoustics
                    </label>
                    <span className="font-mono-num text-[#8ED6C7]">
                      {Math.round(settings.sfxVolume * 100)}%
                    </span>
                  </div>
                  <input
                    id="sfx-vol"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.sfxVolume}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'sfxVolume', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="music-vol" className="text-[#E7DDD0] font-medium">
                      Procedural Music
                    </label>
                    <span className="font-mono-num text-[#E9C98E]">
                      {settings.musicEnabled ? `${Math.round(settings.musicVolume * 100)}%` : 'Off'}
                    </span>
                  </div>
                  <input
                    id="music-vol"
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={settings.musicVolume}
                    onChange={(e) =>
                      onChange({
                        ...settings,
                        musicVolume: Number(e.target.value),
                        musicEnabled: true,
                      })
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Procedural Adaptive Music Live State */}
              <div className="p-3.5 rounded-md bg-[#161311] border border-[#F5EFE6]/12 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[#F7F1E7]">
                      Procedural Adaptive Soundtrack
                    </div>
                    <div className="text-[11px] text-[#B8AC99]">
                      Synthesized in real time from room acoustics, altitude, river proximity, sun angle & destruction events.
                    </div>
                  </div>
                  <label className="flex items-center gap-2 text-xs text-[#E7DDD0] cursor-pointer shrink-0">
                    <input
                      type="checkbox"
                      checked={settings.musicEnabled}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'musicEnabled', e.target.checked))
                      }
                      className="accent-[#D96B43]"
                    />
                    <span>Enabled</span>
                  </label>
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 border-t border-[#F5EFE6]/10 text-xs">
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#B8AC99]">Biome Theme</div>
                    <div className="font-mono-num text-[#E9C98E] font-semibold">{hud.music.theme}</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#B8AC99]">Scale & Tempo</div>
                    <div className="font-mono-num text-[#F7F1E7]">
                      {hud.music.scale} · {hud.music.bpm} BPM
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#B8AC99]">Event Tension</div>
                    <div className="font-mono-num text-[#F5B443]">
                      {Math.round(hud.music.tension * 100)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#B8AC99]">Driver</div>
                    <div className="font-mono-num text-[#8ED6C7] truncate">{hud.music.lastEvent}</div>
                  </div>
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-[#B8AC99]">Audio Signal</div>
                    <div className="flex items-center gap-1.5 mt-0.5">
                      <div className="flex-1 h-1.5 rounded-full bg-[#24201C] overflow-hidden">
                        <div
                          data-testid="audio-rms-bar"
                          className="h-full bg-[#4FA392] transition-all duration-100"
                          style={{ width: `${Math.round(hud.audioOutput.rmsLevel * 100)}%` }}
                        />
                      </div>
                      <span
                        data-testid="audio-output-status"
                        className="font-mono-num text-[10px] text-[#8ED6C7]"
                      >
                        {hud.audioOutput.contextState === 'running'
                          ? `${Math.round(hud.audioOutput.rmsLevel * 100)}%`
                          : hud.audioOutput.contextState}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Ray-Traced Audio Controls */}
              {isAuto ? (
                <div className="p-3.5 rounded-md bg-[#231F1B] border border-[#F5EFE6]/10 flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="text-xs font-semibold text-[#F7F1E7]">
                      Ray-Traced Audio Managed by FPS Governor
                    </div>
                    <div className="text-[11px] font-mono-num text-[#8ED6C7] mt-0.5">
                      Live: {eff.audioRayCount} rays · {eff.audioMaxBounces} bounces · {eff.audioEarlyTaps} early taps · Priority: {settings.priorities.audio.toUpperCase()}
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setPriority('audio', 'max')}
                      className="px-2.5 py-1.5 rounded bg-[#4FA392] hover:bg-[#5DB4A3] text-[#141210] text-xs font-semibold cursor-pointer"
                    >
                      Prioritize Audio
                    </button>
                    <button
                      type="button"
                      onClick={() => onChange(switchToManualFromEffective(settings, hud.effectiveSettings))}
                      className="px-2.5 py-1.5 rounded bg-[#2F2A25] hover:bg-[#3A342E] text-[#F5EFE6] text-xs font-semibold cursor-pointer"
                    >
                      Manual
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <div>
                    <span className="block text-xs text-[#E7DDD0] font-medium mb-2">
                      Ray-Traced Audio Preset
                    </span>
                    <div className="grid grid-cols-4 gap-1.5">
                      {AUDIO_OPTIONS.map((a) => (
                        <button
                          key={a.id}
                          type="button"
                          onClick={() => onChange(applyAudioPreset(settings, a.id))}
                          className={`py-2 rounded text-xs font-semibold cursor-pointer ${
                            settings.audioPreset === a.id
                              ? 'bg-[#D96B43] text-[#FFF9F2]'
                              : 'bg-[#26221E] text-[#D8CEC0] hover:bg-[#312C27]'
                          }`}
                        >
                          {a.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    <div>
                      <div className="flex justify-between text-xs mb-1.5">
                        <label htmlFor="audio-rays" className="text-[#E7DDD0] font-medium">
                          Acoustic Rays Cast
                        </label>
                        <span className="font-mono-num text-[#8ED6C7]">{settings.audioRayCount} rays</span>
                      </div>
                      <input
                        id="audio-rays"
                        type="range"
                        min={8}
                        max={256}
                        step={4}
                        value={settings.audioRayCount}
                        onChange={(e) =>
                          onChange(updateSettingField(settings, 'audioRayCount', Number(e.target.value)))
                        }
                        className="strata-range w-full"
                      />
                    </div>

                    <div>
                      <div className="flex justify-between text-xs mb-1.5">
                        <label htmlFor="audio-bounces" className="text-[#E7DDD0] font-medium">
                          Max Wall Bounces
                        </label>
                        <span className="font-mono-num text-[#8ED6C7]">{settings.audioMaxBounces} bounces</span>
                      </div>
                      <input
                        id="audio-bounces"
                        type="range"
                        min={1}
                        max={6}
                        step={1}
                        value={settings.audioMaxBounces}
                        onChange={(e) =>
                          onChange(updateSettingField(settings, 'audioMaxBounces', Number(e.target.value)))
                        }
                        className="strata-range w-full"
                      />
                    </div>
                  </div>
                </>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <label className="flex items-center justify-between gap-2 px-3 py-2.5 rounded bg-[#24201C] border border-[#F5EFE6]/10 text-xs text-[#E7DDD0] cursor-pointer">
                  <span>Early Reflections</span>
                  <input
                    type="checkbox"
                    disabled={isAuto}
                    checked={eff.earlyReflections}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'earlyReflections', e.target.checked))
                    }
                    className="accent-[#D96B43]"
                  />
                </label>

                <label className="flex items-center justify-between gap-2 px-3 py-2.5 rounded bg-[#24201C] border border-[#F5EFE6]/10 text-xs text-[#E7DDD0] cursor-pointer">
                  <span>Dynamic RT60 Reverb</span>
                  <input
                    type="checkbox"
                    disabled={isAuto}
                    checked={eff.dynamicReverb}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'dynamicReverb', e.target.checked))
                    }
                    className="accent-[#D96B43]"
                  />
                </label>

                <label className="flex items-center justify-between gap-2 px-3 py-2.5 rounded bg-[#24201C] border border-[#F5EFE6]/10 text-xs text-[#E7DDD0] cursor-pointer">
                  <span>3D Ray Visualizer</span>
                  <input
                    type="checkbox"
                    checked={settings.visualizeAudioRays}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'visualizeAudioRays', e.target.checked))
                    }
                    className="accent-[#4FA392]"
                  />
                </label>
              </div>

              {/* Live Rust Ray-Traced Acoustic Solver Readout */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-[#F5EFE6]/10 text-xs">
                <div>
                  <div className="text-[#C7BA9F]">Room RT60</div>
                  <div className="font-mono-num text-base font-semibold text-[#8ED6C7]">
                    {hud.acoustic.rt60.toFixed(2)} s
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F]">Wall Occlusion LPF</div>
                  <div className="font-mono-num text-base font-semibold text-[#F7F1E7]">
                    {Math.round(hud.acoustic.directLpfHz)} Hz
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F]">Enclosure</div>
                  <div className="font-mono-num text-base font-semibold text-[#F5B443]">
                    {Math.round(hud.acoustic.enclosure * 100)}%
                  </div>
                </div>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={onTestAcousticPing}
                    className="w-full py-2 px-3 rounded bg-[#4FA392] hover:bg-[#5DB4A3] text-[#141210] font-semibold text-xs cursor-pointer whitespace-nowrap"
                  >
                    Test Ping
                  </button>
                </div>
              </div>
            </>
          )}

          {tab === 'engine' && (
            <>
              <div>
                <div className="flex justify-between text-xs mb-1.5">
                  <label htmlFor="worker-threads" className="text-[#E7DDD0] font-medium">
                    Rust WASM Web Worker Threads
                  </label>
                  <span className="font-mono-num text-[#F5B443]">
                    {settings.workerThreads} threads
                  </span>
                </div>
                <input
                  id="worker-threads"
                  type="range"
                  min={1}
                  max={8}
                  step={1}
                  value={settings.workerThreads}
                  onChange={(e) =>
                    onChange(updateSettingField(settings, 'workerThreads', Number(e.target.value)))
                  }
                  className="strata-range w-full"
                />
                <p className="text-[11px] text-[#B8AC99] mt-1.5">
                  Parallelizes multi-level Vertex LOD meshing, vertex AO, and ray-traced acoustics across Web Workers via SharedArrayBuffer.
                </p>
              </div>

              {/* Live Vertex LOD & Particle Telemetry */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-3 border-t border-[#F5EFE6]/10 text-xs">
                <div>
                  <div className="text-[#C7BA9F]">Scene Vertices</div>
                  <div className="font-mono-num text-sm font-semibold text-[#F7F1E7]">
                    {hud.totalVertices.toLocaleString()}
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F]">Chunk LODs (0..5)</div>
                  <div className="font-mono-num text-sm font-semibold text-[#F5B443]">
                    {hud.lodCounts.join('/')}
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F]">Active Debris</div>
                  <div className="font-mono-num text-sm font-semibold text-[#E09255]">
                    {hud.activeDebris} / {eff.debrisCap}
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F]">Active Particles</div>
                  <div className="font-mono-num text-sm font-semibold text-[#8ED6C7]">
                    {hud.activeParticles} / {eff.particleBudget}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-[#F5EFE6]/10 text-xs">
                <div>
                  <div className="text-[#C7BA9F] mb-0.5">Active Graphics Pipeline</div>
                  <div className="font-mono-num text-[#F7F1E7] font-semibold">{hud.backend}</div>
                  <div className="font-mono-num text-[11px] text-[#B8AC99] mt-0.5 truncate" title={hud.gpuLabel}>
                    {hud.gpuLabel} (Baseline: {hud.detectedPreset.replace('_', ' ')})
                  </div>
                </div>
                <div>
                  <div className="text-[#C7BA9F] mb-0.5">SharedArrayBuffer Isolation</div>
                  <div className="font-mono-num text-[#8ED6C7] font-semibold">
                    {hud.usingSharedArrayBuffer
                      ? 'Active (COOP/COEP / COI-SW Isolated)'
                      : 'Transferable Fallback (Enable COI)'}
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-between pt-3 border-t border-[#F5EFE6]/10">
                <div>
                  <div className="text-xs font-medium text-[#E7DDD0]">Procedural World Seed</div>
                  <div className="font-mono-num text-xs text-[#C7BA9F]">Seed #{hud.seed}</div>
                </div>
                <button
                  type="button"
                  onClick={onRegenerateWorld}
                  className="px-4 py-2 rounded bg-[#2B2622] hover:bg-[#38312B] border border-[#F5EFE6]/16 text-xs font-semibold text-[#F5EFE6] cursor-pointer whitespace-nowrap"
                >
                  Generate New World
                </button>
              </div>
            </>
          )}

          {tab === 'debug' && (
            <>
              {/* 1. Shader Render View Mode */}
              <div className="space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <div>
                    <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[#E7DDD0]">
                      Shader Buffer View Mode
                    </h3>
                    <p className="text-[11px] text-[#B8AC99] mt-0.5">
                      Inspect live per-pixel WGSL / WebGL2 lighting passes, Surface Nets normals, ray-traced shadows, GI, and material IDs.
                    </p>
                  </div>
                  {(settings.debugRenderMode !== 'lit' ||
                    settings.showChunkBounds ||
                    settings.showCityBlocks ||
                    settings.showPhysicsBoxes ||
                    settings.visualizeAudioRays ||
                    settings.showDebugHud) && (
                    <button
                      type="button"
                      onClick={() =>
                        onChange({
                          ...settings,
                          debugRenderMode: 'lit',
                          showChunkBounds: false,
                          showCityBlocks: false,
                          showPhysicsBoxes: false,
                          visualizeAudioRays: false,
                          showDebugHud: false,
                        })
                      }
                      className="px-2.5 py-1 rounded bg-[#2A2521] hover:bg-[#38312B] text-[11px] font-semibold text-[#F5EFE6] cursor-pointer whitespace-nowrap shrink-0"
                    >
                      Reset All
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
                  {DEBUG_RENDER_MODES.map((m) => {
                    const active = settings.debugRenderMode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        data-testid={`debug-mode-${m.id}`}
                        onClick={() => onChange(updateSettingField(settings, 'debugRenderMode', m.id))}
                        className={`text-left px-3 py-2 rounded border transition-colors cursor-pointer ${
                          active
                            ? 'bg-[#D96B43]/28 border-[#D96B43] text-[#FFF9F2]'
                            : 'bg-[#231F1B] border-[#F5EFE6]/10 text-[#D8CEC0] hover:bg-[#2E2924]'
                        }`}
                      >
                        <div className="text-xs font-semibold">{m.label}</div>
                        <div className="text-[10.5px] text-[#B8AC99] mt-0.5">{m.desc}</div>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* 2. 3D World Wireframe Overlays */}
              <div className="space-y-2.5 pt-3 border-t border-[#F5EFE6]/10">
                <div>
                  <h3 className="text-xs font-semibold uppercase tracking-[0.12em] text-[#E7DDD0]">
                    3D World Wireframe Overlays
                  </h3>
                  <p className="text-[11px] text-[#B8AC99] mt-0.5">
                    Real-time 3D line overlays rendered directly inside the voxel world.
                  </p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <label className="flex items-center justify-between gap-3 px-3.5 py-2.5 rounded bg-[#231F1B] border border-[#F5EFE6]/10 cursor-pointer">
                    <div>
                      <div className="text-xs font-semibold text-[#F7F1E7]">Streaming Chunks & LOD Grid</div>
                      <div className="text-[10.5px] text-[#B8AC99]">
                        16m chunks colored by LOD (0=Green, 1=Blue, 2=Amber, 3=Red)
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={settings.showChunkBounds}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'showChunkBounds', e.target.checked))
                      }
                      className="accent-[#4FA392]"
                    />
                  </label>

                  <label className="flex items-center justify-between gap-3 px-3.5 py-2.5 rounded bg-[#231F1B] border border-[#F5EFE6]/10 cursor-pointer">
                    <div>
                      <div className="text-xs font-semibold text-[#F7F1E7]">Procedural City Block Grid</div>
                      <div className="text-[10.5px] text-[#B8AC99]">
                        32m city blocks & 4m road corridor guides
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={settings.showCityBlocks}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'showCityBlocks', e.target.checked))
                      }
                      className="accent-[#4FA392]"
                    />
                  </label>

                  <label className="flex items-center justify-between gap-3 px-3.5 py-2.5 rounded bg-[#231F1B] border border-[#F5EFE6]/10 cursor-pointer">
                    <div>
                      <div className="text-xs font-semibold text-[#F7F1E7]">Physics Debris Boxes & Velocity</div>
                      <div className="text-[10.5px] text-[#B8AC99]">
                        Wireframe AABBs & motion vectors for tumbling debris
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={settings.showPhysicsBoxes}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'showPhysicsBoxes', e.target.checked))
                      }
                      className="accent-[#4FA392]"
                    />
                  </label>

                  <label className="flex items-center justify-between gap-3 px-3.5 py-2.5 rounded bg-[#231F1B] border border-[#F5EFE6]/10 cursor-pointer">
                    <div>
                      <div className="text-xs font-semibold text-[#F7F1E7]">3D Ray-Traced Audio Paths</div>
                      <div className="text-[10.5px] text-[#B8AC99]">
                        Live Rust 3D DDA acoustic bounce rays from beacon
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={settings.visualizeAudioRays}
                      onChange={(e) =>
                        onChange(updateSettingField(settings, 'visualizeAudioRays', e.target.checked))
                      }
                      className="accent-[#4FA392]"
                    />
                  </label>
                </div>
              </div>

              {/* 3. Live HUD Telemetry Inspector */}
              <div className="pt-3 border-t border-[#F5EFE6]/10">
                <label className="flex items-center justify-between gap-3 px-3.5 py-3 rounded bg-[#161311] border border-[#F5EFE6]/12 cursor-pointer">
                  <div>
                    <div className="text-xs font-semibold text-[#F7F1E7]">Live Debug Inspector HUD</div>
                    <div className="text-[11px] text-[#B8AC99]">
                      Pin real-time world coordinates, streaming chunk/block origin, LOD counts, RT ray budgets, and acoustics to the top-right corner.
                    </div>
                  </div>
                  <input
                    type="checkbox"
                    checked={settings.showDebugHud}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'showDebugHud', e.target.checked))
                    }
                    className="accent-[#D96B43]"
                  />
                </label>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
