import React, { useState } from 'react';
import type { HudSnapshot } from '../engine/gameController';
import {
  applyAudioPreset,
  applyQualityPreset,
  estimateRayBudgetPerFrame,
  updateSettingField,
  type AoMode,
  type AudioPresetId,
  type EngineSettings,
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

const SHADOW_STEPS: Array<0 | 1 | 2 | 4 | 8> = [0, 1, 2, 4, 8];
const GI_STEPS: Array<0 | 2 | 4 | 8> = [0, 2, 4, 8];

export const SettingsModal: React.FC<SettingsModalProps> = ({
  settings,
  hud,
  onChange,
  onTestAcousticPing,
  onRegenerateWorld,
  onClose,
}) => {
  const [tab, setTab] = useState<'video' | 'audio' | 'engine'>('video');
  const budget = estimateRayBudgetPerFrame(settings);

  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center p-4 bg-[#100E0C]/76"
      role="dialog"
      aria-modal="true"
      aria-label="Graphics and Audio Settings"
    >
      <div className="w-full max-w-2xl max-h-[88vh] flex flex-col bg-[#1C1916] border border-[#F5EFE6]/18 rounded-lg shadow-[0_24px_60px_rgba(0,0,0,0.65)] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-[#F5EFE6]/12">
          <div>
            <h2 className="font-display text-xl font-bold text-[#F7F1E7]">
              Graphics & Acoustic Settings
            </h2>
            <p className="text-xs text-[#C7BA9F] mt-0.5">
              Dynamic real-time tuning · {budget.gpuRaysPerPixel} GPU rays/px · {budget.audioRaySegments} audio ray steps
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close Settings"
            className="px-3.5 py-2 rounded-md bg-[#2A2521] hover:bg-[#37302B] text-xs font-semibold text-[#F5EFE6] cursor-pointer whitespace-nowrap shrink-0"
          >
            Done
          </button>
        </div>

        {/* Master Quality Preset Bar */}
        <div className="px-6 py-3.5 bg-[#161311] border-b border-[#F5EFE6]/10">
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-medium text-[#C7BA9F]">Master Quality Preset</span>
            {settings.preset === 'custom' && (
              <span className="text-xs font-mono-num text-[#F5B443]">Custom Profile</span>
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
                  className={`px-2.5 py-2 rounded text-xs font-semibold transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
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

        {/* Section Tabs */}
        <div className="flex items-center gap-1 px-6 pt-3 border-b border-[#F5EFE6]/10">
          {([
            ['video', 'Video & Ray Tracing'],
            ['audio', 'Ray-Traced Audio'],
            ['engine', 'Threads & World'],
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
          {tab === 'video' && (
            <>
              {/* Resolution Scale */}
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
                  min={0.5}
                  max={1.5}
                  step={0.05}
                  value={settings.resolutionScale}
                  onChange={(e) =>
                    onChange(updateSettingField(settings, 'resolutionScale', Number(e.target.value)))
                  }
                  className="strata-range w-full"
                />
              </div>

              {/* Ray-Traced Sun Shadows */}
              <div>
                <div className="flex justify-between text-xs mb-2">
                  <span className="text-[#E7DDD0] font-medium">Ray-Traced Sun Shadows (3D DDA)</span>
                  <span className="font-mono-num text-[#C7BA9F]">
                    {settings.rtShadowSamples === 0
                      ? 'Off'
                      : settings.rtShadowSamples === 1
                        ? '1 Hard Ray'
                        : `${settings.rtShadowSamples} Soft Penumbra Rays`}
                  </span>
                </div>
                <div className="grid grid-cols-5 gap-1.5">
                  {SHADOW_STEPS.map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => onChange(updateSettingField(settings, 'rtShadowSamples', n))}
                      className={`py-1.5 rounded text-xs font-mono-num cursor-pointer ${
                        settings.rtShadowSamples === n
                          ? 'bg-[#D96B43] text-[#FFF9F2] font-semibold'
                          : 'bg-[#26221E] text-[#D8CEC0] hover:bg-[#312C27]'
                      }`}
                    >
                      {n === 0 ? 'Off' : `${n}x`}
                    </button>
                  ))}
                </div>
              </div>

              {/* Ray-Traced GI Bounces */}
              <div>
                <div className="flex justify-between text-xs mb-2">
                  <span className="text-[#E7DDD0] font-medium">
                    Ray-Traced Global Illumination (Bounce Rays)
                  </span>
                  <span className="font-mono-num text-[#C7BA9F]">
                    {settings.rtGiRays === 0 ? 'Hemisphere Fill' : `${settings.rtGiRays} Bounce Rays / px`}
                  </span>
                </div>
                <div className="grid grid-cols-4 gap-1.5">
                  {GI_STEPS.map((n) => (
                    <button
                      key={n}
                      type="button"
                      onClick={() => onChange(updateSettingField(settings, 'rtGiRays', n))}
                      className={`py-1.5 rounded text-xs font-mono-num cursor-pointer ${
                        settings.rtGiRays === n
                          ? 'bg-[#D96B43] text-[#FFF9F2] font-semibold'
                          : 'bg-[#26221E] text-[#D8CEC0] hover:bg-[#312C27]'
                      }`}
                    >
                      {n === 0 ? 'Off' : `${n} Rays`}
                    </button>
                  ))}
                </div>
              </div>

              {/* Ambient Occlusion & Sky Quality */}
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <span className="block text-xs text-[#E7DDD0] font-medium mb-2">
                    Ambient Occlusion
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(['off', 'vertex', 'raytraced'] as AoMode[]).map((m) => (
                      <button
                        key={m}
                        type="button"
                        onClick={() => onChange(updateSettingField(settings, 'aoMode', m))}
                        className={`py-1.5 rounded text-xs capitalize cursor-pointer ${
                          settings.aoMode === m
                            ? 'bg-[#4FA392] text-[#141210] font-semibold'
                            : 'bg-[#26221E] text-[#D8CEC0] hover:bg-[#312C27]'
                        }`}
                      >
                        {m === 'raytraced' ? 'RT AO' : m}
                      </button>
                    ))}
                  </div>
                </div>

                <div>
                  <span className="block text-xs text-[#E7DDD0] font-medium mb-2">
                    Atmospheric Sky Shader
                  </span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(['fast', 'physical'] as const).map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => onChange(updateSettingField(settings, 'skyQuality', q))}
                        className={`py-1.5 rounded text-xs capitalize cursor-pointer ${
                          settings.skyQuality === q
                            ? 'bg-[#4FA392] text-[#141210] font-semibold'
                            : 'bg-[#26221E] text-[#D8CEC0] hover:bg-[#312C27]'
                        }`}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {/* Shadow Distance & Debris Budget */}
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
                    min={16}
                    max={96}
                    step={4}
                    value={settings.rtShadowDistance}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'rtShadowDistance', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-xs mb-1.5">
                    <label htmlFor="debris-cap" className="text-[#E7DDD0] font-medium">
                      Physics Debris Budget
                    </label>
                    <span className="font-mono-num text-[#F5B443]">{settings.debrisCap} bodies</span>
                  </div>
                  <input
                    id="debris-cap"
                    type="range"
                    min={32}
                    max={512}
                    step={16}
                    value={settings.debrisCap}
                    onChange={(e) =>
                      onChange(updateSettingField(settings, 'debrisCap', Number(e.target.value)))
                    }
                    className="strata-range w-full"
                  />
                </div>
              </div>

              {/* Dynamic Sun Elevation, Azimuth, FOV */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-[#F5EFE6]/10">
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

          {tab === 'audio' && (
            <>
              <div>
                <span className="block text-xs text-[#E7DDD0] font-medium mb-2">
                  Ray-Traced Audio Quality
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
                    step={8}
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

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                <label className="flex items-center justify-between gap-2 px-3 py-2.5 rounded bg-[#24201C] border border-[#F5EFE6]/10 text-xs text-[#E7DDD0] cursor-pointer">
                  <span>Early Reflections</span>
                  <input
                    type="checkbox"
                    checked={settings.earlyReflections}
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
                    checked={settings.dynamicReverb}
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
                  Parallelizes chunk face-culling, vertex AO, and ray-traced acoustics across Web Workers.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-[#F5EFE6]/10 text-xs">
                <div>
                  <div className="text-[#C7BA9F] mb-0.5">Active Graphics Pipeline</div>
                  <div className="font-mono-num text-[#F7F1E7] font-semibold">{hud.backend}</div>
                </div>
                <div>
                  <div className="text-[#C7BA9F] mb-0.5">SharedArrayBuffer Isolation</div>
                  <div className="font-mono-num text-[#8ED6C7] font-semibold">
                    {hud.usingSharedArrayBuffer
                      ? 'Active (COOP/COEP Isolated)'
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
                  Generate New Valley
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
