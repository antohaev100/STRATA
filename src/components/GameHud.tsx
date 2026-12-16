import React from 'react';
import type { HudSnapshot } from '../engine/gameController';
import { TOOLS, VOXEL_MATERIALS, type ToolId } from '../engine/materials';
import type { EngineSettings } from '../engine/settings';

interface GameHudProps {
  hud: HudSnapshot;
  settings: EngineSettings;
  activeTool: ToolId;
  activeMatId: number;
  onSelectTool: (tool: ToolId) => void;
  onSelectMat: (matId: number) => void;
  onToggleMute: () => void;
  onToggleFly: () => void;
  onOpenSettings: () => void;
  onPause: () => void;
  onRequestPointerLock: () => void;
}

const ToolIcon: React.FC<{ id: ToolId; active: boolean }> = ({ id, active }) => {
  const accent = active ? '#F5B443' : '#C7BA9F';
  switch (id) {
    case 'chisel':
      return (
        <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
          <path d="M4 20 L11 13 L13 15 L6 22 Z" fill="#8C5B38" stroke="#181614" strokeWidth="1.6" />
          <path d="M11 13 L18 4 L20 6 L13 15 Z" fill={accent} stroke="#181614" strokeWidth="1.6" />
        </svg>
      );
    case 'blaster':
      return (
        <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
          <circle cx="11" cy="14" r="6.5" fill={active ? '#D96B43' : '#7A6D63'} stroke="#181614" strokeWidth="1.8" />
          <path d="M14.5 8.5 C16 5.5 18 5 20 5" fill="none" stroke="#F5B443" strokeWidth="2" strokeLinecap="round" />
          <circle cx="20" cy="5" r="2" fill="#F5B443" />
        </svg>
      );
    case 'build':
      return (
        <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
          <polygon points="12,3 20,7.5 12,12 4,7.5" fill="#E9DEC9" stroke="#181614" strokeWidth="1.6" strokeLinejoin="round" />
          <polygon points="4,7.5 12,12 12,20.5 4,16" fill={accent} stroke="#181614" strokeWidth="1.6" strokeLinejoin="round" />
          <polygon points="20,7.5 12,12 12,20.5 20,16" fill="#5A6674" stroke="#181614" strokeWidth="1.6" strokeLinejoin="round" />
        </svg>
      );
    case 'boulder':
      return (
        <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
          <polygon points="12,3 19,7 20,15 13,21 6,18 4,10" fill={active ? '#8E9AA8' : '#6A727B'} stroke="#181614" strokeWidth="1.8" strokeLinejoin="round" />
          <polyline points="12,3 10,11 19,7" fill="none" stroke="#D5DCE4" strokeWidth="1.3" />
        </svg>
      );
    case 'ping':
      return (
        <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
          <circle cx="12" cy="12" r="3" fill="#F5B443" stroke="#181614" strokeWidth="1.6" />
          <path d="M7.5 7.5 A6.5 6.5 0 0 0 7.5 16.5" fill="none" stroke={accent} strokeWidth="2" strokeLinecap="round" />
          <path d="M16.5 7.5 A6.5 6.5 0 0 1 16.5 16.5" fill="none" stroke={accent} strokeWidth="2" strokeLinecap="round" />
          <path d="M4.5 5 A10 10 0 0 0 4.5 19" fill="none" stroke={accent} strokeWidth="1.6" strokeOpacity="0.65" strokeLinecap="round" />
          <path d="M19.5 5 A10 10 0 0 1 19.5 19" fill="none" stroke={accent} strokeWidth="1.6" strokeOpacity="0.65" strokeLinecap="round" />
        </svg>
      );
  }
};

export const GameHud: React.FC<GameHudProps> = ({
  hud,
  settings,
  activeTool,
  activeMatId,
  onSelectTool,
  onSelectMat,
  onToggleMute,
  onToggleFly,
  onOpenSettings,
  onPause,
  onRequestPointerLock,
}) => {
  const activeToolMeta = TOOLS.find((t) => t.id === activeTool) ?? TOOLS[0];
  const acousticSpace =
    hud.acoustic.enclosure > 0.62
      ? 'Enclosed Stone'
      : hud.acoustic.enclosure > 0.32
        ? 'Courtyard'
        : 'Open Valley';

  return (
    <div className="fixed inset-0 z-10 pointer-events-none flex flex-col justify-between p-4 md:p-5">
      {/* Top Perimeter Bar: Minimal Left Readout + Right Compact Utility Icons */}
      <div className="flex items-start justify-between gap-4">
        {/* Top-Left World & Acoustic Cluster */}
        <div className="bg-[#1B1815]/82 border border-[#F5EFE6]/14 rounded-md px-3.5 py-2.5 shadow-[0_6px_18px_rgba(0,0,0,0.35)]">
          <div className="flex items-baseline gap-5">
            <div>
              <div className="text-[10px] tracking-[0.14em] uppercase text-[#C7BA9F]">Carved</div>
              <div className="font-mono-num text-xl font-semibold text-[#F7F1E7] leading-tight">
                {hud.voxelsEdited}
              </div>
            </div>
            <div>
              <div className="text-[10px] tracking-[0.14em] uppercase text-[#C7BA9F]">Debris</div>
              <div className="font-mono-num text-xl font-semibold text-[#F5B443] leading-tight">
                {hud.activeDebris}
              </div>
            </div>
            <div className="hidden sm:block pl-4 border-l border-[#F5EFE6]/12">
              <div className="text-[10px] tracking-[0.14em] uppercase text-[#C7BA9F]">Acoustics</div>
              <div className="font-mono-num text-sm font-medium text-[#8ED6C7] leading-tight mt-0.5">
                {acousticSpace} · {hud.acoustic.rt60.toFixed(1)}s
              </div>
            </div>
            {settings.musicEnabled && (
              <div className="hidden md:block pl-4 border-l border-[#F5EFE6]/12">
                <div className="text-[10px] tracking-[0.14em] uppercase text-[#C7BA9F]">Score</div>
                <div className="font-mono-num text-sm font-medium text-[#E9C98E] leading-tight mt-0.5">
                  {hud.music.theme} · {hud.music.bpm} BPM
                </div>
              </div>
            )}
          </div>
          {settings.showFps && (
            <div
              data-testid="hud-fps-readout"
              className="mt-1.5 flex items-center gap-2 text-[11px] font-mono-num text-[#C7BA9F]/90"
            >
              <span className="text-[#F7F1E7] font-semibold">
                {hud.fps} FPS
              </span>
              {settings.qualityMode === 'auto_fps' && (
                <>
                  <span aria-hidden="true">/</span>
                  <span className="text-[#8ED6C7]">{settings.targetFps} tgt</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-[#F5B443]">
                    Q {Math.round(hud.dynamicQuality.masterBudget * 100)}%
                  </span>
                </>
              )}
              <span aria-hidden="true">·</span>
              <span>{hud.activeThreads}T</span>
              <span aria-hidden="true">·</span>
              <span>{(hud.totalVertices / 1000).toFixed(1)}k verts</span>
              {settings.qualityMode === 'manual' && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>Manual</span>
                </>
              )}
            </div>
          )}
        </div>

        {/* Top-Right Utility Controls (Square SVG Icon Buttons) */}
        <div className="flex items-center gap-2 pointer-events-auto">
          {!hud.pointerLocked && (
            <button
              type="button"
              tabIndex={-1}
              onClick={(e) => {
                e.currentTarget.blur();
                onRequestPointerLock();
              }}
              aria-label="Lock Mouse Look"
              title="Lock mouse cursor for FPS look (or drag anywhere on canvas)"
              className="hidden md:flex items-center gap-1.5 h-10 px-3 rounded-md bg-[#1B1815]/82 hover:bg-[#2A2521] border border-[#F5EFE6]/16 text-xs font-medium text-[#E7DDD0] cursor-pointer whitespace-nowrap shrink-0"
            >
              Lock Aim
            </button>
          )}

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleFly();
            }}
            aria-label={hud.flyMode ? 'Disable Free Fly' : 'Enable Free Fly'}
            title="Toggle Free Fly [F]"
            className={`w-10 h-10 rounded-md border flex items-center justify-center cursor-pointer transition-colors ${
              hud.flyMode
                ? 'bg-[#4FA392] border-[#F5EFE6]/40 text-[#141210]'
                : 'bg-[#1B1815]/82 hover:bg-[#2A2521] border-[#F5EFE6]/16 text-[#F5EFE6]'
            }`}
          >
            <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
              <path d="M12 4 L19 13 L14.5 13 L14.5 20 L9.5 20 L9.5 13 L5 13 Z" fill="currentColor" />
            </svg>
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleMute();
            }}
            aria-label={settings.muted ? 'Unmute Audio' : 'Mute Audio'}
            title="Mute / Unmute [M]"
            className={`w-10 h-10 rounded-md border flex items-center justify-center cursor-pointer transition-colors ${
              settings.muted
                ? 'bg-[#4A251B]/90 border-[#D96B43]/60 text-[#FFB89E]'
                : 'bg-[#1B1815]/82 hover:bg-[#2A2521] border-[#F5EFE6]/16 text-[#F5EFE6]'
            }`}
          >
            <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
              <path d="M4 9 H8 L13 5 V19 L8 15 H4 Z" fill="currentColor" />
              {settings.muted ? (
                <path d="M16 9 L21 15 M21 9 L16 15" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />
              ) : (
                <path d="M16.5 8.5 A5 5 0 0 1 16.5 15.5 M19 6 A8.5 8.5 0 0 1 19 18" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              )}
            </svg>
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onOpenSettings();
            }}
            aria-label="Graphics and Audio Settings"
            title="Graphics & Audio Settings [G]"
            className="w-10 h-10 rounded-md bg-[#1B1815]/82 hover:bg-[#2A2521] border border-[#F5EFE6]/16 text-[#F5EFE6] flex items-center justify-center cursor-pointer transition-colors"
          >
            <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
              <path d="M4 7 H20 M4 12 H20 M4 17 H20" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
              <circle cx="9" cy="7" r="2.2" fill="#D96B43" stroke="#181614" strokeWidth="1" />
              <circle cx="16" cy="12" r="2.2" fill="#F5B443" stroke="#181614" strokeWidth="1" />
              <circle cx="11" cy="17" r="2.2" fill="#4FA392" stroke="#181614" strokeWidth="1" />
            </svg>
          </button>

          <button
            type="button"
            tabIndex={-1}
            onClick={(e) => {
              e.currentTarget.blur();
              onPause();
            }}
            aria-label="Pause Game"
            title="Pause [Esc / P]"
            className="w-10 h-10 rounded-md bg-[#1B1815]/82 hover:bg-[#2A2521] border border-[#F5EFE6]/16 text-[#F5EFE6] flex items-center justify-center cursor-pointer transition-colors"
          >
            <svg viewBox="0 0 24 24" className="w-5 h-5" aria-hidden="true">
              <rect x="6" y="5" width="4" height="14" rx="1" fill="currentColor" />
              <rect x="14" y="5" width="4" height="14" rx="1" fill="currentColor" />
            </svg>
          </button>
        </div>
      </div>

      {/* Live Debug Telemetry Overlay (top-right, toggled in Settings -> Debug & Visuals) */}
      {(settings.showDebugHud || settings.debugRenderMode !== 'lit') && (
        <div
          data-testid="debug-hud-overlay"
          className="fixed right-4 md:right-5 top-[72px] z-10 w-64 bg-[#161311]/88 border border-[#F5EFE6]/16 rounded-md px-3 py-2.5 text-[11px] font-mono-num text-[#E7DDD0] shadow-[0_8px_24px_rgba(0,0,0,0.45)] space-y-1.5"
        >
          <div className="flex items-center justify-between border-b border-[#F5EFE6]/10 pb-1">
            <span className="text-[10px] font-semibold uppercase tracking-[0.14em] text-[#8ED6C7]">
              Debug Inspector
            </span>
            {settings.debugRenderMode !== 'lit' && (
              <span className="px-1.5 py-0.5 rounded bg-[#D96B43]/30 text-[#FFB89E] text-[10px] uppercase">
                {settings.debugRenderMode}
              </span>
            )}
          </div>
          {settings.showDebugHud && (() => {
            const [px, py, pz] = hud.playerPos;
            const cx = Math.floor(px / 3.2);
            const cz = Math.floor(pz / 3.2);
            const bx = Math.floor(px / 32);
            const bz = Math.floor(pz / 32);
            const eff = hud.effectiveSettings;
            return (
              <div className="space-y-1 text-[10.5px] leading-snug">
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Pos (m)</span>
                  <span>{px.toFixed(1)}, {py.toFixed(1)}, {pz.toFixed(1)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Chunk / Block</span>
                  <span>({cx},{cz}) · B({bx},{bz})</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">10cm Portal</span>
                  <span>({hud.originCx},{hud.originCz}) → 8×8</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Frame / Gov</span>
                  <span>
                    {hud.dynamicQuality.smoothedFrameMs.toFixed(1)}ms · Q {Math.round(hud.dynamicQuality.masterBudget * 100)}%
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">LODs / View</span>
                  <span className="text-[#F5B443]">{hud.lodCounts.join('/')} · {Math.round(eff.viewDistance)}m</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">RT Light / GI</span>
                  <span>{eff.rtShadowSamples.toFixed(1)} shd · {eff.rtGiRays.toFixed(1)} GI</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Surf / Smooth</span>
                  <span>{Math.round(eff.surfaceDetail * 100)}% / {Math.round(eff.terrainSmooth * 100)}%</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Particles</span>
                  <span>{hud.activeParticles}/{eff.particleBudget} · {hud.activeDebris}d</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-[#B8AC99]">Audio RT</span>
                  <span className="text-[#8ED6C7]">
                    {eff.audioRayCount}r×{eff.audioMaxBounces}b · {Math.round(hud.acoustic.enclosure * 100)}% enc
                  </span>
                </div>
              </div>
            );
          })()}
        </div>
      )}

      {/* Exact Center Viewport Crosshair */}
      <div className="fixed left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 pointer-events-none">
        <svg viewBox="0 0 28 28" className="w-7 h-7" aria-hidden="true">
          <circle
            cx="14"
            cy="14"
            r={hud.targetHit ? 3.2 : 2.2}
            fill="none"
            stroke="#181614"
            strokeWidth="3"
          />
          <circle
            cx="14"
            cy="14"
            r={hud.targetHit ? 3.2 : 2.2}
            fill="none"
            stroke={hud.targetHit ? '#F5B443' : '#F7F1E7'}
            strokeWidth="1.6"
          />
          <path
            d="M14 4 V8 M14 20 V24 M4 14 H8 M20 14 H24"
            stroke="#181614"
            strokeWidth="3"
            strokeLinecap="round"
          />
          <path
            d="M14 4 V8 M14 20 V24 M4 14 H8 M20 14 H24"
            stroke="#F7F1E7"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        </svg>
      </div>

      {/* Bottom-Center Compact Tool & Material Dock */}
      <div className="flex flex-col items-center gap-2">
        {/* Material Palette (only shown when Build tool is active) */}
        {activeTool === 'build' && (
          <div className="pointer-events-auto flex items-center gap-1.5 bg-[#1B1815]/88 border border-[#F5EFE6]/16 rounded-md px-2.5 py-1.5 shadow-[0_6px_18px_rgba(0,0,0,0.4)]">
            {VOXEL_MATERIALS.map((mat) => {
              const selected = mat.id === activeMatId;
              return (
                <button
                  key={mat.id}
                  type="button"
                  tabIndex={-1}
                  onClick={(e) => {
                    e.currentTarget.blur();
                    onSelectMat(mat.id);
                  }}
                  aria-label={`Select ${mat.name} (${mat.absorptionLabel})`}
                  title={`${mat.name} · Acoustic absorption ${mat.absorptionLabel}`}
                  className={`flex items-center gap-1.5 px-2 py-1 rounded text-xs cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                    selected
                      ? 'bg-[#F5EFE6]/16 text-[#FFF9F2] ring-1 ring-[#F5B443]'
                      : 'text-[#C7BA9F] hover:bg-[#F5EFE6]/10'
                  }`}
                >
                  <span
                    className="w-3.5 h-3.5 rounded-[2px] border border-[#181614] shrink-0"
                    style={{ backgroundColor: mat.swatch }}
                  />
                  <span className="hidden lg:inline">{mat.name}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* 5-Tool Hotbar */}
        <div className="pointer-events-auto flex items-center gap-1.5 bg-[#1B1815]/88 border border-[#F5EFE6]/16 rounded-md p-1.5 shadow-[0_8px_24px_rgba(0,0,0,0.45)]">
          {TOOLS.map((t) => {
            const active = t.id === activeTool;
            return (
              <button
                key={t.id}
                type="button"
                tabIndex={-1}
                onClick={(e) => {
                  e.currentTarget.blur();
                  onSelectTool(t.id);
                }}
                aria-label={`${t.name} tool: ${t.role}`}
                className={`relative flex items-center gap-2 px-3 py-2 rounded transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-[#D96B43]/28 text-[#FFF9F2] ring-1 ring-[#D96B43]'
                    : 'text-[#C7BA9F] hover:bg-[#F5EFE6]/10 hover:text-[#F5EFE6]'
                }`}
              >
                <span className="font-mono-num text-[10px] text-[#E5C89B]/80">{t.key}</span>
                <ToolIcon id={t.id} active={active} />
                <span className="text-xs font-semibold hidden sm:inline">{t.name}</span>
              </button>
            );
          })}
        </div>

        {/* Concise active tool role clue */}
        <div className="bg-[#1B1815]/82 border border-[#F5EFE6]/12 rounded px-3 py-1 text-[11px] text-[#E7DDD0] tracking-wide">
          {activeToolMeta.name} · {activeToolMeta.role} · Drag to look · Click to act
        </div>
      </div>
    </div>
  );
};
