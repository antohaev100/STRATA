import React from 'react';
import type { HudSnapshot } from '../engine/gameController';

interface TitleOverlayProps {
  hud: HudSnapshot;
  onStart: () => void;
  onOpenSettings: () => void;
}

export const TitleOverlay: React.FC<TitleOverlayProps> = ({
  hud,
  onStart,
  onOpenSettings,
}) => {
  return (
    <div
      className="fixed inset-0 z-20 flex flex-col justify-between pointer-events-none"
      style={{
        background:
          'linear-gradient(95deg, rgba(20, 17, 14, 0.84) 0%, rgba(20, 17, 14, 0.44) 38%, rgba(20, 17, 14, 0.0) 68%)',
      }}
    >
      {/* Upper spacer to frame the title cleanly in the calm left third */}
      <div className="h-12" />

      {/* Left-third Title Lockup & Actions */}
      <div className="px-8 md:px-14 max-w-lg pointer-events-auto">
        {/* Bespoke Geometric Voxel Prism SVG Title Lockup */}
        <div className="mb-6">
          <svg
            viewBox="0 0 440 96"
            className="w-80 md:w-96 h-auto drop-shadow-[0_6px_18px_rgba(0,0,0,0.45)]"
            role="img"
            aria-label="STRATA"
          >
            {/* Layered chiseled voxel prism emblem */}
            <g transform="translate(4, 12)">
              {/* Top sunlit limestone diamond */}
              <polygon points="32,2 60,16 32,30 4,16" fill="#E9DEC9" stroke="#1B1815" strokeWidth="2.5" strokeLinejoin="round" />
              {/* Left terracotta stratum */}
              <polygon points="4,16 32,30 32,50 4,36" fill="#D4653E" stroke="#1B1815" strokeWidth="2.5" strokeLinejoin="round" />
              {/* Right deep slate stratum */}
              <polygon points="60,16 32,30 32,50 60,36" fill="#465362" stroke="#1B1815" strokeWidth="2.5" strokeLinejoin="round" />
              {/* Detached floating top-right amber core cube */}
              <polygon points="46,42 58,48 46,54 34,48" fill="#F5B443" stroke="#1B1815" strokeWidth="2" strokeLinejoin="round" />
              <polygon points="34,48 46,54 46,66 34,60" fill="#C97E24" stroke="#1B1815" strokeWidth="2" strokeLinejoin="round" />
              <polygon points="58,48 46,54 46,66 58,60" fill="#8C4E18" stroke="#1B1815" strokeWidth="2" strokeLinejoin="round" />
            </g>

            {/* Wordmark */}
            <text
              x="82"
              y="58"
              fill="#F7F1E7"
              stroke="#1B1815"
              strokeWidth="4"
              paintOrder="stroke fill"
              fontFamily="'Bricolage Grotesque', system-ui, sans-serif"
              fontWeight="800"
              fontSize="54"
              letterSpacing="5"
            >
              STRATA
            </text>
            <text
              x="85"
              y="80"
              fill="#E5C89B"
              fontFamily="'DM Sans', system-ui, sans-serif"
              fontWeight="600"
              fontSize="12.5"
              letterSpacing="1.8"
            >
              RUST · WEBGPU · RAY-TRACED VOXELS
            </text>
          </svg>
        </div>

        <p className="text-[15px] leading-relaxed text-[#E7DDD0] max-w-sm mb-8">
          Sculpt, shatter, and collapse a sunlit procedural valley with vertex-colored geometry, rigid-body debris, and live ray-traced light and acoustics.
        </p>

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            data-start="true"
            onClick={onStart}
            disabled={!hud.ready && !hud.error}
            className="px-7 py-3.5 rounded-md bg-[#D96B43] hover:bg-[#E47951] active:translate-y-[1px] text-[#FFF9F2] font-display font-bold text-base tracking-wide shadow-[0_6px_20px_rgba(217,107,67,0.35)] transition-transform transition-colors duration-150 cursor-pointer disabled:opacity-60 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5EFE6]"
          >
            {hud.ready ? 'Enter World' : 'Compiling World...'}
          </button>

          <button
            type="button"
            onClick={onOpenSettings}
            className="px-5 py-3.5 rounded-md bg-[#231F1C]/90 hover:bg-[#2F2A26] border border-[#F5EFE6]/20 text-[#F5EFE6] font-medium text-sm transition-colors duration-150 cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#F5EFE6]"
          >
            Graphics & Audio
          </button>
        </div>

        {hud.error && (
          <p className="mt-4 text-sm text-[#FF9B7A] bg-[#2B1712]/90 border border-[#D96B43]/50 rounded px-3.5 py-2">
            Engine error: {hud.error}
          </p>
        )}
      </div>

      {/* Flat borderless bottom control hint with measured contrast scrim */}
      <div
        className="px-8 md:px-14 pt-8 pb-5 flex flex-wrap items-center justify-between gap-4 text-xs text-[#F5EFE6] tracking-wide"
        style={{
          background:
            'linear-gradient(to top, rgba(16, 14, 12, 0.78) 0%, rgba(16, 14, 12, 0.35) 60%, rgba(16, 14, 12, 0) 100%)',
        }}
      >
        <span>
          WASD Move · Space Jump · Click Carve / Blast · Right-Click Place · 1–5 Tools · G Settings · Esc Pause
        </span>
        <span className="font-mono-num text-[#F2D5A5]">
          {hud.ready ? `${hud.backend} · ${hud.activeThreads} Workers` : 'Initializing Rust WASM'}
        </span>
      </div>
    </div>
  );
};
