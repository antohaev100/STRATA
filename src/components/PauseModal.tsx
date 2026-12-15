import React from 'react';
import type { HudSnapshot } from '../engine/gameController';

interface PauseModalProps {
  hud: HudSnapshot;
  onResume: () => void;
  onOpenSettings: () => void;
  onNewWorld: () => void;
  onReturnTitle: () => void;
}

export const PauseModal: React.FC<PauseModalProps> = ({
  hud,
  onResume,
  onOpenSettings,
  onNewWorld,
  onReturnTitle,
}) => {
  return (
    <div
      className="fixed inset-0 z-30 flex items-center justify-center p-4 bg-[#100E0C]/72"
      role="dialog"
      aria-modal="true"
      aria-label="Game Paused"
    >
      <div className="w-full max-w-md bg-[#1C1916] border border-[#F5EFE6]/18 rounded-lg p-6 shadow-[0_24px_60px_rgba(0,0,0,0.6)]">
        <h2 className="font-display text-2xl font-bold text-[#F7F1E7] tracking-tight">
          Paused
        </h2>
        <p className="text-xs text-[#C7BA9F] mt-1">
          Valley Seed #{hud.seed} · Simulation Frozen
        </p>

        {/* 3 World-Matched Tabular Stat Tiles */}
        <div className="grid grid-cols-3 gap-3 my-5 py-4 border-y border-[#F5EFE6]/12">
          <div>
            <div className="text-[10px] uppercase tracking-[0.12em] text-[#C7BA9F]">Edited</div>
            <div className="font-mono-num text-lg font-semibold text-[#F7F1E7] mt-0.5">
              {hud.voxelsEdited}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-[0.12em] text-[#C7BA9F]">Debris</div>
            <div className="font-mono-num text-lg font-semibold text-[#F5B443] mt-0.5">
              {hud.activeDebris}
            </div>
          </div>
          <div>
            <div className="text-[10px] uppercase tracking-[0.12em] text-[#C7BA9F]">Room RT60</div>
            <div className="font-mono-num text-lg font-semibold text-[#8ED6C7] mt-0.5">
              {hud.acoustic.rt60.toFixed(1)}s
            </div>
          </div>
        </div>

        <div className="flex flex-col gap-2.5">
          <button
            type="button"
            onClick={onResume}
            className="w-full py-3 rounded-md bg-[#D96B43] hover:bg-[#E47951] text-[#FFF9F2] font-display font-bold text-sm tracking-wide cursor-pointer"
          >
            Resume World
          </button>
          <button
            type="button"
            onClick={onOpenSettings}
            className="w-full py-2.5 rounded-md bg-[#27231F] hover:bg-[#332D28] border border-[#F5EFE6]/14 text-[#F5EFE6] text-sm font-medium cursor-pointer"
          >
            Graphics & Audio Settings
          </button>
          <div className="grid grid-cols-2 gap-2.5 pt-1">
            <button
              type="button"
              onClick={onNewWorld}
              className="py-2.5 rounded-md bg-[#231F1C] hover:bg-[#2F2A26] border border-[#F5EFE6]/12 text-[#D8CEC0] text-xs font-medium cursor-pointer"
            >
              New Valley Seed
            </button>
            <button
              type="button"
              onClick={onReturnTitle}
              className="py-2.5 rounded-md bg-[#231F1C] hover:bg-[#2F2A26] border border-[#F5EFE6]/12 text-[#D8CEC0] text-xs font-medium cursor-pointer"
            >
              Title Screen
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
