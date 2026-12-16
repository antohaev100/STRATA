import { useCallback, useEffect, useRef, useState } from 'react';
import { GameHud } from './components/GameHud';
import { PauseModal } from './components/PauseModal';
import { SettingsModal } from './components/SettingsModal';
import { TitleOverlay } from './components/TitleOverlay';
import {
  StrataGameController,
  type GameMode,
  type HudSnapshot,
} from './engine/gameController';
import type { ToolId } from './engine/materials';
import { createDefaultSettings, type EngineSettings } from './engine/settings';

const INITIAL_SETTINGS = createDefaultSettings(
  typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 4,
);

const INITIAL_HUD: HudSnapshot = {
  ready: false,
  error: null,
  backend: 'WebGPU (WGSL Ray-Traced)',
  gpuLabel: 'Detecting...',
  detectedPreset: 'low',
  usingSharedArrayBuffer: false,
  activeThreads: 0,
  fps: 0,
  seed: 1042,
  voxelsEdited: 0,
  activeDebris: 0,
  activeParticles: 0,
  totalVertices: 0,
  lodCounts: [0, 0, 0, 0, 0, 64],
  playerPos: [0, 10, 0],
  originCx: -4,
  originCz: -4,
  flyMode: false,
  pointerLocked: false,
  targetHit: false,
  acoustic: {
    directGain: 0.7,
    directLpfHz: 16000,
    directPan: 0,
    rt60: 0.45,
    reverbWet: 0.18,
    enclosure: 0.25,
    avgAbsorption: 0.4,
    meanFreePath: 14,
    tracedRays: 64,
  },
  audioOutput: {
    contextState: 'uninitialized',
    rmsLevel: 0,
  },
  music: {
    active: false,
    theme: 'Valley Breeze',
    scale: 'C Lydian',
    bpm: 84,
    tension: 0,
    lastEvent: 'Ambient Exploration',
  },
  dynamicQuality: {
    masterBudget: 0.78,
    levels: {
      lighting: 0.78,
      geometry: 0.78,
      audio: 0.78,
      particles: 0.78,
      resolution: 0.78,
    },
    smoothedFps: 60,
    smoothedFrameMs: 16.67,
    targetFrameMs: 16.67,
    status: 'holding',
  },
  effectiveSettings: INITIAL_SETTINGS,
};

export default function App() {
  const canvasMountRef = useRef<HTMLDivElement | null>(null);
  const controllerRef = useRef<StrataGameController | null>(null);

  const [mode, setMode] = useState<GameMode>('title');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [activeTool, setActiveTool] = useState<ToolId>('blaster');
  const [activeMatId, setActiveMatId] = useState<number>(3);
  const [settings, setSettings] = useState<EngineSettings>(() =>
    createDefaultSettings(typeof navigator !== 'undefined' ? navigator.hardwareConcurrency : 4),
  );
  const [hud, setHud] = useState<HudSnapshot>(INITIAL_HUD);

  // Keep latest callbacks in refs so the canvas renderer mounts ONCE and never resets on HUD state changes
  const settingsRef = useRef(settings);
  settingsRef.current = settings;

  const setModeClean = useCallback((next: GameMode) => {
    setMode(next);
    if (next === 'playing') {
      setSettingsOpen(false);
    }
    controllerRef.current?.setMode(next);
  }, []);

  const handleSettingsChange = useCallback((next: EngineSettings) => {
    setSettings(next);
    controllerRef.current?.applySettings(next);
  }, []);

  const handleToggleMute = useCallback(() => {
    setSettings((prev) => {
      const next = { ...prev, muted: !prev.muted };
      controllerRef.current?.applySettings(next);
      return next;
    });
  }, []);

  useEffect(() => {
    const mount = canvasMountRef.current;
    if (!mount) return;

    const autostart = new URLSearchParams(window.location.search).get('autostart') === '1';

    const ctrl = new StrataGameController(mount, settingsRef.current, {
      onHudUpdate: (snap) => setHud(snap),
      onToolChange: (t) => setActiveTool(t),
      onMaterialChange: (m) => setActiveMatId(m),
      onModeRequest: (m) => {
        setSettingsOpen(false);
        setMode(m);
        ctrl.setMode(m);
      },
      onToggleSettings: () => {
        setSettingsOpen((open) => !open);
      },
      onToggleMute: () => {
        setSettings((prev) => {
          const next = { ...prev, muted: !prev.muted };
          ctrl.applySettings(next);
          return next;
        });
      },
    });
    controllerRef.current = ctrl;

    void ctrl.init().then(() => {
      if (autostart) {
        setMode('playing');
        ctrl.setMode('playing');
      } else {
        document.body.dataset.state = 'title';
      }
    });

    return () => {
      ctrl.dispose();
      controllerRef.current = null;
    };
  }, []);

  return (
    <main className="relative w-screen h-screen overflow-hidden bg-[#181614]">
      {/* Isolated Canvas Mount Container — never re-renders when HUD updates */}
      <div ref={canvasMountRef} className="fixed inset-0 w-full h-full" />

      {/* Title Screen */}
      {mode === 'title' && !settingsOpen && (
        <TitleOverlay
          hud={hud}
          onStart={() => setModeClean('playing')}
          onOpenSettings={() => setSettingsOpen(true)}
        />
      )}

      {/* Active Playing HUD */}
      {mode === 'playing' && (
        <GameHud
          hud={hud}
          settings={settings}
          activeTool={activeTool}
          activeMatId={activeMatId}
          onSelectTool={(t) => {
            setActiveTool(t);
            controllerRef.current?.setTool(t);
          }}
          onSelectMat={(m) => {
            setActiveMatId(m);
            controllerRef.current?.setBuildMaterial(m);
          }}
          onToggleMute={handleToggleMute}
          onToggleFly={() => controllerRef.current?.toggleFlyMode()}
          onOpenSettings={() => setSettingsOpen(true)}
          onPause={() => setModeClean('paused')}
          onRequestPointerLock={() => controllerRef.current?.requestPointerLock()}
        />
      )}

      {/* Pause Modal */}
      {mode === 'paused' && !settingsOpen && (
        <PauseModal
          hud={hud}
          onResume={() => setModeClean('playing')}
          onOpenSettings={() => setSettingsOpen(true)}
          onNewWorld={() => {
            void controllerRef.current?.regenerateWorld();
            setModeClean('playing');
          }}
          onReturnTitle={() => setModeClean('title')}
        />
      )}

      {/* Dynamic Graphics & Ray-Traced Audio Settings Modal */}
      {settingsOpen && (
        <SettingsModal
          settings={settings}
          hud={hud}
          onChange={handleSettingsChange}
          onTestAcousticPing={() => controllerRef.current?.triggerAcousticPing()}
          onRegenerateWorld={() => {
            void controllerRef.current?.regenerateWorld();
          }}
          onClose={() => setSettingsOpen(false)}
        />
      )}
    </main>
  );
}
