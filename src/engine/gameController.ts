// Master Game Controller bridging Rust WASM simulation, SharedArrayBuffer Worker Pool,
// WebGPU/WebGL2 Renderer, and Ray-Traced Web Audio Engine.

import { RayTracedAudioEngine, type AcousticMetricsSnapshot } from './acousticAudio';
import { VOXEL_MATERIALS, type ToolId } from './materials';
import { cameraForwardFromYawPitch } from './math';
import type { MusicStatusSnapshot } from './proceduralMusic';
import {
  applyDynamicLevelsToSettings,
  computeChunkLodForDistance,
  DynamicQualityGovernor,
} from './qualityGovernor';
import type { RendererBackend, StrataRenderer } from './rendererTypes';
import {
  computeSunDirection,
  detectHardwareStartingPreset,
  initialBudgetForPreset,
  QUALITY_PRESETS,
  type DynamicQualityState,
  type EngineSettings,
  type QualityPresetId,
} from './settings';
import { loadStrataWasm, type StrataWasmExports } from './wasmBridge';
import { WebGlStrataRenderer } from './webglRenderer';
import { WebGpuStrataRenderer } from './webgpuRenderer';
import { VoxelWorkerPool, type ChunkMeshJob, type FarBlockMeshJob } from './workerPool';

export type GameMode = 'title' | 'playing' | 'paused';

export interface HudSnapshot {
  ready: boolean;
  error: string | null;
  backend: RendererBackend;
  gpuLabel: string;
  detectedPreset: Exclude<QualityPresetId, 'custom'>;
  usingSharedArrayBuffer: boolean;
  activeThreads: number;
  fps: number;
  seed: number;
  voxelsEdited: number;
  activeDebris: number;
  activeParticles: number;
  totalVertices: number;
  lodCounts: [number, number, number, number, number, number];
  playerPos: [number, number, number];
  originCx: number;
  originCz: number;
  flyMode: boolean;
  pointerLocked: boolean;
  targetHit: boolean;
  acoustic: AcousticMetricsSnapshot;
  audioOutput: { contextState: string; rmsLevel: number };
  music: MusicStatusSnapshot;
  dynamicQuality: DynamicQualityState;
  effectiveSettings: EngineSettings;
}

export class StrataGameController {
  private container: HTMLElement;
  private canvas: HTMLCanvasElement;
  private wasm: StrataWasmExports | null = null;
  private pool: VoxelWorkerPool | null = null;
  private renderer: StrataRenderer | null = null;
  private audio = new RayTracedAudioEngine();

  private mode: GameMode = 'title';
  private settings: EngineSettings;
  private effectiveSettings: EngineSettings;
  private governor = new DynamicQualityGovernor();
  private dynamicState: DynamicQualityState;
  private lastAppliedResScale = 1.0;
  private lastResResizeAt = 0;
  private lastAppliedDebrisCap = -1;
  private lastAppliedParticleBudget = -1;
  private lastMeshedTerrainSmooth = -1;
  private detectedPreset: Exclude<QualityPresetId, 'custom'> = 'low';
  private userModifiedSettings = false;

  private tool: ToolId = 'blaster';
  private buildMatId = 3; // Limestone
  private seed = 1042;
  private flyMode = false;

  // Player look & camera juice
  private yaw = 0.0;
  private pitch = -0.05;
  private trauma = 0.0;
  private hitstopTimer = 0.0;
  private simTime = 0.0;
  private lastStepTime = 0;
  private lastFootstepDist = 0;

  // Input hub (separated held vs edge-triggered)
  private keysHeld = new Set<string>();
  private jumpEdge = false;
  private isDraggingLook = false;
  private lastPointerX = 0;
  private lastPointerY = 0;
  private dragDist = 0;
  private pointerLocked = false;

  // Frame loop & async worker coordination
  private frameHandle = 0;
  private disposed = false;
  private resizeObserver: ResizeObserver | null = null;
  private cssW = 1280;
  private cssH = 720;

  // Audio ray-tracing throttle
  private audioTraceBusy = false;
  private lastAudioTraceAt = 0;
  private audioVisSegments: Float32Array | null = null;

  // 3D Octree Leaf Brick LOD tracking (8x9x8 = 576 toroidal 3.2m³ bricks + far horizon clipmap)
  private originCx = -4;
  private originCz = -4;
  private dirtyChunks = new Set<number>();
  private chunkLods = new Uint8Array(576);
  private chunkVertexCounts = new Int32Array(576);
  private farBlockVerts = new Map<string, number>();
  private farMeshInFlight = false;
  private lastFarEvalAt = 0;
  private lastLodEvalAt = 0;
  private lastMusicEnvAt = 0;
  private meshInFlight = false;
  private sunDirtyForCpuBake = false;
  private lastBakedSunKey = '';

  // FPS & throttled HUD updates (<= 8Hz so React never re-renders at 60Hz)
  private fpsFrames = 0;
  private fpsWindowStart = 0;
  private currentFps = 60;
  private lastHudPush = 0;
  private onHudUpdate: (snap: HudSnapshot) => void;
  private onToolChange: (tool: ToolId) => void;
  private onMaterialChange: (matId: number) => void;
  private onModeRequest: (mode: GameMode) => void;
  private onToggleSettings: () => void;
  private onToggleMute: () => void;

  // Cached player state from Rust
  private eyePos: [number, number, number] = [48.5, 16.5, 21.5];
  private playerSpeed = 0;
  private beaconPos: [number, number, number] = [66.5, 20.0, 46.5];
  private voxelsEdited = 0;
  private activeDebris = 0;
  private activeParticles = 0;
  private targetVoxel: [number, number, number] | null = null;
  private placeVoxel: [number, number, number] | null = null;

  constructor(
    container: HTMLElement,
    initialSettings: EngineSettings,
    callbacks: {
      onHudUpdate: (snap: HudSnapshot) => void;
      onToolChange: (tool: ToolId) => void;
      onMaterialChange: (matId: number) => void;
      onModeRequest: (mode: GameMode) => void;
      onToggleSettings: () => void;
      onToggleMute: () => void;
    },
  ) {
    this.container = container;
    this.settings = initialSettings;
    this.dynamicState = this.governor.getState(initialSettings);
    this.effectiveSettings =
      initialSettings.qualityMode === 'auto_fps'
        ? applyDynamicLevelsToSettings(initialSettings, this.dynamicState.levels)
        : initialSettings;
    this.lastAppliedResScale = this.effectiveSettings.resolutionScale;
    this.onHudUpdate = callbacks.onHudUpdate;
    this.onToolChange = callbacks.onToolChange;
    this.onMaterialChange = callbacks.onMaterialChange;
    this.onModeRequest = callbacks.onModeRequest;
    this.onToggleSettings = callbacks.onToggleSettings;
    this.onToggleMute = callbacks.onToggleMute;

    this.canvas = document.createElement('canvas');
    this.canvas.className = 'block w-full h-full outline-none';
    this.canvas.dataset.testid = 'strata-canvas';
    this.canvas.tabIndex = 0;
    this.container.appendChild(this.canvas);
  }

  public async init(): Promise<void> {
    try {
      // 1. Load real compiled Rust WASM engine
      const { exports: wasm, wasmBytes } = await loadStrataWasm('./strata_engine.wasm');
      if (this.disposed) return;
      this.wasm = wasm;
      wasm.init_world(this.seed);
      this.originCx = wasm.get_origin_cx();
      this.originCz = wasm.get_origin_cz();
      wasm.set_debris_cap(this.effectiveSettings.debrisCap);
      wasm.set_particle_budget(this.effectiveSettings.particleBudget);
      this.lastAppliedDebrisCap = this.effectiveSettings.debrisCap;
      this.lastAppliedParticleBudget = this.effectiveSettings.particleBudget;
      this.syncBeaconFromWasm();
      this.stepRustOnce();
      this.yaw = Math.atan2(this.beaconPos[0] - this.eyePos[0], this.beaconPos[2] - this.eyePos[2]);
      this.pitch = -0.05;

      // 2. Initialize WebGPU (primary) or zero-texture WebGL2 fallback
      let renderer: StrataRenderer | null = await WebGpuStrataRenderer.tryCreate(this.canvas);
      if (!renderer) {
        renderer = new WebGlStrataRenderer(this.canvas);
      }
      if (this.disposed) {
        renderer.dispose();
        return;
      }
      this.renderer = renderer;

      // 2b. Detect hardware baseline for starting governor budget & manual fallback preset
      const deviceMemoryGb = (navigator as unknown as { deviceMemory?: number }).deviceMemory;
      this.detectedPreset = detectHardwareStartingPreset({
        gpuLabel: renderer.gpuLabel,
        isSoftware: renderer.isSoftware,
        hardwareConcurrency: navigator.hardwareConcurrency,
        deviceMemoryGb,
      });
      if (!this.userModifiedSettings) {
        this.settings = {
          ...this.settings,
          ...QUALITY_PRESETS[this.detectedPreset],
          preset: this.detectedPreset,
        };
        const startBudget = initialBudgetForPreset(this.detectedPreset);
        this.governor.reset(startBudget);
        this.dynamicState = this.governor.getState(this.settings);
        this.effectiveSettings =
          this.settings.qualityMode === 'auto_fps'
            ? applyDynamicLevelsToSettings(this.settings, this.dynamicState.levels)
            : this.settings;
        wasm.set_debris_cap(this.effectiveSettings.debrisCap);
        wasm.set_particle_budget(this.effectiveSettings.particleBudget);
        this.lastAppliedDebrisCap = this.effectiveSettings.debrisCap;
        this.lastAppliedParticleBudget = this.effectiveSettings.particleBudget;
      }

      // 3. Spin up SharedArrayBuffer-backed Multithreaded Web Worker Pool
      const worldLen = wasm.get_world_len();
      const pool = new VoxelWorkerPool(wasmBytes, worldLen, this.seed);
      this.pool = pool;
      const voxels = this.getWorldVoxelView();
      await pool.setThreadCount(this.settings.workerThreads, voxels, this.seed, this.originCx, this.originCz);
      if (this.disposed) return;

      // 4. Upload 10cm voxel grid to WebGPU storage buffer & mesh all 576 3D octree bricks (8x9x8) in parallel!
      renderer.uploadVoxelGrid(voxels);
      const allChunks: ChunkMeshJob[] = [];
      for (let cy = 0; cy < 9; cy++) {
        for (let dz = 0; dz < 8; dz++) {
          for (let dx = 0; dx < 8; dx++) {
            const cx = this.originCx + dx;
            const cz = this.originCz + dz;
            const slot = this.toroidalBrickSlot(cx, cy, cz);
            const dist3d = this.dist3dToBrick(cx, cy, cz, this.eyePos[0], this.eyePos[1], this.eyePos[2]);
            const lod = computeChunkLodForDistance(
              dist3d,
              this.effectiveSettings.lodQuality,
              this.effectiveSettings.minLod,
              this.effectiveSettings.maxLod,
              this.effectiveSettings.lodCurve,
            );
            this.chunkLods[slot] = lod;
            allChunks.push({ cx, cy, cz, slot, lod });
          }
        }
      }
      const sun = computeSunDirection(this.settings.sunElevation, this.settings.sunAzimuth);
      this.lastBakedSunKey = `${Math.round(this.settings.sunElevation)}_${Math.round(this.settings.sunAzimuth)}_${this.effectiveSettings.rtShadowSamples > 0.05 ? 1 : 0}`;
      this.lastMeshedTerrainSmooth = this.effectiveSettings.terrainSmooth;
      const meshes = await pool.meshChunksParallel(
        allChunks,
        sun[0], sun[1], sun[2],
        renderer.needsCpuShadowBake && this.effectiveSettings.rtShadowSamples > 0.05,
        this.effectiveSettings.rtShadowDistance,
        this.lastMeshedTerrainSmooth,
      );
      if (this.disposed) return;
      for (const m of meshes) {
        if (m.slot >= 0 && m.slot < 576) {
          this.chunkVertexCounts[m.slot] = m.vertexCount;
          this.chunkLods[m.slot] = m.lod;
        }
      }
      renderer.uploadChunkMeshes(meshes);

      // 5. Initial resize & listeners
      const rect = this.container.getBoundingClientRect();
      this.cssW = Math.max(320, rect.width || window.innerWidth);
      this.cssH = Math.max(240, rect.height || window.innerHeight);
      this.lastAppliedResScale = this.effectiveSettings.resolutionScale;
      renderer.resize(this.cssW, this.cssH, this.lastAppliedResScale);

      this.attachEvents();
      this.stepRustOnce();
      this.pushHudSnapshot(true);

      // Kick off first async acoustic ray trace & far-horizon streaming
      void this.triggerAudioTrace();
      this.updateFarHorizonBlocks(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);

      // Start render/sim loop
      this.lastStepTime = performance.now();
      this.fpsWindowStart = this.lastStepTime;
      this.tick();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.onHudUpdate({
        ready: false,
        error: msg,
        backend: 'WebGL2 (Vertex-RT Fallback)',
        gpuLabel: 'Unavailable',
        detectedPreset: 'low',
        usingSharedArrayBuffer: false,
        activeThreads: 0,
        fps: 0,
        seed: this.seed,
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
        acoustic: this.audio.metrics,
        audioOutput: { contextState: 'uninitialized', rmsLevel: 0 },
        music: this.audio.music.status,
        dynamicQuality: this.dynamicState,
        effectiveSettings: this.effectiveSettings,
      });
    }
  }

  private toroidalBrickSlot(cx: number, cy: number, cz: number): number {
    const sx = ((cx % 8) + 8) % 8;
    const sz = ((cz % 8) + 8) % 8;
    return sx + sz * 8 + cy * 64;
  }

  private slotToGlobalBrick(slot: number): [number, number, number] {
    const cy = Math.floor(slot / 64);
    const col = slot % 64;
    const sx = col % 8;
    const sz = Math.floor(col / 8);
    const ox = ((this.originCx % 8) + 8) % 8;
    const oz = ((this.originCz % 8) + 8) % 8;
    const dx = (sx - ox + 8) % 8;
    const dz = (sz - oz + 8) % 8;
    return [this.originCx + dx, cy, this.originCz + dz];
  }

  private dist3dToBrick(cx: number, cy: number, cz: number, camX: number, camY: number, camZ: number): number {
    const x0 = cx * 3.2;
    const y0 = cy * 3.2;
    const z0 = cz * 3.2;
    const dx = camX < x0 ? x0 - camX : camX > x0 + 3.2 ? camX - (x0 + 3.2) : 0;
    const dy = camY < y0 ? y0 - camY : camY > y0 + 3.2 ? camY - (y0 + 3.2) : 0;
    const dz = camZ < z0 ? z0 - camZ : camZ > z0 + 3.2 ? camZ - (z0 + 3.2) : 0;
    return Math.hypot(dx, dy, dz);
  }

  private getWorldVoxelView(): Uint8Array {
    if (!this.wasm) return new Uint8Array(0);
    return new Uint8Array(this.wasm.memory.buffer, this.wasm.get_world_ptr(), this.wasm.get_world_len());
  }

  private syncBeaconFromWasm(): void {
    if (!this.wasm) return;
    const ptr = this.wasm.get_beacon_ptr();
    const arr = new Float32Array(this.wasm.memory.buffer, ptr, 3);
    this.beaconPos = [arr[0], arr[1], arr[2]];
  }

  public setMode(next: GameMode): void {
    this.mode = next;
    document.body.dataset.state = next;
    this.keysHeld.clear();
    this.jumpEdge = false;
    this.isDraggingLook = false;

    if (next === 'playing') {
      this.audio.unlock(this.effectiveSettings);
      this.audio.setPlaying(true, this.effectiveSettings);
      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      this.canvas.focus();
    } else {
      this.audio.setPlaying(false, this.effectiveSettings);
      if (document.pointerLockElement === this.canvas) {
        document.exitPointerLock?.();
      }
    }
    this.pushHudSnapshot(true);
  }

  public setTool(tool: ToolId): void {
    this.tool = tool;
  }

  public setBuildMaterial(matId: number): void {
    this.buildMatId = matId;
  }

  public toggleFlyMode(): void {
    this.flyMode = !this.flyMode;
    this.wasm?.set_fly_mode(this.flyMode ? 1 : 0);
    this.pushHudSnapshot(true);
  }

  public triggerAcousticPing(): void {
    this.audio.unlock(this.effectiveSettings);
    this.audio.playBeaconChime(this.effectiveSettings, true);
    this.audio.notifyMusicEvent('ping', 1.0);
    void this.triggerAudioTrace();
  }

  public applySettings(next: EngineSettings): void {
    const prev = this.settings;
    this.userModifiedSettings = true;
    this.settings = next;

    if (next.qualityMode === 'manual') {
      this.effectiveSettings = next;
      this.dynamicState = this.governor.getState(next);
    } else {
      // Immediately reflect non-governed settings (volumes, sun, fov, priorities, audioPreset, etc.)
      const stepped = this.governor.step(this.dynamicState.smoothedFrameMs || 16.67, next);
      this.effectiveSettings = stepped.effective;
      this.dynamicState = stepped.state;
    }

    this.audio.applySettings(this.effectiveSettings);
    this.syncDynamicBudgets(true);

    if (this.pool && prev.workerThreads !== next.workerThreads && this.wasm) {
      void this.pool
        .setThreadCount(next.workerThreads, this.getWorldVoxelView(), this.seed, this.originCx, this.originCz)
        .then(() => {
          this.pushHudSnapshot(true);
        });
    }

    // Re-evaluate Vertex LOD, LOD curve/bounds, Surface Nets smoothing & Far-Horizon View Distance immediately when changed
    if (
      prev.qualityMode !== next.qualityMode ||
      Math.abs(prev.lodQuality - next.lodQuality) > 0.01 ||
      prev.minLod !== next.minLod ||
      prev.maxLod !== next.maxLod ||
      prev.lodCurve !== next.lodCurve ||
      prev.farHorizonEnabled !== next.farHorizonEnabled ||
      Math.abs(prev.terrainSmooth - next.terrainSmooth) > 0.02 ||
      Math.abs(prev.viewDistance - next.viewDistance) > 2 ||
      prev.priorities.geometry !== next.priorities.geometry
    ) {
      this.evaluateChunkLods(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
      this.updateFarHorizonBlocks(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
    }

    // If on WebGL2 fallback and sun angle or shadow toggle changed, re-bake DDA shadows across workers
    if (this.renderer?.needsCpuShadowBake) {
      const sunKey = `${Math.round(next.sunElevation)}_${Math.round(next.sunAzimuth)}_${this.effectiveSettings.rtShadowSamples > 0.05 ? 1 : 0}`;
      if (sunKey !== this.lastBakedSunKey) {
        this.lastBakedSunKey = sunKey;
        this.sunDirtyForCpuBake = true;
      }
    }

    // Re-trace acoustics immediately if audio ray budget or priority changed
    if (
      prev.audioRayCount !== next.audioRayCount ||
      prev.audioMaxBounces !== next.audioMaxBounces ||
      prev.audioPreset !== next.audioPreset ||
      prev.visualizeAudioRays !== next.visualizeAudioRays ||
      prev.priorities.audio !== next.priorities.audio
    ) {
      void this.triggerAudioTrace();
    }
    this.pushHudSnapshot(true);
  }

  private syncDynamicBudgets(forceResize: boolean): void {
    const eff = this.effectiveSettings;
    if (this.wasm) {
      if (eff.debrisCap !== this.lastAppliedDebrisCap) {
        this.wasm.set_debris_cap(eff.debrisCap);
        this.lastAppliedDebrisCap = eff.debrisCap;
      }
      if (eff.particleBudget !== this.lastAppliedParticleBudget) {
        this.wasm.set_particle_budget(eff.particleBudget);
        this.lastAppliedParticleBudget = eff.particleBudget;
      }
    }
    if (this.renderer) {
      const now = performance.now();
      const diff = Math.abs(eff.resolutionScale - this.lastAppliedResScale);
      if (
        (forceResize && diff > 0.005) ||
        (diff >= 0.04 && now - this.lastResResizeAt >= 480)
      ) {
        this.lastAppliedResScale = eff.resolutionScale;
        this.lastResResizeAt = now;
        this.renderer.resize(this.cssW, this.cssH, eff.resolutionScale);
        this.governor.notifyTransientWork(2);
      }
    }
  }

  private evaluateChunkLods(camX: number, camY: number, camZ: number, force = false): void {
    const now = performance.now();
    if (!force && now - this.lastLodEvalAt < 220) return;
    this.lastLodEvalAt = now;

    const eff = this.effectiveSettings;
    const smoothChanged = Math.abs(eff.terrainSmooth - this.lastMeshedTerrainSmooth) >= (force ? 0.02 : 0.12);
    if (smoothChanged) {
      this.lastMeshedTerrainSmooth = eff.terrainSmooth;
    }
    for (let cy = 0; cy < 9; cy++) {
      for (let dz = 0; dz < 8; dz++) {
        for (let dx = 0; dx < 8; dx++) {
          const cx = this.originCx + dx;
          const cz = this.originCz + dz;
          const slot = this.toroidalBrickSlot(cx, cy, cz);
          const dist3d = this.dist3dToBrick(cx, cy, cz, camX, camY, camZ);
          const desired = computeChunkLodForDistance(dist3d, eff.lodQuality, eff.minLod, eff.maxLod, eff.lodCurve);
          if (this.chunkLods[slot] !== desired || smoothChanged) {
            this.chunkLods[slot] = desired;
            this.dirtyChunks.add(slot);
          }
        }
      }
    }
  }

  public async regenerateWorld(newSeed?: number): Promise<void> {
    if (!this.wasm || !this.pool || !this.renderer) return;
    this.seed = newSeed ?? Math.floor(100 + Math.random() * 89999);
    this.wasm.init_world(this.seed);
    this.originCx = this.wasm.get_origin_cx();
    this.originCz = this.wasm.get_origin_cz();
    this.wasm.set_debris_cap(this.effectiveSettings.debrisCap);
    this.wasm.set_particle_budget(this.effectiveSettings.particleBudget);
    this.wasm.set_fly_mode(this.flyMode ? 1 : 0);
    this.voxelsEdited = 0;
    this.syncBeaconFromWasm();
    this.stepRustOnce();
    this.yaw = Math.atan2(this.beaconPos[0] - this.eyePos[0], this.beaconPos[2] - this.eyePos[2]);
    this.pitch = -0.05;

    const voxels = this.getWorldVoxelView();
    this.renderer.uploadVoxelGrid(voxels);
    this.pool.syncWorld(voxels, this.seed, this.originCx, this.originCz);

    this.farBlockVerts.clear();
    this.renderer.uploadFarBlockMeshes([], new Set());

    this.evaluateChunkLods(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
    for (let i = 0; i < 576; i++) {
      this.dirtyChunks.add(i);
    }
    this.stepRustOnce();
    void this.flushDirtyChunks();
    this.updateFarHorizonBlocks(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
    void this.triggerAudioTrace();
    this.pushHudSnapshot(true);
  }

  private attachEvents(): void {
    this.resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !this.renderer) return;
      this.cssW = Math.max(320, entry.contentRect.width);
      this.cssH = Math.max(240, entry.contentRect.height);
      this.renderer.resize(this.cssW, this.cssH, this.lastAppliedResScale);
    });
    this.resizeObserver.observe(this.container);

    window.addEventListener('keydown', this.handleKeyDown);
    window.addEventListener('keyup', this.handleKeyUp);
    window.addEventListener('blur', this.handleBlur);
    document.addEventListener('visibilitychange', this.handleVisibility);
    document.addEventListener('pointerlockchange', this.handlePointerLockChange);

    this.canvas.addEventListener('mousedown', this.handleMouseDown);
    window.addEventListener('mousemove', this.handleMouseMove);
    window.addEventListener('mouseup', this.handleMouseUp);
    this.canvas.addEventListener('contextmenu', this.handleContextMenu);
    this.canvas.addEventListener('wheel', this.handleWheel, { passive: true });
  }

  private handleBlur = (): void => {
    this.keysHeld.clear();
    this.jumpEdge = false;
    this.isDraggingLook = false;
  };

  private handleVisibility = (): void => {
    if (document.hidden) {
      this.keysHeld.clear();
      this.jumpEdge = false;
      this.isDraggingLook = false;
    }
  };

  private handlePointerLockChange = (): void => {
    this.pointerLocked = document.pointerLockElement === this.canvas;
    this.pushHudSnapshot(true);
  };

  private handleContextMenu = (e: MouseEvent): void => {
    e.preventDefault();
  };

  private handleWheel = (e: WheelEvent): void => {
    if (this.mode !== 'playing') return;
    if (this.tool === 'build') {
      const idx = VOXEL_MATERIALS.findIndex((m) => m.id === this.buildMatId);
      const dir = e.deltaY > 0 ? 1 : -1;
      const next = VOXEL_MATERIALS[(idx + dir + VOXEL_MATERIALS.length) % VOXEL_MATERIALS.length];
      this.buildMatId = next.id;
      this.onMaterialChange(next.id);
    }
  };

  private handleKeyDown = (e: KeyboardEvent): void => {
    const code = e.code;

    // Ignore typing inside inputs
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) {
      return;
    }

    if (this.mode === 'title') {
      if (code === 'Enter' || code === 'Space') {
        e.preventDefault();
        this.onModeRequest('playing');
      }
      return;
    }

    if (code === 'Escape' || code === 'KeyP') {
      e.preventDefault();
      this.onModeRequest(this.mode === 'playing' ? 'paused' : 'playing');
      return;
    }

    if (code === 'KeyG') {
      e.preventDefault();
      this.onToggleSettings();
      return;
    }

    if (code === 'KeyM') {
      e.preventDefault();
      this.onToggleMute();
      return;
    }

    if (this.mode !== 'playing') return;

    if (code === 'Space' && !this.keysHeld.has('Space')) {
      this.jumpEdge = true;
    }
    this.keysHeld.add(code);

    if (code === 'Digit1') { this.tool = 'chisel'; this.onToolChange('chisel'); }
    else if (code === 'Digit2') { this.tool = 'blaster'; this.onToolChange('blaster'); }
    else if (code === 'Digit3') { this.tool = 'build'; this.onToolChange('build'); }
    else if (code === 'Digit4') { this.tool = 'boulder'; this.onToolChange('boulder'); }
    else if (code === 'Digit5') { this.tool = 'ping'; this.onToolChange('ping'); }
    else if (code === 'KeyF') { this.toggleFlyMode(); }
    else if (code === 'KeyQ' || code === 'KeyE') {
      const idx = VOXEL_MATERIALS.findIndex((m) => m.id === this.buildMatId);
      const dir = code === 'KeyE' ? 1 : -1;
      const next = VOXEL_MATERIALS[(idx + dir + VOXEL_MATERIALS.length) % VOXEL_MATERIALS.length];
      this.buildMatId = next.id;
      this.onMaterialChange(next.id);
    }
  };

  private handleKeyUp = (e: KeyboardEvent): void => {
    this.keysHeld.delete(e.code);
  };

  private handleMouseDown = (e: MouseEvent): void => {
    if (this.mode !== 'playing') return;
    this.audio.unlock(this.settings);
    this.canvas.focus();

    if (this.pointerLocked) {
      if (e.button === 0) this.performPrimaryAction();
      else if (e.button === 2) this.performQuickPlace();
      return;
    }

    // Track drag vs click so users can both look by dragging AND click to interact immediately!
    this.isDraggingLook = true;
    this.lastPointerX = e.clientX;
    this.lastPointerY = e.clientY;
    this.dragDist = 0;

    if (e.button === 2) {
      this.performQuickPlace();
    }
  };

  private handleMouseMove = (e: MouseEvent): void => {
    if (this.mode !== 'playing') return;
    if (this.pointerLocked) {
      this.yaw -= e.movementX * 0.0024;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - e.movementY * 0.0024));
      return;
    }
    if (this.isDraggingLook) {
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.dragDist += Math.hypot(dx, dy);
      this.yaw -= dx * 0.0042;
      this.pitch = Math.max(-1.45, Math.min(1.45, this.pitch - dy * 0.0042));
    }
  };

  private handleMouseUp = (e: MouseEvent): void => {
    if (this.mode !== 'playing') return;
    if (!this.pointerLocked && this.isDraggingLook) {
      this.isDraggingLook = false;
      if (e.button === 0 && this.dragDist < 7) {
        this.performPrimaryAction();
      }
    }
  };

  public requestPointerLock(): void {
    if (this.mode === 'playing' && this.canvas.requestPointerLock) {
      try {
        this.canvas.requestPointerLock();
      } catch {
        // Ignore if blocked in sandbox
      }
    }
  }

  public performPrimaryAction(): void {
    if (!this.wasm || !this.renderer || !this.pool) return;
    this.audio.unlock(this.effectiveSettings);
    const dir = cameraForwardFromYawPitch(this.yaw, this.pitch);

    if (this.tool === 'boulder') {
      this.wasm.launch_boulder(
        this.eyePos[0] + dir[0] * 1.2,
        this.eyePos[1] + dir[1] * 1.2,
        this.eyePos[2] + dir[2] * 1.2,
        dir[0], dir[1], dir[2],
        24.0,
      );
      this.trauma = Math.min(1.0, this.trauma + 0.18);
      this.audio.playPlace(this.effectiveSettings);
      this.audio.notifyMusicEvent('boulder', 1.0);
      return;
    }

    // Raycast against live Rust voxel grid
    const hit = this.wasm.raycast_view(
      this.eyePos[0], this.eyePos[1], this.eyePos[2],
      dir[0], dir[1], dir[2],
      48.0,
    );
    if (!hit) {
      if (this.tool === 'ping') {
        this.triggerAcousticPing();
      }
      return;
    }

    const rc = new Float32Array(this.wasm.memory.buffer, this.wasm.get_raycast_ptr(), 8);
    const hx = Math.floor(rc[1]);
    const hy = Math.floor(rc[2]);
    const hz = Math.floor(rc[3]);
    const nx = Math.round(rc[4]);
    const ny = Math.round(rc[5]);
    const nz = Math.round(rc[6]);

    if (this.tool === 'chisel') {
      const changed = this.wasm.edit_voxel(hx, hy, hz, 0);
      if (changed) {
        this.trauma = Math.min(1.0, this.trauma + 0.12);
        this.audio.playChisel(3, this.effectiveSettings);
        this.audio.notifyMusicEvent('chisel', 0.8);
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'blaster') {
      const destroyed = this.wasm.detonate_at(
        (hx + 0.5) * 0.1,
        (hy + 0.5) * 0.1,
        (hz + 0.5) * 0.1,
        1.4,
      );
      if (destroyed > 0) {
        this.trauma = Math.min(1.0, this.trauma + 0.55);
        this.hitstopTimer = 0.042; // Crisp 42ms impact hitstop
        this.audio.playExplosion(1.0, this.effectiveSettings);
        this.audio.notifyMusicEvent('explosion', Math.min(1.4, 0.7 + destroyed / 2000));
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'build') {
      const px = hx + nx;
      const py = hy + ny;
      const pz = hz + nz;
      const changed = this.wasm.edit_voxel(px, py, pz, this.buildMatId);
      if (changed) {
        this.audio.playPlace(this.effectiveSettings);
        this.audio.notifyMusicEvent('build', 0.9);
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'ping') {
      const bx = (hx + nx + 0.5) * 0.1;
      const by = (hy + ny + 0.5) * 0.1;
      const bz = (hz + nz + 0.5) * 0.1;
      this.wasm.set_beacon_pos(bx, by, bz);
      this.beaconPos = [bx, by, bz];
      this.triggerAcousticPing();
    }
  }

  private performQuickPlace(): void {
    if (!this.wasm || !this.placeVoxel) return;
    const [px, py, pz] = this.placeVoxel;
    const changed = this.wasm.edit_voxel(px, py, pz, this.buildMatId);
    if (changed) {
      this.audio.playPlace(this.effectiveSettings);
      this.audio.notifyMusicEvent('build', 0.8);
      this.afterVoxelMutated();
    }
  }

  private afterVoxelMutated(): void {
    if (!this.wasm || !this.renderer || !this.pool) return;
    this.collectDirtyChunksFromWasm();
    const voxels = this.getWorldVoxelView();
    this.renderer.uploadVoxelGrid(voxels);
    this.pool.syncWorld(voxels, this.seed, this.originCx, this.originCz);
    void this.flushDirtyChunks();
    void this.triggerAudioTrace();
  }

  private collectDirtyChunksFromWasm(): void {
    if (!this.wasm) return;
    const lo = this.wasm.take_dirty_chunk_mask_lo() >>> 0;
    const hi = this.wasm.take_dirty_chunk_mask_hi() >>> 0;
    if (lo === 0 && hi === 0) return;

    for (let i = 0; i < 32; i++) {
      if ((lo & (1 << i)) !== 0) {
        for (let cy = 0; cy < 9; cy++) this.dirtyChunks.add(i + cy * 64);
      }
    }
    for (let i = 0; i < 32; i++) {
      if ((hi & (1 << i)) !== 0) {
        const col = 32 + i;
        for (let cy = 0; cy < 9; cy++) this.dirtyChunks.add(col + cy * 64);
      }
    }
  }

  private async flushDirtyChunks(): Promise<void> {
    if (this.meshInFlight || !this.pool || !this.renderer) return;
    if (this.sunDirtyForCpuBake) {
      this.sunDirtyForCpuBake = false;
      for (let i = 0; i < 576; i++) this.dirtyChunks.add(i);
    }
    if (this.dirtyChunks.size === 0) return;

    this.meshInFlight = true;
    const batch: ChunkMeshJob[] = [];
    for (const slot of this.dirtyChunks) {
      const [cx, cy, cz] = this.slotToGlobalBrick(slot);
      batch.push({
        cx,
        cy,
        cz,
        slot,
        lod: Math.min(5, this.chunkLods[slot]) as 0 | 1 | 2 | 3 | 4 | 5,
      });
    }
    this.dirtyChunks.clear();

    const sun = computeSunDirection(this.settings.sunElevation, this.settings.sunAzimuth);
    this.lastMeshedTerrainSmooth = this.effectiveSettings.terrainSmooth;
    const meshes = await this.pool.meshChunksParallel(
      batch,
      sun[0], sun[1], sun[2],
      this.renderer.needsCpuShadowBake && this.effectiveSettings.rtShadowSamples > 0.05,
      this.effectiveSettings.rtShadowDistance,
      this.lastMeshedTerrainSmooth,
    );
    if (!this.disposed && this.renderer) {
      for (const m of meshes) {
        if (m.slot >= 0 && m.slot < 576) {
          this.chunkVertexCounts[m.slot] = m.vertexCount;
        }
      }
      this.renderer.uploadChunkMeshes(meshes);
      if (meshes.length >= 4) {
        this.governor.notifyTransientWork(2);
      }
    }
    this.meshInFlight = false;
    if (this.dirtyChunks.size > 0 || this.sunDirtyForCpuBake) {
      void this.flushDirtyChunks();
    }
  }

  private async triggerAudioTrace(): Promise<void> {
    if (this.audioTraceBusy || !this.pool || this.disposed) return;
    const eff = this.effectiveSettings;
    if (eff.audioPreset === 'off') return;
    this.audioTraceBusy = true;
    this.lastAudioTraceAt = performance.now();

    try {
      const res = await this.pool.traceAudioAsync(
        this.eyePos[0], this.eyePos[1], this.eyePos[2],
        this.yaw,
        this.beaconPos[0], this.beaconPos[1], this.beaconPos[2],
        eff.audioRayCount,
        eff.audioMaxBounces,
      );
      if (!this.disposed) {
        this.audio.applyRayTracedMetrics(res.metrics, this.effectiveSettings);
        this.audioVisSegments = res.visSegments;
      }
    } finally {
      this.audioTraceBusy = false;
    }
  }

  private stepRustOnce(): void {
    if (!this.wasm) return;
    this.wasm.set_player_look(this.yaw, this.pitch);
    const debrisCount = this.wasm.step_simulation(0.016, 0, 0, 0, 0, 0);
    this.activeDebris = debrisCount;
    const p = new Float32Array(this.wasm.memory.buffer, this.wasm.get_player_ptr(), 10);
    this.eyePos = [p[0], p[1], p[2]];
    this.voxelsEdited = Math.round(p[8] + p[9]);
  }

  private tick = (): void => {
    if (this.disposed || !this.renderer || !this.wasm) return;

    const now = performance.now();
    const rawFrameMs = now - this.lastStepTime;
    const rawDt = rawFrameMs / 1000;
    this.lastStepTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), 0.05);

    // Step continuous FPS-target quality governor (active in auto_fps mode, pass-through in manual mode)
    const gov = this.governor.step(rawFrameMs, this.settings);
    this.effectiveSettings = gov.effective;
    this.dynamicState = gov.state;
    this.syncDynamicBudgets(false);

    // FPS tracking
    this.fpsFrames++;
    if (now - this.fpsWindowStart >= 500) {
      this.currentFps = Math.round((this.fpsFrames * 1000) / Math.max(1, now - this.fpsWindowStart));
      this.fpsFrames = 0;
      this.fpsWindowStart = now;
    }

    // Real-time shake decay even during hitstop
    this.trauma = Math.max(0, this.trauma - dt * 2.2);

    if (this.mode !== 'paused') {
      if (this.hitstopTimer > 0) {
        this.hitstopTimer = Math.max(0, this.hitstopTimer - dt);
      } else {
        this.simTime += dt;
        this.updateSimulation(dt, now);
      }
    }

    // Compute camera pose (Title orbital flyover vs Playing first-person rig)
    let eyeX = this.eyePos[0];
    let eyeY = this.eyePos[1];
    let eyeZ = this.eyePos[2];
    let targetX = eyeX;
    let targetY = eyeY;
    let targetZ = eyeZ + 1;

    if (this.mode === 'title') {
      // Atmospheric orbital camera tour over the 10cm Downtown tower, avenues, cars & far city horizon
      const angle = this.simTime * 0.14 - 0.55;
      const radius = 22.0;
      const cx = this.beaconPos[0];
      const cz = this.beaconPos[2];
      eyeX = cx + Math.sin(angle) * radius;
      eyeZ = cz - Math.cos(angle) * radius;
      eyeY = 17.5 + Math.sin(this.simTime * 0.35) * 1.8;
      targetX = cx + Math.cos(angle) * 3.0;
      targetY = 12.0;
      targetZ = cz;
    } else {
      const shake = this.trauma * this.trauma;
      const shakeYaw = (Math.sin(now * 0.061) * 0.032) * shake;
      const shakePitch = (Math.cos(now * 0.073) * 0.028) * shake;
      const fwd = cameraForwardFromYawPitch(this.yaw + shakeYaw, this.pitch + shakePitch);
      targetX = eyeX + fwd[0] * 10;
      targetY = eyeY + fwd[1] * 10;
      targetZ = eyeZ + fwd[2] * 10;
    }

    // Evaluate continuous 3D Octree Brick LOD & Far-Horizon blocks using true 3D distance from camera!
    this.evaluateChunkLods(eyeX, eyeY, eyeZ, false);
    this.updateFarHorizonBlocks(eyeX, eyeY, eyeZ, false);

    const sunDir = computeSunDirection(this.effectiveSettings.sunElevation, this.effectiveSettings.sunAzimuth);
    const debrisPtr = this.wasm.get_debris_ptr();
    const debrisData = new Float32Array(this.wasm.memory.buffer, debrisPtr, 512 * 16);
    const particlesCount = this.wasm.get_particles_count();
    this.activeParticles = particlesCount;
    const particlesPtr = this.wasm.get_particles_ptr();
    const particlesData = new Float32Array(this.wasm.memory.buffer, particlesPtr, 1024 * 16);

    this.renderer.render({
      eyeX, eyeY, eyeZ,
      targetX, targetY, targetZ,
      time: this.simTime,
      settings: this.effectiveSettings,
      sunDir,
      beaconPos: this.beaconPos,
      worldOriginM: [this.originCx * 3.2, this.originCz * 3.2],
      originCx: this.originCx,
      originCz: this.originCz,
      chunkLods: this.chunkLods,
      debrisData,
      debrisCount: this.activeDebris,
      particlesData,
      particlesCount,
      targetVoxel: this.mode === 'playing' ? this.targetVoxel : null,
      audioVisSegments: this.audioVisSegments,
      showAudioVis: this.mode === 'playing' && this.effectiveSettings.visualizeAudioRays,
      showChunkBounds: this.effectiveSettings.showChunkBounds,
      showCityBlocks: this.effectiveSettings.showCityBlocks,
      showPhysicsBoxes: this.effectiveSettings.showPhysicsBoxes,
    });

    if (this.dirtyChunks.size > 0 || this.sunDirtyForCpuBake) {
      void this.flushDirtyChunks();
    }

    if (now - this.lastHudPush >= 140) {
      this.pushHudSnapshot(false);
    }

    this.frameHandle = this.renderer.scheduleNextFrame(this.tick);
  };

  private updateSimulation(dt: number, nowMs: number): void {
    if (!this.wasm) return;

    let moveFwd = 0;
    let moveRight = 0;
    let moveUp = 0;
    let sprint = 0;

    if (this.mode === 'playing') {
      if (this.keysHeld.has('KeyW') || this.keysHeld.has('ArrowUp')) moveFwd += 1;
      if (this.keysHeld.has('KeyS') || this.keysHeld.has('ArrowDown')) moveFwd -= 1;
      if (this.keysHeld.has('KeyD') || this.keysHeld.has('ArrowRight')) moveRight += 1;
      if (this.keysHeld.has('KeyA') || this.keysHeld.has('ArrowLeft')) moveRight -= 1;
      if (this.keysHeld.has('Space')) moveUp += 1;
      if (this.keysHeld.has('KeyC') || this.keysHeld.has('ControlLeft')) moveUp -= 1;
      if (this.keysHeld.has('ShiftLeft') || this.keysHeld.has('ShiftRight')) sprint = 1;
    }

    this.wasm.set_player_look(this.yaw, this.pitch);
    const debrisCount = this.wasm.step_simulation(
      dt,
      moveFwd,
      moveRight,
      moveUp,
      this.jumpEdge ? 1 : 0,
      sprint,
    );
    this.jumpEdge = false;
    this.activeDebris = debrisCount;

    const p = new Float32Array(this.wasm.memory.buffer, this.wasm.get_player_ptr(), 10);
    this.eyePos = [p[0], p[1], p[2]];
    this.playerSpeed = Math.hypot(p[3], p[5]);
    const walkDist = p[7];
    this.voxelsEdited = Math.round(p[8] + p[9]);

    if (this.mode === 'playing' && walkDist - this.lastFootstepDist > 2.35) {
      this.lastFootstepDist = walkDist;
      this.audio.playFootstep(this.effectiveSettings);
    }

    // Handle infinite world chunk streaming + boulder smash chunks
    const nextOcx = this.wasm.get_origin_cx();
    const nextOcz = this.wasm.get_origin_cz();
    const originChanged = nextOcx !== this.originCx || nextOcz !== this.originCz;
    if (originChanged) {
      this.originCx = nextOcx;
      this.originCz = nextOcz;
    }

    const prevDirty = this.dirtyChunks.size;
    this.collectDirtyChunksFromWasm();
    if ((originChanged || this.dirtyChunks.size > prevDirty) && this.renderer && this.pool) {
      const voxels = this.getWorldVoxelView();
      this.renderer.uploadVoxelGrid(voxels);
      this.pool.syncWorld(voxels, this.seed, this.originCx, this.originCz);
      if (originChanged) {
        this.evaluateChunkLods(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
        this.updateFarHorizonBlocks(this.eyePos[0], this.eyePos[1], this.eyePos[2], true);
      } else {
        this.trauma = Math.min(1.0, this.trauma + 0.25);
        this.audio.notifyMusicEvent('explosion', 0.85);
      }
    }

    const impCount = this.wasm.get_impact_events_count();
    if (impCount > 0 && this.mode === 'playing') {
      const impArr = new Float32Array(this.wasm.memory.buffer, this.wasm.get_impact_events_ptr(), impCount * 5);
      // Play top 2 strongest impacts per frame
      for (let i = 0; i < Math.min(2, impCount); i++) {
        this.audio.playDebrisImpact(impArr[i * 5 + 3], this.effectiveSettings);
      }
      if (impArr[3] > 0.45) {
        this.audio.notifyMusicEvent('impact', impArr[3]);
      }
    }

    // Aim raycast for voxel highlight box
    if (this.mode === 'playing') {
      const dir = cameraForwardFromYawPitch(this.yaw, this.pitch);
      const hit = this.wasm.raycast_view(
        this.eyePos[0], this.eyePos[1], this.eyePos[2],
        dir[0], dir[1], dir[2],
        42.0,
      );
      if (hit) {
        const rc = new Float32Array(this.wasm.memory.buffer, this.wasm.get_raycast_ptr(), 8);
        const hx = Math.floor(rc[1]);
        const hy = Math.floor(rc[2]);
        const hz = Math.floor(rc[3]);
        this.targetVoxel = [hx, hy, hz];
        this.placeVoxel = [hx + Math.round(rc[4]), hy + Math.round(rc[5]), hz + Math.round(rc[6])];
      } else {
        this.targetVoxel = null;
        this.placeVoxel = null;
      }

      // Dynamic ray-traced acoustic update interval governed by audio quality
      if (nowMs - this.lastAudioTraceAt > this.effectiveSettings.audioTraceIntervalMs) {
        void this.triggerAudioTrace();
      }
      this.audio.maybePulseBeacon(this.simTime, this.effectiveSettings);

      // Update procedural adaptive music environment (~3Hz)
      if (nowMs - this.lastMusicEnvAt > 320) {
        this.lastMusicEnvAt = nowMs;
        const nearWater = this.isNearWater(this.eyePos[0], this.eyePos[1], this.eyePos[2]);
        this.audio.updateMusicEnvironment({
          enclosure: this.audio.metrics.enclosure,
          rt60: this.audio.metrics.rt60,
          altitude: this.eyePos[1],
          nearWater,
          sunElevation: this.effectiveSettings.sunElevation,
          flyMode: this.flyMode,
          speed: this.playerSpeed,
          activeDebris: this.activeDebris,
        });
      }
    }
  }

  private isNearWater(x: number, y: number, z: number): boolean {
    if (!this.wasm || y > 12) return false;
    const ix = Math.floor(x * 10);
    const iz = Math.floor(z * 10);
    for (let dz = -20; dz <= 20; dz += 20) {
      for (let dx = -20; dx <= 20; dx += 20) {
        for (let wy = 56; wy <= 64; wy += 4) {
          if (this.wasm.sample_voxel_at(ix + dx, wy, iz + dz) === 10) {
            return true;
          }
        }
      }
    }
    return false;
  }

  private updateFarHorizonBlocks(camX: number, camY: number, camZ: number, force: boolean): void {
    if (!this.pool || !this.renderer || this.disposed) return;
    const now = performance.now();
    if (!force && now - this.lastFarEvalAt < 260) return;
    this.lastFarEvalAt = now;

    const viewDist = this.effectiveSettings.viewDistance;
    if (!this.effectiveSettings.farHorizonEnabled) {
      if (this.farBlockVerts.size > 0) {
        this.farBlockVerts.clear();
        this.renderer.uploadFarBlockMeshes([], new Set());
      }
      return;
    }

    const eff = this.effectiveSettings;
    const maxR = viewDist + 48;
    // Scale far-LOD ring distances proportionally to BOTH viewDistance AND lodQuality/lodCurve in 3D!
    const curveMult =
      eff.lodCurve === 'ultra_near'
        ? 1.45
        : eff.lodCurve === 'quality'
          ? 1.25
          : eff.lodCurve === 'performance'
            ? 0.62
            : 1.0;
    const detailFactor = Math.min(1.0, Math.max(0.12, eff.lodQuality * curveMult));
    const midHighR = Math.min(maxR, Math.max(48, viewDist * (0.20 + 0.52 * detailFactor)));
    const farR = Math.min(maxR, Math.max(midHighR + 64, viewDist * (0.48 + 0.52 * detailFactor)));

    const keepKeys = new Set<string>();
    const covered32 = new Set<string>();
    const missing: Array<{ job: FarBlockMeshJob; dist: number }> = [];

    // Ring 1 & Ring 2: 32m blocks evaluated by 3D Euclidean distance from (camX, camY, camZ)
    const bRadius = Math.ceil(farR / 32);
    const centerBx = Math.floor(camX / 32);
    const centerBz = Math.floor(camZ / 32);

    for (let dbz = -bRadius; dbz <= bRadius; dbz++) {
      for (let dbx = -bRadius; dbx <= bRadius; dbx++) {
        const bx = centerBx + dbx;
        const bz = centerBz + dbz;
        const dist3d = Math.hypot(bx * 32 + 16 - camX, 12 - camY, bz * 32 + 16 - camZ);
        if (dist3d > farR) continue;
        const tier: 0 | 1 = dist3d <= midHighR ? 0 : 1;
        const key = `${tier}:${bx},${bz}`;
        keepKeys.add(key);
        covered32.add(`${bx},${bz}`);
        if (!this.farBlockVerts.has(key)) {
          missing.push({ job: { key, bx, bz, tier }, dist: dist3d });
        }
      }
    }

    // Ring 3: 64m x 64m Ultra-Far super-blocks beyond farR out to 640m+!
    if (maxR > farR) {
      const sRadius = Math.ceil((maxR + 32) / 64);
      const centerSx = Math.floor(camX / 64);
      const centerSz = Math.floor(camZ / 64);
      for (let dsz = -sRadius; dsz <= sRadius; dsz++) {
        for (let dsx = -sRadius; dsx <= sRadius; dsx++) {
          const sx = centerSx + dsx;
          const sz = centerSz + dsz;
          const dist3d = Math.hypot(sx * 64 + 32 - camX, 12 - camY, sz * 64 + 32 - camZ);
          if (dist3d > maxR + 32) continue;
          if (
            covered32.has(`${sx * 2},${sz * 2}`) ||
            covered32.has(`${sx * 2 + 1},${sz * 2}`) ||
            covered32.has(`${sx * 2},${sz * 2 + 1}`) ||
            covered32.has(`${sx * 2 + 1},${sz * 2 + 1}`)
          ) {
            continue;
          }
          const key = `2:${sx},${sz}`;
          keepKeys.add(key);
          if (!this.farBlockVerts.has(key)) {
            missing.push({ job: { key, bx: sx, bz: sz, tier: 2 }, dist: dist3d });
          }
        }
      }
    }

    // Prune out-of-range or tier-switched blocks immediately
    let pruned = false;
    for (const k of this.farBlockVerts.keys()) {
      if (!keepKeys.has(k)) {
        this.farBlockVerts.delete(k);
        pruned = true;
      }
    }
    if (pruned && missing.length === 0) {
      this.renderer.uploadFarBlockMeshes([], keepKeys);
      return;
    }

    if (missing.length === 0 || this.farMeshInFlight) return;

    // Stream closest missing horizon blocks first (up to 40 per batch)
    missing.sort((a, b) => a.dist - b.dist);
    const batch = missing.slice(0, 40).map((m) => m.job);
    this.farMeshInFlight = true;
    const capturedSeed = this.seed;

    void this.pool.meshFarBlocksParallel(batch).then((results) => {
      this.farMeshInFlight = false;
      if (this.disposed || !this.renderer || capturedSeed !== this.seed) return;
      for (const r of results) {
        if (keepKeys.has(r.key)) {
          this.farBlockVerts.set(r.key, r.vertexCount);
        }
      }
      this.renderer.uploadFarBlockMeshes(results, keepKeys);
    });
  }

  private pushHudSnapshot(force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastHudPush < 120) return;
    this.lastHudPush = now;

    let totalVertices = 0;
    const lodCounts: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < 576; i++) {
      const vc = this.chunkVertexCounts[i];
      totalVertices += vc;
      if (vc > 0) {
        lodCounts[Math.min(5, this.chunkLods[i])]++;
      }
    }
    for (const v of this.farBlockVerts.values()) {
      totalVertices += v;
    }

    this.onHudUpdate({
      ready: Boolean(this.renderer && this.wasm),
      error: null,
      backend: this.renderer?.backend ?? 'WebGL2 (Vertex-RT Fallback)',
      gpuLabel: this.renderer?.gpuLabel ?? 'Detecting...',
      detectedPreset: this.detectedPreset,
      usingSharedArrayBuffer: this.pool?.usingSharedArrayBuffer ?? false,
      activeThreads: this.pool?.threadCount ?? 0,
      fps: this.currentFps,
      seed: this.seed,
      voxelsEdited: this.voxelsEdited,
      activeDebris: this.activeDebris,
      activeParticles: this.activeParticles,
      totalVertices,
      lodCounts,
      playerPos: [this.eyePos[0], this.eyePos[1], this.eyePos[2]],
      originCx: this.originCx,
      originCz: this.originCz,
      flyMode: this.flyMode,
      pointerLocked: this.pointerLocked,
      targetHit: this.targetVoxel !== null,
      acoustic: this.audio.metrics,
      audioOutput: this.audio.getOutputTelemetry(),
      music: this.audio.music.status,
      dynamicQuality: this.dynamicState,
      effectiveSettings: this.effectiveSettings,
    });
  }

  public dispose(): void {
    this.disposed = true;
    if (this.renderer && this.frameHandle) {
      this.renderer.cancelScheduledFrame(this.frameHandle);
    }
    this.resizeObserver?.disconnect();
    window.removeEventListener('keydown', this.handleKeyDown);
    window.removeEventListener('keyup', this.handleKeyUp);
    window.removeEventListener('blur', this.handleBlur);
    document.removeEventListener('visibilitychange', this.handleVisibility);
    document.removeEventListener('pointerlockchange', this.handlePointerLockChange);
    this.canvas.removeEventListener('mousedown', this.handleMouseDown);
    window.removeEventListener('mousemove', this.handleMouseMove);
    window.removeEventListener('mouseup', this.handleMouseUp);
    this.canvas.removeEventListener('contextmenu', this.handleContextMenu);
    this.canvas.removeEventListener('wheel', this.handleWheel);

    this.pool?.dispose();
    this.renderer?.dispose();
    this.audio.dispose();
    if (this.canvas.parentElement === this.container) {
      this.container.removeChild(this.canvas);
    }
  }
}
