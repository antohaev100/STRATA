// Master Game Controller bridging Rust WASM simulation, SharedArrayBuffer Worker Pool,
// WebGPU/WebGL2 Renderer, and Ray-Traced Web Audio Engine.

import { RayTracedAudioEngine, type AcousticMetricsSnapshot } from './acousticAudio';
import { VOXEL_MATERIALS, type ToolId } from './materials';
import { cameraForwardFromYawPitch } from './math';
import type { RendererBackend, StrataRenderer } from './rendererTypes';
import { computeSunDirection, type EngineSettings } from './settings';
import { loadStrataWasm, type StrataWasmExports } from './wasmBridge';
import { WebGlStrataRenderer } from './webglRenderer';
import { WebGpuStrataRenderer } from './webgpuRenderer';
import { VoxelWorkerPool } from './workerPool';

export type GameMode = 'title' | 'playing' | 'paused';

export interface HudSnapshot {
  ready: boolean;
  error: string | null;
  backend: RendererBackend;
  usingSharedArrayBuffer: boolean;
  activeThreads: number;
  fps: number;
  seed: number;
  voxelsEdited: number;
  activeDebris: number;
  flyMode: boolean;
  pointerLocked: boolean;
  targetHit: boolean;
  acoustic: AcousticMetricsSnapshot;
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

  // Chunk meshing queue
  private dirtyChunks = new Set<number>();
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
  private beaconPos: [number, number, number] = [66.5, 20.0, 46.5];
  private voxelsEdited = 0;
  private activeDebris = 0;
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
      wasm.set_debris_cap(this.settings.debrisCap);
      this.syncBeaconFromWasm();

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

      // 3. Spin up SharedArrayBuffer-backed Multithreaded Web Worker Pool
      const worldLen = wasm.get_world_len();
      const pool = new VoxelWorkerPool(wasmBytes, worldLen, this.seed);
      this.pool = pool;
      const voxels = this.getWorldVoxelView();
      await pool.setThreadCount(this.settings.workerThreads, voxels, this.seed);
      if (this.disposed) return;

      // 4. Upload voxel grid to WebGPU storage buffer & mesh all 36 chunks in parallel across workers!
      renderer.uploadVoxelGrid(voxels);
      const allChunks: Array<{ cx: number; cz: number }> = [];
      for (let cz = 0; cz < 6; cz++) {
        for (let cx = 0; cx < 6; cx++) {
          allChunks.push({ cx, cz });
        }
      }
      const sun = computeSunDirection(this.settings.sunElevation, this.settings.sunAzimuth);
      this.lastBakedSunKey = `${Math.round(this.settings.sunElevation)}_${Math.round(this.settings.sunAzimuth)}_${this.settings.rtShadowSamples > 0 ? 1 : 0}`;
      const meshes = await pool.meshChunksParallel(
        allChunks,
        sun[0], sun[1], sun[2],
        renderer.needsCpuShadowBake && this.settings.rtShadowSamples > 0,
        this.settings.rtShadowDistance,
      );
      if (this.disposed) return;
      renderer.uploadChunkMeshes(meshes);

      // 5. Initial resize & listeners
      const rect = this.container.getBoundingClientRect();
      this.cssW = Math.max(320, rect.width || window.innerWidth);
      this.cssH = Math.max(240, rect.height || window.innerHeight);
      renderer.resize(this.cssW, this.cssH, this.settings.resolutionScale);

      this.attachEvents();
      this.stepRustOnce();
      this.pushHudSnapshot(true);

      // Kick off first async acoustic ray trace
      void this.triggerAudioTrace();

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
        usingSharedArrayBuffer: false,
        activeThreads: 0,
        fps: 0,
        seed: this.seed,
        voxelsEdited: 0,
        activeDebris: 0,
        flyMode: false,
        pointerLocked: false,
        targetHit: false,
        acoustic: this.audio.metrics,
      });
    }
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
      this.audio.unlock(this.settings);
      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }
      this.canvas.focus();
    } else {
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
    this.audio.unlock(this.settings);
    this.audio.playBeaconChime(this.settings, true);
    void this.triggerAudioTrace();
  }

  public applySettings(next: EngineSettings): void {
    const prev = this.settings;
    this.settings = next;
    this.audio.applySettings(next);
    this.wasm?.set_debris_cap(next.debrisCap);

    if (this.renderer && Math.abs(prev.resolutionScale - next.resolutionScale) > 0.01) {
      this.renderer.resize(this.cssW, this.cssH, next.resolutionScale);
    }

    if (this.pool && prev.workerThreads !== next.workerThreads && this.wasm) {
      void this.pool.setThreadCount(next.workerThreads, this.getWorldVoxelView(), this.seed).then(() => {
        this.pushHudSnapshot(true);
      });
    }

    // If on WebGL2 fallback and sun angle or shadow toggle changed, re-bake DDA shadows across workers
    if (this.renderer?.needsCpuShadowBake) {
      const sunKey = `${Math.round(next.sunElevation)}_${Math.round(next.sunAzimuth)}_${next.rtShadowSamples > 0 ? 1 : 0}`;
      if (sunKey !== this.lastBakedSunKey) {
        this.lastBakedSunKey = sunKey;
        this.sunDirtyForCpuBake = true;
      }
    }

    // Re-trace acoustics immediately if audio ray budget changed
    if (
      prev.audioRayCount !== next.audioRayCount ||
      prev.audioMaxBounces !== next.audioMaxBounces ||
      prev.visualizeAudioRays !== next.visualizeAudioRays
    ) {
      void this.triggerAudioTrace();
    }
  }

  public async regenerateWorld(newSeed?: number): Promise<void> {
    if (!this.wasm || !this.pool || !this.renderer) return;
    this.seed = newSeed ?? Math.floor(100 + Math.random() * 89999);
    this.wasm.init_world(this.seed);
    this.wasm.set_debris_cap(this.settings.debrisCap);
    this.wasm.set_fly_mode(this.flyMode ? 1 : 0);
    this.yaw = 0.0;
    this.pitch = -0.05;
    this.voxelsEdited = 0;
    this.syncBeaconFromWasm();

    const voxels = this.getWorldVoxelView();
    this.renderer.uploadVoxelGrid(voxels);
    this.pool.syncWorld(voxels, this.seed);

    for (let i = 0; i < 36; i++) {
      this.dirtyChunks.add(i);
    }
    this.stepRustOnce();
    void this.flushDirtyChunks();
    void this.triggerAudioTrace();
    this.pushHudSnapshot(true);
  }

  private attachEvents(): void {
    this.resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry || !this.renderer) return;
      this.cssW = Math.max(320, entry.contentRect.width);
      this.cssH = Math.max(240, entry.contentRect.height);
      this.renderer.resize(this.cssW, this.cssH, this.settings.resolutionScale);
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
    this.audio.unlock(this.settings);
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
      this.audio.playPlace(this.settings);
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
        this.audio.playChisel(3, this.settings);
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'blaster') {
      const destroyed = this.wasm.detonate_at(hx + 0.5, hy + 0.5, hz + 0.5, 3.2);
      if (destroyed > 0) {
        this.trauma = Math.min(1.0, this.trauma + 0.55);
        this.hitstopTimer = 0.042; // Crisp 42ms impact hitstop
        this.audio.playExplosion(1.0, this.settings);
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'build') {
      const px = hx + nx;
      const py = hy + ny;
      const pz = hz + nz;
      const changed = this.wasm.edit_voxel(px, py, pz, this.buildMatId);
      if (changed) {
        this.audio.playPlace(this.settings);
        this.afterVoxelMutated();
      }
    } else if (this.tool === 'ping') {
      const bx = hx + nx + 0.5;
      const by = hy + ny + 0.5;
      const bz = hz + nz + 0.5;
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
      this.audio.playPlace(this.settings);
      this.afterVoxelMutated();
    }
  }

  private afterVoxelMutated(): void {
    if (!this.wasm || !this.renderer || !this.pool) return;
    this.collectDirtyChunksFromWasm();
    const voxels = this.getWorldVoxelView();
    this.renderer.uploadVoxelGrid(voxels);
    this.pool.syncWorld(voxels, this.seed);
    void this.flushDirtyChunks();
    void this.triggerAudioTrace();
  }

  private collectDirtyChunksFromWasm(): void {
    if (!this.wasm) return;
    const lo = this.wasm.take_dirty_chunk_mask_lo() >>> 0;
    const hi = this.wasm.take_dirty_chunk_mask_hi() >>> 0;
    if (lo === 0 && hi === 0) return;

    for (let i = 0; i < 32; i++) {
      if ((lo & (1 << i)) !== 0) this.dirtyChunks.add(i);
    }
    for (let i = 0; i < 4; i++) {
      if ((hi & (1 << i)) !== 0) this.dirtyChunks.add(32 + i);
    }
  }

  private async flushDirtyChunks(): Promise<void> {
    if (this.meshInFlight || !this.pool || !this.renderer) return;
    if (this.sunDirtyForCpuBake) {
      this.sunDirtyForCpuBake = false;
      for (let i = 0; i < 36; i++) this.dirtyChunks.add(i);
    }
    if (this.dirtyChunks.size === 0) return;

    this.meshInFlight = true;
    const batch: Array<{ cx: number; cz: number }> = [];
    for (const id of this.dirtyChunks) {
      batch.push({ cx: id % 6, cz: Math.floor(id / 6) });
    }
    this.dirtyChunks.clear();

    const sun = computeSunDirection(this.settings.sunElevation, this.settings.sunAzimuth);
    const meshes = await this.pool.meshChunksParallel(
      batch,
      sun[0], sun[1], sun[2],
      this.renderer.needsCpuShadowBake && this.settings.rtShadowSamples > 0,
      this.settings.rtShadowDistance,
    );
    if (!this.disposed && this.renderer) {
      this.renderer.uploadChunkMeshes(meshes);
    }
    this.meshInFlight = false;
    if (this.dirtyChunks.size > 0 || this.sunDirtyForCpuBake) {
      void this.flushDirtyChunks();
    }
  }

  private async triggerAudioTrace(): Promise<void> {
    if (this.audioTraceBusy || !this.pool || this.disposed) return;
    if (this.settings.audioPreset === 'off') return;
    this.audioTraceBusy = true;
    this.lastAudioTraceAt = performance.now();

    try {
      const res = await this.pool.traceAudioAsync(
        this.eyePos[0], this.eyePos[1], this.eyePos[2],
        this.yaw,
        this.beaconPos[0], this.beaconPos[1], this.beaconPos[2],
        this.settings.audioRayCount,
        this.settings.audioMaxBounces,
      );
      if (!this.disposed) {
        this.audio.applyRayTracedMetrics(res.metrics, this.settings);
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
    const rawDt = (now - this.lastStepTime) / 1000;
    this.lastStepTime = now;
    const dt = Math.min(Math.max(rawDt, 0.001), 0.05);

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
      // Atmospheric orbital camera tour over the valley, arched bridge, villa, and stone watchtower
      const angle = this.simTime * 0.14 - 0.55;
      const radius = 33.5;
      const cx = 49.0;
      const cz = 46.0;
      eyeX = cx + Math.sin(angle) * radius;
      eyeZ = cz - Math.cos(angle) * radius;
      eyeY = 25.5 + Math.sin(this.simTime * 0.35) * 2.2;
      // Offset look slightly left so tower & village sit heroically on the right 60% while sky fills left-third
      targetX = 47.0 + Math.cos(angle) * 5.0;
      targetY = 16.5;
      targetZ = 47.0;
    } else {
      const shake = this.trauma * this.trauma;
      const shakeYaw = (Math.sin(now * 0.061) * 0.032) * shake;
      const shakePitch = (Math.cos(now * 0.073) * 0.028) * shake;
      const fwd = cameraForwardFromYawPitch(this.yaw + shakeYaw, this.pitch + shakePitch);
      targetX = eyeX + fwd[0] * 10;
      targetY = eyeY + fwd[1] * 10;
      targetZ = eyeZ + fwd[2] * 10;
    }

    const sunDir = computeSunDirection(this.settings.sunElevation, this.settings.sunAzimuth);
    const debrisPtr = this.wasm.get_debris_ptr();
    const debrisData = new Float32Array(this.wasm.memory.buffer, debrisPtr, 512 * 16);

    this.renderer.render({
      eyeX, eyeY, eyeZ,
      targetX, targetY, targetZ,
      time: this.simTime,
      settings: this.settings,
      sunDir,
      beaconPos: this.beaconPos,
      debrisData,
      debrisCount: this.activeDebris,
      targetVoxel: this.mode === 'playing' ? this.targetVoxel : null,
      audioVisSegments: this.audioVisSegments,
      showAudioVis: this.mode === 'playing' && this.settings.visualizeAudioRays,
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
    const walkDist = p[7];
    this.voxelsEdited = Math.round(p[8] + p[9]);

    if (this.mode === 'playing' && walkDist - this.lastFootstepDist > 2.35) {
      this.lastFootstepDist = walkDist;
      this.audio.playFootstep(this.settings);
    }

    // Handle boulder smash chunks & debris impact sounds
    const prevDirty = this.dirtyChunks.size;
    this.collectDirtyChunksFromWasm();
    if (this.dirtyChunks.size > prevDirty && this.renderer && this.pool) {
      const voxels = this.getWorldVoxelView();
      this.renderer.uploadVoxelGrid(voxels);
      this.pool.syncWorld(voxels, this.seed);
      this.trauma = Math.min(1.0, this.trauma + 0.25);
    }

    const impCount = this.wasm.get_impact_events_count();
    if (impCount > 0 && this.mode === 'playing') {
      const impArr = new Float32Array(this.wasm.memory.buffer, this.wasm.get_impact_events_ptr(), impCount * 5);
      // Play top 2 strongest impacts per frame
      for (let i = 0; i < Math.min(2, impCount); i++) {
        this.audio.playDebrisImpact(impArr[i * 5 + 3], this.settings);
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

      // Periodic async ray-traced acoustic update (~4Hz) + ambient beacon chime
      if (nowMs - this.lastAudioTraceAt > 260) {
        void this.triggerAudioTrace();
      }
      this.audio.maybePulseBeacon(this.simTime, this.settings);
    }
  }

  private pushHudSnapshot(force: boolean): void {
    const now = performance.now();
    if (!force && now - this.lastHudPush < 120) return;
    this.lastHudPush = now;
    this.onHudUpdate({
      ready: Boolean(this.renderer && this.wasm),
      error: null,
      backend: this.renderer?.backend ?? 'WebGL2 (Vertex-RT Fallback)',
      usingSharedArrayBuffer: this.pool?.usingSharedArrayBuffer ?? false,
      activeThreads: this.pool?.threadCount ?? 0,
      fps: this.currentFps,
      seed: this.seed,
      voxelsEdited: this.voxelsEdited,
      activeDebris: this.activeDebris,
      flyMode: this.flyMode,
      pointerLocked: this.pointerLocked,
      targetHit: this.targetVoxel !== null,
      acoustic: this.audio.metrics,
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
