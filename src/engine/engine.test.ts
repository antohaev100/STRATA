import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  applyAudioPreset,
  applyQualityPreset,
  computeSunDirection,
  createDefaultSettings,
  DEBUG_RENDER_MODE_INDEX,
  detectHardwareStartingPreset,
  estimateRayBudgetPerFrame,
  switchToManualFromEffective,
  updateSettingField,
} from './settings';
import { buildOverlayLines } from './rendererTypes';
import {
  applyDynamicLevelsToSettings,
  computeChunkLodForDistance,
  computePriorityWeightedLevels,
  DynamicQualityGovernor,
} from './qualityGovernor';
import { ProceduralMusicEngine } from './proceduralMusic';
import {
  cameraForwardFromYawPitch,
  mat4Invert,
  mat4LookAt,
  mat4Multiply,
  mat4Perspective,
} from './math';
import type { StrataWasmExports } from './wasmBridge';

test('settings presets scale from extreme_perf to extreme_quality and detect custom overrides', () => {
  const base = createDefaultSettings(4);
  const perf = applyQualityPreset(base, 'extreme_perf');
  const ultra = applyQualityPreset(base, 'extreme_quality');

  assert.equal(perf.rtShadowSamples, 0);
  assert.equal(perf.rtGiRays, 0);
  assert.equal(ultra.rtShadowSamples, 8);
  assert.equal(ultra.rtGiRays, 8);
  assert.ok(ultra.debrisCap > perf.debrisCap);

  const perfBudget = estimateRayBudgetPerFrame(perf);
  const ultraBudget = estimateRayBudgetPerFrame(ultra);
  assert.ok(ultraBudget.gpuRaysPerPixel > perfBudget.gpuRaysPerPixel);
  assert.ok(ultraBudget.audioRaySegments > perfBudget.audioRaySegments);

  const custom = updateSettingField(ultra, 'rtShadowSamples', 2);
  assert.equal(custom.preset, 'custom');

  const studioAudio = applyAudioPreset(perf, 'studio');
  assert.equal(studioAudio.audioRayCount, 256);
  assert.equal(studioAudio.audioMaxBounces, 6);
});

test('sun direction vector is normalized and points upward', () => {
  const [x, y, z] = computeSunDirection(38, 132);
  const len = Math.hypot(x, y, z);
  assert.ok(Math.abs(len - 1.0) < 1e-5);
  assert.ok(y > 0.5);
});

test('mat4 perspective + lookAt * inverse equals identity', () => {
  const proj = mat4Perspective(new Float32Array(16), Math.PI / 3, 16 / 9, 0.1, 200, true);
  const view = mat4LookAt(new Float32Array(16), 48, 22, 18, 48, 16, 48);
  const vp = mat4Multiply(new Float32Array(16), proj, view);
  const inv = new Float32Array(16);
  assert.equal(mat4Invert(inv, vp), true);

  const prod = mat4Multiply(new Float32Array(16), vp, inv);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const expected = r === c ? 1 : 0;
      assert.ok(Math.abs(prod[c * 4 + r] - expected) < 1e-4, `cell (${r},${c}) was ${prod[c * 4 + r]}`);
    }
  }

  const fwd = cameraForwardFromYawPitch(0, 0);
  assert.ok(Math.abs(fwd[2] - 1) < 1e-6);
});

test('compiled Rust WASM binary generates world, meshes chunks, simulates detonation physics, and traces acoustics', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  const solidCount = wasm.init_world(1042);
  assert.ok(solidCount > 70_000, `Expected procedural voxel valley > 70k solid voxels, got ${solidCount}`);

  // Locate seeded Downtown tower via beaconPos (sits inside the tower lobby, 3.2m chunks at 10cm resolution)
  const beacon = new Float32Array(wasm.memory.buffer, wasm.get_beacon_ptr(), 3).slice();
  const towerCx = Math.floor(beacon[0] / 3.2);
  const towerCz = Math.floor(beacon[2] / 3.2);

  // Mesh tower chunk across all 6 Vertex LOD levels (10cm, 20cm, 40cm, 80cm, 1.6m, 3.2m)
  const verts0 = wasm.mesh_chunk_lod(towerCx, towerCz, 0, 0.5, 0.7, 0.5, 0, 24.0);
  const verts1 = wasm.mesh_chunk_lod(towerCx, towerCz, 1, 0.5, 0.7, 0.5, 0, 24.0);
  const verts2 = wasm.mesh_chunk_lod(towerCx, towerCz, 2, 0.5, 0.7, 0.5, 0, 24.0);
  const verts3 = wasm.mesh_chunk_lod(towerCx, towerCz, 3, 0.5, 0.7, 0.5, 0, 24.0);
  const verts4 = wasm.mesh_chunk_lod(towerCx, towerCz, 4, 0.5, 0.7, 0.5, 0, 24.0);
  const verts5 = wasm.mesh_chunk_lod(towerCx, towerCz, 5, 0.5, 0.7, 0.5, 0, 24.0);
  assert.ok(verts0 > 1000, `Expected > 1000 vertices at 10cm LOD 0, got ${verts0}`);
  assert.ok(verts1 < verts0, `Expected 20cm LOD 1 (${verts1}) < LOD 0 (${verts0})`);
  assert.ok(verts2 < verts1, `Expected 40cm LOD 2 (${verts2}) < LOD 1 (${verts1})`);
  assert.ok(verts3 <= verts2 && verts3 > 0, `Expected 80cm LOD 3 (${verts3}) <= LOD 2 (${verts2})`);
  assert.ok(verts4 <= verts3 && verts4 > 0, `Expected 1.6m LOD 4 (${verts4}) <= LOD 3 (${verts3})`);
  assert.ok(verts5 <= verts4 && verts5 > 0, `Expected 3.2m LOD 5 (${verts5}) <= LOD 4 (${verts4})`);

  // Detonate on the tower wall and verify 10cm voxels break, physics debris & particles spawn
  wasm.set_particle_budget(768);
  const destroyed = wasm.detonate_at(beacon[0] - 4.0, beacon[1], beacon[2], 1.4);
  assert.ok(destroyed > 100, `Expected 10cm detonation to destroy > 100 voxels, got ${destroyed}`);

  const activeDebris = wasm.step_simulation(0.016, 0, 0, 0, 0, 0);
  assert.ok(activeDebris > 5, `Expected active rigid-body physics debris > 5, got ${activeDebris}`);
  const activeParticles = wasm.get_particles_count();
  assert.ok(activeParticles > 10, `Expected active zero-texture particles > 10, got ${activeParticles}`);

  // Run 3D DDA ray-traced acoustics inside the tower lobby vs open sky
  wasm.trace_audio_rays(beacon[0], beacon[1], beacon[2], 0.0, beacon[0], beacon[1] + 1.5, beacon[2], 96, 4);
  const indoor = new Float32Array(wasm.memory.buffer, wasm.get_audio_metrics_ptr(), 28).slice();

  wasm.trace_audio_rays(beacon[0] - 7.5, 22.0, beacon[2] - 7.5, 0.0, beacon[0], beacon[1] + 1.5, beacon[2], 96, 4);
  const outdoor = new Float32Array(wasm.memory.buffer, wasm.get_audio_metrics_ptr(), 28).slice();

  assert.ok(indoor[5] > outdoor[5], `Expected indoor tower enclosure (${indoor[5]}) > open sky (${outdoor[5]})`);
  assert.ok(indoor[3] > outdoor[3], `Expected indoor RT60 (${indoor[3]}s) > open sky (${outdoor[3]}s)`);
});

test('dynamic FPS-target quality governor scales continuously and respects feature priorities', () => {
  const gov = new DynamicQualityGovernor();
  gov.reset(0.8);

  const settings = createDefaultSettings(8);
  settings.qualityMode = 'auto_fps';
  settings.targetFps = 120; // 8.33ms target
  settings.priorities = {
    audio: 'max',
    lighting: 'low',
    geometry: 'low',
    particles: 'normal',
    resolution: 'normal',
  };

  // Simulate heavy frames (30ms -> ~33 FPS, well below 120 FPS target)
  let last = gov.step(30, settings);
  for (let i = 0; i < 60; i++) {
    last = gov.step(30, settings);
  }

  assert.ok(last.state.masterBudget < 0.7, `Expected budget to scale down under load, got ${last.state.masterBudget}`);
  assert.ok(
    last.state.levels.audio > last.state.levels.lighting + 0.25,
    `Expected prioritized audio (${last.state.levels.audio}) >> low-priority lighting (${last.state.levels.lighting})`,
  );
  assert.ok(
    last.state.levels.audio > last.state.levels.geometry + 0.25,
    `Expected prioritized audio (${last.state.levels.audio}) >> low-priority geometry (${last.state.levels.geometry})`,
  );
  assert.ok(last.effective.audioRayCount > 80, `Expected prioritized audio rays > 80, got ${last.effective.audioRayCount}`);

  // Simulate plenty of headroom (target 30 FPS with 8ms frames for ~2s) -> scales back up smoothly
  settings.targetFps = 30;
  for (let i = 0; i < 260; i++) {
    last = gov.step(8, settings);
  }
  assert.ok(last.state.masterBudget > 0.85, `Expected budget to scale back up with headroom, got ${last.state.masterBudget}`);

  // Manual mode bypasses dynamic adjustment
  const manual = updateSettingField(settings, 'qualityMode', 'manual');
  manual.rtShadowSamples = 3.5;
  manual.lodQuality = 0.45;
  const manualRes = gov.step(40, manual);
  assert.equal(manualRes.state.status, 'manual');
  assert.equal(manualRes.effective.rtShadowSamples, 3.5);
  assert.equal(manualRes.effective.lodQuality, 0.45);

  // Priority-weighted curve & continuous chunk LOD distance rings
  const weighted = computePriorityWeightedLevels(0.5, {
    audio: 'max',
    lighting: 'normal',
    geometry: 'low',
    particles: 'normal',
    resolution: 'normal',
  });
  assert.ok(weighted.audio > weighted.lighting && weighted.lighting > weighted.geometry);
  assert.equal(computeChunkLodForDistance(4, 1.0), 0);
  // Immediate foreground chunks (<= 5.5m) stay at 10cm/20cm (<= LOD 1) even at 0% LOD quality
  assert.ok(computeChunkLodForDistance(4, 0.0) <= 1);
  assert.equal(computeChunkLodForDistance(4, 1.0, 2, 5), 2); // Respects minLod = 40cm
  assert.equal(computeChunkLodForDistance(80, 0.0, 0, 3), 3); // Respects maxLod = 80cm
  assert.equal(computeChunkLodForDistance(80, 0.0, 0, 5), 5); // Reaches LOD 5 (3.2m)
});

test('structural collapse physics: destroying the base of a 10cm structure collapses the entire detached mass', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);
  wasm.set_debris_cap(512);
  wasm.set_particle_budget(512);

  // Build a crisp 10cm pillar + cantilevered roof block right above the starting plaza (1.0m x 2.0m x 1.0m)
  const beacon = new Float32Array(wasm.memory.buffer, wasm.get_beacon_ptr(), 3).slice();
  const px = Math.floor(beacon[0] * 10);
  const py = 83;
  const pz = Math.floor(beacon[2] * 10);
  for (let y = py; y < py + 24; y++) {
    for (let z = pz - 3; z <= pz + 3; z++) {
      for (let x = px - 3; x <= px + 3; x++) {
        wasm.edit_voxel(x, y, z, 3);
      }
    }
  }
  const countUpper = () => {
    let c = 0;
    for (let y = py + 10; y < py + 24; y++) {
      for (let z = pz - 3; z <= pz + 3; z++) {
        for (let x = px - 3; x <= px + 3; x++) {
          if (wasm.sample_voxel_at(x, y, z) !== 0) c++;
        }
      }
    }
    return c;
  };
  const before = countUpper();
  assert.ok(before > 500, `Expected > 500 upper 10cm pillar voxels, got ${before}`);

  // Blast out the base of the 10cm pillar
  wasm.detonate_at(px * 0.1, (py + 3) * 0.1, pz * 0.1, 0.9);
  const after = countUpper();
  assert.equal(after, 0, `Expected severed 10cm structure (${before} voxels) to collapse completely, ${after} remained!`);

  const debrisCount = wasm.step_simulation(0.016, 0, 0, 0, 0, 0);
  assert.ok(debrisCount > 20, `Expected cascading physics debris (> 20), got ${debrisCount}`);
});

test('realistic structural mechanics: small side breach leaves 10cm skyscraper standing while heavy undermining collapses it', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);
  wasm.set_debris_cap(512);
  const beacon = new Float32Array(wasm.memory.buffer, wasm.get_beacon_ptr(), 3).slice();
  const txM = beacon[0];
  const tyM = beacon[1];
  const tzM = beacon[2];
  const tx = Math.floor(txM * 10);
  const ty = Math.floor(tyM * 10);
  const tz = Math.floor(tzM * 10);

  const countUpper = () => {
    let c = 0;
    for (let y = ty + 20; y < 275; y += 2) {
      for (let z = tz - 40; z <= tz + 40; z += 2) {
        for (let x = tx - 40; x <= tx + 40; x += 2) {
          const m = wasm.sample_voxel_at(x, y, z);
          if (m !== 0 && m !== 10 && m !== 8 && m !== 9) c++;
        }
      }
    }
    return c;
  };

  const initialUpper = countUpper();
  assert.ok(initialUpper > 2500, `Expected intact 10cm skyscraper sample > 2500 voxels, got ${initialUpper}`);

  // 1. Small single blast on one side of the base -> MUST stay standing
  wasm.detonate_at(txM - 4.0, tyM, tzM, 1.2);
  const afterSmallHole = countUpper();
  assert.ok(
    afterSmallHole > initialUpper * 0.85,
    `Small side breach should NOT collapse intact 10cm skyscraper (${afterSmallHole} vs ${initialUpper})`,
  );

  // 2. Blast away all 4 base walls around the 8m x 8m tower footprint
  for (const [dx, dz] of [[-4, -2], [-4, 2], [4, -2], [4, 2], [-2, -4], [2, -4], [-2, 4], [2, 4]]) {
    wasm.detonate_at(txM + dx, tyM, tzM + dz, 2.3);
  }
  const afterUndermine = countUpper();
  assert.ok(
    afterUndermine < initialUpper * 0.15,
    `Undermined 10cm skyscraper should collapse, but ${afterUndermine}/${initialUpper} voxels stayed hovering!`,
  );
});

test('multi-seed procedural world generation produces genuinely distinct worlds, landmarks, and valid spawns', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  const seeds = [1042, 2026, 7777, 42424];
  const beacons: Array<[number, number, number]> = [];
  const snapshots: Uint8Array[] = [];

  for (const seed of seeds) {
    const solid = wasm.init_world(seed);
    assert.ok(solid > 65_000, `Seed ${seed} generated too few solid voxels: ${solid}`);

    const b = new Float32Array(wasm.memory.buffer, wasm.get_beacon_ptr(), 3).slice();
    beacons.push([b[0], b[1], b[2]]);

    // Step once to read spawn eye position (meters -> 10cm voxel index) and verify player is NOT buried
    wasm.step_simulation(0.016, 0, 0, 0, 0, 0);
    const p = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10).slice();
    const headMat = wasm.sample_voxel_at(Math.floor(p[0] * 10), Math.floor(p[1] * 10), Math.floor(p[2] * 10));
    assert.equal(headMat, 0, `Seed ${seed} spawned player head inside non-air voxel ${headMat}`);

    const worldView = new Uint8Array(wasm.memory.buffer, wasm.get_world_ptr(), wasm.get_world_len());
    snapshots.push(worldView.slice());
  }

  // Landmarks (beacon inside watchtower) must genuinely relocate across seeds!
  let maxBeaconShift = 0;
  for (let i = 1; i < beacons.length; i++) {
    const dist = Math.hypot(beacons[i][0] - beacons[0][0], beacons[i][2] - beacons[0][2]);
    maxBeaconShift = Math.max(maxBeaconShift, dist);
  }
  assert.ok(
    maxBeaconShift > 8.0,
    `Expected watchtower/landmark position to vary across seeds by > 8m, max shift was ${maxBeaconShift.toFixed(1)}m`,
  );

  // Voxel volume must differ substantially between seeds
  let diffs = 0;
  for (let i = 0; i < snapshots[0].length; i++) {
    if (snapshots[0][i] !== snapshots[1][i]) diffs++;
  }
  assert.ok(diffs > 45_000, `Expected > 45,000 differing voxels between seeds, got ${diffs}`);
});

test('procedural adaptive music changes themes by environment and reacts to gameplay events', () => {
  const music = new ProceduralMusicEngine();

  // 1. Open Valley
  music.updateEnvironment({
    enclosure: 0.12,
    rt60: 0.35,
    altitude: 15,
    nearWater: false,
    sunElevation: 45,
    flyMode: false,
    speed: 0,
    activeDebris: 0,
  });
  assert.equal(music.status.theme, 'Valley Breeze');
  assert.equal(music.status.scale, 'C Lydian');
  const baseBpm = music.status.bpm;

  // 2. Enclosed Stone Vault
  music.updateEnvironment({
    enclosure: 0.72,
    rt60: 1.9,
    altitude: 16,
    nearWater: false,
    sunElevation: 45,
    flyMode: false,
    speed: 0,
    activeDebris: 0,
  });
  assert.equal(music.status.theme, 'Vault Echoes');
  assert.equal(music.status.scale, 'D Aeolian');

  // 3. Riverside
  music.updateEnvironment({
    enclosure: 0.2,
    rt60: 0.4,
    altitude: 9,
    nearWater: true,
    sunElevation: 45,
    flyMode: false,
    speed: 0,
    activeDebris: 0,
  });
  assert.equal(music.status.theme, 'River Glass');

  // 4. High Altitude / Free Fly
  music.updateEnvironment({
    enclosure: 0.05,
    rt60: 0.2,
    altitude: 34,
    nearWater: false,
    sunElevation: 45,
    flyMode: true,
    speed: 12,
    activeDebris: 0,
  });
  assert.equal(music.status.theme, 'Skyward Drift');

  // 5. Golden Hour / Dusk
  music.updateEnvironment({
    enclosure: 0.2,
    rt60: 0.4,
    altitude: 15,
    nearWater: false,
    sunElevation: 16,
    flyMode: false,
    speed: 0,
    activeDebris: 0,
  });
  assert.equal(music.status.theme, 'Amber Dusk');

  // 6. Explosion event raises tension & BPM
  music.notifyEvent('explosion', 1.2);
  assert.ok(music.status.tension >= 0.5, `Expected explosion tension >= 0.5, got ${music.status.tension}`);
  assert.ok(music.status.bpm > baseBpm, `Expected explosion BPM (${music.status.bpm}) > base (${baseBpm})`);
  assert.equal(music.status.lastEvent, 'Blast Surge');

  // 7. Build event switches driver & softens tension
  const tBeforeBuild = music.status.tension;
  music.notifyEvent('build', 1.0);
  assert.equal(music.status.lastEvent, 'Constructive Motif');
  assert.ok(music.status.tension < tBeforeBuild);
});

test('governor starts laptop-friendly, rejects single-frame spikes, and adapts quickly to sustained slow frames', () => {
  const gov = new DynamicQualityGovernor();
  const settings = createDefaultSettings(8);

  // Laptop-friendly initial budget (<= 0.45) so integrated GPUs get playable FPS immediately
  const initial = gov.getState(settings);
  assert.ok(
    initial.masterBudget <= 0.45,
    `Expected laptop-friendly initial budget <= 0.45, got ${initial.masterBudget}`,
  );

  // Single 250ms screenshot/tab hitch amid smooth 14ms frames should NOT tank quality
  gov.step(14, settings);
  gov.step(14, settings);
  gov.step(14, settings);
  const beforeSpike = gov.step(14, settings).state.masterBudget;
  const afterSpike = gov.step(250, settings).state.masterBudget;
  assert.ok(
    beforeSpike - afterSpike < 0.04,
    `Single-frame hitch dropped budget too much: ${beforeSpike} -> ${afterSpike}`,
  );

  // Sustained slow laptop frames (120ms = 8 FPS) must quickly reduce budget within 12 frames
  gov.reset(0.4);
  let res = gov.step(120, settings);
  for (let i = 0; i < 12; i++) {
    res = gov.step(120, settings);
  }
  assert.ok(
    res.state.masterBudget < 0.30,
    `Expected smooth scale-down under sustained 120ms laptop load, got ${res.state.masterBudget}`,
  );
});

test('quality governor stabilizes smoothly in closed-loop laptop simulation without sawtooth jumps', () => {
  const gov = new DynamicQualityGovernor();
  const settings = createDefaultSettings(8);
  settings.qualityMode = 'auto_fps';
  settings.targetFps = 60; // 16.67ms target

  // Simulate a realistic laptop WebGPU pipeline with 2-frame swapchain latency and a heavy ray-tracing cliff at 24%
  const simulateLaptopGpuMs = (budget: number): number => {
    const base = 10.0 + 20.0 * Math.pow(budget, 1.2);
    const cliff = budget > 0.24 ? 130.0 : 0.0; // Heavy RT shadow/GI stall on laptop iGPU past 24%
    return base + cliff;
  };

  const budgets: number[] = [];
  let maxSingleJump = 0;
  let prevBudget = gov.getState(settings).masterBudget;
  const gpuPipe = [prevBudget, prevBudget]; // 2-frame GPU swapchain queue delay

  for (let i = 0; i < 480; i++) {
    const renderedBudget = gpuPipe.shift()!;
    gpuPipe.push(prevBudget);
    const ms = simulateLaptopGpuMs(renderedBudget);
    const out = gov.step(ms, settings);
    const b = out.state.masterBudget;
    maxSingleJump = Math.max(maxSingleJump, Math.abs(b - prevBudget));
    budgets.push(b);
    prevBudget = b;
  }

  // 1. Never jump wildly in a single frame (e.g. 25% -> 0% in one go)
  assert.ok(
    maxSingleJump <= 0.02,
    `Governor jumped too sharply in a single frame: ${(maxSingleJump * 100).toFixed(1)}%`,
  );

  // 2. Stabilize with low peak-to-peak oscillation in the settled window (last 200 frames)
  const settled = budgets.slice(280);
  const minB = Math.min(...settled);
  const maxB = Math.max(...settled);
  const swing = maxB - minB;
  assert.ok(
    swing < 0.05,
    `Governor oscillated instead of stabilizing: settled range ${(minB * 100).toFixed(1)}%..${(maxB * 100).toFixed(1)}% (swing ${(swing * 100).toFixed(1)}%)`,
  );

  // 3. Settled quality stays near the laptop's true sustainable ceiling (~15%..24%), not bouncing to 0%
  const avgB = settled.reduce((a, b) => a + b, 0) / settled.length;
  assert.ok(
    avgB >= 0.14 && avgB <= 0.245,
    `Expected governor to stabilize near sustainable budget (14%..24.5%), got ${(avgB * 100).toFixed(1)}%`,
  );
});

test('hardware detection picks safe starting preset and Dynamic-to-Manual handoff preserves calibrated quality', () => {
  // Default settings start safely at 'low' (laptop-friendly) instead of 'high'
  const def = createDefaultSettings(8);
  assert.equal(def.preset, 'low');

  // Hardware classification
  assert.equal(
    detectHardwareStartingPreset({ gpuLabel: 'Intel(R) Iris(R) Xe Graphics', hardwareConcurrency: 8 }),
    'low',
  );
  assert.equal(
    detectHardwareStartingPreset({ gpuLabel: 'AMD Radeon(TM) Graphics', hardwareConcurrency: 12 }),
    'low',
  );
  assert.equal(
    detectHardwareStartingPreset({ gpuLabel: 'Google SwiftShader', isSoftware: true, hardwareConcurrency: 8 }),
    'extreme_perf',
  );
  assert.equal(
    detectHardwareStartingPreset({ gpuLabel: 'NVIDIA GeForce RTX 4080', hardwareConcurrency: 16, deviceMemoryGb: 8 }),
    'high',
  );
  assert.equal(
    detectHardwareStartingPreset({ gpuLabel: 'NVIDIA GeForce GTX 1660', hardwareConcurrency: 8 }),
    'medium',
  );

  // Switching from Dynamic FPS Target -> Manual preserves live calibrated effective settings (zero FPS crash!)
  const calibrated = {
    ...def,
    resolutionScale: 0.62,
    lodQuality: 0.22,
    rtShadowSamples: 0,
    rtGiRays: 0,
    particleQuality: 0.22,
    debrisCap: 131,
    particleBudget: 225,
    audioRayCount: 40,
  };
  const manual = switchToManualFromEffective(def, calibrated);
  assert.equal(manual.qualityMode, 'manual');
  assert.equal(manual.resolutionScale, 0.62);
  assert.equal(manual.lodQuality, 0.22);
  assert.equal(manual.rtShadowSamples, 0);
  assert.equal(manual.audioRayCount, 40);
});

test('hybrid Surface Nets mesher produces smooth organic normals and scales cleanly across LODs', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);

  // Mesh a chunk inside the active 8x8 window with cubic (0.0) vs full Surface Nets (1.0)
  const testCx = wasm.get_origin_cx() + 4;
  const testCz = wasm.get_origin_cz() + 4;
  const vertsCubic = wasm.mesh_chunk_hybrid(testCx, testCz, 0, 0.0, 0.5, 0.7, 0.5, 0, 24.0);
  const vertsSmooth0 = wasm.mesh_chunk_hybrid(testCx, testCz, 0, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  const vertsSmooth2 = wasm.mesh_chunk_hybrid(testCx, testCz, 2, 1.0, 0.5, 0.7, 0.5, 0, 24.0);

  assert.ok(vertsCubic > 500, `Expected cubic mesh > 500 verts, got ${vertsCubic}`);
  assert.ok(vertsSmooth0 > 500, `Expected hybrid Surface Nets mesh > 500 verts, got ${vertsSmooth0}`);
  assert.ok(vertsSmooth2 < vertsSmooth0, `Expected LOD 2 hybrid (${vertsSmooth2}) < LOD 0 hybrid (${vertsSmooth0})`);

  const floatLen = wasm.get_mesh_float_len();
  const mesh = new Float32Array(wasm.memory.buffer, wasm.get_mesh_ptr(), floatLen);
  wasm.mesh_chunk_hybrid(testCx, testCz, 0, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  const smoothLen = wasm.get_mesh_float_len();
  const smoothMesh = new Float32Array(wasm.memory.buffer, wasm.get_mesh_ptr(), smoothLen);

  for (let i = 0; i < smoothLen; i += 12) {
    assert.ok(Number.isFinite(smoothMesh[i]) && Number.isFinite(smoothMesh[i + 1]) && Number.isFinite(smoothMesh[i + 2]));
    const nx = Math.abs(smoothMesh[i + 4]);
    const ny = Math.abs(smoothMesh[i + 5]);
    const nz = Math.abs(smoothMesh[i + 6]);
    const nlen = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(nlen - 1.0) < 1e-3, `Expected unit normal, got length ${nlen}`);
  }
  assert.ok(mesh.length > 0 && smoothLen > 0);
});

test('infinite procedural city & countryside streams seamlessly in all directions with persistent edits', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);
  const startOcx = wasm.get_origin_cx();
  const startOcz = wasm.get_origin_cz();

  // Place a persistent custom Lantern voxel (mat 12) inside the starting 10cm portal
  const markerX = (startOcx + 4) * 32 + 8;
  const markerY = 110;
  const markerZ = (startOcz + 4) * 32 + 8;
  wasm.edit_voxel(markerX, markerY, markerZ, 12);
  assert.equal(wasm.sample_voxel_at(markerX, markerY, markerZ), 12);

  // Fly +X over 140 meters (crossing 40+ 3.2m chunks!) — must NEVER hit a hard stop!
  wasm.set_fly_mode(1);
  wasm.set_player_look(Math.PI / 2, 0);
  for (let i = 0; i < 160; i++) {
    wasm.step_simulation(0.05, 1, 0, 0, 0, 1);
  }
  const pEast = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10).slice();
  assert.ok(pEast[0] > 120, `Expected infinite +X flight > 120m without hard stop, got x=${pEast[0].toFixed(1)}m`);
  const eastOcx = wasm.get_origin_cx();
  assert.ok(eastOcx >= 30, `Expected streaming origin_cx to shift east (>= 30), got ${eastOcx}`);

  const eastVerts = wasm.mesh_chunk_hybrid(eastOcx + 4, wasm.get_origin_cz() + 4, 2, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  assert.ok(eastVerts > 100, `Expected newly streamed +120m chunk to have > 100 verts, got ${eastVerts}`);

  // Verify zero vertical height ceiling when flying upward (can soar > 100m high!)
  for (let i = 0; i < 120; i++) {
    wasm.step_simulation(0.05, 0, 0, 1, 0, 1);
  }
  const pHigh = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10).slice();
  assert.ok(pHigh[1] > 100, `Expected unbounded vertical flight > 100m with no ceiling, got y=${pHigh[1].toFixed(1)}m`);

  // Fly back toward marker and verify our custom 10cm voxel edit persisted across streaming!
  const targetX = markerX * 0.1;
  const targetZ = markerZ * 0.1;
  for (let step = 0; step < 260; step++) {
    const p = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10);
    const dx = targetX - p[0];
    const dz = targetZ - p[2];
    if (Math.hypot(dx, dz) < 3.0) break;
    wasm.set_player_look(Math.atan2(dx, dz), 0);
    wasm.step_simulation(0.05, 1, 0, 0, 0, 1);
  }
  assert.equal(
    wasm.sample_voxel_at(markerX, markerY, markerZ),
    12,
    'Expected player-placed 10cm voxel edit to persist after streaming >120m away and returning',
  );
});

test('debug visualizations preserve quality presets and emit valid 3D wireframe overlays', () => {
  const base = createDefaultSettings(8);
  assert.equal(base.debugRenderMode, 'lit');
  assert.equal(DEBUG_RENDER_MODE_INDEX.normals, 1);
  assert.equal(DEBUG_RENDER_MODE_INDEX.depth, 6);

  // Toggling debug visualizations must NOT alter the active quality preset
  const withDebug = updateSettingField(
    updateSettingField(base, 'debugRenderMode', 'normals'),
    'showChunkBounds',
    true,
  );
  assert.equal(withDebug.preset, base.preset);
  assert.equal(withDebug.debugRenderMode, 'normals');
  assert.equal(withDebug.showChunkBounds, true);

  // Verify buildOverlayLines emits finite 3D line segments for chunk/LOD grid, city blocks, and physics boxes
  const scratch = new Float32Array(4096 * 7);
  const lods = new Uint8Array(36);
  lods[0] = 0;
  lods[1] = 1;
  lods[2] = 2;
  lods[3] = 3;
  const debris = new Float32Array(16 * 2);
  debris.set([4, 15, 6, 0.5, 0, 0, 0, 3, 0.8, 0.7, 0.6, 0, 2, 4, -1, 5], 0);
  debris.set([8, 16, 10, 0.6, 0, 0, 0, 4, 0.4, 0.4, 0.5, 0, -3, 2, 1, 5], 16);

  const baseVerts = buildOverlayLines(scratch, {
    targetVoxel: null,
    beaconPos: [0, 12, 0],
    audioVisSegments: null,
    showAudioVis: false,
    showChunkBounds: false,
    showCityBlocks: false,
    showPhysicsBoxes: false,
    originCx: -3,
    originCz: -3,
    chunkLods: lods,
    debrisData: debris,
    debrisCount: 2,
  });

  const allDebugVerts = buildOverlayLines(scratch, {
    targetVoxel: [2, 24, 2],
    beaconPos: [0, 12, 0],
    audioVisSegments: null,
    showAudioVis: false,
    showChunkBounds: true,
    showCityBlocks: true,
    showPhysicsBoxes: true,
    originCx: -3,
    originCz: -3,
    chunkLods: lods,
    debrisData: debris,
    debrisCount: 2,
  });

  assert.ok(allDebugVerts > baseVerts + 400, `Expected rich 3D debug wireframe vertices (> ${baseVerts + 400}), got ${allDebugVerts}`);
  for (let i = 0; i < allDebugVerts * 7; i++) {
    assert.ok(Number.isFinite(scratch[i]), `Non-finite vertex float at index ${i}`);
  }
});

test('continuous viewDistance scales from extreme low to extreme high in presets, governor, and far-LOD blocks', async () => {
  const base = createDefaultSettings(8);
  const perf = applyQualityPreset(base, 'extreme_perf');
  const ultra = applyQualityPreset(base, 'extreme_quality');
  assert.ok(perf.viewDistance <= 36, `Expected extreme_perf viewDistance <= 36m, got ${perf.viewDistance}`);
  assert.ok(ultra.viewDistance >= 600, `Expected extreme_quality viewDistance >= 600m, got ${ultra.viewDistance}`);
  assert.ok(perf.debrisCap >= 128, `Expected generous debrisCap floor >= 128 even at extreme_perf, got ${perf.debrisCap}`);

  // Governor dynamically scales viewDistance continuously up to 480m and never starves debris below 128
  const lowEff = applyDynamicLevelsToSettings(base, { lighting: 0.1, geometry: 0.0, audio: 0.5, particles: 0.0, resolution: 0.2 });
  const highEff = applyDynamicLevelsToSettings(base, { lighting: 0.9, geometry: 1.0, audio: 0.9, particles: 0.9, resolution: 0.9 });
  assert.ok(lowEff.viewDistance <= 28, `Expected 0% geometry governor viewDistance <= 28m, got ${lowEff.viewDistance}`);
  assert.ok(highEff.viewDistance >= 460, `Expected 100% geometry governor viewDistance >= 460m, got ${highEff.viewDistance}`);
  assert.ok(lowEff.debrisCap >= 128, `Expected 0% particle governor debrisCap >= 128, got ${lowEff.debrisCap}`);

  // Rust WASM 3-tier far-horizon block mesher (Mid-High tier 0, Far tier 1, 64m Ultra-Far tier 2)
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;
  wasm.init_world(1042);

  const midVerts = wasm.mesh_far_block_lod(0, 0, 0);
  const farVerts = wasm.mesh_far_block_lod(0, 0, 1);
  const ultraFarVerts = wasm.mesh_far_block_lod(2, 2, 2);
  assert.ok(midVerts > farVerts && farVerts > 0, `Expected Mid-High tier 0 (${midVerts}) > Far tier 1 (${farVerts}) > 0`);
  assert.ok(ultraFarVerts > 0 && ultraFarVerts < 12000, `Expected 64m Ultra-Far super-block verts in (0..12000), got ${ultraFarVerts}`);
});

test('gameplay boulders are never culled or overwritten when quality lowers debris cap', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);
  const beacon = new Float32Array(wasm.memory.buffer, wasm.get_beacon_ptr(), 3).slice();

  // Lower debris cap aggressively & flood with decorative rubble
  wasm.set_debris_cap(16);
  wasm.detonate_at(beacon[0] - 4.0, beacon[1], beacon[2], 1.4);

  // Launch a gameplay boulder downward toward the street and flood more rubble immediately
  const startEdited = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10)[8];
  wasm.launch_boulder(beacon[0] - 6.0, 14.0, beacon[2] - 6.0, 0, -1, 0, 14.0);
  wasm.detonate_at(beacon[0] + 4.0, beacon[1], beacon[2], 1.2);
  const beforeLanding = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10)[8];

  // Step physics until the boulder lands and smashes a crater into the ground!
  for (let i = 0; i < 45; i++) {
    wasm.step_simulation(0.02, 0, 0, 0, 0, 0);
  }
  const afterLanding = new Float32Array(wasm.memory.buffer, wasm.get_player_ptr(), 10)[8];
  assert.ok(
    afterLanding > beforeLanding + 100 && afterLanding > startEdited,
    `Expected protected boulder to survive low debrisCap & carve crater on impact (${beforeLanding} -> ${afterLanding})`,
  );
});

test('3D Octree cubic brick mesher skips empty sky bricks and lowers ground LOD with altitude', async () => {
  const wasmPath = path.resolve(process.cwd(), 'public/strata_engine.wasm');
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const wasm = instance.exports as unknown as StrataWasmExports;

  wasm.init_world(1042);
  const ocx = wasm.get_origin_cx();
  const ocz = wasm.get_origin_cz();

  // Street-level 3D octree brick (cy = 2 -> 6.4..9.6m) has rich geometry, while high empty sky brick (cy = 8) skips cleanly (0 verts)
  const streetVerts0 = wasm.mesh_brick_hybrid(ocx + 4, 2, ocz + 4, 0, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  const streetVerts2 = wasm.mesh_brick_hybrid(ocx + 4, 2, ocz + 4, 2, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  const buriedVerts = wasm.mesh_brick_hybrid(ocx + 4, 0, ocz + 4, 0, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
  assert.ok(streetVerts0 > 200, `Expected street-level 3D brick > 200 verts, got ${streetVerts0}`);
  assert.ok(streetVerts2 < streetVerts0 && streetVerts2 > 0, `Expected 40cm brick LOD 2 (${streetVerts2}) < LOD 0 (${streetVerts0})`);
  assert.equal(buriedVerts, 0, `Expected completely buried underground brick cy=0 to fast-skip with 0 verts, got ${buriedVerts}`);

  // Verify true 3D distance LOD: flying 75m high drops ground brick (cy=2) to coarse LOD >= 4!
  const groundDistAtGround = Math.hypot(0, 9.5 - 8.0, 0);
  const groundDistHighAltitude = Math.hypot(0, 82.0 - 8.0, 0);
  assert.equal(computeChunkLodForDistance(groundDistAtGround, 0.85, 0, 5, 'balanced'), 0);
  assert.ok(
    computeChunkLodForDistance(groundDistHighAltitude, 0.85, 0, 5, 'balanced') >= 4,
    'Expected ground brick to drop to coarse LOD (>= 4) when camera flies 74m above it',
  );

  // Sweep all 9 vertical layers across all 6 LOD tiers (0..5) to guarantee zero Surface Nets halo panics
  for (let lod = 0; lod <= 5; lod++) {
    for (let cy = 0; cy < 9; cy++) {
      wasm.mesh_brick_hybrid(ocx + 3, cy, ocz + 3, lod, 1.0, 0.5, 0.7, 0.5, 0, 24.0);
    }
  }
});
