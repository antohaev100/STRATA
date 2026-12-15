import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  applyAudioPreset,
  applyQualityPreset,
  computeSunDirection,
  createDefaultSettings,
  estimateRayBudgetPerFrame,
  updateSettingField,
} from './settings';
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
  assert.ok(solidCount > 80_000, `Expected procedural voxel valley > 80k solid voxels, got ${solidCount}`);

  // Mesh central watchtower chunk (cx=4, cz=2 covers x=64..80, z=32..48)
  const verts = wasm.mesh_chunk(4, 2, 0.5, 0.7, 0.5, 1, 64.0);
  assert.ok(verts > 1000, `Expected > 1000 vertices in watchtower chunk, got ${verts}`);

  // Detonate on the watchtower wall and verify voxels break & physics debris spawn
  const destroyed = wasm.detonate_at(66.0, 18.0, 42.0, 3.2);
  assert.ok(destroyed > 15, `Expected detonation to destroy > 15 voxels, got ${destroyed}`);

  const activeDebris = wasm.step_simulation(0.016, 0, 0, 0, 0, 0);
  assert.ok(activeDebris > 5, `Expected active rigid-body physics debris > 5, got ${activeDebris}`);

  // Run 3D DDA ray-traced acoustics inside the stone watchtower vs open sky
  wasm.trace_audio_rays(66.5, 18.5, 46.5, 0.0, 66.5, 20.0, 46.5, 96, 4);
  const indoor = new Float32Array(wasm.memory.buffer, wasm.get_audio_metrics_ptr(), 28).slice();

  wasm.trace_audio_rays(48.5, 36.0, 20.0, 0.0, 66.5, 20.0, 46.5, 96, 4);
  const outdoor = new Float32Array(wasm.memory.buffer, wasm.get_audio_metrics_ptr(), 28).slice();

  assert.ok(indoor[5] > outdoor[5], `Expected indoor tower enclosure (${indoor[5]}) > open sky (${outdoor[5]})`);
  assert.ok(indoor[3] > outdoor[3], `Expected indoor RT60 (${indoor[3]}s) > open sky (${outdoor[3]}s)`);
});
