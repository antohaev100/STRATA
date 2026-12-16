// Ray-Traced Web Audio Acoustic Synthesizer
// Driven in real time by Rust 3D DDA acoustic ray tracing metrics (wall occlusion LPF, 6 stereo early reflection taps, dynamic RT60 reverb)

import { ProceduralMusicEngine, type MusicEnvironmentInput, type MusicEventType } from './proceduralMusic';
import type { EngineSettings } from './settings';

export interface AcousticMetricsSnapshot {
  directGain: number;
  directLpfHz: number;
  directPan: number;
  rt60: number;
  reverbWet: number;
  enclosure: number;
  avgAbsorption: number;
  meanFreePath: number;
  tracedRays: number;
}

interface EarlyTapNode {
  delay: DelayNode;
  filter: BiquadFilterNode;
  panner: StereoPannerNode;
  gain: GainNode;
}

export class RayTracedAudioEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private analyser: AnalyserNode | null = null;
  private analyserBuf = new Float32Array(256);
  private sfxGain: GainNode | null = null;
  private busInput: GainNode | null = null;
  private directLpf: BiquadFilterNode | null = null;
  private directPanner: StereoPannerNode | null = null;
  private directGainNode: GainNode | null = null;

  private earlyTaps: EarlyTapNode[] = [];
  private convolver: ConvolverNode | null = null;
  private reverbGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;

  private lastIrRt60 = -1;
  private lastBeaconPingTime = 0;
  private isPlaying = false;

  public readonly music = new ProceduralMusicEngine();

  public metrics: AcousticMetricsSnapshot = {
    directGain: 0.7,
    directLpfHz: 16000,
    directPan: 0,
    rt60: 0.45,
    reverbWet: 0.18,
    enclosure: 0.25,
    avgAbsorption: 0.4,
    meanFreePath: 14,
    tracedRays: 64,
  };

  public unlock(settings: EngineSettings): void {
    if (this.ctx) {
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume();
      }
      this.applySettings(settings);
      return;
    }

    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ctx = new AudioCtx();
    this.ctx = ctx;

    const master = ctx.createGain();
    master.gain.value = settings.muted ? 0 : settings.masterVolume;
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    master.connect(analyser);
    analyser.connect(ctx.destination);
    this.masterGain = master;
    this.analyser = analyser;

    const sfx = ctx.createGain();
    sfx.gain.value = settings.sfxVolume;
    sfx.connect(master);
    this.sfxGain = sfx;

    const bus = ctx.createGain();
    this.busInput = bus;

    // Direct path (modulated by ray-traced wall occlusion)
    const lpf = ctx.createBiquadFilter();
    lpf.type = 'lowpass';
    lpf.frequency.value = 16000;
    const pan = ctx.createStereoPanner();
    const dGain = ctx.createGain();
    dGain.gain.value = 0.85;
    bus.connect(lpf);
    lpf.connect(pan);
    pan.connect(dGain);
    dGain.connect(sfx);
    this.directLpf = lpf;
    this.directPanner = pan;
    this.directGainNode = dGain;

    // 6 Early reflection stereo bounce taps driven by Rust DDA ray-traced paths
    this.earlyTaps = [];
    for (let i = 0; i < 6; i++) {
      const delay = ctx.createDelay(0.4);
      delay.delayTime.value = 0.02 + i * 0.018;
      const filter = ctx.createBiquadFilter();
      filter.type = 'lowpass';
      filter.frequency.value = 6500 - i * 700;
      const panner = ctx.createStereoPanner();
      const gain = ctx.createGain();
      gain.gain.value = 0.06;

      bus.connect(delay);
      delay.connect(filter);
      filter.connect(panner);
      panner.connect(gain);
      gain.connect(sfx);
      this.earlyTaps.push({ delay, filter, panner, gain });
    }

    // Dynamic procedural late reverb ConvolverNode
    const conv = ctx.createConvolver();
    const revGain = ctx.createGain();
    revGain.gain.value = 0.22;
    bus.connect(conv);
    conv.connect(revGain);
    revGain.connect(sfx);
    this.convolver = conv;
    this.reverbGain = revGain;

    // Attach procedural adaptive music engine (routed to master + ray-traced acoustics convolver)
    this.music.attach(ctx, master, conv);
    this.music.setPlaybackState(this.isPlaying, settings.musicEnabled, settings.musicVolume, settings.muted);

    // Pre-generate 1s white noise buffer for procedural impact/explosion bursts
    const len = ctx.sampleRate;
    const nb = ctx.createBuffer(1, len, ctx.sampleRate);
    const ch = nb.getChannelData(0);
    for (let i = 0; i < len; i++) {
      ch[i] = Math.random() * 2 - 1;
    }
    this.noiseBuffer = nb;

    this.rebuildImpulseResponse(0.55);
  }

  private rebuildImpulseResponse(rt60: number): void {
    if (!this.ctx || !this.convolver) return;
    const clamped = Math.max(0.15, Math.min(2.8, rt60));
    if (Math.abs(clamped - this.lastIrRt60) < 0.18) return;
    this.lastIrRt60 = clamped;

    const sr = this.ctx.sampleRate;
    const length = Math.max(Math.floor(sr * 0.2), Math.floor(sr * clamped));
    const buf = this.ctx.createBuffer(2, length, sr);
    const decayRate = 6.9077 / clamped; // -60dB at rt60

    for (let c = 0; c < 2; c++) {
      const data = buf.getChannelData(c);
      let lp = 0;
      for (let i = 0; i < length; i++) {
        const t = i / sr;
        const env = Math.exp(-decayRate * t);
        const raw = (Math.random() * 2 - 1) * env;
        // Progressive high-frequency air absorption over reverb tail
        const alpha = 0.35 + 0.55 * Math.exp(-t * 2.2);
        lp = lp + alpha * (raw - lp);
        data[i] = lp * 0.5;
      }
    }
    this.convolver.buffer = buf;
  }

  public setPlaying(playing: boolean, settings: EngineSettings): void {
    this.isPlaying = playing;
    this.music.setPlaybackState(playing, settings.musicEnabled, settings.musicVolume, settings.muted);
  }

  public updateMusicEnvironment(env: MusicEnvironmentInput): void {
    this.music.updateEnvironment(env);
  }

  public notifyMusicEvent(type: MusicEventType, intensity = 1.0): void {
    this.music.notifyEvent(type, intensity);
  }

  public applySettings(settings: EngineSettings): void {
    this.music.setPlaybackState(
      this.isPlaying,
      settings.musicEnabled,
      settings.musicVolume,
      settings.muted,
    );
    if (!this.ctx || !this.masterGain) return;
    const now = this.ctx.currentTime;
    const vol = settings.muted ? 0 : settings.masterVolume;
    this.masterGain.gain.setTargetAtTime(vol, now, 0.03);
    if (this.sfxGain) {
      const sfxVol = settings.audioPreset === 'off' ? settings.sfxVolume * 0.6 : settings.sfxVolume;
      this.sfxGain.gain.setTargetAtTime(sfxVol, now, 0.03);
    }
  }

  public applyRayTracedMetrics(raw: Float32Array, settings: EngineSettings): void {
    if (raw.length < 28) return;
    this.metrics = {
      directGain: raw[0],
      directLpfHz: raw[1],
      directPan: raw[2],
      rt60: raw[3],
      reverbWet: raw[4],
      enclosure: raw[5],
      avgAbsorption: raw[6],
      meanFreePath: raw[7],
      tracedRays: Math.round(raw[27]),
    };

    if (!this.ctx || !this.directLpf || !this.directPanner || !this.directGainNode || !this.reverbGain) {
      return;
    }
    const now = this.ctx.currentTime;
    const rtEnabled = settings.audioPreset !== 'off';

    // Update early reflection taps (count dynamically scaled by settings.audioEarlyTaps 0..6)
    const activeTaps = rtEnabled && settings.earlyReflections ? Math.max(0, Math.min(6, settings.audioEarlyTaps)) : 0;
    for (let i = 0; i < 6; i++) {
      const tap = this.earlyTaps[i];
      const delayS = raw[8 + i * 3];
      const gain = i < activeTaps ? raw[8 + i * 3 + 1] : 0;
      const pan = raw[8 + i * 3 + 2];
      tap.delay.delayTime.setTargetAtTime(Math.max(0.008, Math.min(0.35, delayS)), now, 0.05);
      tap.gain.gain.setTargetAtTime(gain * 0.55, now, 0.05);
      tap.panner.pan.setTargetAtTime(pan, now, 0.05);
    }

    // Update late reverb wet mix and regenerate IR if room acoustics shifted significantly
    const wet = rtEnabled && settings.dynamicReverb ? raw[4] : 0.02;
    this.reverbGain.gain.setTargetAtTime(wet, now, 0.08);
    if (rtEnabled && settings.dynamicReverb) {
      this.rebuildImpulseResponse(raw[3]);
    }
  }

  public maybePulseBeacon(timeSec: number, settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || settings.muted || settings.audioPreset === 'off') return;
    if (timeSec - this.lastBeaconPingTime < 3.4) return;
    this.lastBeaconPingTime = timeSec;
    this.playBeaconChime(settings, false);
  }

  public getOutputTelemetry(): { contextState: string; rmsLevel: number } {
    if (!this.ctx || !this.analyser) {
      return { contextState: 'uninitialized', rmsLevel: 0 };
    }
    this.analyser.getFloatTimeDomainData(this.analyserBuf);
    let sumSq = 0;
    for (let i = 0; i < this.analyserBuf.length; i++) {
      const v = this.analyserBuf[i];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / this.analyserBuf.length);
    return {
      contextState: this.ctx.state,
      rmsLevel: Number(Math.min(1, rms * 6.0).toFixed(3)),
    };
  }

  public playBeaconChime(settings: EngineSettings, boosted = true): void {
    if (!this.ctx || !this.sfxGain || settings.muted || settings.audioPreset === 'off') return;
    const ctx = this.ctx;
    const now = ctx.currentTime;

    // Route beacon through live ray-traced direct wall occlusion + reflections!
    const osc = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    const env = ctx.createGain();
    const lpf = ctx.createBiquadFilter();
    const pan = ctx.createStereoPanner();

    osc.type = 'triangle';
    osc2.type = 'sine';
    const baseFreq = boosted ? 523.25 : 440.0;
    osc.frequency.setValueAtTime(baseFreq, now);
    osc2.frequency.setValueAtTime(baseFreq * 1.498, now);

    lpf.type = 'lowpass';
    lpf.frequency.setValueAtTime(this.metrics.directLpfHz, now);
    pan.pan.setValueAtTime(this.metrics.directPan, now);

    const amp = (boosted ? 0.24 : 0.14) * Math.max(0.18, this.metrics.directGain);
    env.gain.setValueAtTime(0.0001, now);
    env.gain.exponentialRampToValueAtTime(amp, now + 0.015);
    env.gain.exponentialRampToValueAtTime(0.0001, now + 0.65);

    osc.connect(env);
    osc2.connect(env);
    env.connect(lpf);
    lpf.connect(pan);
    pan.connect(this.sfxGain);

    // Also feed wet reflections & reverb bus
    if (this.busInput) {
      const wetSend = ctx.createGain();
      wetSend.gain.value = boosted ? 0.55 : 0.35;
      env.connect(wetSend);
      wetSend.connect(this.busInput);
    }

    osc.start(now);
    osc2.start(now);
    osc.stop(now + 0.68);
    osc2.stop(now + 0.68);
  }

  public playChisel(matId: number, settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || !this.noiseBuffer || settings.muted) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;

    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;

    const filter = ctx.createBiquadFilter();
    filter.type = 'bandpass';
    const isSoft = matId === 1 || matId === 2 || matId === 8 || matId === 9;
    filter.frequency.value = (isSoft ? 620 : 1950) * (0.9 + Math.random() * 0.22);
    filter.Q.value = isSoft ? 1.1 : 2.6;

    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.28, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);

    src.connect(filter);
    filter.connect(gain);
    gain.connect(this.busInput);
    src.start(now);
    src.stop(now + 0.1);
  }

  public playPlace(settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || settings.muted) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(210 + Math.random() * 30, now);
    osc.frequency.exponentialRampToValueAtTime(115, now + 0.075);
    gain.gain.setValueAtTime(0.22, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.085);
    osc.connect(gain);
    gain.connect(this.busInput);
    osc.start(now);
    osc.stop(now + 0.09);
  }

  public playExplosion(intensity: number, settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || !this.noiseBuffer || settings.muted) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;

    // Sub-bass shockwave thump
    const sub = ctx.createOscillator();
    const subGain = ctx.createGain();
    sub.type = 'sine';
    sub.frequency.setValueAtTime(115, now);
    sub.frequency.exponentialRampToValueAtTime(32, now + 0.36);
    subGain.gain.setValueAtTime(0.55 * intensity, now);
    subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.42);
    sub.connect(subGain);
    subGain.connect(this.busInput);
    sub.start(now);
    sub.stop(now + 0.44);

    // Filtered debris blast roar routed through ray-traced echoes!
    const noise = ctx.createBufferSource();
    noise.buffer = this.noiseBuffer;
    const lpf = ctx.createBiquadFilter();
    lpf.type = 'lowpass';
    lpf.frequency.setValueAtTime(1600, now);
    lpf.frequency.exponentialRampToValueAtTime(240, now + 0.48);

    const nGain = ctx.createGain();
    nGain.gain.setValueAtTime(0.42 * intensity, now);
    nGain.gain.exponentialRampToValueAtTime(0.001, now + 0.52);

    noise.connect(lpf);
    lpf.connect(nGain);
    nGain.connect(this.busInput);
    noise.start(now);
    noise.stop(now + 0.55);
  }

  public playDebrisImpact(energy: number, settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || !this.noiseBuffer || settings.muted) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const bp = ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 950 + Math.random() * 1400;
    bp.Q.value = 3.2;
    const g = ctx.createGain();
    g.gain.setValueAtTime(Math.min(0.16, energy * 0.18), now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.055);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.busInput);
    src.start(now);
    src.stop(now + 0.06);
  }

  public playFootstep(settings: EngineSettings): void {
    if (!this.ctx || !this.busInput || !this.noiseBuffer || settings.muted) return;
    const ctx = this.ctx;
    const now = ctx.currentTime;
    const src = ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    const lp = ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.value = 360 + Math.random() * 140;
    const g = ctx.createGain();
    g.gain.setValueAtTime(0.075, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
    src.connect(lp);
    lp.connect(g);
    g.connect(this.busInput);
    src.start(now);
    src.stop(now + 0.065);
  }

  public dispose(): void {
    this.music.dispose();
    void this.ctx?.close();
    this.ctx = null;
  }
}
