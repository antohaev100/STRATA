// Procedural Adaptive Music Engine (Pure Web Audio Synthesis — Zero Audio Files)
// Continuously adapts musical mode, timbre, harmony, and tempo to both:
//   1. Environment (enclosure/RT60, altitude/flight, river proximity, sun elevation)
//   2. Gameplay Events (explosions/destruction tension, building, chiseling, boulders, pings)

export type MusicEventType =
  | 'explosion'
  | 'chisel'
  | 'build'
  | 'boulder'
  | 'ping'
  | 'impact';

export interface MusicEnvironmentInput {
  enclosure: number; // 0..1 from Rust ray-traced acoustics
  rt60: number;
  altitude: number; // world Y
  nearWater: boolean;
  sunElevation: number; // degrees
  flyMode: boolean;
  speed: number;
  activeDebris: number;
}

export interface MusicStatusSnapshot {
  active: boolean;
  theme: string;
  scale: string;
  bpm: number;
  tension: number; // 0..1
  lastEvent: string;
}

interface ScaleTheme {
  theme: string;
  scaleName: string;
  rootMidi: number;
  intervals: readonly number[];
  baseBpm: number;
  padCutoff: number;
  leadWave: OscillatorType;
}

const THEMES: Record<'valley' | 'courtyard' | 'vault' | 'river' | 'sky' | 'dusk', ScaleTheme> = {
  valley: {
    theme: 'Valley Breeze',
    scaleName: 'C Lydian',
    rootMidi: 48, // C3
    intervals: [0, 2, 4, 6, 7, 9, 11],
    baseBpm: 84,
    padCutoff: 1100,
    leadWave: 'triangle',
  },
  courtyard: {
    theme: 'Courtyard Sun',
    scaleName: 'G Major',
    rootMidi: 43, // G2
    intervals: [0, 2, 4, 7, 9, 11],
    baseBpm: 88,
    padCutoff: 1000,
    leadWave: 'triangle',
  },
  vault: {
    theme: 'Vault Echoes',
    scaleName: 'D Aeolian',
    rootMidi: 50, // D3
    intervals: [0, 2, 3, 5, 7, 8, 10],
    baseBpm: 72,
    padCutoff: 640,
    leadWave: 'sine',
  },
  river: {
    theme: 'River Glass',
    scaleName: 'G Pentatonic',
    rootMidi: 43, // G2
    intervals: [0, 2, 4, 7, 9],
    baseBpm: 92,
    padCutoff: 1350,
    leadWave: 'sine',
  },
  sky: {
    theme: 'Skyward Drift',
    scaleName: 'F Lydian',
    rootMidi: 53, // F3
    intervals: [0, 2, 4, 6, 7, 9, 11],
    baseBpm: 80,
    padCutoff: 1500,
    leadWave: 'sine',
  },
  dusk: {
    theme: 'Amber Dusk',
    scaleName: 'D Dorian',
    rootMidi: 50, // D3
    intervals: [0, 2, 3, 5, 7, 9, 10],
    baseBpm: 74,
    padCutoff: 780,
    leadWave: 'triangle',
  },
};

const CHORD_PROGRESSIONS: readonly (readonly number[])[] = [
  [0, 2, 4], // I
  [4, 6, 1], // V
  [5, 0, 2], // vi
  [3, 5, 0], // IV
];

function midiToHz(midi: number): number {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

export class ProceduralMusicEngine {
  private ctx: AudioContext | null = null;
  private musicGain: GainNode | null = null;
  private reverbSendGain: GainNode | null = null;

  private enabled = true;
  private volume = 0.52;
  private muted = false;
  private playing = false;

  private timerId: number | null = null;
  private nextStepTime = 0;
  private stepIndex = 0;
  private chordIndex = 0;
  private motifSeed = 17;

  private currentTheme: ScaleTheme = THEMES.valley;
  private env: MusicEnvironmentInput = {
    enclosure: 0.22,
    rt60: 0.45,
    altitude: 16,
    nearWater: false,
    sunElevation: 38,
    flyMode: false,
    speed: 0,
    activeDebris: 0,
  };

  private tension = 0.0;
  private lastEventLabel = 'Ambient Exploration';
  private lastImpactAccentAt = 0;
  private lastUpdateAt = 0;

  public status: MusicStatusSnapshot = {
    active: false,
    theme: 'Valley Breeze',
    scale: 'C Lydian',
    bpm: 84,
    tension: 0,
    lastEvent: 'Ambient Exploration',
  };

  public attach(ctx: AudioContext, masterBus: AudioNode, acousticReverbBus: AudioNode): void {
    if (this.ctx === ctx) return;
    this.ctx = ctx;

    const gain = ctx.createGain();
    gain.gain.value = this.effectiveGain();
    gain.connect(masterBus);
    this.musicGain = gain;

    const revSend = ctx.createGain();
    revSend.gain.value = 0.28;
    gain.connect(revSend);
    revSend.connect(acousticReverbBus);
    this.reverbSendGain = revSend;

    this.nextStepTime = ctx.currentTime + 0.15;
    this.lastUpdateAt = performance.now();
    this.startScheduler();
  }

  public setPlaybackState(playing: boolean, enabled: boolean, volume: number, muted: boolean): void {
    this.playing = playing;
    this.enabled = enabled;
    this.volume = Math.max(0, Math.min(1, volume));
    this.muted = muted;

    if (this.ctx && this.musicGain) {
      this.musicGain.gain.setTargetAtTime(this.effectiveGain(), this.ctx.currentTime, 0.12);
    }
    this.syncStatus();
  }

  public updateEnvironment(env: MusicEnvironmentInput): void {
    const now = performance.now();
    const dt = Math.min(1.0, Math.max(0.01, (now - this.lastUpdateAt) / 1000));
    this.lastUpdateAt = now;
    this.env = env;

    // Natural tension decay back toward calm exploration (slowed if debris is flying)
    const debrisFloor = Math.min(0.32, env.activeDebris / 180);
    if (this.tension > debrisFloor) {
      this.tension = Math.max(debrisFloor, this.tension - dt * 0.085);
    }
    if (this.tension < 0.04 && this.lastEventLabel !== 'Ambient Exploration') {
      this.lastEventLabel = 'Ambient Exploration';
    }

    // Select adaptive musical theme from live environment
    if (env.enclosure >= 0.56) {
      this.currentTheme = THEMES.vault;
    } else if (env.flyMode || env.altitude > 26) {
      this.currentTheme = THEMES.sky;
    } else if (env.nearWater) {
      this.currentTheme = THEMES.river;
    } else if (env.sunElevation < 25) {
      this.currentTheme = THEMES.dusk;
    } else if (env.enclosure >= 0.30) {
      this.currentTheme = THEMES.courtyard;
    } else {
      this.currentTheme = THEMES.valley;
    }

    // Modulate reverb send by real ray-traced enclosure
    if (this.ctx && this.reverbSendGain) {
      const wetSend = 0.16 + env.enclosure * 0.42;
      this.reverbSendGain.gain.setTargetAtTime(wetSend, this.ctx.currentTime, 0.2);
    }

    this.syncStatus();
  }

  public notifyEvent(type: MusicEventType, intensity = 1.0): void {
    const clamped = Math.max(0.1, Math.min(1.5, intensity));
    const nowMs = performance.now();

    if (type === 'explosion') {
      this.tension = Math.min(1.0, this.tension + 0.55 * clamped);
      this.lastEventLabel = 'Blast Surge';
      this.playEventStinger('explosion', clamped);
    } else if (type === 'boulder') {
      this.tension = Math.min(1.0, this.tension + 0.22 * clamped);
      this.lastEventLabel = 'Boulder Launch';
      this.playEventStinger('boulder', clamped);
    } else if (type === 'build') {
      this.tension = Math.max(0.0, this.tension - 0.06);
      this.lastEventLabel = 'Constructive Motif';
      this.playEventStinger('build', clamped);
    } else if (type === 'chisel') {
      this.tension = Math.min(1.0, this.tension + 0.04);
      this.lastEventLabel = 'Carving Pulse';
      this.playEventStinger('chisel', clamped);
    } else if (type === 'ping') {
      this.lastEventLabel = 'Harmonic Resonance';
      this.playEventStinger('ping', clamped);
    } else if (type === 'impact') {
      if (nowMs - this.lastImpactAccentAt > 280) {
        this.lastImpactAccentAt = nowMs;
        this.tension = Math.min(1.0, this.tension + 0.08 * clamped);
        this.playEventStinger('impact', clamped);
      }
    }
    this.syncStatus();
  }

  private effectiveGain(): number {
    if (!this.playing || !this.enabled || this.muted) return 0;
    return this.volume * 0.32;
  }

  private currentBpm(): number {
    const moveBoost = Math.min(10, this.env.speed * 0.9);
    const tensionBoost = this.tension * 32;
    return Math.round(this.currentTheme.baseBpm + moveBoost + tensionBoost);
  }

  private syncStatus(): void {
    this.status = {
      active: this.playing && this.enabled && !this.muted && this.ctx !== null,
      theme: this.currentTheme.theme,
      scale: this.currentTheme.scaleName,
      bpm: this.currentBpm(),
      tension: Number(this.tension.toFixed(2)),
      lastEvent: this.lastEventLabel,
    };
  }

  private scaleNoteHz(degree: number, octaveOffset = 0): number {
    const ivs = this.currentTheme.intervals;
    const len = ivs.length;
    const wrapped = ((degree % len) + len) % len;
    const octShift = Math.floor(degree / len) + octaveOffset;
    const midi = this.currentTheme.rootMidi + ivs[wrapped] + octShift * 12;
    return midiToHz(midi);
  }

  private nextRand(): number {
    this.motifSeed = (this.motifSeed * 1664525 + 1013904223) >>> 0;
    return (this.motifSeed & 0xffff) / 65535;
  }

  private startScheduler(): void {
    if (this.timerId !== null) return;
    this.timerId = window.setInterval(() => {
      if (!this.ctx || !this.musicGain) return;
      if (this.ctx.state !== 'running' || !this.playing || !this.enabled || this.muted) {
        this.nextStepTime = this.ctx.currentTime + 0.1;
        return;
      }

      const lookahead = 0.25;
      while (this.nextStepTime < this.ctx.currentTime + lookahead) {
        this.scheduleBeatStep(this.nextStepTime, this.stepIndex);
        const bpm = this.currentBpm();
        const eighthSec = 60 / bpm / 2;
        this.nextStepTime += eighthSec;
        this.stepIndex = (this.stepIndex + 1) % 32;
      }
    }, 100);
  }

  private scheduleBeatStep(time: number, step: number): void {
    if (!this.ctx || !this.musicGain) return;

    // Every 8 eighth-notes (1 bar), advance harmonic progression and swell warm pad chord
    if (step % 8 === 0) {
      this.chordIndex = (this.chordIndex + 1) % CHORD_PROGRESSIONS.length;
      const chord = CHORD_PROGRESSIONS[this.chordIndex];
      const barDur = (60 / this.currentBpm()) * 4;
      this.schedulePadChord(time, chord, barDur);
    }

    const chord = CHORD_PROGRESSIONS[this.chordIndex];

    // Driving rhythmic low pulse when tension or movement speed is elevated
    if (this.tension > 0.18 && step % 2 === 0) {
      const accent = step % 4 === 0 ? 1.0 : 0.55;
      const bassHz = this.scaleNoteHz(chord[0], -1);
      this.scheduleBassPulse(time, bassHz, 0.18 * this.tension * accent, 0.22);
    } else if (step % 8 === 0 || step % 8 === 4) {
      // Gentle exploration bass heartbeat
      const bassHz = this.scaleNoteHz(chord[0], -1);
      this.scheduleBassPulse(time, bassHz, 0.10, 0.42);
    }

    // Procedural melodic voice / arpeggio shaped by environment & tension
    const density = 0.34 + (this.env.nearWater ? 0.18 : 0) + (this.env.flyMode ? 0.12 : 0) + this.tension * 0.25;
    if (this.nextRand() < density) {
      const pick = Math.floor(this.nextRand() * 4);
      const degree = pick < 3 ? chord[pick] : chord[0] + Math.floor(this.nextRand() * 5);
      const oct = this.env.flyMode || this.env.altitude > 24 ? 2 : 1;
      const freq = this.scaleNoteHz(degree, oct);
      const dur = this.env.enclosure > 0.5 ? 0.85 : 0.48;
      this.schedulePluckNote(time, freq, 0.11 + this.tension * 0.05, dur);
    }

    // Ethereal high harmonic shimmer at high altitude or near river
    if ((this.env.altitude > 22 || this.env.nearWater) && step % 4 === 2 && this.nextRand() < 0.45) {
      const freq = this.scaleNoteHz(chord[2], 2);
      this.scheduleBellNote(time, freq, 0.06, 1.15);
    }
  }

  private schedulePadChord(time: number, chord: readonly number[], dur: number): void {
    if (!this.ctx || !this.musicGain) return;
    const ctx = this.ctx;
    const filter = ctx.createBiquadFilter();
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(
      this.currentTheme.padCutoff * (1.0 - this.tension * 0.25),
      time,
    );
    const padGain = ctx.createGain();
    const peak = 0.14;
    padGain.gain.setValueAtTime(0.0001, time);
    padGain.gain.linearRampToValueAtTime(peak, time + Math.min(0.8, dur * 0.32));
    padGain.gain.exponentialRampToValueAtTime(0.0001, time + dur + 0.35);

    filter.connect(padGain);
    padGain.connect(this.musicGain);

    for (let i = 0; i < chord.length; i++) {
      const osc = ctx.createOscillator();
      osc.type = this.tension > 0.45 ? 'sawtooth' : 'triangle';
      osc.frequency.setValueAtTime(this.scaleNoteHz(chord[i], i === 0 ? 0 : 1), time);
      osc.detune.setValueAtTime((i - 1) * 5.5, time);
      osc.connect(filter);
      osc.start(time);
      osc.stop(time + dur + 0.4);
    }
  }

  private schedulePluckNote(time: number, freq: number, amp: number, dur: number): void {
    if (!this.ctx || !this.musicGain) return;
    const ctx = this.ctx;
    const osc = ctx.createOscillator();
    const lpf = ctx.createBiquadFilter();
    const env = ctx.createGain();

    osc.type = this.currentTheme.leadWave;
    osc.frequency.setValueAtTime(freq, time);
    lpf.type = 'lowpass';
    lpf.frequency.setValueAtTime(freq * 4.0, time);
    lpf.frequency.exponentialRampToValueAtTime(Math.max(240, freq * 1.2), time + dur);

    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(amp, time + 0.015);
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    osc.connect(lpf);
    lpf.connect(env);
    env.connect(this.musicGain);
    osc.start(time);
    osc.stop(time + dur + 0.04);
  }

  private scheduleBellNote(time: number, freq: number, amp: number, dur: number): void {
    if (!this.ctx || !this.musicGain) return;
    const ctx = this.ctx;
    const osc = ctx.createOscillator();
    const env = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(freq, time);
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(amp, time + 0.02);
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur);
    osc.connect(env);
    env.connect(this.musicGain);
    osc.start(time);
    osc.stop(time + dur + 0.05);
  }

  private scheduleBassPulse(time: number, freq: number, amp: number, dur: number): void {
    if (!this.ctx || !this.musicGain) return;
    const ctx = this.ctx;
    const osc = ctx.createOscillator();
    const lpf = ctx.createBiquadFilter();
    const env = ctx.createGain();

    osc.type = this.tension > 0.35 ? 'sawtooth' : 'sine';
    osc.frequency.setValueAtTime(freq, time);
    lpf.type = 'lowpass';
    lpf.frequency.setValueAtTime(220 + this.tension * 340, time);

    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(amp, time + 0.02);
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    osc.connect(lpf);
    lpf.connect(env);
    env.connect(this.musicGain);
    osc.start(time);
    osc.stop(time + dur + 0.05);
  }

  private playEventStinger(type: MusicEventType, intensity: number): void {
    if (!this.ctx || !this.musicGain || this.ctx.state !== 'running') return;
    if (!this.playing || !this.enabled || this.muted) return;
    const now = this.ctx.currentTime;
    const chord = CHORD_PROGRESSIONS[this.chordIndex];

    if (type === 'explosion') {
      // Dramatic low harmonic brass/sub chord swell
      this.scheduleBassPulse(now, this.scaleNoteHz(chord[0], -1), 0.30 * intensity, 0.85);
      this.schedulePluckNote(now + 0.04, this.scaleNoteHz(chord[2], 0), 0.16 * intensity, 0.7);
    } else if (type === 'build') {
      // Uplifting two-note ascending fifth chime
      this.scheduleBellNote(now, this.scaleNoteHz(chord[0], 1), 0.11, 0.45);
      this.scheduleBellNote(now + 0.07, this.scaleNoteHz(chord[2], 1), 0.12, 0.65);
    } else if (type === 'chisel') {
      this.schedulePluckNote(now, this.scaleNoteHz(chord[1], 1), 0.07, 0.22);
    } else if (type === 'boulder') {
      this.scheduleBassPulse(now, this.scaleNoteHz(chord[0], -1), 0.22, 0.45);
    } else if (type === 'ping') {
      this.scheduleBellNote(now, this.scaleNoteHz(chord[0], 2), 0.14, 1.0);
      this.scheduleBellNote(now + 0.09, this.scaleNoteHz(chord[2], 2), 0.11, 1.2);
    } else if (type === 'impact') {
      this.scheduleBassPulse(now, this.scaleNoteHz(chord[1], -1), 0.09 * intensity, 0.2);
    }
  }

  public dispose(): void {
    if (this.timerId !== null) {
      window.clearInterval(this.timerId);
      this.timerId = null;
    }
    this.ctx = null;
    this.musicGain = null;
    this.reverbSendGain = null;
  }
}
