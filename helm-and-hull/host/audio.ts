// Procedural Web Audio synthesizer for Helm & Hull built on core/host/audio_context.
// Drains SoundEvents[64, ring] and modulates storm wind from Environment.storm/wind_speed.
// Silent no-op in headless Node/Bun/Dawn with idempotent dispose().

import { createCoreAudioContext } from "@hull-lang/engine/core/host/audio_context";
import type { HullProgram } from "../sim.hull?wasm";

export interface StormAudioHandle {
  readonly unlocked: boolean;
  readonly muted: boolean;
  unlock(): void;
  setMuted(muted: boolean): void;
  drain(prog: HullProgram): void;
  dispose(): void;
}

function playNoiseBurst(
  ac: AudioContext,
  dst: AudioNode,
  noiseBuf: AudioBuffer | null,
  filterType: BiquadFilterType,
  freqStart: number,
  freqEnd: number | null,
  q: number,
  gainStart: number,
  dur: number,
  offsetScale: number,
  offsetMod: number,
): void {
  if (!noiseBuf) return;
  const now = ac.currentTime;
  const src = ac.createBufferSource();
  src.buffer = noiseBuf;
  const flt = ac.createBiquadFilter();
  flt.type = filterType;
  flt.frequency.setValueAtTime(freqStart, now);
  if (freqEnd !== null) flt.frequency.exponentialRampToValueAtTime(freqEnd, now + dur);
  flt.Q.value = q;
  const g = ac.createGain();
  g.gain.setValueAtTime(gainStart, now);
  g.gain.exponentialRampToValueAtTime(0.001, now + dur);
  src.connect(flt);
  flt.connect(g);
  g.connect(dst);
  src.start(now, (now * offsetScale) % offsetMod, dur + 0.02);
}

function playCannon(ac: AudioContext, dst: AudioNode, noiseBuf: AudioBuffer | null, gainVal: number, pitch: number): void {
  const now = ac.currentTime;
  const osc = ac.createOscillator();
  osc.type = "triangle";
  osc.frequency.setValueAtTime(118 * pitch, now);
  osc.frequency.exponentialRampToValueAtTime(30, now + 0.32);
  const og = ac.createGain();
  og.gain.setValueAtTime(0.55 * gainVal, now);
  og.gain.exponentialRampToValueAtTime(0.001, now + 0.36);
  osc.connect(og);
  og.connect(dst);
  osc.start(now);
  osc.stop(now + 0.38);
  playNoiseBurst(ac, dst, noiseBuf, "lowpass", 1400 * pitch, 140, 1, 0.65 * gainVal, 0.6, 0.37, 1.0);
}

export function createStormAudio(): StormAudioHandle {
  const core = createCoreAudioContext({ masterGain: 0.42, noiseSeconds: 2, noiseSeed: 0x51a7c3d1 });
  let windSrc: AudioBufferSourceNode | null = null;
  let windFilter: BiquadFilterNode | null = null;
  let windGain: GainNode | null = null;
  let lastTick = -1;
  let lastBurstTime = 0;

  const ensureWindBed = (): void => {
    if (core.isDisposed || windGain !== null) return;
    const ac = core.getContext();
    const master = core.getMasterGain();
    const noiseBuf = core.getNoiseBuffer();
    if (!ac || !master || !noiseBuf) return;
    try {
      const src = ac.createBufferSource();
      src.buffer = noiseBuf;
      src.loop = true;
      const filter = ac.createBiquadFilter();
      filter.type = "bandpass";
      filter.frequency.value = 260;
      filter.Q.value = 1.4;
      const gain = ac.createGain();
      gain.gain.value = 0.05;
      src.connect(filter);
      filter.connect(gain);
      gain.connect(master);
      src.start();
      windSrc = src;
      windFilter = filter;
      windGain = gain;
    } catch {
      windSrc = null;
      windFilter = null;
      windGain = null;
    }
  };

  const unlock = (): void => {
    if (core.isDisposed) return;
    core.unlock();
    ensureWindBed();
  };

  const drain = (prog: HullProgram): void => {
    if (core.isDisposed || core.isMuted || !core.unlocked) return;
    const ac = core.getContext();
    const master = core.getMasterGain();
    if (!ac || !master) return;
    ensureWindBed();

    const { Clock, Environment, Camera, SoundEvents } = prog.tables;
    const tick = (Clock.tick[0] ?? 0) >>> 0;
    if (tick === lastTick) return;
    lastTick = tick;

    const storm = Environment.storm[0] ?? 0.85;
    const windSpd = Environment.wind_speed[0] ?? 14;
    if (windGain && windFilter) {
      windGain.gain.setTargetAtTime(0.03 + Math.min(storm, 1.4) * 0.055, ac.currentTime, 0.15);
      windFilter.frequency.setTargetAtTime(180 + windSpd * 14, ac.currentTime, 0.15);
    }

    const count = Math.min(SoundEvents.len, 64);
    if (count === 0) return;

    const noiseBuf = core.getNoiseBuffer();
    const camX = Camera.pos_x[0] ?? 0;
    const camZ = Camera.pos_z[0] ?? 0;
    const now = ac.currentTime;
    let played = 0;

    for (let i = 0; i < count && played < 5; i++) {
      const id = SoundEvents.sfx_id[i] ?? 0;
      const sx = SoundEvents.x[i] ?? 0;
      const sz = SoundEvents.z[i] ?? 0;
      const dist = Math.hypot(sx - camX, sz - camZ);
      const atten = Math.max(0.06, Math.min(1, 1 / (1 + dist * 0.015)));
      const gainVal = Math.max(0.05, Math.min(1, (SoundEvents.gain[i] ?? 0.7) * atten));
      const pitch = Math.max(0.65, Math.min(1.45, SoundEvents.pitch[i] ?? 1));

      if (now - lastBurstTime < 0.014 && played >= 2) continue;

      if (id === 1) playCannon(ac, master, noiseBuf, gainVal, pitch);
      else if (id === 2) playNoiseBurst(ac, master, noiseBuf, "bandpass", 420 * pitch, 180, 1.1, 0.32 * gainVal, 0.34, 0.23, 1.1);
      else if (id === 3) playNoiseBurst(ac, master, noiseBuf, "bandpass", 980 * pitch, null, 2.8, 0.45 * gainVal, 0.16, 0.61, 1.2);
      else if (id === 4) playNoiseBurst(ac, master, noiseBuf, "bandpass", 520 * pitch, null, 1.8, 0.65 * gainVal, 0.38, 0.61, 1.2);
      else if (id === 5) playNoiseBurst(ac, master, noiseBuf, "bandpass", 880 * pitch, 180, 1.1, 0.32 * gainVal, 0.45, 0.23, 1.1);
      else continue;

      played += 1;
      lastBurstTime = now;
    }
  };

  const dispose = (): void => {
    if (core.isDisposed) return;
    if (windSrc) {
      try {
        windSrc.stop();
        windSrc.disconnect();
      } catch {
        // Ignore already-stopped source
      }
      windSrc = null;
    }
    windFilter?.disconnect();
    windGain?.disconnect();
    windFilter = null;
    windGain = null;
    core.dispose();
  };

  return {
    get unlocked() {
      return core.unlocked;
    },
    get muted() {
      return core.isMuted;
    },
    unlock,
    setMuted: (muted: boolean) => core.setMuted(muted),
    drain,
    dispose,
  };
}
