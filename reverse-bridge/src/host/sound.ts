import { createCoreAudioContext } from "@hull-lang/engine/core/host/audio_context";
import type { HullTables } from "../sim/step.hull?wasm";

export function createSound() {
  const audio = createCoreAudioContext({ masterGain: 0.36 });
  audio.setMuted(true);

  function tone(hz: number, end: number, duration: number, volume: number, delay = 0) {
    const ctx = audio.getContext(), master = audio.getMasterGain();
    if (audio.isMuted || !ctx || !master) return;
    const voice = ctx.createOscillator(), env = ctx.createGain();
    const at = ctx.currentTime + delay;
    voice.type = "triangle";
    voice.frequency.setValueAtTime(hz, at);
    voice.frequency.exponentialRampToValueAtTime(end, at + duration);
    env.gain.setValueAtTime(0, at);
    env.gain.linearRampToValueAtTime(volume, at + 0.005);
    env.gain.exponentialRampToValueAtTime(0.0001, at + duration);
    voice.connect(env).connect(master);
    voice.start(at);
    voice.stop(at + duration);
  }

  let nextStrike = 0, nextSplash = 0;
  function hit(events: HullTables["VfxSpawns"], start = 0, rate = 1) {
    const ctx = audio.getContext(), master = audio.getMasterGain(), noise = audio.getNoiseBuffer();
    if (audio.isMuted || !ctx || !master || !noise || events.len <= start) return;
    const splash = events.vfx_id.subarray(start, events.len).includes(2);
    const wood = events.vfx_id[start] === 3, fast = rate >= 8;
    const at = ctx.currentTime, duration = splash ? (fast ? 0.42 : 1.12) : 0.16;
    if (at < (splash ? nextSplash : nextStrike)) return;
    if (splash) nextSplash = at + (fast ? 0.4 : 0.25);
    nextStrike = at + (fast ? 0.12 : 0.035);
    const voice = ctx.createBufferSource(), env = ctx.createGain(), filter = ctx.createBiquadFilter();
    voice.buffer = noise;
    filter.type = "bandpass";
    filter.frequency.setValueAtTime(splash ? 390 : wood ? 1150 : 2900, at);
    filter.frequency.exponentialRampToValueAtTime(splash ? 2480 : 550, at + duration * 0.7);
    env.gain.setValueAtTime(0, at);
    env.gain.linearRampToValueAtTime(splash ? (fast ? 0.79 : 1.2) : fast ? 0.32 : 0.45, at + (splash ? 0.105 : 0.006));
    env.gain.exponentialRampToValueAtTime(0.001, at + duration);
    voice.connect(filter).connect(env).connect(master);
    voice.start(at);
    voice.stop(at + duration);
    if (splash) tone(126, 32, fast ? 0.27 : 0.5, fast ? 0.42 : 0.75);
    else if (wood) tone(348, 71, 0.125, 0.32);
    else {
      tone(195 + 42 * (events.scale[start] ?? 1), 102, 0.19, 0.23);
      tone(1054, 854, 0.38, 0.072);
    }
  }

  return {
    hit,
    toggle() {
      audio.unlock();
      audio.setMuted(!audio.isMuted);
      tone(440, 720, 0.19, 0.25);
      return !audio.isMuted;
    },
    complete() {
      [330, 415.3, 493.9, 659.3].forEach((hz, i) => tone(hz, hz, 0.51, 0.24, i * 0.105));
    },
    dispose() { audio.dispose(); },
  };
}

export type Sound = ReturnType<typeof createSound>;
