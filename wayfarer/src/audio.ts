// Zero-asset procedural Web Audio flight soundscape.
// Lazy-initialized on the first user gesture: thruster/warp harmonic drone,
// atmospheric wind & hyperdrive rush, muffled hydrophone underwater ambience,
// and a wave-crossing splash.
import type { HullProgram } from "./sim/main.hull?wasm";

type SoundSource = Pick<HullProgram["tables"], "Bodies" | "Flight">;

export function soundDNA({ Bodies: b, Flight }: SoundSource) {
  const j = Flight.home[0] ?? 0;
  return {
    wind: b.wind_hz[j] ?? 0,
    q: b.wind_q[j] ?? 0,
    surf: b.surf_depth[j] ?? 0,
  };
}

export interface AudioState {
  speed: number;
  height: number;
  warp: number;
  supercruise: number;
  cruisePulse: number;
  scanPulse?: number;
  submerged: number;
  splash: number;
  mapOpen: boolean;
}

// The live context and offline movie renderer schedule the same nodes.
// Supply a repeatable noise source for the movie soundtracks.
export function createFlightSound(ctx: BaseAudioContext, random = Math.random) {
  const master = ctx.createGain();
  let flying = false;
  master.gain.value = 0;
  master.connect(ctx.destination);

  // Soft pink-ish noise buffer for atmospheric wind, underwater current & splash
  const len = ctx.sampleRate * 2;
  const noiseBuf = ctx.createBuffer(1, len, ctx.sampleRate);
  const data = noiseBuf.getChannelData(0);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let i = 0; i < len; i++) {
    const w = random() * 2 - 1;
    b0 = 0.997 * b0 + w * 0.029;
    b1 = 0.985 * b1 + w * 0.032;
    b2 = 0.950 * b2 + w * 0.048;
    data[i] = (b0 + b1 + b2 + w * 0.02) * 0.5;
  }
  const noise = ctx.createBufferSource();
  noise.buffer = noiseBuf;
  noise.loop = true;

  const windFilter = ctx.createBiquadFilter();
  windFilter.type = "lowpass";
  windFilter.frequency.value = 340;
  windFilter.Q.value = 1.1;

  const windGain = ctx.createGain();
  windGain.gain.value = 0.0;
  noise.connect(windFilter);
  windFilter.connect(windGain);
  windGain.connect(master);
  noise.start();

  // Subtle warm cockpit hull hum / underwater hydrophone drone
  const engineOsc = ctx.createOscillator();
  engineOsc.type = "triangle";
  engineOsc.frequency.value = 58;
  const engFilter = ctx.createBiquadFilter();
  engFilter.type = "lowpass";
  engFilter.frequency.value = 180;
  const engineGain = ctx.createGain();
  engineGain.gain.value = 0.0;
  engineOsc.connect(engFilter);
  engFilter.connect(engineGain);
  engineGain.connect(master);
  engineOsc.start();

  // Shimmering fifth-interval harmonic for hyperdrive slipstream
  const warpOsc = ctx.createOscillator();
  warpOsc.type = "sine";
  warpOsc.frequency.value = 110;
  const warpGain = ctx.createGain();
  warpGain.gain.value = 0.0;
  warpOsc.connect(warpGain);
  warpGain.connect(master);
  warpOsc.start();

  // A continuous phase avoids a click when crossing c in either direction.
  const bass = ctx.createOscillator();
  const bassGain = ctx.createGain();
  bass.frequency.value = 34;
  bassGain.gain.value = 0;
  bass.connect(bassGain);
  bassGain.connect(master);
  bass.start();

  // Resonant sensor sweep ping for C system scan.
  const scanOsc = ctx.createOscillator();
  const scanGain = ctx.createGain();
  scanOsc.type = "sine";
  scanOsc.frequency.value = 520;
  scanGain.gain.value = 0;
  scanOsc.connect(scanGain);
  scanGain.connect(master);
  scanOsc.start();

  function update(s: AudioState, now: number, dna: ReturnType<typeof soundDNA>, muted = false) {
    flying = !s.mapOpen;
    const silent = muted || !flying;
    master.gain.setTargetAtTime(silent ? 0 : 0.14, now, 0.08);
    const cruise = silent ? 0 : Math.max(0, Math.min(1, s.supercruise));
    const pulse = silent ? 0 : Math.max(0, Math.min(1, s.cruisePulse));
    const scan = silent ? 0 : Math.max(0, Math.min(1, s.scanPulse ?? 0));
    scanOsc.frequency.setTargetAtTime(340 + 460 * scan * scan, now, 0.03);
    scanGain.gain.setTargetAtTime(0.11 * scan * Math.min(1, (1 - scan) * 8 + 0.25), now, 0.03);
    bass.frequency.setTargetAtTime(34 + 14 * cruise + 27 * pulse, now, 0.035);
    bassGain.gain.setTargetAtTime(0.17 * cruise + 0.08 * pulse, now, 0.04);
    if (silent) return;

    const air = dna.wind > 0 ? Math.max(0, Math.min(1, 1 - s.height / 28)) : 0;
    const rush = Math.min(1, Math.abs(s.speed) * 0.12);
    const sub = Math.max(0, Math.min(1, s.submerged));
    const warp = Math.max(0, Math.min(1, s.warp));

    const cutoff = sub > 0.2
      ? 195 / (0.7 + 0.6 * dna.surf) + s.splash * 520
      : dna.wind + air * rush * 900 + warp * 1400 + s.splash * 700 + cruise * 1120 + pulse * 480;
    windFilter.frequency.setTargetAtTime(cutoff, now, 0.06);
    windFilter.Q.setTargetAtTime(dna.q, now, 0.1);
    const surf = dna.surf * Math.max(0, 1 - Math.abs(s.height) / 0.45);
    // A sterile ocean keeps only surface wind and the ship's own entry noise.
    const current = dna.surf > 0 ? sub * 0.18 : 0;
    const wLevel = current + surf * (0.06 + 0.08 * sub) + (1 - sub) * air * (0.04 + rush * 0.24)
      + warp * 0.34 + s.splash * 0.42 + cruise * 0.26 + pulse * 0.1;
    windGain.gain.setTargetAtTime(Math.min(0.6, wLevel), now, 0.06);

    const engFreq = sub > 0.5 ? 44 : 56 + rush * 38 + warp * 76;
    engineOsc.frequency.setTargetAtTime(engFreq, now, 0.08);
    engineGain.gain.setTargetAtTime(0.08 + rush * 0.12 + sub * 0.14 + warp * 0.18, now, 0.08);

    warpOsc.frequency.setTargetAtTime(110 + warp * 220 + sub * 32, now, 0.08);
    warpGain.gain.setTargetAtTime(warp * 0.24, now, 0.08);
  }

  function setMuted(muted: boolean) {
    master.gain.setTargetAtTime(muted || !flying ? 0 : 0.14, ctx.currentTime, 0.05);
  }

  return { update, setMuted };
}

export function createWayfarerAudio() {
  let ctx: AudioContext | undefined;
  let sound: ReturnType<typeof createFlightSound> | undefined;
  let source: SoundSource | undefined;
  let muted = false;
  let disposed = false;

  function unlock(signal: AbortSignal, tables: SoundSource) {
    if (disposed || signal.aborted || typeof window === "undefined") return;
    if (source !== tables) {
      source = tables;
      signal.addEventListener("abort", () => {
        if (source !== tables) return;
        source = undefined;
        sound?.setMuted(true);
      }, { once: true });
    }
    if (ctx) {
      if (ctx.state === "suspended") void ctx.resume().catch(() => undefined);
      return;
    }
    if (!window.AudioContext) return;
    try {
      ctx = new window.AudioContext();
      sound = createFlightSound(ctx);
      if (muted) sound.setMuted(true);
    } catch {
      if (ctx) void ctx.close();
      ctx = undefined;
      sound = undefined;
    }
  }

  function update(s: AudioState) {
    if (ctx?.state !== "running" || !source) return;
    sound?.update(s, ctx.currentTime, soundDNA(source), muted);
  }

  function setMuted(next: boolean) {
    muted = next;
    sound?.setMuted(next);
  }

  function dispose() {
    disposed = true;
    source = undefined;
    sound = undefined;
    if (ctx) {
      void ctx.close().catch(() => undefined);
      ctx = undefined;
    }
  }

  return { unlock, update, setMuted, dispose };
}
