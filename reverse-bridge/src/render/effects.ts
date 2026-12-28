import type { GpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import type { HullTables } from "../sim/step.hull?wasm";
import type { Place } from "./geometry";

type Fragment = {
  x: number; y: number; z: number; vx: number; vy: number; vz: number;
  age: number; spin: number; length: number; timber: number; splinter: boolean;
};

export function createEffects(pool: GpuParticlePool, place: Place) {
  const fragments: Fragment[] = [];
  const impact = new Float32Array(4);
  let seed = 44, bursts = 0;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  function emit(events: HullTables["VfxSpawns"], start = 0, rate = 1) {
    for (let e = start; e < events.len; e++) {
      const x = events.x[e] ?? 0, y = events.y[e] ?? 0, z = events.z[e] ?? 0;
      const splash = events.vfx_id[e] === 2, wood = events.vfx_id[e] === 3;
      const fast = rate >= 8;
      // A whole batch of physics ticks shares one display-frame allowance.
      // Reserve water impacts even after a cascade of snapping members.
      if (!splash && ++bursts > (fast ? 3 : 16)) continue;
      const speed = Math.min(17, Math.abs(events.vy[e] ?? 0));
      if (splash) impact.set([x, z, 0, Math.min(1, speed / 12)]);
      const n = splash ? (fast ? 72 : 188) : wood ? 0 : fast ? 8 : 18;
      for (let k = 0; k < n; k++) {
        const phi = random() * Math.PI * 2;
        const dx = Math.cos(phi), dz = Math.sin(phi);
        const r = 0.6 + random() * (splash ? 5 : 3.8);
        const h = splash ? speed * (0.15 + random() * 0.53) : 0.25 + random() * 6;
        const width = splash ? 1.36 : 0.07;
        pool.spawn({
          x: x + dx * width, y: y + 0.18, z: (k % 2 ? -z : z) + dz * width,
          radius: (splash ? 0.077 : 0.026) * (0.7 + random()),
          maxLife: (splash ? 1.3 : 0.69) * (0.6 + random() * 0.5),
          axisX: dx * r, axisY: h, axisZ: dz * r, length: 0.08 + random() * (splash ? 0.44 : 0.22),
          vx: dx * r, vy: h, vz: dz * r, drag: 0.46, gravity: 12,
          heat: splash ? 0 : 0.95, style: 1, shade: random() * 0.5, opacity: 1,
          radiusGrowth: splash ? 0.12 : -0.01, seed: random(),
        });
      }
      if (!splash) {
        const color = events.color_u32[e] ?? 0;
        const span = events.scale[e] ?? 1;
        const count = fast ? 3 : wood ? 10 : color ? 6 : 3;
        for (let j = 0; j < count && fragments.length < 256; j++) {
          const timber = wood || j >= 2 ? color : 0;
          fragments.push({
            x: timber && !wood ? x + (j - 3.5) * span / 4 : x,
            y, z: timber && !wood ? 0 : j % 2 ? z : -z, age: 0, timber, splinter: wood,
            vx: (events.vx[e] ?? 0) * 0.68 + 3 * random() - 1.5,
            vy: (events.vy[e] ?? 0) * 0.68 + 3 * random(), vz: 4 * random() - 2,
            spin: 14 * random() - 7, length: Math.min(1.5, span * 0.24) * (0.45 + random()),
          });
        }
      }
    }
  }
  return {
    emit, impact,
    clear() {
      impact.fill(0);
      pool.clear();
      fragments.length = 0;
      seed = 44;
      bursts = 0;
    },
    step(encoder: GPUCommandEncoder, dt: number, river: number) {
      bursts = 0;
      pool.step(encoder, dt, 0.4, 1);
      impact[2] = (impact[2] ?? 0) + dt;
      let alive = 0;
      for (const piece of fragments) {
        piece.age += dt;
        const t = piece.age;
        const y = piece.y + piece.vy * t - 4.905 * t * t;
        if (y < river - 0.46) continue;
        fragments[alive++] = piece;
        const x = piece.x + piece.vx * t, z = piece.z + t * piece.vz;
        if (piece.splinter) {
          place("box", x, y, z, piece.length, 0.059, 0.078, piece.spin < 0 ? 0xf7c07a : piece.timber,
            piece.spin * (t + 0.4), t * 1.6, 0.84, 0, 0, t * piece.spin);
        } else if (piece.timber) {
          place("box", x, y, z, 0.42, 0.14, 2.1, piece.timber, t * piece.spin, 1.8 * t, 0.78, 0.04, 0, t * piece.spin * 0.4);
        } else {
          place("box", x, y, z, piece.length, 0.128, 0.14, 0x53616f, t * piece.spin, 2 * t, 0.45, 0.54);
        }
      }
      fragments.length = alive;
    },
  };
}
