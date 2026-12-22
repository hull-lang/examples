// Zero-allocation battle VFX recipes feeding `GpuParticlePool` via `spawnRaw()`.
// Drains `VfxSpawns`, cannonball trails/threads, bow spray, and hull fires into the
// 4096-slot GPU compute particle ring — ZERO CPU per-particle integration or object boxing.

import type { GpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import type { HullProgram } from "../sim.hull?wasm";

const RNG_SEED = 0x2f6e2b1;
const NEAR_DETAIL = 105;
const THREAD_RANGE = 140;
const FLASH_LIGHTS = 4;
const PROJECTILE_LIFE = 4.2;
const RAM_SCALE = 1.3;

const STYLE_FLASH = 0, STYLE_SEA_GLOW = 1, STYLE_GUNSMOKE = 2, STYLE_FIRE_SMOKE = 3;
const STYLE_COLUMN = 4, STYLE_SKIRT = 5, STYLE_MIST = 6, STYLE_DROPS = 7;
const STYLE_RING = 8, STYLE_SPLINTER = 9, STYLE_SPARK = 10, STYLE_TRAIL = 11;
const STYLE_THREAD = 12, STYLE_FLAME = 13;

const VFX_MUZZLE = 1, VFX_SPRAY = 2, VFX_SPLINTER = 3, VFX_SPLASH = 4, VFX_ROCK_HIT = 5;
const SECTION_CRACKED = 1, SECTION_BREACHED = 2;
const SHIP_ACTIVE = 0, SHIP_SINKING = 1, SECTIONS_PER_SHIP = 6;

const SECTION_OFFSETS = new Float32Array([
  0, 2.5, 5.0, -2.3, 2.3, 1.9, -2.3, 2.3, -2.4,
  2.3, 2.3, 1.9, 2.3, 2.3, -2.4, 0, 5.2, 0.5,
]);

export interface BattleVfxEmitter {
  readonly flashLights: Float32Array;
  readonly spawnedThisTick: number;
  ingest(prog: HullProgram): number;
  decayFlashes(dt: number): void;
  reset(): void;
}

export function createBattleVfxEmitter(pool: GpuParticlePool): BattleVfxEmitter {
  const rng = new Int32Array([RNG_SEED]);
  const sectionWorld = new Float32Array(3);
  const flashLights = new Float32Array(FLASH_LIGHTS * 4);
  let lastTick = -1;
  let lastSpawned = 0;

  const rand = (): number => {
    let r = rng[0] ?? RNG_SEED;
    r ^= r << 13;
    r ^= r >>> 17;
    r ^= r << 5;
    rng[0] = r;
    return (r >>> 0) / 4294967296;
  };
  const spread = (amt: number): number => (rand() * 2 - 1) * amt;

  const recordFlash = (x: number, y: number, z: number, power: number): void => {
    for (let k = 0; k < FLASH_LIGHTS; k++) {
      const o = k * 4;
      const held = flashLights[o + 3] ?? 0;
      const lx = flashLights[o] ?? 0, lz = flashLights[o + 2] ?? 0;
      if (held > 0.02 && (lx - x) * (lx - x) + (lz - z) * (lz - z) > 25) continue;
      const total = Math.min(2.2, held + power);
      const w = power / Math.max(total, 0.001);
      flashLights[o] = held > 0.02 ? lx + (x - lx) * w : x;
      flashLights[o + 1] = held > 0.02 ? (flashLights[o + 1] ?? 0) * (1 - w) + y * w : y;
      flashLights[o + 2] = held > 0.02 ? lz + (z - lz) * w : z;
      flashLights[o + 3] = total;
      return;
    }
  };

  const spawn = (
    style: number, x: number, y: number, z: number,
    ax: number, ay: number, az: number, len: number,
    vx: number, vy: number, vz: number, drag: number, gravity: number,
    life: number, r0: number, r1: number,
    opacity: number, heat: number, shade: number, bias: number, delay: number,
  ): void => {
    const growth = life > 0 ? (r1 - r0) / life : 0;
    const slot = pool.spawnRaw(
      x, y, z, r0, ax, ay, az, len, vx, vy, vz, drag, gravity, life, growth,
      style, shade, opacity, heat, rand(), bias, delay,
    );
    if (slot >= 0) lastSpawned += 1;
  };

  const emitMuzzle = (x: number, y: number, z: number, vx: number, vz: number, sc: number, near: boolean): void => {
    const speed = Math.hypot(vx, vz) || 1;
    const dx = vx / speed, dz = vz / speed;
    recordFlash(x, y, z, 0.9);
    spawn(STYLE_FLASH, x, y, z, dx, 0.1, dz, (3.6 + rand() * 0.9) * sc, 0, 0, 0, 0, 0, 0.167, 1.35 * sc, 1.6 * sc, 1, 1, 0, 0.8, 0);
    if (!near) {
      spawn(STYLE_GUNSMOKE, x + dx * 1.6, y + 0.3, z + dz * 1.6, 0, 1, 0, 0, dx * 9, 1, dz * 9, 2.4, -0.45, 2.6 + rand() * 0.6, 1 * sc, 3.1 * sc, 0.85, 0.65, 0, 0.55, 0);
      return;
    }
    spawn(STYLE_SEA_GLOW, x + dx * 3.2, y, z + dz * 3.2, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0.2, 5.4 * sc, 6.4 * sc, 1, 0, 0, 1.1, 0);
    for (let k = 0; k < 4; k++) {
      const reach = k / 3, push = 3.5 + reach * 15 + rand() * 2.5;
      const r0 = (0.5 + reach * 0.2) * sc, r1 = (1.6 + reach * 0.6 + rand() * 0.6) * sc;
      spawn(
        STYLE_GUNSMOKE, x + dx * (0.4 + reach * 1.5) + spread(0.15), y + spread(0.15), z + dz * (0.4 + reach * 1.5) + spread(0.15),
        0, 1, 0, 0, dx * push + spread(0.9), 0.5 + rand() * 1.1, dz * push + spread(0.9),
        2.4, -0.45, 2.1 + rand() * 0.9 + (1 - reach) * 0.7, r0, r1, 0.92 - reach * 0.16, 0.55, rand() * 0.1, r0 * 0.55, 0,
      );
    }
    for (let k = 0; k < 3; k++) {
      const push = 13 + rand() * 13;
      const svx = dx * push + spread(3.4), svy = 1.2 + rand() * 3.4, svz = dz * push + spread(3.4);
      const sp = Math.hypot(svx, svy, svz) || 1;
      spawn(STYLE_SPARK, x + dx, y, z + dz, svx / sp, svy / sp, svz / sp, 0.45, svx, svy, svz, 1.2, 7.5, 0.28 + rand() * 0.3, 0.05, 0.03, 1, 1, 0, 0, 0);
    }
  };

  const emitSplash = (x: number, y: number, z: number, sc: number, near: boolean): void => {
    const tall = (5.8 + rand() * 1.8) * sc;
    spawn(STYLE_COLUMN, x, y, z, spread(0.07), 1, spread(0.07), tall, 0, 0, 0, 0, 0, 1.7 + rand() * 0.3, 1.45 * sc, 1.95 * sc, 0.97, 0, 0, 0.5, 0);
    spawn(STYLE_SKIRT, x, y, z, 0, 1, 0, 0.01, 0, 0, 0, 0, 0, 1.5 + rand() * 0.2, 1.1 * sc, 3 * sc, 0.95, 0, 0, 0.45, 0);
    if (!near) {
      spawn(STYLE_MIST, x, y + 1, z, 0, 1, 0, 0, 0, 5.5, 0, 1.3, 4.6, 1.4, 1.1 * sc, 2.7 * sc, 0.6, 0, 0, 0.4, 0.05);
      return;
    }
    spawn(STYLE_RING, x, y, z, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2.6, 1 * sc, 4.2 * sc, 0.92, 0, 0, 1.1, 0.04);
    const turn = rand() * Math.PI * 2;
    for (let k = 0; k < 3; k++) {
      const a = turn + k * 2.094 + spread(0.5), lean = 0.28 + rand() * 0.26;
      const ax = Math.cos(a), az = Math.sin(a);
      spawn(STYLE_COLUMN, x + ax * 0.8, y, z + az * 0.8, ax * lean, 1, az * lean, tall * (0.72 - k * 0.14 + rand() * 0.12), 0, 0, 0, 0, 0, 1.05 + rand() * 0.3, 0.85 * sc, 1.3 * sc, 0.88, 0, 0, 0.5, 0.04 + k * 0.07);
      const out = 1.6 + rand() * 1.9;
      spawn(STYLE_MIST, x + Math.cos(turn + k * 2.1) * 0.7, y + 0.6 + k * 1.5, z + Math.sin(turn + k * 2.1) * 0.7, 0, 1, 0, 0, Math.cos(turn + k * 2.1) * out, 4 + k * 2.4, Math.sin(turn + k * 2.1) * out, 1.3, 4.6, 1.4 + rand() * 0.6, 0.8 * sc, (1.8 + rand() * 0.7) * sc, 0.6, 0, 0, 0.4, 0.03 + k * 0.05);
    }
    for (let k = 0; k < 6; k++) {
      const a = turn + k * 1.0472 + spread(0.4), out = 2.4 + rand() * 3.6;
      const dvx = Math.cos(a) * out, dvy = 8.5 + rand() * 5, dvz = Math.sin(a) * out;
      const sp = Math.hypot(dvx, dvy, dvz) || 1;
      spawn(STYLE_DROPS, x, y + 1.2, z, dvx / sp, dvy / sp, dvz / sp, 1.1, dvx, dvy, dvz, 0.25, 9.8, 1.2 + rand() * 0.5, 0.24 * sc, 0.46 * sc, 0.85, 0, 0, 0, 0);
    }
  };

  const emitBowSpray = (x: number, y: number, z: number, vx: number, vy: number, vz: number, sc: number): void => {
    const speed = Math.hypot(vx, vz) || 1, fx = vx / speed, fz = vz / speed;
    const pieces = sc >= RAM_SCALE ? 10 : 1, first = rand() < 0.5 ? 0 : 1;
    for (let k = 0; k < pieces; k++) {
      const side = ((first + k) & 1) * 2 - 1, sx = fz * side, sz = -fx * side;
      const out = 2.8 + rand() * 3.6;
      const dvx = sx * out + fx * (1.5 + rand() * 2.5), dvy = vy * (1.15 + rand() * 0.9) + 1.4, dvz = sz * out + fz * (1.5 + rand() * 2.5);
      const sp = Math.hypot(dvx, dvy, dvz) || 1;
      spawn(STYLE_DROPS, x + sx * 0.7, y, z + sz * 0.7, dvx / sp, dvy / sp, dvz / sp, 0.85, dvx, dvy, dvz, 0.25, 9.8, 0.8 + rand() * 0.35, 0.24 * sc, 0.46 * sc, 0.8, 0, 0, 0, 0);
      if (rand() < 0.35) {
        spawn(STYLE_MIST, x + sx * 0.9, y + 0.2, z + sz * 0.9, 0, 1, 0, 0, sx * 3.4 + fx * 2, vy * 0.95, sz * 3.4 + fz * 2, 1.3, 4.6, 0.75 + rand() * 0.35, 0.5 * sc, (1.35 + rand() * 0.4) * sc, 0.55, 0, 0, 0.3, 0);
      }
    }
  };

  const emitImpact = (x: number, y: number, z: number, vx: number, vz: number, sc: number, stone: 0 | 1, near: boolean): void => {
    const isStone = stone === 1;
    recordFlash(x, y, z, isStone ? 0.4 : 0.75);
    spawn(STYLE_FLASH, x, y, z, vx * 0.05, 1, vz * 0.05, 0.4, 0, 0, 0, 0, 0, 0.12, 1.1 * sc, 1.5 * sc, isStone ? 0.6 : 1, 1, 0, 0.8, 0);
    spawn(STYLE_FIRE_SMOKE, x, y + 0.2, z, 0, 1, 0, 0, vx * 0.35, 1.6, vz * 0.35, 0.85, -1.7, 1.4 + rand() * 0.5, 0.6 * sc, 2.2 * sc, isStone ? 0.6 : 0.78, 0.35 * (1 - stone), isStone ? 0.42 : 0.62, 0.45, 0);
    const shards = near ? 10 : 3, sparks = near ? 8 : 2, turn = rand() * Math.PI * 2;
    for (let k = 0; k < shards; k++) {
      const a = turn + (k / shards) * Math.PI * 2 + spread(0.4), out = 3.2 + rand() * 6.5;
      const svx = Math.cos(a) * out + vx * 0.6, svy = 3.2 + rand() * 6.8, svz = Math.sin(a) * out + vz * 0.6;
      const sp = Math.hypot(svx, svy, svz) || 1, r = 0.08 + rand() * 0.07;
      spawn(STYLE_SPLINTER, x, y, z, svx / sp, svy / sp, svz / sp, (isStone ? 0.35 : 0.85) + rand() * 0.8, svx, svy, svz, 0.45, 10.5, 0.85 + rand() * 0.55, r, r, 1, isStone ? 0 : rand() * 0.7, stone, 0, 0);
    }
    for (let k = 0; k < sparks; k++) {
      const a = turn + k * 2.399, out = 6 + rand() * 11;
      const svx = Math.cos(a) * out, svy = 2.5 + rand() * 8.5, svz = Math.sin(a) * out;
      const sp = Math.hypot(svx, svy, svz) || 1;
      spawn(STYLE_SPARK, x, y, z, svx / sp, svy / sp, svz / sp, 0.35, svx, svy, svz, 1.2, 7.5, 0.35 + rand() * 0.45, 0.055, 0.03, 1, 1, 0, 0, 0);
    }
  };

  const locateSection = (ships: HullProgram["tables"]["Ships"], s: number, sec: number): void => {
    const cls = (ships.def_id[s] ?? 0) & 3;
    const sc = cls === 1 ? 0.86 : cls === 2 ? 1.14 : 1;
    const lx = ((SECTION_OFFSETS[sec * 3] ?? 0) + spread(0.45)) * sc;
    const ly = (SECTION_OFFSETS[sec * 3 + 1] ?? 0) * sc;
    const lz = ((SECTION_OFFSETS[sec * 3 + 2] ?? 0) + spread(0.7)) * sc;
    const cr = Math.cos(ships.roll[s] ?? 0), sr = Math.sin(ships.roll[s] ?? 0);
    const cp = Math.cos(ships.pitch[s] ?? 0), sp = Math.sin(ships.pitch[s] ?? 0);
    const cy = Math.cos(ships.yaw[s] ?? 0), sy = Math.sin(ships.yaw[s] ?? 0);
    const x0 = lx * cr + ly * sr, y0 = -lx * sr + ly * cr;
    const y1 = y0 * cp + lz * sp, z1 = -y0 * sp + lz * cp;
    sectionWorld[0] = (ships.x[s] ?? 0) + x0 * cy + z1 * sy;
    sectionWorld[1] = (ships.y[s] ?? 0) + y1;
    sectionWorld[2] = (ships.z[s] ?? 0) - x0 * sy + z1 * cy;
  };

  const emitProjectiles = (balls: HullProgram["tables"]["Projectiles"], tick: number, camX: number, camZ: number): void => {
    const count = Math.min(balls.len, 256);
    const period = 3 * Math.min(4, Math.max(1, Math.ceil(count / 14)));
    for (let i = 0; i < count; i++) {
      const s = (balls.order[i] ?? 0) & 255;
      if ((balls.alive[s] ?? 0) === 0) continue;
      const x = balls.prev_x[s] ?? 0, y = balls.prev_y[s] ?? 0, z = balls.prev_z[s] ?? 0;
      const dx = x - camX, dz = z - camZ;
      if (dx * dx + dz * dz > THREAD_RANGE * THREAD_RANGE) continue;
      const vx = balls.vx[s] ?? 0, vy = balls.vy[s] ?? 0, vz = balls.vz[s] ?? 0;
      const sp = Math.hypot(vx, vy, vz) || 1;
      const flown = Math.max(0, PROJECTILE_LIFE - (balls.life[s] ?? 0));
      if (flown <= 0) continue;
      spawn(STYLE_TRAIL, x, y, z, -vx / sp, -vy / sp, -vz / sp, Math.min(9, flown * sp), 0, 0, 0, 0, 0, 0.036, 0.46, 0.46, Math.min(1, flown * 14), 1, 0.1, 0, 0);
      if ((tick + s) % period === 0) {
        spawn(STYLE_THREAD, x, y, z, -vx / sp, -vy / sp, -vz / sp, sp * Math.min(flown, period / 60), 0, 0, 0, 0, 0, 1.1 + rand() * 0.35, 0.2, 0.6, 0.56, 0, 0, 0, 0);
      }
    }
  };

  const emitHullFires = (
    ships: HullProgram["tables"]["Ships"], sections: HullProgram["tables"]["HullSections"],
    tick: number, camX: number, camZ: number, windX: number, windZ: number,
  ): void => {
    const count = Math.min(ships.len, 32);
    const lean = 1 / Math.sqrt(1 + (windX * windX + windZ * windZ) * 0.0036);
    const fax = windX * 0.06 * lean, fay = lean, faz = windZ * 0.06 * lean;
    for (let i = 0; i < count; i++) {
      const s = (ships.order[i] ?? 0) & 31, status = ships.status[s] ?? 2;
      if (status !== SHIP_ACTIVE && status !== SHIP_SINKING) continue;
      const dx = (ships.x[s] ?? 0) - camX, dz = (ships.z[s] ?? 0) - camZ;
      const near = dx * dx + dz * dz < NEAR_DETAIL * NEAR_DETAIL;
      const beat = tick + s * 5;
      const smokeBeat = beat % (near ? 6 : 14) === 0;
      const flameBeat = beat % (near ? 4 : 10) === 1;
      if (!smokeBeat && !flameBeat) continue;

      const turn = Math.floor(rand() * SECTIONS_PER_SHIP);
      let section = -1, worst = status === SHIP_SINKING ? SECTION_BREACHED : 0;
      for (let k = 0; k < SECTIONS_PER_SHIP; k++) {
        const cand = (turn + k) % SECTIONS_PER_SHIP;
        const st = sections.state[s * SECTIONS_PER_SHIP + cand] ?? 0;
        if (st >= SECTION_CRACKED && (section < 0 || st > worst)) { section = cand; worst = Math.max(worst, st); }
      }
      if (section < 0) { if (status !== SHIP_SINKING) continue; section = turn; }
      const burning = worst >= SECTION_BREACHED;
      locateSection(ships, s, section);
      const x = sectionWorld[0] ?? 0, y = sectionWorld[1] ?? 0, z = sectionWorld[2] ?? 0;
      const surface = (ships.y[s] ?? 0) + (ships.sink_depth[s] ?? 0);
      const drowned = status === SHIP_SINKING && y < surface + 0.4;
      const vx = (ships.vx[s] ?? 0) * 0.55, vz = (ships.vz[s] ?? 0) * 0.55;

      if (flameBeat && burning && !drowned) {
        spawn(STYLE_FLAME, x, y - 0.3, z, fax, fay, faz, 1.7 + rand() * 1.5, 0, 0, 0, 0, 0, 0.45 + rand() * 0.3, 0.62 + rand() * 0.25, 0.8, 1, 1, 0, 0.9, 0);
      }
      if (near && flameBeat && !drowned && rand() < (burning ? 0.45 : 0.16)) {
        const svx = vx + spread(1.6), svy = 3 + rand() * 3.5, svz = vz + spread(1.6);
        const sp = Math.hypot(svx, svy, svz) || 1;
        spawn(STYLE_SPARK, x, y + 0.6, z, svx / sp, svy / sp, svz / sp, 0.22, svx, svy, svz, 1.2, 7.5, 0.7 + rand() * 0.6, 0.045, 0.025, 0.9, 1, 0, 0, 0);
      }
      if (!smokeBeat) continue;
      if (burning) {
        spawn(STYLE_FIRE_SMOKE, x, (drowned ? surface : y) + 0.7, z, 0, 1, 0, 0, vx + spread(0.5), 2.3 + rand() * 0.9, vz + spread(0.5), 0.85, -1.7, 2.4 + rand() * 0.9, 0.55, (near ? 2.4 : 3.3) + rand() * 0.6, 0.72, 0.3, 0.9, 0.45, 0);
      } else if (beat % 12 === 0) {
        spawn(STYLE_FIRE_SMOKE, x, y + 0.4, z, 0, 1, 0, 0, vx + spread(0.4), 1.4, vz + spread(0.4), 0.85, -1.7, 1.6 + rand() * 0.6, 0.35, 1.3, 0.42, 0.08, 0.5, 0.35, 0);
      }
    }
  };

  const reset = (): void => { rng[0] = RNG_SEED; flashLights.fill(0); lastTick = -1; lastSpawned = 0; };
  const decayFlashes = (dt: number): void => {
    const factor = Math.exp(-Math.max(0, dt) * 9.5);
    for (let k = 0; k < FLASH_LIGHTS; k++) {
      const o = k * 4 + 3;
      const p = (flashLights[o] ?? 0) * factor;
      flashLights[o] = p < 0.01 ? 0 : p;
    }
  };

  const ingest = (prog: HullProgram): number => {
    const { Clock, Camera, Environment, VfxSpawns, Projectiles, Ships, HullSections } = prog.tables;
    const tick = (Clock.tick[0] ?? 0) >>> 0;
    if (tick === lastTick) return 0;
    if (tick < lastTick) { reset(); pool.clear(); }
    lastTick = tick;
    lastSpawned = 0;

    const camX = Camera.pos_x[0] ?? 0, camZ = Camera.pos_z[0] ?? 0;
    const storm = Environment.storm[0] ?? 0.85, windAng = Environment.wind_angle[0] ?? 0;
    const windSpd = 4 + 4 * storm;
    const count = Math.min(VfxSpawns.len, 1024);
    for (let i = 0; i < count; i++) {
      const x = VfxSpawns.x[i] ?? 0, y = VfxSpawns.y[i] ?? 0, z = VfxSpawns.z[i] ?? 0;
      const vx = VfxSpawns.vx[i] ?? 0, vy = VfxSpawns.vy[i] ?? 0, vz = VfxSpawns.vz[i] ?? 0;
      const sc = VfxSpawns.scale[i] ?? 1;
      const near = (x - camX) * (x - camX) + (z - camZ) * (z - camZ) < NEAR_DETAIL * NEAR_DETAIL;
      switch (VfxSpawns.vfx_id[i] ?? 0) {
        case VFX_MUZZLE: emitMuzzle(x, y, z, vx, vz, sc, near); break;
        case VFX_SPRAY: emitBowSpray(x, y, z, vx, vy, vz, sc); break;
        case VFX_SPLINTER: emitImpact(x, y, z, vx, vz, sc, 0, near); break;
        case VFX_SPLASH: emitSplash(x, y, z, sc, near); break;
        case VFX_ROCK_HIT: emitImpact(x, y, z, vx, vz, sc, 1, near); break;
        default: break;
      }
    }
    emitProjectiles(Projectiles, tick, camX, camZ);
    emitHullFires(Ships, HullSections, tick, camX, camZ, Math.sin(windAng) * windSpd, Math.cos(windAng) * windSpd);
    return lastSpawned;
  };

  return { flashLights, get spawnedThisTick() { return lastSpawned; }, ingest, decayFlashes, reset };
}
