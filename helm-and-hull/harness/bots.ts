// Deterministic playtest bot archetypes + canonical mirror-symmetric Scripted captain adapter.

import {
  computeScriptedCommand,
  createShipCommand,
  type ShipCommand,
} from "../ai/scripted.ts";
import {
  BTN_BRACE,
  BTN_FIRE_PORT,
  BTN_FIRE_STBD,
  BTN_RAM,
} from "../host/controls.ts";
import type { SimHullProgram } from "./sim-loader.ts";

export { BTN_BRACE, BTN_FIRE_PORT, BTN_FIRE_STBD };
export const BTN_RAM_BOOST = BTN_RAM;

export interface BotInput {
  readonly rudder: number;
  readonly sail_cmd: number;
  readonly aim_yaw: number;
  readonly buttons: number;
}

export type BotFn = (prog: SimHullProgram, slot: number, tick: number) => BotInput;

const TAU = Math.PI * 2;
const HALF_PI = Math.PI * 0.5;
const SCRIPTED_SCRATCH: ShipCommand = createShipCommand();

function wrapAngle(a: number): number {
  if (!Number.isFinite(a)) return 0;
  const r = (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return r === -Math.PI ? Math.PI : r;
}

function hashU32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

function findNearestEnemySlot(prog: SimHullProgram, slot: number): number {
  const ships = prog.tables.Ships;
  const myTeam = ships.team[slot] ?? 0;
  const mx = ships.x[slot] ?? 0;
  const mz = ships.z[slot] ?? 0;
  let best = -1;
  let bestD2 = Number.POSITIVE_INFINITY;
  const n = Math.min(ships.len, 32);
  for (let i = 0; i < n; i++) {
    const s = (ships.order[i] ?? 0) & 31;
    if (s === slot || (ships.team[s] ?? 0) === myTeam || (ships.status[s] ?? 2) !== 0) continue;
    const dx = (ships.x[s] ?? 0) - mx;
    const dz = (ships.z[s] ?? 0) - mz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      best = s;
    }
  }
  return best;
}

function steerWithClearance(
  prog: SimHullProgram,
  slot: number,
  desiredYaw: number,
  probeDist = 18,
  minClr = 8,
): number {
  const ships = prog.tables.Ships;
  const x = ships.x[slot] ?? 0;
  const z = ships.z[slot] ?? 0;
  const yaw = ships.yaw[slot] ?? 0;
  const aheadClr = prog.actions.get_clearance(
    x + Math.sin(yaw) * probeDist,
    z + Math.cos(yaw) * probeDist,
    5.5,
  );
  if (aheadClr < minClr) {
    const leftClr = prog.actions.get_clearance(
      x + Math.sin(yaw - 0.68) * probeDist,
      z + Math.cos(yaw - 0.68) * probeDist,
      5.5,
    );
    const rightClr = prog.actions.get_clearance(
      x + Math.sin(yaw + 0.68) * probeDist,
      z + Math.cos(yaw + 0.68) * probeDist,
      5.5,
    );
    return leftClr > rightClr ? -1.0 : 1.0;
  }
  return Math.max(-1, Math.min(1, wrapAngle(desiredYaw - yaw) * 2.1));
}

function leadAimYaw(prog: SimHullProgram, slot: number, foe: number, dist: number): number {
  const ships = prog.tables.Ships;
  const leadT = Math.min(1.25, dist / 54);
  const dx = (ships.x[foe] ?? 0) + (ships.vx[foe] ?? 0) * leadT - (ships.x[slot] ?? 0);
  const dz = (ships.z[foe] ?? 0) + (ships.vz[foe] ?? 0) * leadT - (ships.z[slot] ?? 0);
  return Math.atan2(dx, dz);
}

/** Canonical mirror-symmetric in-game Scripted Broadside captain (`games/helm-and-hull/ai/scripted.ts`). */
export function botScripted(prog: SimHullProgram, slot: number, _tick = 0): BotInput {
  const cmd = computeScriptedCommand(prog, slot, SCRIPTED_SCRATCH);
  return {
    rudder: cmd.rudder,
    sail_cmd: cmd.sailCmd,
    aim_yaw: cmd.aimYaw,
    buttons: cmd.buttons,
  };
}

/** 1. AggroBroadside: closes to 24-38m, aligns broadside, fires volleys, avoids obstacles. */
export function botAggroBroadside(prog: SimHullProgram, slot: number, _tick = 0): BotInput {
  const ships = prog.tables.Ships;
  if ((ships.status[slot] ?? 2) !== 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };
  const foe = findNearestEnemySlot(prog, slot);
  if (foe < 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };

  const dx = (ships.x[foe] ?? 0) - (ships.x[slot] ?? 0);
  const dz = (ships.z[foe] ?? 0) - (ships.z[slot] ?? 0);
  const dist = Math.hypot(dx, dz);
  const bearing = Math.atan2(dx, dz);
  const yaw = ships.yaw[slot] ?? 0;

  let desiredYaw = bearing;
  if (dist < 38) {
    const portHeading = wrapAngle(bearing + HALF_PI);
    const stbdHeading = wrapAngle(bearing - HALF_PI);
    desiredYaw =
      Math.abs(wrapAngle(portHeading - yaw)) < Math.abs(wrapAngle(stbdHeading - yaw))
        ? portHeading
        : stbdHeading;
  }

  const rudder = steerWithClearance(prog, slot, desiredYaw, 18, 8);
  const aimYaw = leadAimYaw(prog, slot, foe, dist);
  const errStbd = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw + HALF_PI)));
  const errPort = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw - HALF_PI)));

  let buttons = 0;
  if (dist < 62 && errStbd < 0.45) buttons |= BTN_FIRE_STBD;
  if (dist < 62 && errPort < 0.45) buttons |= BTN_FIRE_PORT;
  if (dist > 55 && Math.abs(wrapAngle(bearing - yaw)) < 0.35) buttons |= BTN_RAM_BOOST;

  return { rudder, sail_cmd: dist > 20 ? 1 : 0, aim_yaw: aimYaw, buttons };
}

/** 2. KiteSniper: orbits at 36-54m standoff range, broadsides on passes, braces when pressured. */
export function botKiteSniper(prog: SimHullProgram, slot: number, _tick = 0): BotInput {
  const ships = prog.tables.Ships;
  if ((ships.status[slot] ?? 2) !== 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };
  const foe = findNearestEnemySlot(prog, slot);
  if (foe < 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };

  const dx = (ships.x[foe] ?? 0) - (ships.x[slot] ?? 0);
  const dz = (ships.z[foe] ?? 0) - (ships.z[slot] ?? 0);
  const dist = Math.hypot(dx, dz);
  const bearing = Math.atan2(dx, dz);
  const yaw = ships.yaw[slot] ?? 0;

  let desiredYaw = wrapAngle(bearing + Math.PI * 0.55);
  if (dist < 28) desiredYaw = wrapAngle(bearing + Math.PI * 0.85);
  else if (dist > 54) desiredYaw = wrapAngle(bearing + Math.PI * 0.25);

  const rudder = steerWithClearance(prog, slot, desiredYaw, 20, 10);
  const aimYaw = leadAimYaw(prog, slot, foe, dist);
  const errStbd = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw + HALF_PI)));
  const errPort = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw - HALF_PI)));

  let buttons = 0;
  if (dist < 66 && errStbd < 0.42) buttons |= BTN_FIRE_STBD;
  if (dist < 66 && errPort < 0.42) buttons |= BTN_FIRE_PORT;
  if (dist < 34) buttons |= BTN_BRACE;

  return { rudder, sail_cmd: 1, aim_yaw: aimYaw, buttons };
}

/** 3. Rammer: charges bow-first at full sail with RAM_BOOST and point-blank broadsides. */
export function botRammer(prog: SimHullProgram, slot: number, _tick = 0): BotInput {
  const ships = prog.tables.Ships;
  if ((ships.status[slot] ?? 2) !== 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };
  const foe = findNearestEnemySlot(prog, slot);
  if (foe < 0) return { rudder: 0, sail_cmd: 0, aim_yaw: 0, buttons: 0 };

  const dx = (ships.x[foe] ?? 0) - (ships.x[slot] ?? 0);
  const dz = (ships.z[foe] ?? 0) - (ships.z[slot] ?? 0);
  const dist = Math.hypot(dx, dz);
  const leadT = Math.min(0.8, dist / 24);
  const targetBearing = Math.atan2(
    (ships.x[foe] ?? 0) + (ships.vx[foe] ?? 0) * leadT - (ships.x[slot] ?? 0),
    (ships.z[foe] ?? 0) + (ships.vz[foe] ?? 0) * leadT - (ships.z[slot] ?? 0),
  );
  const yaw = ships.yaw[slot] ?? 0;
  const rudder = steerWithClearance(prog, slot, targetBearing, 16, 7);
  const aimYaw = leadAimYaw(prog, slot, foe, dist);

  let buttons = 0;
  if (Math.abs(wrapAngle(targetBearing - yaw)) < 0.4 && dist < 50) buttons |= BTN_RAM_BOOST;
  if (dist < 22) buttons |= BTN_BRACE;
  if (dist < 42) {
    const errStbd = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw + HALF_PI)));
    const errPort = Math.abs(wrapAngle(aimYaw - wrapAngle(yaw - HALF_PI)));
    if (errStbd < 0.55) buttons |= BTN_FIRE_STBD;
    if (errPort < 0.55) buttons |= BTN_FIRE_PORT;
  }

  return { rudder, sail_cmd: 1, aim_yaw: aimYaw, buttons };
}

/** 4. FuzzChaos: deterministic hash-driven input fuzzer stressing all rudder/sail/button combos. */
export function botFuzzChaos(prog: SimHullProgram, slot: number, tick = 0): BotInput {
  const seed = (prog.tables.Clock.rng_state[0] ?? 0) >>> 0;
  const h1 = hashU32((seed ^ Math.imul(tick + 1, 2654435761) ^ Math.imul(slot + 7, 1597334677)) >>> 0);
  const h2 = hashU32(h1 + 0x9e3779b9);
  const rudder = (h1 & 0xffff) / 32767.5 - 1.0;
  const sailMod = (h1 >>> 16) % 5;
  const sail_cmd = sailMod === 0 ? -1 : sailMod === 1 ? 1 : 0;
  const aim_yaw = (((h2 & 0xffff) / 65535) * 2 - 1) * Math.PI;
  const buttons = (h2 >>> 16) & 0x0f;
  return { rudder, sail_cmd, aim_yaw, buttons };
}

/** 5. Idle: furls sails, zero helm, zero fire. */
export function botIdle(_prog: SimHullProgram, _slot: number, _tick = 0): BotInput {
  return { rudder: 0, sail_cmd: -1, aim_yaw: 0, buttons: 0 };
}

export const BOTS = {
  Scripted: botScripted,
  AggroBroadside: botAggroBroadside,
  KiteSniper: botKiteSniper,
  Rammer: botRammer,
  FuzzChaos: botFuzzChaos,
  Idle: botIdle,
} as const satisfies Record<string, BotFn>;

export type BotName = keyof typeof BOTS;

export function getBotFn(name: string): BotFn {
  if (name === "Scripted") return BOTS.Scripted;
  if (name === "AggroBroadside") return BOTS.AggroBroadside;
  if (name === "KiteSniper") return BOTS.KiteSniper;
  if (name === "Rammer") return BOTS.Rammer;
  if (name === "FuzzChaos") return BOTS.FuzzChaos;
  if (name === "Idle") return BOTS.Idle;
  return BOTS.Scripted;
}
