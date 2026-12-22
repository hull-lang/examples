// Deterministic zero-allocation scripted naval captain for Helm & Hull.
// Reads Environment.wind_angle (never Clock.wind_angle) and is 100% West/East
// mirror-symmetric with zero slot-index bias.

import { BTN_FIRE_PORT, BTN_FIRE_STBD } from "../host/controls";
import type { HullProgram } from "../sim.hull?wasm";

const TAU = Math.PI * 2;
const HALF_PI = Math.PI * 0.5;
const MAX_SHIPS = 32;
const MAX_ROCKS = 16;

export interface ShipCommand {
  rudder: number;
  sailCmd: -1 | 0 | 1;
  aimYaw: number;
  buttons: number;
}

export function createShipCommand(): ShipCommand {
  return {
    rudder: 0,
    sailCmd: 0,
    aimYaw: 0,
    buttons: 0,
  };
}

function wrapAngle(a: number): number {
  if (!Number.isFinite(a)) return 0;
  const r = (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return r === -Math.PI ? Math.PI : r;
}

/** Mirrors `sail_wind_efficiency` in `sim/sailing.hull` (broad reach ~0.95 rad peaks at 1.18). */
function sailWindEfficiency(shipYaw: number, windAngle: number): number {
  const rel = Math.abs(wrapAngle(shipYaw - windAngle));
  const diff = rel - 0.95;
  const reachBonus = 0.24 * Math.exp(-(diff * diff) * 1.4);
  const upwindPenalty = Math.max(0, Math.min(1, (rel - 1.55) / 1.6));
  const base = 0.94 - 0.36 * upwindPenalty;
  return Math.max(0.58, Math.min(1.18, base + reachBonus));
}

/**
 * Computes a deterministic, zero-allocation sailing & broadside command for `slot`.
 * Orbit side selection uses wind reach efficiency + cannon readiness + turn cost (zero slot parity),
 * preserving exact West/East mirror symmetry when fleets spawn across +-X with wind along +Z.
 */
export function computeScriptedCommand(
  prog: HullProgram,
  slot: number,
  out: ShipCommand,
): ShipCommand {
  const s = slot & 31;
  const { Ships, Match, Obstacles, Environment } = prog.tables;
  if ((Ships.status[s] ?? 2) !== 0) {
    out.rudder = 0;
    out.sailCmd = 0;
    out.aimYaw = 0;
    out.buttons = 0;
    return out;
  }

  const n = Math.min(Ships.len, MAX_SHIPS);
  const arenaR = Math.max(40, Match.arena_radius[0] ?? 145);
  const rockCount = Math.min(Obstacles.len, MAX_ROCKS);
  const windAngle = Environment.wind_angle[0] ?? 0;

  const myTeam = Ships.team[s] ?? 0;
  const mx = Ships.x[s] ?? 0;
  const mz = Ships.z[s] ?? 0;
  const myYaw = Ships.yaw[s] ?? 0;
  const portCd = Ships.port_cd[s] ?? 0;
  const stbdCd = Ships.stbd_cd[s] ?? 0;

  // Pick nearest active enemy (symmetric distance-based tie-breaking, never slot-order biased)
  let bestD2 = Infinity;
  let tx = 0;
  let tz = 0;
  let found = false;
  for (let j = 0; j < n; j++) {
    const es = (Ships.order[j] ?? 0) & 31;
    if (es === s || (Ships.team[es] ?? 0) === myTeam || (Ships.status[es] ?? 2) !== 0) continue;
    const dx = (Ships.x[es] ?? 0) - mx;
    const dz = (Ships.z[es] ?? 0) - mz;
    const d2 = dx * dx + dz * dz;
    if (d2 < bestD2) {
      bestD2 = d2;
      tx = dx;
      tz = dz;
      found = true;
    }
  }

  let desiredYaw = myYaw;
  let aimYaw = myYaw;
  let buttons = 0;

  if (found) {
    const dist = Math.sqrt(bestD2);
    const bearing = Math.atan2(tx, tz);
    aimYaw = bearing;

    // Approach at oblique reach outside 46m, orbit broadside ~30m, open range inside 22m
    const offset = dist > 46 ? 0.48 : dist < 22 ? 1.92 : 1.48;
    const candPlus = wrapAngle(bearing + offset);
    const candMinus = wrapAngle(bearing - offset);

    // Score both orbit sides purely by wind reach, turn smoothness, and ready broadside side:
    // candPlus places target on port beam; candMinus places target on starboard beam.
    const scorePlus =
      sailWindEfficiency(candPlus, windAngle) -
      0.16 * Math.abs(wrapAngle(candPlus - myYaw)) +
      (portCd <= 0.05 ? 0.08 : 0);
    const scoreMinus =
      sailWindEfficiency(candMinus, windAngle) -
      0.16 * Math.abs(wrapAngle(candMinus - myYaw)) +
      (stbdCd <= 0.05 ? 0.08 : 0);

    desiredYaw = scorePlus >= scoreMinus ? candPlus : candMinus;

    // Fire whichever broadside bears within +-0.44 rad of beam inside 62m
    const rel = wrapAngle(bearing - myYaw);
    if (dist < 62) {
      if (Math.abs(rel - HALF_PI) < 0.44 && stbdCd <= 0.01) {
        buttons |= BTN_FIRE_STBD;
      }
      if (Math.abs(rel + HALF_PI) < 0.44 && portCd <= 0.01) {
        buttons |= BTN_FIRE_PORT;
      }
    }
  }

  // Soft arena boundary and nearest sea-stack rock avoidance
  const radial = Math.hypot(mx, mz);
  if (radial > arenaR - 26) {
    desiredYaw = Math.atan2(-mx, -mz);
  } else {
    let closestPenetration = 0;
    let avoidX = 0;
    let avoidZ = 0;
    for (let r = 0; r < rockCount; r++) {
      const ox = Obstacles.x[r] ?? 0;
      const oz = Obstacles.z[r] ?? 0;
      const clearance = (Obstacles.radius[r] ?? 10) + 14;
      const dx = mx - ox;
      const dz = mz - oz;
      const d = Math.hypot(dx, dz);
      const pen = clearance - d;
      if (pen > closestPenetration && d > 0.01) {
        closestPenetration = pen;
        avoidX = dx;
        avoidZ = dz;
      }
    }
    if (closestPenetration > 0) {
      desiredYaw = Math.atan2(avoidX, avoidZ);
    }
  }

  const yawErr = wrapAngle(desiredYaw - myYaw);
  const rudder = Math.max(-1, Math.min(1, yawErr * 1.65));

  const curSail = Ships.sail[s] ?? 1;
  const curWindEff = sailWindEfficiency(myYaw, windAngle);
  const targetSail = found && (bestD2 > 42 * 42 || (curWindEff > 1.04 && bestD2 > 26 * 26)) ? 2 : 1;
  const sailCmd: -1 | 0 | 1 = curSail < targetSail ? 1 : curSail > targetSail ? -1 : 0;

  out.rudder = rudder;
  out.sailCmd = sailCmd;
  out.aimYaw = aimYaw;
  out.buttons = buttons;
  return out;
}
