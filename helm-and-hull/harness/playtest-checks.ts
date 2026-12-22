// Playtest spatial clearance audit, finite/OOB checks, and P1-12 controlled mechanics probes
// (left vs right vs neutral steering delta, sail delta, broadside cooldowns, ramming, hitstop).

import type { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { BTN_FIRE_STBD, BTN_RAM_BOOST } from "./bots.ts";
import { resetMatch, type SimHullProgram } from "./sim-loader.ts";

export interface ClearanceViolation {
  readonly kind: "spawn" | "waypoint";
  readonly slot?: number;
  readonly name?: string;
  readonly x: number;
  readonly z: number;
  readonly clearance: number;
  readonly edgeGap?: number;
  readonly required: number;
}

export interface SpatialClearanceAudit {
  readonly shipCount: number;
  readonly passed: boolean;
  readonly minClearance: number;
  readonly minEdgeGap: number;
  readonly spawnMinClearance: number;
  readonly waypointMinClearance: number;
  readonly shipRadius: number;
  readonly violations: readonly ClearanceViolation[];
}

export interface MechanicsAuditResult {
  readonly passed: boolean;
  readonly steeringDeltaRightRad: number;
  readonly steeringDeltaLeftRad: number;
  readonly steeringSymmetryErrRad: number;
  readonly inputToTurnTicks: number;
  readonly turnResponseTicks: number;
  readonly fullSailSpeedMs: number;
  readonly furledSailSpeedMs: number;
  readonly sailDeltaPassed: boolean;
  readonly broadsideCooldownPassed: boolean;
  readonly rammingPassed: boolean;
  readonly hitstopPassed: boolean;
  readonly ticksUsed: number;
}

const TAU = Math.PI * 2;

function wrapAngle(a: number): number {
  const r = (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return r === -Math.PI ? Math.PI : r;
}

export function checkFiniteAndBounds(prog: SimHullProgram, arenaR?: number): boolean {
  const ships = prog.tables.Ships;
  const maxR = (arenaR ?? prog.tables.Match.arena_radius[0] ?? 145) * 1.15;
  const n = Math.min(ships.len, 32);
  for (let i = 0; i < n; i++) {
    const s = (ships.order[i] ?? 0) & 31;
    const x = ships.x[s] ?? Number.NaN;
    const y = ships.y[s] ?? Number.NaN;
    const z = ships.z[s] ?? Number.NaN;
    const vx = ships.vx[s] ?? Number.NaN;
    const vz = ships.vz[s] ?? Number.NaN;
    const yaw = ships.yaw[s] ?? Number.NaN;
    const heel = ships.heel[s] ?? Number.NaN;
    const hp = ships.hp[s] ?? Number.NaN;
    if (
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z) ||
      !Number.isFinite(vx) ||
      !Number.isFinite(vz) ||
      !Number.isFinite(yaw) ||
      !Number.isFinite(heel) ||
      !Number.isFinite(hp)
    ) {
      return false;
    }
    if (Math.hypot(x, z) > maxR) return false;
  }

  const obs = prog.tables.AgentObs.obs;
  const activeObs = n * 64;
  for (let i = 0; i < activeObs; i++) {
    const v = obs[i] ?? Number.NaN;
    if (!Number.isFinite(v) || v < -1.0001 || v > 1.0001) return false;
  }
  return true;
}

export function auditSpatialClearance(
  rt: SlabRuntime<SimHullProgram>,
  shipCount: number,
): SpatialClearanceAudit {
  const prog = rt.program;
  const ships = prog.tables.Ships;
  const arenaR = prog.tables.Match.arena_radius[0] ?? 145;
  let maxShipRadius = 0;
  let spawnMinClearance = Number.POSITIVE_INFINITY;
  let spawnMinEdgeGap = Number.POSITIVE_INFINITY;
  const violations: ClearanceViolation[] = [];

  for (let i = 0; i < Math.min(ships.len, 32); i++) {
    const s = (ships.order[i] ?? 0) & 31;
    const defId = (ships.def_id[s] ?? 0) & 3;
    const rad = prog.tables.ShipDefs.radius[defId] ?? 4.6;
    if (rad > maxShipRadius) maxShipRadius = rad;
    const sx = ships.x[s] ?? 0;
    const sz = ships.z[s] ?? 0;
    const centerClr = prog.actions.get_clearance(sx, sz, 0.0);
    const edgeGap = prog.actions.get_clearance(sx, sz, rad);
    if (centerClr < spawnMinClearance) spawnMinClearance = centerClr;
    if (edgeGap < spawnMinEdgeGap) spawnMinEdgeGap = edgeGap;
    if (centerClr <= rad) {
      violations.push({ kind: "spawn", slot: s, x: sx, z: sz, clearance: centerClr, edgeGap, required: rad });
    }
  }

  const probeRad = maxShipRadius > 0 ? maxShipRadius : 4.6;
  const wpRing = arenaR * 0.35;
  const waypoints = [
    { name: "center", x: 0, z: 0 },
    { name: "corridor_west", x: -20, z: 0 },
    { name: "corridor_east", x: 20, z: 0 },
    { name: "north_mid", x: 0, z: wpRing * 0.55 },
    { name: "south_mid", x: 0, z: -wpRing * 0.55 },
    { name: "ne_lane", x: wpRing * 0.7, z: wpRing * 0.7 },
    { name: "nw_lane", x: -wpRing * 0.7, z: wpRing * 0.7 },
    { name: "se_lane", x: wpRing * 0.7, z: -wpRing * 0.7 },
    { name: "sw_lane", x: -wpRing * 0.7, z: -wpRing * 0.7 },
  ];

  let waypointMinClearance = Number.POSITIVE_INFINITY;
  for (const wp of waypoints) {
    const centerClr = prog.actions.get_clearance(wp.x, wp.z, 0.0);
    if (centerClr < waypointMinClearance) waypointMinClearance = centerClr;
    if (centerClr <= probeRad) {
      violations.push({ kind: "waypoint", name: wp.name, x: wp.x, z: wp.z, clearance: centerClr, required: probeRad });
    }
  }

  const minClearance = Math.min(spawnMinClearance, waypointMinClearance);
  return {
    shipCount,
    passed: violations.length === 0 && minClearance > probeRad,
    minClearance,
    minEdgeGap: spawnMinEdgeGap,
    spawnMinClearance,
    waypointMinClearance,
    shipRadius: probeRad,
    violations,
  };
}

/**
 * P1-12 Controlled Baseline Mechanics Audit:
 * - Steering delta: identical baseline snapshot run under neutral (0), right (+1), and left (-1) rudder.
 * - Sail delta: identical baseline run under Full (+1) vs Furled (-1) sails.
 * - Broadside cooldowns: fire -> reloading -> blocked repeat -> ready again -> second fire.
 * - Ramming & Hitstop: RAM_BOOST surge + ship-vs-ship ram damage + 1v1 sink hitstop freeze_ticks.
 */
export function runFeelAndMechanicsAudit(rt: SlabRuntime<SimHullProgram>): MechanicsAuditResult {
  let ticksUsed = 0;

  // 1. Clean identical baseline snapshot on calm sea for steering & sail deltas
  resetMatch(rt.program, 42, 2);
  rt.writeCell("Environment", "storm", 0, 0.0);
  rt.writeCell("Ships", "vx", 0, 0.0);
  rt.writeCell("Ships", "vz", 0, 0.0);
  const baseSnap = rt.snapshot();

  const runBranch = (rudder: number, sailCmd: number, steps: number): { yaws: number[]; yawRates: number[]; speed: number } => {
    rt.restore(baseSnap);
    const yaws: number[] = [];
    const yawRates: number[] = [];
    for (let t = 0; t < steps; t++) {
      rt.program.actions.set_input(0, Math.fround(rudder), t === 0 ? sailCmd : 0, 0, 0);
      rt.program.actions.set_input(1, 0, -1, 0, 0);
      rt.program.actions.step_tick();
      ticksUsed += 1;
      yaws.push(rt.program.tables.Ships.yaw[0] ?? 0);
      yawRates.push(rt.program.tables.Ships.yaw_rate[0] ?? 0);
    }
    const speed = Math.hypot(rt.program.tables.Ships.vx[0] ?? 0, rt.program.tables.Ships.vz[0] ?? 0);
    return { yaws, yawRates, speed };
  };

  const neutral = runBranch(0.0, 0, 20);
  const right = runBranch(1.0, 0, 20);
  const left = runBranch(-1.0, 0, 20);

  let inputToTurnTicks = -1;
  let turnResponseTicks = -1;
  for (let t = 0; t < 20; t++) {
    const dYaw = Math.abs(wrapAngle((right.yaws[t] ?? 0) - (neutral.yaws[t] ?? 0)));
    const dRate = Math.abs((right.yawRates[t] ?? 0) - (neutral.yawRates[t] ?? 0));
    if (inputToTurnTicks < 0 && dYaw > 0.001) inputToTurnTicks = t + 1;
    if (turnResponseTicks < 0 && dRate > 0.25) turnResponseTicks = t + 1;
  }

  const steeringDeltaRightRad = wrapAngle((right.yaws[19] ?? 0) - (neutral.yaws[19] ?? 0));
  const steeringDeltaLeftRad = wrapAngle((left.yaws[19] ?? 0) - (neutral.yaws[19] ?? 0));
  const steeringSymmetryErrRad = Math.abs(steeringDeltaRightRad + steeringDeltaLeftRad);
  const steeringPassed =
    steeringDeltaRightRad > 0.1 &&
    steeringDeltaLeftRad < -0.1 &&
    steeringSymmetryErrRad < 0.03 &&
    inputToTurnTicks >= 1 &&
    inputToTurnTicks <= 3;

  // 2. Sail delta from identical baseline
  const fullSail = runBranch(0.0, 1, 30);
  const furledSail = runBranch(0.0, -1, 30);
  const sailDeltaPassed = fullSail.speed > furledSail.speed + 1.5;

  // 3. Broadside fire & reload cooldown gate
  rt.restore(baseSnap);
  rt.program.actions.set_input(0, 0, 0, Math.fround(Math.PI * 0.5), BTN_FIRE_STBD);
  rt.program.actions.step_tick();
  ticksUsed += 1;
  const shotsAfterFirst = rt.program.tables.Match.total_shots[0] ?? 0;
  const cdAfterFirst = rt.program.tables.Ships.stbd_cd[0] ?? 0;
  const stateAfterFirst = rt.program.tables.Ships.stbd_cannon[0] ?? 0;

  // Immediate repeat fire while reloading MUST NOT fire extra shots
  rt.program.actions.set_input(0, 0, 0, Math.fround(Math.PI * 0.5), BTN_FIRE_STBD);
  rt.program.actions.step_tick();
  ticksUsed += 1;
  const shotsDuringCd = rt.program.tables.Match.total_shots[0] ?? 0;

  // Wait out cooldown and verify second volley fires
  const waitTicks = Math.ceil(cdAfterFirst * 60) + 5;
  for (let t = 0; t < waitTicks; t++) {
    rt.program.actions.set_input(0, 0, 0, Math.fround(Math.PI * 0.5), 0);
    rt.program.actions.step_tick();
    ticksUsed += 1;
  }
  const cdAfterWait = rt.program.tables.Ships.stbd_cd[0] ?? 1;
  rt.program.actions.set_input(0, 0, 0, Math.fround(Math.PI * 0.5), BTN_FIRE_STBD);
  rt.program.actions.step_tick();
  ticksUsed += 1;
  const shotsAfterSecond = rt.program.tables.Match.total_shots[0] ?? 0;
  const broadsideCooldownPassed =
    shotsAfterFirst > 0 &&
    cdAfterFirst > 0.5 &&
    stateAfterFirst === 2 &&
    shotsDuringCd === shotsAfterFirst &&
    cdAfterWait <= 0.001 &&
    shotsAfterSecond > shotsAfterFirst;

  // 4. Ramming + Hitstop check
  resetMatch(rt.program, 42, 2);
  rt.writeCell("Environment", "storm", 0, 0.0);
  rt.writeCell("Ships", "x", 0, -10.0);
  rt.writeCell("Ships", "z", 0, 0.0);
  rt.writeCell("Ships", "yaw", 0, Math.PI * 0.5);
  rt.writeCell("Ships", "x", 1, 10.0);
  rt.writeCell("Ships", "z", 1, 0.0);
  rt.writeCell("Ships", "yaw", 1, -Math.PI * 0.5);
  rt.writeCell("Ships", "hp", 1, 10.0); // Low HP so ram sinks ship 1 -> triggers 1v1 hitstop!

  let sawRamContact = false;
  let sawRamCooldown = false;
  let sawHitstopFreeze = false;
  let tickFrozeDuringHitstop = false;
  const startEnemyHp = rt.program.tables.Ships.hp[1] ?? 10;

  for (let t = 0; t < 45; t++) {
    const prevTick = rt.program.tables.Clock.tick[0] ?? 0;
    const prevFreeze = rt.program.tables.Match.freeze_ticks[0] ?? 0;
    rt.program.actions.set_input(0, 0, 1, 0, t === 0 ? BTN_RAM_BOOST : 0);
    rt.program.actions.set_input(1, 0, -1, 0, 0);
    rt.program.actions.step_tick();
    ticksUsed += 1;

    if ((rt.program.tables.Ships.ram_cd[0] ?? 0) > 0.1) sawRamCooldown = true;
    if (prevFreeze > 0) {
      sawHitstopFreeze = true;
      if ((rt.program.tables.Clock.tick[0] ?? 0) === prevTick) tickFrozeDuringHitstop = true;
    }
    const cLen = rt.program.tables.Contacts.len;
    for (let c = 0; c < cLen; c++) {
      if ((rt.program.tables.Contacts.kind[c] ?? 0) === 1) sawRamContact = true;
    }
    if (sawHitstopFreeze && (rt.program.tables.Match.freeze_ticks[0] ?? 0) === 0) break;
  }

  const rammingPassed = sawRamCooldown && sawRamContact && (rt.program.tables.Ships.hp[1] ?? startEnemyHp) < startEnemyHp;
  const hitstopPassed = sawHitstopFreeze && tickFrozeDuringHitstop;

  return {
    passed: steeringPassed && sailDeltaPassed && broadsideCooldownPassed && rammingPassed && hitstopPassed,
    steeringDeltaRightRad: Number(steeringDeltaRightRad.toFixed(4)),
    steeringDeltaLeftRad: Number(steeringDeltaLeftRad.toFixed(4)),
    steeringSymmetryErrRad: Number(steeringSymmetryErrRad.toFixed(5)),
    inputToTurnTicks,
    turnResponseTicks,
    fullSailSpeedMs: Number(fullSail.speed.toFixed(3)),
    furledSailSpeedMs: Number(furledSail.speed.toFixed(3)),
    sailDeltaPassed,
    broadsideCooldownPassed,
    rammingPassed,
    hitstopPassed,
    ticksUsed,
  };
}
