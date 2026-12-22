#!/usr/bin/env bun
// 5 Mandatory Planted-Bug Negative Oracles:
// Executes deliberate faults ONLY on isolated in-memory / scratch copies (NEVER mutating
// production code) and verifies every oracle catches its fault cleanly while baseline passes.

import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { diffSlabs } from "@hull-lang/engine/core/host/slab_diff";
import { BOTS } from "./bots.ts";
import { runCausalExperiment } from "./experiment.ts";
import { compileFaultedSimVariant } from "./fault-compiler.ts";
import { auditSpatialClearance } from "./playtest-checks.ts";
import { recordTape } from "./replay.ts";
import { runWithRollback } from "./rollback.ts";
import { loadCompiledGame, resetMatch, type HelmHullModule, type SimHullProgram } from "./sim-loader.ts";

interface FaultResult {
  readonly id: string;
  readonly name: string;
  readonly baselinePassed: boolean;
  readonly faultCaught: boolean;
  readonly details: Readonly<Record<string, unknown>>;
  readonly wallMs: number;
}

/** Fault 1: Stale Handle(Ships) read -> caught by real Wasm generational trap + safeStep mid-tick rollback. */
async function runFault1StaleHandle(baseMod: HelmHullModule): Promise<FaultResult> {
  const t0 = performance.now();
  const baseRt = new SlabRuntime<SimHullProgram>(baseMod);
  let baselinePassed = false;
  try {
    resetMatch(baseRt.program, 42, 4);
    const staleHandle = baseRt.program.actions.get_ship_handle(3) >>> 0;
    resetMatch(baseRt.program, 42, 2);
    baseRt.writeCell("Ships", "target_h", 0, staleHandle);
    const baseStep = baseRt.safeStep((p) => p.actions.step_tick(), "step_tick");
    baselinePassed = baseStep.ok && baseRt.readTick() === 1;
  } finally {
    baseRt.dispose();
  }

  const variant = await compileFaultedSimVariant(
    "stale-handle",
    "sim/decide.hull",
    (src) =>
      src.replace(
        "Ships.target_h[slot] = pick_nearest_enemy_handle(slot)",
        "let cur_t = Ships.target_h[slot]\n    if cur_t != u32(0) {\n      if not is_ship_active(Ships.status[cur_t]) {\n        Ships.target_h[slot] = pick_nearest_enemy_handle(slot)\n      }\n    } else {\n      Ships.target_h[slot] = pick_nearest_enemy_handle(slot)\n    }",
      ),
  );

  try {
    const faultRt = new SlabRuntime<SimHullProgram>(variant.mod);
    try {
      resetMatch(faultRt.program, 42, 4);
      const staleHandle = faultRt.program.actions.get_ship_handle(3) >>> 0;
      resetMatch(faultRt.program, 42, 2);
      faultRt.writeCell("Ships", "port_cd", 0, 1.0);
      faultRt.writeCell("Ships", "target_h", 0, staleHandle);

      const preTickSnap = faultRt.snapshot();
      const stepRes = faultRt.safeStep((p) => p.actions.step_tick(), "step_tick");
      const postTrapSnap = faultRt.snapshot();
      const residualDiffs = diffSlabs(preTickSnap, postTrapSnap, variant.mod.HULL_LAYOUT, { maxDiffs: 16 });
      const faultCaught = !stepRes.ok && stepRes.trap.isWasmTrap && residualDiffs.length === 0 && faultRt.readTick() === 0;

      return {
        id: "fault_1_stale_handle",
        name: "Stale Handle(T) read -> Wasm generation trap + safeStep mid-tick rollback",
        baselinePassed,
        faultCaught,
        details: { trap: stepRes.ok ? null : stepRes.trap, rolledBackCleanly: residualDiffs.length === 0, postTrapTick: faultRt.readTick() },
        wallMs: Number((performance.now() - t0).toFixed(2)),
      };
    } finally {
      faultRt.dispose();
    }
  } finally {
    variant.cleanup();
  }
}

/** Fault 2: Dropped cannon-hit event -> caught by AggroBroadside win/damage oracle & causal diff. */
async function runFault2DroppedCannonHit(baseMod: HelmHullModule): Promise<FaultResult> {
  const t0 = performance.now();
  const runAggroVsIdle = (mod: HelmHullModule, maxTicks = 900) => {
    const rt = new SlabRuntime<SimHullProgram>(mod);
    try {
      resetMatch(rt.program, 42, 2);
      for (let t = 0; t < maxTicks; t++) {
        const i0 = BOTS.AggroBroadside(rt.program, 0, t);
        const i1 = BOTS.Idle(rt.program, 1, t);
        rt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
        rt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
        rt.program.actions.step_tick();
        if ((rt.program.tables.Episode.done[0] ?? 0) === 1) break;
      }
      return {
        outcome: rt.program.tables.Episode.outcome[0] ?? 0,
        shots: rt.program.tables.Match.total_shots[0] ?? 0,
        hits: rt.program.tables.Match.broadside_hits[0] ?? 0,
        damageDealt: rt.program.tables.Episode.damage_dealt[0] ?? 0,
      };
    } finally {
      rt.dispose();
    }
  };

  const baseRes = runAggroVsIdle(baseMod);
  const baselinePassed = baseRes.outcome === 1 && baseRes.hits > 0 && baseRes.damageDealt > 0;

  const variant = await compileFaultedSimVariant(
    "dropped-cannon-hit",
    "sim/contacts.hull",
    (src) =>
      src.replace(
        "} else if kind == u32(4) and a >= 0 and a < 256 and b >= 0 and b < 32 {",
        "} else if kind == u32(999) and a >= 0 and a < 256 and b >= 0 and b < 32 {",
      ),
  );

  try {
    const faultRes = runAggroVsIdle(variant.mod);
    const causal = await runCausalExperiment({
      name: "dropped_cannon_damage_causal",
      mod: baseMod,
      forkTick: 0,
      seeds: [42],
      shipCount: 2,
      maxTicks: 700,
      getInput: (prog, slot, tick) => (slot === 0 ? BOTS.AggroBroadside(prog, slot, tick) : BOTS.Idle(prog, slot, tick)),
      mutate: (rt) => { rt.writeCell("CannonDefs", "damage", 0, 0.0); },
    });
    const entry = causal.results[0];
    const faultCaught =
      faultRes.shots > 0 && faultRes.hits === 0 && faultRes.outcome !== 1 &&
      entry !== undefined && entry.firstDivergentTick !== null && entry.outcomeFlipped;

    return {
      id: "fault_2_dropped_cannon_hit",
      name: "Dropped cannon-hit event -> caught by AggroBroadside damage/win oracle & causal diff",
      baselinePassed,
      faultCaught,
      details: { baseline: baseRes, faulted: faultRes, causalFirstDiv: entry?.firstDivergentTick ?? null },
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  } finally {
    variant.cleanup();
  }
}

/** Fault 3: Cannonball hull tunneling (un-swept point check) -> caught by ballistic raycast oracle. */
async function runFault3Tunneling(baseMod: HelmHullModule): Promise<FaultResult> {
  const t0 = performance.now();
  const runProbe = (mod: HelmHullModule) => {
    const rt = new SlabRuntime<SimHullProgram>(mod);
    try {
      resetMatch(rt.program, 42, 2);
      rt.writeCell("Environment", "storm", 0, 0.0);
      rt.writeCell("Ships", "x", 0, -16.0);
      rt.writeCell("Ships", "y", 0, 0.5);
      rt.writeCell("Ships", "z", 0, 0.0);
      rt.writeCell("Ships", "yaw", 0, 0.0);
      rt.writeCell("Ships", "vx", 0, 0.0);
      rt.writeCell("Ships", "vz", 0, 0.0);
      rt.writeCell("Ships", "x", 1, 11.4);
      rt.writeCell("Ships", "y", 1, 0.5);
      rt.writeCell("Ships", "z", 1, 0.0);
      rt.writeCell("Ships", "yaw", 1, 0.0);
      rt.writeCell("Ships", "vx", 1, 0.0);
      rt.writeCell("Ships", "vz", 1, 0.0);
      rt.writeCell("CannonDefs", "muzzle_speed", 0, 420.0);
      rt.writeCell("CannonDefs", "spread_rad", 0, 0.0);
      rt.writeCell("CannonDefs", "elev_vy", 0, 1.5);

      rt.program.actions.set_input(0, 0, -1, Math.fround(Math.PI * 0.5), 0);
      rt.program.actions.set_input(1, 0, -1, 0, 0);
      rt.program.actions.step_tick();
      rt.program.actions.set_input(0, 0, -1, Math.fround(Math.PI * 0.5), 2);
      for (let t = 0; t < 12; t++) {
        rt.program.actions.step_tick();
        rt.program.actions.set_input(0, 0, -1, Math.fround(Math.PI * 0.5), 0);
      }
      return {
        shots: rt.program.tables.Match.total_shots[0] ?? 0,
        hits: rt.program.tables.Match.broadside_hits[0] ?? 0,
        enemyHp: rt.program.tables.Ships.hp[1] ?? 0,
        maxHp: rt.program.tables.Ships.max_hp[1] ?? 0,
      };
    } finally {
      rt.dispose();
    }
  };

  const baseProbe = runProbe(baseMod);
  const baselinePassed = baseProbe.shots > 0 && baseProbe.hits > 0 && baseProbe.enemyHp < baseProbe.maxHp;

  const variant = await compileFaultedSimVariant(
    "ballistic-tunneling",
    "sim/projectiles.hull",
    (src) =>
      src.replace(
        "let ox = Projectiles.prev_x[ps]\n    let oy = Projectiles.prev_y[ps]\n    let oz = Projectiles.prev_z[ps]\n    let nx = Projectiles.x[ps]\n    let ny = Projectiles.y[ps]\n    let nz = Projectiles.z[ps]\n    let dx = nx - ox\n    let dy = ny - oy\n    let dz = nz - oz",
        "let nx = Projectiles.x[ps]\n    let ny = Projectiles.y[ps]\n    let nz = Projectiles.z[ps]\n    let ox = nx\n    let oy = ny\n    let oz = nz\n    let dx = 0.01\n    let dy = 0.0\n    let dz = 0.01",
      ),
  );

  try {
    const faultProbe = runProbe(variant.mod);
    const faultCaught = faultProbe.shots > 0 && faultProbe.hits === 0 && faultProbe.enemyHp === faultProbe.maxHp;
    return {
      id: "fault_3_cannonball_tunneling",
      name: "Cannonball hull tunneling (un-swept point check) -> caught by ballistic raycast oracle",
      baselinePassed,
      faultCaught,
      details: { baseline: baseProbe, faulted: faultProbe },
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  } finally {
    variant.cleanup();
  }
}

/** Fault 4: Unwinnable softlock & blocked spawn clearance. */
async function runFault4ClearanceAndSoftlock(baseMod: HelmHullModule): Promise<FaultResult> {
  const t0 = performance.now();
  const rt = new SlabRuntime<SimHullProgram>(baseMod);
  try {
    resetMatch(rt.program, 42, 2);
    const baseClr = auditSpatialClearance(rt, 2);
    const baselinePassed = baseClr.passed && baseClr.minClearance > baseClr.shipRadius;

    const rockRt = rt.fork();
    let clearanceFaultCaught = false;
    try {
      const rockColIdx = rockRt.program.tables.Obstacles.collider_idx[0] ?? 0;
      rockRt.writeCell("Colliders", "pos_x", rockColIdx, -30.0);
      rockRt.writeCell("Colliders", "pos_z", rockColIdx, 0.0);
      rockRt.writeCell("Colliders", "radius", rockColIdx, 12.0);
      const faultClr = auditSpatialClearance(rockRt, 2);
      clearanceFaultCaught = !faultClr.passed && faultClr.minClearance < 0;
    } finally {
      rockRt.dispose();
    }

    const softRt = rt.fork();
    let softlockCaught = false;
    try {
      softRt.writeCell("CannonDefs", "damage", 0, 0.0);
      softRt.writeCell("Match", "max_ticks", 0, 500);
      for (let t = 0; t < 500; t++) {
        const i0 = BOTS.AggroBroadside(softRt.program, 0, t);
        const i1 = BOTS.Idle(softRt.program, 1, t);
        softRt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
        softRt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
        softRt.program.actions.step_tick();
        if ((softRt.program.tables.Episode.done[0] ?? 0) === 1) break;
      }
      softlockCaught = (softRt.program.tables.Episode.outcome[0] ?? 0) !== 1 && (softRt.program.tables.Episode.progress[0] ?? 1) === 0;
    } finally {
      softRt.dispose();
    }

    return {
      id: "fault_4_softlock_and_clearance",
      name: "Unwinnable softlock / blocked spawn clearance -> caught by clearance_at & Goal-Seeker oracle",
      baselinePassed,
      faultCaught: clearanceFaultCaught && softlockCaught,
      details: { clearanceFaultCaught, softlockCaught },
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  } finally {
    rt.dispose();
  }
}

/** Fault 5: Rollback desync / host jitter -> caught by 5-tick rollback parity & diffSlabs locator. */
async function runFault5RollbackDesync(baseMod: HelmHullModule): Promise<FaultResult> {
  const t0 = performance.now();
  const tape = recordTape(baseMod, {
    seed: 2026,
    shipCount: 2,
    maxTicks: 120,
    stopOnDone: false,
    getInput: (_prog, slot, tick) =>
      slot === 0
        ? { rudder: Math.fround(Math.sin(tick * 0.09) * 0.85), sail_cmd: tick % 60 < 40 ? 1 : -1, aim_yaw: Math.fround(Math.cos(tick * 0.05) * 2.5), buttons: tick % 17 === 0 ? 2 : tick % 23 === 0 ? 1 : 0 }
        : { rudder: Math.fround(Math.cos(tick * 0.11) * 0.9), sail_cmd: tick % 45 < 30 ? 1 : 0, aim_yaw: Math.fround(Math.sin(tick * 0.07) * 2.8), buttons: tick % 19 === 0 ? 1 : tick % 29 === 0 ? 4 : 0 },
  });

  const baseRb = runWithRollback(baseMod, tape, 5);
  const baselinePassed = baseRb.bitExact && baseRb.rollbacks > 10 && baseRb.byteDiffCount === 0;

  const FAULT_TICK = 40;
  let injected = false;
  const faultRb = runWithRollback(baseMod, tape, 5, {
    recordTickSnapshots: true,
    injectRollbackFault: (tickIdx, rbRt, isResim) => {
      if (isResim && tickIdx === FAULT_TICK) {
        injected = true;
        rbRt.writeCell("Ships", "x", 0, rbRt.readCell("Ships", "x", 0).raw + 0.375);
      }
    },
  });

  const localized = faultRb.firstDivergentDiffs.some((d) => d.table === "Ships" && d.row === 0 && d.column === "x");
  const faultCaught = injected && !faultRb.bitExact && faultRb.refSlabHash !== faultRb.rbSlabHash && faultRb.firstDivergentTick === FAULT_TICK + 1 && localized;

  return {
    id: "fault_5_rollback_desync",
    name: "Rollback desync / host jitter -> caught by 5-tick rollback parity & diffSlabs tick+column locator",
    baselinePassed,
    faultCaught,
    details: { baselineRollbacks: baseRb.rollbacks, detectedFirstDiv: faultRb.firstDivergentTick, localized },
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}

export async function runPlantedFaultOracles(opts: { readonly mod?: HelmHullModule } = {}) {
  const tStart = performance.now();
  const baseMod = opts.mod ?? (await loadCompiledGame("helm-and-hull"));
  const results = [
    await runFault1StaleHandle(baseMod),
    await runFault2DroppedCannonHit(baseMod),
    await runFault3Tunneling(baseMod),
    await runFault4ClearanceAndSoftlock(baseMod),
    await runFault5RollbackDesync(baseMod),
  ];
  const ok = results.every((r) => r.baselinePassed && r.faultCaught);
  return { ok, totalOracles: results.length, caughtCount: results.filter((r) => r.faultCaught).length, wallTimeMs: Number((performance.now() - tStart).toFixed(2)), results };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const report = await runPlantedFaultOracles();
  if (process.argv.includes("--json")) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(`PLANTED-FAULTS ${report.ok ? "PASS" : "FAIL"} | caught=${report.caughtCount}/${report.totalOracles} | wall=${report.wallTimeMs}ms`);
    for (const r of report.results) {
      console.log(`  [${r.baselinePassed && r.faultCaught ? "CAUGHT" : "MISSED"}] ${r.id} (${r.wallMs}ms): ${r.name}`);
    }
  }
  process.exit(report.ok ? 0 : 1);
}
