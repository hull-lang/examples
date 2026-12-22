#!/usr/bin/env bun
// Deterministic playtest bot suite, P1-12 mechanics probes, enum coverage,
// CaptureEnvelope v2 replay round-trip, and telemetry output (`harness/telemetry.json`).

import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { BOTS, type BotName } from "./bots.ts";
import {
  auditSpatialClearance,
  checkFiniteAndBounds,
  runFeelAndMechanicsAudit,
  type MechanicsAuditResult,
  type SpatialClearanceAudit,
} from "./playtest-checks.ts";
import { runPlaytestParityAudit } from "./playtest-parity.ts";
import {
  ENGINE_ROOT,
  loadCompiledGame,
  resetMatch,
  type HelmHullModule,
  type SimHullProgram,
} from "./sim-loader.ts";

export { auditSpatialClearance, BOTS, ENGINE_ROOT };

const THIS_DIR = dirname(fileURLToPath(import.meta.url));

interface PlaytestScenario {
  readonly id: string;
  readonly seed: number;
  readonly shipCount: number;
  readonly maxTicks: number;
  readonly team0?: BotName;
  readonly team1?: BotName;
  readonly matchMaxTicksOverride?: number;
  readonly mixedFleet?: boolean;
}

function outcomeLabel(code: number): string {
  switch (code) {
    case 1: return "Victory";
    case 2: return "Defeat";
    case 3: return "Draw";
    default: return "Running";
  }
}

export interface PlaytestOptions {
  readonly mod?: HelmHullModule;
  readonly writeTelemetry?: boolean;
  readonly telemetryPath?: string;
}

export async function runPlaytestSuite(opts: PlaytestOptions = {}) {
  const mod = opts.mod ?? (await loadCompiledGame("helm-and-hull"));
  const layout = mod.HULL_LAYOUT;
  const rt = new SlabRuntime<SimHullProgram>(mod);

  const enumSets = {
    MatchPhase: new Set<string>(),
    SectionState: new Set<string>(),
    SailState: new Set<string>(),
    CannonState: new Set<string>(),
    ShipStatus: new Set<string>(),
  };

  const recordEnums = (prog: SimHullProgram, prevShots: number): void => {
    const mp = layout.enums.MatchPhase[prog.tables.Match.state[0] ?? 0];
    if (mp) enumSets.MatchPhase.add(mp);
    const ships = prog.tables.Ships;
    for (let i = 0; i < Math.min(ships.len, 32); i++) {
      const s = (ships.order[i] ?? 0) & 31;
      const sail = layout.enums.SailState[ships.sail[s] ?? 0];
      const pc = layout.enums.CannonState[ships.port_cannon[s] ?? 0];
      const sc = layout.enums.CannonState[ships.stbd_cannon[s] ?? 0];
      const st = layout.enums.ShipStatus[ships.status[s] ?? 0];
      if (sail) enumSets.SailState.add(sail);
      if (pc) enumSets.CannonState.add(pc);
      if (sc) enumSets.CannonState.add(sc);
      if (st) enumSets.ShipStatus.add(st);
    }
    const hs = prog.tables.HullSections;
    for (let i = 0; i < Math.min(hs.len, 256); i++) {
      const ss = layout.enums.SectionState[hs.state[i] ?? 0];
      if (ss) enumSets.SectionState.add(ss);
    }
    if ((prog.tables.Match.total_shots[0] ?? 0) > prevShots) enumSets.CannonState.add("Firing");
  };

  let totalTicks = 0;
  let activeShipTicks = 0;
  let stuckShipTicks = 0;
  let totalShots = 0;
  let totalHits = 0;
  let totalWaveSlams = 0;
  let peakHeelRad = 0;
  let zeroNaN = true;

  const scenarios: readonly PlaytestScenario[] = [
    { id: "1v1_aggro_vs_idle", seed: 42, shipCount: 2, maxTicks: 1500, team0: "AggroBroadside", team1: "Idle" },
    { id: "1v1_idle_vs_aggro", seed: 43, shipCount: 2, maxTicks: 1500, team0: "Idle", team1: "AggroBroadside" },
    { id: "1v1_scripted_vs_kite", seed: 77, shipCount: 2, maxTicks: 1800, team0: "Scripted", team1: "KiteSniper" },
    { id: "1v1_rammer_vs_kite", seed: 101, shipCount: 2, maxTicks: 1200, team0: "Rammer", team1: "KiteSniper" },
    { id: "1v1_fuzz_vs_fuzz", seed: 202, shipCount: 2, maxTicks: 420, team0: "FuzzChaos", team1: "FuzzChaos" },
    { id: "1v1_draw_timeout", seed: 303, shipCount: 2, maxTicks: 80, matchMaxTicksOverride: 60, team0: "Idle", team1: "Idle" },
    { id: "16v16_fleet_mixed", seed: 1337, shipCount: 32, maxTicks: 240, mixedFleet: true },
  ];

  const scenarioResults: {
    id: string;
    seed: number;
    shipCount: number;
    ticks: number;
    done: boolean;
    outcome: string;
    shots: number;
    hits: number;
    waveSlams: number;
    debris: number;
    wallMs: number;
  }[] = [];
  const clearanceAudits: SpatialClearanceAudit[] = [];

  const suiteStart = performance.now();
  try {
    const mechanicsAudit: MechanicsAuditResult = runFeelAndMechanicsAudit(rt);
    totalTicks += mechanicsAudit.ticksUsed;

    const fleetTeam0: readonly BotName[] = ["Scripted", "Rammer", "AggroBroadside", "FuzzChaos"];
    const fleetTeam1: readonly BotName[] = ["KiteSniper", "Scripted", "AggroBroadside", "Idle"];

    for (const sc of scenarios) {
      const scStart = performance.now();
      resetMatch(rt.program, sc.seed, sc.shipCount);
      if (sc.matchMaxTicksOverride !== undefined) rt.writeCell("Match", "max_ticks", 0, sc.matchMaxTicksOverride);
      if (sc.id === "1v1_aggro_vs_idle" || sc.id === "16v16_fleet_mixed") {
        clearanceAudits.push(auditSpatialClearance(rt, sc.shipCount));
      }

      const half = Math.floor(sc.shipCount / 2);
      let ticksRan = 0;

      for (let t = 0; t < sc.maxTicks; t++) {
        const prevShots = rt.program.tables.Match.total_shots[0] ?? 0;
        for (let s = 0; s < sc.shipCount; s++) {
          const botName: BotName = sc.mixedFleet
            ? (s < half ? fleetTeam0[s % fleetTeam0.length] : fleetTeam1[(s - half) % fleetTeam1.length]) ?? "Scripted"
            : (s < half ? sc.team0 : sc.team1) ?? "Scripted";
          const inp = BOTS[botName](rt.program, s, t);
          rt.program.actions.set_input(s, Math.fround(inp.rudder), inp.sail_cmd | 0, Math.fround(inp.aim_yaw), inp.buttons >>> 0);
        }

        rt.program.actions.step_tick();
        ticksRan += 1;
        totalTicks += 1;
        recordEnums(rt.program, prevShots);

        const ships = rt.program.tables.Ships;
        for (let i = 0; i < Math.min(ships.len, 32); i++) {
          const s = (ships.order[i] ?? 0) & 31;
          if ((ships.status[s] ?? 2) === 0) {
            const absHeel = Math.abs(ships.heel[s] ?? 0);
            if (absHeel > peakHeelRad) peakHeelRad = absHeel;
            if ((ships.sail[s] ?? 0) !== 0) {
              activeShipTicks += 1;
              if (Math.hypot(ships.vx[s] ?? 0, ships.vz[s] ?? 0) < 0.5) stuckShipTicks += 1;
            }
          }
        }

        if ((t & 31) === 0 && !checkFiniteAndBounds(rt.program)) zeroNaN = false;
        if ((rt.program.tables.Episode.done[0] ?? 0) === 1) {
          if (sc.id === "1v1_aggro_vs_idle") {
            for (let extra = 0; extra < 280; extra++) {
              const pShots = rt.program.tables.Match.total_shots[0] ?? 0;
              rt.program.actions.step_tick();
              ticksRan += 1;
              totalTicks += 1;
              recordEnums(rt.program, pShots);
              if ((rt.program.tables.Ships.status[1] ?? 0) === 2) break;
            }
          }
          break;
        }
      }

      if (!checkFiniteAndBounds(rt.program)) zeroNaN = false;
      const scShots = rt.program.tables.Match.total_shots[0] ?? 0;
      const scHits = rt.program.tables.Match.broadside_hits[0] ?? 0;
      const scSlams = rt.program.tables.Match.wave_slam_count[0] ?? 0;
      totalShots += scShots;
      totalHits += scHits;
      totalWaveSlams += scSlams;

      scenarioResults.push({
        id: sc.id,
        seed: sc.seed,
        shipCount: sc.shipCount,
        ticks: ticksRan,
        done: (rt.program.tables.Episode.done[0] ?? 0) === 1,
        outcome: outcomeLabel(rt.program.tables.Episode.outcome[0] ?? 0),
        shots: scShots,
        hits: scHits,
        waveSlams: scSlams,
        debris: rt.program.tables.Match.debris_spawned[0] ?? 0,
        wallMs: Number((performance.now() - scStart).toFixed(3)),
      });
    }

    if (totalTicks < 3100) {
      const remaining = 3100 - totalTicks;
      resetMatch(rt.program, 505, 2);
      for (let t = 0; t < remaining; t++) {
        const i0 = BOTS.Scripted(rt.program, 0, t);
        const i1 = BOTS.KiteSniper(rt.program, 1, t);
        rt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
        rt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
        rt.program.actions.step_tick();
        totalTicks += 1;
        if ((rt.program.tables.Episode.done[0] ?? 0) === 1) resetMatch(rt.program, 506 + t, 2);
      }
    }

    const parity = runPlaytestParityAudit(mod, rt);
    totalTicks += parity.ticksUsed;

    const wallTimeMs = performance.now() - suiteStart;
    const buildEnumReport = (name: keyof typeof enumSets) => {
      const all = [...layout.enums[name]];
      const hit = [...enumSets[name]];
      return { covered: hit, total: all.length, ratio: Number((hit.length / Math.max(1, all.length)).toFixed(3)), missing: all.filter((v) => !enumSets[name].has(v)) };
    };

    const telemetry = {
      schemaVersion: 2,
      layoutHash: layout.layoutHash,
      botArchetypes: Object.keys(BOTS),
      totalTicks,
      wallTimeMs: Number(wallTimeMs.toFixed(2)),
      realTimeFactor: Number(((totalTicks / 60) / (wallTimeMs / 1000)).toFixed(1)),
      reachability: {
        victory: scenarioResults.some((s) => s.outcome === "Victory"),
        defeat: scenarioResults.some((s) => s.outcome === "Defeat"),
        draw: scenarioResults.some((s) => s.outcome === "Draw"),
      },
      stuckFramePct: Number(((stuckShipTicks / Math.max(1, activeShipTicks)) * 100).toFixed(3)),
      spatialClearanceAudit: {
        passed: clearanceAudits.every((a) => a.passed),
        minClearance: Number(Math.min(...clearanceAudits.map((a) => a.minClearance)).toFixed(3)),
        shipRadius: Number(Math.max(...clearanceAudits.map((a) => a.shipRadius)).toFixed(3)),
        audits: clearanceAudits,
      },
      enumCoverage: {
        MatchPhase: buildEnumReport("MatchPhase"),
        SectionState: buildEnumReport("SectionState"),
        SailState: buildEnumReport("SailState"),
        CannonState: buildEnumReport("CannonState"),
        ShipStatus: buildEnumReport("ShipStatus"),
      },
      bitExactness: {
        saveLoadBitExact: parity.saveLoadBitExact,
        respawnResetBitExact: parity.respawnResetBitExact,
        captureEnvelopeV2Verified: parity.captureEnvelopeV2Verified,
        zeroNaN,
      },
      mechanicsAudit,
      feelMetrics: {
        input_to_turn_ticks: mechanicsAudit.inputToTurnTicks,
        turn_response_ticks: mechanicsAudit.turnResponseTicks,
        peak_heel_deg: Number(((peakHeelRad * 180) / Math.PI).toFixed(2)),
        broadside_accuracy: Number((totalHits / Math.max(1, totalShots)).toFixed(4)),
        wave_slam_count: totalWaveSlams,
      },
      scenarios: scenarioResults,
    };

    if (opts.writeTelemetry) {
      writeFileSync(opts.telemetryPath ?? resolve(THIS_DIR, "telemetry.json"), `${JSON.stringify(telemetry, null, 2)}\n`, "utf8");
    }
    return telemetry;
  } finally {
    rt.dispose();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const t = await runPlaytestSuite({ writeTelemetry: true });
  if (process.argv.includes("--json")) {
    console.log(JSON.stringify(t, null, 2));
  } else {
    console.log(`PLAYTEST | ticks=${t.totalTicks} | wall=${t.wallTimeMs}ms | RTF=${t.realTimeFactor}x | stuck=${t.stuckFramePct}%`);
    console.log(`  mechanics(P1-12): passed=${t.mechanicsAudit.passed} steerR=${t.mechanicsAudit.steeringDeltaRightRad}rad steerL=${t.mechanicsAudit.steeringDeltaLeftRad}rad symErr=${t.mechanicsAudit.steeringSymmetryErrRad} sailDelta=${t.mechanicsAudit.sailDeltaPassed} cd=${t.mechanicsAudit.broadsideCooldownPassed} ram=${t.mechanicsAudit.rammingPassed} hitstop=${t.mechanicsAudit.hitstopPassed}`);
    console.log(`  reachability: victory=${t.reachability.victory} defeat=${t.reachability.defeat} draw=${t.reachability.draw}`);
    console.log(`  clearance: passed=${t.spatialClearanceAudit.passed} min=${t.spatialClearanceAudit.minClearance}m > r=${t.spatialClearanceAudit.shipRadius}m`);
    console.log(`  bitExact: saveLoad=${t.bitExactness.saveLoadBitExact} respawn=${t.bitExactness.respawnResetBitExact} captureV2=${t.bitExactness.captureEnvelopeV2Verified} zeroNaN=${t.bitExactness.zeroNaN}`);
  }
  const ok =
    t.totalTicks >= 3000 &&
    t.mechanicsAudit.passed &&
    t.reachability.victory &&
    t.reachability.defeat &&
    t.reachability.draw &&
    t.spatialClearanceAudit.passed &&
    t.bitExactness.saveLoadBitExact &&
    t.bitExactness.respawnResetBitExact &&
    t.bitExactness.captureEnvelopeV2Verified &&
    t.bitExactness.zeroNaN;
  process.exit(ok ? 0 : 1);
}
