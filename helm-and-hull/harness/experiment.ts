#!/usr/bin/env bun
// Causal Experimentation Engine: fork at tick K, apply mutation, run across seeds,
// isolate exact first divergent tick, named-column semantic diff, and causal write attribution.

import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { diffSlabs, type SlabCellDiff } from "@hull-lang/engine/core/host/slab_diff";
import { BOTS } from "./bots.ts";
import { attributeWritePhase, buildCausalAttribution } from "./experiment-attrib.ts";
import { normalizeInput, recordTape, type InputTape, type RawShipInput } from "./replay.ts";
import {
  formatSlabHash,
  loadCompiledGame,
  resetMatch,
  type HelmHullModule,
  type SimHullProgram,
} from "./sim-loader.ts";

export { attributeWritePhase };

function outcomeName(code: number): string {
  switch (code) {
    case 1: return "Victory";
    case 2: return "Defeat";
    case 3: return "Draw";
    default: return "Running";
  }
}

export interface CausalExperimentOptions {
  readonly name?: string;
  readonly mod?: HelmHullModule;
  readonly forkTick?: number;
  readonly seeds?: readonly number[];
  readonly shipCount?: number;
  readonly maxTicks?: number;
  readonly baseTape?: InputTape | ((seed: number) => InputTape);
  readonly getInput?: (prog: SimHullProgram, slot: number, tick: number) => RawShipInput;
  readonly mutate: (rt: SlabRuntime<SimHullProgram>, info: { readonly seed: number; readonly forkTick: number }) => void;
}

export async function runCausalExperiment(opts: CausalExperimentOptions) {
  const tStart = performance.now();
  const mod = opts.mod ?? (await loadCompiledGame("helm-and-hull"));
  const layout = mod.HULL_LAYOUT;
  const forkTick = Math.max(0, (opts.forkTick ?? 0) | 0);
  const staticTape = typeof opts.baseTape === "function" ? null : (opts.baseTape ?? null);
  const seeds = opts.seeds ?? (staticTape ? [staticTape.seed] : [42, 77, 101]);
  const shipCount = opts.shipCount ?? staticTape?.shipCount ?? 2;
  const maxTicks = opts.maxTicks ?? (staticTape ? staticTape.ticks.length : 1600);
  const closedLoopInput = opts.getInput ?? null;

  const seedReports = [];
  for (const seed of seeds) {
    const tapeForSeed = typeof opts.baseTape === "function"
      ? opts.baseTape(seed)
      : staticTape
        ? { ...staticTape, seed }
        : null;

    const baseRt = new SlabRuntime<SimHullProgram>(mod);
    let variantRt: SlabRuntime<SimHullProgram> | null = null;
    try {
      resetMatch(baseRt.program, seed, shipCount);

      const stepWithPolicy = (rt: SlabRuntime<SimHullProgram>, tickIdx: number): void => {
        if (tapeForSeed && tickIdx < tapeForSeed.ticks.length) {
          const frame = tapeForSeed.ticks[tickIdx] ?? [];
          for (let s = 0; s < frame.length; s++) {
            const inp = normalizeInput(frame[s]);
            rt.program.actions.set_input(s, inp.rudder, inp.sail_cmd, inp.aim_yaw, inp.buttons);
          }
        } else if (closedLoopInput) {
          for (let s = 0; s < shipCount; s++) {
            const inp = normalizeInput(closedLoopInput(rt.program, s, tickIdx));
            rt.program.actions.set_input(s, inp.rudder, inp.sail_cmd, inp.aim_yaw, inp.buttons);
          }
        }
        rt.program.actions.step_tick();
      };

      const limitTicks = tapeForSeed ? Math.max(tapeForSeed.ticks.length, maxTicks) : maxTicks;
      const clampedFork = Math.min(forkTick, limitTicks);
      for (let t = 0; t < clampedFork; t++) stepWithPolicy(baseRt, t);

      const preMutateSnap = baseRt.snapshot();
      variantRt = baseRt.fork();
      opts.mutate(variantRt, { seed, forkTick: clampedFork });
      const postMutateSnap = variantRt.snapshot();

      const mutationDiffs = diffSlabs(preMutateSnap, postMutateSnap, layout, { maxDiffs: 64 });
      const mutatedValues = new Map(mutationDiffs.map((d) => [`${d.table}.${d.row}.${d.column}`, { oldRaw: d.oldRaw, newRaw: d.newRaw }]));

      let firstDivergentTick: number | null = null;
      let firstDivergentDiffs: SlabCellDiff[] = [];
      let causalAttribution: ReturnType<typeof buildCausalAttribution> | null = null;

      const totalSteps = tapeForSeed && !closedLoopInput ? tapeForSeed.ticks.length : limitTicks;
      for (let t = clampedFork; t < totalSteps; t++) {
        const baseDone = (baseRt.program.tables.Episode.done[0] ?? 0) === 1;
        const varDone = (variantRt.program.tables.Episode.done[0] ?? 0) === 1;
        if (baseDone && varDone) break;
        if (!baseDone) stepWithPolicy(baseRt, t);
        if (!varDone) stepWithPolicy(variantRt, t);

        if (firstDivergentTick === null) {
          const allDiffs = diffSlabs(baseRt.snapshot(), variantRt.snapshot(), layout, { maxDiffs: 128 });
          const dynamicDiffs = allDiffs.filter((d) => {
            const mut = mutatedValues.get(`${d.table}.${d.row}.${d.column}`);
            return !mut || !(d.oldRaw === mut.oldRaw && d.newRaw === mut.newRaw);
          });
          if (dynamicDiffs.length > 0) {
            firstDivergentTick = t + 1;
            firstDivergentDiffs = dynamicDiffs;
            causalAttribution = buildCausalAttribution(firstDivergentTick, dynamicDiffs, baseRt, variantRt);
          }
        }
      }

      const baseOutcome = outcomeName(baseRt.program.tables.Episode.outcome[0] ?? 0);
      const variantOutcome = outcomeName(variantRt.program.tables.Episode.outcome[0] ?? 0);
      seedReports.push({
        seed,
        forkTick: clampedFork,
        baseOutcome,
        variantOutcome,
        outcomeFlipped: baseOutcome !== variantOutcome,
        baseTicks: baseRt.program.tables.Clock.tick[0] ?? 0,
        variantTicks: variantRt.program.tables.Clock.tick[0] ?? 0,
        baseSlabHash: formatSlabHash(baseRt.program.actions.hull_slab_hash()),
        variantSlabHash: formatSlabHash(variantRt.program.actions.hull_slab_hash()),
        baseDamageDealt: Number((baseRt.program.tables.Episode.damage_dealt[0] ?? 0).toFixed(2)),
        variantDamageDealt: Number((variantRt.program.tables.Episode.damage_dealt[0] ?? 0).toFixed(2)),
        mutationDiffs,
        firstDivergentTick,
        semanticDiff: firstDivergentDiffs,
        causalAttribution,
      });
    } finally {
      baseRt.dispose();
      variantRt?.dispose();
    }
  }

  const flips = seedReports.filter((r) => r.outcomeFlipped).length;
  const divTicks = seedReports.map((r) => r.firstDivergentTick).filter((t): t is number => t !== null);
  const avgDivTick = divTicks.length > 0 ? divTicks.reduce((a, b) => a + b, 0) / divTicks.length : null;

  return {
    name: opts.name ?? "causal_experiment",
    layoutHash: layout.layoutHash,
    forkTick,
    seedsTested: seeds.length,
    outcomeFlips: flips,
    flipRate: Number((flips / Math.max(1, seeds.length)).toFixed(3)),
    avgFirstDivergentTick: avgDivTick !== null ? Number(avgDivTick.toFixed(1)) : null,
    wallTimeMs: Number((performance.now() - tStart).toFixed(2)),
    results: seedReports,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const mod = await loadCompiledGame("helm-and-hull");
  const exp1 = await runCausalExperiment({
    name: "nerf_team0_ship_def_balance",
    mod,
    forkTick: 10,
    seeds: [42, 77, 101],
    shipCount: 2,
    maxTicks: 1600,
    getInput: (prog, slot, tick) =>
      slot === 0 ? BOTS.AggroBroadside(prog, slot, tick) : BOTS.KiteSniper(prog, slot, tick),
    mutate: (rt) => {
      for (const col of ["max_hp", "section_hp", "max_speed", "accel", "heel_factor", "half_len", "half_beam", "radius", "broadside_count"]) {
        rt.writeCell("ShipDefs", col, 3, rt.readCell("ShipDefs", col, 0).raw);
      }
      rt.writeCell("ShipDefs", "turn_rate", 3, 0.55);
      rt.writeCell("ShipDefs", "cannon_def_id", 3, 3);
      for (const col of ["muzzle_speed", "reload_sec", "spread_rad", "elev_vy", "recoil_heel"]) {
        rt.writeCell("CannonDefs", col, 3, rt.readCell("CannonDefs", col, 0).raw);
      }
      rt.writeCell("CannonDefs", "damage", 3, 4.0);
      rt.writeCell("Ships", "def_id", 0, 3);
    },
  });

  const tape = recordTape(mod, {
    seed: 42,
    shipCount: 2,
    maxTicks: 240,
    getInput: (prog, slot, tick) => (slot === 0 ? BOTS.AggroBroadside(prog, slot, tick) : BOTS.Idle(prog, slot, tick)),
  });
  const exp2 = await runCausalExperiment({
    name: "fixed_tape_turn_rate_intervention",
    mod,
    baseTape: tape,
    forkTick: 15,
    seeds: [42],
    mutate: (rt) => { rt.writeCell("ShipDefs", "turn_rate", 0, 1.85); },
  });

  if (process.argv.includes("--json")) {
    console.log(JSON.stringify({ experiments: [exp1, exp2] }, null, 2));
  } else {
    for (const exp of [exp1, exp2]) {
      console.log(`EXPERIMENT [${exp.name}] seeds=${exp.seedsTested} flips=${exp.outcomeFlips}/${exp.seedsTested} avgFirstDivTick=${exp.avgFirstDivergentTick} wall=${exp.wallTimeMs}ms`);
      for (const r of exp.results) {
        console.log(`  seed=${r.seed}: ${r.baseOutcome} -> ${r.variantOutcome} (flipped=${r.outcomeFlipped}) | firstDivTick=${r.firstDivergentTick} | ${r.causalAttribution?.summary ?? "none"}`);
      }
    }
  }
  const ok = exp1.outcomeFlips > 0 && exp1.avgFirstDivergentTick !== null && exp2.avgFirstDivergentTick !== null;
  process.exit(ok ? 0 : 1);
}
