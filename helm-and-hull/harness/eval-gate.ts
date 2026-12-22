#!/usr/bin/env bun
// Wave 5 Balance Gate (40-seed counterbalanced Scripted vs Scripted in 1v1 & 16v16)
// and 100-seed held-out Wasm SIMD128 validation for `goal_captain.bin` & `curiosity_explorer.bin`.

import { readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { decodeWeightsBinary } from "@hull-lang/engine/parts/nn/weights";
import { runCuriosityEpisodeWasm } from "./rollout-curiosity.ts";
import { summarizeGoalEpisodes } from "./rollout-goal.ts";
import {
  BALANCE_GATE_SEEDS_40,
  createWasmRolloutScratch,
  HELDOUT_CURIOSITY_SEEDS_20,
  HELDOUT_GOAL_SEEDS_100,
  type CuriosityScenario,
  type GoalScenario,
} from "./rollout-shared.ts";
import { assertMlpSimd128, ENGINE_ROOT, loadCompiledGame, loadCompiledMlp } from "./sim-loader.ts";
import { NnWorkerPool } from "./worker-pool.ts";

export interface BalanceGateSideSummary {
  readonly seeds: number;
  readonly westWins: number;
  readonly eastWins: number;
  readonly draws: number;
  readonly unfinished: number;
  readonly westWinRate: number;
  readonly eastWinRate: number;
  readonly sideDiffPct: number;
  readonly nanOob: number;
  readonly softLocks: number;
  readonly passed: boolean;
}

export interface BalanceGateReport {
  readonly passed: boolean;
  readonly duel1v1: BalanceGateSideSummary;
  readonly fleet16v16: BalanceGateSideSummary;
  readonly wallMs: number;
}

export async function runSideSwapBalanceGate(workers = Math.min(10, availableParallelism())): Promise<BalanceGateReport> {
  const t0 = performance.now();
  const pool = new NnWorkerPool(workers);
  await pool.start();
  try {
    const duelScenarios: GoalScenario[] = BALANCE_GATE_SEEDS_40.map((seed) => ({
      seed,
      shipCount: 2,
      candidateTeam: 0,
      opponent: "Scripted",
      maxTicks: 3600,
    }));
    const fleetScenarios: GoalScenario[] = BALANCE_GATE_SEEDS_40.map((seed) => ({
      seed,
      shipCount: 32,
      candidateTeam: 0,
      opponent: "Scripted",
      maxTicks: 5400,
    }));

    const duelEps = await pool.evalGoalBatch(null, duelScenarios, "Scripted");
    const fleetEps = await pool.evalGoalBatch(null, fleetScenarios, "Scripted");

    const summarizeSide = (eps: typeof duelEps): BalanceGateSideSummary => {
      let westWins = 0, eastWins = 0, draws = 0, unfinished = 0, nanOob = 0, softLocks = 0;
      for (const r of eps) {
        if (r.westWon) westWins += 1;
        else if (r.eastWon) eastWins += 1;
        else if (r.unfinished) unfinished += 1;
        else draws += 1;
        if (r.nanOrOob) nanOob += 1;
        if (r.softLock) softLocks += 1;
      }
      const n = Math.max(1, eps.length);
      const westWinRate = Number((westWins / n).toFixed(4));
      const eastWinRate = Number((eastWins / n).toFixed(4));
      const sideDiffPct = Number((Math.abs(westWinRate - eastWinRate) * 100).toFixed(2));
      return {
        seeds: eps.length,
        westWins,
        eastWins,
        draws,
        unfinished,
        westWinRate,
        eastWinRate,
        sideDiffPct,
        nanOob,
        softLocks,
        passed: sideDiffPct <= 15.0 && unfinished === 0 && nanOob === 0 && softLocks === 0,
      };
    };

    const duel1v1 = summarizeSide(duelEps);
    const fleet16v16 = summarizeSide(fleetEps);
    return {
      passed: duel1v1.passed && fleet16v16.passed,
      duel1v1,
      fleet16v16,
      wallMs: Number((performance.now() - t0).toFixed(1)),
    };
  } finally {
    await pool.shutdown();
  }
}

export async function runHeldOutValidationGate(workers = Math.min(10, availableParallelism())) {
  const t0 = performance.now();
  const simdAudit = assertMlpSimd128();
  const goalPath = resolve(ENGINE_ROOT, "ai/goal_captain.bin");
  const curPath = resolve(ENGINE_ROOT, "ai/curiosity_explorer.bin");
  const goalWeights = decodeWeightsBinary(new Uint8Array(readFileSync(goalPath)));
  const curWeights = decodeWeightsBinary(new Uint8Array(readFileSync(curPath)));

  const pool = new NnWorkerPool(workers);
  await pool.start();
  const simMod = await loadCompiledGame("helm-and-hull");
  const mlpMod = await loadCompiledMlp();
  const evalProg = simMod.createProgram();
  const evalScratch = createWasmRolloutScratch(mlpMod);

  try {
    // True counterbalanced per-seed evaluation: 50 seeds x BOTH (seed, West) & (seed, East).
    const pairedSeeds50 = HELDOUT_GOAL_SEEDS_100.slice(0, 50);
    const duel100: GoalScenario[] = pairedSeeds50.flatMap((seed): GoalScenario[] => [
      { seed, shipCount: 2, candidateTeam: 0, opponent: "Scripted", maxTicks: 3600 },
      { seed, shipCount: 2, candidateTeam: 1, opponent: "Scripted", maxTicks: 3600 },
    ]);
    const fleet100: GoalScenario[] = pairedSeeds50.flatMap((seed): GoalScenario[] => [
      { seed, shipCount: 32, candidateTeam: 0, opponent: "Scripted", maxTicks: 5400 },
      { seed, shipCount: 32, candidateTeam: 1, opponent: "Scripted", maxTicks: 5400 },
    ]);

    const goalDuel = summarizeGoalEpisodes(await pool.evalGoalBatch(goalWeights, duel100));
    const goalFleet = summarizeGoalEpisodes(await pool.evalGoalBatch(goalWeights, fleet100));

    const cur20: CuriosityScenario[] = HELDOUT_CURIOSITY_SEEDS_20.map((seed, i) => ({
      seed,
      shipCount: 2,
      candidateTeam: i < 10 ? 0 : 1,
      opponent: i % 2 === 0 ? "Scripted" : "AggroBroadside",
      maxTicks: 1200,
    }));
    const unionStates = new Set<number>();
    let unionEventMask = 0;
    let stateSum = 0, cellSum = 0, eventSum = 0, survived = 0, nanOob = 0, softLocks = 0;
    for (const sc of cur20) {
      const r = runCuriosityEpisodeWasm(evalProg, curWeights, sc, evalScratch, unionStates);
      stateSum += r.uniqueStates;
      cellSum += r.uniqueCells;
      eventSum += r.distinctCombatEvents;
      unionEventMask |= r.combatEventMask;
      if (r.survived) survived += 1;
      if (r.nanOrOob) nanOob += 1;
      if (r.softLock) softLocks += 1;
    }
    let unionDistinctEvents = 0;
    for (let b = 0; b < 12; b++) if ((unionEventMask & (1 << b)) !== 0) unionDistinctEvents += 1;
    const nCur = Math.max(1, cur20.length);

    return {
      simdAudit,
      goalCaptain: {
        duel100VsScripted: goalDuel,
        fleet16v16_100VsScripted: goalFleet,
      },
      curiosityExplorer: {
        episodes: cur20.length,
        meanUniqueCells: Number((cellSum / nCur).toFixed(2)),
        meanUniqueStates: Number((stateSum / nCur).toFixed(2)),
        unionUniqueStates: unionStates.size,
        meanDistinctCombatEvents: Number((eventSum / nCur).toFixed(2)),
        unionDistinctCombatEvents: unionDistinctEvents,
        survivalRate: Number((survived / nCur).toFixed(4)),
        nanOobCount: nanOob,
        softLockCount: softLocks,
      },
      wallMs: Number((performance.now() - t0).toFixed(1)),
    };
  } finally {
    await pool.shutdown();
    evalScratch.dispose();
    evalProg.dispose();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const mode = process.argv[2] ?? "all";
  if (mode === "balance" || mode === "all") {
    const bal = await runSideSwapBalanceGate();
    console.log("BALANCE_GATE", JSON.stringify(bal, null, 2));
    if (!bal.passed && mode === "balance") process.exit(1);
  }
  if (mode === "heldout" || mode === "all") {
    const held = await runHeldOutValidationGate();
    console.log("HELDOUT_GATE", JSON.stringify(held, null, 2));
    const ok =
      held.goalCaptain.duel100VsScripted.nanOobAnomalies === 0 &&
      held.goalCaptain.duel100VsScripted.softLockAnomalies === 0 &&
      held.goalCaptain.fleet16v16_100VsScripted.nanOobAnomalies === 0 &&
      held.goalCaptain.fleet16v16_100VsScripted.softLockAnomalies === 0 &&
      held.curiosityExplorer.nanOobCount === 0 &&
      held.curiosityExplorer.softLockCount === 0;
    if (!ok) process.exit(1);
  }
}
