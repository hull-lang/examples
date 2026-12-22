// Held-out evaluation summary and binary/manifest/report artifact persistence for `train-nn.ts`.

import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import {
  encodeWeightsBinary,
  MLP_HIDDEN_DIM,
  MLP_INPUT_DIM,
  MLP_OUTPUT_DIM,
  MLP_WEIGHT_BYTES,
  MLP_WEIGHT_COUNT,
} from "@hull-lang/engine/parts/nn/weights";
import { runCuriosityEpisodeWasm } from "./rollout-curiosity.ts";
import { summarizeGoalEpisodes } from "./rollout-goal.ts";
import {
  HELDOUT_CURIOSITY_SEEDS_20,
  HELDOUT_GOAL_SEEDS_100,
  type CuriosityEpisodeResult,
  type CuriosityScenario,
  type GoalScenario,
  type WasmRolloutScratch,
} from "./rollout-shared.ts";
import type { SimdAuditResult, SimHullProgram } from "./sim-loader.ts";
import type { NnWorkerPool } from "./worker-pool.ts";

export interface SavePolicyArtifactsInput {
  readonly mode: "goal" | "curiosity";
  readonly bestTheta: Float32Array;
  readonly outDir: string;
  readonly baseSeed: number;
  readonly gens: number;
  readonly pop: number;
  readonly totalEpisodes: number;
  readonly totalTicks: number;
  readonly totalNanOob: number;
  readonly totalSoftLocks: number;
  readonly wallTimeSec: number;
  readonly simdAudit: SimdAuditResult;
  readonly history: readonly Record<string, number>[];
  readonly pool: NnWorkerPool;
  readonly evalProg: SimHullProgram;
  readonly evalScratch: WasmRolloutScratch;
}

export async function evaluateAndSavePolicyArtifacts(input: SavePolicyArtifactsInput) {
  let summary: Record<string, unknown>;
  if (input.mode === "goal") {
    const duel100: GoalScenario[] = HELDOUT_GOAL_SEEDS_100.map((seed, i) => ({
      seed,
      shipCount: 2,
      candidateTeam: i < 50 ? 0 : 1,
      opponent: "Scripted",
      maxTicks: 1800,
    }));
    const fleet100: GoalScenario[] = HELDOUT_GOAL_SEEDS_100.map((seed, i) => ({
      seed,
      shipCount: 32,
      candidateTeam: i < 50 ? 0 : 1,
      opponent: "Scripted",
      maxTicks: 2400,
    }));
    summary = {
      duel100VsScripted: summarizeGoalEpisodes(await input.pool.evalGoalBatch(input.bestTheta, duel100)),
      fleet16v16_100VsScripted: summarizeGoalEpisodes(await input.pool.evalGoalBatch(input.bestTheta, fleet100)),
    };
  } else {
    const cur20: CuriosityScenario[] = HELDOUT_CURIOSITY_SEEDS_20.map((seed, i) => ({
      seed,
      shipCount: 2,
      candidateTeam: i < 10 ? 0 : 1,
      opponent: i % 2 === 0 ? "Scripted" : "AggroBroadside",
      maxTicks: 1200,
    }));
    const unionStates = new Set<number>();
    let unionEventMask = 0;
    const evRes: CuriosityEpisodeResult[] = [];
    for (const sc of cur20) {
      const r = runCuriosityEpisodeWasm(input.evalProg, input.bestTheta, sc, input.evalScratch, unionStates);
      unionEventMask |= r.combatEventMask;
      evRes.push(r);
    }
    const n = Math.max(1, evRes.length);
    let unionEvents = 0;
    for (let b = 0; b < 12; b++) if ((unionEventMask & (1 << b)) !== 0) unionEvents += 1;
    summary = {
      episodes: evRes.length,
      meanUniqueStates: Number((evRes.reduce((s, r) => s + r.uniqueStates, 0) / n).toFixed(2)),
      unionUniqueStates: unionStates.size,
      meanUniqueCells: Number((evRes.reduce((s, r) => s + r.uniqueCells, 0) / n).toFixed(2)),
      meanDistinctCombatEvents: Number((evRes.reduce((s, r) => s + r.distinctCombatEvents, 0) / n).toFixed(2)),
      unionDistinctCombatEvents: unionEvents,
      survivalRate: Number((evRes.filter((r) => r.survived).length / n).toFixed(4)),
      nanOobCount: evRes.filter((r) => r.nanOrOob).length,
      softLockCount: evRes.filter((r) => r.softLock).length,
    };
  }

  mkdirSync(input.outDir, { recursive: true });
  const stem = input.mode === "goal" ? "goal_captain" : "curiosity_explorer";
  const binPath = resolve(input.outDir, `${stem}.bin`);
  const metaPath = resolve(input.outDir, `${stem}.json`);
  const reportPath = resolve(input.outDir, `${stem}.report.json`);
  const rawBytes = encodeWeightsBinary(input.bestTheta);
  const sha256 = createHash("sha256").update(rawBytes).digest("hex");
  writeFileSync(binPath, rawBytes);

  const manifest = {
    schemaVersion: 2,
    name: stem,
    mode: input.mode,
    inferenceBackend: "wasm-simd128 (parts/nn/mlp_infer.hull)",
    simd128OpcodeCount: input.simdAudit.simdOpcodeCount,
    architecture: {
      inputDim: MLP_INPUT_DIM,
      hiddenDim: MLP_HIDDEN_DIM,
      outputDim: MLP_OUTPUT_DIM,
      activation: "tanh",
      weightCount: MLP_WEIGHT_COUNT,
      byteLength: MLP_WEIGHT_BYTES,
    },
    weightsFile: `${stem}.bin`,
    sha256,
    trainedSeed: input.baseSeed,
    generations: input.gens,
    population: input.pop,
    totalEpisodes: input.totalEpisodes,
    wallTimeSec: Number(input.wallTimeSec.toFixed(2)),
    summary,
  };
  writeFileSync(metaPath, `${JSON.stringify(manifest, null, 2)}\n`, "utf8");
  writeFileSync(
    reportPath,
    `${JSON.stringify({ ...manifest, totalTicks: input.totalTicks, anomalies: { nanOrOob: input.totalNanOob, softLocks: input.totalSoftLocks }, history: input.history }, null, 2)}\n`,
    "utf8",
  );

  return { binPath, metaPath, reportPath, manifest };
}
