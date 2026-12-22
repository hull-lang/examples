#!/usr/bin/env bun
// Canonical Wasm SIMD128 Multi-Worker Mirrored-Side OpenAI-ES Trainer for Helm & Hull.
// Trains `goal_captain` (mirrored West+East, mixed 1v1 + 4v4 fleets) and `curiosity_explorer`.

import { availableParallelism } from "node:os";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import {
  createRandomWeights,
  fillGaussianNoise,
  hashSeedU32,
  MLP_WEIGHT_COUNT,
} from "@hull-lang/engine/parts/nn/weights";
import type { EsPairSpec } from "./nn-worker.ts";
import { summarizeGoalEpisodes } from "./rollout-goal.ts";
import {
  CHECKPOINT_CURIOSITY_SEEDS,
  CHECKPOINT_GOAL_SEEDS,
  createWasmRolloutScratch,
  trainSeedFor,
  type CuriosityScenario,
  type GoalScenario,
  type OpponentKind,
  type TeamSide,
} from "./rollout-shared.ts";
import { assertMlpSimd128, ENGINE_ROOT, loadCompiledGame, loadCompiledMlp } from "./sim-loader.ts";
import { evaluateAndSavePolicyArtifacts } from "./train-report.ts";
import { NnWorkerPool } from "./worker-pool.ts";

const DEFAULT_OUT_DIR = resolve(ENGINE_ROOT, "ai");

/** Centered rank-shaping in [-0.5, +0.5] (Salimans et al. 2017). */
export function computeCenteredRanks(fitnesses: Float32Array): Float32Array {
  const n = fitnesses.length;
  const order = Array.from({ length: n }, (_, i) => i);
  order.sort((a, b) => (fitnesses[a] ?? 0) - (fitnesses[b] ?? 0));
  const ranks = new Float32Array(n);
  if (n <= 1) return ranks;
  const denom = n - 1;
  let i = 0;
  while (i < n) {
    let j = i + 1;
    while (j < n && (fitnesses[order[j] ?? 0] ?? 0) === (fitnesses[order[i] ?? 0] ?? 0)) j += 1;
    const centered = ((i + j - 1) * 0.5) / denom - 0.5;
    for (let k = i; k < j; k++) ranks[order[k] ?? 0] = centered;
    i = j;
  }
  return ranks;
}

/** Mirrored West (0) + East (1) mixed 1v1 & 4v4 fleet training scenarios from disjoint train seeds. */
function buildGoalScenarios(gen: number, baseSeed: number, maxTicks: number, hasSelfPlay: boolean): GoalScenario[] {
  const sDuelA = trainSeedFor(baseSeed, gen, 1);
  const sDuelB = trainSeedFor(baseSeed, gen, 2);
  const sIdle = trainSeedFor(baseSeed, gen, 4);
  const sFleet = trainSeedFor(baseSeed, gen, 3);
  const altOpp: OpponentKind =
    hasSelfPlay && gen >= 50 && gen % 4 === 0
      ? "SelfPlay"
      : gen % 2 === 0
        ? "KiteSniper"
        : gen % 3 === 0
          ? "AggroBroadside"
          : "Rammer";
  const altSide: TeamSide = gen % 2 === 0 ? 0 : 1;
  const idleSide: TeamSide = gen % 2 === 0 ? 1 : 0;
  return [
    { seed: sDuelA, shipCount: 2, candidateTeam: 0, opponent: "Scripted", maxTicks },
    { seed: sDuelA, shipCount: 2, candidateTeam: 1, opponent: "Scripted", maxTicks },
    { seed: sIdle, shipCount: 2, candidateTeam: idleSide, opponent: "Idle", maxTicks: Math.min(maxTicks, 1400) },
    { seed: sDuelB, shipCount: 2, candidateTeam: altSide, opponent: altOpp, maxTicks },
    { seed: sFleet, shipCount: 8, candidateTeam: 0, opponent: "Scripted", maxTicks: Math.max(maxTicks, 1800) },
    { seed: sFleet, shipCount: 8, candidateTeam: 1, opponent: "Scripted", maxTicks: Math.max(maxTicks, 1800) },
  ];
}

function buildCuriosityScenarios(gen: number, baseSeed: number, maxTicks: number): CuriosityScenario[] {
  const s0 = trainSeedFor(baseSeed, gen, 11);
  const s1 = trainSeedFor(baseSeed, gen, 23);
  return [
    { seed: s0, shipCount: 2, candidateTeam: 0, opponent: "Scripted", maxTicks },
    { seed: s0, shipCount: 2, candidateTeam: 1, opponent: "Scripted", maxTicks },
    { seed: s1, shipCount: 2, candidateTeam: gen % 2 === 0 ? 0 : 1, opponent: gen % 2 === 0 ? "Rammer" : "AggroBroadside", maxTicks },
  ];
}

export interface TrainOptions {
  readonly mode?: "goal" | "curiosity";
  readonly gens?: number;
  readonly pop?: number;
  readonly workers?: number;
  readonly seed?: number;
  readonly sigma?: number;
  readonly sigmaEnd?: number;
  readonly lr?: number;
  readonly lrEnd?: number;
  readonly weightDecay?: number;
  readonly maxTicks?: number;
  readonly outDir?: string;
  readonly quiet?: boolean;
}

export async function trainOpenAiEs(opts: TrainOptions = {}) {
  const simdAudit = assertMlpSimd128();
  const mode = opts.mode === "curiosity" ? "curiosity" : "goal";
  const gens = opts.gens ?? (mode === "goal" ? 180 : 100);
  const rawPop = opts.pop ?? 64;
  const pop = rawPop % 2 === 0 ? rawPop : rawPop + 1;
  const numPairs = pop / 2;
  const workerCount = Math.max(1, Math.min(opts.workers ?? Math.min(10, availableParallelism()), numPairs));
  const baseSeed = (opts.seed ?? (mode === "goal" ? 20260701 : 20260702)) >>> 0;
  const sigmaStart = opts.sigma ?? (mode === "goal" ? 0.05 : 0.075);
  const sigmaEnd = opts.sigmaEnd ?? (mode === "goal" ? 0.018 : 0.025);
  const lrStart = opts.lr ?? (mode === "goal" ? 0.018 : 0.032);
  const lrEnd = opts.lrEnd ?? 0.003;
  const weightDecay = opts.weightDecay ?? 0.002;
  const maxTicks = opts.maxTicks ?? (mode === "goal" ? 1200 : 1000);
  const outDir = opts.outDir ?? DEFAULT_OUT_DIR;
  const quiet = opts.quiet ?? false;

  const simMod = await loadCompiledGame("helm-and-hull");
  const mlpMod = await loadCompiledMlp();
  const evalProg = simMod.createProgram();
  const evalScratch = createWasmRolloutScratch(mlpMod);

  const theta = createRandomWeights(baseSeed, 0.11);
  const adamM = new Float32Array(MLP_WEIGHT_COUNT);
  const adamV = new Float32Array(MLP_WEIGHT_COUNT);
  const gradBuf = new Float32Array(MLP_WEIGHT_COUNT);
  const epsBuf = new Float32Array(MLP_WEIGHT_COUNT);
  let bestTheta = new Float32Array(theta);
  let bestEvalScore = Number.NEGATIVE_INFINITY;
  const hallOfFame: Float32Array[] = [];

  const pool = new NnWorkerPool(workerCount);
  await pool.start();

  const checkpointGoalScenarios: GoalScenario[] = CHECKPOINT_GOAL_SEEDS.map((seed, i) => ({
    seed,
    shipCount: i < 14 ? 2 : 8,
    candidateTeam: i % 2 === 0 ? 0 : 1,
    opponent: i < 8 ? "Scripted" : i < 11 ? "Idle" : i < 14 ? "KiteSniper" : "Scripted",
    maxTicks: i < 14 ? 1800 : 2200,
  }));
  const checkpointCuriosityScenarios: CuriosityScenario[] = CHECKPOINT_CURIOSITY_SEEDS.map((seed, i) => ({
    seed,
    shipCount: 2,
    candidateTeam: i % 2 === 0 ? 0 : 1,
    opponent: i % 2 === 0 ? "Scripted" : "AggroBroadside",
    maxTicks,
  }));

  const startMs = performance.now();
  let totalEpisodes = 0, totalTicks = 0, totalNanOob = 0, totalSoftLocks = 0;
  const history: Record<string, number>[] = [];

  try {
    if (!quiet) {
      console.log(`[train-nn] Wasm SIMD128 (${simdAudit.simdOpcodeCount} 0xFD opcodes) | mode=${mode} gens=${gens} pop=${pop} workers=${workerCount}`);
    }

    for (let gen = 1; gen <= gens; gen++) {
      const genStart = performance.now();
      const frac = (gen - 1) / Math.max(1, gens - 1);
      const cosFactor = 0.5 * (1 + Math.cos(Math.PI * frac));
      const sigma = sigmaEnd + (sigmaStart - sigmaEnd) * cosFactor;
      const lr = lrEnd + (lrStart - lrEnd) * cosFactor;
      const pairs: EsPairSpec[] = Array.from({ length: numPairs }, (_, k) => ({
        pairIndex: k,
        noiseSeed: hashSeedU32(baseSeed ^ Math.imul(gen, 0x9e3779b9) ^ Math.imul(k + 1, 0x85ebca6b)),
      }));

      const allFit = new Float32Array(pop);
      let fitSum = 0;
      let metricA = 0;

      if (mode === "goal") {
        const sp = hallOfFame.length > 0 ? (hallOfFame[gen % hallOfFame.length] ?? null) : null;
        const res = await pool.evalGoalPairs(theta, sigma, buildGoalScenarios(gen, baseSeed, maxTicks, sp !== null), pairs, sp);
        for (let k = 0; k < res.length; k++) {
          const r = res[k];
          if (!r) continue;
          allFit[k * 2] = r.pos.fitness;
          allFit[k * 2 + 1] = r.neg.fitness;
          fitSum += r.pos.fitness + r.neg.fitness;
          metricA += r.pos.winRate + r.neg.winRate;
          totalEpisodes += r.pos.episodes + r.neg.episodes;
          totalTicks += r.pos.ticksTotal + r.neg.ticksTotal;
          totalNanOob += r.pos.nanOrOobCount + r.neg.nanOrOobCount;
          totalSoftLocks += r.pos.softLockCount + r.neg.softLockCount;
        }
      } else {
        const res = await pool.evalCuriosityPairs(theta, sigma, buildCuriosityScenarios(gen, baseSeed, maxTicks), pairs);
        for (let k = 0; k < res.length; k++) {
          const r = res[k];
          if (!r) continue;
          allFit[k * 2] = r.pos.fitness;
          allFit[k * 2 + 1] = r.neg.fitness;
          fitSum += r.pos.fitness + r.neg.fitness;
          metricA += r.pos.meanUniqueStates + r.neg.meanUniqueStates;
          totalEpisodes += r.pos.episodes + r.neg.episodes;
          totalTicks += r.pos.ticksTotal + r.neg.ticksTotal;
          totalNanOob += r.pos.nanOrOobCount + r.neg.nanOrOobCount;
          totalSoftLocks += r.pos.softLockCount + r.neg.softLockCount;
        }
      }

      const ranks = computeCenteredRanks(allFit);
      gradBuf.fill(0);
      for (let k = 0; k < numPairs; k++) {
        const wMirrored = (ranks[k * 2] ?? 0) - (ranks[k * 2 + 1] ?? 0);
        if (wMirrored === 0) continue;
        fillGaussianNoise(pairs[k]?.noiseSeed ?? 0, epsBuf, 1.0);
        for (let i = 0; i < MLP_WEIGHT_COUNT; i++) gradBuf[i] = (gradBuf[i] ?? 0) + wMirrored * (epsBuf[i] ?? 0);
      }

      const invScale = 1.0 / (numPairs * sigma);
      const b1Corr = 1.0 - Math.pow(0.9, gen);
      const b2Corr = 1.0 - Math.pow(0.999, gen);
      for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
        const g = (gradBuf[i] ?? 0) * invScale - weightDecay * (theta[i] ?? 0);
        const m = 0.9 * (adamM[i] ?? 0) + 0.1 * g;
        const v = 0.999 * (adamV[i] ?? 0) + 0.001 * g * g;
        adamM[i] = m;
        adamV[i] = v;
        theta[i] = Math.fround((theta[i] ?? 0) + (lr * (m / b1Corr)) / (Math.sqrt(v / b2Corr) + 1e-8));
      }

      const entry: Record<string, number> = {
        gen,
        meanFitness: Number((fitSum / pop).toFixed(2)),
        metric: Number((metricA / pop).toFixed(4)),
        genMs: Number((performance.now() - genStart).toFixed(1)),
      };

      if (gen % 10 === 0 || gen === gens) {
        if (mode === "goal") {
          const ev = summarizeGoalEpisodes(await pool.evalGoalBatch(theta, checkpointGoalScenarios));
          const score = ev.meanFitness + ev.winRate * 80 - Math.abs(ev.westWinRate - ev.eastWinRate) * 20;
          entry["checkpointWinRate"] = ev.winRate;
          entry["checkpointWestWR"] = ev.westWinRate;
          entry["checkpointEastWR"] = ev.eastWinRate;
          if (score > bestEvalScore) { bestEvalScore = score; bestTheta = new Float32Array(theta); }
          if (gen % 20 === 0) {
            hallOfFame.push(new Float32Array(bestTheta));
            if (hallOfFame.length > 4) hallOfFame.shift();
          }
          if (!quiet) {
            console.log(`  gen ${String(gen).padStart(3, "0")}/${gens} | popFit=${entry["meanFitness"]} | ckpt WR=${(ev.winRate * 100).toFixed(1)}% (W=${(ev.westWinRate * 100).toFixed(0)}% E=${(ev.eastWinRate * 100).toFixed(0)}%) dmgDelta=${ev.meanDamageDelta} | ${entry["genMs"]}ms`);
          }
        } else {
          const evRes = await pool.evalCuriosityBatch(theta, checkpointCuriosityScenarios);
          const meanCells = evRes.reduce((s, r) => s + r.uniqueCells, 0) / Math.max(1, evRes.length);
          const meanStates = evRes.reduce((s, r) => s + r.uniqueStates, 0) / Math.max(1, evRes.length);
          const meanEvents = evRes.reduce((s, r) => s + r.distinctCombatEvents, 0) / Math.max(1, evRes.length);
          const score = meanStates * 1.5 + meanCells * 1.5 + meanEvents * 16;
          entry["checkpointCells"] = Number(meanCells.toFixed(2));
          entry["checkpointStates"] = Number(meanStates.toFixed(2));
          entry["checkpointEvents"] = Number(meanEvents.toFixed(2));
          if (score > bestEvalScore) { bestEvalScore = score; bestTheta = new Float32Array(theta); }
          if (!quiet) {
            console.log(`  gen ${String(gen).padStart(3, "0")}/${gens} | popFit=${entry["meanFitness"]} | ckpt states=${entry["checkpointStates"]} cells=${entry["checkpointCells"]} events=${entry["checkpointEvents"]}/12 | ${entry["genMs"]}ms`);
          }
        }
      }
      history.push(entry);
    }

    const saved = await evaluateAndSavePolicyArtifacts({
      mode,
      bestTheta,
      outDir,
      baseSeed,
      gens,
      pop,
      totalEpisodes,
      totalTicks,
      totalNanOob,
      totalSoftLocks,
      wallTimeSec: (performance.now() - startMs) / 1000,
      simdAudit,
      history,
      pool,
      evalProg,
      evalScratch,
    });
    if (!quiet) {
      console.log(`[train-nn] DONE ${saved.manifest.name} | wall=${saved.manifest.wallTimeSec}s | episodes=${totalEpisodes} | nanOob=${totalNanOob} softLocks=${totalSoftLocks}`);
      console.log(`  held-out summary: ${JSON.stringify(saved.manifest.summary)}`);
    }
    return saved;
  } finally {
    await pool.shutdown();
    evalScratch.dispose();
    evalProg.dispose();
  }
}

function parseCliArgs(argv: readonly string[]): TrainOptions {
  let mode: "goal" | "curiosity" | undefined;
  let gens: number | undefined, pop: number | undefined, workers: number | undefined;
  let seed: number | undefined, sigma: number | undefined, lr: number | undefined, maxTicks: number | undefined;
  let outDir: string | undefined;
  let quiet = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i] ?? "";
    const val = (p: string): string => (arg.startsWith(`${p}=`) ? arg.slice(p.length + 1) : (argv[++i] ?? ""));
    if (arg === "--mode" || arg.startsWith("--mode=")) mode = val("--mode") === "curiosity" ? "curiosity" : "goal";
    else if (arg === "--gens" || arg.startsWith("--gens=")) gens = Number(val("--gens"));
    else if (arg === "--pop" || arg.startsWith("--pop=")) pop = Number(val("--pop"));
    else if (arg === "--workers" || arg.startsWith("--workers=")) workers = Number(val("--workers"));
    else if (arg === "--seed" || arg.startsWith("--seed=")) seed = Number(val("--seed"));
    else if (arg === "--sigma" || arg.startsWith("--sigma=")) sigma = Number(val("--sigma"));
    else if (arg === "--lr" || arg.startsWith("--lr=")) lr = Number(val("--lr"));
    else if (arg === "--max-ticks" || arg.startsWith("--max-ticks=")) maxTicks = Number(val("--max-ticks"));
    else if (arg === "--out-dir" || arg.startsWith("--out-dir=")) outDir = resolve(val("--out-dir"));
    else if (arg === "--quiet") quiet = true;
  }
  return {
    ...(mode !== undefined ? { mode } : {}),
    ...(gens !== undefined ? { gens } : {}),
    ...(pop !== undefined ? { pop } : {}),
    ...(workers !== undefined ? { workers } : {}),
    ...(seed !== undefined ? { seed } : {}),
    ...(sigma !== undefined ? { sigma } : {}),
    ...(lr !== undefined ? { lr } : {}),
    ...(maxTicks !== undefined ? { maxTicks } : {}),
    ...(outDir !== undefined ? { outDir } : {}),
    quiet,
  };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await trainOpenAiEs(parseCliArgs(process.argv.slice(2)));
}
