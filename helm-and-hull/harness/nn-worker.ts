// Worker-thread Wasm SIMD128 rollout engine for OpenAI-ES mirrored pairs and parallel eval gates.

import { isMainThread, parentPort } from "node:worker_threads";
import { fillGaussianNoise, MLP_WEIGHT_COUNT } from "@hull-lang/engine/parts/nn/weights";
import { runCuriosityEpisodeWasm } from "./rollout-curiosity.ts";
import { runGoalEpisodeWasm } from "./rollout-goal.ts";
import {
  createWasmRolloutScratch,
  type CuriosityEpisodeResult,
  type CuriosityScenario,
  type GoalEpisodeResult,
  type GoalScenario,
  type OpponentKind,
} from "./rollout-shared.ts";
import { assertMlpSimd128, loadCompiledGame, loadCompiledMlp } from "./sim-loader.ts";

export interface GoalCandidateEval {
  readonly fitness: number;
  readonly winRate: number;
  readonly lossRate: number;
  readonly drawRate: number;
  readonly westWinRate: number;
  readonly eastWinRate: number;
  readonly meanDamageDealt: number;
  readonly meanDamageTaken: number;
  readonly meanSurvivalTicks: number;
  readonly ownHits: number;
  readonly stuckTicks: number;
  readonly nanOrOobCount: number;
  readonly softLockCount: number;
  readonly speedWinCount: number;
  readonly episodes: number;
  readonly ticksTotal: number;
}

export interface CuriosityCandidateEval {
  readonly fitness: number;
  readonly meanUniqueStates: number;
  readonly unionUniqueStates: number;
  readonly meanUniqueCells: number;
  readonly meanDistinctEvents: number;
  readonly unionEventMask: number;
  readonly waveSlams: number;
  readonly breachedSections: number;
  readonly debrisSpawned: number;
  readonly boundaryContacts: number;
  readonly minClearance: number;
  readonly maxHeelRad: number;
  readonly nanOrOobCount: number;
  readonly softLockCount: number;
  readonly episodes: number;
  readonly ticksTotal: number;
}

export interface EsPairSpec {
  readonly pairIndex: number;
  readonly noiseSeed: number;
}

export interface EsPairGoalResult {
  readonly pairIndex: number;
  readonly noiseSeed: number;
  readonly pos: GoalCandidateEval;
  readonly neg: GoalCandidateEval;
}

export interface EsPairCuriosityResult {
  readonly pairIndex: number;
  readonly noiseSeed: number;
  readonly pos: CuriosityCandidateEval;
  readonly neg: CuriosityCandidateEval;
}

export type WorkerRequest =
  | { readonly type: "shutdown" }
  | {
      readonly type: "eval_goal_pairs";
      readonly jobId: number;
      readonly theta: Float32Array;
      readonly sigma: number;
      readonly scenarios: readonly GoalScenario[];
      readonly pairs: readonly EsPairSpec[];
      readonly selfPlayWeights: Float32Array | null;
    }
  | {
      readonly type: "eval_curiosity_pairs";
      readonly jobId: number;
      readonly theta: Float32Array;
      readonly sigma: number;
      readonly scenarios: readonly CuriosityScenario[];
      readonly pairs: readonly EsPairSpec[];
    }
  | {
      readonly type: "eval_goal_batch";
      readonly jobId: number;
      readonly weights: Float32Array | null;
      readonly candidateBotOverride: OpponentKind | null;
      readonly scenarios: readonly GoalScenario[];
    }
  | {
      readonly type: "eval_curiosity_batch";
      readonly jobId: number;
      readonly weights: Float32Array | null;
      readonly candidateBotOverride: OpponentKind | null;
      readonly scenarios: readonly CuriosityScenario[];
    };

export type WorkerResponse =
  | { readonly type: "ready"; readonly simdOpcodeCount: number }
  | { readonly type: "bye" }
  | { readonly type: "eval_goal_done"; readonly jobId: number; readonly results: readonly EsPairGoalResult[] }
  | { readonly type: "eval_curiosity_done"; readonly jobId: number; readonly results: readonly EsPairCuriosityResult[] }
  | { readonly type: "goal_batch_done"; readonly jobId: number; readonly results: readonly GoalEpisodeResult[] }
  | { readonly type: "curiosity_batch_done"; readonly jobId: number; readonly results: readonly CuriosityEpisodeResult[] };

if (!isMainThread && parentPort) {
  const port = parentPort;
  const simdAudit = assertMlpSimd128();
  const simMod = await loadCompiledGame("helm-and-hull");
  const mlpMod = await loadCompiledMlp();
  const prog = simMod.createProgram();
  const scratch = createWasmRolloutScratch(mlpMod);

  const epsBuf = new Float32Array(MLP_WEIGHT_COUNT);
  const candPos = new Float32Array(MLP_WEIGHT_COUNT);
  const candNeg = new Float32Array(MLP_WEIGHT_COUNT);
  const unionStates = new Set<number>();

  const evalGoalCandidate = (
    weights: Float32Array,
    scenarios: readonly GoalScenario[],
    selfPlayWeights: Float32Array | null,
  ): GoalCandidateEval => {
    scratch.candRunner.loadWeights(weights);
    let fitSum = 0, wins = 0, losses = 0, draws = 0, westGames = 0, westWins = 0, eastGames = 0, eastWins = 0;
    let dmgDealt = 0, dmgTaken = 0, survTicks = 0, ownHits = 0, stuckTicks = 0;
    let nanOrOobCount = 0, softLockCount = 0, speedWinCount = 0, ticksTotal = 0;

    for (const sc of scenarios) {
      const res = runGoalEpisodeWasm(prog, weights, sc, scratch, { selfPlayWeights, weightsAlreadyLoaded: true });
      fitSum += res.fitness;
      if (res.won) wins += 1;
      else if (res.lost) losses += 1;
      else draws += 1;
      if (sc.candidateTeam === 0) { westGames += 1; if (res.won) westWins += 1; }
      else { eastGames += 1; if (res.won) eastWins += 1; }
      dmgDealt += res.damageDealt;
      dmgTaken += res.damageTaken;
      survTicks += res.survivalTicks;
      ownHits += res.ownBroadsideHits;
      stuckTicks += res.stuckTicks;
      if (res.nanOrOob) nanOrOobCount += 1;
      if (res.softLock) softLockCount += 1;
      if (res.speedWinAnomaly) speedWinCount += 1;
      ticksTotal += res.ticks;
    }

    const n = Math.max(1, scenarios.length);
    return {
      fitness: fitSum / n,
      winRate: wins / n,
      lossRate: losses / n,
      drawRate: draws / n,
      westWinRate: westGames > 0 ? westWins / westGames : 0,
      eastWinRate: eastGames > 0 ? eastWins / eastGames : 0,
      meanDamageDealt: dmgDealt / n,
      meanDamageTaken: dmgTaken / n,
      meanSurvivalTicks: survTicks / n,
      ownHits,
      stuckTicks,
      nanOrOobCount,
      softLockCount,
      speedWinCount,
      episodes: scenarios.length,
      ticksTotal,
    };
  };

  const evalCuriosityCandidate = (
    weights: Float32Array,
    scenarios: readonly CuriosityScenario[],
  ): CuriosityCandidateEval => {
    scratch.candRunner.loadWeights(weights);
    unionStates.clear();
    let fitSum = 0, stateSum = 0, cellSum = 0, eventSum = 0, unionEventMask = 0;
    let waveSlams = 0, breached = 0, debris = 0, boundaryContacts = 0;
    let minClearance = Number.POSITIVE_INFINITY, maxHeelRad = 0;
    let nanOrOobCount = 0, softLockCount = 0, ticksTotal = 0;

    for (const sc of scenarios) {
      const res = runCuriosityEpisodeWasm(prog, weights, sc, scratch, unionStates, { weightsAlreadyLoaded: true });
      fitSum += res.fitness;
      stateSum += res.uniqueStates;
      cellSum += res.uniqueCells;
      eventSum += res.distinctCombatEvents;
      unionEventMask |= res.combatEventMask;
      waveSlams += res.waveSlams;
      breached += res.breachedSections;
      debris += res.debrisSpawned;
      boundaryContacts += res.boundaryContacts;
      if (res.minClearance < minClearance) minClearance = res.minClearance;
      if (res.maxHeelRad > maxHeelRad) maxHeelRad = res.maxHeelRad;
      if (res.nanOrOob) nanOrOobCount += 1;
      if (res.softLock) softLockCount += 1;
      ticksTotal += res.ticks;
    }

    const n = Math.max(1, scenarios.length);
    return {
      fitness: fitSum / n + unionStates.size * 0.25,
      meanUniqueStates: stateSum / n,
      unionUniqueStates: unionStates.size,
      meanUniqueCells: cellSum / n,
      meanDistinctEvents: eventSum / n,
      unionEventMask,
      waveSlams,
      breachedSections: breached,
      debrisSpawned: debris,
      boundaryContacts,
      minClearance: Number.isFinite(minClearance) ? minClearance : 0,
      maxHeelRad,
      nanOrOobCount,
      softLockCount,
      episodes: scenarios.length,
      ticksTotal,
    };
  };

  const fillPair = (theta: Float32Array, sigma: number, noiseSeed: number): void => {
    fillGaussianNoise(noiseSeed, epsBuf, 1.0);
    for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
      const base = theta[i] ?? 0;
      const delta = sigma * (epsBuf[i] ?? 0);
      candPos[i] = Math.fround(base + delta);
      candNeg[i] = Math.fround(base - delta);
    }
  };

  port.on("message", (msg: WorkerRequest) => {
    if (msg.type === "shutdown") {
      scratch.dispose();
      prog.dispose();
      port.postMessage({ type: "bye" } satisfies WorkerResponse);
      process.exit(0);
    }
    if (msg.type === "eval_goal_pairs") {
      const results = msg.pairs.map((pair): EsPairGoalResult => {
        fillPair(msg.theta, msg.sigma, pair.noiseSeed);
        return {
          pairIndex: pair.pairIndex,
          noiseSeed: pair.noiseSeed,
          pos: evalGoalCandidate(candPos, msg.scenarios, msg.selfPlayWeights),
          neg: evalGoalCandidate(candNeg, msg.scenarios, msg.selfPlayWeights),
        };
      });
      port.postMessage({ type: "eval_goal_done", jobId: msg.jobId, results } satisfies WorkerResponse);
      return;
    }
    if (msg.type === "eval_curiosity_pairs") {
      const results = msg.pairs.map((pair): EsPairCuriosityResult => {
        fillPair(msg.theta, msg.sigma, pair.noiseSeed);
        return {
          pairIndex: pair.pairIndex,
          noiseSeed: pair.noiseSeed,
          pos: evalCuriosityCandidate(candPos, msg.scenarios),
          neg: evalCuriosityCandidate(candNeg, msg.scenarios),
        };
      });
      port.postMessage({ type: "eval_curiosity_done", jobId: msg.jobId, results } satisfies WorkerResponse);
      return;
    }
    if (msg.type === "eval_goal_batch") {
      if (msg.weights !== null) scratch.candRunner.loadWeights(msg.weights);
      const results = msg.scenarios.map((sc) =>
        runGoalEpisodeWasm(prog, msg.weights, sc, scratch, {
          candidateBotOverride: msg.candidateBotOverride,
          weightsAlreadyLoaded: msg.weights !== null,
        }),
      );
      port.postMessage({ type: "goal_batch_done", jobId: msg.jobId, results } satisfies WorkerResponse);
      return;
    }
    if (msg.type === "eval_curiosity_batch") {
      if (msg.weights !== null) scratch.candRunner.loadWeights(msg.weights);
      const results = msg.scenarios.map((sc) =>
        runCuriosityEpisodeWasm(prog, msg.weights, sc, scratch, null, {
          candidateBotOverride: msg.candidateBotOverride,
          weightsAlreadyLoaded: msg.weights !== null,
        }),
      );
      port.postMessage({ type: "curiosity_batch_done", jobId: msg.jobId, results } satisfies WorkerResponse);
    }
  });

  port.postMessage({ type: "ready", simdOpcodeCount: simdAudit.simdOpcodeCount } satisfies WorkerResponse);
}
