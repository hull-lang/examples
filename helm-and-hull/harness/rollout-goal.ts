// Goal-oriented combat rollout & team-wide mirrored-side summary using canonical Wasm SIMD128 MLP.

import { decodeActionToCommand } from "../ai/policy.ts";
import { fillGaussianNoise, MLP_INPUT_DIM } from "@hull-lang/engine/parts/nn/weights";
import { getBotFn } from "./bots.ts";
import { checkFiniteAndBounds } from "./playtest-checks.ts";
import {
  applySlotCommand,
  isActionFinite,
  type GoalEpisodeResult,
  type GoalScenario,
  type OpponentKind,
  type TeamSide,
  type WasmRolloutScratch,
} from "./rollout-shared.ts";
import { resetMatch, type SimHullProgram } from "./sim-loader.ts";

function stepOpponentSlot(
  prog: SimHullProgram,
  slot: number,
  opponent: OpponentKind,
  tick: number,
  hasSelfPlay: boolean,
  scratch: WasmRolloutScratch,
): boolean {
  if ((opponent === "SelfPlay" && hasSelfPlay) || opponent === "RandomNN") {
    scratch.oppRunner.inferVector(prog.tables.AgentObs.obs, slot * MLP_INPUT_DIM, scratch.act1);
    if (!isActionFinite(scratch.act1)) return false;
    decodeActionToCommand(scratch.act1, prog.tables.Ships.yaw[slot] ?? 0, scratch.cmd1);
    applySlotCommand(prog, slot, scratch.cmd1);
    return true;
  }
  const inp = getBotFn(opponent)(prog, slot, tick);
  prog.actions.set_input(slot, Math.fround(inp.rudder), inp.sail_cmd | 0, Math.fround(inp.aim_yaw), inp.buttons >>> 0);
  return true;
}

/**
 * Runs a single 1v1 or fleet combat episode using ONLY canonical Wasm SIMD128 `mlp_infer.hull`.
 * Candidate weights control ALL ships on `scenario.candidateTeam` (0=West or 1=East).
 */
export function runGoalEpisodeWasm(
  prog: SimHullProgram,
  candidateWeights: Float32Array | null,
  scenario: GoalScenario,
  scratch: WasmRolloutScratch,
  opts: {
    readonly selfPlayWeights?: Float32Array | null;
    readonly candidateBotOverride?: OpponentKind | null;
    readonly weightsAlreadyLoaded?: boolean;
  } = {},
): GoalEpisodeResult {
  const shipCount = Math.max(2, Math.min(32, scenario.shipCount | 0));
  const candTeam: TeamSide = scenario.candidateTeam;
  const maxTicks = scenario.maxTicks;
  const candBotName = opts.candidateBotOverride ?? null;

  if (candidateWeights !== null && !opts.weightsAlreadyLoaded) {
    scratch.candRunner.loadWeights(candidateWeights);
  }
  const hasSelfPlay = opts.selfPlayWeights !== undefined && opts.selfPlayWeights !== null;
  if (scenario.opponent === "SelfPlay" && opts.selfPlayWeights) {
    scratch.oppRunner.loadWeights(opts.selfPlayWeights);
  } else if (scenario.opponent === "RandomNN") {
    const oppSeed = (scenario.opponentSeed ?? scenario.seed) >>> 0;
    if (scratch.randOppSeed !== oppSeed) {
      fillGaussianNoise(oppSeed, scratch.randOppWeights, 0.11);
      scratch.randOppSeed = oppSeed;
    }
    scratch.oppRunner.loadWeights(scratch.randOppWeights);
  }

  resetMatch(prog, scenario.seed >>> 0, shipCount);
  const match = prog.tables.Match;
  const arenaR = match.arena_radius[0] ?? 145;
  const ships = prog.tables.Ships;
  const ep = prog.tables.Episode;
  const contacts = prog.tables.Contacts;
  const clock = prog.tables.Clock;
  const obs = prog.tables.AgentObs.obs;
  const teamSize = Math.max(1, Math.floor(shipCount / 2));

  let ticks = 0;
  let survivalTicks = 0;
  let stuckTicks = 0;
  let ownBroadsideHits = 0;
  let speedSum = 0;
  let activeShipSamples = 0;
  let nanOrOob = false;
  let softLock = false;
  let prevClockTick = clock.tick[0] ?? 0;

  for (let t = 0; t < maxTicks; t++) {
    const n = Math.min(ships.len, 32);
    for (let i = 0; i < n; i++) {
      const s = (ships.order[i] ?? 0) & 31;
      if ((ships.status[s] ?? 2) !== 0) {
        prog.actions.set_input(s, 0, 0, 0, 0);
        continue;
      }
      if ((ships.team[s] ?? 0) === candTeam) {
        if (candBotName !== null) {
          const inp = getBotFn(candBotName)(prog, s, t);
          prog.actions.set_input(s, Math.fround(inp.rudder), inp.sail_cmd | 0, Math.fround(inp.aim_yaw), inp.buttons >>> 0);
        } else {
          scratch.candRunner.inferVector(obs, s * MLP_INPUT_DIM, scratch.act0);
          if (!isActionFinite(scratch.act0)) {
            nanOrOob = true;
            break;
          }
          decodeActionToCommand(scratch.act0, ships.yaw[s] ?? 0, scratch.cmd0);
          applySlotCommand(prog, s, scratch.cmd0);
        }
      } else if (!stepOpponentSlot(prog, s, scenario.opponent, t, hasSelfPlay, scratch)) {
        nanOrOob = true;
        break;
      }
    }
    if (nanOrOob) break;

    const frozen = (match.freeze_ticks[0] ?? 0) > 0;
    prog.actions.step_tick();
    ticks += 1;

    const curTick = clock.tick[0] ?? 0;
    if (!frozen && curTick <= prevClockTick) softLock = true;
    prevClockTick = curTick;

    for (let c = 0; c < contacts.len; c++) {
      if ((contacts.kind[c] ?? 0) === 4) {
        const victim = (contacts.b_idx[c] ?? -1) & 31;
        if ((ships.team[victim] ?? 0) !== candTeam) ownBroadsideHits += 1;
      }
    }

    let candAliveNow = 0;
    for (let i = 0; i < n; i++) {
      const s = (ships.order[i] ?? 0) & 31;
      if ((ships.team[s] ?? 0) === candTeam && (ships.status[s] ?? 2) === 0) {
        candAliveNow += 1;
        const spd = Math.hypot(ships.vx[s] ?? 0, ships.vz[s] ?? 0);
        activeShipSamples += 1;
        speedSum += Math.min(1.0, spd / 16.5);
        if (spd < 0.8) stuckTicks += 1;
      }
    }
    survivalTicks += candAliveNow / teamSize;

    if ((t & 31) === 0 && !checkFiniteAndBounds(prog, arenaR)) {
      nanOrOob = true;
      break;
    }
    if ((ep.done[0] ?? 0) === 1) break;
  }

  if (!nanOrOob && !checkFiniteAndBounds(prog, arenaR)) nanOrOob = true;

  let damageDealt = 0;
  let damageTaken = 0;
  let candAliveEnd = 0;
  let enemyAliveEnd = 0;
  for (let i = 0; i < Math.min(ships.len, 32); i++) {
    const s = (ships.order[i] ?? 0) & 31;
    const dmg = Math.max(0, (ships.max_hp[s] ?? 0) - (ships.hp[s] ?? 0));
    const alive = (ships.status[s] ?? 2) === 0;
    if ((ships.team[s] ?? 0) === candTeam) {
      damageTaken += dmg;
      if (alive) candAliveEnd += 1;
    } else {
      damageDealt += dmg;
      if (alive) enemyAliveEnd += 1;
    }
  }

  const finished = (ep.done[0] ?? 0) === 1;
  const outcome = ep.outcome[0] ?? 0;
  const westWon = finished && outcome === 1;
  const eastWon = finished && outcome === 2;
  const won = candTeam === 0 ? westWon : eastWon;
  const lost = candTeam === 0 ? eastWon : westWon;
  const draw = finished && outcome === 3;
  const unfinished = !finished;

  const dmgDealtPerShip = damageDealt / teamSize;
  const dmgTakenPerShip = damageTaken / teamSize;
  const hitsPerShip = ownBroadsideHits / teamSize;
  const stuckPerShip = stuckTicks / teamSize;
  const aliveDiffFrac = (candAliveEnd - enemyAliveEnd) / teamSize;

  let fitness =
    (won ? 120.0 : 0.0) +
    (lost ? -70.0 : 0.0) +
    1.55 * dmgDealtPerShip -
    0.9 * dmgTakenPerShip +
    36.0 * aliveDiffFrac +
    0.75 * hitsPerShip -
    0.015 * stuckPerShip +
    (won ? 24.0 * (1.0 - ticks / Math.max(1, maxTicks)) : 0.0) +
    (activeShipSamples > 0 ? 2.0 * (speedSum / activeShipSamples) : 0.0);

  if (nanOrOob || softLock) fitness -= 500.0;

  return {
    fitness,
    outcome,
    candidateTeam: candTeam,
    won,
    lost,
    draw,
    finished,
    unfinished,
    westWon,
    eastWon,
    ticks,
    survivalTicks,
    damageDealt,
    damageTaken,
    ownBroadsideHits,
    candAliveEnd,
    enemyAliveEnd,
    stuckTicks,
    nanOrOob,
    softLock,
    speedWinAnomaly: won && ticks < 120,
  };
}

export function summarizeGoalEpisodes(results: readonly GoalEpisodeResult[]) {
  let wins = 0, losses = 0, draws = 0, unfinished = 0, westGames = 0, westWins = 0, eastGames = 0, eastWins = 0;
  let fitSum = 0, dmgDealt = 0, dmgTaken = 0, survSum = 0, nanOob = 0, softLocks = 0, speedWins = 0;
  for (const r of results) {
    fitSum += r.fitness;
    dmgDealt += r.damageDealt;
    dmgTaken += r.damageTaken;
    survSum += r.survivalTicks;
    if (r.won) wins += 1;
    else if (r.lost) losses += 1;
    else if (r.unfinished) unfinished += 1;
    else draws += 1;
    if (r.candidateTeam === 0) { westGames += 1; if (r.won) westWins += 1; }
    else { eastGames += 1; if (r.won) eastWins += 1; }
    if (r.nanOrOob) nanOob += 1;
    if (r.softLock) softLocks += 1;
    if (r.speedWinAnomaly) speedWins += 1;
  }
  const n = Math.max(1, results.length);
  return {
    games: results.length,
    wins,
    losses,
    draws,
    unfinished,
    winRate: Number((wins / n).toFixed(4)),
    westGames,
    westWins,
    westWinRate: Number((westWins / Math.max(1, westGames)).toFixed(4)),
    eastGames,
    eastWins,
    eastWinRate: Number((eastWins / Math.max(1, eastGames)).toFixed(4)),
    meanFitness: Number((fitSum / n).toFixed(2)),
    meanDamageDealt: Number((dmgDealt / n).toFixed(2)),
    meanDamageTaken: Number((dmgTaken / n).toFixed(2)),
    meanDamageDelta: Number(((dmgDealt - dmgTaken) / n).toFixed(2)),
    meanSurvivalTicks: Number((survSum / n).toFixed(1)),
    speedWinAnomalies: speedWins,
    nanOobAnomalies: nanOob,
    softLockAnomalies: softLocks,
  };
}
