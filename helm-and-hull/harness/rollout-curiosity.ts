// Curiosity exploration rollout using canonical Wasm SIMD128 MLP (`mlp_infer.hull`).
// Measures spatial cell coverage, quantized state novelty, and 12 distinct combat/physics events.

import { decodeActionToCommand } from "../ai/policy.ts";
import { MLP_INPUT_DIM } from "@hull-lang/engine/parts/nn/weights";
import { getBotFn } from "./bots.ts";
import { checkFiniteAndBounds } from "./playtest-checks.ts";
import {
  applySlotCommand,
  computeQuantizedStateKey,
  isActionFinite,
  type CuriosityEpisodeResult,
  type CuriosityScenario,
  type OpponentKind,
  type TeamSide,
  type WasmRolloutScratch,
} from "./rollout-shared.ts";
import { resetMatch, type SimHullProgram } from "./sim-loader.ts";

function popcount32(x: number): number {
  let v = x >>> 0;
  let c = 0;
  while (v !== 0) {
    v &= v - 1;
    c += 1;
  }
  return c;
}

export function runCuriosityEpisodeWasm(
  prog: SimHullProgram,
  candidateWeights: Float32Array | null,
  scenario: CuriosityScenario,
  scratch: WasmRolloutScratch,
  externalStateSet: Set<number> | null = null,
  opts: { readonly candidateBotOverride?: OpponentKind | null; readonly weightsAlreadyLoaded?: boolean } = {},
): CuriosityEpisodeResult {
  const shipCount = Math.max(2, Math.min(32, scenario.shipCount | 0));
  const candTeam: TeamSide = scenario.candidateTeam;
  const candSlot = candTeam === 0 ? 0 : Math.floor(shipCount / 2);
  const candBotName = opts.candidateBotOverride ?? null;

  if (candidateWeights !== null && !opts.weightsAlreadyLoaded) {
    scratch.candRunner.loadWeights(candidateWeights);
  }

  resetMatch(prog, scenario.seed >>> 0, shipCount);
  const arenaR = prog.tables.Match.arena_radius[0] ?? 145;
  const ships = prog.tables.Ships;
  const ep = prog.tables.Episode;
  const match = prog.tables.Match;
  const contacts = prog.tables.Contacts;
  const clock = prog.tables.Clock;
  const obs = prog.tables.AgentObs.obs;

  scratch.visitedStates.clear();
  scratch.visitedCells.clear();

  let ticks = 0;
  let minClearance = Number.POSITIVE_INFINITY;
  let maxHeelRad = 0;
  let boundaryContacts = 0;
  let combatEventMask = 0;
  let nanOrOob = false;
  let softLock = false;
  let consecStuck = 0;
  let prevClockTick = clock.tick[0] ?? 0;

  const initKey = computeQuantizedStateKey(prog, candSlot);
  scratch.visitedStates.add(initKey);
  externalStateSet?.add(initKey);
  scratch.visitedCells.add(
    ((Math.floor((ships.x[candSlot] ?? 0) / 12) + 16) << 8) |
      (Math.floor((ships.z[candSlot] ?? 0) / 12) + 16),
  );

  for (let t = 0; t < scenario.maxTicks; t++) {
    const n = Math.min(ships.len, 32);
    for (let i = 0; i < n; i++) {
      const s = (ships.order[i] ?? 0) & 31;
      if ((ships.status[s] ?? 2) !== 0) {
        prog.actions.set_input(s, 0, 0, 0, 0);
        continue;
      }
      if ((ships.team[s] ?? 0) === candTeam) {
        let btns = 0;
        if (candBotName !== null) {
          const inp = getBotFn(candBotName)(prog, s, t);
          btns = inp.buttons >>> 0;
          prog.actions.set_input(s, Math.fround(inp.rudder), inp.sail_cmd | 0, Math.fround(inp.aim_yaw), btns);
        } else {
          scratch.candRunner.inferVector(obs, s * MLP_INPUT_DIM, scratch.act0);
          if (!isActionFinite(scratch.act0)) {
            nanOrOob = true;
            break;
          }
          decodeActionToCommand(scratch.act0, ships.yaw[s] ?? 0, scratch.cmd0);
          btns = scratch.cmd0.buttons >>> 0;
          applySlotCommand(prog, s, scratch.cmd0);
        }
        if (s === candSlot) {
          if ((btns & 1) !== 0) combatEventMask |= 1 << 0;
          if ((btns & 2) !== 0) combatEventMask |= 1 << 1;
          if ((btns & 4) !== 0) combatEventMask |= 1 << 2;
          if ((btns & 8) !== 0) combatEventMask |= 1 << 3;
        }
      } else {
        const oppBot = getBotFn(
          scenario.opponent === "SelfPlay" || scenario.opponent === "RandomNN" ? "Scripted" : scenario.opponent,
        );
        const inp = oppBot(prog, s, t);
        prog.actions.set_input(s, Math.fround(inp.rudder), inp.sail_cmd | 0, Math.fround(inp.aim_yaw), inp.buttons >>> 0);
      }
    }
    if (nanOrOob) break;

    const frozen = (match.freeze_ticks[0] ?? 0) > 0;
    prog.actions.step_tick();
    ticks += 1;

    const curTick = clock.tick[0] ?? 0;
    if (!frozen && curTick <= prevClockTick) softLock = true;
    prevClockTick = curTick;

    const key = computeQuantizedStateKey(prog, candSlot);
    scratch.visitedStates.add(key);
    externalStateSet?.add(key);
    scratch.visitedCells.add(
      ((Math.floor((ships.x[candSlot] ?? 0) / 12) + 16) << 8) |
        (Math.floor((ships.z[candSlot] ?? 0) / 12) + 16),
    );

    const absHeel = Math.abs(ships.heel[candSlot] ?? 0);
    if (absHeel > maxHeelRad) maxHeelRad = absHeel;
    if ((t & 3) === 0) {
      const clr = prog.actions.get_clearance(ships.x[candSlot] ?? 0, ships.z[candSlot] ?? 0, 0.0);
      if (clr < minClearance) minClearance = clr;
    }

    for (let c = 0; c < contacts.len; c++) {
      const kind = contacts.kind[c] ?? 0;
      const aIdx = contacts.a_idx[c] ?? -1;
      const bIdx = contacts.b_idx[c] ?? -1;
      if (kind === 1 && (aIdx === candSlot || bIdx === candSlot)) combatEventMask |= 1 << 4;
      if (kind === 2 && aIdx === candSlot) combatEventMask |= 1 << 5;
      if (kind === 3 && aIdx === candSlot) {
        boundaryContacts += 1;
        combatEventMask |= 1 << 6;
      }
      if (kind === 4 && bIdx >= 0 && bIdx < 32) {
        if ((ships.team[bIdx] ?? 0) !== candTeam) combatEventMask |= 1 << 7;
        else combatEventMask |= 1 << 8;
      }
    }

    if ((ships.status[candSlot] ?? 2) === 0 && (ships.sail[candSlot] ?? 0) !== 0) {
      const spd = Math.hypot(ships.vx[candSlot] ?? 0, ships.vz[candSlot] ?? 0);
      if (spd < 0.25) {
        consecStuck += 1;
        if (consecStuck > 300) softLock = true;
      } else {
        consecStuck = 0;
      }
    } else {
      consecStuck = 0;
    }

    if ((t & 31) === 0 && !checkFiniteAndBounds(prog, arenaR)) {
      nanOrOob = true;
      break;
    }
    if ((ep.done[0] ?? 0) === 1) break;
  }

  if (!nanOrOob && !checkFiniteAndBounds(prog, arenaR)) nanOrOob = true;

  const waveSlams = match.wave_slam_count[0] ?? 0;
  let breachedSections = 0;
  for (let i = 0; i < Math.min(ships.len, 32); i++) {
    breachedSections += ships.breached_count[(ships.order[i] ?? 0) & 31] ?? 0;
  }
  const debrisSpawned = match.debris_spawned[0] ?? 0;
  if (waveSlams > 0) combatEventMask |= 1 << 9;
  if (breachedSections > 0) combatEventMask |= 1 << 10;
  if (debrisSpawned > 0) combatEventMask |= 1 << 11;

  const survived = (ships.status[candSlot] ?? 2) === 0;
  const distinctCombatEvents = popcount32(combatEventMask);
  const uniqueStates = scratch.visitedStates.size;
  const uniqueCells = scratch.visitedCells.size;

  let fitness =
    uniqueStates * 1.5 +
    uniqueCells * 1.2 +
    distinctCombatEvents * 14.0 +
    Math.min(18.0, waveSlams * 0.04) * (survived ? 1.0 : 0.4) +
    Math.min(20.0, breachedSections * 6.0) +
    Math.min(10.0, debrisSpawned * 0.5) +
    (boundaryContacts > 0 ? 12.0 : 0.0) +
    (survived ? 14.0 : 0.0);

  if (nanOrOob || softLock) fitness -= 500.0;

  return {
    fitness,
    candidateTeam: candTeam,
    uniqueStates,
    uniqueCells,
    distinctCombatEvents,
    combatEventMask,
    ticks,
    survived,
    waveSlams,
    breachedSections,
    debrisSpawned,
    boundaryContacts,
    minClearance: Number.isFinite(minClearance) ? minClearance : 0,
    maxHeelRad,
    nanOrOob,
    softLock,
  };
}
