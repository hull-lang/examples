// Shared types, disjoint seed spaces, Wasm SIMD128 rollout scratch, and state quantization.

import { createShipCommand, type ShipCommand } from "../ai/scripted.ts";
import {
  createActionOut,
  createWasmMlpRunner,
  hashSeedU32,
  MLP_WEIGHT_COUNT,
  type ActionOut,
  type WasmMlpRunner,
} from "@hull-lang/engine/parts/nn/weights";
import {
  createCompiledMlpProgram,
  type MlpWasmModule,
  type SimHullProgram,
} from "./sim-loader.ts";

export type TeamSide = 0 | 1;
export type OpponentKind =
  | "Scripted"
  | "AggroBroadside"
  | "KiteSniper"
  | "Rammer"
  | "FuzzChaos"
  | "Idle"
  | "SelfPlay"
  | "RandomNN";

// Strictly disjoint seed intervals (zero train/checkpoint/held-out/balance leakage).
export const TRAIN_SEED_MIN = 1_000_000;
export const TRAIN_SEED_SPAN = 900_000;
export const CHECKPOINT_GOAL_SEEDS: readonly number[] = Array.from({ length: 20 }, (_, i) => 2_000_001 + i * 17);
export const CHECKPOINT_CURIOSITY_SEEDS: readonly number[] = Array.from({ length: 10 }, (_, i) => 2_500_001 + i * 31);
export const HELDOUT_GOAL_SEEDS_100: readonly number[] = Array.from({ length: 100 }, (_, i) => 3_000_001 + i * 29);
export const HELDOUT_CURIOSITY_SEEDS_20: readonly number[] = Array.from({ length: 20 }, (_, i) => 4_000_001 + i * 37);
export const BALANCE_GATE_SEEDS_40: readonly number[] = Array.from({ length: 40 }, (_, i) => 5_000_001 + i * 41);

export function trainSeedFor(baseSeed: number, gen: number, salt: number): number {
  const h = hashSeedU32(baseSeed ^ Math.imul(gen + 1, 2654435761) ^ Math.imul(salt + 1, 2246822519));
  return TRAIN_SEED_MIN + (h % TRAIN_SEED_SPAN);
}

export interface GoalScenario {
  readonly seed: number;
  readonly shipCount: number;
  readonly candidateTeam: TeamSide;
  readonly opponent: OpponentKind;
  readonly opponentSeed?: number;
  readonly maxTicks: number;
}

export interface CuriosityScenario {
  readonly seed: number;
  readonly shipCount: number;
  readonly candidateTeam: TeamSide;
  readonly opponent: OpponentKind;
  readonly maxTicks: number;
}

export interface GoalEpisodeResult {
  readonly fitness: number;
  readonly outcome: number;
  readonly candidateTeam: TeamSide;
  readonly won: boolean;
  readonly lost: boolean;
  readonly draw: boolean;
  readonly finished: boolean;
  readonly unfinished: boolean;
  readonly westWon: boolean;
  readonly eastWon: boolean;
  readonly ticks: number;
  readonly survivalTicks: number;
  readonly damageDealt: number;
  readonly damageTaken: number;
  readonly ownBroadsideHits: number;
  readonly candAliveEnd: number;
  readonly enemyAliveEnd: number;
  readonly stuckTicks: number;
  readonly nanOrOob: boolean;
  readonly softLock: boolean;
  readonly speedWinAnomaly: boolean;
}

export interface CuriosityEpisodeResult {
  readonly fitness: number;
  readonly candidateTeam: TeamSide;
  readonly uniqueStates: number;
  readonly uniqueCells: number;
  readonly distinctCombatEvents: number;
  readonly combatEventMask: number;
  readonly ticks: number;
  readonly survived: boolean;
  readonly waveSlams: number;
  readonly breachedSections: number;
  readonly debrisSpawned: number;
  readonly boundaryContacts: number;
  readonly minClearance: number;
  readonly maxHeelRad: number;
  readonly nanOrOob: boolean;
  readonly softLock: boolean;
}

export interface WasmRolloutScratch {
  readonly candRunner: WasmMlpRunner;
  readonly oppRunner: WasmMlpRunner;
  readonly randOppWeights: Float32Array;
  randOppSeed: number;
  readonly act0: ActionOut;
  readonly act1: ActionOut;
  readonly cmd0: ShipCommand;
  readonly cmd1: ShipCommand;
  readonly visitedStates: Set<number>;
  readonly visitedCells: Set<number>;
  dispose(): void;
}

export function createWasmRolloutScratch(mlpMod: MlpWasmModule): WasmRolloutScratch {
  const candRunner = createWasmMlpRunner(createCompiledMlpProgram(mlpMod));
  const oppRunner = createWasmMlpRunner(createCompiledMlpProgram(mlpMod));
  return {
    candRunner,
    oppRunner,
    randOppWeights: new Float32Array(MLP_WEIGHT_COUNT),
    randOppSeed: -1,
    act0: createActionOut(),
    act1: createActionOut(),
    cmd0: createShipCommand(),
    cmd1: createShipCommand(),
    visitedStates: new Set<number>(),
    visitedCells: new Set<number>(),
    dispose(): void {
      candRunner.dispose();
      oppRunner.dispose();
    },
  };
}

export function isActionFinite(a: ActionOut): boolean {
  return (
    Number.isFinite(a.rudder) && Math.abs(a.rudder) <= 1.0001 &&
    Number.isFinite(a.aim_yaw) && Math.abs(a.aim_yaw) <= 1.0001 &&
    Number.isFinite(a.sail_signal) && Math.abs(a.sail_signal) <= 1.0001 &&
    Number.isFinite(a.fire_port_logit) && Math.abs(a.fire_port_logit) <= 1.0001 &&
    Number.isFinite(a.fire_stbd_logit) && Math.abs(a.fire_stbd_logit) <= 1.0001 &&
    Number.isFinite(a.brace_logit) && Math.abs(a.brace_logit) <= 1.0001
  );
}

export function applySlotCommand(prog: SimHullProgram, slot: number, cmd: ShipCommand): void {
  prog.actions.set_input(slot, Math.fround(cmd.rudder), cmd.sailCmd | 0, Math.fround(cmd.aimYaw), cmd.buttons >>> 0);
}

/** Lossless 32-bit quantized state key using live `Environment.wind_angle[0]`. */
export function computeQuantizedStateKey(prog: SimHullProgram, slot: number): number {
  const ships = prog.tables.Ships;
  const env = prog.tables.Environment;
  const sections = prog.tables.HullSections;

  const s = slot & 31;
  const x = ships.x[s] ?? 0;
  const z = ships.z[s] ?? 0;
  const yaw = ships.yaw[s] ?? 0;
  const qx = Math.floor(x / 12);
  const qz = Math.floor(z / 12);
  const qyaw = Math.floor((yaw + Math.PI) / 0.78);
  const sail = (ships.sail[s] ?? 0) & 3;

  let relWind = (env.wind_angle[0] ?? 0) - yaw;
  while (relWind > Math.PI) relWind -= Math.PI * 2;
  while (relWind < -Math.PI) relWind += Math.PI * 2;
  const windSector = Math.floor((relWind + Math.PI) / 0.78);

  const secBase = s * 6;
  const dmgMask =
    (((sections.state[secBase + 0] ?? 0) & 3) << 0) |
    (((sections.state[secBase + 1] ?? 0) & 3) << 2) |
    (((sections.state[secBase + 2] ?? 0) & 3) << 4) |
    (((sections.state[secBase + 3] ?? 0) & 3) << 6) |
    (((sections.state[secBase + 4] ?? 0) & 3) << 8) |
    (((sections.state[secBase + 5] ?? 0) & 3) << 10);

  const qxCl = Math.max(0, Math.min(31, qx + 16));
  const qzCl = Math.max(0, Math.min(31, qz + 16));
  const qyawCl = Math.max(0, Math.min(15, qyaw));
  const windCl = Math.max(0, Math.min(15, windSector));

  return (qxCl | (qzCl << 5) | (qyawCl << 10) | (sail << 14) | (windCl << 16) | (dmgMask << 20)) >>> 0;
}
