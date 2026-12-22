// Canonical Wasm SIMD128 Micro-NN backfill + deterministic scripted fallback
// for disconnected human slots in an authoritative MatchRoom.

import {
  MLP_INPUT_DIM,
  MLP_WEIGHT_COUNT,
  createActionOut,
  createWasmMlpRunner,
  decodeWeightsBinary,
  type ActionOut,
  type WasmMlpProgramLike,
} from "@hull-lang/engine/parts/nn/weights";
import { NEUTRAL_INPUT, quantizeInput, type QuantizedInput } from "./protocol";

const BTN_FIRE_PORT = 1;
const BTN_FIRE_STBD = 2;
const BTN_BRACE = 4;
const BTN_RAM_BOOST = 8;

/** Minimal simulation view required by MatchRoom & BackfillController. */
export interface RoomSimLayout {
  readonly layoutHash: string;
  readonly buildHash: string;
  readonly totalBytes: number;
  readonly minPages: number;
  readonly episodeDoneOffset: number;
  readonly episodeOutcomeOffset: number;
  readonly agentObsOffset: number;
  readonly shipsStatusOffset: number;
  readonly shipsXOffset: number;
  readonly shipsZOffset: number;
  readonly shipsYawOffset: number;
  readonly shipsSailOffset: number;
  readonly shipsPortCdOffset: number;
  readonly shipsStbdCdOffset: number;
}

export interface MatchRoomSim {
  readonly memory: WebAssembly.Memory;
  readonly layout: RoomSimLayout;
  hull_reset_authoritative?: () => void;
  resetMatch(seed: number, shipCount: number): void;
  setInput(slot: number, rudder: number, sailCmd: number, aimYaw: number, buttons: number): void;
  stepTick(): void;
  slabHash(): number;
  readEpisodeDone(): boolean;
  readEpisodeOutcome(): number;
}

export interface BackfillController {
  computeInput(sim: MatchRoomSim, slot: number, tick: number): QuantizedInput;
  dispose?(): void;
}

export interface CompiledHullLayoutLike {
  readonly layoutHash: string;
  readonly buildHash?: string;
  readonly totalBytes: number;
  readonly minPages: number;
  readonly tables: {
    readonly Episode: { readonly columns: { readonly done: { readonly offset: number }; readonly outcome: { readonly offset: number } } };
    readonly AgentObs: { readonly columns: { readonly obs: { readonly offset: number } } };
    readonly Ships: {
      readonly columns: {
        readonly status: { readonly offset: number };
        readonly x: { readonly offset: number };
        readonly z: { readonly offset: number };
        readonly yaw: { readonly offset: number };
        readonly sail: { readonly offset: number };
        readonly port_cd: { readonly offset: number };
        readonly stbd_cd: { readonly offset: number };
      };
    };
  };
}

export interface CompiledSimProgramLike {
  readonly memory: WebAssembly.Memory;
  readonly actions: {
    readonly hull_reset_authoritative?: () => void;
    readonly reset_match_ex?: (seed: number, ship_count: number) => void;
    readonly reset_match?: (seed: number) => void;
    readonly set_input: (slot: number, rudder: number, sail_cmd: number, aim_yaw: number, buttons: number) => void;
    readonly step_tick: () => void;
    readonly hull_slab_hash: () => number;
  };
}

export function extractRoomSimLayout(hullLayout: CompiledHullLayoutLike): RoomSimLayout {
  return {
    layoutHash: hullLayout.layoutHash,
    buildHash: hullLayout.buildHash ?? "0000000000000000",
    totalBytes: hullLayout.totalBytes,
    minPages: hullLayout.minPages,
    episodeDoneOffset: hullLayout.tables.Episode.columns.done.offset,
    episodeOutcomeOffset: hullLayout.tables.Episode.columns.outcome.offset,
    agentObsOffset: hullLayout.tables.AgentObs.columns.obs.offset,
    shipsStatusOffset: hullLayout.tables.Ships.columns.status.offset,
    shipsXOffset: hullLayout.tables.Ships.columns.x.offset,
    shipsZOffset: hullLayout.tables.Ships.columns.z.offset,
    shipsYawOffset: hullLayout.tables.Ships.columns.yaw.offset,
    shipsSailOffset: hullLayout.tables.Ships.columns.sail.offset,
    shipsPortCdOffset: hullLayout.tables.Ships.columns.port_cd.offset,
    shipsStbdCdOffset: hullLayout.tables.Ships.columns.stbd_cd.offset,
  };
}

export function createProgramSimAdapter(
  program: CompiledSimProgramLike,
  hullLayout: CompiledHullLayoutLike,
): MatchRoomSim {
  const layout = extractRoomSimLayout(hullLayout);
  let cachedBuf = program.memory.buffer;
  let view = new DataView(cachedBuf);
  const getView = (): DataView => {
    if (program.memory.buffer !== cachedBuf) {
      cachedBuf = program.memory.buffer;
      view = new DataView(cachedBuf);
    }
    return view;
  };
  return {
    memory: program.memory,
    layout,
    hull_reset_authoritative(): void {
      program.actions.hull_reset_authoritative?.();
    },
    resetMatch(seed: number, shipCount: number): void {
      program.actions.hull_reset_authoritative?.();
      if (program.actions.reset_match_ex) program.actions.reset_match_ex(seed >>> 0, shipCount | 0);
      else if (program.actions.reset_match) program.actions.reset_match(seed >>> 0);
    },
    setInput(slot: number, rudder: number, sailCmd: number, aimYaw: number, buttons: number): void {
      program.actions.set_input(slot | 0, rudder, sailCmd | 0, aimYaw, buttons >>> 0);
    },
    stepTick(): void { program.actions.step_tick(); },
    slabHash(): number { return program.actions.hull_slab_hash() >>> 0; },
    readEpisodeDone(): boolean { return getView().getUint32(layout.episodeDoneOffset, true) !== 0; },
    readEpisodeOutcome(): number { return getView().getUint32(layout.episodeOutcomeOffset, true) & 0xff; },
  };
}

export interface MlpModuleOffsets {
  readonly minPages: number;
  readonly weightsOffset: number;
  readonly obsOffset: number;
  readonly actAimYawOffset: number;
  readonly actBraceOffset: number;
  readonly actPortOffset: number;
  readonly actStbdOffset: number;
  readonly actRudderOffset: number;
  readonly actSailOffset: number;
}

export const MLP_INFER_OFFSETS: MlpModuleOffsets = Object.freeze({
  minPages: 2,
  weightsOffset: 76,
  obsOffset: 18300,
  actAimYawOffset: 18844,
  actBraceOffset: 18848,
  actPortOffset: 18852,
  actStbdOffset: 18856,
  actRudderOffset: 18860,
  actSailOffset: 18864,
});

function isMlpExports(
  ex: WebAssembly.Exports,
): ex is WebAssembly.Exports & { readonly mlp_forward: () => void } {
  return typeof ex.mlp_forward === "function";
}

/** Instantiates a precompiled `mlp_infer.wasm` WebAssembly.Module (Cloudflare Workers compatible). */
export function createWasmMlpProgramFromModule(
  wasmMod: WebAssembly.Module,
  offsets: MlpModuleOffsets = MLP_INFER_OFFSETS,
): WasmMlpProgramLike {
  const memory = new WebAssembly.Memory({ initial: offsets.minPages });
  const instance = new WebAssembly.Instance(wasmMod, { env: { memory } });
  if (!isMlpExports(instance.exports)) {
    throw new Error("Compiled mlp_infer.wasm is missing mlp_forward export");
  }
  const buf = memory.buffer;
  const forward = instance.exports.mlp_forward;
  return {
    tables: {
      MlpWeights: { data: new Float32Array(buf, offsets.weightsOffset, MLP_WEIGHT_COUNT) },
      MlpObs: { data: new Float32Array(buf, offsets.obsOffset, MLP_INPUT_DIM) },
      MlpAction: {
        rudder: new Float32Array(buf, offsets.actRudderOffset, 1),
        aim_yaw: new Float32Array(buf, offsets.actAimYawOffset, 1),
        sail_signal: new Float32Array(buf, offsets.actSailOffset, 1),
        fire_port_logit: new Float32Array(buf, offsets.actPortOffset, 1),
        fire_stbd_logit: new Float32Array(buf, offsets.actStbdOffset, 1),
        brace_logit: new Float32Array(buf, offsets.actBraceOffset, 1),
      },
    },
    actions: { mlp_forward: forward },
  };
}

function wrapSignedAngle(rad: number): number {
  const tau = Math.PI * 2;
  let r = rad;
  while (r > Math.PI) r -= tau;
  while (r < -Math.PI) r += tau;
  return r;
}

function decodeMlpActionToQuantized(action: ActionOut, shipYaw: number): QuantizedInput {
  const rudder = Math.fround(Math.max(-1, Math.min(1, action.rudder)));
  const sailCmd = action.sail_signal > 0.25 ? 1 : action.sail_signal < -0.25 ? -1 : 0;
  const aimYaw = Math.fround(wrapSignedAngle(shipYaw + action.aim_yaw * Math.PI));
  let buttons = 0;
  if (action.fire_port_logit > 0.0) buttons |= BTN_FIRE_PORT;
  if (action.fire_stbd_logit > 0.0) buttons |= BTN_FIRE_STBD;
  if (action.brace_logit > 0.0) buttons |= BTN_BRACE;
  else if (action.brace_logit < -0.55 && action.sail_signal > 0.4) buttons |= BTN_RAM_BOOST;
  return quantizeInput({ rudder, sailCmd, aimYaw, buttons });
}

/**
 * Canonical Wasm SIMD128 NN backfill controller wired to compiled `parts/nn/mlp_infer.hull`
 * + `goal_captain.bin` weights. Zero per-tick heap allocations on the inference hot path.
 */
export function createWasmNnBackfill(
  mlpProgram: WasmMlpProgramLike,
  weights: Float32Array | Uint8Array | ArrayBuffer,
): BackfillController {
  const f32Weights =
    weights instanceof Float32Array
      ? weights
      : decodeWeightsBinary(weights instanceof Uint8Array ? weights : new Uint8Array(weights));
  const runner = createWasmMlpRunner(mlpProgram, f32Weights);
  const scratchAction = createActionOut();

  let cachedBuf: ArrayBuffer | null = null;
  let cachedObs: Float32Array | null = null;
  let cachedView: DataView | null = null;

  return {
    computeInput(sim: MatchRoomSim, slot: number): QuantizedInput {
      const buf = sim.memory.buffer;
      if (cachedBuf !== buf || cachedObs === null || cachedView === null) {
        cachedBuf = buf;
        cachedObs = new Float32Array(buf, sim.layout.agentObsOffset, 32 * MLP_INPUT_DIM);
        cachedView = new DataView(buf);
      }
      const status = cachedView.getUint8(sim.layout.shipsStatusOffset + slot);
      if (status !== 0) return NEUTRAL_INPUT;
      const shipYaw = cachedView.getFloat32(sim.layout.shipsYawOffset + slot * 4, true);
      runner.infer(cachedObs, slot * MLP_INPUT_DIM, scratchAction);
      return decodeMlpActionToQuantized(scratchAction, shipYaw);
    },
    dispose(): void {
      runner.dispose();
    },
  };
}

/** Deterministic zero-alloc scripted broadside fallback when no NN weights are loaded. */
export function createScriptedBackfill(): BackfillController {
  let cachedBuf: ArrayBuffer | null = null;
  let cachedView: DataView | null = null;

  return {
    computeInput(sim: MatchRoomSim, slot: number): QuantizedInput {
      const buf = sim.memory.buffer;
      if (cachedBuf !== buf || cachedView === null) {
        cachedBuf = buf;
        cachedView = new DataView(buf);
      }
      const status = cachedView.getUint8(sim.layout.shipsStatusOffset + slot);
      if (status !== 0) return NEUTRAL_INPUT;

      const enemy = slot === 0 ? 1 : 0;
      const mx = cachedView.getFloat32(sim.layout.shipsXOffset + slot * 4, true);
      const mz = cachedView.getFloat32(sim.layout.shipsZOffset + slot * 4, true);
      const myYaw = cachedView.getFloat32(sim.layout.shipsYawOffset + slot * 4, true);
      const ex = cachedView.getFloat32(sim.layout.shipsXOffset + enemy * 4, true);
      const ez = cachedView.getFloat32(sim.layout.shipsZOffset + enemy * 4, true);

      const dx = ex - mx;
      const dz = ez - mz;
      const dist = Math.hypot(dx, dz);
      const bearing = Math.atan2(dx, dz);
      const orbitDir = (slot & 1) === 0 ? 1 : -1;
      const desiredYaw =
        dist > 46
          ? wrapSignedAngle(bearing + orbitDir * 0.45)
          : wrapSignedAngle(bearing + orbitDir * 1.45);
      const rudder = Math.max(-1, Math.min(1, wrapSignedAngle(desiredYaw - myYaw) * 1.65));

      let buttons = 0;
      const rel = wrapSignedAngle(bearing - myYaw);
      if (dist < 62) {
        const stbdCd = cachedView.getFloat32(sim.layout.shipsStbdCdOffset + slot * 4, true);
        const portCd = cachedView.getFloat32(sim.layout.shipsPortCdOffset + slot * 4, true);
        if (Math.abs(rel - Math.PI * 0.5) < 0.44 && stbdCd <= 0.01) buttons |= BTN_FIRE_STBD;
        else if (Math.abs(rel + Math.PI * 0.5) < 0.44 && portCd <= 0.01) buttons |= BTN_FIRE_PORT;
      }

      const curSail = cachedView.getUint8(sim.layout.shipsSailOffset + slot);
      const targetSail = dist > 42 ? 2 : 1;
      const sailCmd = curSail < targetSail ? 1 : curSail > targetSail ? -1 : 0;
      return quantizeInput({ rudder, sailCmd, aimYaw: bearing, buttons });
    },
  };
}
