// Canonical Helm & Hull AI captain policy runner.
// Neural inference runs strictly via compiled `parts/nn/mlp_infer.hull` Wasm SIMD128
// (`createWasmMlpRunner` + `decodeWeightsBinary`) with ZERO duplicate JS forward pass
// and ZERO silent fallback when loading NN weights fails.

import { loadMlpProgram } from "@hull-lang/engine/parts/nn/mlp";
import {
  createWasmMlpRunner,
  decodeWeightsBinary,
  MLP_INPUT_DIM,
  MLP_OUTPUT_DIM,
  type WasmMlpProgramLike,
} from "@hull-lang/engine/parts/nn/weights";
import { BTN_BRACE, BTN_FIRE_PORT, BTN_FIRE_STBD, BTN_RAM } from "../host/controls";
import type { HullProgram } from "../sim.hull?wasm";
import { computeScriptedCommand, createShipCommand, type ShipCommand } from "./scripted";

const TAU = Math.PI * 2;
const MAX_SHIPS = 32;

export type CaptainPolicyMode = "nn" | "scripted";

export interface CaptainPolicy {
  readonly mode: CaptainPolicyMode;
  readonly label: string;
  readonly disposed: boolean;
  computeCommand(prog: HullProgram, slot: number, out: ShipCommand): ShipCommand;
  dispose(): void;
}

export interface LoadNnPolicyOptions {
  /** Optional pre-instantiated compiled `mlp_infer.hull` Wasm program (for headless/worker hosts). */
  readonly mlpProgram?: WasmMlpProgramLike;
  readonly signal?: AbortSignal;
  readonly label?: string;
}

export interface StepAllAiSlotsOptions {
  /** Optional separate policy for ships on the same team as `controlledSlot` in fleet battles. */
  readonly allyPolicy?: CaptainPolicy;
  /** Optional hook invoked right after each AI `set_input` (e.g. for replay capture recording). */
  readonly onCommand?: (slot: number, cmd: Readonly<ShipCommand>) => void;
}

function wrapAngle(a: number): number {
  if (!Number.isFinite(a)) return 0;
  const r = (((a + Math.PI) % TAU) + TAU) % TAU - Math.PI;
  return r === -Math.PI ? Math.PI : r;
}

function clampFinite(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < lo ? lo : v > hi ? hi : v;
}

/** Zero-allocation decoder from 6-lane Wasm MLP tanh outputs to clamped `ShipCommand`. */
export function decodeActionToCommand(action: Float32Array, shipYaw: number, out: ShipCommand): ShipCommand {
  const rudder = Math.fround(clampFinite(action[0] ?? 0, -1, 1));
  const aimRaw = clampFinite(action[1] ?? 0, -1, 1);
  const sailSig = clampFinite(action[2] ?? 0, -1, 1);
  const firePortLogit = action[3] ?? 0;
  const fireStbdLogit = action[4] ?? 0;
  const braceLogit = action[5] ?? 0;
  const sailCmd: -1 | 0 | 1 = sailSig > 0.25 ? 1 : sailSig < -0.25 ? -1 : 0;
  const aimYaw = Math.fround(wrapAngle(shipYaw + aimRaw * Math.PI));

  let buttons = 0;
  if (Number.isFinite(firePortLogit) && firePortLogit > 0.3) buttons |= BTN_FIRE_PORT;
  if (Number.isFinite(fireStbdLogit) && fireStbdLogit > 0.3) buttons |= BTN_FIRE_STBD;
  if (Number.isFinite(braceLogit)) {
    if (braceLogit > 0.2) buttons |= BTN_BRACE;
    else if (braceLogit < -0.55 && sailSig > 0.4) buttons |= BTN_RAM;
  }

  out.rudder = rudder;
  out.sailCmd = sailCmd;
  out.aimYaw = aimYaw;
  out.buttons = buttons;
  return out;
}

/** Creates a deterministic scripted captain policy (zero Wasm MLP allocation). */
export function createScriptedPolicy(label = "Scripted Broadside"): CaptainPolicy {
  let disposed = false;
  return {
    mode: "scripted",
    label,
    get disposed() {
      return disposed;
    },
    computeCommand(prog: HullProgram, slot: number, out: ShipCommand): ShipCommand {
      if (disposed) throw new Error("CaptainPolicy has been disposed");
      return computeScriptedCommand(prog, slot, out);
    },
    dispose(): void {
      disposed = true;
    },
  };
}

/**
 * Synchronously wraps a compiled `parts/nn/mlp_infer.hull` Wasm program and decoded weights
 * into a zero-allocation `CaptainPolicy` (`mode: "nn"`). Throws on invalid/non-finite weights.
 */
export function createNnPolicy(
  mlpProgram: WasmMlpProgramLike,
  weights: Float32Array | Uint8Array | ArrayBuffer,
  label = "Neural Captain (Wasm SIMD128)",
): CaptainPolicy {
  const f32Weights =
    weights instanceof Float32Array
      ? weights
      : decodeWeightsBinary(weights instanceof Uint8Array ? weights : new Uint8Array(weights));
  const runner = createWasmMlpRunner(mlpProgram, f32Weights);
  const scratchAction = new Float32Array(MLP_OUTPUT_DIM);
  let disposed = false;

  return {
    mode: "nn",
    label,
    get disposed() {
      return disposed;
    },
    computeCommand(prog: HullProgram, slot: number, out: ShipCommand): ShipCommand {
      if (disposed) throw new Error("CaptainPolicy has been disposed");
      const s = slot & 31;
      const { Ships, AgentObs } = prog.tables;
      if ((Ships.status[s] ?? 2) !== 0) {
        out.rudder = 0;
        out.sailCmd = 0;
        out.aimYaw = 0;
        out.buttons = 0;
        return out;
      }
      runner.inferVector(AgentObs.obs, s * MLP_INPUT_DIM, scratchAction);
      return decodeActionToCommand(scratchAction, Ships.yaw[s] ?? 0, out);
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      runner.dispose();
    },
  };
}

async function resolveWeightBytes(
  urlOrBytes: string | URL | Uint8Array | ArrayBuffer,
  signal?: AbortSignal,
): Promise<Uint8Array> {
  if (urlOrBytes instanceof Uint8Array) return urlOrBytes;
  if (urlOrBytes instanceof ArrayBuffer) return new Uint8Array(urlOrBytes);
  if (typeof fetch !== "function") {
    throw new Error(`Cannot fetch NN weights "${String(urlOrBytes)}": global fetch is unavailable`);
  }
  const init: RequestInit = signal !== undefined ? { signal } : {};
  const res = await fetch(urlOrBytes, init);
  if (!res.ok) {
    throw new Error(`Failed to fetch NN weights from "${String(urlOrBytes)}" (HTTP ${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

/**
 * Loads raw float32 `.bin` weights and instantiates compiled `parts/nn/mlp_infer.hull?wasm`.
 * Fails fast on fetch errors, HTTP non-2xx, bad weight byte length, non-finite weights, or Wasm errors;
 * NEVER silently degrades to scripted mode while advertising `mode: "nn"`.
 */
export async function loadNnPolicy(
  urlOrBytes: string | URL | Uint8Array | ArrayBuffer,
  opts: LoadNnPolicyOptions = {},
): Promise<CaptainPolicy> {
  const bytes = await resolveWeightBytes(urlOrBytes, opts.signal);
  const f32Weights = decodeWeightsBinary(bytes);

  let ownedProgram: WasmMlpProgramLike | null = null;
  let mlpProgram = opts.mlpProgram;
  if (mlpProgram === undefined) {
    ownedProgram = await loadMlpProgram(opts.signal);
    mlpProgram = ownedProgram;
  }

  try {
    if (opts.signal?.aborted) throw new Error("Aborted while initializing NN policy");
    return createNnPolicy(mlpProgram, f32Weights, opts.label);
  } catch (err) {
    ownedProgram?.dispose?.();
    throw err;
  }
}

const STEP_SCRATCH_CMD = createShipCommand();

/**
 * Steps all AI-controlled ship slots across both 1v1 duel and 16v16 fleet battles.
 * Pass `controlledSlot = null` when all ships are AI-controlled (e.g. attract/ready mode).
 */
export function stepAllAiSlots(
  prog: HullProgram,
  controlledSlot: number | null,
  policy: CaptainPolicy,
  opts: StepAllAiSlotsOptions = {},
): void {
  const { Ships } = prog.tables;
  const n = Math.min(Ships.len, MAX_SHIPS);
  const playerSlot = controlledSlot !== null && controlledSlot >= 0 && controlledSlot < MAX_SHIPS ? controlledSlot & 31 : -1;
  const playerTeam = playerSlot >= 0 ? (Ships.team[playerSlot] ?? 0) : -1;
  const allyPolicy = opts.allyPolicy;
  const onCommand = opts.onCommand;

  for (let i = 0; i < n; i++) {
    const slot = (Ships.order[i] ?? 0) & 31;
    if (slot === playerSlot) continue;

    if ((Ships.status[slot] ?? 2) !== 0) {
      STEP_SCRATCH_CMD.rudder = 0;
      STEP_SCRATCH_CMD.sailCmd = 0;
      STEP_SCRATCH_CMD.aimYaw = 0;
      STEP_SCRATCH_CMD.buttons = 0;
      prog.actions.set_input(slot, 0, 0, 0, 0);
      onCommand?.(slot, STEP_SCRATCH_CMD);
      continue;
    }

    const activePolicy =
      allyPolicy !== undefined && playerTeam >= 0 && (Ships.team[slot] ?? 0) === playerTeam
        ? allyPolicy
        : policy;
    activePolicy.computeCommand(prog, slot, STEP_SCRATCH_CMD);
    prog.actions.set_input(
      slot,
      STEP_SCRATCH_CMD.rudder,
      STEP_SCRATCH_CMD.sailCmd,
      STEP_SCRATCH_CMD.aimYaw,
      STEP_SCRATCH_CMD.buttons,
    );
    onCommand?.(slot, STEP_SCRATCH_CMD);
  }
}
