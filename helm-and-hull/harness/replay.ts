#!/usr/bin/env bun
// Version-1 input tapes & Wave 4 v2 CaptureEnvelope exact replay (`endSlabHash` verification).

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { decodeBytesBase64, type CaptureCommand, type CaptureEnvelope } from "@hull-lang/engine/core/host/capture";
import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { compareSemantic, extractSemanticSummary, type SemanticSummary } from "./semantic.ts";
import {
  ENGINE_ROOT,
  formatSlabHash,
  loadCompiledGame,
  resetMatch,
  type HelmHullModule,
  type SimHullProgram,
} from "./sim-loader.ts";

export { compareSemantic, ENGINE_ROOT, extractSemanticSummary, loadCompiledGame, type SemanticSummary };
export const TAPE_SCHEMA_VERSION = 1;

export interface RawShipInput {
  readonly rudder?: number;
  readonly sail_cmd?: number;
  readonly sailCmd?: number;
  readonly aim_yaw?: number;
  readonly aimYaw?: number;
  readonly buttons?: number;
}

export interface NormalizedShipInput {
  readonly rudder: number;
  readonly sail_cmd: number;
  readonly aim_yaw: number;
  readonly buttons: number;
}

export interface InputTape {
  readonly version: 1;
  readonly seed: number;
  readonly layoutHash: string;
  readonly shipCount: number;
  readonly ticks: readonly (readonly NormalizedShipInput[])[];
}

export interface RecordTapeOptions {
  readonly seed?: number;
  readonly shipCount?: number;
  readonly maxTicks?: number;
  readonly stopOnDone?: boolean;
  readonly getInput: (prog: SimHullProgram, slot: number, tick: number) => RawShipInput;
}

export interface ReplayTapeOptions {
  readonly snapshotTicks?: readonly number[];
  readonly snapshotEvery?: number;
  readonly onTick?: (tickNum: number, rt: SlabRuntime<SimHullProgram>) => void;
}

export interface ReplayTapeResult {
  readonly finalHash: number;
  readonly finalSlabHash: string;
  readonly semanticSummary: SemanticSummary;
  readonly snapshots: Map<number, Uint8Array>;
  readonly ticksExecuted: number;
  readonly layoutHashMatch: boolean;
  readonly totalBytes: number;
}

export interface CaptureReplayResult {
  readonly verified: boolean;
  readonly layoutHashMatch: boolean;
  readonly expectedEndSlabHash: string;
  readonly actualEndSlabHash: string;
  readonly startTick: number;
  readonly endTick: number;
  readonly ticksReplayed: number;
  readonly commandsApplied: number;
  readonly semanticSummary: SemanticSummary;
}

export function normalizeInput(raw?: RawShipInput): NormalizedShipInput {
  return {
    rudder: Math.fround(raw?.rudder ?? 0),
    sail_cmd: (raw?.sail_cmd ?? raw?.sailCmd ?? 0) | 0,
    aim_yaw: Math.fround(raw?.aim_yaw ?? raw?.aimYaw ?? 0),
    buttons: (raw?.buttons ?? 0) >>> 0,
  };
}

export function isCaptureEnvelope(val: unknown): val is CaptureEnvelope {
  if (typeof val !== "object" || val === null) return false;
  if (!("version" in val) || val.version !== 2) return false;
  if (!("startSlabBase64" in val) || typeof val.startSlabBase64 !== "string") return false;
  if (!("endSlabHash" in val) || typeof val.endSlabHash !== "string") return false;
  if (!("commands" in val) || !Array.isArray(val.commands)) return false;
  if (!("startTick" in val) || typeof val.startTick !== "number") return false;
  if (!("endTick" in val) || typeof val.endTick !== "number") return false;
  return "layoutHash" in val && typeof val.layoutHash === "string";
}

export function validateTape(tape: unknown): asserts tape is InputTape {
  if (typeof tape !== "object" || tape === null) throw new Error("Tape must be an object");
  if (!("version" in tape) || tape.version !== TAPE_SCHEMA_VERSION) {
    throw new Error(`Unsupported tape version (expected ${TAPE_SCHEMA_VERSION})`);
  }
  if (!("seed" in tape) || typeof tape.seed !== "number" || !Number.isInteger(tape.seed)) {
    throw new Error("Tape seed must be an integer");
  }
  if (!("layoutHash" in tape) || typeof tape.layoutHash !== "string" || tape.layoutHash.length === 0) {
    throw new Error("Tape layoutHash must be non-empty string");
  }
  if (!("shipCount" in tape) || typeof tape.shipCount !== "number" || tape.shipCount < 1 || tape.shipCount > 32) {
    throw new Error("Tape shipCount must be in 1..32");
  }
  if (!("ticks" in tape) || !Array.isArray(tape.ticks)) {
    throw new Error("Tape ticks must be an array");
  }
}

function resolveRuntime(
  progOrMod: SlabRuntime<SimHullProgram> | HelmHullModule,
): { readonly rt: SlabRuntime<SimHullProgram>; readonly owned: boolean } {
  if (progOrMod instanceof SlabRuntime) return { rt: progOrMod, owned: false };
  return { rt: new SlabRuntime<SimHullProgram>(progOrMod), owned: true };
}

export function recordTape(
  progOrMod: SlabRuntime<SimHullProgram> | HelmHullModule,
  opts: RecordTapeOptions,
): InputTape {
  const { rt, owned } = resolveRuntime(progOrMod);
  const seed = (opts.seed ?? 42) >>> 0;
  const shipCount = opts.shipCount ?? 2;
  const maxTicks = opts.maxTicks ?? 600;
  const stopOnDone = opts.stopOnDone ?? true;

  try {
    resetMatch(rt.program, seed, shipCount);
    const ticks: NormalizedShipInput[][] = [];
    for (let t = 0; t < maxTicks; t++) {
      const frame: NormalizedShipInput[] = [];
      for (let slot = 0; slot < shipCount; slot++) {
        const inp = normalizeInput(opts.getInput(rt.program, slot, t));
        frame.push(inp);
        rt.program.actions.set_input(slot, inp.rudder, inp.sail_cmd, inp.aim_yaw, inp.buttons);
      }
      ticks.push(frame);
      const stepRes = rt.safeStep((p) => p.actions.step_tick(), "step_tick");
      if (!stepRes.ok) {
        throw new Error(`recordTape trapped at tick ${stepRes.trap.tick}: ${stepRes.trap.message}`);
      }
      if (stopOnDone && (rt.program.tables.Episode.done[0] ?? 0) === 1) break;
    }
    return { version: TAPE_SCHEMA_VERSION, seed, layoutHash: rt.layout.layoutHash, shipCount, ticks };
  } finally {
    if (owned) rt.dispose();
  }
}

export function replayTape(
  progOrMod: SlabRuntime<SimHullProgram> | HelmHullModule,
  tape: InputTape,
  opts: ReplayTapeOptions = {},
): ReplayTapeResult {
  validateTape(tape);
  const { rt, owned } = resolveRuntime(progOrMod);
  const snapSet = opts.snapshotTicks ? new Set(opts.snapshotTicks) : null;
  const snapEvery = opts.snapshotEvery ?? 0;
  const snapshots = new Map<number, Uint8Array>();

  try {
    resetMatch(rt.program, tape.seed, tape.shipCount);
    if (snapSet?.has(0) || snapEvery > 0) snapshots.set(0, rt.snapshot());

    for (let t = 0; t < tape.ticks.length; t++) {
      const frame = tape.ticks[t] ?? [];
      for (let slot = 0; slot < frame.length; slot++) {
        const inp = normalizeInput(frame[slot]);
        rt.program.actions.set_input(slot, inp.rudder, inp.sail_cmd, inp.aim_yaw, inp.buttons);
      }
      const stepRes = rt.safeStep((p) => p.actions.step_tick(), "step_tick");
      if (!stepRes.ok) {
        throw new Error(`replayTape trapped at tick ${stepRes.trap.tick}: ${stepRes.trap.message}`);
      }
      const tickNum = t + 1;
      if (snapSet?.has(tickNum) || (snapEvery > 0 && tickNum % snapEvery === 0)) {
        snapshots.set(tickNum, rt.snapshot());
      }
      opts.onTick?.(tickNum, rt);
    }

    return {
      finalHash: rt.program.actions.state_hash() >>> 0,
      finalSlabHash: formatSlabHash(rt.program.actions.hull_slab_hash()),
      semanticSummary: extractSemanticSummary(rt),
      snapshots,
      ticksExecuted: tape.ticks.length,
      layoutHashMatch: rt.layout.layoutHash === tape.layoutHash,
      totalBytes: rt.layout.totalBytes,
    };
  } finally {
    if (owned) rt.dispose();
  }
}

/** Replays a Wave 4 v2 `CaptureEnvelope` (`startSlabBase64` + `commands`) and verifies exact `endSlabHash`. */
export function replayCaptureEnvelope(
  progOrMod: SlabRuntime<SimHullProgram> | HelmHullModule,
  envelope: CaptureEnvelope,
): CaptureReplayResult {
  if (!isCaptureEnvelope(envelope)) throw new Error("Invalid CaptureEnvelope v2 payload");
  const { rt, owned } = resolveRuntime(progOrMod);

  try {
    rt.restore(decodeBytesBase64(envelope.startSlabBase64));

    const byTick = new Map<number, CaptureCommand[]>();
    for (let i = 0; i < envelope.commands.length; i++) {
      const cmd = envelope.commands[i];
      if (!cmd) continue;
      const list = byTick.get(cmd.tick) ?? [];
      list.push(cmd);
      byTick.set(cmd.tick, list);
    }

    let commandsApplied = 0;
    const totalTicks = Math.max(0, envelope.endTick - envelope.startTick);
    for (let step = 0; step < totalTicks; step++) {
      const tick = envelope.startTick + step;
      const cmds = byTick.get(tick);
      if (cmds) {
        for (let i = 0; i < cmds.length; i++) {
          const c = cmds[i];
          if (!c) continue;
          rt.program.actions.set_input(
            c.slot,
            Math.fround(c.axisX),
            Math.round(c.axisY) | 0,
            Math.fround(c.aimYaw),
            c.buttons >>> 0,
          );
          commandsApplied += 1;
        }
      }
      const stepRes = rt.safeStep((p) => p.actions.step_tick(), "step_tick");
      if (!stepRes.ok) {
        throw new Error(`replayCaptureEnvelope trapped at tick ${stepRes.trap.tick}: ${stepRes.trap.message}`);
      }
    }

    const actualEndSlabHash = formatSlabHash(rt.program.actions.hull_slab_hash());
    return {
      verified: actualEndSlabHash === envelope.endSlabHash,
      layoutHashMatch: rt.layout.layoutHash === envelope.layoutHash,
      expectedEndSlabHash: envelope.endSlabHash,
      actualEndSlabHash,
      startTick: envelope.startTick,
      endTick: envelope.endTick,
      ticksReplayed: totalTicks,
      commandsApplied,
      semanticSummary: extractSemanticSummary(rt),
    };
  } finally {
    if (owned) rt.dispose();
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const fileArg = process.argv[2];
  if (!fileArg) {
    console.error("Usage: bun harness/replay.ts <capture-v2-or-tape-v1.json>");
    process.exit(1);
  }
  const mod = await loadCompiledGame("helm-and-hull");
  const payload: unknown = JSON.parse(readFileSync(resolve(fileArg), "utf8"));
  if (isCaptureEnvelope(payload)) {
    const res = replayCaptureEnvelope(mod, payload);
    console.log(JSON.stringify(res, null, 2));
    process.exit(res.verified ? 0 : 1);
  }
  validateTape(payload);
  const res = replayTape(mod, payload);
  console.log(
    JSON.stringify(
      { finalHash: res.finalHash, finalSlabHash: res.finalSlabHash, ticksExecuted: res.ticksExecuted, layoutHashMatch: res.layoutHashMatch },
      null,
      2,
    ),
  );
}
