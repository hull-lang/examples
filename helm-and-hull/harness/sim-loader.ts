// Compiled Wasm module loader, SIMD128 binary auditor, and typed SlabRuntime helpers.

import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type {
  HullProgramBase,
  HullProgramModuleLike,
  RichHullLayout,
} from "@hull-lang/engine/core/host/slab_codec";
import type {
  HullLayout as SimHullLayout,
  HullProgram as SimHullProgram,
} from "../dist/helm-and-hull/program.js";
import type {
  HullLayout as MlpHullLayout,
  HullProgram as MlpHullProgram,
} from "../dist/mlp/program.js";
import type { WasmMlpProgramLike } from "@hull-lang/engine/parts/nn/weights";

const THIS_DIR = dirname(fileURLToPath(import.meta.url));
export const ENGINE_ROOT = resolve(THIS_DIR, "..");

export interface HelmHullModule extends HullProgramModuleLike<SimHullProgram> {
  readonly HULL_LAYOUT: SimHullLayout & RichHullLayout;
  readonly WASM_BYTES: Uint8Array;
  readonly createProgram: (memory?: WebAssembly.Memory) => SimHullProgram;
}

export interface MlpWasmModule {
  readonly HULL_LAYOUT: MlpHullLayout;
  readonly WASM_BYTES: Uint8Array;
  readonly createProgram: (memory?: WebAssembly.Memory) => MlpHullProgram;
}

export interface SimdAuditResult {
  readonly totalBytes: number;
  readonly codeSectionBytes: number;
  readonly simdOpcodeCount: number;
}

export const MIN_REQUIRED_SIMD128_OPCODES = 10;

export function formatSlabHash(hashU32: number): string {
  return (hashU32 >>> 0).toString(16).padStart(8, "0");
}

/** Resets a Helm & Hull simulation with explicit ship count via `reset_match_ex`. */
export function resetMatch(prog: SimHullProgram, seed: number, shipCount = 2): void {
  prog.actions.hull_reset_authoritative();
  prog.actions.reset_match_ex(seed >>> 0, shipCount | 0);
}

interface Cursor { pos: number }

function readUleb128(bytes: Uint8Array, cur: Cursor, limit: number): number {
  let result = 0;
  let shift = 0;
  while (cur.pos < limit) {
    const byte = bytes[cur.pos++] ?? 0;
    result |= (byte & 0x7f) << shift;
    if ((byte & 0x80) === 0) break;
    shift += 7;
  }
  return result >>> 0;
}

function skipLeb128(bytes: Uint8Array, cur: Cursor, limit: number): void {
  while (cur.pos < limit) {
    const byte = bytes[cur.pos++] ?? 0;
    if ((byte & 0x80) === 0) break;
  }
}

function decodeCodeSectionSimdCount(bytes: Uint8Array, start: number, end: number): number {
  const cur: Cursor = { pos: start };
  const funcCount = readUleb128(bytes, cur, end);
  let simdCount = 0;

  for (let f = 0; f < funcCount && cur.pos < end; f++) {
    const bodySize = readUleb128(bytes, cur, end);
    const bodyEnd = Math.min(end, cur.pos + bodySize);
    const localDecls = readUleb128(bytes, cur, bodyEnd);
    for (let l = 0; l < localDecls && cur.pos < bodyEnd; l++) {
      skipLeb128(bytes, cur, bodyEnd);
      cur.pos = Math.min(bodyEnd, cur.pos + 1);
    }

    while (cur.pos < bodyEnd) {
      const op = bytes[cur.pos++] ?? 0;
      if (op === 0x02 || op === 0x03 || op === 0x04 || op === 0xd0) {
        skipLeb128(bytes, cur, bodyEnd);
      } else if (
        op === 0x0c || op === 0x0d || op === 0x10 || op === 0xd2 ||
        (op >= 0x20 && op <= 0x26) || op === 0x3f || op === 0x40 ||
        op === 0x41 || op === 0x42
      ) {
        skipLeb128(bytes, cur, bodyEnd);
      } else if (op === 0x0e) {
        const count = readUleb128(bytes, cur, bodyEnd);
        for (let k = 0; k <= count && cur.pos < bodyEnd; k++) skipLeb128(bytes, cur, bodyEnd);
      } else if (op === 0x11 || (op >= 0x28 && op <= 0x3e)) {
        skipLeb128(bytes, cur, bodyEnd);
        skipLeb128(bytes, cur, bodyEnd);
      } else if (op === 0x1c) {
        const count = readUleb128(bytes, cur, bodyEnd);
        cur.pos = Math.min(bodyEnd, cur.pos + count);
      } else if (op === 0x43) {
        cur.pos = Math.min(bodyEnd, cur.pos + 4);
      } else if (op === 0x44) {
        cur.pos = Math.min(bodyEnd, cur.pos + 8);
      } else if (op === 0xfc) {
        const sub = readUleb128(bytes, cur, bodyEnd);
        if (sub === 8 || sub === 10 || sub === 12 || sub === 14) {
          skipLeb128(bytes, cur, bodyEnd);
          skipLeb128(bytes, cur, bodyEnd);
        } else if (sub === 9 || sub === 11 || sub === 13 || (sub >= 15 && sub <= 17)) {
          skipLeb128(bytes, cur, bodyEnd);
        }
      } else if (op === 0xfd) {
        simdCount += 1;
        const sub = readUleb128(bytes, cur, bodyEnd);
        if ((sub >= 0 && sub <= 11) || sub === 92 || sub === 93) {
          skipLeb128(bytes, cur, bodyEnd);
          skipLeb128(bytes, cur, bodyEnd);
        } else if (sub === 12 || sub === 13) {
          cur.pos = Math.min(bodyEnd, cur.pos + 16);
        } else if (sub >= 21 && sub <= 34) {
          cur.pos = Math.min(bodyEnd, cur.pos + 1);
        } else if (sub >= 84 && sub <= 91) {
          skipLeb128(bytes, cur, bodyEnd);
          skipLeb128(bytes, cur, bodyEnd);
          cur.pos = Math.min(bodyEnd, cur.pos + 1);
        }
      }
    }
    cur.pos = bodyEnd;
  }
  return simdCount;
}

/** Decodes Wasm Code-section instructions and counts real `0xFD` SIMD128 prefix instructions. */
export function auditWasmSimdOpcodes(wasmBytes: Uint8Array): SimdAuditResult {
  if (
    wasmBytes.byteLength < 8 ||
    wasmBytes[0] !== 0x00 ||
    wasmBytes[1] !== 0x61 ||
    wasmBytes[2] !== 0x73 ||
    wasmBytes[3] !== 0x6d
  ) {
    throw new Error("Invalid Wasm binary header (missing \\0asm magic)");
  }

  const cur: Cursor = { pos: 8 };
  let codeSectionBytes = 0;
  let simdOpcodeCount = 0;

  while (cur.pos < wasmBytes.byteLength) {
    const sectionId = wasmBytes[cur.pos++] ?? 0;
    const sectionSize = readUleb128(wasmBytes, cur, wasmBytes.byteLength);
    const sectionEnd = Math.min(wasmBytes.byteLength, cur.pos + sectionSize);
    if (sectionId === 10) {
      codeSectionBytes += sectionEnd - cur.pos;
      simdOpcodeCount += decodeCodeSectionSimdCount(wasmBytes, cur.pos, sectionEnd);
    }
    cur.pos = sectionEnd;
  }

  return {
    totalBytes: wasmBytes.byteLength,
    codeSectionBytes,
    simdOpcodeCount,
  };
}

/**
 * Decodes a Wasm binary's Code section (section id 10) and asserts >= `minOpcodes` real `0xFD` SIMD128 instructions.
 */
export function auditWasmSimd128(
  wasmBytes: Uint8Array,
  minOpcodes = MIN_REQUIRED_SIMD128_OPCODES,
): SimdAuditResult {
  const res = auditWasmSimdOpcodes(wasmBytes);
  if (res.simdOpcodeCount < minOpcodes) {
    throw new Error(
      `Wasm SIMD128 audit failed: found ${res.simdOpcodeCount} 0xFD opcodes in code section (expected >= ${minOpcodes})`,
    );
  }
  return res;
}

let cachedSimdAudit: SimdAuditResult | null = null;

/** Audits `dist/mlp/program.wasm` once per process and asserts >= 10 real SIMD128 opcodes. */
export function assertMlpSimd128(minOpcodes = MIN_REQUIRED_SIMD128_OPCODES): SimdAuditResult {
  if (cachedSimdAudit !== null && cachedSimdAudit.simdOpcodeCount >= minOpcodes) {
    return cachedSimdAudit;
  }
  const wasmPath = resolve(ENGINE_ROOT, "dist", "mlp", "program.wasm");
  if (!existsSync(wasmPath)) {
    throw new Error(`Compiled MLP Wasm binary not found at ${wasmPath}`);
  }
  const bytes = new Uint8Array(readFileSync(wasmPath));
  cachedSimdAudit = auditWasmSimd128(bytes, minOpcodes);
  return cachedSimdAudit;
}

export function isHelmHullModule(val: unknown): val is HelmHullModule {
  if (typeof val !== "object" || val === null) return false;
  if (!("HULL_LAYOUT" in val) || !("createProgram" in val) || !("WASM_BYTES" in val)) {
    return false;
  }
  return (
    typeof val.HULL_LAYOUT === "object" &&
    val.HULL_LAYOUT !== null &&
    typeof val.createProgram === "function" &&
    val.WASM_BYTES instanceof Uint8Array
  );
}

/** Loads compiled `dist/helm-and-hull/program.js` (or an alternate compiled game module). */
export async function loadCompiledGame(game = "helm-and-hull"): Promise<HelmHullModule> {
  if (game === "helm-and-hull") {
    const mod = await import("../dist/helm-and-hull/program.js");
    return mod;
  }
  const modPath = resolve(ENGINE_ROOT, "dist", game, "program.js");
  if (!existsSync(modPath)) {
    throw new Error(`Compiled game module not found at ${modPath}`);
  }
  const loaded: unknown = await import(pathToFileURL(modPath).href);
  if (!isHelmHullModule(loaded)) {
    throw new Error(`Module at ${modPath} does not match HelmHullModule contract`);
  }
  return loaded;
}

/** Loads compiled `dist/mlp/program.js` after auditing `dist/mlp/program.wasm` for SIMD128. */
export async function loadCompiledMlp(): Promise<MlpWasmModule> {
  assertMlpSimd128();
  const mod = await import("../dist/mlp/program.js");
  auditWasmSimd128(mod.WASM_BYTES);
  return mod;
}

export function createCompiledMlpProgram(mod: MlpWasmModule): MlpHullProgram & WasmMlpProgramLike {
  return mod.createProgram();
}

export type { HullProgramBase, MlpHullProgram, SimHullLayout, SimHullProgram };
