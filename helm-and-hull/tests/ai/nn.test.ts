// Wasm SIMD128 Micro-NN inference, binary weight codec, and scripted captain symmetry tests.

import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import * as gameMod from "../../dist/helm-and-hull/program.js";
import * as mlpMod from "../../dist/mlp/program.js";
import { decodeActionToCommand } from "../../ai/policy.ts";
import { computeScriptedCommand, createShipCommand } from "../../ai/scripted.ts";
import { auditWasmSimd128, auditWasmSimdOpcodes } from "../../harness/sim-loader.ts";
import {
  MLP_INPUT_DIM,
  MLP_OUTPUT_DIM,
  MLP_WEIGHT_BYTES,
  MLP_WEIGHT_COUNT,
  createWasmMlpRunner,
  decodeWeightsBinary,
  encodeWeightsBinary,
} from "@hull-lang/engine/parts/nn/weights";

const ROOT = resolve(import.meta.dir, "../..");
const AI_DIR = resolve(ROOT, "ai");

/** Builds a valid minimal scalar Wasm module containing `repeat` x `i32.const 125; drop` (bytes `0x41 0xfd 0x00 0x1a`). */
function buildScalarConst125Wasm(repeat: number): Uint8Array {
  const instrs: number[] = [];
  for (let i = 0; i < repeat; i++) instrs.push(0x41, 0xfd, 0x00, 0x1a);
  instrs.push(0x0b);
  const body = [0x00, ...instrs]; // 0 local decls + body
  const codeSectionPayload = [0x01, body.length, ...body]; // 1 function
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, // magic + v1
    0x01, 0x04, 0x01, 0x60, 0x00, 0x00,             // Type section: () -> ()
    0x03, 0x02, 0x01, 0x00,                         // Function section: 1 func of type 0
    0x0a, codeSectionPayload.length, ...codeSectionPayload, // Code section
  ]);
}

describe("Wasm SIMD128 Micro-NN bytecode & weight codec", () => {
  test("dist/mlp/program.wasm is valid Wasm with >= 10 real SIMD128 0xFD instructions and matches DO bundle", () => {
    const wasmPath = resolve(ROOT, "dist/mlp/program.wasm");
    const doWasmPath = resolve(ROOT, "net/do-server/wasm/mlp_infer.wasm");
    expect(existsSync(wasmPath)).toBe(true);
    expect(existsSync(doWasmPath)).toBe(true);
    const bytes = new Uint8Array(readFileSync(wasmPath));
    const doBytes = new Uint8Array(readFileSync(doWasmPath));
    expect(WebAssembly.validate(bytes)).toBe(true);
    expect(auditWasmSimdOpcodes(bytes).simdOpcodeCount).toBeGreaterThanOrEqual(10);
    expect(doBytes).toEqual(bytes);
  });

  test("negative: scalar Wasm module with 10x i32.const 125 (0x41 0xfd 0x00) reports 0 SIMD128 opcodes", () => {
    const scalarWasm = buildScalarConst125Wasm(10);
    expect(WebAssembly.validate(scalarWasm)).toBe(true);
    expect(auditWasmSimdOpcodes(scalarWasm).simdOpcodeCount).toBe(0);
    expect(() => auditWasmSimd128(scalarWasm, 1)).toThrow(/Wasm SIMD128 audit failed/);
  });

  test("decodeWeightsBinary / encodeWeightsBinary roundtrips and rejects corrupt or NaN weights", () => {
    const valid = new Float32Array(MLP_WEIGHT_COUNT);
    for (let i = 0; i < MLP_WEIGHT_COUNT; i++) {
      valid[i] = Math.fround(Math.sin(i * 0.13) * 0.25);
    }
    const encoded = encodeWeightsBinary(valid);
    expect(encoded.byteLength).toBe(MLP_WEIGHT_BYTES);
    const decoded = decodeWeightsBinary(encoded);
    expect(decoded).toEqual(valid);

    // Wrong byte length must throw.
    expect(() => decodeWeightsBinary(encoded.subarray(0, MLP_WEIGHT_BYTES - 4))).toThrow();
    expect(() => decodeWeightsBinary(new Uint8Array(16))).toThrow();

    // NaN and Infinity weights must throw in both decoder and runner.
    const nanBytes = encoded.slice();
    new DataView(nanBytes.buffer).setFloat32(128, Number.NaN, true);
    expect(() => decodeWeightsBinary(nanBytes)).toThrow(/Non-finite/);

    const infWeights = valid.slice();
    infWeights[42] = Number.POSITIVE_INFINITY;
    const mlpProg = mlpMod.createProgram();
    try {
      const runner = createWasmMlpRunner(mlpProg);
      expect(() => runner.loadWeights(infWeights)).toThrow(/Non-finite/);
      expect(() => runner.loadWeightsBinary(nanBytes)).toThrow(/Non-finite/);
    } finally {
      mlpProg.dispose();
    }
  });
});

describe("Trained Wasm SIMD128 policies & zero-NaN rollouts", () => {
  test("createWasmMlpRunner executes goal_captain.bin & curiosity_explorer.bin with finite clamped actions", () => {
    const stems = ["goal_captain", "curiosity_explorer"] as const;
    for (const stem of stems) {
      const binPath = resolve(AI_DIR, `${stem}.bin`);
      expect(existsSync(binPath)).toBe(true);
      const raw = readFileSync(binPath);
      const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
      expect(bytes.byteLength).toBe(MLP_WEIGHT_BYTES);

      const mlpProg = mlpMod.createProgram();
      const simProg = gameMod.createProgram();
      try {
        const runner = createWasmMlpRunner(mlpProg);
        runner.loadWeightsBinary(bytes);

        simProg.actions.reset_match(stem === "goal_captain" ? 42 : 77);
        const actionOut = new Float32Array(MLP_OUTPUT_DIM);
        const cmdOut = createShipCommand();
        const startX = simProg.tables.Ships.x[0] ?? 0;
        const startZ = simProg.tables.Ships.z[0] ?? 0;

        for (let t = 0; t < 180; t++) {
          const obs = simProg.tables.AgentObs.obs;
          runner.inferVector(obs, 0, actionOut);
          const rudder = actionOut[0] ?? Number.NaN;
          const aimYaw = actionOut[1] ?? Number.NaN;
          const sailSig = actionOut[2] ?? Number.NaN;
          expect(Number.isFinite(rudder)).toBe(true);
          expect(Math.abs(rudder)).toBeLessThanOrEqual(1.0);
          expect(Number.isFinite(aimYaw)).toBe(true);
          expect(Math.abs(aimYaw)).toBeLessThanOrEqual(1.0);
          expect(Number.isFinite(sailSig)).toBe(true);
          expect(Math.abs(sailSig)).toBeLessThanOrEqual(1.0);

          decodeActionToCommand(actionOut, simProg.tables.Ships.yaw[0] ?? 0, cmdOut);
          expect(cmdOut.rudder).toBeGreaterThanOrEqual(-1);
          expect(cmdOut.rudder).toBeLessThanOrEqual(1);
          expect([-1, 0, 1]).toContain(cmdOut.sailCmd);
          expect(Number.isFinite(cmdOut.aimYaw)).toBe(true);
          expect(cmdOut.buttons & ~0x0f).toBe(0);

          simProg.actions.set_input(0, cmdOut.rudder, cmdOut.sailCmd, cmdOut.aimYaw, cmdOut.buttons);
          computeScriptedCommand(simProg, 1, cmdOut);
          simProg.actions.set_input(1, cmdOut.rudder, cmdOut.sailCmd, cmdOut.aimYaw, cmdOut.buttons);
          simProg.actions.step_tick();

          const x0 = simProg.tables.Ships.x[0] ?? Number.NaN;
          const z0 = simProg.tables.Ships.z[0] ?? Number.NaN;
          expect(Number.isFinite(x0) && Number.isFinite(z0)).toBe(true);
          expect(Math.hypot(x0, z0)).toBeLessThan(200);
          if ((simProg.tables.Episode.done[0] ?? 0) !== 0) break;
        }

        // Ship must actually move (no soft-lock at spawn).
        const moved = Math.hypot(
          (simProg.tables.Ships.x[0] ?? 0) - startX,
          (simProg.tables.Ships.z[0] ?? 0) - startZ,
        );
        expect(moved).toBeGreaterThan(2.0);
        expect(MLP_INPUT_DIM).toBe(64);
      } finally {
        mlpProg.dispose();
        simProg.dispose();
      }
    }
  });
});

describe("Scripted captain West/East mirror symmetry", () => {
  test("computeScriptedCommand produces exact mirror commands across symmetric duel spawn", () => {
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match(42);
      const cmd0 = createShipCommand();
      const cmd1 = createShipCommand();

      // At symmetric spawn: Ship 0 at (-30, 0) yaw +PI/2, Ship 1 at (+30, 0) yaw -PI/2, wind along +Z.
      computeScriptedCommand(prog, 0, cmd0);
      computeScriptedCommand(prog, 1, cmd1);
      expect(Math.abs(cmd0.rudder + cmd1.rudder)).toBeLessThan(1e-6);
      expect(cmd0.sailCmd).toBe(cmd1.sailCmd);
      expect(Math.abs(cmd0.aimYaw + cmd1.aimYaw)).toBeLessThan(1e-6);
      expect(cmd0.buttons).toBe(cmd1.buttons);

      // Verify symmetry holds at close broadside combat range too (mirror X -> -X, yaw -> -yaw).
      const { Ships } = prog.tables;
      Ships.x[0] = -14; Ships.z[0] = 0; Ships.yaw[0] = 0.25;
      Ships.x[1] = 14;  Ships.z[1] = 0; Ships.yaw[1] = -0.25;
      computeScriptedCommand(prog, 0, cmd0);
      computeScriptedCommand(prog, 1, cmd1);
      expect(Math.abs(cmd0.rudder + cmd1.rudder)).toBeLessThan(1e-6);
      expect(cmd0.sailCmd).toBe(cmd1.sailCmd);
      expect(Math.abs(cmd0.aimYaw + cmd1.aimYaw)).toBeLessThan(1e-6);
    } finally {
      prog.dispose();
    }
  });
});
