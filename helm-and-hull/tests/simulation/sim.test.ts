// Simulation determinism, rollback, reset-leak, combat physics, mesh codec, and slab codec tests.

import { describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { resolveHullBin } from "@hull-lang/vite";
import { restoreSlab, snapshotSlab, writeRawElement, type RichHullLayout } from "@hull-lang/engine/core/host/slab_codec";
import { diffSlabs } from "@hull-lang/engine/core/host/slab_diff";
import { findMeshDescriptor, parseMegaBufManifest, validateMegaBuf } from "@hull-lang/engine/core/mesh/codec";
import { parseGlb } from "@hull-lang/engine/core/mesh/glb";
import * as gameMod from "../../dist/helm-and-hull/program.js";
import type { HullProgram } from "../../dist/helm-and-hull/program.d.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
function makeHullEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) out[k] = v;
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const HULL_ENV = makeHullEnv();
const FIRE_STBD = 2, BRACE = 4;

function runHull(args: string[]): string {
  const proc = Bun.spawnSync([HULL_BIN, ...args], { cwd: ROOT, env: HULL_ENV, stdout: "pipe", stderr: "pipe" });
  if (proc.exitCode !== 0) throw new Error(`hull ${args.join(" ")} failed (${proc.exitCode}): ${proc.stderr.toString()}`);
  return proc.stdout.toString();
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function spawnShot(
  prog: HullProgram,
  p: { x: number; y: number; z: number; vx: number; vy: number; vz: number },
): void {
  const { Ships, Projectiles } = prog.tables;
  Projectiles.len = 1; Projectiles.order[0] = 0; Projectiles.alive[0] = 1;
  Projectiles.owner[0] = Ships.self_h[0] ?? 0; Projectiles.owner_slot[0] = 0;
  Projectiles.shooter_collider[0] = Ships.collider_idx[0] ?? -1; Projectiles.team[0] = 0;
  Projectiles.x[0] = p.x; Projectiles.y[0] = p.y; Projectiles.z[0] = p.z;
  Projectiles.vx[0] = p.vx; Projectiles.vy[0] = p.vy; Projectiles.vz[0] = p.vz;
  Projectiles.damage[0] = 22; Projectiles.life[0] = 2.0;
}

function buildTestGlb(gltfObj: Record<string, unknown>, binData: Uint8Array): Uint8Array {
  const jsonRaw = new TextEncoder().encode(JSON.stringify(gltfObj));
  const jsonPad = (jsonRaw.byteLength + 3) & ~3;
  const binPad = (binData.byteLength + 3) & ~3;
  const totalLen = 28 + jsonPad + binPad;
  const out = new Uint8Array(totalLen);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, 0x46546c67, true); dv.setUint32(4, 2, true); dv.setUint32(8, totalLen, true);
  dv.setUint32(12, jsonPad, true); dv.setUint32(16, 0x4e4f534a, true);
  out.set(jsonRaw, 20);
  for (let i = jsonRaw.byteLength; i < jsonPad; i++) out[20 + i] = 0x20;
  const binHdr = 20 + jsonPad;
  dv.setUint32(binHdr, binPad, true); dv.setUint32(binHdr + 4, 0x004e4942, true);
  out.set(binData, binHdr + 8);
  return out;
}

describe("Hull compiler budgets, rollback & reset-leak checks", () => {
  test("hull check --budget passes on sim.hull", () => {
    expect(runHull(["check", "--budget", "sim.hull"])).toMatch(/budget\[PASS\]/);
  });

  test("hull run --rollback-check and --reset-leak-check pass bit-exact on sim.hull", () => {
    const parsed: unknown = JSON.parse(
      runHull([
        "run",
        "--json",
        "sim.hull",
        "--rollback-check=reset_match(42):step_tick:120:30",
        "--reset-leak-check=reset_match(42):step_tick",
      ]),
    );
    expect(isRecord(parsed) && parsed["ok"] === true).toBe(true);
    if (!isRecord(parsed)) return;
    const rb = parsed["rollback_check"], rl = parsed["reset_leak_check"];
    expect(isRecord(rb) && rb["ok"] === true && rb["diff_bytes"] === 0).toBe(true);
    expect(isRecord(rl) && rl["ok"] === true && rl["diff_bytes"] === 0).toBe(true);
  });
});

describe("Helm & Hull combat physics & slab invariants", () => {
  test("Ship i hits Rock i for all i in 0..7 with zero owner_idx collision", () => {
    const prog = gameMod.createProgram();
    try {
      for (let i = 0; i < 8; i++) {
        prog.actions.reset_match_ex(42, 16);
        const { Ships, Obstacles, Contacts } = prog.tables;
        Ships.x[i] = (Obstacles.x[i] ?? 0) - ((Obstacles.radius[i] ?? 10) + 6.0);
        Ships.y[i] = 3.0;
        Ships.z[i] = Obstacles.z[i] ?? 0;
        Ships.yaw[i] = 0; Ships.vx[i] = 0; Ships.vz[i] = 0;
        prog.actions.set_input(i, 0, 0, Math.PI * 0.5, FIRE_STBD);
        let hitRockI = false;
        for (let step = 0; step < 12 && !hitRockI; step++) {
          prog.actions.step_tick();
          prog.actions.set_input(i, 0, 0, 0, 0);
          for (let c = 0; c < Contacts.len; c++) {
            if (Contacts.kind[c] === 5 && Contacts.b_idx[c] === i) { hitRockI = true; break; }
          }
        }
        expect(hitRockI).toBe(true);
      }
    } finally {
      prog.dispose();
    }
  });

  test("bow-tip grazing raycast hits ship OBB beyond bounding circle", () => {
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match(42);
      const { Ships, Match } = prog.tables;
      Ships.x[1] = 0; Ships.y[1] = 0; Ships.z[1] = 0; Ships.vx[1] = 0; Ships.vz[1] = 0; Ships.yaw[1] = 0;
      Ships.x[0] = -60; Ships.z[0] = 0;
      const hpBefore = Ships.hp[1] ?? 0;
      // z = 5.05 is outside bounding circle radius 4.6, inside rotated OBB half_len 5.4.
      spawnShot(prog, { x: -4.0, y: 2.0, z: 5.05, vx: 480, vy: 0, vz: 0 });
      prog.actions.step_tick();
      expect(Match.broadside_hits[0]).toBe(1);
      expect(Ships.hp[1] ?? 0).toBeLessThan(hpBefore);
    } finally {
      prog.dispose();
    }
  });

  test("plunging shot resolves solid ship hit before water splash", () => {
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match(42);
      const { Ships, Match } = prog.tables;
      Ships.x[1] = 0; Ships.y[1] = 0; Ships.z[1] = 0; Ships.vx[1] = 0; Ships.vz[1] = 0; Ships.yaw[1] = 0;
      const hpBefore = Ships.hp[1] ?? 0;
      spawnShot(prog, { x: 0, y: 6.5, z: 0, vx: 0, vy: -600, vz: 0 });
      prog.actions.step_tick();
      expect(Match.broadside_hits[0]).toBe(1);
      expect(Ships.hp[1] ?? 0).toBeLessThan(hpBefore);
    } finally {
      prog.dispose();
    }
  });

  test("swapped Ship 0/1 angled ram produces identical HP deltas and synced Transforms/Colliders", () => {
    const runRam = (swapped: boolean) => {
      const prog = gameMod.createProgram();
      try {
        prog.actions.reset_match(42);
        const { Ships, Transforms, Colliders } = prog.tables;
        const a = swapped ? 1 : 0, b = swapped ? 0 : 1;
        Ships.x[a] = -7.2; Ships.z[a] = 0; Ships.yaw[a] = Math.PI * 0.44; Ships.vx[a] = 14; Ships.vz[a] = 2;
        Ships.x[b] = 0;    Ships.z[b] = 0; Ships.yaw[b] = -Math.PI * 0.2; Ships.vx[b] = -6; Ships.vz[b] = 3;
        const hpA0 = Ships.hp[a] ?? 0, hpB0 = Ships.hp[b] ?? 0;
        prog.actions.step_tick();
        for (const s of [0, 1]) {
          const ti = Ships.transform_idx[s] ?? -1, ci = Ships.collider_idx[s] ?? -1;
          expect(Transforms.pos_x[ti]).toBe(Ships.x[s]); expect(Transforms.pos_z[ti]).toBe(Ships.z[s]);
          expect(Colliders.pos_x[ci]).toBe(Ships.x[s]); expect(Colliders.pos_z[ci]).toBe(Ships.z[s]);
        }
        return { dA: hpA0 - (Ships.hp[a] ?? 0), dB: hpB0 - (Ships.hp[b] ?? 0) };
      } finally {
        prog.dispose();
      }
    };
    const rNorm = runRam(false), rSwap = runRam(true);
    expect(rNorm.dA).toBeGreaterThan(0);
    expect(rNorm.dB).toBeGreaterThan(rNorm.dA);
    expect(Math.abs(rNorm.dA - rSwap.dA)).toBeLessThan(1e-3);
    expect(Math.abs(rNorm.dB - rSwap.dB)).toBeLessThan(1e-3);
  });

  test("neutral vs braced input produces distinct hull_slab_hash()", () => {
    const a = gameMod.createProgram(), b = gameMod.createProgram();
    try {
      a.actions.reset_match(42); b.actions.reset_match(42);
      a.actions.set_input(0, 0, 0, 0, 0); b.actions.set_input(0, 0, 0, 0, BRACE);
      a.actions.step_tick(); b.actions.step_tick();
      expect(a.actions.hull_slab_hash() >>> 0).not.toBe(b.actions.hull_slab_hash() >>> 0);
    } finally {
      a.dispose(); b.dispose();
    }
  });

  test("hitstop 1-tick fire tap latches and fires on first unfrozen tick; frozen projectiles hold prev == curr", () => {
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match(42);
      const { Match, Ships, Projectiles } = prog.tables;
      prog.actions.set_input(0, 0, 0, Math.PI * 0.5, FIRE_STBD);
      prog.actions.step_tick();
      const shotsAfterFirst = Match.total_shots[0] ?? 0;
      expect(shotsAfterFirst).toBeGreaterThan(0);
      expect(Projectiles.len).toBeGreaterThan(0);

      Ships.stbd_cd[0] = 0; Ships.stbd_cannon[0] = 0; Match.freeze_ticks[0] = 2;
      prog.actions.set_input(0, 0, 0, Math.PI * 0.5, FIRE_STBD);
      prog.actions.step_tick();
      expect(Match.total_shots[0]).toBe(shotsAfterFirst);
      const ps = (Projectiles.order[0] ?? 0) & 255;
      expect([Projectiles.prev_x[ps], Projectiles.prev_y[ps], Projectiles.prev_z[ps]]).toEqual([
        Projectiles.x[ps], Projectiles.y[ps], Projectiles.z[ps],
      ]);

      prog.actions.set_input(0, 0, 0, 0, 0);
      prog.actions.step_tick();
      expect(Match.total_shots[0]).toBe(shotsAfterFirst);

      prog.actions.set_input(0, 0, 0, 0, 0);
      prog.actions.step_tick();
      expect(Match.total_shots[0] ?? 0).toBeGreaterThan(shotsAfterFirst);
    } finally {
      prog.dispose();
    }
  });

  test("AgentObs lanes 30..63 are actively populated and 22..35 update immediately on target death", () => {
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match_ex(42, 4);
      prog.actions.step_tick();
      const obs = prog.tables.AgentObs.obs;
      let nonZeroHigh = 0;
      for (let i = 30; i < 64; i++) {
        const v = obs[i] ?? Number.NaN;
        expect(Number.isFinite(v) && v >= -1.0001 && v <= 1.0001).toBe(true);
        if (Math.abs(v) > 1e-4) nonZeroHigh += 1;
      }
      expect(nonZeroHigh).toBeGreaterThan(15);
      expect(obs[35]).toBe(1);
      expect(obs[42]).toBe(1);

      const beforeTarget = Array.from(obs.subarray(22, 36));
      const targetSlot = (prog.tables.Ships.target_h[0] ?? 0) & 0xffff;
      prog.tables.Ships.status[targetSlot] = 2;
      prog.actions.step_tick();
      expect(Array.from(obs.subarray(22, 36))).not.toEqual(beforeTarget);
      expect(obs[35]).toBe(1);
      expect(obs[42]).toBe(-1);
    } finally {
      prog.dispose();
    }
  });
});

describe("Mesh Mega-Buffer, GLB parser, and Slab codec/diff invariants", () => {
  test("live meshes.megabuf.{bin,json} validates, excludes cannon, and rejects corrupt manifest", () => {
    const rawJson: unknown = JSON.parse(readFileSync(resolve(ROOT, "assets/meshes.megabuf.json"), "utf8"));
    const binRaw = readFileSync(resolve(ROOT, "assets/meshes.megabuf.bin"));
    const bytes = new Uint8Array(binRaw.buffer, binRaw.byteOffset, binRaw.byteLength);
    const manifest = parseMegaBufManifest(rawJson);
    validateMegaBuf(manifest, bytes);
    expect(findMeshDescriptor(manifest, "cannon")).toBeUndefined();
    expect(findMeshDescriptor(manifest, "ship_hull")).toBeDefined();
    expect(() => validateMegaBuf({ ...manifest, byteLength: manifest.byteLength + 16 }, bytes)).toThrow();
  });

  test("parseGlb handles interleaved byteStride and rejects index >= 65536 under maxIndex16", () => {
    const bin = new Uint8Array(3 * 24 + 8);
    const dv = new DataView(bin.buffer);
    const pts = [[1, 2, 3, 0, 1, 0], [4, 5, 6, 1, 0, 0], [7, 8, 9, 0, 0, 1]];
    for (let i = 0; i < 3; i++) {
      const p = pts[i] ?? [0, 0, 0, 0, 1, 0];
      for (let c = 0; c < 6; c++) dv.setFloat32(i * 24 + c * 4, p[c] ?? 0, true);
    }
    dv.setUint16(72, 0, true); dv.setUint16(74, 1, true); dv.setUint16(76, 2, true);
    const glb = buildTestGlb({
      asset: { version: "2.0" },
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 72, byteStride: 24 }, { buffer: 0, byteOffset: 72, byteLength: 6 }],
      accessors: [
        { bufferView: 0, byteOffset: 0, componentType: 5126, count: 3, type: "VEC3" },
        { bufferView: 0, byteOffset: 12, componentType: 5126, count: 3, type: "VEC3" },
        { bufferView: 1, byteOffset: 0, componentType: 5123, count: 3, type: "SCALAR" },
      ],
      meshes: [{ name: "tri", primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, indices: 2 }] }],
    }, bin);

    const parsed = parseGlb(glb, { maxIndex16: true });
    expect(parsed.vertexCount).toBe(3);
    expect(parsed.positions[4]).toBe(4);
    expect(parsed.normals[4]).toBe(1);

    const bigBin = new Uint8Array(65537 * 12 + 12);
    const bigDv = new DataView(bigBin.buffer);
    bigDv.setUint32(65537 * 12, 0, true); bigDv.setUint32(65537 * 12 + 4, 1, true); bigDv.setUint32(65537 * 12 + 8, 65536, true);
    const bigGlb = buildTestGlb({
      asset: { version: "2.0" },
      bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 65537 * 12 }, { buffer: 0, byteOffset: 65537 * 12, byteLength: 12 }],
      accessors: [
        { bufferView: 0, componentType: 5126, count: 65537, type: "VEC3" },
        { bufferView: 1, componentType: 5125, count: 3, type: "SCALAR" },
      ],
      meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    }, bigBin);
    expect(() => parseGlb(bigGlb, { maxIndex16: true })).toThrow(/16-bit index limit/);
  });

  test("slab_codec rejects enum 255, slab_diff detects __gen__ mutation, and both reject truncated snapshots", () => {
    const layout: RichHullLayout = gameMod.HULL_LAYOUT;
    const prog = gameMod.createProgram();
    try {
      prog.actions.reset_match(42);
      const snapA = snapshotSlab(prog.memory, layout);
      const snapB = snapA.slice();
      const dv = new DataView(snapB.buffer, snapB.byteOffset, snapB.byteLength);
      const stateCol = gameMod.HULL_LAYOUT.tables.HullSections.columns.state;
      expect(() => writeRawElement(dv, stateCol.offset, "enum", 1, 255, layout, "SectionState")).toThrow(RangeError);

      const gensOff = gameMod.HULL_LAYOUT.tables.Ships.gensOffset;
      dv.setUint16(gensOff, (dv.getUint16(gensOff, true) + 2) & 0xffff, true);
      expect(diffSlabs(snapA, snapB, layout).some((d) => d.table === "Ships" && d.column === "__gen__" && d.row === 0)).toBe(true);

      const truncated = snapA.subarray(0, layout.totalBytes - 1);
      expect(() => diffSlabs(snapA, truncated, layout)).toThrow(RangeError);
      expect(() => restoreSlab(prog.memory, layout, truncated)).toThrow(RangeError);
    } finally {
      prog.dispose();
    }
  });
});
