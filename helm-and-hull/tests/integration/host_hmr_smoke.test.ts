// Host integration tests: atomic HMR controller, Session FSM, Capture v2 bit-exact replay,
// FPS-invariant StageClock, and Vite dev server smoke check (`runDevSmokeCheck`).

import { describe, expect, test } from "bun:test";
import { resolve } from "node:path";
import type { HullHmrModuleLike, HullSlabLayoutLike } from "@hull-lang/sdk";
import { runDevSmokeCheck } from "@hull-lang/vite";
import { createServer } from "vite";
import { decodeBytesBase64 } from "@hull-lang/engine/core/host/capture";
import * as gameMod from "../../dist/helm-and-hull/program.js";
import {
  buildFeltBadEnvelope, FeltBadCaptureRecorder, formatSlabHash,
} from "../../host/capture.ts";
import { encodeWelcome } from "../../net/protocol.ts";
import { createMockTransport } from "../../net/test_harness.ts";
import { createHmrSwapController, type HmrProgramLike } from "../../src/hmr.ts";
import { createGameSession, type SessionPhase } from "../../src/session.ts";
import type { StageClock } from "../../src/stage.ts";

const ROOT = resolve(import.meta.dir, "../..");
const HULL_BIN = process.env.HULL_BIN ?? resolve(ROOT, "../../hull/zig-out/bin/hull");

interface MockHmrProg extends HmrProgramLike {
  readonly id: string;
  readonly refreshCalls: number;
  readonly disposedCount: number;
  readonly disposed: boolean;
}

function makeMockHmrMod(
  id: string,
  layoutHash: string,
  delayMs: number,
  seedByte: number,
): HullHmrModuleLike<MockHmrProg, HullSlabLayoutLike> {
  const layout: HullSlabLayoutLike = {
    layoutHash,
    totalBytes: 64,
    tables: {
      State: {
        capacity: 4,
        totalBytes: 64,
        lenOffset: 0,
        orderOffset: 4,
        gensOffset: 12,
        columns: { val: { offset: 24, bytes: 16, elemSize: 4, len: 4 } },
      },
    },
  };
  return {
    HULL_LAYOUT: layout,
    createProgramStreaming: async () => {
      if (delayMs > 0) await new Promise((r) => setTimeout(r, delayMs));
      const memory = new WebAssembly.Memory({ initial: 1 });
      new Uint8Array(memory.buffer, 24, 16).fill(seedByte);
      let refreshCalls = 0;
      let disposedCount = 0;
      let disposed = false;
      return {
        id,
        memory,
        actions: { refresh_defs: () => { refreshCalls += 1; } },
        get refreshCalls() { return refreshCalls; },
        get disposedCount() { return disposedCount; },
        get disposed() { return disposed; },
        dispose: () => { disposed = true; disposedCount += 1; },
      };
    },
  };
}

describe("Atomic HMR swap controller (hmr.ts)", () => {
  test("drops out-of-order stale swaps, runs layout-change + refresh_defs atomically, and rolls back on error", async () => {
    const layoutChanges: string[] = [];
    const errors: unknown[] = [];
    let failNextLayoutChange = false;

    const ctrl = createHmrSwapController<MockHmrProg, HullSlabLayoutLike>({
      onLayoutChanged: async (_nextProg, nextLayout, prevLayout) => {
        if (failNextLayoutChange) throw new Error("simulated renderer rebuild failure");
        layoutChanges.push(`${prevLayout.layoutHash}->${nextLayout.layoutHash}`);
      },
      onError: (err) => { errors.push(err); },
    });

    try {
      const init = await ctrl.swap(makeMockHmrMod("v1", "hash-v1", 0, 0x2a));
      expect(init.applied).toBe(true);
      expect(ctrl.current?.id).toBe("v1");

      // Fire slow v2 (40ms) then fast v3 (5ms): v3 wins and v2 is dropped as stale.
      const pSlow = ctrl.swap(makeMockHmrMod("v2-slow", "hash-v1", 40, 0x01));
      const pFast = ctrl.swap(makeMockHmrMod("v3-fast", "hash-v1", 5, 0x02));
      const [resSlow, resFast] = await Promise.all([pSlow, pFast]);
      expect(resFast.applied).toBe(true);
      expect(resFast.stale).toBe(false);
      expect(resSlow.applied).toBe(false);
      expect(resSlow.stale).toBe(true);
      expect(ctrl.current?.id).toBe("v3-fast");
      expect(ctrl.current?.refreshCalls).toBe(1);
      // Migrated slab preserved v1's 0x2a bytes inside State.val.
      expect(new Uint8Array(ctrl.current?.memory.buffer ?? new ArrayBuffer(0), 24, 1)[0]).toBe(0x2a);

      // Layout-change swap calls refresh_defs() and onLayoutChanged atomically.
      const resLayout = await ctrl.swap(makeMockHmrMod("v4-layout", "hash-v2", 0, 0x99));
      expect(resLayout.applied).toBe(true);
      expect(resLayout.layoutChanged).toBe(true);
      expect(ctrl.current?.id).toBe("v4-layout");
      expect(ctrl.current?.refreshCalls).toBe(1);
      expect(layoutChanges).toEqual(["hash-v1->hash-v2"]);

      // Error during onLayoutChanged rolls back and keeps v4-layout active.
      failNextLayoutChange = true;
      await expect(ctrl.swap(makeMockHmrMod("v5-bad", "hash-v3", 0, 0x00))).rejects.toThrow(
        "simulated renderer rebuild failure",
      );
      expect(ctrl.current?.id).toBe("v4-layout");
      expect(ctrl.current?.disposed).toBe(false);
      expect(errors.length).toBe(1);
    } finally {
      ctrl.dispose();
    }
  });
});

describe("Game Session FSM (session.ts)", () => {
  test("preserves queued Fleet click during Loading, freezes on Ended, and halts cleanly on Failed", () => {
    const prog = gameMod.createProgram();
    const phases: SessionPhase[] = [];
    const session = createGameSession({
      initialMode: "duel",
      initialSeed: 42,
      onPhaseChange: (p) => { phases.push(p); },
    });

    try {
      expect(session.state).toBe("Loading");
      // User clicks Fleet while still Loading -> must NOT be overwritten by default duel init.
      session.selectMode("fleet");
      expect(session.mode).toBe("fleet");

      session.markReady({
        getProgram: () => prog,
        getLayout: () => gameMod.HULL_LAYOUT,
        renderer: null,
      });

      expect(session.state).toBe("Playing");
      expect(session.mode).toBe("fleet");
      expect(prog.tables.Ships.len).toBe(32);

      // Step 2 frames normally, then finish match so session enters Ended.
      expect(session.advanceFrame(1 / 60)).toBe(1);
      // Sink all Team 1 ships so next step triggers Victory -> Ended.
      for (let i = 0; i < prog.tables.Ships.len; i++) {
        const s = (prog.tables.Ships.order[i] ?? 0) & 31;
        if (prog.tables.Ships.team[s] === 1) prog.tables.Ships.status[s] = 2;
      }
      session.advanceFrame(1 / 60);
      expect(session.state).toBe("Ended");

      const tickAtEnd = prog.tables.Clock.tick[0] ?? 0;
      expect(session.advanceFrame(1 / 60)).toBe(0);
      expect(prog.tables.Clock.tick[0]).toBe(tickAtEnd);

      // Failed halts cleanly.
      session.fail("WebGPU device lost");
      expect(session.state).toBe("Failed");
      expect(session.running).toBe(false);
      expect(session.advanceFrame(1 / 60)).toBe(0);
      expect(phases.some((p) => p.state === "Failed")).toBe(true);
    } finally {
      session.dispose();
      prog.dispose();
    }
  });

  test("Online direct startup supports FeltBad capture and same-layout HMR swap without using disposed memory", async () => {
    const mock = createMockTransport({ autoOpen: false });
    const renderedSlots: number[] = [];
    const session = createGameSession({
      initialMode: "online",
      initialOnlineUrl: "ws://127.0.0.1:8787/room/hmr-test",
      initialSeed: 42,
      transportFactory: () => mock.transport,
    });
    const hmr = createHmrSwapController<gameMod.HullProgram, gameMod.HullLayout>({
      onProgramSwapped: (nextProg, nextLayout) => { session.onHmrProgramSwapped(nextProg, nextLayout); },
    });
    const modLike: HullHmrModuleLike<gameMod.HullProgram, gameMod.HullLayout> = {
      HULL_LAYOUT: gameMod.HULL_LAYOUT,
      createProgram: () => gameMod.createProgram(),
    };
    try {
      await hmr.swap(modLike);
      const firstProg = hmr.current;
      expect(firstProg).not.toBeNull();
      session.markReady({
        getProgram: () => hmr.current,
        getLayout: () => hmr.layout,
        renderer: null,
        renderFrame: (_p, _a, _dt, _dbg, _aim, slot) => { renderedSlots.push(slot); },
      });
      mock.triggerOpen();
      mock.deliver(encodeWelcome({
        shipSlot: 1, shipCount: 2, seed: 42, serverTick: 0,
        layoutHash: gameMod.HULL_LAYOUT.layoutHash, buildHash: gameMod.HULL_LAYOUT.buildHash,
      }));
      // Direct Online capture must succeed without throwing uninitialized recorder error.
      const cap = await session.captureFeltBad();
      expect(cap).not.toBeNull();
      expect(cap?.envelope.summary["controlledSlot"]).toBe(1);
      expect(session.advanceFrame(1 / 30)).toBeGreaterThanOrEqual(1);
      expect(renderedSlots[renderedSlots.length - 1]).toBe(1);

      // Same-layout HMR swap disposes firstProg; subsequent advanceFrame must use migrated live program cleanly.
      const swapRes = await hmr.swap(modLike);
      expect(swapRes.applied).toBe(true);
      expect(firstProg?.disposed).toBe(true);
      expect(hmr.current?.disposed).toBe(false);
      expect(session.advanceFrame(1 / 30)).toBeGreaterThanOrEqual(1);
    } finally {
      session.dispose();
      hmr.dispose();
    }
  });
});

describe("Capture v2 bit-exact replay (host/capture.ts)", () => {
  test("replays CaptureEnvelope from startSlabBase64 + commands to exact endSlabHash", () => {
    const live = gameMod.createProgram();
    const replay = gameMod.createProgram();
    try {
      live.actions.reset_match_ex(1337, 2);
      const recorder = new FeltBadCaptureRecorder({
        layout: gameMod.HULL_LAYOUT,
        checkpointTicks: 25,
        maxSlotsPerTick: 2,
      });
      recorder.reset(live);

      // Run 60 ticks (crosses 2 checkpoints) with deterministic varying commands.
      for (let t = 0; t < 60; t++) {
        const r0 = Math.fround(Math.sin(t * 0.12) * 0.8);
        const s0 = t % 20 === 0 ? 1 : 0;
        const a0 = Math.fround(Math.cos(t * 0.08) * 1.9);
        const b0 = t % 17 === 0 ? 2 : 0;
        live.actions.set_input(0, r0, s0, a0, b0);
        recorder.recordCommand(0, r0, s0, a0, b0);

        const r1 = Math.fround(Math.cos(t * 0.11) * 0.7);
        const s1 = t % 30 === 5 ? -1 : 0;
        const a1 = Math.fround(Math.sin(t * 0.09) * 2.1);
        const b1 = t % 19 === 0 ? 1 : 0;
        live.actions.set_input(1, r1, s1, a1, b1);
        recorder.recordCommand(1, r1, s1, a1, b1);

        live.actions.step_tick();
        recorder.commitStep(live);
      }

      const env = buildFeltBadEnvelope({ prog: live, layout: gameMod.HULL_LAYOUT, seed: 1337, recorder });
      expect(env.version).toBe(2);
      expect(env.endTick).toBeGreaterThan(env.startTick);
      expect(env.commands.length).toBeGreaterThan(0);

      // Replay into fresh Wasm instance from startSlabBase64 + commands.
      const startBytes = decodeBytesBase64(env.startSlabBase64);
      expect(startBytes.byteLength).toBe(gameMod.HULL_LAYOUT.totalBytes);
      new Uint8Array(replay.memory.buffer, 0, startBytes.byteLength).set(startBytes);

      const cmdsByTick = new Map<number, typeof env.commands[number][]>();
      for (const c of env.commands) {
        const list = cmdsByTick.get(c.tick);
        if (list) list.push(c);
        else cmdsByTick.set(c.tick, [c]);
      }

      for (let step = env.startTick; step < env.endTick; step++) {
        const cmds = cmdsByTick.get(step) ?? [];
        for (const c of cmds) {
          replay.actions.set_input(c.slot, c.axisX, Math.round(c.axisY), c.aimYaw, c.buttons);
        }
        replay.actions.step_tick();
      }

      expect(formatSlabHash(replay.actions.hull_slab_hash())).toBe(env.endSlabHash);
    } finally {
      live.dispose();
      replay.dispose();
    }
  });
});

describe("StageClock FPS invariance & Vite dev smoke check", () => {
  test("createStageClock advances identical 60 sim ticks in 1.0s at 30fps, 60fps, and 120fps", async () => {
    const server = await createServer({
      root: ROOT,
      server: { middlewareMode: true },
      logLevel: "error",
      appType: "custom",
    });
    try {
      const stageMod = await server.ssrLoadModule("/src/stage.ts");
      const factory: unknown = stageMod["createStageClock"];
      expect(typeof factory).toBe("function");
      if (typeof factory !== "function") return;

      for (const fps of [30, 60, 120]) {
        const clock: StageClock = factory(fps, 60);
        let ticks = 0;
        const dt = 1 / fps;
        for (let f = 0; f < fps; f++) {
          clock.advanceFrame(dt, () => { ticks += 1; });
        }
        expect(ticks).toBe(60);
        expect(clock.totalSimTicks).toBe(60);
      }
    } finally {
      await server.close();
    }
  }, 15000);

  test("runDevSmokeCheck boots Vite and serves HTTP 200 across /, main.ts, ?wasm, ?render, ?compute", async () => {
    process.env.HULL_BIN = HULL_BIN;
    process.env.HULL_NO_DOWNLOAD = "1";
    const report = await runDevSmokeCheck({
      root: ROOT,
      hullBin: HULL_BIN,
      timeoutMs: 25_000,
      entryPaths: [
        "/src/main.ts",
        "/sim.hull?wasm",
        "/render/ships.hull?render",
        "/render/vfx.hull?render",
      ],
    });
    expect(report.errors).toEqual([]);
    expect(report.ok).toBe(true);
    for (const r of report.results) {
      expect(r.status).toBe(200);
      expect(r.ok).toBe(true);
    }
  }, 30_000);
});
