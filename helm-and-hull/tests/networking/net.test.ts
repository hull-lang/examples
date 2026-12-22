// Authoritative netcode verification: C1 terminal boundary, C2 disconnect/NN-backfill/snapshot/0-writes,
// C3 transport cleanup & Desynced halt, C4 framing/seq-wrap/+-PI seam, and P1-6 >=90% hit rate @ 50ms RTT.

import { describe, expect, test } from "bun:test";
import {
  createProgramSimAdapter,
  createWasmMlpProgramFromModule,
  createWasmNnBackfill,
} from "../../net/backfill.ts";
import { RollbackClient } from "../../net/client.ts";
import {
  HELLO_BYTES, MSG_HELLO, MSG_PONG, MSG_WELCOME, NEUTRAL_INPUT, PROTOCOL_VERSION,
  SNAPSHOT_HEADER_BYTES, TICK_FLAG_DONE, WELCOME_BYTES,
  decodeClientInput, decodeHello, decodeMessage, decodeServerTick, decodeSnapshot,
  dequantizeAimYaw, dequantizeRudder, encodeHello, encodeInput, encodePing, encodePong,
  encodeSnapshot, encodeTickFrame, encodeWelcome, isSeqNewer, quantizeAimYaw,
  quantizeInputStrict, quantizeRudder, validateRawInput,
} from "../../net/protocol.ts";
import { MatchRoom, type MatchSummary } from "../../net/room.ts";
import {
  createMockTransport, createVirtualLink, loadNetTestFixtures, tacticalInput,
} from "../../net/test_harness.ts";

describe("C4: Protocol framing, seq wraparound, strict validation & +-PI angle seam", () => {
  test("roundtrips all frames, rejects malformed domains, wraps 16-bit seq, and preserves +-PI continuity", async () => {
    const fx = await loadNetTestFixtures();
    const { layoutHash, buildHash } = fx.clientLayout;

    const helloBuf = encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 42, layoutHash, buildHash });
    expect(helloBuf.byteLength).toBe(HELLO_BYTES);
    expect(decodeHello(helloBuf)).toEqual({
      type: MSG_HELLO, protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 42, layoutHash, buildHash,
    });

    const welcomeBuf = encodeWelcome({ shipSlot: 0, shipCount: 2, seed: 42, serverTick: 12, layoutHash, buildHash });
    expect(welcomeBuf.byteLength).toBe(WELCOME_BYTES);
    expect(decodeMessage(welcomeBuf)).toEqual({
      type: MSG_WELCOME, shipSlot: 0, shipCount: 2, seed: 42, serverTick: 12, layoutHash, buildHash,
    });

    const snapBuf = encodeSnapshot({
      serverTick: 99, seed: 42, layoutHash, buildHash, slabHash: 0x12345678, slabBytes: new Uint8Array([1, 2, 3, 4]),
    });
    expect(snapBuf.byteLength).toBe(SNAPSHOT_HEADER_BYTES + 4);
    expect(decodeSnapshot(snapBuf)?.slabHash).toBe(0x12345678);

    // Reject truncated/invalid frames and out-of-range domains.
    expect(decodeMessage(new ArrayBuffer(0))).toBeNull();
    expect(decodeMessage(snapBuf.slice(0, SNAPSHOT_HEADER_BYTES + 3))).toBeNull();
    expect(validateRawInput({ rudder: Number.NaN, sailCmd: 0, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 1.5, sailCmd: 0, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 0, sailCmd: 2, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 0, sailCmd: 0, aimYaw: 0, buttons: 16 })).toBe(false);
    expect(quantizeInputStrict({ rudder: 0.5, sailCmd: -1, aimYaw: 1.2, buttons: 15 })).not.toBeNull();

    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 0, tick: 1, rudderI16: -32768, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBeNull();
    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 2, tick: 1, rudderI16: 0, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBeNull();
    expect(decodeServerTick(encodeTickFrame({ flags: 0x02, tick: 1, slabHash: 1, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }))).toBeNull();
    expect(encodePing({ flags: 0, seq: 1, clientTimeUs: 10, serverTimeUs: 0 }).byteLength).toBe(12);
    expect(decodeMessage(encodePong({ flags: 0, seq: 1, clientTimeUs: 10, serverTimeUs: 20 }))?.type).toBe(MSG_PONG);

    // Wrap-safe 16-bit seq ordering across 65535 -> 0.
    expect(isSeqNewer(0, 65535)).toBe(true);
    expect(isSeqNewer(65535, 0)).toBe(false);
    expect(isSeqNewer(5, 65530)).toBe(true);
    expect(isSeqNewer(32768, 0)).toBe(false);

    const simProg = fx.simMod.createProgram();
    try {
      const room = new MatchRoom({ sim: createProgramSimAdapter(simProg, fx.simMod.HULL_LAYOUT) });
      room.onConnect({ id: "p0", send() {}, close() {} });
      room.onConnect({ id: "p1", send() {}, close() {} });
      room.onMessage("p0", encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 0, flags: 0, seedHint: 77, layoutHash, buildHash }));
      room.onMessage("p1", encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 77, layoutHash, buildHash }));
      expect(room.onMessage("p0", encodeInput({ seq: 65535, shipSlot: 0, tick: 0, rudderI16: 1000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(true);
      expect(room.onMessage("p0", encodeInput({ seq: 65535, shipSlot: 0, tick: 1, rudderI16: 1000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
      expect(room.onMessage("p0", encodeInput({ seq: 0, shipSlot: 0, tick: 1, rudderI16: 2000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(true);
      expect(room.onMessage("p0", encodeInput({ seq: 65535, shipSlot: 0, tick: 2, rudderI16: 3000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
    } finally {
      simProg.dispose();
    }

    // +-PI angle seam continuity.
    expect(quantizeAimYaw(Math.PI)).toBe(quantizeAimYaw(-Math.PI));
    let prevS = Math.sin(dequantizeAimYaw(quantizeAimYaw(Math.PI - 0.1)));
    let prevC = Math.cos(dequantizeAimYaw(quantizeAimYaw(Math.PI - 0.1)));
    for (let i = 1; i <= 100; i++) {
      const dq = dequantizeAimYaw(quantizeAimYaw(Math.PI - 0.1 + (i / 100) * 0.2));
      const s = Math.sin(dq), c = Math.cos(dq);
      expect(Math.hypot(s - prevS, c - prevC)).toBeLessThan(0.005);
      prevS = s; prevC = c;
    }
    expect(Math.abs(dequantizeRudder(quantizeRudder(-0.625)) - -0.625)).toBeLessThan(1e-4);
  });
});

describe("C2: Disconnect, unready rejection, Wasm NN backfill, MSG_SNAPSHOT & 0 storage writes", () => {
  test("disconnects cleanly to NN backfill, blocks unready inputs, and resyncs via MSG_SNAPSHOT", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram();
    const progA = fx.simMod.createProgram(), progB = fx.simMod.createProgram(), progB2 = fx.simMod.createProgram();
    const mlpProg = createWasmMlpProgramFromModule(new WebAssembly.Module(new Uint8Array(fx.mlpMod.WASM_BYTES)));
    const nnBackfill = createWasmNnBackfill(mlpProg, fx.goalCaptainBytes);

    const summaries: MatchSummary[] = [];
    const room = new MatchRoom({
      sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT),
      backfill: nnBackfill,
      storageAdapter: { writeMatchSummary(s) { summaries.push(s); } },
    });

    let nowMs = 0;
    const linkA = createVirtualLink(room, "p0", () => nowMs);
    const linkB = createVirtualLink(room, "p1", () => nowMs);
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);

    const clientA = new RollbackClient({ program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport, shipSlotHint: 0, seedHint: 9001 });
    const clientB = new RollbackClient({ program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport, shipSlotHint: 1, seedHint: 9001 });
    try {
      linkA.clientTransport.triggerOpen();
      linkB.clientTransport.triggerOpen();

      for (let t = 0; t < 40; t++) {
        nowMs = t * (1000 / 60);
        clientA.stepLocal(tacticalInput(0, t));
        clientB.stepLocal({ rudder: 1, sailCmd: 1, aimYaw: 1.1, buttons: 15 });
        room.stepTick();
      }
      expect(room.getSlotLastInput(1).buttons).toBe(15);

      linkB.disconnect();
      expect(room.getSlotLastInput(1)).toEqual(NEUTRAL_INPUT);
      expect(room.getSlotController(1).kind).toBe("AiBackfill");

      let nnActive = 0;
      for (let t = 40; t < 120; t++) {
        nowMs = t * (1000 / 60);
        clientA.stepLocal(tacticalInput(0, t));
        const frame = room.stepTick();
        if (frame && (frame.p1.rudderI16 !== 0 || frame.p1.aimYawU16 !== 0 || frame.p1.buttons !== 0)) nnActive += 1;
      }
      expect(nnActive).toBeGreaterThan(60);

      // Reconnect without HELLO must reject MSG_INPUT.
      const linkB2 = createVirtualLink(room, "p1-reconn", () => nowMs);
      expect(room.onConnect(linkB2.roomSocket).ok).toBe(true);
      expect(room.onMessage("p1-reconn", encodeInput({ seq: 1, shipSlot: 1, tick: 120, rudderI16: 32000, aimYawU16: 1000, sailCmd: 1, buttons: 15 }))).toBe(false);

      let snapshots = 0;
      const clientB2 = new RollbackClient({
        program: progB2, layout: fx.clientLayout, transport: linkB2.clientTransport.transport,
        shipSlotHint: 1, seedHint: 9001, onSnapshot() { snapshots += 1; },
      });
      try {
        linkB2.clientTransport.triggerOpen();
        expect(snapshots).toBe(1);
        expect(clientB2.state).toBe("Synced");

        for (let t = 120; t < 200; t++) {
          nowMs = t * (1000 / 60);
          clientA.stepLocal(tacticalInput(0, t));
          clientB2.stepLocal(tacticalInput(1, t));
          room.stepTick();
        }
        expect(room.getStats().storageWrites).toBe(0);
        expect(summaries.length).toBe(0);
        expect(clientA.getStats().desyncs).toBe(0);
        expect(clientB2.getStats().desyncs).toBe(0);
        expect(progB2.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
      } finally {
        clientB2.dispose();
      }
    } finally {
      clientA.dispose(); clientB.dispose(); nnBackfill.dispose?.();
      serverProg.dispose(); progA.dispose(); progB.dispose(); progB2.dispose();
    }
  });
});

describe("C1 & C3: Terminal TICK_FLAG_DONE boundary, transport cleanup & Desynced halt", () => {
  test("C1: client predicted ahead of TICK_FLAG_DONE restores exact post-terminal slab", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram(), progA = fx.simMod.createProgram(), progB = fx.simMod.createProgram();
    const room = new MatchRoom({ sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT) });
    let nowMs = 0;
    const linkA = createVirtualLink(room, "p0", () => nowMs);
    const linkB = createVirtualLink(room, "p1", () => nowMs);
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);

    const clientA = new RollbackClient({ program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport, shipSlotHint: 0, seedHint: 2026 });
    const clientB = new RollbackClient({ program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport, shipSlotHint: 1, seedHint: 2026 });
    try {
      linkA.clientTransport.triggerOpen();
      linkB.clientTransport.triggerOpen();
      let terminalTick = -1;
      for (let t = 0; t < 4000; t++) {
        nowMs = t * (1000 / 60);
        while (clientA.getStats().currentTick <= t + 4 && clientA.state === "Synced") {
          if (!clientA.stepLocal(tacticalInput(0, clientA.getStats().currentTick))) break;
        }
        while (clientB.getStats().currentTick <= t + 2 && clientB.state === "Synced") {
          if (!clientB.stepLocal(tacticalInput(1, clientB.getStats().currentTick))) break;
        }
        const frame = room.stepTick();
        if (frame && (frame.flags & TICK_FLAG_DONE) !== 0) { terminalTick = frame.tick; break; }
      }
      expect(terminalTick).toBeGreaterThan(0);
      expect(clientA.state).toBe("Ended");
      expect(clientA.getStats().currentTick).toBe(terminalTick + 1);
      expect(clientA.getStats().desyncs).toBe(0);
      expect(clientA.stepLocal(tacticalInput(0, terminalTick + 1))).toBe(false);
      expect(progA.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
    } finally {
      clientA.dispose(); clientB.dispose(); serverProg.dispose(); progA.dispose(); progB.dispose();
    }
  }, 15000);

  test("C3: onClose/onError fire cleanly, dispose() unsubscribes all 4 handlers, corrupt hash halts in Desynced", async () => {
    const fx = await loadNetTestFixtures();
    const prog = fx.simMod.createProgram(), srv = fx.simMod.createProgram();
    const mock = createMockTransport({ autoOpen: false });
    const closes: number[] = [];
    const errors: unknown[] = [];
    const client = new RollbackClient({
      program: prog, layout: fx.clientLayout, transport: mock.transport,
      onClose(code) { closes.push(code); }, onError(err) { errors.push(err); },
    });
    try {
      mock.triggerOpen();
      mock.triggerError("net-err");
      expect(errors).toEqual(["net-err"]);
      srv.actions.reset_match_ex?.(777, 2);
      mock.deliver(encodeWelcome({ shipSlot: 0, shipCount: 2, seed: 777, serverTick: 0, layoutHash: fx.clientLayout.layoutHash, buildHash: fx.clientLayout.buildHash }));
      expect(client.state).toBe("Synced");
      srv.actions.step_tick();
      const corrupt = ((srv.actions.hull_slab_hash() >>> 0) ^ 0xdeadbeef) >>> 0;
      mock.deliver(encodeTickFrame({ flags: 0, tick: 0, slabHash: corrupt, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }));
      expect(client.state).toBe("Desynced");
      expect(client.getStats().desyncs).toBe(1);
      expect(client.stepLocal(tacticalInput(0, 0))).toBe(false);
      mock.triggerClose(1006, "dropped");
      expect(closes).toEqual([1006]);
    } finally {
      client.dispose(); prog.dispose(); srv.dispose();
    }
    expect(mock.unsubCounts).toEqual({ open: 1, message: 1, close: 1, error: 1 });
  });
});

describe("P1-6: 50ms RTT / 25ms OWD + jitter achieves >= 90% own-input hit rate", () => {
  test("client tick lead + NetTimingController hits >= 90% own inputs with 0 desyncs", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram(), progA = fx.simMod.createProgram(), progB = fx.simMod.createProgram();
    let nowMs = 0;
    const room = new MatchRoom({ sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT), nowMs: () => nowMs });
    const linkA = createVirtualLink(room, "p0", () => nowMs, { oneWayMs: 25, jitterMs: 4, seed: 101 });
    const linkB = createVirtualLink(room, "p1", () => nowMs, { oneWayMs: 25, jitterMs: 4, seed: 202 });
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);

    const clientA = new RollbackClient({ program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport, shipSlotHint: 0, seedHint: 4242, nowMs: () => nowMs });
    const clientB = new RollbackClient({ program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport, shipSlotHint: 1, seedHint: 4242, nowMs: () => nowMs });
    try {
      linkA.clientTransport.triggerOpen(); linkB.clientTransport.triggerOpen();
      clientA.sendPing(); clientB.sendPing();
      for (let ms = 0; ms <= 80; ms += 1) { nowMs = ms; linkA.flush(nowMs); linkB.flush(nowMs); }

      const tickMs = 1000 / 60, startMs = nowMs, totalTicks = 240;
      for (let step = 0; step < totalTicks; step++) {
        const targetMs = startMs + (step + 1) * tickMs;
        while (nowMs + 1 < targetMs) { nowMs += 1; linkA.flush(nowMs); linkB.flush(nowMs); }
        nowMs = targetMs;
        linkA.flush(nowMs); linkB.flush(nowMs);
        if (step % 15 === 0) { clientA.sendPing(); clientB.sendPing(); }
        clientA.advanceClock(tickMs, (t) => tacticalInput(0, t));
        clientB.advanceClock(tickMs, (t) => tacticalInput(1, t));
        linkA.flush(nowMs); linkB.flush(nowMs);
        room.stepTick();
      }
      for (let ms = 1; ms <= 100; ms += 1) { nowMs += 1; linkA.flush(nowMs); linkB.flush(nowMs); }

      const statsA = clientA.getStats(), statsB = clientB.getStats();
      expect(statsA.desyncs).toBe(0); expect(statsB.desyncs).toBe(0);
      expect(statsA.framesConfirmed).toBe(totalTicks); expect(statsB.framesConfirmed).toBe(totalTicks);
      expect(statsA.ownInputHitRate).toBeGreaterThanOrEqual(0.9);
      expect(statsB.ownInputHitRate).toBeGreaterThanOrEqual(0.9);
    } finally {
      clientA.dispose(); clientB.dispose(); serverProg.dispose(); progA.dispose(); progB.dispose();
    }
  });
});

describe("P0 & P1 regressions: Fleet->Online tick-0 sync & bounded RTT ring buffer", () => {
  test("running 32-ship Fleet for 60 ticks then switching to Online 1v1 syncs ticks 0..30 with 0 desyncs", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram(), progA = fx.simMod.createProgram(), progB = fx.simMod.createProgram();
    // Dirty Client A's Ships allocator gens/free_head with a 32-ship Fleet run.
    progA.actions.reset_match_ex?.(777, 32);
    for (let t = 0; t < 60; t++) progA.actions.step_tick();

    let nowMs = 0;
    const room = new MatchRoom({ sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT), nowMs: () => nowMs });
    const linkA = createVirtualLink(room, "p0", () => nowMs);
    const linkB = createVirtualLink(room, "p1", () => nowMs);
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);
    const clientA = new RollbackClient({ program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport, shipSlotHint: 0, seedHint: 1337, nowMs: () => nowMs });
    const clientB = new RollbackClient({ program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport, shipSlotHint: 1, seedHint: 1337, nowMs: () => nowMs });
    try {
      linkA.clientTransport.triggerOpen(); linkB.clientTransport.triggerOpen();
      expect(clientA.state).toBe("Synced");
      expect(progA.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
      for (let t = 0; t <= 30; t++) {
        nowMs = t * (1000 / 60);
        clientA.stepLocal(tacticalInput(0, t));
        clientB.stepLocal(tacticalInput(1, t));
        room.stepTick();
      }
      // Verify bounded RTT ring buffer (300 pongs -> capped at 256 samples).
      for (let p = 0; p < 300; p++) {
        const sentUs = (p * 1000) >>> 0;
        nowMs = p + 12.5;
        clientA.handleBinaryMessage(encodePong({ flags: 0, seq: p & 0xffff, clientTimeUs: sentUs, serverTimeUs: sentUs }));
      }
      const statsA = clientA.getStats();
      expect(statsA.desyncs).toBe(0);
      expect(statsA.framesConfirmed).toBe(31);
      expect(statsA.rttSamples).toBe(256);
      expect(statsA.rttP50Ms).toBeGreaterThan(0);
      expect(progA.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
      expect(progB.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
    } finally {
      clientA.dispose(); clientB.dispose(); serverProg.dispose(); progA.dispose(); progB.dispose();
    }
  });
});
