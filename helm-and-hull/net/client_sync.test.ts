// C1 (Terminal TICK_FLAG_DONE hard boundary), C3 (onClose/onError cleanup, nonzero WELCOME+SNAPSHOT,
// Desynced halt), and P1-6 (50ms RTT / 25ms OWD + jitter >= 90% own-input hit rate).

import { describe, expect, test } from "bun:test";
import { createProgramSimAdapter } from "./backfill";
import { RollbackClient } from "./client";
import {
  NEUTRAL_INPUT,
  TICK_FLAG_DONE,
  encodeSnapshot,
  encodeTickFrame,
  encodeWelcome,
} from "./protocol";
import { MatchRoom } from "./room";
import {
  createMockTransport,
  createVirtualLink,
  loadNetTestFixtures,
  tacticalInput,
} from "./test_harness";

describe("C1: Terminal TICK_FLAG_DONE hard boundary (zero 3604 vs 3600 overrun)", () => {
  test("client predicted past terminal tick restores exact post-terminal slab with 0 desyncs", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram();
    const progA = fx.simMod.createProgram();
    const progB = fx.simMod.createProgram();
    const room = new MatchRoom({ sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT) });

    let nowMs = 0;
    const linkA = createVirtualLink(room, "p0", () => nowMs);
    const linkB = createVirtualLink(room, "p1", () => nowMs);
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);

    const clientA = new RollbackClient({ program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport, shipSlotHint: 0, seedHint: 2026 });
    const clientB = new RollbackClient({ program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport, shipSlotHint: 1, seedHint: 2026 });
    linkA.clientTransport.triggerOpen();
    linkB.clientTransport.triggerOpen();
    expect(room.currentPhase).toBe("Running");
    expect(clientA.state).toBe("Synced");

    // Advance match until terminal TICK_FLAG_DONE, keeping Client A 4 ticks ahead of server!
    let terminalTick = -1;
    for (let t = 0; t < 4000; t++) {
      nowMs = t * (1000 / 60);
      while (clientA.getStats().currentTick <= t + 4 && clientA.state === "Synced") {
        const ct = clientA.getStats().currentTick;
        if (!clientA.stepLocal(tacticalInput(0, ct))) break;
      }
      while (clientB.getStats().currentTick <= t + 2 && clientB.state === "Synced") {
        const ct = clientB.getStats().currentTick;
        if (!clientB.stepLocal(tacticalInput(1, ct))) break;
      }
      const frame = room.stepTick();
      if (frame && (frame.flags & TICK_FLAG_DONE) !== 0) {
        terminalTick = frame.tick;
        break;
      }
    }

    expect(terminalTick).toBeGreaterThan(0);
    expect(room.currentPhase).toBe("Ended");
    expect(clientA.state).toBe("Ended");
    expect(clientB.state).toBe("Ended");
    expect(clientA.getStats().currentTick).toBe(terminalTick + 1);
    expect(clientA.getStats().confirmedTick).toBe(terminalTick);
    expect(clientB.getStats().currentTick).toBe(terminalTick + 1);
    expect(clientA.getStats().desyncs).toBe(0);
    expect(clientB.getStats().desyncs).toBe(0);
    expect(clientA.stepLocal(tacticalInput(0, terminalTick + 1))).toBe(false);

    const total = fx.clientLayout.totalBytes;
    const srvBytes = new Uint8Array(serverProg.memory.buffer, 0, total);
    const aBytes = new Uint8Array(progA.memory.buffer, 0, total);
    const bBytes = new Uint8Array(progB.memory.buffer, 0, total);
    expect(Buffer.compare(srvBytes, aBytes)).toBe(0);
    expect(Buffer.compare(srvBytes, bBytes)).toBe(0);
    expect(progA.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);
    expect(progB.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);

    clientA.dispose();
    clientB.dispose();
  }, 15000);
});

describe("C3: Transport event cleanup, nonzero WELCOME+SNAPSHOT sync, and Desynced halt", () => {
  test("onClose/onError fire cleanly, dispose() unsubscribes all 4 handlers, corrupt hash halts in Desynced", async () => {
    const fx = await loadNetTestFixtures();
    const prog = fx.simMod.createProgram();
    const mock = createMockTransport({ autoOpen: false });
    const closes: number[] = [];
    const errors: unknown[] = [];

    const client = new RollbackClient({
      program: prog,
      layout: fx.clientLayout,
      transport: mock.transport,
      onClose(code) { closes.push(code); },
      onError(err) { errors.push(err); },
    });

    mock.triggerOpen();
    expect(client.state).toBe("Handshaking");
    mock.triggerError("transient-net-err");
    expect(errors).toEqual(["transient-net-err"]);

    // Nonzero WELCOME stays in Handshaking until MSG_SNAPSHOT arrives.
    const srv = fx.simMod.createProgram();
    if (srv.actions.reset_match_ex) srv.actions.reset_match_ex(777, 2);
    for (let i = 0; i < 10; i++) srv.actions.step_tick();
    const snapBytes = new Uint8Array(srv.memory.buffer, 0, fx.clientLayout.totalBytes).slice();
    const snapHash = srv.actions.hull_slab_hash() >>> 0;

    mock.deliver(encodeWelcome({ shipSlot: 0, shipCount: 2, seed: 777, serverTick: 10, layoutHash: fx.clientLayout.layoutHash, buildHash: fx.clientLayout.buildHash }));
    expect(client.state).toBe("Handshaking");
    expect(client.stepLocal(tacticalInput(0, 10))).toBe(false);

    mock.deliver(encodeSnapshot({ serverTick: 10, seed: 777, layoutHash: fx.clientLayout.layoutHash, buildHash: fx.clientLayout.buildHash, slabHash: snapHash, slabBytes: snapBytes }));
    expect(client.state).toBe("Synced");
    expect(client.getStats().currentTick).toBe(10);

    // Confirm tick 10 cleanly, then inject corrupt hash on tick 11 -> must halt in "Desynced".
    srv.actions.step_tick();
    mock.deliver(encodeTickFrame({ flags: 0, tick: 10, slabHash: srv.actions.hull_slab_hash() >>> 0, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }));
    expect(client.getStats().confirmedTick).toBe(10);
    expect(client.getStats().desyncs).toBe(0);

    srv.actions.step_tick();
    const h11Corrupt = ((srv.actions.hull_slab_hash() >>> 0) ^ 0xdeadbeef) >>> 0;
    mock.deliver(encodeTickFrame({ flags: 0, tick: 11, slabHash: h11Corrupt, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }));
    expect(client.state).toBe("Desynced");
    expect(client.getStats().desyncs).toBe(1);
    expect(client.getStats().confirmedTick).toBe(10);
    expect(client.stepLocal(tacticalInput(0, 11))).toBe(false);

    // Subsequent tick 12 must NOT advance confirmation while Desynced.
    srv.actions.step_tick();
    mock.deliver(encodeTickFrame({ flags: 0, tick: 12, slabHash: srv.actions.hull_slab_hash() >>> 0, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }));
    expect(client.getStats().confirmedTick).toBe(10);

    // Closing socket triggers onClose cleanly, and dispose() unsubscribes all 4 handlers.
    mock.triggerClose(1006, "dropped");
    expect(closes).toEqual([1006]);
    expect(client.state).toBe("Closed");

    client.dispose();
    expect(mock.unsubCounts).toEqual({ open: 1, message: 1, close: 1, error: 1 });
    mock.triggerClose(1001, "after-dispose");
    mock.triggerError("after-dispose");
    expect(closes).toEqual([1006]);
    expect(errors).toEqual(["transient-net-err"]);
  });
});

describe("P1-6: Simulated 50ms RTT / 25ms OWD with jitter achieves >= 90% own-input hit rate", () => {
  test("client tick lead + NetTimingController slew hits >= 90% own inputs with 0 desyncs", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram();
    const progA = fx.simMod.createProgram();
    const progB = fx.simMod.createProgram();

    let nowMs = 0;
    const room = new MatchRoom({
      sim: createProgramSimAdapter(serverProg, fx.simMod.HULL_LAYOUT),
      nowMs: () => nowMs,
    });

    const linkA = createVirtualLink(room, "p0", () => nowMs, { oneWayMs: 25, jitterMs: 4, seed: 101 });
    const linkB = createVirtualLink(room, "p1", () => nowMs, { oneWayMs: 25, jitterMs: 4, seed: 202 });
    room.onConnect(linkA.roomSocket);
    room.onConnect(linkB.roomSocket);

    const clientA = new RollbackClient({
      program: progA, layout: fx.clientLayout, transport: linkA.clientTransport.transport,
      shipSlotHint: 0, seedHint: 4242, nowMs: () => nowMs,
    });
    const clientB = new RollbackClient({
      program: progB, layout: fx.clientLayout, transport: linkB.clientTransport.transport,
      shipSlotHint: 1, seedHint: 4242, nowMs: () => nowMs,
    });

    linkA.clientTransport.triggerOpen();
    linkB.clientTransport.triggerOpen();
    clientA.sendPing();
    clientB.sendPing();
    for (let ms = 0; ms <= 80; ms += 1) {
      nowMs = ms;
      linkA.flush(nowMs);
      linkB.flush(nowMs);
    }
    expect(room.currentPhase).toBe("Running");
    expect(clientA.state).toBe("Synced");
    expect(clientB.state).toBe("Synced");

    const tickMs = 1000 / 60;
    const startMs = nowMs;
    const totalTicks = 300;
    for (let step = 0; step < totalTicks; step++) {
      const targetMs = startMs + (step + 1) * tickMs;
      while (nowMs + 1 < targetMs) {
        nowMs += 1;
        linkA.flush(nowMs);
        linkB.flush(nowMs);
      }
      nowMs = targetMs;
      linkA.flush(nowMs);
      linkB.flush(nowMs);
      if (step % 15 === 0) {
        clientA.sendPing();
        clientB.sendPing();
      }
      clientA.advanceClock(tickMs, (t) => tacticalInput(0, t));
      clientB.advanceClock(tickMs, (t) => tacticalInput(1, t));
      linkA.flush(nowMs);
      linkB.flush(nowMs);
      room.stepTick();
    }

    for (let ms = 1; ms <= 100; ms += 1) {
      nowMs += 1;
      linkA.flush(nowMs);
      linkB.flush(nowMs);
    }

    const statsA = clientA.getStats();
    const statsB = clientB.getStats();
    const roomStats = room.getStats();
    const srvHitRate0 = roomStats.ownInputHits[0] / (roomStats.ownInputHits[0] + roomStats.ownInputMisses[0]);
    const srvHitRate1 = roomStats.ownInputHits[1] / (roomStats.ownInputHits[1] + roomStats.ownInputMisses[1]);

    console.log(
      `[P1-6 50ms RTT] clientA hitRate=${(statsA.ownInputHitRate * 100).toFixed(1)}% srv0=${(srvHitRate0 * 100).toFixed(1)}% rttP50=${statsA.rttP50Ms.toFixed(1)}ms lead=${statsA.targetLeadTicks} | clientB hitRate=${(statsB.ownInputHitRate * 100).toFixed(1)}% srv1=${(srvHitRate1 * 100).toFixed(1)}% desyncs=${statsA.desyncs}/${statsB.desyncs}`,
    );

    expect(statsA.desyncs).toBe(0);
    expect(statsB.desyncs).toBe(0);
    expect(statsA.framesConfirmed).toBe(totalTicks);
    expect(statsB.framesConfirmed).toBe(totalTicks);
    expect(statsA.ownInputHitRate).toBeGreaterThanOrEqual(0.9);
    expect(statsB.ownInputHitRate).toBeGreaterThanOrEqual(0.9);
    expect(srvHitRate0).toBeGreaterThanOrEqual(0.9);
    expect(srvHitRate1).toBeGreaterThanOrEqual(0.9);
    expect(statsA.targetLeadTicks).toBeGreaterThanOrEqual(2);
    expect(statsA.rttP50Ms).toBeGreaterThan(35);

    clientA.dispose();
    clientB.dispose();
  });
});
