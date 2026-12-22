// C4 (protocol framing, validation, seq wraparound, +-PI angle seam) +
// C2 (disconnect, unready rejection, Wasm SIMD NN backfill, reconnect snapshot, 0 storage writes).

import { describe, expect, test } from "bun:test";
import {
  createProgramSimAdapter,
  createWasmMlpProgramFromModule,
  createWasmNnBackfill,
  extractRoomSimLayout,
} from "./backfill";
import { RollbackClient } from "./client";
import { HELM_AND_HULL_SIM_LAYOUT } from "./do-server/src/sim_layout";
import {
  HELLO_BYTES,
  MSG_HELLO,
  MSG_PONG,
  MSG_WELCOME,
  NEUTRAL_INPUT,
  PROTOCOL_VERSION,
  SNAPSHOT_HEADER_BYTES,
  WELCOME_BYTES,
  decodeClientInput,
  decodeHello,
  decodeMessage,
  decodeServerTick,
  decodeSnapshot,
  dequantizeAimYaw,
  dequantizeRudder,
  encodeHello,
  encodeInput,
  encodePing,
  encodePong,
  encodeSnapshot,
  encodeTickFrame,
  encodeWelcome,
  isSeqNewer,
  quantizeAimYaw,
  quantizeInputStrict,
  quantizeRudder,
  validateRawInput,
} from "./protocol";
import { MatchRoom, parseSocketSeq, type MatchSummary } from "./room";
import { createVirtualLink, loadNetTestFixtures, tacticalInput } from "./test_harness";

describe("C4: protocol.ts framing, seq wraparound, strict validation, and +-PI angle seam", () => {
  test("all 7 wire frames round-trip with layoutHash + buildHash and strict domain rejection", async () => {
    const fx = await loadNetTestFixtures();
    const { layoutHash, buildHash } = fx.clientLayout;

    // Verify do-server/src/sim_layout.ts matches live compiled sim.hull 100%.
    expect(HELM_AND_HULL_SIM_LAYOUT).toEqual(extractRoomSimLayout(fx.simMod.HULL_LAYOUT));

    const helloBuf = encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 42, layoutHash, buildHash });
    expect(helloBuf.byteLength).toBe(HELLO_BYTES);
    expect(decodeHello(helloBuf)).toEqual({ type: MSG_HELLO, protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 42, layoutHash, buildHash });

    const welcomeBuf = encodeWelcome({ shipSlot: 0, shipCount: 2, seed: 42, serverTick: 12, layoutHash, buildHash });
    expect(welcomeBuf.byteLength).toBe(WELCOME_BYTES);
    expect(decodeMessage(welcomeBuf)).toEqual({ type: MSG_WELCOME, shipSlot: 0, shipCount: 2, seed: 42, serverTick: 12, layoutHash, buildHash });

    const snapPayload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const snapBuf = encodeSnapshot({ serverTick: 99, seed: 42, layoutHash, buildHash, slabHash: 0x12345678, slabBytes: snapPayload });
    expect(snapBuf.byteLength).toBe(SNAPSHOT_HEADER_BYTES + 8);
    const snapDec = decodeSnapshot(snapBuf);
    expect(snapDec?.serverTick).toBe(99);
    expect(snapDec?.slabHash).toBe(0x12345678);
    expect(Array.from(snapDec?.slabBytes ?? [])).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);

    // Reject truncated/corrupt frames & out-of-range domains.
    expect(decodeMessage(new ArrayBuffer(0))).toBeNull();
    expect(decodeMessage(snapBuf.slice(0, SNAPSHOT_HEADER_BYTES + 7))).toBeNull();
    expect(decodeHello(helloBuf.slice(0, HELLO_BYTES - 1))).toBeNull();

    // Out-of-range raw inputs rejected.
    expect(validateRawInput({ rudder: Number.NaN, sailCmd: 0, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 1.05, sailCmd: 0, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: -1.5, sailCmd: 0, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 0, sailCmd: 2, aimYaw: 0, buttons: 0 })).toBe(false);
    expect(validateRawInput({ rudder: 0, sailCmd: 0, aimYaw: 0, buttons: 16 })).toBe(false);
    expect(quantizeInputStrict({ rudder: 0.5, sailCmd: -1, aimYaw: 1.2, buttons: 15 })).not.toBeNull();

    // Out-of-range binary MSG_INPUT fields rejected.
    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 0, tick: 1, rudderI16: -32768, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBeNull();
    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 0, tick: 1, rudderI16: 0, aimYawU16: 0, sailCmd: 2, buttons: 0 }))).toBeNull();
    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 0, tick: 1, rudderI16: 0, aimYawU16: 0, sailCmd: 0, buttons: 0x10 }))).toBeNull();
    expect(decodeClientInput(encodeInput({ seq: 1, shipSlot: 2, tick: 1, rudderI16: 0, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBeNull();

    // Bad MSG_TICK_FRAME rejected; PING/PONG valid.
    expect(decodeServerTick(encodeTickFrame({ flags: 0x02, tick: 1, slabHash: 1, p0: NEUTRAL_INPUT, p1: NEUTRAL_INPUT, outcome: 0 }))).toBeNull();
    expect(encodePing({ flags: 0, seq: 1, clientTimeUs: 10, serverTimeUs: 0 }).byteLength).toBe(12);
    expect(decodeMessage(encodePong({ flags: 0, seq: 1, clientTimeUs: 10, serverTimeUs: 20 }))?.type).toBe(MSG_PONG);
  });

  test("wrap-safe 16-bit seq ordering and MatchRoom stale/reordered rejection across 65535->0", async () => {
    expect(isSeqNewer(1, 0)).toBe(true);
    expect(isSeqNewer(0, 0)).toBe(false);
    expect(isSeqNewer(0, 1)).toBe(false);
    expect(isSeqNewer(0, 65535)).toBe(true);
    expect(isSeqNewer(65535, 0)).toBe(false);
    expect(isSeqNewer(5, 65530)).toBe(true);
    expect(isSeqNewer(32768, 0)).toBe(false);

    const fx = await loadNetTestFixtures();
    const sim = createProgramSimAdapter(fx.simMod.createProgram(), fx.simMod.HULL_LAYOUT);
    const room = new MatchRoom({ sim });
    room.onConnect({ id: "p0", send() {}, close() {} });
    room.onConnect({ id: "p1", send() {}, close() {} });
    const { layoutHash, buildHash } = fx.clientLayout;
    room.onMessage("p0", encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 0, flags: 0, seedHint: 77, layoutHash, buildHash }));
    room.onMessage("p1", encodeHello({ protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 77, layoutHash, buildHash }));
    expect(room.currentPhase).toBe("Running");

    expect(room.onMessage("p0", encodeInput({ seq: 65534, shipSlot: 0, tick: 0, rudderI16: 1000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(true);
    expect(room.onMessage("p0", encodeInput({ seq: 65534, shipSlot: 0, tick: 1, rudderI16: 2000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
    expect(room.onMessage("p0", encodeInput({ seq: 65533, shipSlot: 0, tick: 1, rudderI16: 2000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
    expect(room.onMessage("p0", encodeInput({ seq: 65535, shipSlot: 0, tick: 1, rudderI16: 3000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(true);
    expect(room.onMessage("p0", encodeInput({ seq: 0, shipSlot: 0, tick: 2, rudderI16: 4000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(true);
    expect(room.onMessage("p0", encodeInput({ seq: 65535, shipSlot: 0, tick: 3, rudderI16: 5000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
    expect(room.onMessage("p0", encodeInput({ seq: 1, shipSlot: 1, tick: 3, rudderI16: 5000, aimYawU16: 0, sailCmd: 0, buttons: 0 }))).toBe(false);
  });

  test("sweeping aimYaw across +-PI has zero wrap velocity flip and exact +PI/-PI equivalence", () => {
    expect(quantizeAimYaw(Math.PI)).toBe(quantizeAimYaw(-Math.PI));
    expect(quantizeAimYaw(0)).toBe(quantizeAimYaw(Math.PI * 2));

    let prevSin = Math.sin(dequantizeAimYaw(quantizeAimYaw(Math.PI - 0.1)));
    let prevCos = Math.cos(dequantizeAimYaw(quantizeAimYaw(Math.PI - 0.1)));
    let maxStepJump = 0;
    for (let i = 1; i <= 200; i++) {
      const yaw = Math.PI - 0.1 + (i / 200) * 0.2;
      const dq = dequantizeAimYaw(quantizeAimYaw(yaw));
      const s = Math.sin(dq);
      const c = Math.cos(dq);
      const step = Math.hypot(s - prevSin, c - prevCos);
      if (step > maxStepJump) maxStepJump = step;
      prevSin = s;
      prevCos = c;
    }
    expect(maxStepJump).toBeLessThan(0.005);
    expect(Math.abs(dequantizeRudder(quantizeRudder(-0.625)) - -0.625)).toBeLessThan(1e-4);
  });
});

describe("C2: Disconnect, unready rejection, canonical Wasm SIMD NN backfill, reconnect snapshot, 0 storage writes", () => {
  test("full disconnect -> NN backfill -> unready reject -> reconnect snapshot -> 300 ticks with 0 storage writes", async () => {
    const fx = await loadNetTestFixtures();
    const serverProg = fx.simMod.createProgram();
    const progA = fx.simMod.createProgram();
    const progB = fx.simMod.createProgram();
    const progBReconn = fx.simMod.createProgram();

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
    linkA.clientTransport.triggerOpen();
    linkB.clientTransport.triggerOpen();

    // 1. Run 60 ticks with P1 actively firing all buttons (FIRE_PORT | FIRE_STBD | BRACE | RAM = 15).
    for (let t = 0; t < 60; t++) {
      nowMs = t * (1000 / 60);
      clientA.stepLocal(tacticalInput(0, t));
      clientB.stepLocal({ rudder: 1, sailCmd: 1, aimYaw: 1.1, buttons: 15 });
      room.stepTick();
    }
    expect(room.getSlotLastInput(1).buttons).toBe(15);

    // 2. Disconnect P1 mid-fire -> immediately clears fire/brace/ram & transitions to AiBackfill.
    linkB.disconnect();
    expect(room.getSlotLastInput(1)).toEqual(NEUTRAL_INPUT);
    expect(room.getSlotController(1).kind).toBe("AiBackfill");
    expect(room.onMessage("p1", encodeInput({ seq: 999, shipSlot: 1, tick: 60, rudderI16: 30000, aimYawU16: 0, sailCmd: 1, buttons: 15 }))).toBe(false);

    // 3. Run 120 ticks with Wasm NN backfill actively steering slot 1.
    let nnNonNeutralTicks = 0;
    for (let t = 60; t < 180; t++) {
      nowMs = t * (1000 / 60);
      clientA.stepLocal(tacticalInput(0, t));
      const frame = room.stepTick();
      if (frame && (frame.p1.rudderI16 !== 0 || frame.p1.aimYawU16 !== 0 || frame.p1.buttons !== 0)) {
        nnNonNeutralTicks += 1;
      }
    }
    expect(nnNonNeutralTicks).toBeGreaterThan(100);
    expect(clientA.getStats().desyncs).toBe(0);

    // 4. Connect replacement P1 WITHOUT HELLO -> inputs strictly rejected prior to HELLO.
    const linkB2 = createVirtualLink(room, "p1-reconn", () => nowMs);
    expect(room.onConnect(linkB2.roomSocket).ok).toBe(true);
    const unreadySlot = room.getSlotController(1);
    expect(unreadySlot.kind === "Human" && unreadySlot.ready === false).toBe(true);
    expect(room.onMessage("p1-reconn", encodeInput({ seq: 1, shipSlot: 1, tick: 180, rudderI16: 32000, aimYawU16: 1000, sailCmd: 1, buttons: 15 }))).toBe(false);

    // 5. Complete HELLO -> receives WELCOME(serverTick=180) + MSG_SNAPSHOT -> resumes with 0 desyncs.
    let snapshotCount = 0;
    const clientB2 = new RollbackClient({
      program: progBReconn, layout: fx.clientLayout, transport: linkB2.clientTransport.transport,
      shipSlotHint: 1, seedHint: 9001, onSnapshot() { snapshotCount += 1; },
    });
    linkB2.clientTransport.triggerOpen();
    expect(snapshotCount).toBe(1);
    expect(clientB2.state).toBe("Synced");
    expect(clientB2.getStats().currentTick).toBe(180);

    // 6. Run another 120 ticks (total 300 active ticks) with 0 desyncs & 0 storage writes.
    for (let t = 180; t < 300; t++) {
      nowMs = t * (1000 / 60);
      clientA.stepLocal(tacticalInput(0, t));
      clientB2.stepLocal(tacticalInput(1, t));
      room.stepTick();
    }

    expect(room.getStats().storageWrites).toBe(0);
    expect(summaries.length).toBe(0);
    expect(clientA.getStats().desyncs).toBe(0);
    expect(clientB2.getStats().desyncs).toBe(0);
    expect(clientB2.getStats().confirmedTick).toBe(299);
    expect(progBReconn.actions.hull_slab_hash() >>> 0).toBe(serverProg.actions.hull_slab_hash() >>> 0);

    clientA.dispose();
    clientB.dispose();
    clientB2.dispose();
  });
});

describe("DO hibernation reconstruction: unique monotonic socket IDs & preserved readiness", () => {
  test("restoring hibernated ws-1 preserves ready state, advances seq to ws-2, and starts match cleanly", async () => {
    const fx = await loadNetTestFixtures();
    const prog1 = fx.simMod.createProgram();
    const prog2 = fx.simMod.createProgram();
    try {
      const { layoutHash, buildHash } = fx.clientLayout;
      const roomBefore = new MatchRoom({ sim: createProgramSimAdapter(prog1, fx.simMod.HULL_LAYOUT) });
      const ws1Recv: ArrayBuffer[] = [];
      const ws1Sock = {
        id: "ws-1",
        send(d: ArrayBuffer | Uint8Array) { ws1Recv.push(d instanceof ArrayBuffer ? d.slice(0) : d.slice(0).buffer); },
        close() {},
      };
      expect(roomBefore.onConnect(ws1Sock).ok).toBe(true);
      expect(roomBefore.onMessage("ws-1", encodeHello({
        protoVer: PROTOCOL_VERSION, shipSlotHint: 0, flags: 0, seedHint: 777, layoutHash, buildHash,
      }))).toBe(true);

      // Persist attachment state before DO hibernation.
      const persisted = roomBefore.getSocketState("ws-1");
      expect(persisted).toEqual({ slot: 0, ready: true, epoch: 1, seedHint: 777 });
      if (persisted === null) return;

      // Reconstruct fresh MatchRoom after hibernation (as MatchRoomDO constructor does).
      const roomAfter = new MatchRoom({ sim: createProgramSimAdapter(prog2, fx.simMod.HULL_LAYOUT) });
      let nextSocketSeq = 0;
      const restoredSeq = parseSocketSeq(ws1Sock.id);
      if (restoredSeq > nextSocketSeq) nextSocketSeq = restoredSeq;
      expect(roomAfter.restoreSocket(ws1Sock, persisted).ok).toBe(true);
      expect(nextSocketSeq).toBe(1);

      // Attach second peer using monotonic seq -> must be ws-2 (zero collision with ws-1!).
      const ws2Id = `ws-${++nextSocketSeq}`;
      expect(ws2Id).toBe("ws-2");
      const ws2Recv: ArrayBuffer[] = [];
      const ws2Sock = {
        id: ws2Id,
        send(d: ArrayBuffer | Uint8Array) { ws2Recv.push(d instanceof ArrayBuffer ? d.slice(0) : d.slice(0).buffer); },
        close() {},
      };
      expect(roomAfter.onConnect(ws2Sock).ok).toBe(true);
      expect(roomAfter.onMessage(ws2Id, encodeHello({
        protoVer: PROTOCOL_VERSION, shipSlotHint: 1, flags: 0, seedHint: 777, layoutHash, buildHash,
      }))).toBe(true);

      expect(roomAfter.currentPhase).toBe("Running");
      expect(ws1Recv.length).toBe(1);
      expect(ws2Recv.length).toBe(1);
      expect(decodeMessage(ws1Recv[0] ?? new ArrayBuffer(0))?.type).toBe(MSG_WELCOME);
      expect(decodeMessage(ws2Recv[0] ?? new ArrayBuffer(0))?.type).toBe(MSG_WELCOME);
    } finally {
      prog1.dispose();
      prog2.dispose();
    }
  });
});
