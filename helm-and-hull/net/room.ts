// Pure, transport-agnostic authoritative 1v1 MatchRoom state machine.
// Explicit RoomPhase & SlotController FSMs, zero lingering authority on disconnect,
// strict pre-HELLO rejection, wrap-safe seq, hull_slab_hash(), MSG_SNAPSHOT, Wasm NN backfill.

import type { BackfillController, MatchRoomSim, RoomSimLayout } from "./backfill";
import {
  MSG_HELLO, MSG_INPUT, MSG_PING, MSG_TICK_FRAME, NEUTRAL_INPUT, PONG_BYTES,
  PROTOCOL_VERSION, TICK_FLAG_DONE, TICK_FRAME_BYTES, decodeMessage,
  dequantizeAimYaw, dequantizeRudder, encodeSnapshot, encodeWelcome, isSeqNewer,
  writePongInto, writeTickFrameInto, type QuantizedInput, type TickFrameMessage,
} from "./protocol";

export type RoomPhase = "Lobby" | "Running" | "Ended";

export type SlotController =
  | { readonly kind: "Vacant" }
  | { readonly kind: "Human"; readonly clientId: string; readonly epoch: number; readonly ready: boolean; readonly lastSeq: number; readonly hasSeq: boolean }
  | { readonly kind: "AiBackfill"; readonly sinceTick: number };

export interface RoomSocket {
  readonly id: string;
  send(data: ArrayBuffer | Uint8Array): void;
  close(code?: number, reason?: string): void;
}

export interface MatchSummary {
  readonly seed: number; readonly endTick: number; readonly outcome: number;
  readonly finalSlabHash: number; readonly layoutHash: string; readonly buildHash: string;
}

export interface RoomStorageAdapter {
  writeMatchSummary(summary: MatchSummary): void | Promise<void>;
}

export interface MatchRoomOptions {
  readonly sim: MatchRoomSim; readonly backfill?: BackfillController | null;
  readonly storageAdapter?: RoomStorageAdapter | null; readonly nowMs?: () => number;
  readonly defaultSeed?: number; readonly maxInputAheadTicks?: number;
}

export interface RoomStats {
  readonly phase: RoomPhase; readonly tick: number; readonly slabHash: number;
  readonly packetsIn: number; readonly packetsOut: number; readonly storageWrites: number;
  readonly avgStepUs: number; readonly maxStepUs: number; readonly active: boolean;
  readonly players: number; readonly seed: number; readonly outcome: number;
  readonly layoutHash: string; readonly buildHash: string;
  readonly ownInputHits: readonly [number, number];
  readonly ownInputMisses: readonly [number, number];
  readonly slots: readonly [SlotController, SlotController];
}

export type ConnectResult =
  | { readonly ok: true; readonly slot: 0 | 1; readonly epoch: number }
  | { readonly ok: false; readonly reason: string };

export interface RestoredSocketState {
  readonly slot: 0 | 1; readonly ready: boolean; readonly epoch: number; readonly seedHint?: number;
}

export function parseSocketSeq(id: string): number {
  const m = /^ws-(\d+)$/.exec(id);
  return m && m[1] ? Number.parseInt(m[1], 10) || 0 : 0;
}

interface SocketBinding { readonly socket: RoomSocket; slot: 0 | 1; readonly epoch: number; seedHint: number; }

const SHIP_COUNT_1V1 = 2;

export class MatchRoom {
  private readonly sim: MatchRoomSim;
  private readonly backfill: BackfillController | null;
  private readonly storageAdapter: RoomStorageAdapter | null;
  private readonly nowMs: () => number;
  private readonly defaultSeed: number;
  private readonly maxInputAheadTicks: number;

  private phase: RoomPhase = "Lobby";
  private slots: [SlotController, SlotController] = [{ kind: "Vacant" }, { kind: "Vacant" }];
  private readonly bindings = new Map<string, SocketBinding>();
  private nextEpoch = 0;

  private seed = 1337; private simTick = 0; private lastSlabHash = 0; private matchOutcome = 0;
  private packetsIn = 0; private packetsOut = 0; private storageWrites = 0;
  private totalStepUs = 0; private maxStepUs = 0; private stepSamples = 0;

  private readonly inputQueues: readonly [Map<number, QuantizedInput>, Map<number, QuantizedInput>] = [new Map(), new Map()];
  private lastInputs: [QuantizedInput, QuantizedInput] = [NEUTRAL_INPUT, NEUTRAL_INPUT];
  private ownInputHits: [number, number] = [0, 0];
  private ownInputMisses: [number, number] = [0, 0];

  private readonly tickBuf = new ArrayBuffer(TICK_FRAME_BYTES);
  private readonly tickView: DataView;
  private readonly pongBuf = new ArrayBuffer(PONG_BYTES);
  private readonly pongView: DataView;

  constructor(opts: MatchRoomOptions) {
    this.sim = opts.sim; this.backfill = opts.backfill ?? null;
    this.storageAdapter = opts.storageAdapter ?? null;
    this.nowMs = opts.nowMs ?? (() => performance.now());
    this.defaultSeed = (opts.defaultSeed ?? 1337) >>> 0;
    this.maxInputAheadTicks = Math.max(8, opts.maxInputAheadTicks ?? 120);
    this.tickView = new DataView(this.tickBuf); this.pongView = new DataView(this.pongBuf);
  }

  get currentPhase(): RoomPhase { return this.phase; }
  get currentTick(): number { return this.simTick; }
  get activeSocketCount(): number { return this.bindings.size; }
  get layout(): RoomSimLayout { return this.sim.layout; }
  getSlotController(slot: 0 | 1): SlotController { return this.slots[slot]; }
  getSlotLastInput(slot: 0 | 1): QuantizedInput { return this.lastInputs[slot]; }

  onConnect(socket: RoomSocket): ConnectResult {
    if (this.phase === "Ended") return { ok: false, reason: "Match ended" };
    const slot = this.findOpenSlot();
    if (slot === null) return { ok: false, reason: "Room full (1v1 max 2 players)" };
    const epoch = ++this.nextEpoch;
    this.slots[slot] = { kind: "Human", clientId: socket.id, epoch, ready: false, lastSeq: 0, hasSeq: false };
    this.bindings.set(socket.id, { socket, slot, epoch, seedHint: 0 });
    return { ok: true, slot, epoch };
  }

  restoreSocket(socket: RoomSocket, state: RestoredSocketState): ConnectResult {
    if (this.phase === "Ended") return { ok: false, reason: "Match ended" };
    const pref = this.slots[state.slot].kind;
    const slot: 0 | 1 | null =
      pref === "Vacant" || (this.phase === "Running" && pref === "AiBackfill") ? state.slot : this.findOpenSlot();
    if (slot === null) return { ok: false, reason: "Room full (1v1 max 2 players)" };
    const epoch = state.epoch > 0 ? state.epoch : ++this.nextEpoch;
    if (epoch > this.nextEpoch) this.nextEpoch = epoch;
    this.slots[slot] = { kind: "Human", clientId: socket.id, epoch, ready: state.ready, lastSeq: 0, hasSeq: false };
    this.bindings.set(socket.id, { socket, slot, epoch, seedHint: (state.seedHint ?? 0) >>> 0 });
    return { ok: true, slot, epoch };
  }

  getSocketState(socketId: string): RestoredSocketState | null {
    const binding = this.bindings.get(socketId);
    if (!binding) return null;
    const ctrl = this.slots[binding.slot];
    if (ctrl.kind !== "Human" || ctrl.clientId !== socketId || ctrl.epoch !== binding.epoch) return null;
    return { slot: binding.slot, ready: ctrl.ready, epoch: binding.epoch, seedHint: binding.seedHint };
  }

  onMessage(socketId: string, data: ArrayBuffer | ArrayBufferView): boolean {
    const binding = this.bindings.get(socketId);
    if (!binding) return false;
    const ctrl = this.slots[binding.slot];
    if (ctrl.kind !== "Human" || ctrl.clientId !== socketId || ctrl.epoch !== binding.epoch) return false;

    const msg = decodeMessage(data);
    if (!msg) return false;
    this.packetsIn += 1;

    if (msg.type === MSG_PING) {
      writePongInto(this.pongView, {
        flags: msg.flags, seq: msg.seq, clientTimeUs: msg.clientTimeUs,
        serverTimeUs: Math.floor(this.nowMs() * 1000) >>> 0,
      });
      binding.socket.send(this.pongBuf.slice(0));
      this.packetsOut += 1;
      return true;
    }

    if (msg.type === MSG_HELLO) {
      if (msg.protoVer !== PROTOCOL_VERSION) {
        binding.socket.close(1002, "Unsupported protocol version"); this.onDisconnect(socketId); return false;
      }
      if (msg.layoutHash !== this.sim.layout.layoutHash || msg.buildHash !== this.sim.layout.buildHash) {
        binding.socket.close(1008, "Layout or build hash mismatch"); this.onDisconnect(socketId); return false;
      }
      if (
        this.phase === "Lobby" && (msg.shipSlotHint === 0 || msg.shipSlotHint === 1) &&
        msg.shipSlotHint !== binding.slot && this.slots[msg.shipSlotHint].kind === "Vacant"
      ) {
        this.slots[binding.slot] = { kind: "Vacant" };
        binding.slot = msg.shipSlotHint;
      }
      binding.seedHint = msg.seedHint >>> 0;
      this.slots[binding.slot] = { kind: "Human", clientId: socketId, epoch: binding.epoch, ready: true, lastSeq: 0, hasSeq: false };
      if (this.phase === "Lobby") this.maybeStartMatch();
      else if (this.phase === "Running") this.syncReconnectingClient(binding);
      return true;
    }

    if (msg.type === MSG_INPUT) {
      if (!ctrl.ready || this.phase !== "Running" || msg.shipSlot !== binding.slot) return false;
      if (ctrl.hasSeq && !isSeqNewer(msg.seq, ctrl.lastSeq)) return false;
      this.slots[binding.slot] = { ...ctrl, lastSeq: msg.seq, hasSeq: true };
      const q: QuantizedInput = { buttons: msg.buttons, sailCmd: msg.sailCmd, rudderI16: msg.rudderI16, aimYawU16: msg.aimYawU16 };
      if (msg.tick >= this.simTick) {
        if (msg.tick <= this.simTick + this.maxInputAheadTicks) this.inputQueues[binding.slot].set(msg.tick, q);
      } else {
        this.lastInputs[binding.slot] = q;
      }
      return true;
    }
    return false;
  }

  onDisconnect(socketId: string): void {
    const binding = this.bindings.get(socketId);
    if (!binding) return;
    this.bindings.delete(socketId);
    const ctrl = this.slots[binding.slot];
    if (ctrl.kind !== "Human" || ctrl.clientId !== socketId || ctrl.epoch !== binding.epoch) return;

    this.inputQueues[binding.slot].clear();
    this.lastInputs[binding.slot] = NEUTRAL_INPUT;
    this.slots[binding.slot] = this.phase === "Running" ? { kind: "AiBackfill", sinceTick: this.simTick } : { kind: "Vacant" };
  }

  stepTick(): TickFrameMessage | null {
    if (this.phase !== "Running") return null;
    const tick = this.simTick;
    for (const slot of [0, 1] as const) {
      const inp = this.resolveSlotInput(slot, tick);
      this.sim.setInput(slot, dequantizeRudder(inp.rudderI16), inp.sailCmd, dequantizeAimYaw(inp.aimYawU16), inp.buttons);
    }

    const t0 = this.nowMs();
    this.sim.stepTick();
    const dtUs = Math.max(0, (this.nowMs() - t0) * 1000);
    this.totalStepUs += dtUs;
    this.stepSamples += 1;
    if (dtUs > this.maxStepUs) this.maxStepUs = dtUs;

    const slabHash = this.sim.slabHash() >>> 0;
    const done = this.sim.readEpisodeDone();
    const outcome = this.sim.readEpisodeOutcome() & 0xff;
    const frame: TickFrameMessage = {
      type: MSG_TICK_FRAME, flags: done ? TICK_FLAG_DONE : 0, tick, slabHash,
      p0: this.lastInputs[0], p1: this.lastInputs[1], outcome,
    };

    writeTickFrameInto(this.tickView, frame);
    this.broadcastToReadyHumans(this.tickBuf);
    this.lastSlabHash = slabHash;
    this.simTick = tick + 1;
    if (done) this.finishMatch(tick, outcome, slabHash);
    return frame;
  }

  getStats(): RoomStats {
    return {
      phase: this.phase, tick: this.simTick, slabHash: this.lastSlabHash,
      packetsIn: this.packetsIn, packetsOut: this.packetsOut, storageWrites: this.storageWrites,
      avgStepUs: this.stepSamples > 0 ? this.totalStepUs / this.stepSamples : 0, maxStepUs: this.maxStepUs,
      active: this.phase === "Running", players: this.bindings.size, seed: this.seed, outcome: this.matchOutcome,
      layoutHash: this.sim.layout.layoutHash, buildHash: this.sim.layout.buildHash,
      ownInputHits: [this.ownInputHits[0], this.ownInputHits[1]],
      ownInputMisses: [this.ownInputMisses[0], this.ownInputMisses[1]],
      slots: [this.slots[0], this.slots[1]],
    };
  }

  private resolveSlotInput(slot: 0 | 1, tick: number): QuantizedInput {
    const ctrl = this.slots[slot];
    if (ctrl.kind === "Human" && ctrl.ready) {
      const queue = this.inputQueues[slot];
      const queued = queue.get(tick);
      if (queued !== undefined) {
        queue.delete(tick);
        this.lastInputs[slot] = queued;
        this.ownInputHits[slot] += 1;
      } else {
        this.ownInputMisses[slot] += 1;
      }
      for (const qt of queue.keys()) if (qt <= tick) queue.delete(qt);
      return this.lastInputs[slot];
    }
    const next = ctrl.kind === "AiBackfill" && this.backfill ? this.backfill.computeInput(this.sim, slot, tick) : NEUTRAL_INPUT;
    this.lastInputs[slot] = next;
    return next;
  }

  private finishMatch(endTick: number, outcome: number, finalSlabHash: number): void {
    this.phase = "Ended";
    this.matchOutcome = outcome;
    this.inputQueues[0].clear();
    this.inputQueues[1].clear();
    if (this.storageAdapter) {
      this.storageWrites += 1;
      void this.storageAdapter.writeMatchSummary({
        seed: this.seed, endTick, outcome, finalSlabHash,
        layoutHash: this.sim.layout.layoutHash, buildHash: this.sim.layout.buildHash,
      });
    }
  }

  private findOpenSlot(): 0 | 1 | null {
    for (const slot of [0, 1] as const) {
      const k = this.slots[slot].kind;
      if (k === "Vacant" || (this.phase === "Running" && k === "AiBackfill")) return slot;
    }
    return null;
  }

  private maybeStartMatch(): void {
    const s0 = this.slots[0], s1 = this.slots[1];
    if (s0.kind !== "Human" || !s0.ready || s1.kind !== "Human" || !s1.ready) return;
    const b0 = this.bindings.get(s0.clientId), b1 = this.bindings.get(s1.clientId);
    if (!b0 || !b1) return;
    this.seed = b0.seedHint !== 0 ? b0.seedHint : b1.seedHint !== 0 ? b1.seedHint : this.defaultSeed;
    this.sim.hull_reset_authoritative?.();
    this.sim.resetMatch(this.seed, SHIP_COUNT_1V1);
    this.simTick = 0; this.lastSlabHash = this.sim.slabHash() >>> 0; this.matchOutcome = 0;
    this.inputQueues[0].clear(); this.inputQueues[1].clear();
    this.lastInputs = [NEUTRAL_INPUT, NEUTRAL_INPUT];
    this.ownInputHits = [0, 0]; this.ownInputMisses = [0, 0];
    this.totalStepUs = 0; this.maxStepUs = 0; this.stepSamples = 0;
    this.phase = "Running";
    this.sendWelcome(b0, 0); this.sendWelcome(b1, 0);
  }

  private syncReconnectingClient(binding: SocketBinding): void {
    this.inputQueues[binding.slot].clear();
    this.lastInputs[binding.slot] = NEUTRAL_INPUT;
    this.sendWelcome(binding, this.simTick);
    const slabBytes = new Uint8Array(this.sim.layout.totalBytes);
    slabBytes.set(new Uint8Array(this.sim.memory.buffer, 0, this.sim.layout.totalBytes));
    binding.socket.send(encodeSnapshot({
      serverTick: this.simTick, seed: this.seed,
      layoutHash: this.sim.layout.layoutHash, buildHash: this.sim.layout.buildHash,
      slabHash: this.sim.slabHash() >>> 0, slabBytes,
    }));
    this.packetsOut += 1;
  }

  private sendWelcome(binding: SocketBinding, serverTick: number): void {
    binding.socket.send(encodeWelcome({
      shipSlot: binding.slot, shipCount: SHIP_COUNT_1V1, seed: this.seed, serverTick,
      layoutHash: this.sim.layout.layoutHash, buildHash: this.sim.layout.buildHash,
    }));
    this.packetsOut += 1;
  }

  private broadcastToReadyHumans(buf: ArrayBuffer): void {
    for (const binding of this.bindings.values()) {
      const ctrl = this.slots[binding.slot];
      if (ctrl.kind !== "Human" || !ctrl.ready || ctrl.epoch !== binding.epoch) continue;
      try {
        binding.socket.send(buf.slice(0));
        this.packetsOut += 1;
      } catch {
        // Broken socket will be cleaned up by transport close/error callback.
      }
    }
  }
}
