// Transport-agnostic rollback client with RTT/2 + jitter lead pacing (NetTimingController),
// explicit SyncState FSM, MSG_SNAPSHOT resync, and leak-free transport listener cleanup.

import {
  NetTimingController,
  type ClockSlewUpdate,
  type NetTimingOptions,
} from "@hull-lang/engine/parts/net/timing";
import {
  ClientSyncEngine, SNAPSHOT_RING_SIZE,
  type DesyncRecord, type RollbackLayoutLike, type RollbackProgramLike, type SyncState,
} from "./client_sync";
import {
  INPUT_BYTES, MSG_PONG, MSG_SNAPSHOT, MSG_TICK_FRAME, MSG_WELCOME, PING_BYTES,
  PROTOCOL_VERSION, SLOT_AUTO, decodeMessage, encodeHello, quantizeInput,
  writeInputInto, writePingInto, type RawInput, type SnapshotMessage, type WelcomeMessage,
} from "./protocol";
import { createWebSocketTransport, type BinaryTransport, type Unsubscribe } from "./transport";

export {
  SNAPSHOT_RING_SIZE, createWebSocketTransport,
  type BinaryTransport, type DesyncRecord, type RollbackLayoutLike, type RollbackProgramLike, type SyncState, type Unsubscribe,
};

export interface RollbackClientStats {
  readonly state: SyncState;
  readonly shipSlot: number;
  readonly shipCount: number;
  readonly seed: number;
  readonly welcomeReceived: boolean;
  readonly currentTick: number;
  readonly confirmedTick: number;
  readonly framesConfirmed: number;
  readonly rollbacks: number;
  readonly desyncs: number;
  readonly maxRollbackDepth: number;
  readonly ownInputHits: number;
  readonly ownInputTotal: number;
  readonly ownInputHitRate: number;
  readonly packetsSent: number;
  readonly packetsReceived: number;
  readonly matchDone: boolean;
  readonly matchOutcome: number;
  readonly firstDesync: DesyncRecord | null;
  readonly rttP50Ms: number;
  readonly rttP95Ms: number;
  readonly rttSamples: number;
  readonly targetLeadTicks: number;
  readonly slewRatio: number;
}

export interface RollbackClientOptions {
  readonly program: RollbackProgramLike;
  readonly layout: RollbackLayoutLike;
  readonly transport: BinaryTransport;
  readonly shipSlotHint?: number;
  readonly seedHint?: number;
  readonly maxPredictionTicks?: number;
  readonly timingOptions?: NetTimingOptions;
  readonly nowMs?: () => number;
  readonly onWelcome?: (msg: WelcomeMessage) => void;
  readonly onSnapshot?: (msg: SnapshotMessage) => void;
  readonly onConfirmedTick?: (tick: number, localHash: number, serverHash: number) => void;
  readonly onStateChange?: (next: SyncState, prev: SyncState) => void;
  readonly onClose?: (code: number, reason: string) => void;
  readonly onError?: (err: unknown) => void;
}

const RTT_RING_CAP = 256;

function percentile(sorted: Float64Array, len: number, p: number): number {
  if (len === 0) return 0;
  const idx = Math.min(len - 1, Math.max(0, Math.ceil(len * p) - 1));
  return sorted[idx] ?? 0;
}

export class RollbackClient {
  private prog: RollbackProgramLike;
  private lay: RollbackLayoutLike;
  readonly transport: BinaryTransport;
  readonly timing: NetTimingController;
  readonly confirmedLocalHashes: Map<number, number>;
  readonly confirmedServerHashes: Map<number, number>;

  private readonly sync: ClientSyncEngine;
  private readonly shipSlotHint: number;
  private readonly seedHint: number;
  private readonly nowMs: () => number;
  private readonly onCloseCb: ((code: number, reason: string) => void) | undefined;
  private readonly onErrorCb: ((err: unknown) => void) | undefined;
  private readonly unsubscribers: Unsubscribe[] = [];

  private readonly inputBuf = new ArrayBuffer(INPUT_BYTES);
  private readonly inputView: DataView;
  private readonly pingBuf = new ArrayBuffer(PING_BYTES);
  private readonly pingView: DataView;
  private readonly rttRing = new Float64Array(RTT_RING_CAP);
  private readonly rttSortScratch = new Float64Array(RTT_RING_CAP);

  private packetsSent = 0;
  private packetsReceived = 0;
  private inputSeq = 1;
  private pingSeq = 0;
  private clockAccumMs = 0;
  private rttHead = 0;
  private rttCount = 0;
  private disposed = false;

  constructor(opts: RollbackClientOptions) {
    this.prog = opts.program;
    this.lay = opts.layout;
    this.transport = opts.transport;
    this.shipSlotHint = opts.shipSlotHint ?? SLOT_AUTO;
    this.seedHint = (opts.seedHint ?? 1337) >>> 0;
    this.nowMs = opts.nowMs ?? (() => performance.now());
    this.onCloseCb = opts.onClose;
    this.onErrorCb = opts.onError;

    this.timing = new NetTimingController({
      tickHz: 60,
      leadMarginTicks: 1,
      maxSlewRatio: 0.2,
      slewGain: 0.15,
      snapErrorTicks: 6,
      ...opts.timingOptions,
    });

    const syncCallbacks = {
      ...(opts.onWelcome !== undefined ? { onWelcome: opts.onWelcome } : {}),
      ...(opts.onSnapshot !== undefined ? { onSnapshot: opts.onSnapshot } : {}),
      ...(opts.onConfirmedTick !== undefined ? { onConfirmedTick: opts.onConfirmedTick } : {}),
      ...(opts.onStateChange !== undefined ? { onStateChange: opts.onStateChange } : {}),
    };
    this.sync = new ClientSyncEngine(opts.program, opts.layout, opts.maxPredictionTicks ?? 40, syncCallbacks);
    this.confirmedLocalHashes = this.sync.confirmedLocalHashes;
    this.confirmedServerHashes = this.sync.confirmedServerHashes;
    this.inputView = new DataView(this.inputBuf);
    this.pingView = new DataView(this.pingBuf);

    this.registerUnsub(this.transport.onMessage((buf) => this.handleBinaryMessage(buf)));
    this.registerUnsub(this.transport.onClose((code, reason) => this.handleTransportClose(code, reason)));
    this.registerUnsub(this.transport.onError((err) => this.handleTransportError(err)));
    this.registerUnsub(this.transport.onOpen(() => this.sendHello()));
  }

  get program(): RollbackProgramLike { return this.prog; }
  get layout(): RollbackLayoutLike { return this.lay; }
  get state(): SyncState { return this.sync.state; }

  rebindProgram(nextProg: RollbackProgramLike, nextLayout: RollbackLayoutLike): void {
    if (this.disposed) return;
    this.prog = nextProg;
    this.lay = nextLayout;
    this.sync.rebindProgram(nextProg, nextLayout);
  }

  sendHello(): void {
    if (this.disposed || this.sync.state === "Closed") return;
    if (this.sync.state === "Connecting") this.sync.setState("Handshaking");
    this.transport.send(encodeHello({
      protoVer: PROTOCOL_VERSION,
      shipSlotHint: this.shipSlotHint,
      flags: 0,
      seedHint: this.seedHint,
      layoutHash: this.layout.layoutHash,
      buildHash: this.layout.buildHash,
    }));
    this.packetsSent += 1;
  }

  sendPing(): void {
    if (this.disposed || this.sync.state === "Closed") return;
    const seq = (this.pingSeq++) & 0xffff;
    writePingInto(this.pingView, {
      flags: 0,
      seq,
      clientTimeUs: Math.floor(this.nowMs() * 1000) >>> 0,
      serverTimeUs: 0,
    });
    this.transport.send(this.pingBuf.slice(0));
    this.packetsSent += 1;
  }

  stepLocal(rawInput: RawInput): boolean {
    if (this.disposed || !this.sync.canStepLocal()) return false;
    const q = quantizeInput(rawInput);
    const steppedTick = this.sync.stepPredicted(q);
    if (steppedTick === null) return false;

    const seq = this.inputSeq & 0xffff;
    this.inputSeq = (this.inputSeq + 1) & 0xffff;
    writeInputInto(this.inputView, {
      seq,
      shipSlot: this.sync.shipSlot,
      tick: steppedTick,
      buttons: q.buttons,
      sailCmd: q.sailCmd,
      rudderI16: q.rudderI16,
      aimYawU16: q.aimYawU16,
    });
    this.transport.send(this.inputBuf.slice(0));
    this.packetsSent += 1;
    return true;
  }

  getClockSlew(): ClockSlewUpdate {
    return this.timing.updateClock(this.sync.lastServerTick, this.sync.currentTick);
  }

  advanceClock(dtMs: number, sampleInput: (tick: number) => RawInput): number {
    if (this.disposed || this.sync.state !== "Synced") return 0;
    const slew = this.timing.updateClock(this.sync.lastServerTick, this.sync.currentTick);
    let steps = 0;

    if (slew.shouldSnap && slew.errorTicks > 0) {
      const catchup = Math.min(6, Math.ceil(slew.errorTicks));
      for (let i = 0; i < catchup; i++) {
        if (!this.stepLocal(sampleInput(this.sync.currentTick))) break;
        steps += 1;
      }
      this.clockAccumMs = 0;
      return steps;
    }

    this.clockAccumMs += this.timing.scaleDeltaMs(dtMs);
    while (this.clockAccumMs >= this.timing.tickMs && steps < 4) {
      if (!this.stepLocal(sampleInput(this.sync.currentTick))) break;
      this.clockAccumMs -= this.timing.tickMs;
      steps += 1;
    }
    return steps;
  }

  handleBinaryMessage(buf: ArrayBuffer): void {
    if (this.disposed) return;
    const msg = decodeMessage(buf);
    if (!msg) return;
    this.packetsReceived += 1;

    switch (msg.type) {
      case MSG_WELCOME:
        this.clockAccumMs = 0;
        this.sync.handleWelcome(msg);
        return;
      case MSG_SNAPSHOT:
        this.clockAccumMs = 0;
        this.sync.handleSnapshot(msg);
        return;
      case MSG_TICK_FRAME:
        this.sync.handleTickFrame(msg);
        if (this.sync.state === "Synced") this.timing.updateClock(msg.tick, this.sync.currentTick);
        return;
      case MSG_PONG: {
        const nowUs = Math.floor(this.nowMs() * 1000) >>> 0;
        const deltaUs = (nowUs - msg.clientTimeUs) >>> 0;
        if (deltaUs < 60_000_000) {
          const rttMs = deltaUs / 1000;
          this.rttRing[this.rttHead] = rttMs;
          this.rttHead = (this.rttHead + 1) & (RTT_RING_CAP - 1);
          if (this.rttCount < RTT_RING_CAP) this.rttCount += 1;
          this.timing.recordRttSample(rttMs);
        }
        return;
      }
      default:
        return;
    }
  }

  getStats(): RollbackClientStats {
    const n = this.rttCount;
    for (let i = 0; i < n; i++) this.rttSortScratch[i] = this.rttRing[i] ?? 0;
    this.rttSortScratch.subarray(0, n).sort();
    const snap = this.timing.getSnapshot();
    const total = this.sync.ownInputTotal;
    return {
      state: this.sync.state,
      shipSlot: this.sync.shipSlot,
      shipCount: this.sync.shipCount,
      seed: this.sync.seed,
      welcomeReceived: this.sync.welcomeReceived,
      currentTick: this.sync.currentTick,
      confirmedTick: this.sync.confirmedTick,
      framesConfirmed: this.sync.framesConfirmed,
      rollbacks: this.sync.rollbacks,
      desyncs: this.sync.desyncs,
      maxRollbackDepth: this.sync.maxRollbackDepth,
      ownInputHits: this.sync.ownInputHits,
      ownInputTotal: total,
      ownInputHitRate: total > 0 ? this.sync.ownInputHits / total : 0,
      packetsSent: this.packetsSent,
      packetsReceived: this.packetsReceived,
      matchDone: this.sync.matchDone,
      matchOutcome: this.sync.matchOutcome,
      firstDesync: this.sync.firstDesync,
      rttP50Ms: percentile(this.rttSortScratch, n, 0.5),
      rttP95Ms: percentile(this.rttSortScratch, n, 0.95),
      rttSamples: n,
      targetLeadTicks: snap.targetLeadTicks,
      slewRatio: snap.slewRatio,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const unsub of this.unsubscribers) unsub();
    this.unsubscribers.length = 0;
    this.sync.clear();
    this.sync.setState("Closed");
    this.transport.close(1000, "dispose");
  }

  private registerUnsub(fn: Unsubscribe | void): void {
    if (typeof fn === "function") this.unsubscribers.push(fn);
  }

  private handleTransportClose(code: number, reason: string): void {
    if (this.disposed) return;
    if (this.sync.state !== "Ended") this.sync.setState("Closed");
    this.onCloseCb?.(code, reason);
  }

  private handleTransportError(err: unknown): void {
    if (this.disposed) return;
    this.onErrorCb?.(err);
  }
}
