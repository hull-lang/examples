// Deterministic rollback & sync state machine backed by SnapshotRing and hull_slab_hash().
// Enforces terminal TICK_FLAG_DONE hard boundary, MSG_SNAPSHOT resync, and Desynced halt.

import { SnapshotRing } from "@hull-lang/engine/parts/net/snapshot_ring";
import {
  NEUTRAL_INPUT, TICK_FLAG_DONE, dequantizeAimYaw, dequantizeRudder, inputsEqual,
  type QuantizedInput, type SnapshotMessage, type TickFrameMessage, type WelcomeMessage,
} from "./protocol";

export type SyncState = "Connecting" | "Handshaking" | "Synced" | "Desynced" | "Ended" | "Closed";

export interface RollbackProgramLike {
  readonly memory: WebAssembly.Memory;
  readonly actions: {
    readonly hull_reset_authoritative?: () => void;
    readonly reset_match_ex?: (seed: number, ship_count: number) => void;
    readonly reset_match?: (seed: number, ship_count?: number) => void;
    readonly set_input: (slot: number, rudder: number, sail_cmd: number, aim_yaw: number, buttons: number) => void;
    readonly step_tick: () => void;
    readonly hull_slab_hash: () => number;
  };
  readonly disposed: boolean;
  dispose(): void;
}

export interface RollbackLayoutLike { readonly layoutHash: string; readonly buildHash: string; readonly totalBytes: number; }
export interface DesyncRecord { readonly tick: number; readonly localHash: number; readonly serverHash: number; readonly reason: string; }

export interface ClientSyncCallbacks {
  readonly onWelcome?: (msg: WelcomeMessage) => void;
  readonly onSnapshot?: (msg: SnapshotMessage) => void;
  readonly onConfirmedTick?: (tick: number, localHash: number, serverHash: number) => void;
  readonly onStateChange?: (next: SyncState, prev: SyncState) => void;
}

export const SNAPSHOT_RING_SIZE = 64 as const;
const SNAPSHOT_RING_MASK = SNAPSHOT_RING_SIZE - 1;

export class ClientSyncEngine {
  private prog: RollbackProgramLike;
  private lay: RollbackLayoutLike;
  readonly confirmedLocalHashes = new Map<number, number>();
  readonly confirmedServerHashes = new Map<number, number>();

  private readonly maxPredictionTicks: number;
  private readonly callbacks: ClientSyncCallbacks;
  private readonly snapshots: SnapshotRing;
  private readonly simP0: QuantizedInput[];
  private readonly simP1: QuantizedInput[];
  private readonly localInputs: QuantizedInput[];
  private readonly localInputTicks = new Int32Array(SNAPSHOT_RING_SIZE);
  private readonly postHashes = new Uint32Array(SNAPSHOT_RING_SIZE);
  private readonly postHashTicks = new Int32Array(SNAPSHOT_RING_SIZE);
  private readonly authQueue = new Map<number, TickFrameMessage>();

  private syncState: SyncState = "Connecting";
  private lastConfirmed0: QuantizedInput = NEUTRAL_INPUT;
  private lastConfirmed1: QuantizedInput = NEUTRAL_INPUT;
  private pendingSnapshot = false;
  private pendingSnapshotTick = 0;

  shipSlot = 0; shipCount = 2; seed = 0; welcomeReceived = false;
  currentTick = 0; confirmedTick = -1; lastServerTick = 0; framesConfirmed = 0;
  rollbacks = 0; desyncs = 0; maxRollbackDepth = 0;
  ownInputHits = 0; ownInputTotal = 0; matchDone = false; matchOutcome = 0;
  firstDesync: DesyncRecord | null = null;

  constructor(
    program: RollbackProgramLike,
    layout: RollbackLayoutLike,
    maxPredictionTicks: number,
    callbacks: ClientSyncCallbacks,
  ) {
    this.prog = program;
    this.lay = layout;
    this.maxPredictionTicks = Math.min(SNAPSHOT_RING_SIZE - 4, Math.max(1, maxPredictionTicks));
    this.callbacks = callbacks;
    this.snapshots = new SnapshotRing(SNAPSHOT_RING_SIZE, layout.totalBytes);
    this.localInputTicks.fill(-1);
    this.postHashTicks.fill(-1);
    this.simP0 = Array.from({ length: SNAPSHOT_RING_SIZE }, () => NEUTRAL_INPUT);
    this.simP1 = Array.from({ length: SNAPSHOT_RING_SIZE }, () => NEUTRAL_INPUT);
    this.localInputs = Array.from({ length: SNAPSHOT_RING_SIZE }, () => NEUTRAL_INPUT);
  }

  get program(): RollbackProgramLike { return this.prog; }
  get layout(): RollbackLayoutLike { return this.lay; }
  get state(): SyncState { return this.syncState; }

  rebindProgram(nextProg: RollbackProgramLike, nextLayout: RollbackLayoutLike): void {
    this.prog = nextProg;
    this.lay = nextLayout;
  }

  setState(next: SyncState): void {
    if (this.syncState === next) return;
    const prev = this.syncState;
    this.syncState = next;
    this.callbacks.onStateChange?.(next, prev);
  }

  canStepLocal(): boolean {
    if (this.syncState !== "Synced" || this.pendingSnapshot || this.matchDone) return false;
    return this.currentTick - (this.confirmedTick + 1) < this.maxPredictionTicks;
  }

  stepPredicted(q: QuantizedInput): number | null {
    if (!this.canStepLocal()) return null;
    const t = this.currentTick;
    const idx = t & SNAPSHOT_RING_MASK;
    this.localInputs[idx] = q;
    this.localInputTicks[idx] = t;
    const p0 = this.shipSlot === 0 ? q : this.lastConfirmed0;
    const p1 = this.shipSlot === 1 ? q : this.lastConfirmed1;
    this.snapshots.saveFromMemory(t, this.program.memory, 0);
    this.simP0[idx] = p0;
    this.simP1[idx] = p1;
    this.postHashes[idx] = this.executeTick(p0, p1);
    this.postHashTicks[idx] = t;
    this.currentTick = t + 1;
    return t;
  }

  handleWelcome(msg: WelcomeMessage): void {
    if (this.syncState === "Closed") return;
    if (msg.layoutHash !== this.layout.layoutHash || msg.buildHash !== this.layout.buildHash) {
      this.enterDesynced(msg.serverTick, 0, 0, "Welcome layout/build hash mismatch");
      return;
    }
    this.shipSlot = msg.shipSlot; this.shipCount = msg.shipCount; this.seed = msg.seed;
    this.welcomeReceived = true; this.matchDone = false; this.matchOutcome = 0; this.firstDesync = null;
    this.confirmedLocalHashes.clear(); this.confirmedServerHashes.clear(); this.authQueue.clear();
    this.resetRingToTick(msg.serverTick);

    if (msg.serverTick === 0) {
      this.pendingSnapshot = false;
      this.pendingSnapshotTick = 0;
      this.program.actions.hull_reset_authoritative?.();
      if (this.program.actions.reset_match_ex) this.program.actions.reset_match_ex(this.seed, this.shipCount);
      else if (this.program.actions.reset_match) this.program.actions.reset_match(this.seed, this.shipCount);
      this.setState("Synced");
    } else {
      this.pendingSnapshot = true;
      this.pendingSnapshotTick = msg.serverTick;
      this.setState("Handshaking");
    }
    this.callbacks.onWelcome?.(msg);
  }

  handleSnapshot(msg: SnapshotMessage): void {
    if (this.syncState === "Closed" || this.syncState === "Ended") return;
    if (
      msg.layoutHash !== this.layout.layoutHash ||
      msg.buildHash !== this.layout.buildHash ||
      msg.slabBytes.byteLength !== this.layout.totalBytes
    ) {
      this.enterDesynced(msg.serverTick, 0, msg.slabHash, "Snapshot layout/size mismatch");
      return;
    }
    new Uint8Array(this.program.memory.buffer, 0, this.layout.totalBytes).set(msg.slabBytes, 0);
    const localHash = this.program.actions.hull_slab_hash() >>> 0;
    if (localHash !== msg.slabHash) {
      this.enterDesynced(msg.serverTick, localHash, msg.slabHash, "Snapshot slab hash mismatch");
      return;
    }
    this.seed = msg.seed;
    this.pendingSnapshot = false;
    this.pendingSnapshotTick = 0;
    this.resetRingToTick(msg.serverTick);
    for (const qt of this.authQueue.keys()) if (qt < msg.serverTick) this.authQueue.delete(qt);
    this.setState("Synced");
    this.callbacks.onSnapshot?.(msg);
    this.drainAuthQueue();
  }

  handleTickFrame(frame: TickFrameMessage): void {
    if (this.syncState === "Closed" || this.syncState === "Ended" || this.syncState === "Desynced") return;
    if (frame.tick > this.lastServerTick) this.lastServerTick = frame.tick;
    if (this.pendingSnapshot) {
      if (frame.tick >= this.pendingSnapshotTick) this.authQueue.set(frame.tick, frame);
      return;
    }
    if (this.syncState !== "Synced" || frame.tick <= this.confirmedTick) return;
    this.authQueue.set(frame.tick, frame);
    this.drainAuthQueue();
  }

  clear(): void {
    this.authQueue.clear();
    this.snapshots.clear();
    this.localInputTicks.fill(-1);
    this.postHashTicks.fill(-1);
  }

  private resetRingToTick(serverTick: number): void {
    this.currentTick = serverTick;
    this.confirmedTick = serverTick - 1;
    this.lastServerTick = Math.max(this.lastServerTick, serverTick);
    this.lastConfirmed0 = NEUTRAL_INPUT;
    this.lastConfirmed1 = NEUTRAL_INPUT;
    this.snapshots.clear();
    this.localInputTicks.fill(-1);
    this.postHashTicks.fill(-1);
  }

  private drainAuthQueue(): void {
    while (this.syncState === "Synced") {
      const nextTick = this.confirmedTick + 1;
      const frame = this.authQueue.get(nextTick);
      if (!frame) break;
      this.authQueue.delete(nextTick);
      this.applyAuthoritativeFrame(frame);
    }
  }

  private applyAuthoritativeFrame(frame: TickFrameMessage): void {
    const t = frame.tick;
    const idx = t & SNAPSHOT_RING_MASK;
    if (this.localInputTicks[idx] === t) {
      this.ownInputTotal += 1;
      const localSent = this.localInputs[idx];
      if (localSent !== undefined && inputsEqual(localSent, this.shipSlot === 0 ? frame.p0 : frame.p1)) {
        this.ownInputHits += 1;
      }
    }
    this.lastConfirmed0 = frame.p0;
    this.lastConfirmed1 = frame.p1;
    if ((frame.flags & TICK_FLAG_DONE) !== 0) {
      this.applyTerminalFrame(frame);
      return;
    }

    let verifiedLocalHash = 0;
    if (t < this.currentTick) {
      const prevP0 = this.simP0[idx] ?? NEUTRAL_INPUT;
      const prevP1 = this.simP1[idx] ?? NEUTRAL_INPUT;
      const matched = inputsEqual(prevP0, frame.p0) && inputsEqual(prevP1, frame.p1);
      if (matched && this.postHashTicks[idx] === t) {
        verifiedLocalHash = (this.postHashes[idx] ?? 0) >>> 0;
      } else {
        if (!this.snapshots.restoreToMemory(t, this.program.memory, 0)) {
          this.enterDesynced(t, 0, frame.slabHash, "Snapshot ring miss during rollback");
          return;
        }
        if (!matched) {
          this.rollbacks += 1;
          this.maxRollbackDepth = Math.max(this.maxRollbackDepth, this.currentTick - t);
        }
        verifiedLocalHash = this.replayFrom(t, frame.p0, frame.p1);
      }
    } else if (t === this.currentTick) {
      this.snapshots.saveFromMemory(t, this.program.memory, 0);
      this.simP0[idx] = frame.p0;
      this.simP1[idx] = frame.p1;
      verifiedLocalHash = this.executeTick(frame.p0, frame.p1);
      this.postHashes[idx] = verifiedLocalHash;
      this.postHashTicks[idx] = t;
      this.currentTick = t + 1;
    }

    if (verifiedLocalHash !== frame.slabHash) {
      this.enterDesynced(t, verifiedLocalHash, frame.slabHash, "Authoritative slab hash mismatch");
      return;
    }
    this.confirmedTick = t;
    this.framesConfirmed += 1;
    this.confirmedLocalHashes.set(t, verifiedLocalHash);
    this.confirmedServerHashes.set(t, frame.slabHash);
    this.snapshots.pruneBefore(t + 1);
    this.callbacks.onConfirmedTick?.(t, verifiedLocalHash, frame.slabHash);
  }

  /** C1 hard boundary: step to exact terminalTick post-state, discard all future predictions. */
  private applyTerminalFrame(frame: TickFrameMessage): void {
    const t = frame.tick;
    const idx = t & SNAPSHOT_RING_MASK;
    if (t < this.currentTick) {
      const prevP0 = this.simP0[idx] ?? NEUTRAL_INPUT;
      const prevP1 = this.simP1[idx] ?? NEUTRAL_INPUT;
      if (!inputsEqual(prevP0, frame.p0) || !inputsEqual(prevP1, frame.p1)) {
        this.rollbacks += 1;
        this.maxRollbackDepth = Math.max(this.maxRollbackDepth, this.currentTick - t);
      }
      if (!this.snapshots.restoreToMemory(t, this.program.memory, 0)) {
        this.enterDesynced(t, 0, frame.slabHash, "Snapshot ring miss at terminal tick");
        return;
      }
    }
    const verifiedLocalHash = this.executeTick(frame.p0, frame.p1);
    if (verifiedLocalHash !== frame.slabHash) {
      this.enterDesynced(t, verifiedLocalHash, frame.slabHash, "Terminal slab hash mismatch");
      return;
    }
    this.currentTick = t + 1;
    this.confirmedTick = t;
    this.framesConfirmed += 1;
    this.confirmedLocalHashes.set(t, verifiedLocalHash);
    this.confirmedServerHashes.set(t, frame.slabHash);
    this.matchDone = true;
    this.matchOutcome = frame.outcome;
    this.clear();
    this.setState("Ended");
    this.callbacks.onConfirmedTick?.(t, verifiedLocalHash, frame.slabHash);
  }

  private replayFrom(startTick: number, authP0: QuantizedInput, authP1: QuantizedInput): number {
    let startHash = 0;
    for (let r = startTick; r < this.currentTick; r++) {
      const rIdx = r & SNAPSHOT_RING_MASK;
      if (r > startTick) this.snapshots.saveFromMemory(r, this.program.memory, 0);
      const localForR =
        this.localInputTicks[rIdx] === r
          ? (this.localInputs[rIdx] ?? NEUTRAL_INPUT)
          : this.shipSlot === 0 ? this.lastConfirmed0 : this.lastConfirmed1;
      const rp0 = r === startTick ? authP0 : this.shipSlot === 0 ? localForR : this.lastConfirmed0;
      const rp1 = r === startTick ? authP1 : this.shipSlot === 1 ? localForR : this.lastConfirmed1;
      this.simP0[rIdx] = rp0;
      this.simP1[rIdx] = rp1;
      if (r === startTick) {
        startHash = this.executeTick(rp0, rp1);
        this.postHashes[rIdx] = startHash;
        this.postHashTicks[rIdx] = r;
      } else {
        this.stepOnly(rp0, rp1);
        this.postHashTicks[rIdx] = -1;
      }
    }
    return startHash;
  }

  private enterDesynced(tick: number, localHash: number, serverHash: number, reason: string): void {
    this.desyncs += 1;
    if (this.firstDesync === null) this.firstDesync = { tick, localHash, serverHash, reason };
    this.setState("Desynced");
  }

  private stepOnly(p0: QuantizedInput, p1: QuantizedInput): void {
    this.program.actions.set_input(0, dequantizeRudder(p0.rudderI16), p0.sailCmd, dequantizeAimYaw(p0.aimYawU16), p0.buttons);
    this.program.actions.set_input(1, dequantizeRudder(p1.rudderI16), p1.sailCmd, dequantizeAimYaw(p1.aimYawU16), p1.buttons);
    this.program.actions.step_tick();
  }

  private executeTick(p0: QuantizedInput, p1: QuantizedInput): number {
    this.stepOnly(p0, p1);
    return this.program.actions.hull_slab_hash() >>> 0;
  }
}
