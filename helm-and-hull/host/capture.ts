// Replayable "That Felt Bad" Capture Recorder built on core/host/capture & slab_codec.
// Maintains a rolling ping-pong start-of-interval slab snapshot + exact command tape so
// every CaptureEnvelope deterministically replays to the exact end `hull_slab_hash()`.

import type { FixedStepPerfStats } from "@hull-lang/sdk";
import {
  encodeBytesBase64,
  RollingCommandTape,
  saveCapture,
  type CaptureCommand,
  type CaptureEnvelope,
  type SaveCaptureOptions,
  type SaveCaptureResult,
} from "@hull-lang/engine/core/host/capture";
import { snapshotSlab, type RichHullLayout } from "@hull-lang/engine/core/host/slab_codec";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";

export const DEFAULT_TAPE_WINDOW_TICKS = 360;
const MAX_SHIPS = 32;

function toSlabLayoutRef(layout: HullLayout): RichHullLayout {
  return {
    layoutHash: layout.layoutHash,
    buildHash: layout.buildHash,
    totalBytes: layout.totalBytes,
    minPages: layout.minPages,
    tables: {},
  };
}

export function formatSlabHash(hashU32: number): string {
  return (hashU32 >>> 0).toString(16).padStart(8, "0");
}

export interface FeltBadCaptureRecorderOptions {
  readonly layout: HullLayout;
  /** Target checkpoint interval in ticks; rolling window holds `checkpointTicks..2*checkpointTicks`. */
  readonly checkpointTicks?: number;
  readonly maxSlotsPerTick?: number;
}

/**
 * Ping-pong rolling interval recorder:
 * - Call `reset(prog)` right after `reset_match` / `reset_match_ex`.
 * - Before each `prog.actions.step_tick()`, record every `set_input` via `recordCommand(...)`.
 * - Right after `prog.actions.step_tick()`, call `commitStep(prog)`.
 */
export class FeltBadCaptureRecorder {
  private readonly slabLayout: RichHullLayout;
  private readonly checkpointTicks: number;
  private prevSlab: Uint8Array;
  private currSlab: Uint8Array;
  private prevTape: RollingCommandTape;
  private currTape: RollingCommandTape;
  private prevStartStep = 0;
  private currStartStep = 0;
  private stepCursor = 0;
  private stepsInCurr = 0;
  private hasPrev = false;
  private initialized = false;

  constructor(opts: FeltBadCaptureRecorderOptions) {
    this.slabLayout = toSlabLayoutRef(opts.layout);
    const halfWindow = opts.checkpointTicks ?? Math.max(1, Math.floor(DEFAULT_TAPE_WINDOW_TICKS / 2));
    if (!Number.isInteger(halfWindow) || halfWindow < 1) {
      throw new RangeError(`checkpointTicks must be integer >= 1 (got ${halfWindow})`);
    }
    this.checkpointTicks = halfWindow;
    const tapeCap = halfWindow * Math.max(1, opts.maxSlotsPerTick ?? MAX_SHIPS);
    this.prevSlab = new Uint8Array(opts.layout.totalBytes);
    this.currSlab = new Uint8Array(opts.layout.totalBytes);
    this.prevTape = new RollingCommandTape(tapeCap);
    this.currTape = new RollingCommandTape(tapeCap);
  }

  get currentStep(): number {
    return this.stepCursor;
  }

  reset(prog: HullProgram): void {
    const baseTick = (prog.tables.Clock.tick[0] ?? 0) >>> 0;
    snapshotSlab(prog.memory, this.slabLayout, this.currSlab);
    this.prevTape.clear();
    this.currTape.clear();
    this.prevStartStep = baseTick;
    this.currStartStep = baseTick;
    this.stepCursor = baseTick;
    this.stepsInCurr = 0;
    this.hasPrev = false;
    this.initialized = true;
  }

  recordCommand(slot: number, rudder: number, sailCmd: number, aimYaw: number, buttons: number): void {
    if (!this.initialized) {
      throw new Error("FeltBadCaptureRecorder.reset(prog) must be called before recordCommand()");
    }
    this.currTape.record(this.stepCursor, slot, rudder, sailCmd, aimYaw, buttons);
  }

  commitStep(prog: HullProgram): void {
    if (!this.initialized) {
      this.reset(prog);
      return;
    }
    this.stepCursor += 1;
    this.stepsInCurr += 1;
    if (this.stepsInCurr >= this.checkpointTicks) {
      const oldPrevSlab = this.prevSlab;
      const oldPrevTape = this.prevTape;
      this.prevSlab = this.currSlab;
      this.prevTape = this.currTape;
      this.prevStartStep = this.currStartStep;
      this.hasPrev = true;
      this.currSlab = oldPrevSlab;
      this.currTape = oldPrevTape;
      this.currTape.clear();
      snapshotSlab(prog.memory, this.slabLayout, this.currSlab);
      this.currStartStep = this.stepCursor;
      this.stepsInCurr = 0;
    }
  }

  snapshotInterval(): {
    readonly startTick: number;
    readonly endTick: number;
    readonly startSlab: Uint8Array;
    readonly commands: CaptureCommand[];
  } {
    if (!this.initialized) {
      throw new Error("FeltBadCaptureRecorder.reset(prog) must be called before building a capture");
    }
    if (!this.hasPrev) {
      return { startTick: this.currStartStep, endTick: this.stepCursor, startSlab: this.currSlab, commands: this.currTape.snapshot() };
    }
    const commands = this.prevTape.snapshot();
    const tail = this.currTape.snapshot();
    for (let i = 0; i < tail.length; i++) {
      const entry = tail[i];
      if (entry !== undefined) commands.push(entry);
    }
    return { startTick: this.prevStartStep, endTick: this.stepCursor, startSlab: this.prevSlab, commands };
  }
}

export interface BuildFeltBadEnvelopeOptions {
  readonly prog: HullProgram;
  readonly layout: HullLayout;
  readonly seed: number;
  readonly recorder: FeltBadCaptureRecorder;
  readonly controlledSlot?: number;
  readonly perf?: FixedStepPerfStats | null;
  readonly note?: string;
}

export function buildFeltBadEnvelope(opts: BuildFeltBadEnvelopeOptions): CaptureEnvelope {
  const { prog, layout, seed, recorder } = opts;
  const { Clock, Match, Ships } = prog.tables;
  const simTick = (Clock.tick[0] ?? 0) >>> 0;
  const shipCount = Math.max(2, Match.ship_count[0] ?? 2);
  const slot = (opts.controlledSlot ?? (Ships.len > 0 ? (Ships.order[0] ?? 0) : 0)) & 31;

  const pSpeed = Math.hypot(Ships.vx[slot] ?? 0, Ships.vz[slot] ?? 0);
  const pTeam = Ships.team[slot] ?? 0;
  let nearestEnemyDist = Infinity;
  const n = Math.min(Ships.len, MAX_SHIPS);
  for (let i = 0; i < n; i++) {
    const s = (Ships.order[i] ?? 0) & 31;
    if (s === slot || (Ships.team[s] ?? 0) === pTeam || (Ships.status[s] ?? 2) !== 0) continue;
    const d = Math.hypot((Ships.x[s] ?? 0) - (Ships.x[slot] ?? 0), (Ships.z[s] ?? 0) - (Ships.z[slot] ?? 0));
    if (d < nearestEnemyDist) nearestEnemyDist = d;
  }

  const interval = recorder.snapshotInterval();
  const perf = opts.perf ?? null;

  return {
    version: 2,
    timestamp: new Date().toISOString(),
    startTick: interval.startTick,
    endTick: interval.endTick,
    seed: seed >>> 0,
    layoutHash: layout.layoutHash,
    buildHash: layout.buildHash,
    startSlabBase64: encodeBytesBase64(interval.startSlab),
    endSlabHash: formatSlabHash(prog.actions.hull_slab_hash()),
    commands: interval.commands,
    summary: {
      simTick,
      shipCount,
      controlledSlot: slot,
      playerSpeed: Math.round(pSpeed * 100) / 100,
      playerHeelRad: Math.round((Ships.heel[slot] ?? 0) * 1000) / 1000,
      playerHp: Math.round((Ships.hp[slot] ?? 0) * 10) / 10,
      playerMaxHp: Math.round((Ships.max_hp[slot] ?? 0) * 10) / 10,
      playerBreached: (Ships.breached_count[slot] ?? 0) >>> 0,
      nearestEnemyDist: Number.isFinite(nearestEnemyDist) ? Math.round(nearestEnemyDist * 10) / 10 : -1,
      waveSlamCount: (Match.wave_slam_count[0] ?? 0) >>> 0,
      broadsideHits: (Match.broadside_hits[0] ?? 0) >>> 0,
      totalShots: (Match.total_shots[0] ?? 0) >>> 0,
      perfP50Ms: perf !== null ? Math.round(perf.p50Ms * 100) / 100 : null,
      perfP95Ms: perf !== null ? Math.round(perf.p95Ms * 100) / 100 : null,
      perfDroppedFrames: perf !== null ? perf.droppedFrames : null,
    },
    note: opts.note ?? "Captured via Felt Bad hotkey",
  };
}

export function saveFeltBadEnvelope(
  envelope: CaptureEnvelope,
  opts: SaveCaptureOptions = {},
): Promise<SaveCaptureResult> {
  return saveCapture(envelope, {
    prefix: opts.prefix ?? "felt-bad",
    endpoint: opts.endpoint ?? "/__felt_bad",
  });
}
