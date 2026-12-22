// Multi-oracle 5-tick latency rollback parity verifier across full linear memory.

import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { diffSlabs, type SlabCellDiff } from "@hull-lang/engine/core/host/slab_diff";
import {
  extractSemanticSummary,
  normalizeInput,
  validateTape,
  type InputTape,
  type NormalizedShipInput,
  type SemanticSummary,
} from "./replay.ts";
import {
  formatSlabHash,
  resetMatch,
  type HelmHullModule,
  type SimHullProgram,
} from "./sim-loader.ts";

export interface RollbackOptions {
  readonly recordTickSnapshots?: boolean;
  readonly injectRollbackFault?: (
    tickIdx: number,
    rt: SlabRuntime<SimHullProgram>,
    isResim: boolean,
  ) => void;
}

export interface RollbackResult {
  readonly bitExact: boolean;
  readonly refHash: number;
  readonly rbHash: number;
  readonly refSlabHash: string;
  readonly rbSlabHash: string;
  readonly rollbacks: number;
  readonly byteDiffCount: number;
  readonly slabDiffs: readonly SlabCellDiff[];
  readonly firstDivergentTick: number | null;
  readonly firstDivergentDiffs: readonly SlabCellDiff[];
  readonly refSummary: SemanticSummary;
  readonly rbSummary: SemanticSummary;
}

function sameInput(a: NormalizedShipInput, b: NormalizedShipInput): boolean {
  return (
    a.rudder === b.rudder &&
    a.sail_cmd === b.sail_cmd &&
    a.aim_yaw === b.aim_yaw &&
    a.buttons === b.buttons
  );
}

function countByteDiffs(a: Uint8Array, b: Uint8Array): number {
  const len = Math.min(a.byteLength, b.byteLength);
  let count = Math.abs(a.byteLength - b.byteLength);
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) count += 1;
  }
  return count;
}

/**
 * Compares zero-latency replay vs simulated `latencyTicks` remote-input rollback replay
 * for 100% bit-exactness across full linear memory and both `state_hash()` & `hull_slab_hash()`.
 */
export function runWithRollback(
  mod: HelmHullModule,
  tape: InputTape,
  latencyTicks = 5,
  opts: RollbackOptions = {},
): RollbackResult {
  validateTape(tape);
  const TICKS = tape.ticks.length;
  const DELAY = Math.max(1, latencyTicks | 0);
  const shipCount = tape.shipCount;
  const injectFault = opts.injectRollbackFault ?? null;
  const trackPerTick = opts.recordTickSnapshots ?? Boolean(injectFault);

  const refRt = new SlabRuntime<SimHullProgram>(mod);
  const rbRt = new SlabRuntime<SimHullProgram>(mod);

  try {
    resetMatch(refRt.program, tape.seed, shipCount);
    const refTickSnaps = trackPerTick ? new Map<number, Uint8Array>() : null;
    for (let t = 0; t < TICKS; t++) {
      const frame = tape.ticks[t] ?? [];
      for (let s = 0; s < shipCount; s++) {
        const inp = normalizeInput(frame[s]);
        refRt.program.actions.set_input(s, inp.rudder, inp.sail_cmd, inp.aim_yaw, inp.buttons);
      }
      refRt.program.actions.step_tick();
      if (refTickSnaps) refTickSnaps.set(t + 1, refRt.snapshot());
    }
    const refHash = refRt.program.actions.state_hash() >>> 0;
    const refSlabHash = formatSlabHash(refRt.program.actions.hull_slab_hash());
    const refSnap = refRt.snapshot();
    const refSummary = extractSemanticSummary(refRt);

    resetMatch(rbRt.program, tape.seed, shipCount);
    const snapshots = new Map<number, Uint8Array>();
    const predictedRemote = new Map<number, NormalizedShipInput[]>();
    const lastConfirmedRemote: NormalizedShipInput[] = Array.from({ length: shipCount }, () => ({
      rudder: 0,
      sail_cmd: 0,
      aim_yaw: 0,
      buttons: 0,
    }));
    const rbTickSnaps = trackPerTick ? new Map<number, Uint8Array>() : null;
    let rollbacks = 0;

    const applyFrameAndStep = (
      tickIdx: number,
      remoteInputs: readonly NormalizedShipInput[],
      isResim: boolean,
    ): void => {
      const frame = tape.ticks[tickIdx] ?? [];
      const local0 = normalizeInput(frame[0]);
      rbRt.program.actions.set_input(0, local0.rudder, local0.sail_cmd, local0.aim_yaw, local0.buttons);
      for (let s = 1; s < shipCount; s++) {
        const rem = remoteInputs[s] ?? normalizeInput();
        rbRt.program.actions.set_input(s, rem.rudder, rem.sail_cmd, rem.aim_yaw, rem.buttons);
      }
      injectFault?.(tickIdx, rbRt, isResim);
      rbRt.program.actions.step_tick();
      if (rbTickSnaps) rbTickSnaps.set(tickIdx + 1, rbRt.snapshot());
    };

    for (let t = 0; t < TICKS; t++) {
      snapshots.set(t, rbRt.snapshot());
      snapshots.delete(t - DELAY - 2);
      const predFrame = lastConfirmedRemote.map((x) => ({ ...x }));
      predictedRemote.set(t, predFrame);
      applyFrameAndStep(t, predFrame, false);

      const k = t - DELAY;
      if (k >= 0) {
        const truthFrame = (tape.ticks[k] ?? []).map(normalizeInput);
        const prevPred = predictedRemote.get(k) ?? [];
        let mismatch = false;
        for (let s = 1; s < shipCount; s++) {
          const truth = truthFrame[s] ?? normalizeInput();
          const pred = prevPred[s] ?? normalizeInput();
          lastConfirmedRemote[s] = truth;
          if (!sameInput(pred, truth)) mismatch = true;
        }
        if (mismatch) {
          rollbacks += 1;
          const snapK = snapshots.get(k);
          if (!snapK) throw new Error(`Missing rollback snapshot at tick ${k}`);
          rbRt.restore(snapK);
          for (let r = k; r <= t; r++) {
            snapshots.set(r, rbRt.snapshot());
            const rRemote = r === k ? truthFrame : lastConfirmedRemote.map((x) => ({ ...x }));
            predictedRemote.set(r, rRemote);
            applyFrameAndStep(r, rRemote, true);
          }
        }
      }
    }

    if (TICKS > 0) {
      const tailStart = Math.max(0, TICKS - DELAY);
      const tailSnap = snapshots.get(tailStart);
      if (tailSnap) {
        rbRt.restore(tailSnap);
        for (let r = tailStart; r < TICKS; r++) {
          applyFrameAndStep(r, (tape.ticks[r] ?? []).map(normalizeInput), true);
        }
      }
    }

    const rbHash = rbRt.program.actions.state_hash() >>> 0;
    const rbSlabHash = formatSlabHash(rbRt.program.actions.hull_slab_hash());
    const rbSnap = rbRt.snapshot();
    const rbSummary = extractSemanticSummary(rbRt);
    const byteDiffCount = countByteDiffs(refSnap, rbSnap);
    const slabDiffs = byteDiffCount === 0 ? [] : diffSlabs(refSnap, rbSnap, mod.HULL_LAYOUT, { maxDiffs: 64 });

    let firstDivergentTick: number | null = null;
    let firstDivergentDiffs: readonly SlabCellDiff[] = [];
    if (byteDiffCount > 0 && refTickSnaps && rbTickSnaps) {
      for (let t = 1; t <= TICKS; t++) {
        const a = refTickSnaps.get(t);
        const b = rbTickSnaps.get(t);
        if (a && b && countByteDiffs(a, b) > 0) {
          firstDivergentTick = t;
          firstDivergentDiffs = diffSlabs(a, b, mod.HULL_LAYOUT, { maxDiffs: 32 });
          break;
        }
      }
    }

    return {
      bitExact: refHash === rbHash && refSlabHash === rbSlabHash && byteDiffCount === 0,
      refHash,
      rbHash,
      refSlabHash,
      rbSlabHash,
      rollbacks,
      byteDiffCount,
      slabDiffs,
      firstDivergentTick,
      firstDivergentDiffs,
      refSummary,
      rbSummary,
    };
  } finally {
    refRt.dispose();
    rbRt.dispose();
  }
}
