// Save/load, respawn reset, and Wave 4 CaptureEnvelope v2 bit-exactness checks for playtest.

import { SlabRuntime } from "@hull-lang/engine/core/host/runtime";
import { diffSlabs } from "@hull-lang/engine/core/host/slab_diff";
import {
  buildFeltBadEnvelope,
  FeltBadCaptureRecorder,
} from "../host/capture.ts";
import { BOTS, type BotInput } from "./bots.ts";
import { compareSemantic, extractSemanticSummary, replayCaptureEnvelope } from "./replay.ts";
import { formatSlabHash, resetMatch, type HelmHullModule, type SimHullProgram } from "./sim-loader.ts";

export interface ParityAuditResult {
  readonly saveLoadBitExact: boolean;
  readonly respawnResetBitExact: boolean;
  readonly captureEnvelopeV2Verified: boolean;
  readonly ticksUsed: number;
}

export function runPlaytestParityAudit(
  mod: HelmHullModule,
  rt: SlabRuntime<SimHullProgram>,
): ParityAuditResult {
  const layout = mod.HULL_LAYOUT;
  let ticksUsed = 0;

  // 1. Wave 4 CaptureEnvelope v2 recording & exact `endSlabHash` replay round-trip
  resetMatch(rt.program, 42, 2);
  const recorder = new FeltBadCaptureRecorder({ layout, checkpointTicks: 40, maxSlotsPerTick: 2 });
  recorder.reset(rt.program);
  for (let t = 0; t < 80; t++) {
    const i0 = BOTS.AggroBroadside(rt.program, 0, t);
    const i1 = BOTS.KiteSniper(rt.program, 1, t);
    rt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
    rt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
    recorder.recordCommand(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
    recorder.recordCommand(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
    rt.program.actions.step_tick();
    recorder.commitStep(rt.program);
    ticksUsed += 1;
  }
  const captureEnvelope = buildFeltBadEnvelope({ prog: rt.program, layout, seed: 42, recorder });
  const captureReplay = replayCaptureEnvelope(mod, captureEnvelope);

  // 2. Save/load snapshot bit-exact continuation
  const snapMid = rt.snapshot();
  const contInputs: [BotInput, BotInput][] = [];
  for (let t = 0; t < 40; t++) {
    const i0 = BOTS.AggroBroadside(rt.program, 0, 80 + t);
    const i1 = BOTS.KiteSniper(rt.program, 1, 80 + t);
    contInputs.push([i0, i1]);
    rt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
    rt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
    rt.program.actions.step_tick();
    ticksUsed += 1;
  }
  const afterRun1Snap = rt.snapshot();
  const afterRun1Hash = formatSlabHash(rt.program.actions.hull_slab_hash());
  rt.restore(snapMid);
  for (let t = 0; t < 40; t++) {
    const pair = contInputs[t];
    if (!pair) continue;
    rt.program.actions.set_input(0, Math.fround(pair[0].rudder), pair[0].sail_cmd, Math.fround(pair[0].aim_yaw), pair[0].buttons);
    rt.program.actions.set_input(1, Math.fround(pair[1].rudder), pair[1].sail_cmd, Math.fround(pair[1].aim_yaw), pair[1].buttons);
    rt.program.actions.step_tick();
    ticksUsed += 1;
  }
  const afterRun2Snap = rt.snapshot();
  const afterRun2Hash = formatSlabHash(rt.program.actions.hull_slab_hash());
  const saveLoadBitExact =
    afterRun1Hash === afterRun2Hash &&
    diffSlabs(afterRun1Snap, afterRun2Snap, layout, { maxDiffs: 1 }).length === 0;

  // 3. Respawn / reset_match_ex zero-leak parity against brand-new instance
  const freshRt = new SlabRuntime<SimHullProgram>(mod);
  let respawnResetBitExact = false;
  try {
    resetMatch(freshRt.program, 42, 2);
    resetMatch(rt.program, 42, 2);
    for (let t = 0; t < 30; t++) {
      const i0 = BOTS.AggroBroadside(freshRt.program, 0, t);
      const i1 = BOTS.KiteSniper(freshRt.program, 1, t);
      freshRt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
      freshRt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
      freshRt.program.actions.step_tick();
      rt.program.actions.set_input(0, Math.fround(i0.rudder), i0.sail_cmd, Math.fround(i0.aim_yaw), i0.buttons);
      rt.program.actions.set_input(1, Math.fround(i1.rudder), i1.sail_cmd, Math.fround(i1.aim_yaw), i1.buttons);
      rt.program.actions.step_tick();
      ticksUsed += 1;
    }
    const sem = compareSemantic(extractSemanticSummary(freshRt), extractSemanticSummary(rt), { floatTolerance: 0 });
    respawnResetBitExact =
      (freshRt.program.actions.state_hash() >>> 0) === (rt.program.actions.state_hash() >>> 0) && sem.match;
  } finally {
    freshRt.dispose();
  }

  return {
    saveLoadBitExact,
    respawnResetBitExact,
    captureEnvelopeV2Verified: captureReplay.verified,
    ticksUsed,
  };
}
