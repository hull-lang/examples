// Offline single-player / 1v1 duel / 16v16 fleet session runner for Helm & Hull.
// Enforces explicit controlledSlot (0 for player, null for attract), honest NN vs Scripted
// policy reporting, and replayable FeltBadCaptureRecorder snapshots.

import type { FixedStepPerfStats } from "@hull-lang/sdk";
import type { SaveCaptureResult } from "@hull-lang/engine/core/host/capture";
import {
  createScriptedPolicy,
  stepAllAiSlots,
  type CaptainPolicy,
  type CaptainPolicyMode,
} from "../ai/policy";
import type { StormAudioHandle } from "../host/audio";
import {
  buildFeltBadEnvelope,
  FeltBadCaptureRecorder,
  saveFeltBadEnvelope,
} from "../host/capture";
import type { InputHostHandle } from "../host/controls";
import type { RendererAimState, StormSceneRenderer } from "../render/scene";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";

export type OfflineMode = "duel" | "fleet";
export type OfflineOutcome = "victory" | "defeat" | "draw";

export interface OfflineSessionOptions {
  readonly layout: HullLayout;
  readonly recorder?: FeltBadCaptureRecorder;
  readonly initialSeed?: number;
  readonly initialMode?: OfflineMode;
}

export interface OfflineCaptureOverrides {
  readonly controlledSlot?: number;
  readonly seed?: number;
}

export interface OfflineSession {
  readonly mode: OfflineMode;
  readonly seed: number;
  readonly controlledSlot: 0 | null;
  readonly aiMode: CaptainPolicyMode;
  readonly nnLoaded: boolean;
  readonly aimState: RendererAimState;
  setNnPolicy(policy: CaptainPolicy | null): void;
  toggleAiPreference(): { readonly mode: CaptainPolicyMode; readonly nnLoaded: boolean };
  reset(
    prog: HullProgram,
    mode: OfflineMode,
    controlledSlot: 0 | null,
    seed?: number,
    renderer?: StormSceneRenderer | null,
  ): void;
  onLayoutChanged(nextLayout: HullLayout, prog: HullProgram, nextRecorder?: FeltBadCaptureRecorder): void;
  stepTick(
    prog: HullProgram,
    input: InputHostHandle | null,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): OfflineOutcome | null;
  /** Keeps the ocean, sinking ships, debris, and VFX advancing smoothly after match end. */
  stepPostMatch(
    prog: HullProgram,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): void;
  captureFeltBad(
    prog: HullProgram,
    layout: HullLayout,
    perf: FixedStepPerfStats | null,
    overrides?: OfflineCaptureOverrides,
  ): Promise<SaveCaptureResult>;
  dispose(): void;
}

function nextLcgSeed(prev: number): number {
  return ((prev * 1664525 + 1013904223) >>> 0) || 1;
}

export function createOfflineSession(opts: OfflineSessionOptions): OfflineSession {
  const scriptedPolicy = createScriptedPolicy();
  let nnPolicy: CaptainPolicy | null = null;
  let preferNn = true;
  let mode: OfflineMode = opts.initialMode ?? "duel";
  let seed = (opts.initialSeed ?? 42) >>> 0 || 1;
  let controlledSlot: 0 | null = null;
  let recorder = opts.recorder ?? new FeltBadCaptureRecorder({ layout: opts.layout });
  let disposed = false;

  const aimState: { activeSide: -1 | 0 | 1; aimYaw: number } = { activeSide: 0, aimYaw: 0 };
  const hasLiveNn = (): boolean => nnPolicy !== null && !nnPolicy.disposed;
  const activePolicy = (): CaptainPolicy =>
    preferNn && hasLiveNn() && nnPolicy !== null ? nnPolicy : scriptedPolicy;

  const recordAi = {
    onCommand: (slot: number, cmd: { rudder: number; sailCmd: number; aimYaw: number; buttons: number }) => {
      recorder.recordCommand(slot, cmd.rudder, cmd.sailCmd, cmd.aimYaw, cmd.buttons);
    },
  };

  const reset = (
    prog: HullProgram,
    nextMode: OfflineMode,
    nextControlledSlot: 0 | null,
    explicitSeed?: number,
    renderer?: StormSceneRenderer | null,
  ): void => {
    mode = nextMode;
    controlledSlot = nextControlledSlot;
    seed = explicitSeed !== undefined ? ((explicitSeed >>> 0) || 1) : nextLcgSeed(seed);
    prog.actions.hull_reset_authoritative();
    prog.actions.reset_match_ex(seed, mode === "fleet" ? 8 : 2);
    recorder.reset(prog);
    renderer?.resetVfx();
    aimState.activeSide = 0;
    aimState.aimYaw = 0;
  };

  const stepTick = (
    prog: HullProgram,
    input: InputHostHandle | null,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): OfflineOutcome | null => {
    const policy = activePolicy();

    if (controlledSlot === null) {
      if ((prog.tables.Episode.done[0] ?? 0) !== 0) reset(prog, mode, null, undefined, renderer);
      stepAllAiSlots(prog, null, policy, recordAi);
      prog.actions.step_tick();
      recorder.commitStep(prog);
      renderer?.ingestVfx(prog);
      return null;
    }

    if (input !== null) {
      const s = input.sampleForTick(prog, controlledSlot);
      aimState.activeSide = s.activeAimSide;
      aimState.aimYaw = s.aimYaw;
      prog.actions.set_input(controlledSlot, s.rudder, s.sailCmd, s.aimYaw, s.buttons);
      recorder.recordCommand(controlledSlot, s.rudder, s.sailCmd, s.aimYaw, s.buttons);
    }

    stepAllAiSlots(prog, controlledSlot, policy, recordAi);
    prog.actions.step_tick();
    recorder.commitStep(prog);
    renderer?.ingestVfx(prog);
    audio?.drain(prog);

    if ((prog.tables.Episode.done[0] ?? 0) !== 0) {
      const outcome = prog.tables.Episode.outcome[0] ?? 3;
      return outcome === 1 ? "victory" : outcome === 2 ? "defeat" : "draw";
    }
    return null;
  };

  const stepPostMatch = (
    prog: HullProgram,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): void => {
    const slot = controlledSlot ?? 0;
    prog.actions.set_input(slot, 0, 0, 0, 0);
    stepAllAiSlots(prog, slot, activePolicy());
    prog.actions.step_tick();
    renderer?.ingestVfx(prog);
    audio?.drain(prog);
  };

  return {
    get mode() { return mode; },
    get seed() { return seed; },
    get controlledSlot() { return controlledSlot; },
    get aiMode() { return activePolicy().mode; },
    get nnLoaded() { return hasLiveNn(); },
    aimState,
    setNnPolicy: (policy) => {
      if (disposed) { policy?.dispose(); return; }
      if (nnPolicy !== null && nnPolicy !== policy) nnPolicy.dispose();
      nnPolicy = policy;
    },
    toggleAiPreference: () => {
      if (!hasLiveNn()) {
        preferNn = false;
        return { mode: "scripted", nnLoaded: false };
      }
      preferNn = !preferNn;
      return { mode: activePolicy().mode, nnLoaded: true };
    },
    reset,
    onLayoutChanged: (nextLayout, prog, nextRecorder) => {
      recorder = nextRecorder ?? new FeltBadCaptureRecorder({ layout: nextLayout });
      recorder.reset(prog);
    },
    stepTick,
    stepPostMatch,
    captureFeltBad: (prog, layout, perf, overrides) =>
      saveFeltBadEnvelope(
        buildFeltBadEnvelope({
          prog,
          layout,
          seed: overrides?.seed ?? seed,
          recorder,
          controlledSlot: overrides?.controlledSlot ?? controlledSlot ?? 0,
          perf,
        }),
      ),
    dispose: () => {
      if (disposed) return;
      disposed = true;
      nnPolicy?.dispose();
      nnPolicy = null;
      scriptedPolicy.dispose();
    },
  };
}
