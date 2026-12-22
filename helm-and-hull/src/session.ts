// Explicit discriminated game session FSM for Helm & Hull (1v1 duel & 4v4 squadron).
// States: "Loading" | "Ready" | "Playing" | "Ended" | "Failed".
// Queues early mode clicks during Loading, keeps the ocean & sinking ships animating
// during Ended before fading in Play Again after a short delay, and stops rAF on Failed.

import type { FixedStepPerfStats } from "@hull-lang/sdk";
import type { SaveCaptureResult } from "@hull-lang/engine/core/host/capture";
import { createFixedStepAccumulator, type FixedStepAccumulator } from "@hull-lang/engine/core/host/fixed_step";
import type { CaptainPolicy } from "../ai/policy";
import type { StormAudioHandle } from "../host/audio";
import { FeltBadCaptureRecorder } from "../host/capture";
import type { InputHostHandle } from "../host/controls";
import type { RendererAimState, StormSceneRenderer } from "../render/scene";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";
import { createOfflineSession, type OfflineMode, type OfflineSession } from "./offline";
import type { HudGameMode, HudMatchOutcome, HudSessionState, HudUiHandle } from "./ui";

export type SessionState = HudSessionState;
export type GameMode = HudGameMode;
export type MatchOutcome = HudMatchOutcome;

export type SessionPhase =
  | { readonly state: "Loading" }
  | { readonly state: "Ready" }
  | { readonly state: "Playing"; readonly mode: GameMode }
  | { readonly state: "Ended"; readonly mode: GameMode; readonly outcome: MatchOutcome; readonly detail?: string }
  | { readonly state: "Failed"; readonly message: string };

export interface SessionReadyDeps {
  readonly getProgram: () => HullProgram | null;
  readonly getLayout: () => HullLayout | null;
  readonly renderer: StormSceneRenderer | null;
  readonly renderFrame?: (
    prog: HullProgram, alpha: number, dtSec: number, showDebug: boolean, aim: RendererAimState, controlledSlot: number,
  ) => void;
}

export interface GameSessionOptions {
  readonly initialMode?: GameMode;
  readonly initialSeed?: number;
  readonly hz?: number;
  readonly maxSubsteps?: number;
  readonly targetFps?: number;
  readonly endOverlayDelaySec?: number;
  readonly ui?: HudUiHandle | null;
  readonly input?: InputHostHandle | null;
  readonly audio?: StormAudioHandle | null;
  readonly onPhaseChange?: (phase: SessionPhase) => void;
}

export interface GameSession {
  readonly state: SessionState;
  readonly phase: SessionPhase;
  readonly mode: GameMode;
  readonly running: boolean;
  readonly showDebug: boolean;
  readonly endOverlayRevealed: boolean;
  markReady(deps: SessionReadyDeps): void;
  fail(message: string): void;
  start(): void;
  selectMode(mode: GameMode): void;
  playAgain(): void;
  toggleDebug(): void;
  setNnPolicy(policy: CaptainPolicy | null): void;
  setRenderer(renderer: StormSceneRenderer | null): void;
  onHmrProgramSwapped(nextProg: HullProgram, nextLayout: HullLayout): void;
  onHmrLayoutChanged(nextLayout: HullLayout, nextProg: HullProgram): void;
  captureFeltBad(): Promise<SaveCaptureResult | null>;
  advanceFrame(dtSec: number): number;
  startLoop(): void;
  stopLoop(): void;
  getPerfStats(): FixedStepPerfStats;
  dispose(): void;
}

const PERF_CAP = 120;
const DEFAULT_END_OVERLAY_DELAY_SEC = 2.2;
const NEUTRAL_AIM: RendererAimState = Object.freeze({ activeSide: 0, aimYaw: 0 });

export function createGameSession(opts: GameSessionOptions = {}): GameSession {
  const targetMs = 1000 / (opts.targetFps ?? 60);
  const endOverlayDelaySec = Math.max(0, opts.endOverlayDelaySec ?? DEFAULT_END_OVERLAY_DELAY_SEC);
  const accum: FixedStepAccumulator = createFixedStepAccumulator({
    hz: opts.hz ?? 60, maxSubsteps: opts.maxSubsteps ?? 4,
  });
  const ui = opts.ui ?? null, input = opts.input ?? null, audio = opts.audio ?? null;

  let phase: SessionPhase = { state: "Loading" };
  let activeMode: GameMode = opts.initialMode ?? "duel";
  let queuedAction: "none" | "mode" | "start" = "none";
  let pendingNnPolicy: CaptainPolicy | null = null;
  let showDebug = false, disposed = false, running = false, rafId = 0, lastRafMs = 0;
  let endedElapsedSec = 0;
  let endOverlayRevealed = false;

  let deps: SessionReadyDeps | null = null;
  let renderer: StormSceneRenderer | null = null;
  let recorder: FeltBadCaptureRecorder | null = null;
  let offline: OfflineSession | null = null;

  const frameHist = new Float32Array(PERF_CAP), scratch = new Float32Array(PERF_CAP);
  let histHead = 0, histCount = 0, totalFrames = 0, droppedFrames = 0;

  const stopLoop = (): void => {
    running = false;
    if (rafId !== 0 && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  const setPhase = (next: SessionPhase): void => {
    phase = next;
    if (next.state === "Failed") {
      stopLoop(); input?.resetEdges(); accum.reset();
      endedElapsedSec = 0; endOverlayRevealed = false;
      ui?.setSessionState("Failed", { detail: next.message });
    } else if (next.state === "Ended") {
      input?.resetEdges();
      endedElapsedSec = 0;
      endOverlayRevealed = endOverlayDelaySec <= 0;
      ui?.setSessionState("Ended", {
        outcome: next.outcome,
        revealOverlay: endOverlayRevealed,
        ...(next.detail !== undefined ? { detail: next.detail } : {}),
      });
    } else {
      endedElapsedSec = 0; endOverlayRevealed = false;
      ui?.setSessionState(next.state);
    }
    opts.onPhaseChange?.(next);
  };

  const launchOffline = (mode: OfflineMode, controlledSlot: 0 | null): void => {
    const prog = deps?.getProgram() ?? null;
    if (prog === null || offline === null) return;
    activeMode = mode;
    ui?.setMode(mode); input?.resetEdges(); accum.reset();
    offline.reset(prog, mode, controlledSlot, undefined, renderer);
    setPhase(controlledSlot === null ? { state: "Ready" } : { state: "Playing", mode });
  };

  const fail = (message: string): void => { if (!disposed) setPhase({ state: "Failed", message }); };

  const markReady = (nextDeps: SessionReadyDeps): void => {
    if (disposed || phase.state !== "Loading") return;
    deps = nextDeps; renderer = nextDeps.renderer;
    const layout = nextDeps.getLayout(), prog = nextDeps.getProgram();
    if (layout === null || prog === null) { fail("Simulation module failed to initialize"); return; }

    const offlineMode: OfflineMode = activeMode === "fleet" ? "fleet" : "duel";
    recorder = new FeltBadCaptureRecorder({ layout });
    recorder.reset(prog);
    offline = createOfflineSession({
      layout, recorder, initialMode: offlineMode,
      ...(opts.initialSeed !== undefined ? { initialSeed: opts.initialSeed } : {}),
    });
    if (pendingNnPolicy !== null) { offline.setNnPolicy(pendingNnPolicy); pendingNnPolicy = null; }

    if (queuedAction !== "none") { queuedAction = "none"; launchOffline(offlineMode, 0); }
    else launchOffline(offlineMode, null);
  };

  const selectMode = (mode: GameMode): void => {
    if (disposed || phase.state === "Failed") return;
    activeMode = mode; ui?.setMode(mode);
    if (phase.state === "Loading") { queuedAction = "mode"; return; }
    launchOffline(mode, 0);
  };

  const advanceFrame = (dtSec: number): number => {
    if (disposed || deps === null || phase.state === "Loading" || phase.state === "Failed") return 0;
    const prog = deps.getProgram();
    if (prog === null || offline === null) return 0;

    const clampedDt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(dtSec, 0.1) : 0;
    if (clampedDt > 0) {
      const ms = clampedDt * 1000;
      frameHist[histHead] = ms;
      histHead = (histHead + 1) % PERF_CAP;
      if (histCount < PERF_CAP) histCount += 1;
      totalFrames += 1;
      if (ms > targetMs) droppedFrames += 1;
    }

    const off = offline;
    if (phase.state === "Ended") {
      // Keep the storm, sinking ships, debris, and VFX progressing smoothly after match end.
      const stepsRan = accum.step(clampedDt, () => {
        off.stepPostMatch(prog, audio, renderer);
      });
      if (!endOverlayRevealed) {
        endedElapsedSec += clampedDt;
        if (endedElapsedSec >= endOverlayDelaySec) {
          endOverlayRevealed = true;
          ui?.setSessionState("Ended", {
            outcome: phase.outcome,
            revealOverlay: true,
            ...(phase.detail !== undefined ? { detail: phase.detail } : {}),
          });
        }
      }
      deps.renderFrame?.(prog, accum.getAlpha(), clampedDt, showDebug, NEUTRAL_AIM, 0);
      return stepsRan;
    }

    let stepsRan = 0;
    stepsRan = accum.step(clampedDt, () => {
      if (phase.state === "Ended") {
        off.stepPostMatch(prog, audio, renderer);
        return;
      }
      if (phase.state !== "Ready" && phase.state !== "Playing") return;
      const outcome = off.stepTick(prog, phase.state === "Playing" ? input : null, audio, renderer);
      if (outcome !== null && phase.state === "Playing") {
        setPhase({ state: "Ended", mode: off.mode, outcome });
      }
    });

    const aim: RendererAimState = phase.state === "Playing" ? off.aimState : NEUTRAL_AIM;
    deps.renderFrame?.(prog, accum.getAlpha(), clampedDt, showDebug, aim, 0);
    return stepsRan;
  };

  const onRaf = (nowMs: number): void => {
    if (!running || disposed || phase.state === "Failed") { rafId = 0; running = false; return; }
    rafId = requestAnimationFrame(onRaf);
    if (typeof document !== "undefined" && document.hidden) { lastRafMs = nowMs; return; }
    const dtSec = lastRafMs > 0 ? (nowMs - lastRafMs) * 0.001 : accum.fixedDt;
    lastRafMs = nowMs;
    advanceFrame(dtSec);
  };

  const getPerfStats = (): FixedStepPerfStats => {
    let p50Ms = 0, p95Ms = 0, p99Ms = 0, maxMs = 0;
    if (histCount > 0) {
      for (let i = 0; i < histCount; i++) scratch[i] = frameHist[i] ?? 0;
      scratch.subarray(0, histCount).sort();
      const q = (p: number): number => scratch[Math.min(histCount - 1, Math.max(0, Math.ceil(histCount * p) - 1))] ?? 0;
      p50Ms = q(0.5); p95Ms = q(0.95); p99Ms = q(0.99); maxMs = scratch[histCount - 1] ?? 0;
    }
    return {
      samples: histCount, totalFrames, p50Ms, p95Ms, p99Ms, maxMs,
      wasmP50Ms: 0, droppedFrames, substepClamps: 0, earlyP50Ms: p50Ms, driftRatio: 1, targetMs,
    };
  };

  ui?.setMode(activeMode);

  return {
    get state() { return phase.state; },
    get phase() { return phase; },
    get mode() { return activeMode; },
    get running() { return running; },
    get showDebug() { return showDebug; },
    get endOverlayRevealed() { return endOverlayRevealed; },
    markReady, fail, selectMode, advanceFrame, stopLoop, getPerfStats,
    start: () => {
      if (disposed || phase.state === "Failed") return;
      audio?.unlock();
      if (phase.state === "Loading") queuedAction = "start";
      else if (phase.state === "Ready") launchOffline(activeMode, 0);
    },
    playAgain: () => {
      if (disposed || phase.state === "Failed" || phase.state === "Loading") return;
      audio?.unlock(); launchOffline(activeMode, 0);
    },
    toggleDebug: () => { showDebug = !showDebug; },
    setNnPolicy: (policy) => {
      if (disposed) { policy?.dispose(); return; }
      if (offline !== null) offline.setNnPolicy(policy);
      else { pendingNnPolicy?.dispose(); pendingNnPolicy = policy; }
    },
    setRenderer: (nextRenderer) => { renderer = nextRenderer; },
    onHmrProgramSwapped: () => {},
    onHmrLayoutChanged: (nextLayout, nextProg) => {
      recorder = new FeltBadCaptureRecorder({ layout: nextLayout });
      recorder.reset(nextProg);
      offline?.onLayoutChanged(nextLayout, nextProg, recorder);
    },
    captureFeltBad: async () => {
      const prog = deps?.getProgram() ?? null, layout = deps?.getLayout() ?? null;
      if (prog === null || layout === null || offline === null) return null;
      const res = await offline.captureFeltBad(prog, layout, getPerfStats());
      ui?.flashToast(`Pinned ${res.path}`);
      return res;
    },
    startLoop: () => {
      if (running || disposed || phase.state === "Failed" || typeof requestAnimationFrame !== "function") return;
      running = true; lastRafMs = performance.now(); rafId = requestAnimationFrame(onRaf);
    },
    dispose: () => {
      if (disposed) return;
      disposed = true; stopLoop();
      offline?.dispose(); offline = null;
      pendingNnPolicy?.dispose(); pendingNnPolicy = null;
    },
  };
}
