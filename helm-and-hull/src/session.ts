// Explicit discriminated game session FSM for Helm & Hull (fixes P1-10).
// States: "Loading" | "Ready" | "Playing" | "Ended" | "Failed".
// Queues early mode clicks during Loading, halts sim/input on Ended, stops rAF on Failed,
// and steps via core/host/fixed_step.

import type { FixedStepPerfStats } from "@hull-lang/sdk";
import type { SaveCaptureResult } from "@hull-lang/engine/core/host/capture";
import { createFixedStepAccumulator, type FixedStepAccumulator } from "@hull-lang/engine/core/host/fixed_step";
import type { CaptainPolicy } from "../ai/policy";
import type { StormAudioHandle } from "../host/audio";
import { FeltBadCaptureRecorder } from "../host/capture";
import type { InputHostHandle } from "../host/controls";
import type { BinaryTransport } from "../net/client";
import type { RendererAimState, StormSceneRenderer } from "../render/scene";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";
import { createOfflineSession, type OfflineMode, type OfflineSession } from "./offline";
import { createOnlineSession, type OnlineSession } from "./online";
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
  readonly initialMode?: GameMode; readonly initialOnlineUrl?: string | null; readonly initialSeed?: number;
  readonly hz?: number; readonly maxSubsteps?: number; readonly targetFps?: number;
  readonly ui?: HudUiHandle | null; readonly input?: InputHostHandle | null; readonly audio?: StormAudioHandle | null;
  readonly transportFactory?: (url: string) => BinaryTransport;
  readonly onPhaseChange?: (phase: SessionPhase) => void;
  readonly onRequestOnlineUrl?: (currentUrl: string | null) => string | null;
}

export interface GameSession {
  readonly state: SessionState; readonly phase: SessionPhase; readonly mode: GameMode;
  readonly onlineUrl: string | null; readonly running: boolean; readonly showDebug: boolean;
  markReady(deps: SessionReadyDeps): void; fail(message: string): void;
  start(): void; selectMode(mode: GameMode, explicitOnlineUrl?: string | null): void; playAgain(): void;
  toggleDebug(): void; setNnPolicy(policy: CaptainPolicy | null): void; toggleAi(): void;
  setRenderer(renderer: StormSceneRenderer | null): void;
  onHmrProgramSwapped(nextProg: HullProgram, nextLayout: HullLayout): void;
  onHmrLayoutChanged(nextLayout: HullLayout, nextProg: HullProgram): void;
  captureFeltBad(): Promise<SaveCaptureResult | null>;
  advanceFrame(dtSec: number): number; startLoop(): void; stopLoop(): void;
  getPerfStats(): FixedStepPerfStats; dispose(): void;
}

const PERF_CAP = 120;
const NEUTRAL_AIM: RendererAimState = Object.freeze({ activeSide: 0, aimYaw: 0 });

export function createGameSession(opts: GameSessionOptions = {}): GameSession {
  const targetMs = 1000 / (opts.targetFps ?? 60);
  const accum: FixedStepAccumulator = createFixedStepAccumulator({
    hz: opts.hz ?? 60, maxSubsteps: opts.maxSubsteps ?? 4,
  });
  const ui = opts.ui ?? null, input = opts.input ?? null, audio = opts.audio ?? null;

  let phase: SessionPhase = { state: "Loading" };
  let activeMode: GameMode = opts.initialMode ?? "duel";
  let onlineUrl: string | null = opts.initialOnlineUrl ?? null;
  let queuedAction: "none" | "mode" | "start" = "none";
  let pendingNnPolicy: CaptainPolicy | null = null;
  let showDebug = false, disposed = false, running = false, rafId = 0, lastRafMs = 0;

  let deps: SessionReadyDeps | null = null;
  let renderer: StormSceneRenderer | null = null;
  let recorder: FeltBadCaptureRecorder | null = null;
  let offline: OfflineSession | null = null;
  let online: OnlineSession | null = null;

  const frameHist = new Float32Array(PERF_CAP), scratch = new Float32Array(PERF_CAP);
  let histHead = 0, histCount = 0, totalFrames = 0, droppedFrames = 0;

  const stopLoop = (): void => {
    running = false;
    if (rafId !== 0 && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
  };

  const closeOnline = (): void => {
    if (online !== null) { online.dispose(); online = null; }
    ui?.setOnlineStatus(null);
  };

  const setPhase = (next: SessionPhase): void => {
    phase = next;
    if (next.state === "Failed") {
      stopLoop(); closeOnline(); input?.resetEdges(); accum.reset();
      ui?.setSessionState("Failed", { detail: next.message });
    } else if (next.state === "Ended") {
      input?.resetEdges(); accum.reset();
      ui?.setSessionState("Ended", {
        outcome: next.outcome, ...(next.detail !== undefined ? { detail: next.detail } : {}),
      });
    } else {
      ui?.setSessionState(next.state);
    }
    opts.onPhaseChange?.(next);
  };

  const syncAiBadge = (): void => {
    if (offline !== null) ui?.setAiMode(offline.aiMode, offline.nnLoaded);
    else ui?.setAiMode("scripted", pendingNnPolicy !== null && !pendingNnPolicy.disposed);
  };

  const launchOnline = (url: string): void => {
    const prog = deps?.getProgram() ?? null, layout = deps?.getLayout() ?? null;
    if (prog === null || layout === null) return;
    closeOnline();
    activeMode = "online";
    onlineUrl = url;
    ui?.setMode("online"); input?.resetEdges(); accum.reset();
    online = createOnlineSession({
      url, prog, layout, renderer, recorder,
      ...(opts.initialSeed !== undefined ? { seedHint: opts.initialSeed } : {}),
      ...(opts.transportFactory !== undefined ? { transportFactory: opts.transportFactory } : {}),
      onStatusChange: (status) => ui?.setOnlineStatus(status),
      onEnded: (outcome, detail) => {
        if (!disposed && phase.state !== "Failed") {
          setPhase({ state: "Ended", mode: "online", outcome, ...(detail !== null ? { detail } : {}) });
        }
      },
      onHalted: (reason, detail) => {
        if (!disposed && phase.state !== "Failed" && phase.state !== "Ended") {
          setPhase({ state: "Ended", mode: "online", outcome: "draw", detail: `${reason}: ${detail}` });
        }
      },
    });
    setPhase({ state: "Playing", mode: "online" });
  };

  const launchOffline = (mode: OfflineMode, controlledSlot: 0 | null): void => {
    const prog = deps?.getProgram() ?? null;
    if (prog === null || offline === null) return;
    closeOnline();
    activeMode = mode;
    ui?.setMode(mode); input?.resetEdges(); accum.reset();
    offline.reset(prog, mode, controlledSlot, undefined, renderer);
    setPhase(controlledSlot === null ? { state: "Ready" } : { state: "Playing", mode });
  };

  const launchActivePlay = (): void => {
    if (activeMode === "online" && onlineUrl !== null) launchOnline(onlineUrl);
    else launchOffline(activeMode === "fleet" ? "fleet" : "duel", 0);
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
    syncAiBadge();

    if (activeMode === "online" && onlineUrl !== null && onlineUrl.length > 0) launchOnline(onlineUrl);
    else if (queuedAction !== "none") { queuedAction = "none"; launchOffline(offlineMode, 0); }
    else launchOffline(offlineMode, null);
  };

  const selectMode = (mode: GameMode, explicitOnlineUrl?: string | null): void => {
    if (disposed || phase.state === "Failed") return;
    if (mode === "online") {
      const candidate = explicitOnlineUrl !== undefined
        ? explicitOnlineUrl
        : onlineUrl !== null && onlineUrl.length > 0 ? onlineUrl : (opts.onRequestOnlineUrl?.(onlineUrl) ?? null);
      if (candidate === null || candidate.trim().length === 0) {
        ui?.flashToast("Provide ?ws=ws://... room URL for Online mode");
        return;
      }
      onlineUrl = candidate.trim();
    }
    activeMode = mode; ui?.setMode(mode);
    if (phase.state === "Loading") { queuedAction = "mode"; return; }
    launchActivePlay();
  };

  const advanceFrame = (dtSec: number): number => {
    if (disposed || deps === null || phase.state === "Loading" || phase.state === "Failed") return 0;
    const prog = deps.getProgram();
    if (prog === null) return 0;

    const clampedDt = Number.isFinite(dtSec) && dtSec > 0 ? Math.min(dtSec, 0.1) : 0;
    if (clampedDt > 0) {
      const ms = clampedDt * 1000;
      frameHist[histHead] = ms;
      histHead = (histHead + 1) % PERF_CAP;
      if (histCount < PERF_CAP) histCount += 1;
      totalFrames += 1;
      if (ms > targetMs) droppedFrames += 1;
    }

    const controlledSlot = online !== null ? online.getControlledSlot() : 0;
    if (phase.state === "Ended") {
      deps.renderFrame?.(prog, 1, 0, showDebug, NEUTRAL_AIM, controlledSlot);
      return 0;
    }

    let stepsRan = 0, endedDuringStep = false;
    let aim: RendererAimState = NEUTRAL_AIM;

    if (phase.state === "Playing" && phase.mode === "online" && online !== null) {
      stepsRan = online.advanceFrame(clampedDt * 1000, input, audio, renderer);
      aim = online.aimState;
      endedDuringStep = online.halted;
    } else if (offline !== null) {
      const off = offline;
      stepsRan = accum.step(clampedDt, () => {
        if (endedDuringStep || (phase.state !== "Ready" && phase.state !== "Playing")) return;
        const outcome = off.stepTick(prog, phase.state === "Playing" ? input : null, audio, renderer);
        if (outcome !== null && phase.state === "Playing") {
          endedDuringStep = true;
          setPhase({ state: "Ended", mode: off.mode, outcome });
        }
      });
      aim = off.aimState;
    }

    const renderSlot = online !== null ? online.getControlledSlot() : 0;
    deps.renderFrame?.(prog, endedDuringStep ? 1 : accum.getAlpha(), endedDuringStep ? 0 : clampedDt, showDebug, aim, renderSlot);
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

  ui?.setMode(activeMode); syncAiBadge();

  return {
    get state() { return phase.state; }, get phase() { return phase; }, get mode() { return activeMode; },
    get onlineUrl() { return onlineUrl; }, get running() { return running; }, get showDebug() { return showDebug; },
    markReady, fail, selectMode, advanceFrame, stopLoop, getPerfStats,
    start: () => {
      if (disposed || phase.state === "Failed") return;
      audio?.unlock();
      if (phase.state === "Loading") queuedAction = "start";
      else if (phase.state === "Ready") launchActivePlay();
    },
    playAgain: () => {
      if (disposed || phase.state === "Failed" || phase.state === "Loading") return;
      audio?.unlock(); launchActivePlay();
    },
    toggleDebug: () => { showDebug = !showDebug; },
    setNnPolicy: (policy) => {
      if (disposed) { policy?.dispose(); return; }
      if (offline !== null) offline.setNnPolicy(policy);
      else { pendingNnPolicy?.dispose(); pendingNnPolicy = policy; }
      syncAiBadge();
    },
    toggleAi: () => {
      if (offline === null) return;
      const next = offline.toggleAiPreference();
      syncAiBadge();
      ui?.flashToast(
        next.mode === "nn"
          ? "AI: Neural Captain (Wasm SIMD128)"
          : next.nnLoaded ? "AI: Scripted Broadside" : "AI: Scripted (Wasm NN unavailable)",
      );
    },
    setRenderer: (nextRenderer) => { renderer = nextRenderer; },
    onHmrProgramSwapped: (nextProg, nextLayout) => { online?.rebindProgram(nextProg, nextLayout); },
    onHmrLayoutChanged: (nextLayout, nextProg) => {
      recorder = new FeltBadCaptureRecorder({ layout: nextLayout });
      recorder.reset(nextProg);
      offline?.onLayoutChanged(nextLayout, nextProg, recorder);
      if (online !== null) {
        closeOnline();
        if (phase.state === "Playing" && phase.mode === "online") {
          setPhase({ state: "Ended", mode: "online", outcome: "draw", detail: "HMR layout changed" });
        }
      }
    },
    captureFeltBad: async () => {
      const prog = deps?.getProgram() ?? null, layout = deps?.getLayout() ?? null;
      if (prog === null || layout === null || offline === null) return null;
      const overrides = online !== null
        ? { controlledSlot: online.getControlledSlot(), seed: online.getStats().seed }
        : undefined;
      const res = await offline.captureFeltBad(prog, layout, getPerfStats(), overrides);
      ui?.flashToast(`Pinned ${res.path}`);
      return res;
    },
    startLoop: () => {
      if (running || disposed || phase.state === "Failed" || typeof requestAnimationFrame !== "function") return;
      running = true; lastRafMs = performance.now(); rafId = requestAnimationFrame(onRaf);
    },
    dispose: () => {
      if (disposed) return;
      disposed = true; stopLoop(); closeOnline();
      offline?.dispose(); offline = null;
      pendingNnPolicy?.dispose(); pendingNnPolicy = null;
    },
  };
}
