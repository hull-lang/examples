// Online rollback session adapter wiring RollbackClient + WebSocket BinaryTransport
// into the live Helm & Hull host (fixes P1-6). Respects server-assigned shipSlot (0 or 1),
// reports live sync/RTT/desync state, halts cleanly on Desynced/Ended/Closed, and disposes
// the transport on exit.

import type { StormAudioHandle } from "../host/audio";
import type { FeltBadCaptureRecorder } from "../host/capture";
import type { InputHostHandle } from "../host/controls";
import {
  RollbackClient,
  createWebSocketTransport,
  type BinaryTransport,
  type RollbackClientStats,
  type SyncState,
} from "../net/client";
import type { RawInput } from "../net/protocol";
import type { RendererAimState, StormSceneRenderer } from "../render/scene";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";
import type { HudMatchOutcome, HudOnlineStatus } from "./ui";

const PING_INTERVAL_MS = 1000;

export interface OnlineSessionOptions {
  readonly url: string;
  readonly prog: HullProgram;
  readonly layout: HullLayout;
  readonly renderer: StormSceneRenderer | null;
  readonly recorder?: FeltBadCaptureRecorder | null;
  readonly seedHint?: number;
  readonly transportFactory?: (url: string) => BinaryTransport;
  readonly onStatusChange?: (status: HudOnlineStatus) => void;
  readonly onEnded?: (outcome: HudMatchOutcome, detail: string | null) => void;
  readonly onHalted?: (reason: "Desynced" | "Closed", detail: string) => void;
}

export interface OnlineSession {
  readonly url: string;
  readonly controlledSlot: number;
  readonly syncState: SyncState;
  readonly halted: boolean;
  readonly aimState: RendererAimState;
  getControlledSlot(): number;
  rebindProgram(nextProg: HullProgram, nextLayout: HullLayout): void;
  advanceFrame(
    dtMs: number,
    input: InputHostHandle | null,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): number;
  getStatus(): HudOnlineStatus;
  getStats(): RollbackClientStats;
  dispose(): void;
}

function outcomeForSlot(rawOutcome: number, controlledSlot: number): HudMatchOutcome {
  if (rawOutcome === 3 || rawOutcome === 0) return "draw";
  if (controlledSlot === 1) {
    return rawOutcome === 2 ? "victory" : "defeat";
  }
  return rawOutcome === 1 ? "victory" : "defeat";
}

function isHaltedSyncState(state: SyncState): boolean {
  return state === "Desynced" || state === "Ended" || state === "Closed";
}

export function createOnlineSession(opts: OnlineSessionOptions): OnlineSession {
  const transport = (opts.transportFactory ?? createWebSocketTransport)(opts.url);
  const recorder = opts.recorder ?? null;
  const aimState: { activeSide: -1 | 0 | 1; aimYaw: number } = {
    activeSide: 0,
    aimYaw: 0,
  };

  let prog = opts.prog;
  let controlledSlot = 0;
  let pingAccumMs = 0;
  let lastDetail: string | null = null;
  let endedNotified = false;
  let haltedNotified = false;
  let disposed = false;

  recorder?.reset(prog);

  const buildStatus = (stats: RollbackClientStats): HudOnlineStatus => {
    let detail = lastDetail;
    if (stats.state === "Desynced" && stats.firstDesync !== null) {
      detail = `${stats.firstDesync.reason} @t${stats.firstDesync.tick}`;
    }
    return {
      state: stats.state,
      slot: stats.shipSlot,
      rttP50Ms: stats.rttP50Ms,
      rttSamples: stats.rttSamples,
      rollbacks: stats.rollbacks,
      detail,
    };
  };

  const emitStatus = (): void => {
    if (disposed) return;
    opts.onStatusChange?.(buildStatus(client.getStats()));
  };

  const client = new RollbackClient({
    program: prog,
    layout: opts.layout,
    transport,
    ...(opts.seedHint !== undefined ? { seedHint: opts.seedHint } : {}),
    onWelcome: (msg) => {
      controlledSlot = msg.shipSlot;
      lastDetail = null;
      recorder?.reset(prog);
      opts.renderer?.resetVfx();
      emitStatus();
      client.sendPing();
    },
    onSnapshot: () => {
      recorder?.reset(prog);
      opts.renderer?.onProgramSwapped();
      emitStatus();
    },
    onStateChange: (next) => {
      const stats = client.getStats();
      controlledSlot = stats.shipSlot;
      emitStatus();

      if (next === "Ended" && !endedNotified) {
        endedNotified = true;
        const outcome = outcomeForSlot(stats.matchOutcome, controlledSlot);
        opts.onEnded?.(outcome, `Online P${controlledSlot + 1} · tick ${stats.confirmedTick}`);
      } else if (next === "Desynced" && !haltedNotified) {
        haltedNotified = true;
        const reason = stats.firstDesync
          ? `Desync at tick ${stats.firstDesync.tick}: ${stats.firstDesync.reason}`
          : "State hash desync detected";
        lastDetail = reason;
        opts.onHalted?.("Desynced", reason);
      } else if (next === "Closed" && !haltedNotified && !endedNotified && !disposed) {
        haltedNotified = true;
        const reason = lastDetail ?? "Connection closed";
        opts.onHalted?.("Closed", reason);
      }
    },
    onClose: (code, reason) => {
      if (disposed || endedNotified) return;
      lastDetail = reason.length > 0 ? `Closed (${code}: ${reason})` : `Closed (${code})`;
      emitStatus();
    },
    onError: () => {
      if (disposed) return;
      lastDetail = "WebSocket error";
      emitStatus();
    },
  });

  emitStatus();

  const neutralInput: RawInput = { rudder: 0, sailCmd: 0, aimYaw: 0, buttons: 0 };

  const advanceFrame = (
    dtMs: number,
    input: InputHostHandle | null,
    audio: StormAudioHandle | null,
    renderer: StormSceneRenderer | null,
  ): number => {
    if (disposed || isHaltedSyncState(client.state)) return 0;

    pingAccumMs += Math.max(0, dtMs);
    if (pingAccumMs >= PING_INTERVAL_MS && client.state === "Synced") {
      pingAccumMs = 0;
      client.sendPing();
    }

    if (client.state !== "Synced") return 0;

    const prevRollbacks = client.getStats().rollbacks;
    const steps = client.advanceClock(dtMs, () => {
      if (input === null) {
        recorder?.recordCommand(controlledSlot, 0, 0, 0, 0);
        return neutralInput;
      }
      const sample = input.sampleForTick(prog, controlledSlot);
      aimState.activeSide = sample.activeAimSide;
      aimState.aimYaw = sample.aimYaw;
      recorder?.recordCommand(controlledSlot, sample.rudder, sample.sailCmd, sample.aimYaw, sample.buttons);
      return {
        rudder: sample.rudder,
        sailCmd: sample.sailCmd,
        aimYaw: sample.aimYaw,
        buttons: sample.buttons,
      };
    });

    if (steps > 0) {
      if (recorder !== null) {
        if (steps === 1 && client.getStats().rollbacks === prevRollbacks) recorder.commitStep(prog);
        else recorder.reset(prog);
      }
      renderer?.ingestVfx(prog);
      audio?.drain(prog);
      emitStatus();
    }
    return steps;
  };

  const rebindProgram = (nextProg: HullProgram, nextLayout: HullLayout): void => {
    if (disposed) return;
    prog = nextProg;
    client.rebindProgram(nextProg, nextLayout);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    client.dispose();
  };

  return {
    url: opts.url,
    get controlledSlot() {
      return controlledSlot;
    },
    get syncState() {
      return client.state;
    },
    get halted() {
      return disposed || isHaltedSyncState(client.state);
    },
    aimState,
    getControlledSlot: () => controlledSlot,
    rebindProgram,
    advanceFrame,
    getStatus: () => buildStatus(client.getStats()),
    getStats: () => client.getStats(),
    dispose,
  };
}
