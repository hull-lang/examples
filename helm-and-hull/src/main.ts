// Helm & Hull — Thin WebGPU browser host entry point.
// Mounts vanilla DOM HUD, Session FSM, StormSceneRenderer, Controls, Audio, and Atomic HMR.

import { createGpuContext, type GpuContext } from "@hull-lang/sdk";
import goalCaptainUrl from "../ai/goal_captain.bin?url";
import { loadNnPolicy, type CaptainPolicy } from "../ai/policy";
import megaBufUrl from "../assets/meshes.megabuf.bin?url";
import megaBufManifest from "../assets/meshes.megabuf.json";
import { createStormAudio } from "../host/audio";
import { createInputHost } from "../host/controls";
import { createStormSceneRenderer, type StormSceneRenderer } from "../render/scene";
import * as simMod from "../sim.hull?wasm";
import type { HullLayout, HullProgram } from "../sim.hull?wasm";
import { createHmrSwapController, isHullHmrModule } from "./hmr";
import { createGameSession } from "./session";
import { createHudUi } from "./ui";

function detectTouchDevice(): boolean {
  return "ontouchstart" in window || navigator.maxTouchPoints > 0;
}

function readOnlineUrlFromLocation(): string | null {
  try {
    const raw = new URLSearchParams(window.location.search).get("ws")?.trim() ?? "";
    return raw.length > 0 ? raw : null;
  } catch {
    return null;
  }
}

export function mountHelmAndHull(root: HTMLElement): () => void {
  const ctrl = new AbortController();
  const { signal } = ctrl;
  const initialWsUrl = readOnlineUrlFromLocation();

  let gpuCtx: GpuContext | null = null;
  let renderer: StormSceneRenderer | null = null;
  let cachedMegaBuf: ArrayBuffer | null = null;

  const audio = createStormAudio();
  const ui = createHudUi({
    root,
    showDevPin: import.meta.env.DEV,
    callbacks: {
      onSelectMode: (mode) => session.selectMode(mode),
      onToggleAi: () => session.toggleAi(),
      onStart: () => session.start(),
      onPlayAgain: () => session.playAgain(),
      onCaptureFeltBad: () => { if (import.meta.env.DEV) session.captureFeltBad(); },
    },
  });

  const input = createInputHost(ui.stage, {
    onAnyGesture: () => session.start(),
    onToggleDebug: () => session.toggleDebug(),
    onReset: () => session.playAgain(),
    onSelectMode: (mode) => session.selectMode(mode),
    onFeltBad: () => { if (import.meta.env.DEV) session.captureFeltBad(); },
    onTouchChange: (st) => ui.setTouchFeedback(st),
  });

  const session = createGameSession({
    initialMode: initialWsUrl !== null ? "online" : "duel",
    initialOnlineUrl: initialWsUrl,
    ui,
    input,
    audio,
    onRequestOnlineUrl: (prev) => {
      const entered = window.prompt(
        "Enter Helm & Hull WebSocket room URL (ws:// or wss://)",
        prev ?? "ws://127.0.0.1:8787/room/duel",
      );
      return entered !== null && entered.trim().length > 0 ? entered.trim() : null;
    },
  });

  const maxDprForDevice = (): number => (input.isTouchDevice() || detectTouchDevice() ? 1.5 : 2.0);

  const hmr = createHmrSwapController<HullProgram, HullLayout>({
    onLayoutChanged: async (nextProg, nextLayout) => {
      if (gpuCtx === null || gpuCtx.disposed || cachedMegaBuf === null) return;
      const sz = gpuCtx.resize({ maxDpr: maxDprForDevice() });
      const nextRenderer = await createStormSceneRenderer({
        device: gpuCtx.device,
        targetFormat: gpuCtx.outputFormat,
        width: sz.width,
        height: sz.height,
        layout: nextLayout,
        manifest: megaBufManifest,
        megaBufBytes: cachedMegaBuf,
      });
      nextRenderer.onProgramSwapped();
      const prevRenderer = renderer;
      renderer = nextRenderer;
      session.setRenderer(nextRenderer);
      session.onHmrLayoutChanged(nextLayout, nextProg);
      prevRenderer?.dispose();
    },
    onProgramSwapped: (nextProg, nextLayout) => {
      renderer?.onProgramSwapped();
      session.onHmrProgramSwapped(nextProg, nextLayout);
    },
    onMigrate: (res, _prog, layoutChanged) => {
      ui.flashToast(`HMR ${layoutChanged ? "layout-rebuilt" : res.mode} (${res.copiedColumns.length} cols)`);
    },
    onError: (err) => {
      ui.flashToast(`HMR error: ${err instanceof Error ? err.message : String(err)}`);
    },
  });

  const onResize = (): void => {
    if (gpuCtx === null || renderer === null || gpuCtx.disposed) return;
    const sz = gpuCtx.resize({ maxDpr: maxDprForDevice() });
    renderer.resize(sz.width, sz.height);
  };
  window.addEventListener("resize", onResize);

  if (import.meta.hot) {
    import.meta.hot.accept("../sim.hull?wasm", (updated: unknown) => {
      if (updated && !signal.aborted && isHullHmrModule<HullProgram, HullLayout>(updated)) {
        void hmr.swap(updated);
      }
    });
  }

  void (async () => {
    try {
      const maxDpr = detectTouchDevice() ? 1.5 : 2.0;
      const nnPromise: Promise<CaptainPolicy | null> = loadNnPolicy(goalCaptainUrl, { signal }).catch(() => null);
      const [ctx, , megaRes, nnPolicy] = await Promise.all([
        createGpuContext(ui.canvas, {
          srgb: false,
          maxDpr,
          signal,
          onError: (err) => session.fail(`WebGPU error: ${err.message}`),
          onLost: (info) => session.fail(`GPU lost: ${info.message}`),
        }),
        hmr.swap(simMod),
        fetch(megaBufUrl, { signal }),
        nnPromise,
      ]);

      if (signal.aborted) { nnPolicy?.dispose(); ctx.dispose(); return; }
      if (!megaRes.ok) {
        nnPolicy?.dispose();
        ctx.dispose();
        throw new Error(`Failed to fetch mega-buffer (HTTP ${megaRes.status})`);
      }

      cachedMegaBuf = await megaRes.arrayBuffer();
      if (signal.aborted) { nnPolicy?.dispose(); ctx.dispose(); return; }

      gpuCtx = ctx;
      const sz = ctx.resize({ maxDpr });
      renderer = await createStormSceneRenderer({
        device: ctx.device,
        targetFormat: ctx.outputFormat,
        width: sz.width,
        height: sz.height,
        layout: hmr.layout ?? simMod.HULL_LAYOUT,
        manifest: megaBufManifest,
        megaBufBytes: cachedMegaBuf,
      });

      if (signal.aborted) { nnPolicy?.dispose(); renderer.dispose(); renderer = null; return; }

      ctx.guard?.resetFrameBaseline();
      session.setNnPolicy(nnPolicy);
      session.markReady({
        getProgram: () => hmr.current,
        getLayout: () => hmr.layout,
        renderer,
        renderFrame: (prog, alpha, dtSec, showDebug, aim, controlledSlot) => {
          if (gpuCtx === null || renderer === null || gpuCtx.disposed) return;
          renderer.render(prog, { colorView: gpuCtx.getCurrentView(), alpha, dt: dtSec, showDebug, aim, controlledSlot });
        },
      });
      session.startLoop();
    } catch (err) {
      if (!signal.aborted) session.fail(err instanceof Error ? err.message : String(err));
    }
  })();

  return () => {
    ctrl.abort();
    window.removeEventListener("resize", onResize);
    session.dispose();
    input.dispose();
    audio.dispose();
    renderer?.dispose();
    renderer = null;
    hmr.dispose();
    gpuCtx?.dispose();
    gpuCtx = null;
    ui.dispose();
  };
}

const root = document.getElementById("root");
if (root) {
  const dispose = mountHelmAndHull(root);
  if (import.meta.hot) import.meta.hot.dispose(dispose);
}
