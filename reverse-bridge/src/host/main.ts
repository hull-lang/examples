import { createGpuContext } from "@hull-lang/sdk";
import { installCoreGpuLeakGuard } from "@hull-lang/engine/core/render/graph";
import { loadModels } from "../assets/meshes";
import { createGameRenderer } from "../render/renderer";
import { createClock } from "./clock";
import { createEvolution } from "./evolution";
import { createProgramStreaming, wasmUrl } from "../sim/step.hull?wasm";
import { bindControls } from "./controls";
import { createSound } from "./sound";
import { element } from "./telemetry";

export async function mountGame(canvas: HTMLCanvasElement, signal: AbortSignal) {
  const loading = element("loading"), hud = element("hud");
  const cleanups: Array<() => void> = [];
  let disposed = false, frameId = 0;
  function dispose() {
    if (disposed) return;
    disposed = true;
    cancelAnimationFrame(frameId);
    for (const release of cleanups.reverse()) release();
    hud.hidden = true;
  }
  // An error on the canvas device can end the game while the search
  // worker is still calibrating. Release late arrivals on that path too.
  function own(release: () => void) {
    if (disposed) {
      release();
      throw Error(loading.textContent || "Game closed during startup");
    }
    cleanups.push(release);
    signal.throwIfAborted();
  }
  function fail(reason: string) {
    if (disposed) return;
    dispose();
    console.error(reason);
    loading.textContent = reason;
    loading.hidden = false;
  }

  try {
    const program = await createProgramStreaming(wasmUrl);
    own(() => program.dispose());
    const models = await loadModels(async (id) => {
      const url = import.meta.env.BASE_URL + "assets/" + id + ".glb";
      const response = await fetch(url, { signal });
      if (!response.ok) throw Error("Can't load " + id + " (" + response.status + ")");
      return new Uint8Array(await response.arrayBuffer());
    });
    const gpu = await createGpuContext(canvas, {
      srgb: true, maxDpr: 2, leakGuard: false, signal,
      onLost: (e) => fail("WebGPU device lost. Reload to try again. " + e.message),
      onError: (e) => fail("WebGPU error. " + e.message),
    });
    own(() => gpu.dispose());
    const guard = installCoreGpuLeakGuard(gpu.device);
    own(() => guard.dispose());
    const renderer = createGameRenderer(gpu.device, gpu.outputFormat, models);
    own(() => renderer.dispose());
    const sound = createSound();
    own(() => sound.dispose());
    const clock = createClock(program, renderer.effects, sound);
    program.actions.reset_game(42, clock.fixedDt);
    const evolution = await createEvolution(gpu.device, program, fail);
    own(() => evolution.dispose());
    const diagnostics = element("batch-size").dataset;
    diagnostics.backend = evolution.backend;
    diagnostics.tuning = evolution.tuning;
    let tested = -1;
    let last = performance.now();
    function resetClock() {
      last = performance.now();
      clock.reset();
    }
    const controls = bindControls(canvas, program, renderer, sound, resetClock, evolution.width);
    own(() => controls.dispose());
    const { tables } = program;
    function frame(now: number) {
      if (disposed || document.hidden) return;
      try {
        const delta = Math.max(0, now - last) / 1000;
        last = now;
        const rate = controls.rate;
        evolution.update(rate > 0);
        const ticks = clock.advance(delta, rate);
        const size = gpu.resize();
        renderer.render(tables, gpu.getCurrentView(), size.width, size.height, delta,
          ticks * clock.fixedDt, rate ? clock.alpha() : 1);
        controls.draw(evolution.rate);
        if (tested !== tables.Lab.tested[0]) {
          tested = tables.Lab.tested[0] ?? 0;
          const batch = evolution.latest;
          diagnostics.upload = String(batch?.uploadBytes ?? 0);
          diagnostics.roundMs = batch?.searchMs.toFixed(2) ?? "0";
          diagnostics.packMs = batch?.prepareMs.toFixed(2) ?? "0";
          diagnostics.certifyMs = batch?.certifyMs.toFixed(2) ?? "0";
          diagnostics.swaps = String(evolution.swaps);
          diagnostics.edits = String(tables.Brain.updates[0]);
          diagnostics.verdict = String(tables.Brain.verdict[0]);
          diagnostics.price = String(tables.Brain.price[0]);
          diagnostics.pieces = String(tables.Brain.pieces[0]);
          diagnostics.displayPrice = String(tables.Trial.cost[0]);
          diagnostics.edition = String(tables.Lab.edition[0]);
        }
        if (!disposed) frameId = requestAnimationFrame(frame);
      } catch (e) {
        fail(e instanceof Error ? e.message : String(e));
      }
    }
    function resume() {
      cancelAnimationFrame(frameId);
      resetClock();
      if (document.hidden) evolution.update(false);
      else if (!disposed) frameId = requestAnimationFrame(frame);
    }
    signal.throwIfAborted();
    document.addEventListener("visibilitychange", resume);
    cleanups.push(() => document.removeEventListener("visibilitychange", resume));
    signal.addEventListener("abort", dispose, { once: true });
    cleanups.push(() => signal.removeEventListener("abort", dispose));
    loading.hidden = true;
    hud.hidden = false;
    controls.draw();
    resume();
    return { dispose };
  } catch (e) {
    dispose();
    throw e;
  }
}

if (typeof document !== "undefined") {
  const lifetime = new AbortController();
  window.addEventListener("pagehide", (e) => {
    if (!e.persisted) lifetime.abort();
  }, { signal: lifetime.signal });
  import.meta.hot?.dispose(() => lifetime.abort());
  void mountGame(element<HTMLCanvasElement>("game-canvas"), lifetime.signal).catch((e: unknown) => {
    if (lifetime.signal.aborted) return;
    const error = e instanceof Error ? e.message : String(e);
    element("loading").textContent = "Could not start the game. This game needs WebGPU. " + error;
    element("loading").hidden = false;
    console.error(e);
  });
}
