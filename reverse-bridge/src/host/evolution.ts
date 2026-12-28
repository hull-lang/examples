import { createProgramStreaming, wasmUrl, type HullProgram } from "../sim/step.hull?wasm";
import { certify } from "./competition";
import { brain, createSearch, slab, type Round, type Search } from "./search";
import { connectWorker } from "./search-client";

// A second instance keeps search scratch and proposal RNG entirely separate
// from live playback. Only a completed, Wasm-checked round crosses back.
export function connectSearch(live: HullProgram, search: HullProgram) {
  const input = slab(live);
  const arena = slab(search);
  const incoming = brain(search), visible = brain(live);
  return {
    begin() {
      arena.set(input);
      search.actions.begin_search();
    },
    publish(count: number) {
      certify(search, count);
      visible.set(incoming);
      live.actions.publish_round(count);
    },
  };
}

export async function createEvolution(device: GPUDevice, live: HullProgram,
    fail: (reason: string) => void, local?: HullProgram) {
  let search = local ? undefined : await connectWorker(fail);
  if (!search) {
    const program = local ?? await createProgramStreaming(wasmUrl);
    try {
      search = await createSearch(device, program, true);
    } catch (error) {
      program.dispose();
      throw error;
    }
  }
  try {
    return presentSearch(live, search, fail);
  } catch (error) {
    search.dispose();
    throw error;
  }
}

export function presentSearch(live: HullProgram, search: Search, fail: (reason: string) => void) {
  const { Lab, Brain } = live.tables;
  const input = slab(live), visible = brain(live);
  let disposed = false, pending = false, playing = false, dirty = true;
  let revision = 0, rate = 0, last = 0, swaps = 0;
  let deferred: Round | undefined;
  let latest: Round | undefined;

  function enabled() {
    return Lab.golf[0] !== 0 || !Lab.tested[0] || Brain.verdict[0] !== 4;
  }
  function publish(round: Round) {
    if (round.brain.byteLength !== visible.byteLength) throw Error("Champion size mismatch");
    latest = round;
    const edition = Lab.edition[0];
    visible.set(round.brain);
    live.actions.publish_checkpoint(round.count);
    if (edition !== Lab.edition[0]) swaps++;
    const now = performance.now();
    if (last) {
      const measured = round.count * 1000 / (now - last);
      rate = rate ? rate * 0.65 + measured * 0.35 : measured;
    }
    last = now;
  }

  async function launch(stamp: number) {
    pending = true;
    try {
      const request = dirty ? input.slice() : undefined;
      dirty = false;
      const round = await search.evaluate(request);
      if (!round || disposed || stamp !== revision || Lab.run[0] === 0) return;
      if (playing && enabled()) publish(round);
      else deferred = round;
    } catch (error) {
      if (!disposed) fail(error instanceof Error ? error.message : String(error));
      return;
    } finally {
      pending = false;
    }
    // Keep the dedicated device busy even between display frames.
    if (search.backend === "worker" && playing && !disposed && enabled()) void launch(stamp);
  }

  return {
    backend: search.backend, tuning: search.tuning, width: search.width,
    get rate() { return playing && enabled() ? Math.round(rate) : 0; },
    get swaps() { return swaps; },
    get latest() { return latest; },
    update(running: boolean) {
      if (disposed) return;
      if (Lab.run[0] === 0) {
        revision++;
        if (pending) search.cancel();
        latest = deferred = undefined;
        rate = last = swaps = 0;
        dirty = true;
        live.actions.enable_swarm();
      }
      if (!running || !enabled()) {
        if (playing && pending) search.cancel();
        playing = false;
        rate = last = 0;
        return;
      }
      playing = true;
      if (pending) return;
      if (deferred) {
        publish(deferred);
        deferred = undefined;
        if (!enabled()) return;
      }
      if (!last) last = performance.now();
      void launch(revision);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      search.dispose();
    },
  };
}
