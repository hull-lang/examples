import { installCoreGpuLeakGuard } from "@hull-lang/engine/core/render/graph";
import { createProgramStreaming, wasmUrl } from "../sim/step.hull?wasm";
import { createSearch, type Search, type Command, type Result } from "./search";

function send(message: Result, transfer: Transferable[] = []) {
  globalThis.postMessage(message, { transfer });
}

async function acquire() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) throw Error("Worker WebGPU adapter unavailable");
  return adapter.requestDevice({
    label: "bridge search",
    requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [],
  });
}

async function start() {
  let device: GPUDevice;
  try {
    device = await acquire();
  } catch (error) {
    send({ kind: "unavailable", reason: String(error) });
    return;
  }
  const guard = installCoreGpuLeakGuard(device);
  let search: Search | undefined;
  let closing = false, busy = false, disposed = false;
  async function close() {
    if (disposed) return;
    closing = true;
    if (busy) {
      // Drain the outstanding mapAsync before the host terminates this
      // thread. Destroying a buffer alone does not settle its promise.
      search?.cancel();
      return;
    }
    disposed = true;
    search?.dispose();
    const stats = guard.getStats();
    guard.dispose();
    device.destroy();
    await device.lost;
    if (stats.liveBuffers || stats.liveTextures || stats.msaaStoreViolations) {
      send({ kind: "error", reason: "Search teardown leaked GPU resources " + JSON.stringify(stats) });
    }
    send({ kind: "closed", resources: stats });
  }
  function fail(reason: unknown) {
    if (closing) return;
    closing = true;
    send({ kind: "error", reason: String(reason) });
    // During calibration let tuneSwarm unwind its scratch arena before
    // checking the final resource counts and destroying the device.
    if (search) void close();
  }
  device.addEventListener("uncapturederror", event => fail(event.error.message));
  void device.lost.then(info => fail("Search GPU lost: " + info.message));
  try {
    const program = await createProgramStreaming(wasmUrl);
    try {
      search = await createSearch(device, program, false);
    } catch (error) {
      program.dispose();
      throw error;
    }
    if (closing) return close();
    const ready = search;
    guard.resetFrameBaseline();
    globalThis.addEventListener("message", async ({ data }: MessageEvent<Command>) => {
      if (closing) return;
      if (data.kind === "dispose") return close();
      if (data.kind === "cancel") return ready.cancel();
      if (busy) return fail("Concurrent search requests");
      busy = true;
      try {
        const result = await ready.evaluate(data.input);
        if (closing) return;
        const delta = guard.getDeltaSinceBaseline();
        if (delta.liveBuffersDelta || delta.liveTexturesDelta || delta.bindGroupsCreated || delta.msaaStoreViolations) {
          throw Error("Search resource drift " + JSON.stringify(delta));
        }
        send({ kind: "round", result }, result ? [result.brain.buffer] : []);
      } catch (error) {
        fail(error);
      } finally {
        busy = false;
        if (closing) await close();
      }
    });
    send({ kind: "ready", tuning: ready.tuning, width: ready.width });
  } catch (error) {
    fail(error);
    await close();
  }
}

void start();
