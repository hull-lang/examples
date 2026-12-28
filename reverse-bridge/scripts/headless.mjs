// Run a typed QA entry against the same Vite Hull transforms as the game, on native Dawn.
import { createServer } from "vite";
import { create, globals } from "webgpu";

Object.assign(globalThis, globals);
// dawn.node owns its event runner through the GPU object. Keep a strong
// reference until the last asynchronous completion and device teardown.
const gpu = create([]);
Object.defineProperty(navigator, "gpu", { value: gpu, configurable: true });
const adapter = await gpu.requestAdapter();
if (!adapter) throw Error("Dawn could not get a WebGPU adapter");
const device = await adapter.requestDevice({
  requiredFeatures: adapter.features.has("timestamp-query") ? ["timestamp-query"] : [],
});
const errors = [];
device.addEventListener("uncapturederror", (event) => errors.push(event.error.message));
const server = await createServer({ server: { middlewareMode: true, hmr: false }, appType: "custom" });
try {
  const qa = await server.ssrLoadModule(process.argv[2]);
  await qa.run(device);
  await device.queue.onSubmittedWorkDone();
  if (errors.length) throw Error(errors.join("\n"));
} finally {
  await server.close();
  device.destroy();
  delete navigator.gpu;
}
