// Observe native pipeline lifetimes, including every specialized variant.
// Dawn's timestamps are optional on this tier. Count jobs, not elapsed time.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { globals } from "webgpu";
import { openDawn } from "./qa-dawn.mjs";

const app = readFileSync(new URL("../src/App.tsx", import.meta.url), "utf8");
assert.match(app, /maxDpr:\s*detectIsMobile\(\)\s*\?\s*1\.5\s*:\s*2\b/);

const device = globals.GPUDevice.prototype;
const batches = [], textures = [], pipelines = [];
let pending = 0;
const original = new Map();
for (const name of ["createRenderPipelineAsync", "createComputePipelineAsync"]) {
  const create = device[name];
  original.set(name, create);
  device[name] = async function (desc) {
    // SDK backend probes and auto-tuned kernels run after scene setup.
    if (!desc.label || desc.label.startsWith("hull-tune-")) return create.call(this, desc);
    if (!pending++) batches.push([]);
    batches.at(-1).push(desc.label);
    pipelines.push(desc);
    try {
      return await create.call(this, desc);
    } finally {
      pending--;
    }
  };
}
original.set("createTexture", device.createTexture);
device.createTexture = function (desc) {
  const texture = original.get("createTexture").call(this, desc);
  textures.push(texture);
  return texture;
};

let dawn;
try {
  dawn = await openDawn(594, 1284, { compact: true });
  const { show, engine, prog } = dawn;
  assert(engine.detectIsMobile());
  assert.equal(show.quality.tier, "mobile");
  assert.equal(show.quality.compact, true);
  assert.equal(show.quality.samples, 1);
  assert.equal(show.quality.budgetBytes, 288 * 1024 ** 2);
  assert.equal(pending, 0);
  assert(batches.length > 1);
  for (const batch of batches) assert(batch.length >= 6 && batch.length <= 8, batch.join(", "));
  for (const name of ["fs_ground", "fs_sea", "fs_cloud_march_single", "fs_cloud_single", "fs_final", "trace_shafts"]) {
    assert(pipelines.some(p => p.label === name), name);
  }
  for (const desc of pipelines) assert.equal(desc.multisample?.count ?? 1, 1, desc.label);
  const { Flight } = prog.tables;
  for (const [width, height] of [[594, 1284], [1284, 594]]) {
    if (width !== dawn.size.width) dawn.resize(width, height);
    assert.equal(Flight.view_h[0], height);
    for (const label of ["cockpit", "reversed depth"]) {
      const target = textures.findLast(t => t.label === label);
      assert(target, label);
      assert.deepEqual([target.width, target.height, target.sampleCount], [width, height, 1]);
    }
    for (let i = 0; i < 6; i++) {
      prog.actions.step(1 / 120);
      show.frame(dawn.view, 1 / 120);
    }
    assert(show.arrival.ready && show.active.march);
    const rgba = await dawn.pixels();
    const red = new Set();
    for (let i = 0; i < rgba.length; i += 4 * 257) red.add(rgba[i]);
    assert(red.size > 16, "Empty mobile frame");
  }
  assert(textures.every(t => t.sampleCount === 1));
  assert(!textures.some(t => t.label === "opaque radiance"));
  console.log("PASS", show.quality, "DPR cap 1.5, portrait and landscape, pipeline batches", batches.map(b => b.length));
} finally {
  for (const [method, create] of original) device[method] = create;
  if (dawn) {
    const leaks = await dawn.close();
    console.log("leaks", leaks, "GPU errors", dawn.gpuErrors);
    assert.deepEqual(dawn.gpuErrors, []);
    assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0]);
  }
}
