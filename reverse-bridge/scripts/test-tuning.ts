import { createTuneCache, type GpuTuneConfig } from "@hull-lang/sdk";
import assert from "node:assert/strict";
import { compileKernels, createArena, createBatches, createLayout } from "../src/host/kernels";
import { createPack } from "../src/host/pack";
import { tuneSwarm } from "../src/host/tune";
import { createProgram, type HullProgram } from "../src/sim/step.hull?wasm";
import { GPU_TABLES, TUNE_SPACES } from "../src/sim/swarm.hull?compute";

// Force every workgroup/items pair through all four real phases, including
// partial final groups. A change of tiling must not change any score bits.
export async function testTuning(device: GPUDevice) {
  const { workgroups, items } = TUNE_SPACES.test_bridges;
  assert.deepEqual(workgroups, [32, 64, 128, 256]);
  assert.deepEqual(items, [1, 2, 4]);
  assert.equal(Object.keys(TUNE_SPACES).length, 4);
  for (const space of Object.values(TUNE_SPACES)) {
    assert(space.bitExact);
    assert.deepEqual(space.workgroups, workgroups);
    assert.deepEqual(space.items, items);
  }
  const width = 959;
  const program = createProgram(), layout = createLayout(device);
  const memory = new Uint8Array(program.memory.buffer);
  program.actions.reset_game(42, 1 / 60);
  program.actions.set_materials(1);
  program.actions.set_rules(1);
  program.actions.set_budget(11000);
  program.actions.begin_search();
  const before = memory.slice();
  // Keep the cold-cache expectation independent of any previous test run.
  const cache = createTuneCache({ indexedDB: null, localStorage: null });
  const guard = globalThis.__hullGpuLeakGuard;
  assert(guard);
  try {
    const first = await tuneSwarm(device, layout, program, width, cache);
    const again = await tuneSwarm(device, layout, program, width, cache);
    assert.deepEqual(memory, before, "Calibration modified the search");
    assert.equal(guard.getStats().liveBuffers, 0, "Calibration leaked scratch buffers");
    for (const key of ["build", "test", "pull", "move"] as const) {
      const kernel = first[key], cached = again[key];
      assert(kernel.stats.completed && kernel.stats.evaluations >= workgroups.length * items.length);
      assert(cached.cached && cached.stats.evaluations === 0);
      assert.deepEqual(cached.config, kernel.config);
      console.log("Tuned and cached", key, kernel.config, kernel.stats);
    }

    const pack = createPack(width);
    pack.prepare(program);
    const { result, settled } = GPU_TABLES.Fleet.columns;
    const bytes = width * result.elemSize;
    const arena = createArena(device);
    const { _tbl_Fleet, _tbl_Site, _tbl_Plans } = arena.resources;
    let buffer: GPUBuffer | undefined;
    try {
      buffer = device.createBuffer({ size: bytes + 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      pack.upload(device.queue, _tbl_Site, _tbl_Plans);
      let reference: Uint32Array | undefined;
      for (const workgroup of workgroups) for (const count of items) {
        const cfg: GpuTuneConfig = { workgroup, items: count, vec: 1 };
        const kernels = await compileKernels(device, layout, cfg);
        const batch = createBatches(device, arena, pack, kernels);
        for (let k = 0; k < 7; k++) {
          const encoder = device.createCommandEncoder();
          batch(encoder, k === 0, 60);
          if (k === 6) {
            encoder.copyBufferToBuffer(_tbl_Fleet, result.relOffset, buffer, 0, bytes);
            encoder.copyBufferToBuffer(_tbl_Fleet, settled.relOffset, buffer, bytes, 4);
          }
          device.queue.submit([encoder.finish()]);
        }
        await buffer.mapAsync(GPUMapMode.READ);
        const actual = new Uint32Array(buffer.getMappedRange()).slice();
        buffer.unmap();
        assert.equal(actual.at(-1), width);
        if (reference) assert.deepEqual(actual, reference, "Tiling drift " + JSON.stringify(cfg));
        else reference = actual;
      }
      console.log("Identical GPU result bits across all 12 tunings on", width, "bridges");
    } finally {
      buffer?.destroy();
      arena.dispose();
    }
    await testAssembly(device, layout, program);
    await device.queue.onSubmittedWorkDone();
    const stats = guard.getStats();
    assert.deepEqual([stats.liveBuffers, stats.liveTextures, stats.msaaStoreViolations], [0, 0, 0]);
  } finally {
    cache.close();
    program.dispose();
  }
}

// Compare both ends of the full 1,920-graph upload, including the last
// candidate and odd halfwords. The 16,000-byte probe fits in one readback.
async function testAssembly(device: GPUDevice, layout: GPUPipelineLayout, program: HullProgram) {
  const { actions: a, tables: { Trial, Beams } } = program;
  const width = GPU_TABLES.Fleet.capacity;
  const pack = createPack(width), kernels = await compileKernels(device, layout);
  const { ends } = GPU_TABLES.Links.columns;
  const expected = new Float32Array(4000);
  const bytes = expected.byteLength;
  const arena = createArena(device);
  let probe: GPUBuffer | undefined;
  try {
    probe = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const { _tbl_Site, _tbl_Plans, _tbl_Links } = arena.resources;
    const assemble = createBatches(device, arena, pack, kernels);
    for (const gap of [16, 26, 41, 60, 72]) {
      a.reset_game(42, 1 / 60);
      a.set_canyon(gap, 3.5, 4);
      a.begin_search();
      pack.prepare(program);
      assert(pack.members >= 1000);
      pack.upload(device.queue, _tbl_Site, _tbl_Plans);
      const encoder = device.createCommandEncoder();
      assemble(encoder, true, 0);
      const tail = ends.relOffset + pack.members * ends.elemSize - bytes / 2;
      encoder.copyBufferToBuffer(_tbl_Links, ends.relOffset, probe, 0, bytes / 2);
      encoder.copyBufferToBuffer(_tbl_Links, tail, probe, bytes / 2, bytes / 2);
      device.queue.submit([encoder.finish()]);

      let joints = 0, edges = 0, index = 0;
      for (let id = 0; id < width; id++) {
        a.propose_graph(id);
        const ids = new Map<number, number>();
        for (let j = 0; j < Number(Trial.end_slot[0]); j++) {
          if (!Beams.stock[j]) continue;
          const from = Number(Beams.a[j]), to = Number(Beams.b[j]);
          if (!ids.has(from)) ids.set(from, joints++);
          if (!ids.has(to)) ids.set(to, joints++);
          if (edges < 500 || edges >= pack.members - 500) {
            expected[index++] = Number(ids.get(from));
            expected[index++] = Number(ids.get(to));
            expected[index++] = Number(Beams.rest[j]);
            expected[index++] = Number(Beams.stock[j]);
          }
          edges++;
        }
      }
      assert.equal(index, expected.length);
      assert.equal(edges, pack.members);
      assert.equal(joints, pack.joints);
      await probe.mapAsync(GPUMapMode.READ);
      const actual = new Float32Array(probe.getMappedRange()).slice();
      probe.unmap();
      assert.deepEqual(actual, expected, "GPU endpoints, rest lengths or stock drifted at " + gap + " m");
    }
    console.log("GPU expansion matched 5,000 Wasm endpoints, rest lengths and materials exactly");
  } finally {
    probe?.destroy();
    arena.dispose();
  }
}
