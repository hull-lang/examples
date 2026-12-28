// Exercise the real scheduler on occupied orbits and compare its
// staggered GPU atlas with a single, independent dispatch.
import assert from "node:assert/strict";
import { createShaderBindGroup, createTableBuffers } from "@hull-lang/sdk";
import { openDawn } from "./qa-dawn.mjs";

const dawn = await openDawn(480, 270);
const { device, engine, prog, show, guard } = dawn;
const { Bodies, Flight, Patches } = prog.tables;
const { arrival, active, terrain } = show;
const masks = new Set(), tiers = new Set(), stages = new Set();
const times = [];
let total = 0, atlases = 0;

// Independently resolve first-frame jobs before a later staged draw
// overwrites their timestamps. Skipped passes retain stale pairs on Metal.
const labels = ["materials", "optics", "sky_view", "aerial"];
const systems = 256;
const bytes = labels.length * 16;
const jobs = new Uint8Array(systems * 24);
let resolve, readback, records = 0;
const passes = Object.keys(show.timer.getPassUs()).filter(name => name !== "totalUs");
const first = passes.indexOf(labels[0]);

function arrive(home) {
  const count = Patches.len;
  const frames = Math.max(1, Math.ceil(count / arrival.maxBakesPerFrame));
  assert(frames <= 3);
  stages.add(frames);
  let bakes = 0;
  for (let i = 1; i <= frames; i++) {
    show.frame(dawn.view, 0);
    times.push(arrival.cpuMs);
    if (i === 1 && readback) {
      for (const [k, name] of labels.entries()) if (active[name]) jobs[records] |= 1 << k;
      const encoder = device.createCommandEncoder();
      encoder.resolveQuerySet(show.timer.passWrites(first).querySet, first * 2, labels.length * 2, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, readback, records * bytes, bytes);
      device.queue.submit([encoder.finish()]);
      records++;
    }
    assert.equal(arrival.frame, i);
    assert.equal(arrival.patchCount, count);
    assert.equal(arrival.ready, i === frames);
    assert.equal(arrival.bakes, Math.min(arrival.maxBakesPerFrame, count - bakes));
    assert.equal(active.terrain, arrival.bakes > 0);
    assert.equal(active.materials, i === 1 && Bodies.climate[home] !== 7);
    assert.equal(active.optics, i === 1 && Bodies.pressure_bar[home] > 0.003);
    assert.equal(active.sky_view, Bodies.pressure_bar[home] > 0.003);
    assert.equal(active.aerial, active.sky_view);
    if (Bodies.weather_intensity[home] <= 0.01) assert(!active.weather);
    if (!Bodies.ocean_flag[home] || Bodies.lava_flag[home]) assert(!active.ocean_fft && !active.spectrum);
    bakes += arrival.bakes;
  }
  assert.equal(bakes, count);
  atlases += bakes;
  total++;
}

async function inspect(x, slot) {
  prog.actions.visit(x, 0, 0, slot);
  const home = Flight.home[0];
  assert.equal(home, slot < 8 ? Math.min(slot, prog.tables.System.planet_count[0] - 1) : slot);
  arrive(home);
  tiers.add(Bodies.life_tier[home]);
  masks.add(Bodies.has_sky_life[home] | Bodies.has_land_life[home] << 1 | Bodies.has_sea_life[home] << 2);
  show.frame(dawn.view, 0);
  assert(arrival.ready && !active.terrain && !active.spectrum);
  assert(!active.materials && !active.optics, "Rebaked unchanged planet");
  assert.equal(arrival.bakes, 0, "Rebaked unchanged terrain");
  await device.queue.onSubmittedWorkDone();
}

try {
  assert.equal(arrival.maxBakesPerFrame, 416);
  // Discard a partially baked atlas, then visit a different planet.
  show.frame(dawn.view, 0);
  assert.equal(arrival.bakes, arrival.maxBakesPerFrame);
  assert(!arrival.ready);
  await inspect(0, 1);
  for (let x = 0; x < 128; x++) await inspect(x, x % 4);
  let inhabited = 0;
  for (let x = 128; x < 1024 && (inhabited < 224 || masks.size < 8); x++) {
    prog.actions.seed_system(x, 0, 0);
    for (let slot = 0; slot < 24; slot++) {
      if (!Bodies.radius[slot] || Bodies.life_tier[slot] !== 3) continue;
      await inspect(x, slot);
      inhabited++;
    }
  }
  assert(inhabited >= 224);
  await inspect(0, 3);
  assert.equal(Patches.len, 0, "Unexpected giant terrain");

  // Fresh table uploads and an identity work list bypass the incremental
  // scheduler. Compare every byte of each assigned tile, including its
  // sector/slot address, bounds, normals and parent samples.
  const { HULL_LAYOUT, TILE_BYTES, SCENE_BINDINGS } = engine;
  const module = device.createShaderModule({ code: engine.scene });
  const build = await device.createComputePipelineAsync({
    layout: "auto", compute: { module, entryPoint: "build_patches" },
  });
  const tables = createTableBuffers(device, HULL_LAYOUT, ["Flight", "Bodies", "System", "Patches"]);
  const tiles = device.createBuffer({ size: terrain.size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const ids = device.createBuffer({ size: 4 * Patches.cap, usage: GPUBufferUsage.STORAGE, mappedAtCreation: true });
  const pair = device.createBuffer({ size: 2 * terrain.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const order = new Uint32Array(ids.getMappedRange());
    for (let i = 0; i < Patches.cap; i++) order[i] = i;
    ids.unmap();
    const inputs = tables.buffers;
    const bake = createShaderBindGroup(device, build, SCENE_BINDINGS.build_patches, 0, {
      cam: inputs.Flight, worlds: inputs.Bodies, system_state: inputs.System, patches: inputs.Patches,
      bake_tiles: tiles, tile_ids: ids,
    });
    let compared = 0;
    for (const [x, slot] of [[0, 11], [0, 1], [0, 2], [-366, 0], [860, 1], [0, 0]]) {
      await inspect(x, slot);
      assert(Patches.len > arrival.maxBakesPerFrame);
      for (const table of Object.keys(inputs)) tables.uploadTable(prog, table);
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(build);
      pass.setBindGroup(0, bake);
      pass.dispatchWorkgroups(Patches.len);
      pass.end();
      encoder.copyBufferToBuffer(terrain, 0, pair, 0, terrain.size);
      encoder.copyBufferToBuffer(tiles, 0, pair, terrain.size, terrain.size);
      device.queue.submit([encoder.finish()]);
      await pair.mapAsync(GPUMapMode.READ);
      try {
        const bytes = Buffer.from(pair.getMappedRange());
        for (let i = 0; i < Patches.len; i++) {
          const at = Patches.slot[i] * TILE_BYTES;
          const full = terrain.size + at;
          assert(bytes.subarray(at, at + TILE_BYTES).equals(bytes.subarray(full, full + TILE_BYTES)),
            `Staged atlas mismatch in sector ${x} body ${slot} patch ${i}`);
          compared++;
        }
      } finally {
        pair.unmap();
      }
    }
    console.log(compared, "staged tiles bit-identical to single-dispatch terrain on six worlds");
  } finally {
    pair.destroy();
    ids.destroy();
    tiles.destroy();
    tables.destroy();
  }
  assert.equal(tiers.size, 4);
  assert.equal(masks.size, 8);
  console.log(total, "worlds,", inhabited, "inhabited samples,", tiers.size, "life tiers,", masks.size, "biosphere masks");
  prog.actions.reset();

  // Stress the live scheduler with every occupied orbit in another 256
  // systems. Fences and the synthetic fixed viewpoint are outside timing.
  if (show.timer.supported) {
    assert.equal(passes.length * 2, show.timer.passWrites(0).querySet.count);
    assert.deepEqual(passes.slice(first, first + labels.length), labels);
    resolve = device.createBuffer({ size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    readback = device.createBuffer({ size: bytes * jobs.length, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }
  guard.resetFrameBaseline();
  for (let x = 0; x < systems; x++) {
    prog.actions.seed_system(x, -3, 491);
    for (let j = 0; j < 24; j++) {
      if (!Bodies.radius[j]) continue;
      Flight.home[0] = j;
      prog.actions.update_patches();
      arrive(j);
      await device.queue.onSubmittedWorkDone();
    }
  }
  assert(Object.values(guard.getDeltaSinceBaseline()).every(n => n === 0));
  if (readback) {
    await readback.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(readback.getMappedRange());
    // A timestamp tick can be larger than a sky dispatch. Include zero
    // intervals and report the arithmetic mean alongside the quantiles.
    const durations = new Map(labels.map(name => [name, []]));
    const air = [];
    for (let i = 0; i < records; i++) {
      let atmosphere = 0;
      for (const [k, name] of labels.entries()) {
        if (!(jobs[i] & (1 << k))) continue;
        const start = 2 * (i * labels.length + k);
        assert(stamps[start] > 0n && stamps[start + 1] >= stamps[start]);
        const duration = Number(stamps[start + 1] - stamps[start]) / 1000;
        durations.get(name).push(duration);
        if (name !== "materials") atmosphere += duration;
      }
      if (jobs[i] & (1 << labels.indexOf("optics"))) air.push(atmosphere);
    }
    durations.set("atmosphere sum", air);
    for (const [name, us] of durations) {
      assert(us.length);
      us.sort((a, b) => a - b);
      console.log(name, "µs", { count: us.length, mean: us.reduce((a, b) => a + b) / us.length,
        p50: us[Math.ceil(us.length * 0.5) - 1], p95: us[Math.ceil(us.length * 0.95) - 1], peak: us.at(-1) });
    }
    readback.unmap();
  }
  assert.deepEqual(stages, new Set([1, 2]));
  times.sort((a, b) => a - b);
  const p = fraction => times[Math.ceil(times.length * fraction) - 1];
  console.log(total, "arrivals,", atlases, "bakes,", times.length, "frames in ms", { p50: p(0.5), p95: p(0.95), p99: p(0.99), peak: p(1),
    over200us: times.filter(ms => ms >= 0.2).length });
  assert(p(0.95) < 0.2, "Arrival p95 exceeds 0.2 ms");
  assert(p(1) < 1, "Arrival peak exceeds 1 ms");
} finally {
  resolve?.destroy();
  readback?.destroy();
  const leaks = await dawn.close();
  console.log("leaks", leaks, "GPU errors", dawn.gpuErrors);
  assert.deepEqual(dawn.gpuErrors, []);
  assert.equal(leaks.liveTextures, 0);
  assert.equal(leaks.liveBuffers, 0);
  assert.equal(leaks.msaaStoreViolations, 0);
}
