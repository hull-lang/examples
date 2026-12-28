// Change one seed in the running flight. Check the whole GPU body
// table against the simulation and require an unchanged terrain cache.
import assert from "node:assert/strict";
import { readBytes } from "./check-gpu.mjs";
import { openDawn } from "./qa-dawn.mjs";

const dawn = await openDawn(480, 270);
const { show, prog, engine, device } = dawn;
const { actions, tables: { Bodies, System, Patches } } = prog;
const { arrival, terrain, atmosphere: { worlds } } = show;
const { baseOffset } = engine.HULL_LAYOUT.tables.Bodies;
const bytes = async buffer => Buffer.from(await readBytes(device, device.createCommandEncoder(), buffer));

async function checkUpload() {
  const actual = await bytes(worlds);
  assert(actual.equals(Buffer.from(prog.memory.buffer, baseOffset, worlds.size)), "GPU body table differs from Wasm");
}

function geometry() {
  const heights = new Float32Array(1024);
  for (let i = 0; i < heights.length; i++) {
    const y = 2 * (i + 0.5) / heights.length - 1;
    const r = Math.sqrt(1 - y * y);
    heights[i] = actions.surface_height(0, r * Math.sin(i * 2.4), y, r * Math.cos(i * 2.4));
  }
  return Buffer.from(heights.buffer);
}

async function settle(seed, initial = false) {
  Bodies.bio_seed[0] = seed;
  const frames = initial ? Math.ceil(Patches.len / arrival.maxBakesPerFrame) : 1;
  const start = initial ? 0 : arrival.frame;
  for (let i = 1; i <= frames; i++) {
    show.frame(dawn.view, 0);
    assert.equal(arrival.frame, start + i);
    assert.equal(arrival.ready, i === frames);
    if (!initial) {
      assert.equal(arrival.bakes, 0, "Rebaked the fixed terrain");
      assert(show.active.materials, "Stale living ground cover");
      assert(!show.active.optics, "Rebaked unchanged atmosphere");
    }
  }
  const expectedIndex = (System.chart[0] ^ seed ^ Bodies.key[0]) >>> 0;
  assert.equal(Bodies.diversity_key[0], expectedIndex);
  await checkUpload();
  return {
    tint: Bodies.flora_tint.slice(0, 3), latent: Bodies.flora_latent.slice(0, 4),
    habitat: Bodies.habitability[0], light: Bodies.biolum.slice(0, 3), surf: engine.soundDNA(prog.tables).surf,
  };
}

try {
  for (const x of [0, -175, -96, 217, -2147483648, 2147483647]) {
    actions.seed_system(x, 0, 0);
    assert.equal(Bodies.bio_seed.length, 27);
    assert.deepEqual(Bodies.bio_seed, Bodies.key);
    for (let i = 0; i < 24; i++) assert.equal(Bodies.diversity_key[i], (System.chart[0] + i) >>> 0);
    assert.equal(actions.sync_biospheres(), 0);
  }
  actions.reset();
  const key = Bodies.key[0];
  const original = await settle(key, true);
  const heights = geometry();
  const atlas = await bytes(terrain);
  const second = await settle((key ^ 0xb375a493) >>> 0);
  assert.equal(Bodies.key[0], key);
  assert(geometry().equals(heights));
  assert(atlas.equals(await bytes(terrain)));
  for (const field of Object.keys(original)) assert.notDeepEqual(second[field], original[field], field);

  // Zero is a valid seed. A round trip must restore the original payload.
  await settle(0);
  assert.deepEqual(await settle(key), original);
  assert(geometry().equals(heights));
  assert(atlas.equals(await bytes(terrain)));

  // A remote row must reach the GPU without restarting the current
  // arrival, changing local sound or invalidating the terrain.
  const moon = Bodies.radius.findIndex((radius, i) => i >= 8 && i < 24 && radius > 0);
  assert(moon >= 8);
  const moonKey = Bodies.key[moon];
  const latent = Bodies.flora_latent.slice();
  const replacement = (moonKey ^ 0x69c09ef1) >>> 0;
  Bodies.bio_seed[moon] = replacement;
  show.frame(dawn.view, 0);
  assert(arrival.ready);
  assert.equal(arrival.bakes, 0);
  assert.equal(show.active.spectrum, false);
  assert(!show.active.materials && !show.active.optics);
  assert.equal(Bodies.key[moon], moonKey);
  assert.notDeepEqual(Bodies.flora_latent.slice(moon * 4, moon * 4 + 4), latent.slice(moon * 4, moon * 4 + 4));
  assert.deepEqual(Bodies.flora_latent.slice(0, moon * 4), latent.slice(0, moon * 4));
  assert.deepEqual(Bodies.flora_latent.slice(moon * 4 + 4), latent.slice(moon * 4 + 4));
  await checkUpload();
  assert.equal(engine.soundDNA(prog.tables).surf, original.surf);
  Bodies.bio_seed[moon] = moonKey;
  // A simulation consumer can refresh the habitat before the next draw.
  // Its read must not consume the renderer's pending upload.
  assert.equal(actions.sync_biospheres(), 1);
  show.frame(dawn.view, 0);
  assert.deepEqual(Bodies.flora_latent, latent);
  await checkUpload();

  Bodies.bio_seed[moon] = replacement;
  assert.equal(actions.sync_biospheres(), 1);
  Bodies.bio_seed[moon] = moonKey;
  show.frame(dawn.view, 0);
  assert.deepEqual(Bodies.flora_latent, latent, "Rollback before draw left stale habitat data");
  assert.equal(actions.sync_biospheres(), 0);
  await checkUpload();
  assert(atlas.equals(await bytes(terrain)));

  // A remote fungal world can lose its spore front without changing
  // the exposed solvent or the composition of its atmosphere.
  actions.visit(-23, 0, 0, 0);
  assert.equal(Bodies.weather_kind[0], 5);
  const chemistry = [Bodies.liquid[0], Bodies.pressure_bar[0], Bodies.cloud_cover[0]];
  const fungus = Bodies.bio_seed[0];
  Bodies.bio_seed[0] = 0;
  assert.equal(actions.sync_biospheres(), 1);
  assert.notEqual(Bodies.weather_kind[0], 5);
  assert.deepEqual([Bodies.liquid[0], Bodies.pressure_bar[0], Bodies.cloud_cover[0]], chemistry);
  Bodies.bio_seed[0] = fungus;
  assert.equal(actions.sync_biospheres(), 1);
  assert.equal(Bodies.weather_kind[0], 5);
  show.frame(dawn.view, 0);
  await checkUpload();
  console.log("PASS 27 default seeds, live local and remote changes, rollback, spores, ambient audio, 1024 heights, full GPU body table and terrain atlas");
} finally {
  const leaks = await dawn.close();
  console.log("leaks", leaks, "GPU errors", dawn.gpuErrors);
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0]);
}
