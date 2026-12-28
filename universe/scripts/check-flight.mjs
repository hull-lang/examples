// Exercise the real Wasm entry, generated table accessors and cockpit controls in Node.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { loadEngine } from "./load-engine.mjs";
import { checkCruise } from "./check-cruise.mjs";
import { checkSound } from "./check-observers.mjs";
import { checkWorlds } from "./check-worlds.mjs";

const engine = await loadEngine();
const { createProgram, HULL_TUNE_SPACES, encodeAddress, encodePoseAddress, readAddress, readPoseAddress, applyResolvedAddress, resolveHomeSeed, pickHomeAddress, resolveInitialAddress, instruments, systemName, connectControls, inspectChartNode, pickChartNode } = engine;
const prog = await createProgram();
const { actions, tables } = prog;
const { Orbits, Flight: f, Helm: h, System: s, Bodies: b, Patches: p, ChartNodes: nodes, MapState: map } = tables;
const dt = 1 / 120;
function advance(seconds) {
  for (let i = 0; i < Math.round(seconds / dt); i++) actions.step(dt);
}
const dot = (v, w) => v[0] * w[0] + v[1] * w[1] + v[2] * w[2];

function checkFrame() {
  const n = f.normal;
  const j = f.home[0];
  for (let k = 24; k < 24 + s.star_count[0]; k++) {
    const r = b.radius[j] + f.height[0];
    const dist = Math.hypot(...[0, 1, 2].map(i => b.pos[j * 4 + i] - b.pos[k * 4 + i] + r * n[i]));
    assert(dist >= 1.06 * b.radius[k] - 0.001, `Crossed star ${k} at ${dist / b.radius[k]} radii`);
  }
  if (instruments(prog).mode === "Transfer") {
    const r = b.radius[j] + f.height[0];
    for (let k = 0; k < 24; k++) {
      if (k === j || !b.radius[k]) continue;
      const dist = Math.hypot(...[0, 1, 2].map(i => b.pos[j * 4 + i] - b.pos[k * 4 + i] + r * n[i]));
      assert(dist > b.radius[k], "Transfer inside body " + k);
    }
  }
  const bed = j >= 24 ? 0 : actions.surface_height(j, n[0], n[1], n[2]);
  const lava = b.lava_flag[j] > 0;
  const ocean = b.ocean_flag[j] > 0 && !lava;
  const clearance = lava ? 0.014 : ocean ? 0.006 : 0.01;
  assert.equal(f.seabed[0], bed);
  assert.equal(f.altitude[0], Math.fround(f.height[0] - bed));
  const giant = b.climate[j] === 7;
  if (j >= 24) {
    assert.equal(b.climate[j], 8);
    assert(j < 24 + s.star_count[0] && b.radius[j] > 0);
    assert(f.height[0] >= Math.fround(Math.fround(0.06) * b.radius[j]), "Inside thermal shell");
    assert.equal(p.len, 0);
  } else if (giant) {
    assert.equal(bed, 0);
    assert(f.height[0] > -2, "Beyond pressure turnback");
    assert.equal(p.len, 0, "Terrain patches on a gas giant");
  } else {
    assert(f.height[0] >= Math.fround((lava ? Math.max(bed, 0) : bed) + Math.fround(clearance)));
    assert(p.len > 0 && p.len <= 1024);
  }
  assert.equal(f.water_depth[0], ocean ? Math.max(0, Math.fround(f.wave_h[0] - f.height[0])) : 0);
  if (!ocean || f.height[0] > f.wave_h[0] + 0.002) assert.equal(f.submerged[0], 0);
  if (f.water_depth[0] >= 0.007) assert.equal(f.submerged[0], 1);
  assert(Number.isFinite(f.speed[0]));
  const mode = instruments(prog).mode;
  if (mode !== "Manual" && f.free_cam[0] === 0) {
    assert(f.speed[0] >= 0);
    // Canyon and reef legs bank into turns and level out on climb.
    if (j < 24 && ["Skim", "Dive", "Climb"].includes(mode)) assert(Math.abs(f.roll[0]) <= 0.31);
    else assert.equal(f.roll[0], 0);
    assert(dot(f.up, n) >= -0.00001, "Inverted local horizon");
    assert(Math.abs(dot(f.right, n) - Math.sin(f.roll[0]) * Math.cos(f.pitch[0])) < 0.00001, "Incorrect bank");
    assert(Math.abs(dot(f.up, n) - Math.cos(f.roll[0]) * Math.cos(f.pitch[0])) < 0.00001, "Incorrect pitch");
  }
  for (const v of [n, f.tangent, f.up, f.forward, f.right, f.sun, f.sun2]) {
    assert(Math.abs(dot(v, v) - 1) < 0.00001, "Non-unit flight axis");
  }
  assert(Math.abs(dot(f.forward, f.up)) < 0.00001);
  assert(Math.abs(dot(f.right, f.forward)) < 0.00001);
  assert(Math.abs(dot(f.right, f.up)) < 0.00001);
}

actions.reset();
assert.equal(instruments(prog).name, "Meridian-1");
assert(instruments(prog).biome.startsWith("Oceanic fjord"));
assert.equal(s.star_count[0], 2, "Origin system should have binary companion star");
assert(b.density[0] > 0 && f.height[0] < 0.35 && f.seabed[0] < -0.05);
const resetHash = actions.hull_slab_hash();
checkWorlds(prog);
assert.equal(actions.hull_slab_hash(), resetHash);
await checkSound(engine, prog);
assert.equal(actions.hull_slab_hash(), resetHash);
const slab = new Uint8Array(prog.memory.buffer);
const initial = slab.slice();

// A batched approach must leave the entire simulation byte-identical
// to an exhaustive survey at the crossing epoch. Include a retarget,
// variable tick lengths and a large clock with a nonzero residual.
const viewCounts = new Set();
for (let x = 1; x <= 36; x++) {
  actions.reset();
  f.time[0] = 1831.5 * x;
  const step = x % 3 ? dt : 2 * dt;
  actions.jump_to(x, -x, 10, x % 3);
  const cross = Math.max(0.8, h.drive_s[0] - 1.15);
  h.drive[0] = cross - 68.5 * step;
  for (let i = 0; i < 68; i++) {
    if (x === 17 && i === 62) {
      actions.jump_to(-32, 7, 5, 2);
      h.drive_s[0] = cross + 1.15;
    }
    actions.step(step);
    assert.equal(s.sx[0], 0);
    assert.equal(f.home[0], 0);
  }
  const view = tables.Vista;
  assert.equal(view.len, 1);
  if (x !== 17) {
    assert.equal(view.tested[0], view.candidates[0]);
    viewCounts.add(view.tested[0]);
  }
  const before = slab.slice();
  actions.step(step);
  assert.equal(s.sx[0], x === 17 ? -32 : x);
  const predicted = slab.slice();
  slab.set(before);
  view.tested[0] = 0;
  actions.step(step);
  assert.deepEqual(slab, predicted);
}
assert(viewCounts.has(128) && viewCounts.has(320));
actions.reset();
assert.deepEqual(slab, initial);
console.log("Verified byte-identical departure surveys and exact hyperdrive handoffs");
const checkpoint = slab.slice();
function skimReplay() {
  actions.toggle_tour();
  advance(2);
  return actions.hull_slab_hash();
}
const guided = skimReplay();
const replay = slab.slice();
slab.set(checkpoint);
assert.equal(skimReplay(), guided);
assert.deepEqual(slab, replay);
actions.reset();
assert.equal(actions.hull_slab_hash(), resetHash);
assert.deepEqual(slab, initial);
console.log("Verified arrival-glide pilot state, bit-exact replay and reset");
assert.equal(Orbits.layout, "aosoa4");
assert.equal(Orbits.blockStride, 96);
assert.deepEqual(readAddress(""), [0, 0, 0, 0]);
for (const bad of ["?w=", "?w=bad", "?w=AAAAAAA", "?w=AAAA!", "#sector=0,0,0&planet=1", "?sector=0,0,0", "?w=" + encodeAddress(0, 0, 0, 0).slice(3) + "A"]) {
  assert.equal(readAddress(bad), undefined, "Accepted invalid address: " + bad);
}
// Flip one char in a valid token to verify checksum rejection.
const validOrigin = encodeAddress(0, 0, 0, 0);
assert.equal(readAddress(validOrigin.slice(0, -1) + (validOrigin.endsWith("A") ? "B" : "A")), undefined);
// Every documented ?w= bookmark in both READMEs must decode cleanly.
for (const doc of [new URL("../README.md", import.meta.url), new URL("../../README.md", import.meta.url)]) {
  const text = readFileSync(doc, "utf8");
  const matches = [...text.matchAll(/\?w=([A-Za-z0-9_-]+)/g)];
  assert(matches.length > 0, "Expected ?w= bookmarks in " + doc.pathname);
  for (const [, tok] of matches) {
    const parsed = readPoseAddress("?w=" + tok);
    assert(parsed, `Invalid README ?w= bookmark in ${doc.pathname}: ?w=${tok}`);
  }
}

// Every bit of every signed sector lane must affect the generated worlds.
const systems = new Set();
const addresses = [[0, 0, 0, 0], [-2147483648, 2147483647, -71234321, 1]];
for (let lane = 0; lane < 3; lane++) {
  for (let bit = 0; bit < 32; bit++) {
    const address = [0, 0, 0, 0];
    address[lane] = 1 << bit;
    addresses.push(address);
  }
}
const climates = new Set();
const counts = new Set();
for (const address of addresses) {
  actions.visit(...address);
  const data = instruments(prog);
  assert.deepEqual(readAddress(data.query), address);
  assert(data.count >= 3 && data.count <= 6);
  counts.add(data.count);
  systems.add([s.star[0], s.chart[0], ...b.key].join(","));
  for (let i = 0; i < 6; i++) {
    if (i < data.count) {
      climates.add(b.climate[i]);
      assert.equal(b.radius[i], actions.radius_km(b.key[i]));
      if (b.climate[i] === 7) {
        assert(b.radius[i] >= 650 && b.radius[i] <= 1100);
        if (b.density[i] > 0) {
          assert(b.density[i] > 1 && b.outer[i] <= b.roche_km[i] / b.physical_radius_km[i] + 1e-6);
          assert(b.equilibrium_k[i] < 170 && b.hill_km[i] > 12 * b.roche_km[i]);
        }
        assert.equal(b.liquid[i] + b.flora_kind[i], 0);
        assert(b.radius[i + 16] > 0, "Giant missing a second moon");
      } else {
        assert(b.radius[i] >= 210 && b.radius[i] <= 375);
      }
      for (const moon of [i + 8, i + 16]) {
        if (b.radius[moon] === 0) continue;
        assert.equal(b.radius[moon], actions.radius_km(b.key[moon]));
        assert.equal(b.climate[moon], actions.biome(b.key[moon]));
        assert.equal(b.liquid[moon], actions.liquid_kind(b.key[moon]));
        assert([1, 2, 3, 5].includes(b.climate[moon]));
        if (b.climate[moon] === 3) assert(b.pressure_bar[moon] > 0.003 && b.liquid[moon] === 0);
      }
      if (b.climate[i] === 5) {
        assert.equal(b.ocean_flag[i] + b.flora_kind[i] + b.cloud_cover[i] + b.weather_kind[i], 0);
      }
      assert.equal(b.key[i], actions.planet_key((address[0] + 5403048) | 0, address[1], address[2], i) >>> 0);
      assert.equal(b.climate[i], actions.biome(b.key[i]));
      assert(b.radius[i + 8] > 0 && b.radius[i + 8] < b.radius[i]);
      assert(b.outer[i] > b.inner[i] && b.inner[i] > 1);
    } else {
      assert.equal(b.radius[i] + b.radius[i + 8] + b.radius[i + 16], 0);
    }
  }
  const old = actions.hull_slab_hash();
  checkFrame();
  advance(0.25);
  actions.visit(...readAddress(data.query));
  assert.equal(actions.hull_slab_hash(), old);
}
assert.equal(systems.size, addresses.length);
assert.deepEqual([...climates].sort(), [0, 1, 2, 3, 4, 5, 6, 7]);
assert.equal(counts.size, 4);

const space = HULL_TUNE_SPACES.orbit_step;
let golden, schedules = 0;
for (const tile of space.tiles) {
  for (const unroll of space.unrolls) {
    actions.reset();
    prog.setTuneConfig("orbit_step", tile, unroll);
    const before = Orbits.get_mean(0);
    advance(1.5);
    assert.notEqual(Orbits.get_mean(0), before);
    const bytes = new Uint8Array(prog.memory.buffer).slice();
    golden ??= bytes;
    assert.deepEqual(bytes, golden);
    schedules++;
  }
}
console.log("Replayed", systems.size, "sector addresses and", schedules, "byte-identical SIMD schedules");

actions.reset();
actions.toggle_tour();
const modes = new Set();
const regimes = new Set();
let jumps = 0;
let hottest = 0;
let peakBank = 0;
for (let i = 0; i < 120 * 84; i++) {
  const star = s.star[0];
  const heading = f.forward.slice();
  const bank = f.roll[0];
  actions.step(dt);
  peakBank = Math.max(peakBank, Math.abs(f.roll[0]));
  assert(Math.abs(f.roll[0] - bank) < dt * 0.8, "Discontinuous bank");
  assert.equal(f.free_cam[0], 0, "Grand tour must preserve local horizon frame");
  checkFrame();
  const state = instruments(prog);
  if (i === 120 * 75 - 1) {
    assert.equal(state.mode, "Skim");
    assert(f.altitude[0] < 1);
  }
  modes.add(state.mode);
  regimes.add(state.regime);
  if (s.star[0] !== star) {
    jumps++;
    assert.equal(f.warp[0], 1, "Unmasked jump");
  } else {
    assert(dot(heading, f.forward) > 0.999, "Discontinuous tour heading");
  }
  hottest = Math.max(hottest, f.heat[0]);
}
assert.equal(jumps, 1);
assert(peakBank > 0.01, "Pilot did not bank through the fjord");
assert.equal(h.tour[0], 1);
assert.equal(instruments(prog).mode, "Climb");
assert.deepEqual([...modes], ["Skim", "Climb", "Orbit", "Descent"]);
assert.deepEqual([...regimes], ["Surface", "Atmo", "Orbit", "Warp"]);
assert(hottest > 0.5);
console.log("Tour", [...modes], [...regimes], instruments(prog).query);
actions.reset();
assert.equal(actions.hull_slab_hash(), resetHash);

// Long-range descent follows an altitude curve. Mountains far below the
// ship used to perturb its vertical speed by tens of km/s in a single tick.
let speedDelta = 0;
for (let x = 0; x < 20; x++) {
  actions.visit(x, 0, 0, 0);
  actions.toggle_tour();
  for (let i = 0; i < 120 * 84; i++) {
    const speed = f.speed[0];
    actions.step(dt);
    if (i === 120 * 75 - 1) assert.equal(instruments(prog).mode, "Skim");
    if (f.warp[0] === 0 && f.height[0] < 70) {
      speedDelta = Math.max(speedDelta, Math.abs(f.speed[0] - speed));
    }
  }
  assert.equal(instruments(prog).mode, "Climb");
  checkFrame();
}
assert(speedDelta < 1, "Unstable speed during atmospheric flight");
console.log("Maximum speed change below 70 km in 20 tours", speedDelta.toFixed(3), "km/s per tick");

actions.reset();
actions.orbit_land();
advance(5);
const elapsed = h.elapsed[0];
assert(instruments(prog).inProgress);
actions.orbit_land();
assert.equal(h.elapsed[0], elapsed);
actions.toggle_tour();
assert.equal(h.elapsed[0], elapsed);
advance(27.8);
assert.equal(instruments(prog).mode, "Orbit");
assert.equal(f.roll[0], 0);
actions.orbit_land();
assert.equal(instruments(prog).action, "Landing");
advance(32.8);
assert.equal(instruments(prog).action, "Orbit");
actions.take_control();
f.height[0] = 0.01;
actions.step(dt);
const beforeClimb = f.height[0];
actions.orbit_land();
actions.step(dt);
assert(Math.abs(f.height[0] - beforeClimb) < 0.001, "Climb jumped from low clearance");

let transfers = 0;
for (let x = 0; x < 12; x++) {
  actions.visit(x, -x, x * 1024, 0);
  for (let i = 1; i < s.planet_count[0]; i++) {
    if (b.climate[i - 1] === 7) {
      for (const bank of [8, 16]) {
        actions.select_target(1);
        assert.equal(f.target_id[0], i - 1 + bank);
      }
    }
    actions.select_target(1);
    assert.equal(f.target_id[0], i);
    actions.orbit_land();
    assert.equal(instruments(prog).mode, "Transfer");
    assert(h.transfer_s[0] >= 4.5 && h.transfer_s[0] <= 5.75);
    for (let t = 0; t <= Math.ceil(h.transfer_s[0] / dt); t++) {
      const previous = f.forward.slice();
      const height = f.height[0];
      actions.step(dt);
      if (t === 0 || instruments(prog).mode !== "Transfer") {
        assert(Math.abs(f.height[0] - height) < 0.001, "Transfer endpoint jumped by a metre");
      }
      assert(dot(previous, f.forward) > 0.996, "Discontinuous transfer heading");
      checkFrame();
    }
    assert.equal(f.home[0], i);
    assert.equal(instruments(prog).action, b.climate[i] === 7 ? "Skim" : "Land");
    assert(dot(f.normal, f.forward) < -0.95);
    actions.orbit_land();
    advance(32.8);
    if (b.climate[i] === 7) assert(Math.abs(f.height[0] - 12) < 0.01, "Missed giant cloud tops");
    else assert(f.height[0] - Math.max(0, f.seabed[0]) < 1, "Skim more than a kilometre above land or sea");
    checkFrame();
    transfers++;
  }
}
console.log("Verified", transfers, "planet transfers and descents");

// A moon can be closer than the giant at the end of a climb. The first
// manual tick must keep the same target, field of view and flight path.
for (const [sector, slot] of [[0, 3], [-20, 4], [2, 2]]) {
  actions.visit(sector, 0, 0, slot);
  actions.orbit_land();
  advance(32.8);
  assert.equal(instruments(prog).mode, "Orbit");
  assert.equal(b.climate[slot], 7);
  const height = f.height[0];
  actions.take_control();
  h.throttle[0] = 0.37;
  h.strafe[0] = 0.185;
  for (let i = 0; i < 360; i++) {
    const focal = f.focal[0];
    actions.step(dt);
    assert.equal(f.home[0], slot, "Distant moon captured the giant approach");
    assert.equal(f.target_id[0], slot);
    assert(Math.abs(f.focal[0] - focal) < 0.003, "Lens snapped during manual takeover");
    checkFrame();
  }
  assert(f.height[0] < height * 0.85);
}
console.log("Verified manual takeover on three giant approaches");

// Fly from a giant to both of its moons, then return to the cloud deck.
actions.visit(0, 0, 0, 3);
for (const [slot, suffix] of [[11, "a"], [19, "b"], [3, ""]]) {
  actions.select_moon();
  assert.equal(f.target_id[0], slot);
  assert.equal(instruments(prog).targetName, "Meridian-4" + suffix);
  assert.equal(instruments(prog).targetKind, suffix ? "Moon" : "Planet");
  assert.equal(instruments(prog).moonCount, 2);
  assert.equal(instruments(prog).action, "Fly to");
  actions.orbit_land();
  actions.select_moon();
  assert.equal(f.target_id[0], slot, "Retargeted an active transfer");
  assert(h.transfer_s[0] >= 4.5 && h.transfer_s[0] <= 5.75);
  for (let tick = 0; tick <= Math.ceil(h.transfer_s[0] / dt); tick++) {
    const before = f.forward.slice();
    actions.step(dt);
    checkFrame();
    assert(dot(before, f.forward) > 0.996, "Discontinuous lunar transfer");
  }
  assert.equal(f.home[0], slot);
  assert.equal(instruments(prog).action, suffix ? "Land" : "Skim");
  actions.orbit_land();
  advance(32.8);
  checkFrame();
  assert.equal(instruments(prog).mode, "Skim");
  assert.equal(instruments(prog).name, "Meridian-4" + suffix);
  assert.deepEqual(readAddress(instruments(prog).query), [0, 0, 0, slot]);
  if (suffix) assert(f.height[0] - Math.max(0, f.seabed[0]) < 1);
}
actions.visit(0, 0, 0, 17);
assert.equal(f.home[0], 1, "Missing outer moon should resolve to its parent");
actions.select_moon();
assert.equal(f.target_id[0], 9);
actions.select_moon();
assert.equal(f.target_id[0], 1);
actions.set_map_open(1);
actions.jump_to(0, 0, 0, 11);
assert.equal(prog.tables.MapState.open[0], 0);
const moonDur = h.drive_s[0];
const moonAscent = h.ground_h[0];
assert(moonAscent > 0.8 && moonDur >= 3.1 && moonDur <= 3.5, "Surface-to-moon jump should lift off then pace smoothly (~3.3s)");
advance(moonAscent + 0.28);
const moonDirection = [0, 1, 2].map(k =>
  b.pos[11 * 4 + k] - b.pos[4 + k] - (b.radius[1] + f.height[0]) * f.normal[k]);
assert(dot(f.forward, moonDirection) / Math.hypot(...moonDirection) > 0.999);
advance(moonDur);
assert.equal(instruments(prog).query, encodeAddress(0, 0, 0, 11));
assert.equal(instruments(prog).mode, "Orbit");
assert(Math.abs(f.height[0] / b.radius[11] - 2.3) < 0.0001);
console.log("Verified moon selection, transfers, landing, links and exact lunar warp");

const radii = [2600, 4800, 6200, 7600, 9000, 14000, 36000, 24000, 960, 420];
for (const [spectral, radius] of radii.entries()) assert.equal(actions.star_radius_km(spectral), radius);
// Test every bearing, including wide detached binary spacing and L1 physics.
let pairs = 0, spilling = 0, detached = 0;
for (let x = 0; x < 1024; x++) {
  actions.visit(x, 0, 0, 24);
  assert([1, 2].includes(s.star_count[0]) && b.radius[26] === 0);
  if (s.star_count[0] > 1) {
    // Independently check the force at L1 and both photospheric axes
    // in double precision, including compact-object mass and tidal offset.
    const mass = r => r === 420 ? 1.43 : r === 960 ? 0.71 : 0.45 + r * 0.000325;
    const fraction = mass(b.radius[25]) / (mass(b.radius[24]) + mass(b.radius[25]));
    const l1 = s.l1[0];
    const force = fraction / (1 - l1) ** 2 - (1 - fraction) / l1 ** 2 + l1 - fraction;
    assert(Math.abs(force) < 0.00001, "Unbalanced L1 at " + x);
    const separation = Math.hypot(...s.sun2_pos.slice(0, 3));
    assert(separation >= Math.max(68000, 6.5 * (b.radius[24] + b.radius[25])) - 1, "Binary too close at " + x);
    for (const [slot, lobe] of [[24, s.lobe_a], [25, s.lobe_b]]) {
      const m = slot === 24 ? 1 - fraction : fraction;
      const saddle = slot === 24 ? l1 : 1 - l1;
      const radius = b.radius[slot] / separation;
      const [stretch, offset, fill] = lobe;
      const potential = (u, v) => m / Math.hypot(u, v) + (1 - m) / Math.hypot(1 - u, v) + 0.5 * (u - 1 + m) ** 2;
      const critical = potential(saddle, 0);
      const target = Math.max(critical, potential(0, radius));
      assert((stretch + offset) * radius < saddle);
      assert(Math.abs(potential(0, 1.3 * radius / fill) - critical) < 0.00025);
      for (const side of [-1, 1]) {
        assert(Math.abs(potential((offset + side * stretch) * radius, 0) - target) < 0.00001 * Math.max(1, target));
      }
    }
    if (Math.max(s.lobe_a[2], s.lobe_b[2]) > 1) spilling++;
    else detached++;
  } else {
    assert.equal(s.l1[0] + s.lobe_a[2] + s.lobe_b[2], 0);
  }
  for (let j = 24; j < 24 + s.star_count[0]; j++) {
    for (let k = 24; k < 24 + s.star_count[0]; k++) {
      if (j === k) continue;
      const d = Math.hypot(...[0, 1, 2].map(i => b.pos[4 * j + i] - b.pos[4 * k + i]));
      assert(d - 2.15 * b.radius[j] > 1.32 * b.radius[k], `Overlapping stellar orbit in sector ${x}`);
      pairs++;
    }
  }
}
assert(pairs / 2048 > 0.16 && pairs / 2048 < 0.24 && spilling === 0 && detached > 0);
console.log("Stellar parking clearance and wide detached binary geometry", { pairs, spilling, detached });
actions.reset();
actions.jump_to(773, 0, 0, 24);
assert(h.ground_h[0] > 0.8, "Surface jump should include liftoff ascent");
const starTicks = Math.ceil((h.drive_s[0] + 0.25) * 120);
for (let tick = 0; tick < starTicks; tick++) {
  actions.step(dt);
  if (tick === 40) {
    assert.equal(f.warp[0], 0, "Warp streaks must stay off during surface liftoff");
    assert.equal(actions.system_pips(), 0, "System pips must hide during FTL drive");
  }
  checkFrame();
}
assert.equal(instruments(prog).query, encodeAddress(773, 0, 0, 24));
assert(Math.abs(f.height[0] / b.radius[24] - 1.15) < 0.0001);
for (const x of [0, 2]) {
  actions.visit(x, 0, 0, 0);
  const centres = [[0, 0, 0], s.sun2_pos];
  for (let i = 0; i < s.star_count[0]; i++) {
    const slot = 24 + i;
    const radius = b.radius[slot];
    assert.equal(radius, radii[[s.spectral, s.spectral2][i][0]]);
    assert.deepEqual([...b.pos.slice(slot * 4, slot * 4 + 3)], [...centres[i].slice(0, 3)]);
    if (i === 0) for (let k = 0; k < s.star_count[0]; k++) actions.select_target(-1);
    else actions.select_target(1);
    assert.equal(f.target_id[0], slot);
    const target = instruments(prog);
    assert.equal(target.targetKind, "Star");
    assert.equal(target.targetName, (x === 0 ? "Meridian " : "HD-9266 Draumorion ") + "ABC"[i]);
    assert.equal(target.count, s.star_count[0]);
    assert.equal(target.moonCount, 0);
    actions.orbit_land();
    assert(h.transfer_s[0] >= 4.5 && h.transfer_s[0] <= 5.75);
    for (let k = 0; k <= Math.ceil(h.transfer_s[0] / dt); k++) {
      const prior = f.forward.slice();
      const height = f.height[0];
      actions.step(dt);
      if (k === 0 || instruments(prog).mode !== "Transfer") assert(Math.abs(height - f.height[0]) < 0.001, "Stellar endpoint jumped by a metre");
      assert(dot(prior, f.forward) > 0.996, "Discontinuous stellar transfer");
      checkFrame();
    }
    assert.equal(f.home[0], slot);
    assert.equal(instruments(prog).action, "Skim");
    actions.orbit_land();
    advance(6.1);
    assert.equal(instruments(prog).regime, "Corona");
    assert.deepEqual(readAddress(instruments(prog).query), [x, 0, 0, slot]);
    assert(f.heat[0] > 0.9 && Math.abs(f.height[0] / radius - 0.068) < 0.001);
    checkFrame();
    actions.orbit_land();
    advance(6.1);
    assert.equal(instruments(prog).mode, "Orbit");
    assert(f.heat[0] < 0.01);
  }
}
for (const slot of [24, 25]) {
  for (const descend of [false, true]) {
    // Sector 121 has a wide detached binary (M dwarf + A companion).
    actions.visit(121, 0, 0, slot);
    const r = b.radius[slot];
    actions.take_control();
    f.height[0] = r * 0.35;
    f.forward.set(descend ? f.tangent : f.normal.map(v => -v));
    f.up.set(descend ? f.normal : f.tangent);
    h.throttle[0] = descend ? 0 : 1;
    h.lift[0] = descend ? -1 : 0;
    h.boost[0] = Number(!descend);
    f.speed[0] = 0;
    let minimum = Infinity, peakHeat = 0;
    for (let i = 0; i < 1440; i++) {
      const gap = f.height[0] - 0.06 * r;
      const home = f.home[0];
      actions.step(dt);
      assert.equal(f.home[0], slot);
      if (f.home[0] === slot && home === slot) {
        assert(f.height[0] - 0.06 * r >= gap * (1 - 1.51 * dt) - 0.0001, "Abrupt stellar braking");
        minimum = Math.min(minimum, f.height[0] / r);
        peakHeat = Math.max(peakHeat, f.heat[0]);
      }
      checkFrame();
    }
    assert(minimum < (descend ? 0.061 : 0.08) && peakHeat > 0.99);
    if (descend) assert(f.heat[0] > 0.99);
    else assert(f.heat[0] < 0.02, "Ship failed to cool on exit");
  }
}
console.log("Verified binary transfers, thermal skims, boost, vertical descent, cooling and links");

// Test i32 wrap in both directions, independently of the current solar phase.
for (let lane = 0; lane < 3; lane++) {
  for (const sign of [-1, 1]) {
    const edge = [0, 0, 0, 0];
    edge[lane] = sign > 0 ? 2147483647 : -2147483648;
    actions.visit(...edge);
    f.forward.fill(0);
    f.forward[lane] = sign;
    actions.jump();
    advance(2.5);
    assert.equal([s.sx[0], s.sy[0], s.sz[0]][lane], sign > 0 ? -2147483648 : 2147483647);
  }
}

// Exercise face joins, the largest visible cap at maximum detail and the
// smallest world. The queue used to exhaust its slots looking straight down.
actions.reset();
b.radius[0] = 215;
f.pitch[0] = -1.48;
f.height[0] = 5;
let busiest = 0;
for (const side of [-1, 1]) {
  for (let i = 0; i <= 256; i++) {
    const offset = i / 256;
    const inv = 1 / Math.hypot(1, 1, offset);
    f.normal.set([side * inv, inv * offset, inv]);
    actions.update_patches();
    busiest = Math.max(busiest, p.len);
    assert(p.len < 1024);
    const occupied = new Set();
    let end = 0;
    for (let row = 0; row < p.len; row++) {
      const lod = p.lod[row];
      const size = 2 ** (1 - lod);
      const u = p.u0[row], v = p.v0[row];
      const x = (u + 1) * 2048, y = (v + 1) * 2048;
      let code = p.face[row] << 24;
      for (let bit = 0; bit < 12; bit++) {
        code |= ((x >> bit) & 1) << (2 * bit);
        code |= ((y >> bit) & 1) << (2 * bit + 1);
      }
      assert.equal(p.morton[row], code);
      assert(code >= end, "Unsorted or overlapping Morton intervals");
      end = code + 4 ** (12 - lod);
      assert.equal(p.size[row], size);
      assert(Number.isInteger((u + 1) / size) && Number.isInteger((v + 1) / size));
      const id = [p.face[row], u, v, lod].join(",");
      assert(!occupied.has(id));
      occupied.add(id);
      if (lod === 11) continue;
      const args = [p.face[row], u + size / 2, v + size / 2];
      const range = 215 * Math.hypot(
        actions.cube_dir_x(...args) - f.normal[0], actions.cube_dir_y(...args) - f.normal[1],
        actions.cube_dir_z(...args) - f.normal[2],
      );
      assert(range / p.span[row] >= 2.8599, "A required child split was dropped");
    }
  }
}
// Looking straight down keeps the entire cap visible. Check atlas
// capacity through both blends on moons and rocky planets.
for (const radius of [36, 130, 210, 295, 375]) {
  b.radius[0] = radius;
  for (let i = 0; i <= 32; i++) {
    const t = i / 32;
    const inv = 1 / Math.hypot(1, t, t);
    f.normal.set([inv, t * inv, t * inv]);
    f.forward.set(f.normal.map(x => -x));
    for (const height of [12, 15, 17, 17.5, 18, 20, 24, 36, 54, 72]) {
      f.height[0] = height;
      actions.update_patches();
      busiest = Math.max(busiest, p.len);
      assert(p.len > 0 && p.len < 1024, "Descent exhausted the patch atlas");
    }
  }
}
console.log("Cube edges, corners and descent", busiest, "of 1024 slots");

actions.reset();
actions.set_map_open(1);
assert.equal(nodes.len, 3121, "Chart ellipsoid must hold exactly 3,121 real sectors");
assert.equal(nodes.sx.slice(0, nodes.len).filter((x, i) =>
  5 * (x * x + nodes.sz[i] ** 2) + 12 * nodes.sy[i] ** 2 <= 550).length, 3121, "Incomplete chart ellipsoid");
assert(nodes.alpha.filter(a => a > 0).length > 2000);
assert.equal(new Set(Array.from({ length: nodes.len }, (_, i) => inspectChartNode(prog, i).starName)).size, nodes.len);
// The phonetic stem and catalogue occupy independent bit ranges.
for (const [count, stride] of [[2 ** 20, 1], [4096, 2 ** 20]]) {
  const labels = new Set();
  for (let i = 0; i < count; i++) labels.add(systemName(i * stride, 1, 0, 0));
  assert.equal(labels.size, count, "Ambiguous stellar designation");
}
assert.equal(map.selected_idx[0], 0);
assert.equal(map.current_idx[0], 0);
assert.equal(instruments(prog).regime, "Galaxy Map");
assert(inspectChartNode(prog, 0).isCurrent);
for (const idx of [-1, nodes.len, 1.5, NaN]) assert.equal(inspectChartNode(prog, idx), undefined);
const chart = Array.from({ length: nodes.len }, (_, idx) => inspectChartNode(prog, idx));
assert.equal(new Set(chart.map(item => [item.sx, item.sy, item.sz].join())).size, nodes.len);
assert(new Set(chart.map(item => item.spectral)).size >= 7);
assert(chart.some(item => item.starCount === 2), "Expected binary star systems in galaxy chart");
actions.visit(2, 0, 0, 0);
assert.equal(inspectChartNode(prog, 0).starCount, 2);
assert.equal(s.star_count[0], 2);
assert(s.power2[0] > 0 && dot(f.sun, f.sun2) < 0.9999);
assert(instruments(prog).starSummary.includes("Binary"));
checkFrame();
for (const item of chart.slice(0, 48)) {
  actions.visit(item.sx, item.sy, item.sz, item.planets.length - 1);
  const data = instruments(prog);
  assert.equal(data.count, item.planets.length);
  assert.equal(s.star_count[0], item.starCount);
  assert.equal(data.name, item.planets.at(-1).name);
  for (const pl of item.planets) {
    const pk = actions.planet_key((item.sx + 5403048) | 0, item.sy, item.sz, pl.slot) >>> 0;
    const geology = actions.biome(pk);
    const liquid = actions.liquid_kind(pk);
    assert.equal(pk, b.key[pl.slot]);
    assert.equal((actions.chart_dna(0, pl.slot) >> 6) & 1, Number(b.density[pl.slot] > 0));
    if (b.density[pl.slot]) assert(b.hill_km[pl.slot] > 12 * b.roche_km[pl.slot]);
    assert.equal(liquid === 4, b.lava_flag[pl.slot] === 1);
    assert.equal(liquid !== 0 && liquid !== 4, b.ocean_flag[pl.slot] === 1 && b.lava_flag[pl.slot] !== 1);
    assert.deepEqual(Object.keys(pl), ["slot", "name", "au", "orbitLabel"]);
    assert(Math.abs(pl.au - b.orbit_au[pl.slot]) < 0.0001, "Chart AU mismatch");
    assert.match(pl.orbitLabel, /^[\d.]+ AU$/);
  }
  assert.equal(data.biome.split(" · ")[0], ["Oceanic fjord", "Glacial peaks", "Volcanic caldera", "Terraced mesas",
    "Karst spires", "Cratered highlands", "Tropical archipelago", (b.key[f.home[0]] & 3) === 1 ? "Ice giant" : "Gas giant"][b.climate[f.home[0]]]);
}
actions.set_map_open(1);
// Follow each visible address through a frame rebase, including i32 wrap.
// No previously invisible row may jump above 3% within a single tick.
const chartPoint = i => ["x", "y", "z"].map((axis, k) =>
  (((nodes["s" + axis][i] - map["c" + axis][0]) | 0) + nodes["sub_" + axis][i] - map.offset[k]) * [1.18, 0.76, 1.18][k]);
const chartPositions = () => {
  const rows = new Map();
  for (let i = 0; i < nodes.len; i++) {
    const address = [nodes.sx[i], nodes.sy[i], nodes.sz[i]].join();
    const [x, y, z] = chartPoint(i);
    rows.set(address, {
      x, y, z,
      alpha: nodes.alpha[i],
    });
  }
  assert.equal(rows.size, nodes.len);
  return rows;
};
for (const origin of [[0, 0, 0], [-52, 0, -18], [2147483647, -2147483648, 2147483647]]) {
  actions.populate_chart(...origin);
  let previous = chartPositions();
  const focused = previous.get(origin.join());
  assert(Math.hypot(focused.x, focused.y, focused.z) < 1e-6);
  for (let t = 0; t < 120; t++) {
    actions.move_chart(dt, -dt, dt);
    const current = chartPositions();
    for (const [address, now] of current) {
      const pre = previous.get(address);
      if (pre) {
        assert(Math.abs(now.x - pre.x + dt * 1.18) < 0.000002);
        assert(Math.abs(now.y - pre.y - dt * 0.76) < 0.000002);
        assert(Math.abs(now.z - pre.z + dt * 1.18) < 0.000002);
        assert(Math.abs(now.alpha - pre.alpha) < 0.04, "Abrupt chart fade at " + address);
      } else {
        assert.equal(now.alpha, 0, "Visible star popped in at " + address);
      }
    }
    for (const [address, pre] of previous) {
      if (!current.has(address)) assert.equal(pre.alpha, 0, "Visible star popped out at " + address);
    }
    previous = current;
  }
  assert.deepEqual(instruments(prog).mapCenter, [(origin[0] + 1) | 0, (origin[1] - 1) | 0, (origin[2] + 1) | 0]);
}
actions.populate_chart(2147483647, -2147483648, 2147483647);
actions.pan_chart(1, -1, 1);
assert.deepEqual(instruments(prog).mapCenter, [-2147483648, 2147483647, -2147483648]);
const farSystem = inspectChartNode(prog, 0);
const selected = farSystem.planets.at(-1);
actions.jump_to(farSystem.sx, farSystem.sy, farSystem.sz, selected.slot);
assert.equal(map.open[0], 0);
const farDur = h.drive_s[0];
const farAscent = h.ground_h[0];
assert(farDur >= 2.5 && farDur <= 3.5, "Warp duration must stay snappy and constant");
// Verify adjacent sector jump has the EXACT same duration as a cross-universe jump (never feels like loading).
const snapFar = slab.slice();
actions.jump_to((s.sx[0] + 1) | 0, s.sy[0], s.sz[0], 0);
const nearDur = h.drive_s[0];
assert(Math.abs(farDur - nearDur) < 0.0001, "Warp duration must be distance-independent");
slab.set(snapFar);
const farCross = Math.max(0.8, farDur - 1.15);
const farAlign = Math.min(farCross - 0.35, farAscent + (farAscent > 0 ? 0.25 : 0.45));
advance(farAlign + 0.05);
const direction = [-1.18, 0.76, -1.18];
assert(dot(f.forward, direction) / Math.hypot(...direction) > 0.9999);
assert.equal(actions.system_pips(), 0, "System pips must hide during FTL cruise");
advance(Math.max(0.15, farCross - farAlign - 0.12));
assert(f.supercruise[0] > 0.3 && f.warp_phase[0] > 0);
assert.equal(f.warp[0], 1);
advance(farDur - farCross + 0.25);
assert.equal(h.drive[0], 0);
assert.deepEqual(readAddress(instruments(prog).query), [-2147483648, 2147483647, -2147483648, selected.slot]);
assert.equal(instruments(prog).name, selected.name);
assert(Math.abs(selected.au - b.orbit_au[f.home[0]]) < 0.0001);
assert.equal(instruments(prog).mode, "Orbit");
assert(dot(f.forward, f.normal) < -0.90);
checkFrame();
console.log("Verified 3D star chart (" + nodes.len + " real stars), binary stars and exact signed-edge jump");

checkCruise(prog, engine);

// Verify unconstrained 360-degree pitch (ZERO invisible pitch walls in space!)
actions.reset();
f.height[0] = 80;
actions.take_control();
let sawInverted = false;
for (let i = 0; i < 60; i++) {
  h.tilt[0] += 0.08;
  actions.step(dt);
  checkFrame();
  if (dot(f.up, f.normal) < -0.5) sawInverted = true;
}
assert(sawInverted, "360-degree manual pitch hit a wall instead of looping smoothly");

// Probe the exact envelope and its monotonic interpolation between landmarks.
for (const [height, limit] of [[0.05, 0.14], [0.5, 0.38], [5, 1.6], [40, 18], [2200, 1400], [10000, 1400]]) {
  assert.equal(actions.speed_limit(height, 0), Math.fround(limit));
}
assert.equal(actions.speed_limit(0, 1), Math.fround(0.065));
let prior = 0;
for (let i = 0; i <= 3000; i++) {
  const cap = actions.speed_limit(0.001 * Math.exp(i / 200), 0);
  assert(cap >= prior && cap <= 1400, "Non-monotone speed envelope");
  prior = cap;
}

// Fly from space at full boost directly down at rock and a giant. Check
// clearance throughout the approach, before the emergency collision floor.
for (const slot of [2, 3]) {
  actions.visit(0, 0, 0, slot);
  const giant = slot === 3;
  assert.equal(b.climate[slot], giant ? 7 : 2);
  actions.take_control();
  f.height[0] = 2300;
  f.speed[0] = 1400;
  f.forward.set(f.normal.map(x => -x));
  f.up.set(f.tangent);
  h.throttle[0] = h.boost[0] = 1;
  let low = Infinity, slowest = Infinity, leveled = false;
  for (let i = 0; i < 40 * 120; i++) {
    actions.step(dt);
    checkFrame();
    if (f.home[0] !== slot) continue;
    const gap = f.height[0] - Math.max(f.seabed[0], 0);
    low = Math.min(gap, low);
    slowest = Math.min(slowest, Math.abs(f.speed[0]));
    if (gap < 2 && dot(f.normal, f.forward) > -0.1) leveled = true;
    assert(gap > (giant ? -2 : 0.016), "Impact during boosted descent");
  }
  assert(leveled && low < (giant ? 2 : 0.15));
  if (giant) assert(f.height[0] > low + 0.2, "Pressure failed to turn the ship back");
  else assert(slowest < 0.16, "Failed to brake over basalt");
  console.log("Full boost", giant ? "giant turnback" : "terrain flare", "minimum", low, "km");
}

// Check the actual rise over a 22 m transect first. A change to the
// height field must not turn these cliff approaches into flat runs.
for (const [sector, slot, minGrade, n] of [
  [0, 0, 2.7, [-0.8942482807, -0.1320163504, -0.4276583867]],
  [0, 0, 4.5, [-0.9163693377, 0.0416141051, 0.3981651708]],
  [0, 1, 6.6, [0.793345339, 0.269353643, 0.545941194]],
  [0, 2, 6.6, [-0.168324705, -0.985258537, 0.030535368]],
  [-189, 1, 6.0, [0.948433437, 0.305764583, 0.083558569]],
  [-170, 0, 7.4, [0.6490073368, 0.7477999781, -0.139945238]],
  [0, 11, 2.5, [0.737447255, 0.619917914, 0.26809201]],
  [0, 19, 5.5, [0.1202160457, -0.8183776127, -0.5619663561]],
]) {
  const len = Math.hypot(n[0], n[2]);
  const uphill = [-n[2] / len, 0, n[0] / len];
  const across = [uphill[2] * n[1], -len, -uphill[0] * n[1]];
  for (const direction of ["forward", "strafe"]) {
    actions.visit(sector, 0, 0, slot);
    actions.take_control();
    const bed = actions.surface_height(slot, ...n);
    if (minGrade === 2.7) assert(bed < -0.06, "Reef approach must start underwater");
    const angle = 0.022 / b.radius[slot];
    const next = n.map((v, i) => v * Math.cos(angle) + uphill[i] * Math.sin(angle));
    assert(actions.surface_height(slot, ...next) - bed > minGrade * 0.022);
    f.height[0] = bed + 0.06;
    f.normal.set(n);
    f.up.set(n);
    f.forward.set(direction === "strafe" ? across : uphill);
    f.tangent.set(f.forward);
    f.speed[0] = direction === "forward" ? 0.13 : 0;
    h.throttle[0] = direction === "forward" ? 1 : 0;
    h.boost[0] = Number(direction === "forward");
    h.strafe[0] = Number(direction === "strafe");
    actions.step(0);
    for (let tick = 0; tick < 720; tick++) {
      actions.step(dt);
      assert(f.altitude[0] > (bed < 0 ? 0.014 : 0.023), "Missed cliff on " + direction);
      assert.equal(f.home[0], slot);
    }
    assert(f.height[0] > bed + 0.1, "Stopped instead of clearing the slope");
    checkFrame();
  }
}
console.log("Verified forward and sideways clearance on 8 steep reef, mountain and lunar slopes");

// Verify solid moon collision & seamless gravity-well handoff (no phasing through moons!)
actions.reset();
actions.take_control();
const moonIdx = 8;
const moonRelX = b.pos[moonIdx * 4] - b.pos[0];
const moonRelY = b.pos[moonIdx * 4 + 1] - b.pos[1];
const moonRelZ = b.pos[moonIdx * 4 + 2] - b.pos[2];
const moonDist = Math.hypot(moonRelX, moonRelY, moonRelZ);
f.normal.set([moonRelX / moonDist, moonRelY / moonDist, moonRelZ / moonDist]);
f.height[0] = moonDist - b.radius[0] - b.radius[moonIdx] * 0.5;
actions.step(dt);
assert.equal(f.home[0], moonIdx, "Failed to hand off gravity/collision to moon");
assert.equal(f.target_id[0], moonIdx);
assert(f.height[0] >= 0.4, "Phased inside moon surface: height=" + f.height[0]);
console.log("Verified unconstrained 360° pitch loop and solid moon collision handoff");

actions.visit(32, -1, -7, 0);
assert(!instruments(prog).canDive);
const beforeDive = actions.hull_slab_hash();
actions.dive_ocean();
assert.equal(actions.hull_slab_hash(), beforeDive);
actions.reset();
actions.dive_ocean();
assert.equal(instruments(prog).mode, "Dive");
let splash = 0;
for (let i = 0; i < 660; i++) {
  actions.step(dt);
  checkFrame();
  splash = Math.max(splash, f.splash[0]);
  if (i >= 480) {
    const vertical = dot(f.velocity, f.normal);
    const horizontal = Math.sqrt(dot(f.velocity, f.velocity) - vertical * vertical);
    assert(Math.abs(horizontal - f.speed[0]) < 1e-6, "Lost a millimetre per second in the reef glide");
    assert(Math.hypot(...f.remainder) * b.radius[f.home[0]] < 0.0001);
  }
}
assert(splash > 0 && f.splash[0] < 0.01);
assert(f.height[0] < -0.04 && f.water_depth[0] > 0.04);
assert.equal(f.submerged[0], 1);
assert.equal(instruments(prog).altLabel, "Depth");
assert.equal(instruments(prog).regime, "Underwater");
console.log("Dove to", instruments(prog).altitude, "with", Math.round(f.altitude[0] * 1000), "m clearance");
actions.dive_ocean();
advance(1.5);
assert.equal(instruments(prog).mode, "Skim");
assert.equal(f.submerged[0], 0);
assert(f.height[0] > 0.2);
checkFrame();

// Use the cockpit's DOM. Node 22 can collect a target's earlier abort
// handlers while checkScout is awaiting, leaving keydown live after abort.
const { window } = new JSDOM();
const { document, Event, AbortController, HTMLButtonElement, HTMLInputElement } = window;
window.addEventListener("error", ({ error }) => queueMicrotask(() => { throw error; }));
const rect = { left: 30, top: 60, width: 1600, height: 900 };
const canvas = document.createElement("canvas");
Object.defineProperty(canvas, "clientHeight", { value: rect.height });
canvas.getBoundingClientRect = () => rect;
canvas.setPointerCapture = () => {};
const location = { search: encodeAddress(0, 0, 0, 0), hash: "", pathname: "/" };
Object.assign(globalThis, { window, document, location, HTMLButtonElement, HTMLInputElement });
const controller = new AbortController();
let refreshes = 0;
let audioUnlocks = 0;
const controls = connectControls(prog, canvas, controller.signal, assert.fail, assert.fail, () => { refreshes++; },
  (signal, source) => {
    assert.equal(signal, controller.signal);
    assert.equal(source, tables);
    assert(!signal.aborted);
    audioUnlocks++;
  });
const fire = (el, name, values) => el.dispatchEvent(Object.assign(new Event(name), values));
const down = (code) => fire(window, "keydown", { code });
const up = (code) => fire(window, "keyup", { code });
// Sim target/moon/tour/dive actions stay intact for headless routes & QA.
actions.select_moon();
assert.equal(f.target_id[0], 8);
actions.select_moon();
assert.equal(f.target_id[0], 16);
actions.select_moon();
assert.equal(f.target_id[0], 0);
for (const id of [25, 24, 19, 11, 3, 2, 1, 0]) {
  actions.select_target(-1);
  assert.equal(f.target_id[0], id);
}
for (const id of [1, 2, 3, 11, 19, 24, 25, 0]) {
  actions.select_target(1);
  assert.equal(f.target_id[0], id);
}
actions.toggle_tour();
assert.equal(h.tour[0], 1);
down("KeyQ");
down("KeyE");
assert.equal(h.tour[0], 1, "Unused keys must not take control");
down("KeyW");
assert(audioUnlocks > 0, "Keyboard input did not unlock flight audio");
down("KeyD");
down("ShiftLeft");
const right = f.right.slice();
advance(0.6);
assert.equal(h.tour[0], 0);
const coastalLimit = actions.speed_limit(f.height[0], 0);
assert(f.speed[0] > coastalLimit * 0.78 && f.speed[0] <= coastalLimit + 0.001);
assert.equal(h.boost[0], 1);
assert(h.strafe[0] === 1 && dot(f.normal, right) > 0);
checkFrame();
fire(window, "blur", {});
assert.equal(h.strafe[0] + h.thrust[0] + h.boost[0], 0);
// Touch camera joystick (steers pan/tilt, not WASD), Cruise toggle, and non-primary canvas steering.
const pan0 = h.pan[0], tilt0 = h.tilt[0];
controls.setTouchStick(0.5, 0.8);
assert.equal(h.strafe[0] + h.thrust[0], 0, "Camera joystick must not drive WASD thrust or strafe");
controls.tick(dt);
assert(h.pan[0] > pan0 && h.tilt[0] > tilt0, "Camera joystick tick must steer pan and tilt");
controls.setTouchStick(0, 0);
const pan1 = h.pan[0], tilt1 = h.tilt[0];
controls.tick(dt);
assert.equal(h.pan[0], pan1);
assert.equal(h.tilt[0], tilt1);
controls.setTouchCruise(true);
assert.equal(h.boost[0], 1);
assert.equal(h.thrust[0], 1, "Touch Cruise toggle must engage forward thrust on its own");
const steerDown = { isPrimary: false, button: 0, pointerId: 9, pointerType: "touch", clientX: 400, clientY: 300 };
fire(canvas, "pointerdown", steerDown);
fire(canvas, "pointermove", { ...steerDown, clientX: 460, clientY: 260 });
assert(h.pan[0] > pan1 && h.tilt[0] > tilt1, "Non-primary touch finger must steer while Cruise is active");
fire(canvas, "pointerup", { ...steerDown, clientX: 460, clientY: 260 });
controls.setTouchCruise(false);
assert.equal(h.boost[0] + h.thrust[0], 0);
// S brakes smoothly to 0 m/s without reversing; Space moves vertically up, Ctrl moves vertically down.
down("KeyS");
advance(1.5);
assert.equal(f.speed[0], 0, "S must brake cleanly to 0 without reversing");
assert.equal(h.brake[0], 1);
up("KeyS");
const hBeforeLift = f.height[0];
down("Space");
advance(0.6);
assert(f.up_speed[0] > 0 && f.height[0] > hBeforeLift + 0.02, "Space must move vertically up");
up("Space");
const hAfterUp = f.height[0];
fire(window, "keydown", { code: "ControlLeft", ctrlKey: true });
advance(0.6);
assert(f.up_speed[0] < 0 && f.height[0] < hAfterUp - 0.01, "Ctrl must move vertically down");
fire(window, "keyup", { code: "ControlLeft", ctrlKey: false });
down("KeyS");
advance(0.6);
assert.equal(Math.hypot(f.speed[0], f.side_speed[0], f.up_speed[0]), 0, "S must brake vertical motion to 0");
up("KeyS");
// R key is removed: pressing KeyR must NOT reset or alter the active world.
const beforeR = instruments(prog).query;
const speedBeforeR = f.speed[0];
down("KeyR");
assert.equal(instruments(prog).query, beforeR, "KeyR must not reset the world");
assert.equal(f.speed[0], speedBeforeR, "KeyR must not alter flight state");
// Verify localStorage-persisted random home seed picks distinct scenic non-origin worlds per user.
const homeStore = new Map();
Object.defineProperty(window, "localStorage", {
  configurable: true,
  value: {
    getItem: (k) => homeStore.get(k) ?? null,
    setItem: (k, v) => { homeStore.set(k, String(v)); },
    removeItem: (k) => { homeStore.delete(k); },
  },
});
const seed1 = resolveHomeSeed();
assert(seed1 > 0 && homeStore.get("universe.home.seed") === String(seed1), "Home seed must persist in localStorage");
assert.equal(resolveHomeSeed(), seed1, "Reload must reuse persisted home seed");
const home1 = pickHomeAddress(prog, seed1);
assert.deepEqual(pickHomeAddress(prog, seed1), home1, "Same seed must resolve the exact same home planet");
assert(!(home1[0] === 0 && home1[1] === 0 && home1[2] === 0), "Random home must not default to origin");
const initialEmpty = resolveInitialAddress(prog, "");
assert.deepEqual(initialEmpty.address, home1);
assert.equal(initialEmpty.invalid, false);
actions.visit(...home1);
assert.notEqual(b.climate[home1[3]], 7, "Random home planet must not be a gas giant");
assert.notEqual(b.climate[home1[3]], 5, "Random home planet must not be an airless rock");
const home2 = pickHomeAddress(prog, (seed1 ^ 0x5bd1e995) >>> 0 || 42);
assert.notDeepEqual(home2, home1, "Different localStorage seeds should land on different starting planets");
// Verify exact-pose share link round-trips location, altitude, orientation, and solar clock bit-for-bit.
actions.visit(...home1);
actions.take_control();
f.height[0] = 1.425;
f.time[0] = 37.5;
h.pan[0] = 0.25;
h.tilt[0] = -0.18;
advance(0.15);
const expectedNormal = [...f.normal];
const expectedForward = [...f.forward];
const expectedUp = [...f.up];
const expectedHeight = f.height[0];
const expectedTime = f.time[0];
const poseQuery = encodePoseAddress(prog);
const decodedPose = readPoseAddress(poseQuery);
assert(decodedPose && decodedPose.pose, "Pose share link must decode exact pose");
assert.deepEqual(decodedPose.address, home1);
actions.visit(0, 0, 0, 0);
applyResolvedAddress(prog, decodedPose.address, decodedPose.pose);
assert(Math.hypot(f.normal[0] - expectedNormal[0], f.normal[1] - expectedNormal[1], f.normal[2] - expectedNormal[2]) < 1e-6, "Shared pose must restore exact surface normal");
assert(Math.hypot(f.forward[0] - expectedForward[0], f.forward[1] - expectedForward[1], f.forward[2] - expectedForward[2]) < 1e-6, "Shared pose must restore exact camera forward");
assert(Math.hypot(f.up[0] - expectedUp[0], f.up[1] - expectedUp[1], f.up[2] - expectedUp[2]) < 1e-6, "Shared pose must restore exact camera up");
assert.equal(f.height[0], expectedHeight, "Shared pose must restore exact altitude");
assert.equal(f.time[0], expectedTime, "Shared pose must restore exact solar clock");
actions.visit(0, 0, 0, 0);
actions.dive_ocean();
advance(5.5);
assert.equal(f.submerged[0], 1);
assert.equal(engine.soundDNA(tables).surf, b.surf_depth[0]);
down("KeyM");
assert.equal(map.open[0], 1);
assert.equal(instruments(prog).regime, "Galaxy Map");
down("KeyW");
down("KeyD");
assert.deepEqual(instruments(prog).mapCenter, [0, 0, 0]);
advance(0.1);
assert(map.offset[0] > 0 && map.offset[0] < 0.2 && map.offset[2] < 0);
advance(0.56);
assert.deepEqual(instruments(prog).mapCenter, [2, 0, -2]);
assert.equal(h.thrust[0] + h.strafe[0], 0);
up("KeyW");
up("KeyD");
down("ArrowLeft");
down("ArrowDown");
advance(0.66);
up("ArrowLeft");
up("ArrowDown");
advance(1);
assert.deepEqual(instruments(prog).mapCenter, [0, 0, 0]);
assert(Math.hypot(...map.velocity) < 0.0001);
assert.equal(h.thrust[0] + h.strafe[0] + h.boost[0], 0);
const pointer = { isPrimary: true, button: 0, pointerId: 5, clientX: 260, clientY: 50 };
const move = { ...pointer, clientX: 160, clientY: 860 };
const yaw = map.yaw[0];
const pitch = map.pitch[0];
const focus = map.offset.slice();
for (const pointerType of ["mouse", "touch"]) {
  fire(canvas, "pointerdown", { ...pointer, pointerType });
  for (let k = 1; k <= 8; k++) {
    fire(canvas, "pointermove", { ...pointer, pointerType,
      clientX: pointer.clientX - k * rect.height / 8, clientY: pointer.clientY + k * rect.height / 8 });
    assert(Math.abs(Math.cos(map.pitch[0]) - Math.cos(pitch + Math.PI * k / 4)) < 0.00001);
    assert(Math.abs(Math.sin(map.yaw[0]) - Math.sin(yaw - Math.PI * k / 4)) < 0.00001);
  }
  fire(canvas, "pointerup", { ...move, pointerType });
  assert.deepEqual(map.offset, focus);
}
down("Space");
assert.equal(h.brake[0] + h.drive[0], 0);
const beforePan = map.yaw[0];
fire(canvas, "pointerdown", pointer);
fire(canvas, "pointermove", move);
fire(canvas, "pointerup", move);
up("Space");
assert.equal(map.yaw[0], beforePan);
assert(map.cy[0] > 0 && map.cz[0] < 0);
// Two-finger pinch zoom on touch map.
const prePinchZoom = map.zoom[0];
fire(canvas, "pointerdown", { isPrimary: true, button: 0, pointerId: 21, pointerType: "touch", clientX: 200, clientY: 200 });
fire(canvas, "pointerdown", { isPrimary: false, button: 0, pointerId: 22, pointerType: "touch", clientX: 280, clientY: 200 });
fire(canvas, "pointermove", { isPrimary: false, button: 0, pointerId: 22, pointerType: "touch", clientX: 360, clientY: 200 });
assert(map.zoom[0] > prePinchZoom * 1.5, "Two-finger pinch should zoom galaxy map");
fire(canvas, "pointerup", { pointerId: 21, pointerType: "touch", clientX: 200, clientY: 200 });
fire(canvas, "pointerup", { pointerId: 22, pointerType: "touch", clientX: 360, clientY: 200 });
map.zoom[0] = prePinchZoom;
for (const modifier of [{ shiftKey: true }, { button: 1 }, { button: 2 }, { pointerType: "touch" }]) {
  const start = instruments(prog).mapCenter;
  fire(canvas, "pointerdown", { ...pointer, ...modifier });
  if (modifier.pointerType) fire(canvas, "pointerdown", { ...pointer, ...modifier, pointerId: 6, isPrimary: false });
  fire(canvas, "pointermove", { ...move, ...modifier });
  if (modifier.pointerType) {
    fire(canvas, "pointermove", { ...move, ...modifier, pointerId: 6, isPrimary: false });
    fire(canvas, "pointercancel", { pointerId: 6 });
  }
  fire(canvas, "pointerup", { ...move, ...modifier });
  assert.equal(map.yaw[0], beforePan);
  assert.notDeepEqual(instruments(prog).mapCenter, start);
  assert.equal(map.open[0], 1);
}
assert.equal(h.pan[0] + h.tilt[0], 0);
assert.equal(map.selected_idx[0], 0);
fire(canvas, "wheel", { deltaY: -300 });
assert(map.zoom[0] > 1);
map.yaw[0] = map.pitch[0] = 0;
map.zoom[0] = 1;
assert.equal(pickChartNode(0, 0, { ...rect, height: 0 }, tables), -1);
const star = nodes.alpha.findIndex((v, i) => i > 0 && v > 0.8);
assert(star > 0);
const [tx, ty, tz] = chartPoint(star);
const scale = rect.height * 0.5 * 1.65 / (11.2 + tz);
const tap = {
  ...pointer,
  clientX: rect.left + 0.5 * rect.width + tx * scale,
  clientY: rect.top + 0.5 * rect.height - ty * scale,
};
assert.equal(pickChartNode(tap.clientX, tap.clientY, rect, tables), star);
fire(canvas, "pointermove", tap);
assert.equal(map.hover_idx[0], star);
fire(canvas, "pointerdown", tap);
fire(canvas, "pointerup", tap);
assert.equal(map.selected_idx[0], star);
const to = inspectChartNode(prog, star);
fire(canvas, "dblclick", tap);
assert.equal(map.open[0], 0);
advance(3.6);
assert.deepEqual(readAddress(instruments(prog).query), [to.sx, to.sy, to.sz, 0]);
checkFrame();
down("KeyM");
down("KeyW");
down("Escape");
assert.equal(map.open[0], 0);
assert.equal(Math.hypot(...map.pan, ...map.velocity), 0);
assert.equal(h.thrust[0], 0);
controls.warpTo(-17, 10, -7, 1);
advance(3.6);
assert.deepEqual(readAddress(instruments(prog).query), [-17, 10, -7, 1]);
checkFrame();
actions.visit(0, 0, 0, 0);
fire(canvas, "pointerdown", pointer);
fire(canvas, "pointermove", move);
assert(h.pan[0] < 0 && h.tilt[0] < 0);
for (let i = 0; i < 1200; i++) {
  actions.step(dt);
  checkFrame();
}
assert(f.altitude[0] < 0.1);
down("KeyS");
assert.equal(h.brake[0], 1);
advance(0.5);
assert.equal(h.drive[0] + h.throttle[0], 0);
assert.equal(instruments(prog).sector, "0,0,0");
assert.equal(Math.hypot(f.speed[0], f.side_speed[0], f.up_speed[0], ...f.velocity), 0);
up("KeyS");
down("KeyM");
actions.populate_chart(-127, 149, 49);
down("Enter");
assert.equal(map.open[0], 0);
advance(4.7);
assert.equal(instruments(prog).sector, "-127,149,49");
// Aim at a real charted neighbour from the reported system. Recentring
// replaces its local row with row zero of the detailed survey.
down("KeyM");
// Shift the departure reticle off the optical axis before aiming.
down("Space");
const offsetView = { ...pointer, clientX: pointer.clientX + 31 };
fire(canvas, "pointerdown", pointer);
fire(canvas, "pointermove", offsetView);
fire(canvas, "pointerup", offsetView);
up("Space");
const targetNode = nodes.sx.findIndex((x, i) => x === -123 && nodes.sy[i] === 148 && nodes.sz[i] === 46);
assert(targetNode > 0 && nodes.alpha[targetNode] > 0.7);
const [ax, ay, az] = chartPoint(targetNode);
const aimTarget = {
  ...pointer,
  clientX: pointer.clientX + rect.height * (Math.atan2(ax, az) - map.yaw[0]) / (2 * Math.PI),
  clientY: pointer.clientY + rect.height * (Math.atan2(ay, Math.hypot(ax, az)) - map.pitch[0]) / (2 * Math.PI),
};
fire(canvas, "pointerdown", pointer);
fire(canvas, "pointermove", aimTarget);
fire(canvas, "pointerup", aimTarget);
const middle = { ...pointer, clientX: rect.left + rect.width / 2, clientY: rect.top + rect.height / 2 };
assert.equal(pickChartNode(middle.clientX, middle.clientY, rect, tables), targetNode);
fire(canvas, "pointerdown", middle);
fire(canvas, "pointerup", middle);
assert.equal(map.selected_idx[0], targetNode);
const chartedSystem = inspectChartNode(prog, targetNode);
fire(canvas, "wheel", { deltaY: -100 });
assert.deepEqual(instruments(prog).mapCenter, [-123, 148, 46]);
assert.equal(map.selected_idx[0], 0);
assert.equal(inspectChartNode(prog, 0).starName, chartedSystem.starName);
assert.equal(pickChartNode(middle.clientX, middle.clientY, rect, tables), 0);
down("Enter");
advance(4.7);
assert.equal(instruments(prog).sector, "-123,148,46");
assert.equal(instruments(prog).name, chartedSystem.planets[0].name);
console.log("Selected, surveyed and reached charted system", chartedSystem.starName);
actions.visit(0, 0, 0, 0);
assert.equal(instruments(prog).query, encodeAddress(0, 0, 0, 0));

// Brake against held inputs and verify a stable hover after key release.
for (const [slot, altitude] of [[0, 0.245], [0, -0.04], [0, 75], [3, 0.6], [24, 350], [24, 700000]]) {
  actions.visit(0, 0, 0, slot);
  f.height[0] = altitude;
  actions.take_control();
  h.throttle[0] = 0;
  f.speed[0] = 0;
  actions.step(0);
  down("KeyD");
  actions.step(dt);
  const initialSide = f.side_speed[0];
  advance(0.12);
  assert(initialSide > 0 && f.side_speed[0] > 3 * initialSide, "Instantaneous strafe");
  up("KeyD");
  down("KeyA");
  actions.step(dt);
  assert(f.side_speed[0] > 0);
  down("KeyW");
  advance(0.15);
  assert(f.side_speed[0] < 0 && f.speed[0] > 0);
  const moving = Math.hypot(f.speed[0], f.side_speed[0], f.up_speed[0]);
  down("KeyS");
  actions.step(dt);
  const slowing = Math.hypot(f.speed[0], f.side_speed[0], f.up_speed[0]);
  assert(slowing > 0 && slowing < moving);
  advance(0.6);
  assert.equal(Math.hypot(f.speed[0], f.side_speed[0], f.up_speed[0], ...f.velocity), 0);
  const stopped = [...f.normal, ...f.remainder, f.height[0]];
  up("KeyW");
  up("KeyA");
  up("KeyS");
  advance(0.5);
  assert.deepEqual([...f.normal, ...f.remainder, f.height[0]], stopped);
  assert.equal(h.brake[0] + h.drive[0], 0);
}
actions.visit(0, 0, 0, 0);
actions.populate_chart(0, 0, 0);

// Take off from the fjord with the actual input handlers. Aim at a
// visible red giant using whole-pixel drags, without setting the pose.
const giant = nodes.sx.findIndex((x, i) => x === 2 && nodes.sy[i] === 4 && nodes.sz[i] === -1);
const destination = inspectChartNode(prog, giant);
assert.equal(destination.spectral, "Red Giant");
const dragFrom = { ...pointer, clientX: 800, clientY: 860 };
function steer(yaw, pitch) {
  const dragTo = { ...dragFrom, clientX: 800 + Math.round(yaw * rect.height / 2),
    clientY: 860 - Math.round(pitch * rect.height / 2) };
  fire(canvas, "pointerdown", dragFrom);
  fire(canvas, "pointermove", dragTo);
  fire(canvas, "pointerup", dragTo);
}
down("KeyW");
down("ShiftLeft");
steer(0, Math.PI / 2 - f.pitch[0]);
// Aim when interplanetary acceleration is established. Waiting a fixed
// 26 seconds now carries the ship beyond the original sector boundary.
for (let i = 0; i < 26 * 120 && f.speed[0] <= 500000; i++) actions.step(dt);
assert(f.speed[0] > 500000 && instruments(prog).sector === "0,0,0");
const bearing = chartPoint(giant);
steer(Math.atan2(dot(bearing, f.right), dot(bearing, f.forward)), Math.asin(dot(bearing, f.up) / Math.hypot(...bearing)));
advance(0.5);
assert.equal(instruments(prog).regime, "→ " + destination.starName);
for (let i = 0; i < 11 * 120; i++) {
  actions.step(dt);
  assert.equal(h.drive[0] + f.warp[0], 0);
  assert.equal(instruments(prog).mode, "Manual");
  if (f.lock_slot[0] === 27) assert.deepEqual([f.lock_x[0], f.lock_y[0], f.lock_z[0]], [2, 4, -1]);
}
up("KeyW");
up("ShiftLeft");
assert.equal(instruments(prog).sector, "2,4,-1");
assert.equal(instruments(prog).name, destination.starName + " A");
assert(f.height[0] < 3 * b.radius[24]);
checkFrame();
console.log("Manual flight from the fjord via keyboard and pointer to", destination.starName);
location.search = encodeAddress(-40, 81, 0, 1);
fire(window, "popstate", {});
assert.equal(instruments(prog).query, location.search);
assert(refreshes > 1);
const beforeAbort = audioUnlocks;
controller.abort();
down("KeyM");
assert.equal(audioUnlocks, beforeAbort);
assert.equal(instruments(prog).query, location.search);
window.close();
prog.dispose();
console.log("Passed signed boundary jumps, keyboard, pointer drag, collision, map picking, navigation and input teardown");
