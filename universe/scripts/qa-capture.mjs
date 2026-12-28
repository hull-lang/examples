// Headless Dawn visual QA, contact sheet, Retina perf & leak guard.
//   bun run qa                  all scenes + Retina bench + leak check
//   UNIVERSE_QA_DIR=target1 bun run qa 1-surface-canyon 2-underwater-reef 4-orbit-rings
//   bun run qa --media          also emit hero, strip, OG and demo GIF
import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { checkCloudColumns, checkCloudDepth } from "./check-clouds.mjs";
import { checkArrivalPacing, checkDescent, checkRingMotion, checkRockDomain, checkSeaDomain, checkSky } from "./check-gpu.mjs";
import { capture as captureId, out } from "./load-engine.mjs";
import { measureFrames, openDawn } from "./qa-dawn.mjs";
import { media } from "./media.mjs";
import { arrival } from "./qa-routes.mjs";

const shots = [
  { name: "1-surface-canyon", at: 0.5, mode: "tour", sector: [0, 0, 0, 0], regime: "Surface" },
  { name: "2-underwater-reef", at: 5.5, mode: "dive", sector: [0, 0, 0, 0], regime: "Underwater" },
  { name: "3-atmosphere-ascent", at: 23.5, mode: "tour", sector: [0, 0, 0, 0], regime: "Atmo" },
  { name: "4-orbit-rings", at: 36.5, mode: "tour", sector: [0, 0, 0, 0], regime: "Orbit" },
  { name: "5-hyperdrive-warp", at: 42.1, mode: "tour", sector: [0, 0, 0, 0], regime: "Warp" },
  { name: "6-galaxy-map", at: 0.5, mode: "map", sector: [0, 0, 0, 0], regime: "Galaxy Map" },
  { name: "7-sector-arctic", at: 2, mode: "tour", sector: [0, 0, 0, 1], regime: "Surface" },
  { name: "8-sector-volcanic", at: 2, mode: "tour", sector: [0, 0, 0, 2], regime: "Surface" },
  { name: "9-gas-giant", at: 36.5, mode: "orbit", sector: [0, 0, 0, 3], regime: "Orbit" },
  { name: "10-rocky-moon", at: 0.5, mode: "skim", sector: [0, 0, 0, 11], regime: "Surface" },
  { name: "11-ice-giant", at: 36.5, mode: "orbit", sector: [-80, 0, 0, 5], regime: "Orbit" },
  { name: "12-cloud-deck", at: 0.5, mode: "skim", sector: [0, 0, 0, 3], regime: "Atmo" },
  { name: "13-reef-shelf", at: 9, mode: "dive", sector: [0, 0, 0, 0], regime: "Underwater" },
  { name: "15-red-mesas", at: 0.5, mode: "skim", sector: [-86, 0, 0, 0], regime: "Surface" },
  { name: "17-ring-crossing", at: 1.5, mode: "ring", sector: [0, 0, 0, 3], regime: "Orbit" },
  { name: "18-binary-star", at: 1.5, mode: "binary", sector: [0, 0, 0, 24], regime: "Corona" },
  { name: "19-pulsar", at: 7.5, mode: "orbit", sector: [17, 0, 0, 24], regime: "Orbit" },
  { name: "20-sandstone", at: 0.5, mode: "skim", sector: [94, 0, 0, 0], regime: "Surface" },
  { name: "26-rain-front", at: 1, mode: "crosswind", sector: [193, 0, 0, 1], regime: "Surface", front: 1 },
  { name: "27-pulsar-lighthouse", at: 0.68, mode: "pulsar", sector: [17, 0, 0, 24], regime: "Orbit" },
  { name: "34-spore-fall", at: 1, mode: "skim", sector: [-23, 0, 0, 0], regime: "Surface", front: 5 },
  { name: "35-methane", at: 1, mode: "skim", sector: [4995, 0, 0, 5], regime: "Surface", front: 6 },
  { name: "36-sulfur", at: 1, mode: "skim", sector: [8, 0, 0, 0], regime: "Surface", front: 4 },
  { name: "39-fungal-twilight", at: 1, mode: "skim", sector: [237, 0, 0, 1], regime: "Surface", front: 5 },
  { name: "40-dust-wall", at: 1, mode: "skim", sector: [-201, 0, 0, 0], regime: "Surface", front: 3 },
  { name: "44-monsoon", at: 0.5, mode: "skim", sector: [-40, 0, 0, 0], regime: "Surface", front: 1 },
  { name: "45-aurora-sea", at: 1, mode: "skim", sector: [1747, 0, 0, 0], regime: "Surface", front: 7 },
  { name: "46-rain-ripples", at: 0.7, mode: "squall", sector: [-40, 0, 0, 0], regime: "Surface", front: 1 },
  { name: "49-karst-cloud-depth", at: 0.5, mode: "ridge", sector: [46, 0, 0, 2], regime: "Surface", front: 1, depthCheck: true },
  { name: "50-o-photosphere", at: 0.5, mode: "skim", sector: [1234567908, 1234567972, 1234567857, 24], regime: "Corona", spectral: 6 },
  { name: "51-g-photosphere", at: 36.5, mode: "orbit", sector: [3, 0, 0, 24], regime: "Orbit", spectral: 2 },
  { name: "52-m-photosphere", at: 36.5, mode: "orbit", sector: [2, 0, 0, 24], regime: "Orbit", spectral: 0 },
  { name: "53-o-corona", at: 36.5, mode: "orbit", sector: [1234567908, 1234567972, 1234567857, 24], regime: "Orbit", spectral: 6 },
  { name: "54-planet-glints", at: 0.5, mode: "glints", sector: [1712, 0, 0, 24], regime: "Corona" },
  { name: "55-giant-saturn", at: 0.5, mode: "survey", sector: [4956, 0, 0, 4], regime: "Orbit", giant: "hexagon" },
  { name: "56-giant-pearl", at: 0.5, mode: "survey", sector: [2149, 0, 0, 2], regime: "Orbit", giant: "water" },
  { name: "57-giant-cobalt", at: 0.5, mode: "survey", sector: [5157, 0, 0, 0], regime: "Orbit", giant: "clear" },
  { name: "58-giant-incandescent", at: 0.5, mode: "survey", sector: [323, 0, 0, 0], regime: "Orbit", giant: "thermal" },
  { name: "59-giant-methane", at: 0.5, mode: "survey", sector: [525, 0, 0, 5], regime: "Orbit", giant: "methane" },
  { name: "60-giant-turbulent", at: 0.5, mode: "survey", sector: [3462, 0, 0, 5], regime: "Orbit", giant: "ammonia" },
  { name: "61-spiral-photo", at: 0.5, mode: "arm", sector: [-127, 149, 49, 0], regime: "Galaxy Map" },
  { name: "62-strafe-a-reef", at: 5.5, mode: "dive", sector: [0, 0, 0, 0], regime: "Underwater", strafe: -1 },
  { name: "63-strafe-d-fjord", at: 0.5, mode: "skim", sector: [0, 0, 0, 0], regime: "Surface", strafe: 1 },
  { name: "64-strafe-a-corona", at: 0.5, mode: "skim", sector: [1234567908, 1234567972, 1234567857, 24], regime: "Corona", spectral: 6, strafe: -1 },
  { name: "65-strafe-d-star", at: 36.5, mode: "orbit", sector: [1234567908, 1234567972, 1234567857, 24], regime: "Orbit", spectral: 6, strafe: 1 },
  { name: "66-strafe-d-pulsar", at: 0.68, mode: "pulsar", sector: [17, 0, 0, 24], regime: "Orbit", spectral: 9, strafe: 1 },
  { name: "67-fjord-cloud-depth", at: 0.5, mode: "ridge", sector: [0, 0, 0, 0], regime: "Surface", depthCheck: true },
  { name: "68-strafe-d-shelf", at: 5.9, mode: "dive", sector: [-96, 0, 0, 2], regime: "Underwater", strafe: 1 },
];

// Keep the full benchmark matrix independent of the twenty published views.
const gallery = [
  1, 7, 8, 15,
  2, 26, 44, 45,
  3, 12, 9, 17,
  11, 55, 58, 10,
  18, 27, 5, 6,
].map(id => shots.find(shot => Number.parseInt(shot.name, 10) === id));
assert.equal(new Set(gallery).size, 20);
assert(gallery.every(shot => shot));
assert.equal(new Set(shots.map(shot => shot.name)).size, shots.length);

const args = process.argv.slice(2);
const option = (name) => args.find((a) => a.startsWith("--" + name + "="))?.split("=")[1];
const names = args.filter((a) => !a.startsWith("--"));
const selected = shots.filter(({ name }) => !names.length || names.some((part) => name.includes(part)));
assert(selected.length > 0, "No matching shots");

const full = args.length === 0;
const showcase = args.includes("--media");
const compact = args.includes("--compact");
const doBench = full || args.includes("--bench");
const hz = 120;
const DT = 1 / hz;
const width = Number(option("width") ?? 1600);
const height = Math.round((width * 9) / 16);

const dawn = await openDawn(width, height, { compact, parity: full || args.includes("--parity") });
const { engine, device, size, prog, show, gpuErrors, format, resize, pixels } = dawn;
const { Flight: f, System: sys, Patches } = prog.tables;

const gateFailures = [];
const report = {
  captureId,
  particles: engine.PARTICLES,
  format, parity: dawn.comparisons,
  shots: [],
  timing: [],
  motion: [],
  gpuErrors, gateFailures,
};

// Verify the actual half-precision render inputs after the GPU transforms.
async function readOcean() {
  assert.equal(show.waveBands.length, 3);
  const bytes = 256 * 256 * 8;
  const read = device.createBuffer({
    label: "ocean diagnostics", size: 3 * bytes,
    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
  });
  try {
    const encoder = device.createCommandEncoder();
    for (const [i, texture] of show.waveBands.entries()) {
      assert.equal(texture.mipLevelCount, 4);
      assert.equal(texture.width, 256);
      encoder.copyTextureToBuffer({ texture }, { buffer: read, offset: i * bytes, bytesPerRow: 2048 }, [256, 256]);
    }
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const words = new Uint16Array(read.getMappedRange());
    function half(i) {
      const w = words[i];
      const e = (w >> 10) & 31;
      assert(e !== 31, "FFT produced a non-finite value");
      return (w >> 15 ? -1 : 1) * ((w & 1023) + (e ? 1024 : 0)) * 2 ** (Math.max(1, e) - 25);
    }
    const rows = [1420, 187.3, 23.1].map((metres, band) => {
      let mean = 0, variance = 0, slope = 0, foam = 0, crossings = 0;
      const count = bytes / 8;
      for (let i = 0; i < count; i++) {
        const offset = (i + band * count) * 4;
        const h = half(offset);
        mean += h;
        variance += h * h;
        slope += half(offset + 1) ** 2 + half(offset + 2) ** 2;
        const coverage = half(offset + 3);
        assert(coverage >= 0 && coverage <= 1);
        foam += coverage;
        if ((i & 255) && h * half(offset - 4) < 0) crossings++;
      }
      assert(Math.abs(mean / count) < 0.0001 && variance > 0 && slope > 0 && crossings > 0);
      return { metres, rms: Math.sqrt(variance / count), slope: Math.sqrt(slope / count), foam: foam / count, crossings };
    });
    console.log("FFT", rows);
    assert(rows[0].rms > rows[1].rms && rows[1].rms > rows[2].rms && rows.some(r => r.foam > 0));
    return rows;
  } finally {
    read.destroy();
  }
}

let cursor = 0;
let currentRoute = "";

function tick(steps = 1) {
  for (let i = 0; i < steps; i++) prog.actions.step(DT);
  show.frame(dawn.view, Math.max(DT, steps * DT));
  cursor += steps;
}

function begin(sector, mode) {
  prog.actions.visit(...sector);
  f.photo[0] = Number(mode === "arm");
  if (["survey", "glints", "binary", "ring", "ridge", "pulsar", "squall", "crosswind"].includes(mode)) {
    arrival(prog, mode);
  } else if (mode === "tour") {
    prog.actions.toggle_tour();
  } else if (mode === "orbit") {
    prog.actions.orbit_land();
  } else if (mode === "dive") {
    prog.actions.dive_ocean();
  } else if (mode === "arm") {
    prog.actions.set_map_open(1);
    const { MapState: map } = prog.tables;
    prog.actions.move_chart(17, -9, -31);
    map.yaw[0] = -1.37;
    map.pitch[0] = -1.23;
    map.zoom[0] = 0.33;
    map.pan[0] = 0.34;
  } else if (mode === "map") {
    prog.actions.set_map_open(1);
    prog.tables.MapState.yaw[0] = 0.62;
    prog.tables.MapState.pitch[0] = 0.36;
    prog.tables.MapState.zoom[0] = 1.12;
    const { ChartNodes: nodes, MapState: map } = prog.tables;
    const selected = nodes.alpha.findIndex((alpha, id) => id > 0 && alpha > 0.9 &&
      (nodes.flags[id] & 16) !== 0 && Math.hypot(
        ((nodes.sx[id] - map.cx[0]) | 0) + nodes.sub_x[id], ((nodes.sy[id] - map.cy[0]) | 0) + nodes.sub_y[id],
        ((nodes.sz[id] - map.cz[0]) | 0) + nodes.sub_z[id]) < 3);
    assert(selected > 0, "Expected a visible chart destination");
    map.selected_idx[0] = selected;
    map.pan[0] = 0.4;
    map.pan[2] = -0.25;
  }
  cursor = 0;
  tick(0);
}

async function seek({ sector = [0, 0, 0, 0], at, mode = "tour", strafe }) {
  const stop = Math.round(at * hz);
  const key = [...sector, mode, strafe].join(",");
  if (currentRoute !== key || stop < cursor) {
    begin(sector, mode);
    currentRoute = key;
  }
  while (cursor < stop - 24) {
    prog.actions.step(DT);
    cursor++;
  }
  if (strafe && cursor === stop - 24) {
    prog.actions.take_control();
    prog.tables.Helm.throttle[0] = f.speed[0] = 0;
    prog.tables.Helm.strafe[0] = strafe;
  }
  let queued = 0;
  while (cursor < stop) {
    tick(Math.min(2, stop - cursor));
    if (++queued % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
  while (!show.arrival.ready) tick(0);
  await device.queue.onSubmittedWorkDone();
  assert.equal(gpuErrors.length, 0);
}

async function savePng(file) {
  const frame = await pixels();
  execFileSync("ffmpeg", [
    "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
    "-s", `${size.width}x${size.height}`, "-i", "pipe:0", "-pix_fmt", "rgb24", "-frames:v", "1", file,
  ], { input: frame });
  return frame;
}

async function checkStrafe(shot, picture) {
  assert.equal(prog.tables.Helm.strafe[0], shot.strafe);
  assert(f.side_speed[0] * shot.strafe > 0 && Math.hypot(...f.velocity) > 0);
  // Freeze position and time while preserving the real nonzero frame
  // interval. A camera shutter effect would spread the same contours.
  const velocity = f.velocity.slice();
  const comparisons = [];
  for (const sign of [0, -1]) {
    f.velocity.set(velocity.map(v => v * sign));
    show.frame(dawn.view, 2 * DT);
    const other = await pixels();
    let sum = 0, changed = 0, peak = 0;
    for (let i = 0; i < picture.length; i++) {
      const error = Math.abs(picture[i] - other[i]);
      sum += error;
      peak = Math.max(peak, error);
      if (error > 8) changed++;
    }
    const channels = size.width * size.height * 3;
    const mean = sum / channels;
    comparisons.push({ sign, peak, mean, changed });
    if (f.home[0] >= 24) assert.equal(peak, 0, "Stellar emission depends on velocity");
    assert(mean < 0.02 && changed < 0.0004 * channels, "Velocity smear " + JSON.stringify(comparisons));
  }
  f.velocity.set(velocity);
  return { kmPerSec: f.side_speed[0], comparisons };
}

async function capture(shot) {
  await seek(shot);
  const data = engine.instruments(prog);
  const file = join(out, shot.name + ".png");
  const picture = await savePng(file);
  const details = {
    name: shot.name,
    seconds: shot.at,
    sector: [sys.sx[0], sys.sy[0], sys.sz[0]],
    hash: data.hash,
    planet: data.name,
    regime: data.flightRegime,
    biome: data.biome,
    heightKm: Number((f.height[0] ?? 0).toFixed(3)),
    submerged: Number((f.submerged[0] ?? 0).toFixed(2)),
    patches: Patches.len,
    warp: Number((f.warp[0] ?? 0).toFixed(2)),
  };
  const { Bodies } = prog.tables;
  const j = f.home[0];
  details.tier = Bodies.life_tier[j];
  details.climate = Bodies.climate[j];
  assert(show.arrival.ready);
  assert.equal(show.arrival.patchCount, Patches.len);
  if (Bodies.weather_kind[j] && f.height[0] < 14) {
    const rain = Bodies.weather_kind[j] === 1 || Bodies.weather_kind[j] === 6;
    const r = Bodies.radius[j] + (rain ? 0 : f.height[0]);
    const [x, y, z] = f.normal.slice(0, 3).map(v => v * r);
    const key = Bodies.weather_kind[j] === 5 ? Bodies.bio_seed[j] : Bodies.key[j];
    const pressure = prog.actions.storm_cell(key, x, y, z, f.time[0]);
    const latitude = f.normal.slice(0, 3).reduce((sum, v, i) => sum + v * Bodies.pole[4 * j + i], 0);
    details.weather = {
      kind: Bodies.weather_kind[j], intensity: Bodies.weather_intensity[j],
      front: rain ? prog.actions.moist_front(pressure, Bodies.cloud_cover[j], latitude) : pressure,
    };
  }
  if (shot.front) {
    assert.equal(details.weather?.kind, shot.front);
    assert(details.weather.front > 0.5, "Outside weather front on " + shot.name);
    if (shot.front === 1 || shot.front === 6) {
      assert(prog.actions.rain_front(details.weather.front) > 0 && f.height[0] < prog.actions.cloud_base_km(),
        "Outside rain column on " + shot.name);
    }
  }
  if (shot.mode === "squall" || shot.mode === "crosswind") {
    assert(Bodies.ocean_flag[j] && f.seabed[0] < 0 && f.height[0] > 0 && f.height[0] < 0.009,
      "Rain pass must resolve splash rings above open water");
    assert(show.active.march && show.active.particles);
    const pitch = f.forward.slice(0, 3).reduce((s, x, i) => s + x * f.normal[i], 0);
    if (shot.mode === "crosswind") {
      assert(Math.abs(pitch) < 0.01 && f.side_speed[0] > 0.01, "Expected a level lateral pass over the water");
    } else {
      assert(pitch < -0.35, "Expected a downward view of the splash rings");
    }
  }
  report.shots.push(details);
  console.log(
    shot.name,
    details.hash,
    details.planet,
    details.biome,
    `[${details.regime}]`,
    `h=${details.heightKm}km`,
    `sub=${details.submerged}`,
    `patches=${details.patches}`,
  );
  assert.equal(data.flightRegime, shot.regime, `Expected regime ${shot.regime} on ${shot.name}, got ${data.flightRegime}`);
  if (shot.mode === "arm") {
    const { MapState: map, ChartNodes } = prog.tables;
    const arm = ChartNodes.flags.findIndex((flags, i) => i > 0 && (flags & 32) && ChartNodes.alpha[i] > 0.9);
    assert(arm > 0);
    map.hover_idx[0] = map.selected_idx[0] = arm;
    tick(0);
    assert.equal(Buffer.compare(picture, await pixels()), 0, "Selection visible in Photo Mode");
    f.photo[0] = 0;
    tick(0);
    assert.notEqual(Buffer.compare(picture, await pixels()), 0, "Missing chart overlay after restoration");
    f.photo[0] = 1;
    details.arm = [ChartNodes.sx[arm], ChartNodes.sy[arm], ChartNodes.sz[arm]];
    currentRoute = "";
  }
  if (shot.giant) {
    assert.equal(Bodies.climate[j], 7);
    const k = Bodies.equilibrium_k[j];
    const envelope = (Bodies.key[j] & 3) === 1 ? "methane"
      : k > 850 ? "thermal" : k >= 320 ? "clear" : k >= 160 ? "water"
        : Bodies.polar_hex[j] > 0.9 ? "hexagon" : "ammonia";
    assert.equal(envelope, shot.giant);
    details.giant = {
      envelope, kelvin: Math.round(k), jets: Bodies.band_freq[j], contrast: Bodies.band_contrast[j],
      storms: Bodies.storm_count[j], hex: Bodies.polar_hex[j], heat: Bodies.thermal_glow[j],
    };
    console.log("Gas envelope", details.giant);
  }
  if (shot.mode === "glints") {
    assert.equal(j, 24);
    assert(f.height[0] < 0.6 * Bodies.radius[j]);
    assert.equal(f.lock_slot[0], 27);
    const at = [f.lock_x[0], f.lock_y[0], f.lock_z[0]];
    assert.equal(data.regime, "→ " + engine.systemName(prog.actions.star_seed(...at), ...at));
    assert.equal(sys.planet_count[0], 6);
    const eye = f.normal.map(v => v * (Bodies.radius[j] + f.height[0]));
    details.planets = [];
    for (let slot = 0; slot < sys.planet_count[0]; slot++) {
      const relative = Array.from(Bodies.pos.slice(slot * 4, slot * 4 + 3), (v, i) => v - eye[i]);
      const project = axis => relative.reduce((sum, v, i) => sum + v * axis[i], 0);
      const scale = 0.5 * size.height * f.focal[0] / project(f.forward);
      const x = Math.floor(size.width * 0.5 + scale * project(f.right));
      const y = Math.floor(size.height * 0.5 - scale * project(f.up));
      assert(scale > 0 && x > 4 && y > 4 && x < size.width - 4 && y < size.height - 4);
      let peak = 0, lit = 0;
      for (let v = y - 4; v <= y + 4; v++) {
        for (let u = x - 4; u <= x + 4; u++) {
          const offset = 4 * (v * size.width + u);
          const light = Math.max(picture[offset], picture[offset + 1], picture[offset + 2]);
          peak = Math.max(peak, light);
          if (light > 154) lit++;
        }
      }
      assert(peak > 195 && lit >= 5, "Missing planet " + (slot + 1) + " at " + [x, y, peak, lit]);
      details.planets.push({ x, y, km: Math.round(Math.hypot(...relative)), peak, lit });
    }
    console.log("Resolved planetary images", details.planets);
  }
  if (shot.depthCheck) {
    assert(show.active.march);
    details.occlusion = await checkCloudDepth(dawn);
  }
  if (shot.mode === "dive") {
    assert(f.height[0] < -0.04 && f.water_depth[0] > 0.04, "Dive must reach 40 m below the waves");
    assert.equal(f.submerged[0], 1);
    assert(f.altitude[0] > 0 && show.active.ocean_fft && show.active.particles);
    assert(!show.active.reflection && !show.active.march);
  }
  if (shot === shots[0]) {
    report.ocean = await readOcean();
    report.waveDomain = await checkSeaDomain(device, engine, prog, show.waveBands);
    report.rockDomain = await checkRockDomain(device, engine, show.geology);
    assert(show.active.shadows && show.active.reflection && show.active.march);
    const levels = new Set(Patches.lod.subarray(0, Patches.len));
    for (const lod of [10, 11, 12]) assert(levels.has(lod), "Missing terrain LOD " + lod);
    assert(f.height[0] > 0 && f.height[0] < 0.35 && f.seabed[0] < -0.05, "Approach missed the fjord");
  }
  if (shot.mode === "ring" || shot.name === "4-orbit-rings") {
    details.orbits = await checkRingMotion(dawn);
  }
  if (shot.mode === "binary") {
    assert.equal(sys.star_count[0], 2);
    assert(f.heat[0] > 0.75 && f.height[0] >= 0.32 * prog.tables.Bodies.radius[24]);
  }
  if (shot.spectral !== undefined) {
    assert.equal(f.home[0], 24);
    assert.equal(sys.spectral[0], shot.spectral);
  }
  if (shot.name === "19-pulsar" || shot.mode === "pulsar") {
    assert.equal(sys.spectral[0], 9);
    assert.equal(prog.tables.Bodies.radius[24], 95);
  }
  if (shot.name === "9-gas-giant" || shot.name === "11-ice-giant") {
    const { Bodies } = prog.tables;
    const home = f.home[0];
    assert.equal(Bodies.climate[home], 7);
    assert(Bodies.density[home] > 1 && Bodies.radius[home + 8] && Bodies.radius[home + 16]);
    const radius = Bodies.radius[home];
    const delta = [0, 1, 2].map(i => Bodies.pos[(home + 8) * 4 + i] - Bodies.pos[home * 4 + i]);
    const rel = delta.map((d, i) => d - f.normal[i] * (radius + f.height[0]));
    const project = axis => rel.reduce((sum, p, i) => sum + p * axis[i], 0);
    const z = project(f.forward);
    const map = f.focal[0] / z;
    const x = project(f.right) * map / f.aspect[0], y = project(f.up) * map;
    const size = Bodies.radius[home + 8] * map;
    assert(z > 0 && z < f.height[0] && Math.abs(x) + size / f.aspect[0] < 1 && Math.abs(y) + size < 1,
      "Inner moon outside the arrival shot");
    details.moon = { x, y, radiusPixels: size * f.view_h[0] / 2 };
  }
  if (shot.regime === "Orbit" || shot.regime === "Warp") assert.equal(f.roll[0], 0);
  if (shot.strafe) {
    assert.equal(data.mode, "Manual");
    const ramp = await checkStrafe(shot, picture);
    // Continue the same flight to full lateral thrust. Rerender both
    // signs before and after the ramp, with no change in pose.
    for (let i = 24; i < 150; i += 2) {
      tick(2);
      if (i % 16 === 0) await device.queue.onSubmittedWorkDone();
    }
    assert.equal(engine.instruments(prog).flightRegime, shot.regime);
    const held = await checkStrafe(shot, await savePng(join(out, shot.name + "-held.png")));
    assert(Math.abs(held.kmPerSec) > Math.abs(ramp.kmPerSec));
    details.strafe = { ramp, held };
    console.log("Strafe sharpness", shot.name, ramp, held);
    currentRoute = "";
  }
}

async function motion(shot) {
  await seek(shot);
  const dir = join(out, "motion");
  mkdirSync(dir, { recursive: true });
  const frames = [];
  for (let i = 0; i < 3; i++) {
    tick();
    const file = join(dir, shot.name + "-" + cursor + ".png");
    await savePng(file);
    frames.push(file);
  }
  assert(process.env.HULL_BIN, "Run QA through run-hull.mjs");
  const result = spawnSync(process.env.HULL_BIN,
    ["vqa", "--json", "--expect-motion", "--min-ssim=0.88", "--max-aliasing=0.5", "--max-flicker=0.8", ...frames], { encoding: "utf8" });
  if (result.error) throw result.error;
  assert(result.stdout, result.stderr);
  const check = JSON.parse(result.stdout);
  report.motion.push({ shot: shot.name, hz, ...check });
  console.log("Motion", shot.name, "SSIM", check.pairs.map(p => p.global_ssim),
    "flicker %", check.flicker.map(t => t.flicker_pct), "aliasing %", check.aliasing.map(a => a.aliasing_pct));
  assert.equal(check.pairs.length, 2);
  assert.equal(check.aliasing.length, 3);
  if (result.status !== 0 || !check.ok || !check.pairs.every(pair => pair.global_ssim > 0.88)
    || !check.flicker.length || !check.flicker.every(triple => triple.flicker_pct < 0.8)
    || !check.aliasing.every(frame => frame.aliasing_pct < 0.5)) {
    gateFailures.push(shot.name + " failed motion VQA: " + check.failures.join("\n") + result.stderr);
  }
}

async function benchmark(shot, samples) {
  await seek(shot);
  const row = await measureFrames(dawn, shot.name, samples, () => tick());
  report.timing.push(row);
  gateFailures.push(...row.failures);
  console.log(row.size, row.shot, `GPU p50=${row.gpuP50Ms}ms p95=${row.gpuP95Ms}ms`, `wall p50=${row.wallP50Ms}ms p95=${row.wallP95Ms}ms`, row.passP50Ms);
}

try {
  mkdirSync(out, { recursive: true });
  const { tune, cpu, route, quality } = show;
  Object.assign(report, { tune, cpu, route, quality });
  console.log("Universe v2", engine.PARTICLES, format, quality, "catalogue", route.backend, "tune", tune);

  // Measure a cold switch after the real resize, before the stills and
  // motion readbacks fill the Node heap. Include every frame and queue wait.
  if (full || args.includes("--arrivals")) {
    resize(3456, 2234);
    report.pacing = await checkArrivalPacing(dawn, measureFrames);
    gateFailures.push(...report.pacing.rows.flatMap(row => row.failures));
    resize(width, height);
  }

  if (full || args.includes("--sky")) report.sky = await checkSky(dawn);
  if (full || args.includes("--descent")) {
    prog.actions.visit(1389, 0, 0, 2);
    arrival(prog, "ringDepth");
    tick(0);
    assert.equal(prog.tables.Bodies.climate[f.home[0]], 7);
    assert(show.active.march && show.active.particles);
    report.ringDepth = await checkCloudDepth(dawn);
    report.cloudColumns = await checkCloudColumns(dawn);
    report.descent = await checkDescent(dawn);
    // Keep one simulation clock for the entire guided descent. Sample
    // every fourth 120 Hz step, including the handoff between renderers.
    begin([0, 0, 0, 0], "orbit");
    const mode = () => engine.HULL_LAYOUT.enums.Motion[prog.tables.Helm.mode[0]];
    while (mode() === "Climb") prog.actions.step(DT);
    assert.equal(mode(), "Orbit");
    prog.actions.orbit_land();
    const heights = [500, 200, 115, 60, 27, 14, 11.5, 8, 5, prog.actions.cloud_base_km(), 1.5, 0.3];
    const frames = [], approach = [];
    let count = 0, previous, peak = 0, peakHeight = 0;
    while (mode() === "Descent") {
      tick(4);
      const frame = await pixels();
      const heightKm = f.height[0];
      if (heightKm <= heights[frames.length]) {
        frames.push(frame);
        approach.push({ heightKm, time: f.time[0], frame: count });
      }
      // Compare the full viewport on a uniform pixel grid. Preserve
      // ordinary parallax and record the largest change on the way down.
      if (previous) {
        let sum = 0;
        for (let y = 0; y < size.height; y += 4) {
          for (let x = 0; x < size.width; x += 4) {
            const i = (y * size.width + x) * 4;
            for (let c = i; c < i + 3; c++) sum += Math.abs(frame[c] - previous[c]);
          }
        }
        const mean = sum / (3 * Math.ceil(size.width / 4) * Math.ceil(size.height / 4));
        if (mean > peak) {
          peak = mean;
          peakHeight = heightKm;
        }
      }
      previous = frame;
      count++;
    }
    assert.equal(mode(), "Skim");
    assert.equal(frames.length, heights.length);
    assert(approach.every((row, i) => i === 0 || row.time > approach[i - 1].time));
    // Apply the same 8-bit frame-change ceiling as the decoded films.
    assert(peak < 26, "Descent cut at " + peakHeight + " km");
    report.cloudDescent = { approach, count, peak, peakHeight };
    console.log("Continuous descent", report.cloudDescent);
    execFileSync("ffmpeg", [
      "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
      "-s", `${size.width}x${size.height}`, "-i", "pipe:0", "-vf", "scale=640:360:flags=lanczos,tile=3x4",
      "-pix_fmt", "rgb24", "-frames:v", "1", join(out, "cloud-descent.png"),
    ], { input: Buffer.concat(frames) });
    currentRoute = "";
  }
  for (const shot of selected) await capture(shot);

  const giants = selected.filter(shot => shot.giant);
  if (giants.length === 6) {
    const cells = giants.flatMap(s => ["-i", join(out, s.name + ".png")]);
    const squares = giants.map((_, i) => `[${i}]crop=ih:ih,scale=640:640:flags=lanczos[g${i}]`).join(";");
    execFileSync("ffmpeg", [
      "-y", "-loglevel", "error", ...cells, "-filter_complex",
      `${squares};${giants.map((_, i) => `[g${i}]`).join("")}hstack=inputs=6`,
      "-frames:v", "1", join(out, "giant-diversity.png"),
    ]);
  }

  if (full || args.includes("--eclipse")) {
    // Keep the white dwarf on the optical axis and fly sideways out of
    // totality. Use the actual post-tonemap pixels and unmodified radii.
    const { Bodies, Helm } = prog.tables;
    const unit = v => v.map(x => x / Math.hypot(...v));
    report.eclipses = [];
    for (const [body, slot] of [["planet", 0], ["moon", 11]]) {
      prog.actions.visit(0, 0, 0, slot);
      prog.actions.take_control();
      const center = [...Bodies.pos.slice(4 * slot, 4 * slot + 3)];
      const radial = unit(center);
      const side = unit([radial[2], 0, -radial[0]]);
      const radius = Bodies.radius[slot];
      const luminance = [];
      for (const angle of [0, 0.3]) {
        const n = radial.map((v, k) => v * Math.cos(angle) + side[k] * Math.sin(angle));
        f.normal.set(n);
        f.height[0] = 5 * radius;
        f.forward.set(unit(center.map((v, k) => -v - n[k] * 6 * radius)));
        f.up.set([0, 1, 0]);
        f.speed[0] = 0;
        Helm.throttle[0] = 0;
        prog.actions.step(0);
        assert.equal(f.home[0], slot);
        assert(Math.hypot(...[0, 1, 2].map(k => f.sun[k] - f.forward[k])) < 0.00001);
        do { show.frame(dawn.view, 0); } while (!show.arrival.ready);
        const frame = await savePng(join(out, body + (angle === 0 ? "-totality.png" : "-egress.png")));
        const pixel = 4 * ((size.height >> 1) * size.width + (size.width >> 1));
        luminance.push((frame[pixel] + frame[pixel + 1] + frame[pixel + 2]) / (3 * 255));
      }
      const [totality, egress] = luminance;
      assert(totality < 0.12 && egress > 0.77, "Stellar depth test failed for " + body);
      report.eclipses.push({ body, totality, egress });
    }
    currentRoute = "";
    console.log("Stellar eclipses", report.eclipses);
  }

  if (selected.length === shots.length) {
    const weather = new Set(report.shots.flatMap(s => s.weather ? [s.weather.kind] : []));
    assert.deepEqual(weather, new Set([1, 2, 3, 4, 5, 6, 7]));
    assert.deepEqual(new Set(report.shots.map(s => s.climate)), new Set([0, 1, 2, 3, 4, 5, 6, 7, 8]));
    assert.deepEqual(new Set(report.shots.map(s => s.tier)), new Set([0, 1, 2, 3]));
    const cells = gallery.flatMap(s => ["-i", join(out, s.name + ".png")]);
    const scaled = gallery.map((_, i) => `[${i}]scale=800:450:flags=lanczos[s${i}]`).join(";");
    const gridLayout = gallery.map((_, i) => `${(i % 4) * 800}_${Math.floor(i / 4) * 450}`).join("|");
    execFileSync("ffmpeg", [
      "-y", "-loglevel", "error", ...cells, "-filter_complex",
      `${scaled};${gallery.map((_, i) => `[s${i}]`).join("")}xstack=inputs=${gallery.length}:layout=${gridLayout}:fill=black`,
      "-frames:v", "1", join(out, "contact-sheet.png"),
    ]);
    console.log("Wrote contact sheet ->", join(out, "contact-sheet.png"));
  }

  for (const shot of selected) {
    if (full || args.includes("--motion") || shot.regime === "Surface") await motion(shot);
  }

  if (showcase) {
    await media(
      [shots[0], shots[2], shots[3], shots[4]],
      resize,
      seek,
      pixels,
    );
  }

  if (doBench) {
    for (const [w, h] of [[1600, 900], [3456, 2234]]) {
      currentRoute = "";
      resize(w, h);
      for (const shot of selected) await benchmark(shot, 90);
    }
  }
} finally {
  report.leaks = await dawn.close();
  console.log("leaks", report.leaks, "uncaptured", gpuErrors.length);
}

if (full) writeFileSync(join(out, "report.json"), JSON.stringify(report, null, 2) + "\n");
assert.equal(gpuErrors.length, 0);
assert.equal(report.leaks.liveBuffers, 0);
assert.equal(report.leaks.liveTextures, 0);
assert.equal(report.leaks.msaaStoreViolations, 0);
assert.equal(gateFailures.length, 0, gateFailures.join("\n"));
