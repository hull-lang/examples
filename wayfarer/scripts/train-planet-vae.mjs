// Train a conditional VAE. The offline encoder estimates q(z | material).
// Inference uses an R2-stratified direction on a bounded 8-D shell.
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { adam, compile, network, pack, random } from "./train-utils.mjs";

// F⊕, M⊕, tidal W/m², lighting class, body (rock/moon/giant).
// Each digit is a designed intensity from 0 to 9. The groups are
// land    ridge, canyon, karst, mesa, impact, cone, shelf, warp
// sky     Rayleigh hue/saturation, aerosol hue/density
// ground  mineral hue, shadow, light, roughness, metal fraction
// sea     shallow hue, deep value, clarity
// life    foliage hue, glow hue/emission, weather type/intensity, aurora
// sound   wind pitch/Q, surf depth, biosphere pitch/warmth/interval.
const plates = [
  ["Sulfur calderas",   6, 1.1,0,2,"r","21031917","3888","21158","112","109880","852238"],
  ["Glass badlands",    9, 0.8,0,3,"r","22052806","4736","31029","221","208771","872326"],
  ["Basalt falls",    4.8, 1.6,0,4,"r","33031827","5677","22267","214","119672","753347"],
  ["Silicate rain",    21, 1.3,0,5,"r","41021919","6869","21038","120","119992","982238"],
  ["Red magma seas",   12,0.33,0,0,"r","22022935","2838","11048","111","219881","862437"],
  ["Cinder reefs",    5.5, 0.6,0,1,"r","12022846","3868","22257","322","219761","754337"],
  ["Iron escarpment", 3.5, 1.1,0,3,"r","35283715","5536","34676","332","301761","751459"],
  ["Sunward salt pans",3.0,0.35,0,2,"r","23293224","3627","58883","456","311541","630538"],
  ["Ochre dunes",     2.4, 0.6,0,1,"r","15291226","3828","46781","331","421652","760449"],
  ["High desert",     2.9,1.55,0,4,"r","66383215","6635","55773","342","331452","540339"],
  ["Canyon steppe",   1.8, 0.7,0,2,"r","38471136","5716","35771","457","552443","552548"],
  ["Pine sounds",    0.84, 1.2,0,1,"r","68410066","5723","46771","648","254536","256477"],
  ["Emerald gorge",  0.98, 0.9,0,2,"r","39420078","6735","34572","568","374644","466565"],
  ["Flooded dolines",1.07, 0.6,0,3,"r","35910068","7854","55661","489","787754","457675"],
  ["Sunken karst",    1.2, 1.3,0,4,"r","24910088","8863","67762","579","868646","358565"],
  ["Atoll chains",   1.43, 0.5,0,2,"r","23500195","5723","68961","789","448753","439766"],
  ["Tidal rainforest",1.3,1.55,0,0,"r","27510089","3666","34481","477","685874","348376"],
  ["Blue brine",     0.74, 0.5,0,4,"r","64810077","8853","66852","589","889648","568655"],
  ["Storm narrows",  0.88, 1.4,0,3,"r","77410169","6747","44572","457","455987","579284"],
  ["Kelp lagoons",   1.18,0.85,0,1,"r","16410094","4754","54661","488","564643","247584"],
  ["Coral cliffs",    1.5, 1.0,0,3,"r","37820185","6863","65862","679","678543","568665"],
  ["Glacial fjords", 0.57, 1.1,0,1,"r","98211056","6734","67842","658","365668","566445"],
  ["Polar inlets",   0.38,0.45,0,2,"r","87312054","6733","58851","767","487638","657654"],
  ["Ice chimneys",   0.19, 0.9,0,4,"r","93414036","7833","67852","779","687659","675644"],
  ["Snowball",       0.06, 0.3,0,0,"r","84116025","5734","78941","777","322438","664735"],
  ["Methane delta", 0.023, 0.5,0,2,"r","44183146","2828","45372","435","311776","544348"],
  ["Tholin flats",  0.018, 0.4,0,1,"r","32285124","3839","44281","335","421677","534458"],
  ["Nitrogen ice",  0.005, 0.6,0,3,"r","82118014","6742","79831","788","333428","673735"],
  ["Frozen moraine", 0.11, 0.2,0,5,"r","95125015","7842","68862","667","354539","764635"],
  ["Dry satellite",   1.0,0.01,0,2,"m","11019002","2110","34583","222","110000","111459"],
  ["Pitted ice",     0.04,0.004,0.02,3,"m","53119023","5621","67863","457","222113","323735"],
  ["Fractured shell",0.08,0.013,0.36,2,"m","76216045","6722","48852","668","355327","534644"],
  ["Cryo geysers",   0.12,0.02,1.1,4,"m","75215556","7723","57852","668","465437","545645"],
  ["Sulfur fissures",0.11,0.016,4,2,"m","24034927","4776","45257","322","128671","751448"],
  ["Tidal basalt",   0.03,0.03,19,1,"m","22022916","3867","22158","211","119880","862337"],
  ["Resonant rifts", 0.18,0.011,80,5,"m","34012938","5888","31048","223","119982","852239"],
  ["Scorched moon",   8.0,0.006,0.1,3,"m","21026905","4725","32257","211","119662","671428"],
  ["Ammonia ovals",  0.05,172,0,2,"g","00000005","4848","45572","333","111989","871177"],
  ["Cobalt giant",   0.01, 64,0,4,"g","00000007","8867","56761","567","121879","961176"],
  ["Methane bands", 0.006, 48,0,1,"g","00000006","7866","56562","567","121769","861187"],
  ["Polar hexagon",  0.11,268,0,3,"g","00000006","5738","45752","446","121989","981287"],
  ["Copper cyclones", 0.6,314,0,0,"g","00000009","3829","35462","342","110998","991176"],
  ["Hot silicate jet",6.0,390,0,5,"g","00000008","6779","32257","212","112996","991167"],
];

const rng = random(0x90a1fa);
const net = network(16, 24, 32, rng);
const stars = [[1,0.28,0.14],[1,0.58,0.26],[1,0.84,0.52],[0.98,0.93,0.78],[0.9,0.95,1],[0.56,0.78,1.24]];
const norm = a => (Math.sqrt(a) - 1) / (Math.sqrt(a) + 1);
const physical = (f,m,t,s,b) => [norm(f), norm(m), t / (t + 2), ...stars[s], +(b === "m"), +(b === "g")];
const worlds = plates.map(([name,f,m,t,s,b,...digits]) => {
  assert.deepEqual(digits.map(x => x.length), [8,4,5,3,6,6], name);
  const y = Float64Array.from(digits.join(""), v => (Number(v) + 0.25) / 9.5);
  return { x: physical(f,m,t,s,b), y };
});

// Affine posterior heads. Penalize KL(q || N(0,I)) and the finite
// difference of the decoder at two nearby points in the same climate.
const encoder = new Float64Array(16 * 33);
const eg = new Float64Array(encoder.length);
const stepEncoder = adam(encoder);
for (let j = 0; j < 16; j++) {
  for (let k = 0; k < 32; k++) encoder[33*j+k] = 0.02 * rng.normal();
  encoder[33*j+32] = j < 8 ? 0 : -0.5;
}
function encode(y, j) {
  let u = encoder[33*j+32];
  for (let k = 0; k < 32; k++) u += (y[k] - 0.5) * encoder[33*j+k];
  return u;
}
const x = new Float64Array(16);
const neighbor = new Float64Array(16);
const mu = new Float64Array(8);
const sigma = new Float64Array(8);
const a = net.buffer(), b = net.buffer();
const grad = new Float64Array(32);
const smooth = new Float64Array(32);

for (let epoch = 0; epoch < 4400; epoch++) {
  const rate = 0.0008 + 0.009 * (1 - epoch / 4400);
  for (const world of worlds) {
    const { y } = world;
    x.set(world.x);
    x[0] += 0.02 * rng.normal();
    x[1] += 0.04 * rng.normal();
    for (let j = 0; j < 8; j++) {
      mu[j] = encode(y, j);
      sigma[j] = Math.exp(encode(y, j+8));
      x[j+8] = mu[j] + sigma[j] * rng.normal();
    }
    neighbor.set(x);
    for (let j = 8; j < 16; j++) neighbor[j] += 0.12 * rng.normal();
    const pred = net.forward(x,a);
    const adj = net.forward(neighbor,b);
    for (let i = 0; i < 32; i++) {
      smooth[i] = 0.85 * (adj[i] - pred[i]);
      grad[i] = pred[i] - y[i] - smooth[i];
    }
    net.backward(neighbor,b,smooth);
    const dx = net.backward(x,a,grad);
    for (let j = 0; j < 16; j++) {
      const i = j % 8;
      const d = j < 8 ? dx[i+8] + 0.009 * mu[i] :
        dx[i+8] * (x[i+8] - mu[i]) + 0.009 * (sigma[i] ** 2 - 1);
      for (let k = 0; k < 32; k++) eg[33*j+k] += d * (y[k] - 0.5);
      eg[33*j+32] += d;
    }
    // A random prior draw also needs the right climate. Keep the
    // posterior from using the latent axes as a planet ID lookup.
    for (let j = 8; j < 16; j++) x[j] = rng.normal();
    net.forward(x,a);
    for (let i = 0; i < 32; i++) grad[i] = 0.29 * (a.out[i] - y[i]);
    net.backward(x,a,grad);
  }
  net.step(rate);
  stepEncoder(eg,0.38 * rate);
}

const packed = pack("planet",net.weights);
net.weights.set(packed);
let error = 0;
for (const {x: env,y} of worlds) {
  x.set(env);
  for (let j = 0; j < 8; j++) x[j+8] = encode(y,j);
  const out = net.forward(x,a);
  for (let k = 0; k < 32; k++) error += (out[k] - y[k]) ** 2;
}
const rmse = Math.sqrt(error / (worlds.length * 32));
console.log(worlds.length, "archetypes, packed reconstruction RMSE", rmse.toFixed(5));
assert(rmse < 0.085);

const { createProgram } = await compile("planet");
const { actions, tables: { PlanetNN: dna, Bodies: bodies, System: system } } = createProgram();
actions.reset();
assert.deepEqual(dna.weights.slice(0,packed.length),packed);
const close = (actual, expected, name) => assert(Math.abs(actual-expected) <= 0.000004 * Math.max(1e-8,Math.abs(expected)), name);
const morph = ["ridge","canyon","karst","mesa","crater","caldera","shelf"];
const seen = new Set(), weather = new Set();
const forecasts = new Map();
let hot = 0, habitable = 0, living = 0, ice = 0, giants = 0, tidal = 0, crust = 0, sampleCount = 0;
let diff = 0;
const check = random(0xaa45);
for (let n = 0; n < 32768; n++) {
  actions.seed_system(check.int(), check.int(), check.int());
  for (let i = 0; i < 24; i++) {
    if (!bodies.radius[i]) continue;
    const au = bodies.orbit_au[i], flux = bodies.insolation[i], kg = bodies.mass_kg[i];
    const r = bodies.physical_radius_km[i] * 1000, heat = bodies.tidal_heat[i];
    const temp = bodies.equilibrium_k[i], kind = bodies.climate[i], liquid = bodies.liquid[i];
    close(flux,system.luminosity[0] / au ** 2,"inverse-square flux");
    close(bodies.gravity[i],6.6743e-11 * kg / r ** 2,"surface gravity");
    close(temp,((340.25 * flux * (1-bodies.albedo[i]) + heat)/5.6703744e-8) ** 0.25,"radiative equilibrium");
    for (let c = 0; c < 3; c++) close(bodies.star_flux[i*4+c],system.spectrum[c] * flux,"stellar color");
    if (i >= 8) {
      const m = bodies.mass_kg[i & 7], d = bodies.separation_km[i] * 1000;
      const freq = Math.sqrt(6.6743e-11 * m / d ** 3);
      const power = 10.5 * bodies.k2_q[i] * 6.6743e-11 * m**2 * r**5 * freq * bodies.eccentricity[i]**2 / d**6;
      close(heat, power / (4 * Math.PI * r**2), "synchronous tide");
      if (bodies.climate[i & 7] === 7 && heat > 2 && flux < 0.25) {
        assert.equal(kind,2);
        tidal++;
      }
      if (bodies.climate[i & 7] === 7 && heat < 2 && kind === 1) crust++;
    } else {
      assert.equal(heat,0);
      seen.add(kind);
      weather.add(bodies.weather_kind[i]);
      const survey = kind + 8 * liquid;
      const total = forecasts.get(survey) ?? [0, 0, 0, 0];
      total[0]++;
      total[1] += bodies.aurora_strength[i];
      total[2] += bodies.weather_intensity[i];
      if (bodies.flora_kind[i] > 0 && bodies.flora_kind[i] < 5) total[3] += 0.5 + 0.5 * bodies.biolum_strength[i];
      forecasts.set(survey, total);
      if (i) assert(bodies.insolation[i-1] > flux);
      if (kind !== 7) {
        const surface = bodies.surface_k[i];
        if (surface > 465) { assert.equal(liquid,4); hot++; }
        if (liquid === 1 || liquid === 2) {
          assert(surface > 273.16 && bodies.pressure_bar[i] > actions.saturation_bar(surface,0));
          habitable++;
          if (bodies.life_tier[i] >= 2) {
            assert(bodies.has_reef[i]);
            living++;
          }
        }
        if (surface < 125 && !liquid) { assert(kind === 1 || kind === 5); ice++; }
      } else if (temp < 130 && bodies.density[i] > 1) giants++;
    }
    if (kind !== 7) {
      const sum = morph.reduce((acc,key) => acc + bodies["morph_" + key][i],0);
      close(sum,1,"normalized continuous landform weights");
    }
    actions.decode_planet(bodies.diversity_key[i],flux,kg,heat,...system.spectrum.subarray(0,3),+(i >= 8),+(kind === 7));
    net.forward(dna.input,a);
    for (let j = 0; j < 32; j++) diff = Math.max(diff,Math.abs(a.out[j]-dna.unit[j]));
    sampleCount++;
  }
}
console.log(sampleCount,"bodies, Wasm max delta",diff.toExponential(3),{ hot, living, habitable, ice, giants, tidal, crust });
assert(diff < 0.00001);
assert.equal(seen.size,8);
assert.equal(weather.size,8);
assert(hot > 150 && habitable > 500 && ice > 300 && giants > 400 && tidal > 100 && crust > 100);
assert(living > 500 && habitable - living > 500, "Liquid seas must include both living and barren worlds");

// Distil three unobserved survey features. Chart rebases can now score
// every orbit without decoding even one planet on the render thread.
const lines = ["  // BEGIN climate means"];
for (const [key, [count, ...sums]] of [...forecasts].sort(([a],[b])=>a-b)) {
  assert(count > 50);
  lines.push("  " + key + ": [" + sums.map(x => (x/count).toFixed(3)).join(", ") + "],");
}
lines.push("  // END climate means");
const file = "src/scout.ts";
const source = readFileSync(file, "utf8");
const region = /  \/\/ BEGIN climate means\n[\s\S]*?  \/\/ END climate means/;
assert(region.test(source));
const next = source.replace(region, lines.join("\n"));
if (source !== next) writeFileSync(file, next);

function climate(f,m,t,moon,giant) {
  const mean = new Float64Array(32);
  for (let i = 0; i < 1024; i++) {
    actions.decode_planet(i,f,m * 5.9722e24,t,...stars[i % stars.length],moon,giant);
    for (let j = 0; j < 32; j++) mean[j] += dna.unit[j]/1024;
  }
  return mean;
}
const roast = climate(10,0.9,0,0,0), ocean = climate(1,0.9,0,0,0);
const snow = climate(0.08,0.9,0,0,0), jovian = climate(0.08,120,0,0,1);
const io = climate(0.08,0.01,12,1,0), europa = climate(0.08,0.01,0.17,1,0);
console.log("Prior means: hot cones %d, temperate shelves %d, cold ridges %d, giant storms %d, tidal cones %d",
  ...[roast[5], ocean[6], snow[0], jovian[24], io[5]].map(v => v.toFixed(3)));
assert(roast[5] > ocean[5] + 0.45 && ocean[6] > snow[6] + 0.25 && snow[0] > ocean[0] + 0.25);
assert(ocean[20] > roast[20] + 0.2 && ocean[22] > snow[22] + 0.14 && jovian[24] > snow[24] + 0.2);
assert(io[5] > europa[5] + 0.45 && europa[4] > io[4] + 0.25);

// The shell is isotropic. Each coordinate contributes E[r²]/8 of
// the norm, and the decoded world must respond at fixed conditions.
const mean = new Float64Array(8), square = mean.slice(), adjacent = mean.slice();
let difference = 0;
const draws = 8192;
for (let i = 0; i < draws; i++) {
  actions.decode_planet(i, 1, 5.9722e24, 0, 1, 0.84, 0.52, 0, 0);
  const radius = Math.hypot(...dna.input.subarray(8));
  assert(radius >= 1.5 - 1e-6 && radius <= 2.2 + 1e-6);
  if (i === 0) a.out.set(dna.unit);
  for (let j = 0; j < 8; j++) {
    const value = dna.input[j + 8];
    mean[j] += value / draws;
    square[j] += value ** 2 / draws;
    adjacent[j] += value * dna.input[8 + (j + 1) % 8] / draws;
  }
  for (let j = 0; j < 32; j++) difference += (dna.unit[j] - a.out[j]) ** 2 / (32 * draws);
}
assert(mean.every(v => Math.abs(v) < 0.05));
const variance = (1.5 ** 2 + 1.5 * 2.2 + 2.2 ** 2) / 24;
assert(square.every(v => Math.abs(v / variance - 1) < 0.06));
assert(adjacent.every(v => Math.abs(v) < 0.05));
assert(Math.sqrt(difference) > 0.03, "Latent draws collapsed to one world");

// Time the decoder on all six planets and twelve moons of a full
// system, including the JS/Wasm boundary on each call.
actions.seed_system(13, -7, 43);
const slots = Array.from(bodies.radius.keys()).filter(i => i < 24 && bodies.radius[i] > 0);
assert.equal(slots.length, 18);
const [red, green, blue] = system.spectrum;
const timings = [];
const batch = 128;
for (let j = 0; j < 61; j++) {
  const start = performance.now();
  for (let k = 0; k < batch; k++) {
    for (const i of slots) {
      actions.decode_planet(bodies.diversity_key[i], bodies.insolation[i], bodies.mass_kg[i], bodies.tidal_heat[i],
        red, green, blue, Number(i >= 8), Number(bodies.climate[i] === 7));
    }
  }
  timings.push((performance.now() - start) * 1000 / batch);
}
timings.sort((a, b) => a - b);
const median = timings[30], p95 = timings[Math.ceil(0.95 * timings.length) - 1];
console.log("Wasm planet decoder", (median / slots.length).toFixed(3), "µs/body, 18 bodies µs (median, p95)",
  median.toFixed(2), p95.toFixed(2));
assert(p95 < 15);
