// Independent double-precision checks of production orbital physics,
// weather, materials and biosphere data across signed sectors.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { loadEngine, out } from "./load-engine.mjs";
import { hash32, random } from "./train-utils.mjs";

const sectors = 8192;
const seed = 0x9fb258;
const rng = random(seed);
const engine = await loadEngine();
const sim = await engine.createProgram();
const { actions: a, tables: { System: s, Bodies: b, Orbits: o, PlanetNN } } = sim;
const zeros = n => Array(n).fill(0);
const pct = (n, total) => +(100 * n / total).toFixed(3);
const bands = ["barren", "microbial", "floraOrReef", "fauna"];
const maskNames = ["none", "sky", "land", "sky+land", "sea", "sky+sea", "land+sea", "all"];
const tiers = zeros(4), moons = zeros(4), masks = zeros(8), liquids = zeros(5);
const floraKinds = zeros(5);
const size = [], spacing = [], lunar = [];
const envelopes = { I: 0, II: 0, III: 0, IV: 0, V: 0, methane: 0 };
const jets = [], contrasts = [], eddies = [], storms = zeros(4);
const weatherKinds = zeros(8);
let waterCount = 0, waterSum = 0, overcast80 = 0, clear50 = 0;
let methaneCount = 0, methaneSum = 0, methaneMax = 0, cloudy = 0, overcast85 = 0;
let temperateWater = 0, waterRain = 0, cloudyMethane = 0, methaneRain = 0;
let brineCount = 0, sulfur = 0;
let hexagons = 0;
const minerals = ["hematite", "obsidian", "chalk", "sulfur", "verdigris", "slate", "cobalt", "amber"];
const colours = zeros(8), worldMasks = zeros(8), step = zeros(3);
const habitats = ["flora", "sky", "land", "sea", "reef", "fungus", "spores"].map(name => ({
  name, radii: [], separation: [], contiguous: [],
}));
let planets = 0, giants = 0, cold = 0, ringedGiants = 0, ringedRock = 0, clear = 0;
let reefs = 0, spores = 0, airless = 0, voids = 0, cradles = 0, maxHabitatError = 0;
let maxResidual = 0, maxRadiusError = 0, minClearance = Infinity;
let maxAngleError = 0, maxShellError = 0;
const unique = new Set(), residues = new Set();
const rand = (key, stream) => (hash32(key ^ Math.imul(stream, 2654435769)) >>> 8) / 16777216;
const close = (x, y, epsilon, name) => assert(Math.abs(x - y) <= epsilon, name + " " + x + " ≠ " + y);
function bound(x, low, high, name) {
  assert(x >= low && x <= high, name + " " + x + " outside [" + low + ", " + high + "]");
}
function smooth(lo, hi, x) {
  const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
}
function observe(row, z, index) {
  const radius = Math.hypot(...z);
  bound(radius, 1.5 - 1e-6, 2.2 + 1e-6, row.name + " shell");
  const target = 1.5 + 0.7 * ((hash32(index ^ 0x8da6b343) >>> 8) / 16777216);
  maxShellError = Math.max(maxShellError, Math.abs(target - radius));
  for (let pair = 0; pair < 4; pair++) {
    const step = pair & 1 ? 0x91e10da5 : 0xc13fa9a9;
    const shift = hash32((index >>> 5) ^ Math.imul(pair + 1, 2246822519));
    const theta = ((Math.imul(index, step) + shift) >>> 8) * (2 * Math.PI / 16777216);
    const delta = Math.atan2(z[2 * pair + 1], z[2 * pair]) - theta;
    maxAngleError = Math.max(maxAngleError, Math.abs(Math.atan2(Math.sin(delta), Math.cos(delta))));
  }
  row.radii.push(radius);
  if (row.prev) {
    const distance = Math.hypot(...z.map((v, i) => v - row.prev[i]));
    row.separation.push(distance);
    if (index === ((row.index + 1) >>> 0)) row.contiguous.push(distance);
  }
  row.prev = z;
  row.index = index;
}
function quantiles(values) {
  values.sort((x, y) => x - y);
  return [0, 0.05, 0.5, 0.95, 1].map(p => +values[Math.floor((values.length - 1) * p)].toFixed(4));
}
function fractions(names, counts, total) {
  return Object.fromEntries(names.map((name, i) => [name, pct(counts[i], total)]));
}

try {
  a.reset();
  const meridian = b.cloud_cover[0];
  bound(meridian, 0.38, 0.52, "Meridian broken cumulus");
  assert.equal(b.weather_kind[0], 0);
  for (let n = 0; n < sectors; n++) {
    // The low bits of adjacent LCG draws alternate. Permute before
    // sampling 8-sector lattice cells so all 512 residue triples occur.
    const x = hash32(rng.int()) | 0, y = hash32(rng.int()) | 0, z = hash32(rng.int()) | 0;
    residues.add((x & 7) * 64 + (y & 7) * 8 + (z & 7));
    assert(x || y || z);
    unique.add([x, y, z].join());
    a.seed_system(x, y, z);
    const field = a.galactic_field(x, y, z);
    assert.equal(field, s.habitability[0]);
    bound(field, 0, 1, "galactic field");
    if (field < 0.1) voids++;
    if (field > 0.9) cradles++;
    step[0] += Math.abs(field - a.galactic_field((x + 1) | 0, y, z));
    step[1] += Math.abs(field - a.galactic_field(x, (y + 1) | 0, z));
    step[2] += Math.abs(field - a.galactic_field(x, y, (z + 1) | 0));

    const solar = [s.spectral[0], s.spectral2[0]].slice(0, s.star_count[0])
      .reduce((m, type, j) => m + (type === 9 ? 1.43 : type === 8 ? 0.71 : 0.45 + 0.000325 * b.radius[24 + j]), 0);
    const last = s.planet_count[0] - 1;
    size.push(o.get_axis(last));
    const time = Math.fround((n + 0.5) * 7.31);
    a.ephemeris(time);
    const expected = b.pos.slice();
    a.ephemeris(0);
    a.ephemeris(time);
    assert.deepEqual(b.pos, expected, "Seeking changed a closed-form orbit");
    if (s.star_count[0] >= 2) {
      const sep0 = Math.hypot(s.sun2_epoch[0], s.sun2_epoch[1], s.sun2_epoch[2]);
      const sepT = Math.hypot(s.sun2_pos[0], s.sun2_pos[1], s.sun2_pos[2]);
      close(sepT / sep0, 1, 1e-6, "binary separation");
      close(s.sun2_motion[0] / (0.012 * Math.sqrt(solar) * (50000 / sep0) ** 1.5), 1, 1e-6, "binary motion");
      assert.deepEqual([...b.pos.slice(100, 103)], [...s.sun2_pos.slice(0, 3)], "binary position sync");
    }
    for (let i = 0; i < 24; i++) {
      if (!b.radius[i]) continue;
      const axis = o.get_axis(i), parent = i & 7;
      const eccentricity = b.eccentricity[i];
      const mean = o.get_mean(i);
      assert.equal(mean, Math.fround(o.get_epoch(i) + Math.fround(o.get_motion(i) * time)));
      const [px, py, pz] = [0, 1, 2].map(k => b.pos[4 * i + k] - (i < 8 ? 0 : b.pos[4 * parent + k]));
      const q = py * o.get_tilt_sin(i) + pz * o.get_tilt_cos(i);
      const anomaly = Math.atan2(q / Math.sqrt(1 - eccentricity ** 2), px + eccentricity * axis);
      const residual = anomaly - eccentricity * Math.sin(anomaly) - mean;
      const error = Math.abs(Math.atan2(Math.sin(residual), Math.cos(residual)));
      maxResidual = Math.max(maxResidual, error);
      // Parent-centred subtraction at 500,000 km loses up to one f32 ULP.
      bound(error, 0, 2e-6 + (i < 8 ? 0 : 0.06 / axis), "Kepler residual");
      const km = b.physical_radius_km[i], kg = b.mass_kg[i], coldK = b.equilibrium_k[i];
      const temp = b.surface_k[i], pressure = b.pressure_bar[i];
      const kind = b.climate[i], giant = kind === 7, liquid = b.liquid[i];
      const key = b.key[i];
      const shape = giant ? key : i < 8 ? key & 0xffffffc0 : key & 0xffffff83;
      const gas = giant ? 0.002016 : 0.028014;
      const lambda = 6.6743e-11 * kg * gas / (8.3144626 * coldK * km * 1000);
      close(b.jeans_lambda[i] / lambda, 1, 1e-6, "Jeans parameter");
      close(b.retention[i], Math.exp(-240000 * (1 + lambda / 4) * Math.exp(-lambda / 4)), 4e-6, "retention");
      close(b.air_density[i], pressure * 100000 * gas / (8.3144626 * temp), 2e-6 * (1 + b.air_density[i]), "density");
      const gravity = 6.6743e-11 * kg / (km * 1000) ** 2;
      const inventory = (i < 8 ? 4.2e-6 : 2.1e-5) * rand(shape, 29) ** 2.4;
      const column = giant ? 85000 : inventory * kg / (4 * Math.PI * (km * 1000) ** 2);
      close(gravity, b.gravity[i], 1e-6 * gravity, "surface gravity");
      close(pressure, gravity * column * 1e-5 * b.retention[i], 1e-6 * (1 + pressure), "column pressure");
      close(temp / coldK, (1 + 0.64 * Math.sqrt(pressure)) ** 0.25, 1e-6, "greenhouse");
      const wet = liquid > 0 && liquid !== 4;
      const window = (freeze, p0, latent, critical) => temp > freeze && temp < critical && pressure > p0 &&
        pressure > p0 * Math.exp(latent * (1 / freeze - 1 / temp));
      const water = window(273.16, 0.00611657, 5210, 647.1);
      const methane = window(90.67, 0.1169, 1030, 190.6);
      const solvent = !giant && !(i >= 8 && b.tidal_heat[i] > 170);
      assert.equal(liquid === 1 || liquid === 2, water && solvent, "Water phase");
      assert.equal(liquid === 3, methane && solvent, "Methane phase");
      assert.equal(b.ocean_flag[i], Number(liquid !== 0));
      assert.equal(b.ocean_frac[i] > 0, wet);
      assert.equal(b.wind_hz[i] > 0, pressure > 0.003);
      assert.equal(b.surf_depth[i] > 0, wet && b.life_tier[i] > 0);
      close(b.ocean_frac[i], wet ? smooth(0, 1, rand(shape, 29)) : 0, 2e-7, "solvent coverage");
      const flux = s.luminosity[0] / b.orbit_au[i] ** 2;
      const tide = b.tidal_heat[i];
      close(b.insolation[i] / flux, 1, 2e-7, "insolation");
      let evaporation = 0;
      if (wet) {
        const [freeze, p0, latent, critical] = liquid === 3 ? [90.67, 0.1169, 1030, 190.6] : [273.16, 0.00611657, 5210, 647.1];
        const vapour = p0 * Math.exp(latent * (1 / freeze - 1 / temp));
        assert(temp > freeze && temp < critical && pressure > p0 && pressure > vapour);
        const ocean = smooth(0, 1, rand(shape, 29));
        const aer = ocean * vapour / Math.sqrt(temp * pressure);
        const power = Math.max(0, flux * (1 - b.albedo[i]) + tide / 340.25);
        const rad = 0.011 * ocean * power / (liquid === 3 ? 0.51 : 2.45);
        evaporation = aer * rad / Math.sqrt(aer ** 2 + rad ** 2 + 1e-12);
        close(b.evaporation[i], evaporation, 4e-6 * evaporation, "Budyko evaporation");
        assert(b.evaporation[i] > 0 && b.evaporation[i] <= Math.min(aer, rad) * 1.000004);
      } else {
        assert.equal(b.evaporation[i], 0);
        if (!giant) assert.equal(b.cloud_cover[i], 0, "Dry cloud deck");
      }
      // Recreate the physical decoder channels for this slot. The live
      // decoder holds only the last body seeded, not a system-wide array.
      a.decode_planet((s.chart[0] + i) >>> 0, b.insolation[i], kg, tide,
        s.spectrum[0], s.spectrum[1], s.spectrum[2], Number(i >= 8), Number(giant));
      const wx = PlanetNN.unit[23], gain = PlanetNN.unit[24];
      const phase = rand(key, 52);
      const supply = evaporation * (1.1 - 0.2 * phase);
      const cover = giant ? 0.68 + 0.295 * wx : 0.98 * supply / (supply + 0.0015);
      close(b.cloud_cover[i], cover, 2e-6, "cloud cover");
      const air = smooth(0.003, 0.23, pressure);
      let weather = 0, strength = 0;
      if (!giant && air > 0) {
        if (liquid === 4) {
          weather = 4;
          strength = 0.45 + 0.5 * wx;
        } else if (kind === 1 && !liquid) {
          if (wx > 0.35) {
            weather = 2;
            strength = 0.3 + 0.6 * wx;
          }
        } else if (liquid === 3 && cover > 0.115 && wx > 0.4) {
          weather = 6;
          strength = 0.43 + 0.53 * wx;
        } else if (liquid === 2 && cover > 0.42 && wx < 0.55) {
          weather = 7;
          strength = 0.85 - 0.58 * wx;
        } else if (b.flora_kind[i] === 4 && wx > 0.18) {
          weather = 5;
          strength = 0.45 + 0.55 * wx;
        } else if (!liquid && wx > 0.48) {
          weather = 3;
          strength = 0.25 + 0.55 * wx;
        } else if ((liquid === 1 || liquid === 2) && cover > 0.42 && wx > 0.6 && phase < 0.44) {
          weather = 1;
          strength = 0.4 + (wx - 0.6) * 1.25;
        }
      }
      assert.equal(b.weather_kind[i], weather, "weather at " + [x, y, z, i]);
      close(b.weather_intensity[i], Math.min(1, air * (giant ? gain : strength * (0.42 + gain))), 3e-7, "weather intensity");
      weatherKinds[weather]++;
      const cloud = b.cloud_cover[i];
      if (!giant && cloud > 0) {
        cloudy++;
        if (cloud > 0.85) overcast85++;
      }
      if (liquid === 1 || liquid === 2) {
        waterCount++;
        waterSum += cloud;
        if (cloud > 0.8) overcast80++;
        if (cloud < 0.5) clear50++;
        if (liquid === 2) {
          brineCount++;
          if (weather === 7) sulfur++;
        } else if (temp < 352) {
          // Same upper temperature as the temperate land habitat.
          temperateWater++;
          if (weather === 1) waterRain++;
        }
      } else if (liquid === 3) {
        methaneCount++;
        methaneSum += cloud;
        methaneMax = Math.max(methaneMax, cloud);
        if (cloud > 0.1) {
          cloudyMethane++;
          if (weather === 6) methaneRain++;
        }
      }

      const tier = b.life_tier[i];
      const land = !giant && b.ocean_frac[i] < 0.89 && b.gravity[i] < 21.57463 && temp > 211 && temp < 352;
      const lift = b.air_density[i] / b.gravity[i] > 0.095;
      const score = b.habitability[i];
      const brine = smooth(i >= 8 ? 162 : 170, 249, temp + Math.min(65, 13 * tide)) * (1 - smooth(314, 382, temp));
      const substrate = brine * (0.52 + 0.43 * rand(shape, 29));
      const available = giant ? 0.78 * smooth(91, 178, temp) : wet ? 1 : substrate;
      const gradient = flux + tide / 340.25;
      const energy = Math.sqrt(gradient / (gradient + 0.08)) * (1 - smooth(2, 6, gradient));
      const spin = 0.36 + 0.64 * rand(shape, 57);
      const dynamo = Math.min(1, Math.sqrt(spin * gravity / 4.8 + (i >= 8 ? 0.75 : 0)));
      const shield = b.retention[i] * Math.sqrt(pressure / (pressure + 0.024));
      const habitat = liquid === 4 || pressure <= 0.003 ? 0 : available * energy * shield * dynamo;
      maxHabitatError = Math.max(maxHabitatError, Math.abs(score - field * habitat));
      const expectedTier = score < 0.166 || (giant && score < 0.34) ? 0 :
        score >= 0.502 && (lift || land || wet) ? 3 : score >= 0.217 && (land || wet) ? 2 : 1;
      assert.equal(tier, expectedTier);
      const enabled = [b.has_sky_life[i], b.has_land_life[i], b.has_sea_life[i]];
      const mask = enabled[0] + 2 * enabled[1] + 4 * enabled[2];
      assert.deepEqual(enabled, [lift, land, wet].map(ok => Number(ok && tier === 3)));
      assert.equal(tier === 3, mask !== 0);
      worldMasks[mask]++;
      if (!giant && !wet && (liquid === 4 || pressure < 0.23 || !land)) {
        // Classify the decoded rock RGB, independent of the band selector.
        const [red, green, blue] = b.rock_hi.subarray(i * 4, i * 4 + 3);
        const high = Math.max(red, green, blue), range = high - Math.min(red, green, blue);
        const sector = high === red ? (green - blue) / range :
          high === green ? 2 + (blue - red) / range : 4 + (red - green) / range;
        const hue = (1 + sector / 6) % 1;
        const band = high < 0.2 ? 1 : high > 0.75 ? 2 : hue < 0.05 || hue > 0.95 ? 0 :
          hue < 0.125 ? 7 : hue < 0.25 ? 3 : hue < 0.55 ? 4 : hue < 0.69 ? 6 : 5;
        const centre = [0.012, 0.665, 0.142, 0.158, 0.471, 0.742, 0.633, 0.097][band];
        const delta = Math.abs(centre - hue);
        bound(Math.min(delta, 1 - delta), 0, 0.01801, minerals[band]);
        colours[band]++;
      } else if (!giant) {
        const bright = Math.max(...b.rock_hi.subarray(4 * i, 4 * i + 3));
        const dark = Math.max(...b.rock_lo.subarray(4 * i, 4 * i + 3));
        bound(bright, 0.34, 0.58, "weathered highlight");
        bound(dark, 0.052, 0.117, "weathered shadow");
      }
      assert.equal(Boolean(b.flora_kind[i]), tier >= 2 && land);
      assert.equal(Boolean(b.has_reef[i]), tier >= 2 && wet);
      if (tier === 2) assert(b.flora_kind[i] || b.has_reef[i]);
      if (tier < 2) assert.equal(b.biolum_strength[i], 0);
      // These are world decoder outputs. Ambient playback only consumes
      // wind, resonance and surf, independent of the life classification.
      const audible = pressure > 0.003;
      close(b.wind_hz[i], audible ? 110 + 620 * PlanetNN.unit[26] : 0, 0.00005, "wind frequency");
      close(b.wind_q[i], audible ? 0.36 + 3.6 * PlanetNN.unit[27] : 0, 4e-7, "wind resonance");
      close(b.surf_depth[i], wet && tier > 0 ? 0.18 + 1.38 * PlanetNN.unit[28] : 0, 2e-7, "surf depth");
      if (tier < 3) assert.equal(b.bio_hz[i] + b.bio_warmth[i] + b.call_interval[i], 0);
      else {
        close(b.bio_hz[i], 48 + 112 * PlanetNN.unit[29], 0.00002, "biosphere frequency");
        assert.equal(b.bio_warmth[i], PlanetNN.unit[30]);
        close(b.call_interval[i], 6 + 20 * PlanetNN.unit[31], 0.000002, "biosphere interval");
      }
      if (b.weather_kind[i] === 5) assert.equal(b.flora_kind[i], 4);
      if (field < 0.1) assert.equal(tier, 0);
      assert(b.habitability[i] <= field + 1e-6);
      const index = b.diversity_key[i];
      assert.equal(index, (s.chart[0] + i) >>> 0);
      assert.equal(b.bio_seed[i], key);
      const j = i * 4;
      const latent = [...b.flora_latent.slice(j, j + 4), ...b.flora_latent_b.slice(j, j + 4)];
      assert.deepEqual(latent, [...PlanetNN.input.subarray(8, 16)], "Stale biosphere coordinates");
      for (const channel of b.flora_tint.subarray(j, j + 3)) bound(channel, 0, 1, "biosphere tint");
      const flags = [b.flora_kind[i], ...enabled, b.has_reef[i], b.flora_kind[i] === 4, b.weather_kind[i] === 5];
      for (const [k, present] of flags.entries()) {
        if (present) observe(habitats[k], latent, index);
      }
      if (i >= 8) {
        moons[tier]++;
        const ratio = axis / b.radius[parent];
        lunar.push(ratio);
        close(o.get_motion(i) / (0.14 / ratio ** 1.5), 1, 1e-6, "moon motion");
        bound(ratio, 3.39999, 5.67001, "moon radius");
        close(ratio, b.separation_km[i] / b.physical_radius_km[parent], 2e-6, "moon scale");
        bound(b.separation_km[i] / b.hill_km[parent], 0, 0.48, "moon Hill separation");
        bound(b.separation_km[i] * (1 + eccentricity) / b.hill_km[parent], 0, 0.49, "prograde apoapsis");
        continue;
      }
      const motion = 0.012 * Math.sqrt(solar) * (50000 / axis) ** 1.5;
      close(o.get_motion(i) / motion, 1, 1e-6, "planet motion");
      const physical = s.orbit_clear[0] + s.orbit_scale[0] * b.orbit_au[i] ** 0.72;
      maxRadiusError = Math.max(maxRadiusError, Math.abs(axis - physical));
      close(axis / physical, 1, 1e-6, "power law");
      if (i) {
        spacing.push(axis - o.get_axis(i - 1));
        const gap = axis * (1 - eccentricity) - o.get_axis(i - 1) * (1 + b.eccentricity[i - 1]);
        minClearance = Math.min(minClearance, gap);
        assert(gap > 0, "Crossing orbits");
      }
      const hill = 149597870.7 * b.orbit_au[i] * (1 - eccentricity) * Math.cbrt(kg / (3 * solar * 1.98847e30));
      const roche = 0.00244 * Math.cbrt(kg / (4 * Math.PI / 3 * (giant ? 1000 : 2850)));
      close(b.hill_km[i] / hill, 1, 1e-6, "Hill radius");
      close(b.roche_km[i] / roche, 1, 1e-6, "Roche limit");
      const periapsis = km * (3.55 + 0.91 * rand(key, 141)) * (1 - 0.53 * rand(key, 142) ** (giant ? 1.44 : 11.8));
      assert.equal(b.density[i] > 0, hill > 12 * roche && (!giant || coldK < 170) && periapsis < roche);
      if (b.density[i] > 0) {
        assert(b.hill_km[i] > 12 * b.roche_km[i] && b.inner[i] < b.outer[i]);
        assert(b.outer[i] * km < b.roche_km[i] + 0.1);
        if (giant) {
          assert(coldK < 170);
          ringedGiants++;
        } else ringedRock++;
      }
      if (giant) {
        giants++;
        if (coldK < 170) cold++;
        const methane = (key & 3) === 1;
        const group = methane ? "methane" : coldK < 160 ? "I" : coldK < 320 ? "II"
          : coldK <= 850 ? "III" : coldK < 1500 ? "IV" : "V";
        envelopes[group]++;
        assert.equal(a.planet_key((x + 5403048) | 0, y, z, i) >>> 0, key);
        bound(b.band_freq[i], 0, 45, "jet frequency");
        bound(b.band_contrast[i], 0.04, 1, "band contrast");
        bound(b.eddy[i], 0, 1, "eddy strength");
        bound(b.polar_hex[i], 0, 1, "hexagonal vortex");
        bound(b.storm_count[i], 0, 3, "storm count");
        bound(b.thermal_glow[i], 0, 1, "thermal emission");
        assert.equal(b.thermal_glow[i] > 0, coldK > 850);
        if (methane) assert(coldK < 130 && b.band_freq[i] < 10);
        if (b.polar_hex[i] > 0.9) {
          assert(!methane && coldK < 160);
          hexagons++;
        }
        assert(b.giant_hi[4 * i] > b.giant_lo[4 * i]);
        jets.push(b.band_freq[i]);
        contrasts.push(b.band_contrast[i]);
        eddies.push(b.eddy[i]);
        storms[b.storm_count[i]]++;
      } else {
        assert.equal(b.band_freq[i] + b.eddy[i] + b.storm_count[i] + b.polar_hex[i] + b.thermal_glow[i], 0);
      }
      if (pressure <= 0.003) airless++;
      if (!b.cloud_cover[i]) clear++;
      if (b.has_reef[i]) reefs++;
      if (b.weather_kind[i] === 5) spores++;
      planets++;
      tiers[tier]++;
      masks[mask]++;
      liquids[liquid]++;
      floraKinds[b.flora_kind[i]]++;
    }
  }
  assert.equal(unique.size, sectors);
  assert.equal(residues.size, 512);
  bound(maxAngleError, 0, 1e-6, "R2 azimuth");
  bound(maxShellError, 0, 1e-6, "shell radius");
  bound(maxHabitatError, 0, 1e-6, "galactic field times habitat quality");
  const meanFieldStep = step.map(x => x / sectors);
  assert(voids > 0 && cradles > 0 && meanFieldStep.every(x => x > 0 && x < 0.15));
  const satellites = moons.reduce((sum, n) => sum + n, 0);
  const combined = tiers.map((count, i) => count + moons[i]);
  const sample = { seed, sectors, latticeOffsets: residues.size, planets, satellites, voids, cradles, meanFieldStep, maxHabitatError };
  const planetPct = {
    ...fractions(bands, tiers, planets),
    liquid: pct(liquids[1] + liquids[2] + liquids[3], planets), methane: pct(liquids[3], planets),
    lava: pct(liquids[4], planets), clear: pct(clear, planets), airless: pct(airless, planets),
    ringsColdGiants: pct(ringedGiants, cold), ringsAllGiants: pct(ringedGiants, giants),
    ringsRocky: pct(ringedRock, planets - giants), reefs: pct(reefs, planets), fungal: pct(floraKinds[4], planets),
    sporeWeather: pct(spores, planets),
  };
  assert(Object.values(envelopes).every(count => count > 0) && storms.every(Boolean) && hexagons > 0);
  assert(Math.min(...jets) === 0 && Math.max(...jets) > 44);
  assert(Math.min(...contrasts) < 0.1 && Math.max(...contrasts) > 0.98);
  const clouds = {
    meridian, waterCount, waterMean: waterSum / waterCount, waterOvercast80Pct: 100 * overcast80 / waterCount,
    waterClear50Pct: 100 * clear50 / waterCount, methaneCount, methaneMean: methaneSum / methaneCount,
    methaneMax, cloudy, cloudyOvercast85Pct: 100 * overcast85 / cloudy,
  };
  const rain = {
    temperateWater, waterRain, temperateWaterPct: 100 * waterRain / temperateWater,
    cloudyMethane, methaneRain, cloudyMethanePct: 100 * methaneRain / cloudyMethane,
    brineSulfurPct: 100 * sulfur / brineCount, weatherKinds,
  };
  bound(clouds.waterMean, 0.34, 0.48, "water and brine mean");
  bound(clouds.waterOvercast80Pct, 0, 15, "overcast water and brine %");
  bound(clouds.waterClear50Pct, 50, 100, "mostly clear water and brine %");
  bound(clouds.methaneMean, 0.10, 0.35, "methane mean");
  bound(methaneMax, 0, 0.65, "methane maximum");
  bound(clouds.cloudyOvercast85Pct, 0, 12, "overcast non-giants %");
  bound(rain.temperateWaterPct, 12, 24, "temperate water rain %");
  bound(rain.cloudyMethanePct, 20, 36, "cloudy methane rain %");
  assert(weatherKinds.every(count => count > 0), "Missing weather kind");
  const report = {
    clouds, rain,
    giants: { envelopes, storms, hexagons, jets: quantiles(jets), contrasts: quantiles(contrasts), eddies: quantiles(eddies) },
    sample, planetPct, moonPct: fractions(bands, moons, satellites),
    worldPct: fractions(bands, combined, planets + satellites),
    faunaMaskPct: fractions(maskNames.slice(1), masks.slice(1), tiers[3]),
    allWorldFaunaMaskPct: fractions(maskNames.slice(1), worldMasks.slice(1), combined[3]),
    mineralPct: fractions(minerals, colours, colours.reduce((sum, n) => sum + n, 0)),
    nichePct: fractions(["sky", "land", "sea"], [1, 2, 4].map(bit =>
      masks.reduce((sum, n, mask) => sum + (bit & mask ? n : 0), 0)), planets),
    quantiles: ["min", "p05", "p50", "p95", "max"],
    orbits: { outerKm: quantiles(size), gapKm: quantiles(spacing), lunarParentRadii: quantiles(lunar),
      minClearance, maxResidual, maxRadiusError },
    maxAngleError, maxShellError, biodiversity: {},
  };
  console.log(report);
  for (const [i, [lo, hi]] of [[55, 65], [7, 9], [15, 20], [10, 15]].entries()) {
    bound(100 * tiers[i] / planets, lo, hi, "planet " + bands[i]);
    bound(100 * moons[i] / satellites, lo, hi, "moon " + bands[i]);
    bound(100 * combined[i] / (planets + satellites), lo, hi, "combined " + bands[i]);
  }
  bound(100 * ringedGiants / cold, 25, 35, "frost-line giant rings");
  bound(100 * ringedGiants / giants, 25, 35, "giant rings");
  bound(100 * ringedRock / (planets - giants), 3, 5, "rocky rings");
  assert(size[0] >= 150000 && size.at(-1) <= 500000);
  assert(masks.every(Boolean) && liquids.every(Boolean) && floraKinds.every(Boolean) && reefs && spores);
  assert(colours.every(n => n > 0) && worldMasks.every(Boolean));
  for (const row of habitats) {
    const count = row.radii.length, distances = quantiles(row.separation);
    const summary = { count, norm: quantiles(row.radii), distance: distances, adjacentSlots: quantiles(row.contiguous) };
    assert(distances[1] > 1.5 && distances[2] > 2.5 && summary.adjacentSlots[2] > 2.5);
    report.biodiversity[row.name] = summary;
    console.log(row.name, summary);
  }
  writeFileSync(join(out, "universe-stats.json"), JSON.stringify(report, null, 2) + "\n");
} finally {
  sim.dispose();
}
