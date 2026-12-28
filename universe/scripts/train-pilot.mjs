// Mirrored OpenAI-ES on Universe's actual Wasm flight loop. Every +/-
// pair shares initial slabs, winds, terrain and integration times.
import assert from "node:assert/strict";
import { adam, compile, pack, random } from "./train-utils.mjs";

const rng = random(0xbeac044);
const { createProgram } = await compile("pilot");
const sim = createProgram();
const { actions, tables: { System: sys, Bodies: b, Flight: f, Pilot: pilot } } = sim;
const size = 1140;
const zero = new Float64Array(size);
const weights = new Float64Array(size);
const adjust = adam(weights);
const grad = new Float64Array(size);
const population = 14;
const directions = Array.from({length: population}, () => new Float64Array(size));

// Tie opposite hidden neurons under port/starboard reflection. The two
// controls that change sign are yaw and roll. This prevents learning a
// permanent left turn from a lucky sequence of asymmetric river bends.
function reflect(v) {
  const mirror = [2,1,0,5,4,3,6,7,8,9,10,11,12,13,14,15];
  for (let j = 0; j < 32; j += 2) {
    for (let i = 0; i < 16; i++) v[(j+1)*16+i] = v[j*16+mirror[i]] * (i === 12 ? -1 : 1);
    v[513+j] = v[512+j];
  }
  for (let j = 0; j < 16; j += 2) {
    for (let i = 0; i < 32; i++) v[544+(j+1)*32+i] = v[544+j*32+(i^1)];
    v[1057+j] = v[1056+j];
  }
  for (let j = 0; j < 4; j++) {
    const sign = j % 2 ? 1 : -1;
    for (let i = 0; i < 16; i += 2) v[1073+j*16+i] = sign*v[1072+j*16+i];
    if (sign < 0) v[1136+j] = 0;
  }
}
for (let i = 0; i < 1072; i++) weights[i] = rng.normal() * (i < 544 ? 0.23 : 0.17);
reflect(weights);

const routes = [0,1,2,3,4,6,"reef"];
const perRoute = 8;
const train = [], test = [];
const sectors = new Set();
actions.reset();
for (const family of routes) {
  const reef = family === "reef";
  for (let n = 0; n < perRoute+4;) {
    const address = [rng.int(),rng.int(),rng.int()];
    actions.seed_system(...address);
    let slot = -1;
    for (let j = 0; j < sys.planet_count[0]; j++) {
      if (reef ? [1,2].includes(b.liquid[j]) : b.climate[j] === family) {
        slot = j;
        break;
      }
    }
    if (slot < 0) continue;
    actions.visit(...address,slot);
    pilot.weights.fill(0);
    if (reef) {
      actions.dive_ocean();
      for (let k = 0; k < 180; k++) actions.step(1/60);
      if (f.submerged[0] !== 1 || f.water_depth[0] < 0.026) continue;
    }
    // Include imperfect initial headings, especially a bank approaching
    // the bow. The starting pose is identical for every policy.
    const yaw = (rng.uniform()-0.5) * 1.92;
    const tangent = f.tangent.slice(0,3);
    f.tangent.set(tangent.map((t,i) => t*Math.cos(yaw)
      + (tangent[(i+1)%3]*f.normal[(i+2)%3] - tangent[(i+2)%3]*f.normal[(i+1)%3]) * Math.sin(yaw)));
    actions.step(0);
    const speed = f.speed[0];
    const world = { address: [...address,slot], family, reef, speed, slab: new Uint8Array(sim.memory.buffer).slice() };
    assert(!sectors.has(address.join()));
    sectors.add(address.join());
    (n < perRoute ? train : test).push(world);
    n++;
  }
}
console.log("OpenAI-ES",train.length,"training sectors,",test.length,"held-out sectors,",routes.length,"environments");

const limit = x => Math.min(1,Math.max(0,x));
function rollout(program,world,policy,hz) {
  const { actions: a, tables: { Flight: flight, Pilot: p } } = program;
  new Uint8Array(program.memory.buffer).set(world.slab);
  p.weights.set(policy);
  const seconds = world.reef ? 14 : 9;
  const steps = seconds * hz;
  let reward = 0, turn = 0, rate = 0, pitchRate = 0;
  let minGap = Infinity, maxRate = 0, peakBank = 0, speed = 0, framing = 0;
  let error = 0, stall = 0;
  const dt = 1 / hz;
  for (let k = 0; k < steps; k++) {
    const prev = flight.roll[0], pitch = flight.pitch[0];
    a.step(dt);
    const x = p.input;
    const yaw = p.command[0], roll = flight.roll[0];
    const velocity = flight.speed[0] / world.speed;
    const gap = flight.height[0] - (x[14] ? Math.max(0,flight.seabed[0]) : flight.seabed[0]);
    const rollRate = (roll-prev) * hz;
    const vertical = (flight.pitch[0]-pitch) * hz;
    const jerk = (Math.abs(rollRate-rate) + Math.abs(vertical-pitchRate)) * hz;
    rate = rollRate;
    pitchRate = vertical;
    minGap = Math.min(minGap,gap);
    peakBank = Math.max(peakBank,Math.abs(roll));
    maxRate = Math.max(maxRate,Math.abs(rate));
    speed += velocity;
    turn += 0.32 * yaw * dt;

    const left = 0.44*x[0] + 0.56*x[3], right = 0.44*x[2] + 0.56*x[5];
    const centre = 0.44*x[1] + 0.56*x[4];
    const wall = Math.max(0,centre) + 0.6*Math.max(0,x[1]) + 0.1*Math.max(0,x[6]);
    const opening = Math.tanh(2.7 * (left-right));
    const valley = limit(0.48 + 0.56*(Math.min(left,right)-centre));
    const vista = (0.42 + 0.58*valley) / (1 + wall*wall);
    const clearance = world.reef ? gap : flight.height[0] - Math.max(flight.seabed[0],0);
    const low = 1 / (1 + Math.max(0,clearance / (world.reef ? 0.055 : 0.33)));
    const pitchGoal = 0.42*Math.tanh(1.8*x[1]+x[6]) + (world.reef ? -0.22 : 0);
    const coordinated = roll + 0.21*yaw;
    const sight = limit(1-Math.abs(p.command[1]-pitchGoal));
    const pace = 1 + 0.36*(1 - 2*limit(wall));
    const steering = 1 - (yaw-0.76*opening)**2;
    const banking = Math.abs(roll)*Math.abs(opening) - 4*coordinated**2;
    const drift = world.reef ? 1-flight.submerged[0] : 0;
    framing += vista;
    error += Math.abs(yaw-0.76*opening);
    if (velocity < 0.25) stall++;
    reward += 0.56*vista + 0.3*low + 0.36*steering + 0.45*banking + 0.12*sight
      + 0.25*velocity - 0.46*(velocity-pace)**2 - 0.038*jerk - 0.24*rate*rate
      - 2.2*limit((0.035-gap)/0.017) - 0.3*drift;
  }
  const fitness = (reward - 3*stall) / steps - 0.085*turn**2;
  assert(Number.isFinite(fitness) && minGap > 0.0179, JSON.stringify({address:world.address,fitness,minGap}));
  return { fitness, minGap, peakBank, maxRate, speed: speed/steps, framing: framing/steps, error: error/steps, stall };
}

const candidate = new Float64Array(size);
const epochs = 36;
for (let epoch = 0; epoch < epochs; epoch++) {
  const sigma = 0.068 - 0.045*epoch/epochs;
  const batch = routes.map((_,j) => train[j*perRoute + (epoch + 3*j)%perRoute]);
  const results = [];
  for (const dir of directions) {
    for (let i = 0; i < size; i++) dir[i] = rng.normal();
    reflect(dir);
    for (const sign of [-1,1]) {
      for (let i = 0; i < size; i++) candidate[i] = weights[i] + sign*sigma*dir[i];
      let fitness = 0;
      for (const episode of batch) fitness += rollout(sim,episode,candidate,10).fitness;
      results.push({ dir, sign, fitness: fitness / batch.length });
    }
  }
  // Centred ranks bound the influence of a single lucky coastline.
  results.sort((a,b) => a.fitness-b.fitness);
  for (const [rank,{dir,sign}] of results.entries()) {
    const utility = sign * (rank/(results.length-1) - 0.5) / (sigma * results.length);
    for (let i = 0; i < size; i++) grad[i] -= utility*dir[i];
  }
  adjust(grad,0.034-0.024*epoch/epochs);
  reflect(weights);
  if ((epoch+1)%6 === 0) console.log("generation",epoch+1,"median",results[population].fitness.toFixed(4));
}

const packed = pack("pilot",weights);
const build = await compile("pilot");
const fresh = build.createProgram();
fresh.actions.reset();
assert.deepEqual(fresh.tables.Pilot.weights.slice(0,size), packed);
const measure = policy => {
  const rows = test.map(world => rollout(fresh,world,policy,120));
  const avg = name => rows.reduce((s,r) => s+r[name],0)/rows.length;
  return { fitness: avg("fitness"), speedRatio: avg("speed"), framing: avg("framing"),
    steeringError: avg("error"), meanPeakBank: avg("peakBank"), worstRollRate: Math.max(...rows.map(r=>r.maxRate)),
    closestMetres: 1000 * Math.min(...rows.map(r=>r.minGap)), stalls: rows.reduce((s,r)=>s+r.stall,0) };
};
const baseline = measure(zero), trained = measure(packed);
console.log("120 Hz held-out flight",{ baseline,trained, uplift: trained.fitness/baseline.fitness-1 });
assert(trained.fitness > baseline.fitness + 0.04);
assert(trained.steeringError < baseline.steeringError);
assert(trained.meanPeakBank > 0.035 && trained.worstRollRate < 0.8 && trained.stalls === 0);
const samples = [];
for (const world of test) {
  const { memory, tables, actions } = fresh;
  new Uint8Array(memory.buffer).set(world.slab);
  tables.Pilot.weights.set(packed);
  // Exercise full-rate steering, past the initial servo handoff.
  tables.Helm.elapsed[0] = 3;
  const start = performance.now();
  for (let i = 0; i < 600; i++) actions.pilot_tick(1/120);
  samples.push((performance.now()-start)*1000/600);
}
samples.sort((a,b)=>a-b);
const p95 = samples[Math.ceil(0.95*samples.length)-1];
console.log("Wasm 7 rays + network + steering µs/tick (median, p95)",samples[14].toFixed(3),p95.toFixed(3));
assert(p95 < 25);
