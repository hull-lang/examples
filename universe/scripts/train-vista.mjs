// Offline supervision from the real Wasm height field. The expensive
// full corridor is sampled only here. Production needs twelve features.
import assert from "node:assert/strict";
import { compile, network, pack, random } from "./train-utils.mjs";

const rng = random(0x14a518);
const { createProgram } = await compile("vista");
const { actions, tables: { Bodies: bodies, Flight: f, Vista: view, System: system } } = createProgram();
actions.reset();
const clamp = x => Math.max(0,Math.min(1,x));
const bell = x => Math.exp(-x * x);

// Judge the projected composition as well as the flight path. A horizon
// point hidden behind the foreground contributes no silhouette. Two
// distant walls without a navigable channel make a poor arrival.
function quality(i,x) {
  const [h,near,mid,nl,nr,left,right,crest,contrast,side,sun,wet] = x;
  const water = wet > 0;
  const eye = water ? Math.max(0,h) : h;
  let clearance = 1;
  const nx = f.normal[0], ny = f.normal[1], nz = f.normal[2];
  for (let k = 1; k <= 16; k++) {
    const distance = k * 0.225;
    const angle = distance / bodies.radius[i];
    const s = Math.sin(angle), c = Math.cos(angle);
    const rise = actions.surface_height(i, nx*c + f.tangent[0]*s, ny*c + f.tangent[1]*s, nz*c + f.tangent[2]*s) - eye;
    const horizon = (rise - 0.21) / distance;
    clearance = Math.min(clearance, clamp(1 - (horizon + 0.08) * 4));
  }
  const foreground = Math.max((near - 0.21) / 1.1, (mid - 0.21) / 3.6);
  const silhouette = clamp(6 * ((crest - 0.21) / 11 - foreground + 0.05));
  const open = clamp(1 - (near + 0.025) / 0.34) * clamp(1 - mid / 0.9);
  const framed = Math.sqrt(bell((left-0.73)/0.74) * bell((right-0.73)/0.74));
  const shelf = (bell((nl-0.08)/0.31) + bell((nr-0.08)/0.31)) / 2;
  const shore = water ? bell((h+0.15)/0.21) : bell((h-0.21)/0.89);
  const lighting = bell((sun-0.31)/0.26) * (0.38 + 0.62 * side);
  const mountain = bell((crest-1.28)/1.18) * silhouette;
  const composition = 0.25*framed + 0.17*shelf + 0.2*shore + 0.15*lighting
    + 0.15*mountain + 0.08*clamp(contrast/0.73);
  return (0.22 + 0.78 * composition) * (0.13 + 0.46 * clearance + 0.41 * open);
}

// Each sector goes into exactly one split. Stratify by geology so rare
// lava and floodplain seeds do not disappear behind frozen planets.
const counts = new Uint32Array(7);
const keys = new Set();
const train = [], test = [];
const nTrain = 26, nTest = 12;
while (counts.some(n => n < nTrain+nTest)) {
  const sector = [rng.int(),rng.int(),rng.int()];
  actions.seed_system(...sector);
  for (let i = 0; i < system.planet_count[0]; i++) {
    const kind = bodies.climate[i], key = bodies.key[i];
    if (kind === 7 || counts[kind] >= nTrain+nTest || keys.has(key)) continue;
    keys.add(key);
    const rows = [];
    for (let k = 0; k < actions.vista_count(i); k++) {
      if (actions.sample_vista(i,k) < 0) continue;
      const x = view.input.slice();
      rows.push({ k, x, y: quality(i,x) });
    }
    if (counts[kind]++ < nTrain) train.push(...rows);
    else test.push({ address: [...sector,i], rows, kind });
    break;
  }
}
console.log(keys.size,"unique planets,",train.length,"training views,",test.length,"held-out sectors");

// Least-squares comparator on the same 12 features plus an intercept.
const basis = 13;
const gram = Array.from({ length: basis },() => new Float64Array(basis+1));
for (const { x,y } of train) {
  const a = [...x,1,y];
  for (let j = 0; j < basis; j++) {
    for (let i = 0; i <= basis; i++) gram[j][i] += a[i]*a[j];
  }
}
for (let j = 0; j < basis; j++) {
  const diag = gram[j][j];
  assert(diag > 1e-9);
  for (let i = j; i <= basis; i++) gram[j][i] /= diag;
  for (let k = 0; k < basis; k++) {
    if (j === k) continue;
    const factor = gram[k][j];
    for (let i = j; i <= basis; i++) gram[k][i] -= factor * gram[j][i];
  }
}
const linear = x => x.reduce((acc,v,i) => acc + v * gram[i][basis], gram[12][basis]);
const net = network(12,16,1,rng);
const buf = net.buffer(), grad = new Float64Array(1);
for (let epoch = 0; epoch < 96; epoch++) {
  for (let i = train.length - 1; i > 0; i--) {
    const j = Math.floor(rng.uniform() * (i+1));
    [train[i],train[j]] = [train[j],train[i]];
  }
  let batch = 0;
  for (const { x,y } of train) {
    const pred = net.forward(x,buf)[0];
    // Give the best views some extra leverage in the top-one ranking.
    grad[0] = (pred-y) * (1 + 2*y*y) / Math.max(1e-6, pred*(1-pred));
    net.backward(x,buf,grad);
    if (++batch === 64) {
      net.step(0.001 + 0.008 * (1-epoch/96));
      batch = 0;
    }
  }
  if (batch) net.step(0.001 + 0.008 * (1-epoch/96));
}
const packed = pack("vista",net.weights);
net.weights.set(packed);
const build = await compile("vista");
const sim = build.createProgram();
sim.actions.reset();
assert.deepEqual(sim.tables.Vista.weights.slice(0,packed.length),packed);
let randomMean = 0, linearMean = 0, chosenMean = 0, oracleMean = 0;
let errLinear = 0, errNet = 0, count = 0, wins = 0;
const byClimate = new Float64Array(7);
for (const { address, rows, kind } of test) {
  sim.actions.visit(...address);
  const winner = sim.tables.Vista.chosen[0];
  let best = -Infinity, fit = -Infinity, choice, baseline, oracle = 0;
  for (const { k,x,y } of rows) {
    const score = net.forward(x,buf)[0];
    const line = linear(x);
    const wasm = sim.actions.sample_vista(address[3],k);
    assert(Math.abs(score-wasm) < 0.00001);
    if (wasm > best) { best = wasm; choice = k; }
    if (line > fit) { fit = line; baseline = y; }
    oracle = Math.max(oracle,y);
    errNet += (score-y)**2;
    errLinear += (line-y)**2;
    count++;
    randomMean += y / rows.length / test.length;
  }
  assert.equal(winner,choice);
  const chosen = rows.find(r => r.k === winner).y;
  byClimate[kind] += chosen/nTest;
  linearMean += baseline/test.length;
  chosenMean += chosen/test.length;
  oracleMean += oracle/test.length;
  if (chosen > baseline) wins++;
}
console.log("Held-out top-one quality",{ randomMean,linearMean,chosenMean,oracleMean,wins,
  rmse: Math.sqrt(errNet/count), linearRmse: Math.sqrt(errLinear/count),
  upliftRandom: chosenMean/randomMean-1, upliftLinear: chosenMean/linearMean-1,
  byClimate: Array.from(byClimate,x => +x.toFixed(3)) });
assert(chosenMean > 1.4 * randomMean);
assert(chosenMean > 1.12 * linearMean);
assert(errNet < 0.5 * errLinear);
