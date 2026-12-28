import assert from "node:assert/strict";
import { createSwarm } from "../src/host/swarm";
import { certify, evaluateWasm } from "../src/host/competition";
import { createProgram, type HullProgram } from "../src/sim/step.hull?wasm";

// V3 sent entire Fleet + Nodes, two endpoints/laws and one modulus
// per link, and all port indices. Count only bytes actually written.
const oldUpload = 65312 + 2745632 + 2 * 2211840 + 552960 + 1105920;

// Choose a free joint at midspan independently of the uploader, by first
// incidence in the original graph. Sample live, loaded, unbroken designs.
function physicsSamples(p: HullProgram, width: number) {
  const { actions: a, tables: { Lab, Joints, Beams, Trial } } = p;
  const tick = Math.round((Number(Lab.gap[0]) / 2 + 2.5) * 60 / 7.6);
  const rows: { id: number; row: number }[] = [];
  const expected: number[] = [];
  for (let id = 0; id < width && rows.length < 10; id++) {
    a.propose_graph(id);
    a.evaluate_graph(tick);
    if (Trial.drive[0] !== 0 || Trial.broken[0] || Number(Trial.progress[0]) < 0.3) continue;
    const order = new Set<number>();
    for (let i = 0; i < Number(Trial.end_slot[0]); i++) {
      if (!Beams.stock[i]) continue;
      order.add(Number(Beams.a[i]));
      order.add(Number(Beams.b[i]));
    }
    const nearest = [...order].filter((n) => Joints.inv_mass[n] && n < Number(Lab.bays[0]))
      .sort((x, y) => Math.abs(Number(Joints.x[x])) - Math.abs(Number(Joints.x[y])))[0];
    assert(nearest !== undefined);
    rows.push({ id, row: [...order].indexOf(nearest) });
    expected.push(...[Trial.x[0], Trial.y[0], Trial.vx[0], Trial.vy[0], Trial.angle[0], Trial.spin[0],
      Trial.still[0], Trial.sag[0], Joints.x[nearest], Joints.y[nearest], Joints.vx[nearest], Joints.vy[nearest]].map(Number));
  }
  assert.equal(rows.length, 10);
  return { tick, rows, expected };
}

function compareState(expected: number[], state: Float32Array) {
  assert.equal(state.length, expected.length);
  const errors = new Float64Array(12);
  for (const [i, value] of state.entries()) {
    const index = i % 12;
    errors[index] = Math.max(Number(errors[index]), Math.abs(value - Number(expected[i])));
  }
  const max = Math.max(...errors);
  console.log("Midspan physics, max absolute errors", [...errors].map(x => Number(x.toPrecision(3))));
  assert(max < 0.01, "Divergent body or spring motion");
  return max;
}

function compareResults(p: HullProgram, width: number) {
  const { Brain } = p.tables;
  const gpu = Brain.scores.slice();
  evaluateWasm(p, width);
  let wins = 0, failures = 0, wrecks = 0, drifted = 0, maxDelta = 0, flags = 0;
  for (let i = 0; i < width; i++) {
    const m = 4 * i;
    const cpuStatus = Number(Brain.scores[m + 3]), gpuStatus = Number(gpu[m + 3]);
    const drive = cpuStatus & 7, actual = gpuStatus & 7;
    assert.deepEqual(gpu[m + 1], Brain.scores[m + 1], "Bill changed before readback");
    assert.equal((gpuStatus >> 4) & 255, (cpuStatus >> 4) & 255, "Member count changed");
    assert(actual >= 2 && actual <= 5);
    assert.equal(actual >= 4, drive >= 4, "Divergent crossing " + i);
    if (drive >= 4) {
      assert.equal(actual, drive, "Budget verdict changed");
      assert.equal(gpu[m], Brain.scores[m]);
      assert(Math.abs(Number(gpu[m + 2]) - Number(Brain.scores[m + 2])) < 0.001);
      wins++;
    } else {
      if (drive !== actual) wrecks++;
      failures++;
    }
    if (cpuStatus !== gpuStatus) flags++;
    const delta = Math.abs(Number(gpu[m]) - Number(Brain.scores[m]));
    if (delta > 0.005) drifted++;
    maxDelta = Math.max(maxDelta, delta);
  }
  assert(wins && failures);
  assert(drifted <= width * 0.01, "Unstable failure distances");
  assert(wrecks <= width * 0.01, "Inconsistent failure classification");
  console.log("GPU/Wasm", { wins, failures, wrecks, drifted, flags, maxDelta });
  Brain.scores.set(gpu);
}

export async function testSwarm(device: GPUDevice) {
  const p = createProgram();
  const swarm = await createSwarm(device, p);
  const { actions: a, tables: { Brain } } = p;
  const width = swarm.width;
  let paired = 0, heavy = 0;
  try {
    assert(width >= 256);
    assert.equal(width, 960);
    for (const [mode, mask, gap, rounds, mass] of [
      [1, 1, 26, 12, 1.8], [0, 1, 26, 6, 1.8], [0, 7, 26, 2, 1.8], [0, 7, 72, 1, 4], [1, 7, 60, 2, 4],
      [0, 6, 42, 1, 8.5], [0, 6, 42, 1, 16],
    ] as const) {
      a.reset_game(42, 1 / 60);
      a.set_canyon(gap, mass > 4 ? 0 : 1, mass);
      if (mass > 4) a.clear_supports();
      if (gap > 42) for (let j = 0; j < 3; j++) a.set_pillar(j, (j - 1) * gap / 4, -2.4);
      a.set_materials(mask);
      a.set_rules(mode);
      const budget = mode ? 11000 : 18000;
      a.set_budget(budget);
      a.begin_search();
      let elapsed = 0, maxBytes = 0, maxUpload = 0;
      console.log("Native swarm", { mode: mode ? "Any%" : "Strict", mask, gap, mass, width });
      for (let r = 0; r < rounds; r++) {
        const compare = r === 0 || r === 4;
        const sample = compare ? physicsSamples(p, width) : undefined;
        const batch = await swarm.evaluate(undefined, sample);
        assert(batch && batch.width === width && batch.submissions > 1 && batch.bytes < 16384);
        elapsed += batch.ms;
        maxBytes = Math.max(maxBytes, batch.bytes);
        maxUpload = Math.max(maxUpload, batch.uploadBytes);
        if (gap === 26) assert(batch.uploadBytes * 10 < oldUpload, "Expected at least 10x smaller Alpine uploads");
        if (sample) {
          assert(batch.state);
          compareState(sample.expected, batch.state);
          compareResults(p, width);
          if (mass > 4) heavy += width;
          else paired += width;
        }
        const start = performance.now();
        const improved = certify(p, width);
        elapsed += performance.now() - start;
        if (r === 0) assert(improved);
      }
      // Include Wasm proposals, upload, GPU completion, readback and
      // certification. Exclude the independent full CPU comparison.
      const tested = rounds * width;
      const perSecond = Math.round(tested * 1000 / elapsed);
      const cost = Math.ceil(Number(Brain.price[0])), pieces = Brain.pieces[0];
      console.log({ tested, ms: Math.round(elapsed), bridgesPerSecond: perSecond, maxBytes, maxUpload, cost, pieces });
      assert.equal(Brain.epoch[0], rounds);
      assert(Number(Brain.verdict[0]) >= 4);
      if (gap === 26) assert(perSecond >= 1000, "Alpine Gorge below 1,000 trials/s");
      if (mask === 1) {
        assert.equal(Brain.verdict[0], 4);
        assert(cost <= budget);
        assert(Number(pieces) <= (mode ? 12 : 32));
        assert(Brain.material.includes(4) && !Brain.material.includes(2) && !Brain.material.includes(3));
      }
    }

    assert.equal(paired, 6720);
    assert.equal(heavy, 1920);
    console.log("Crossing and budget verdicts matched Wasm on", paired + heavy, "of", paired + heavy);
    // A paused or stale submission cannot publish old scores.
    const before = Brain.scores.slice();
    let live = true;
    const stale = swarm.evaluate(() => live);
    live = false;
    assert.equal(await stale, undefined);
    assert.deepEqual(Brain.scores, before);
    const aborted = swarm.evaluate();
    swarm.dispose();
    assert.equal(await aborted, undefined);
    await assert.rejects(swarm.evaluate(), /disposed/);
  } finally {
    swarm.dispose();
    p.dispose();
  }
  await testWorkerWidth(device);
}

// Also exercise the exact worker-sized batch and its compact two-word
// results. Check the full frontier at birth and across the budget line.
async function testWorkerWidth(device: GPUDevice) {
  const p = createProgram();
  const { actions: a, tables: { Brain } } = p;
  const width = Brain.scores.length / 4;
  assert.equal(width, 1920);
  const swarm = await createSwarm(device, p, { width });
  try {
    a.reset_game(42, 1 / 60);
    a.set_materials(1);
    a.set_rules(1);
    a.set_budget(11000);
    a.begin_search();
    let elapsed = 0, maxBytes = 0, paired = 0;
    const prices: number[] = [], uploads: number[] = [];
    for (let round = 0; round < 6; round++) {
      const sample = physicsSamples(p, width);
      const batch = await swarm.evaluate(undefined, sample);
      assert(batch && batch.width === width && batch.bytes < 16384);
      assert(batch.uploadBytes * 10 < 2 * oldUpload, "Alpine upload per trial regressed");
      uploads.push(batch.uploadBytes);
      maxBytes = Math.max(maxBytes, batch.bytes);
      elapsed += batch.ms;
      assert(batch.state);
      compareState(sample.expected, batch.state);
      compareResults(p, width);
      paired += width;
      const start = performance.now();
      assert(certify(p, width));
      elapsed += performance.now() - start;
      prices.push(Math.ceil(Number(Brain.price[0])));
      if (round === 2 || round === 3) {
        assert.equal(Brain.verdict[0], 4);
        assert(Number(Brain.price[0]) <= 11000 && Number(Brain.pieces[0]) <= 12);
        assert(Brain.material.includes(4) && !Brain.material.includes(2) && !Brain.material.includes(3));
      }
    }
    assert.equal(paired, 11520);
    assert.equal(Brain.epoch[0], 6);
    const perSecond = Math.round(6000 * width / elapsed);
    assert(perSecond > 1000);
    console.log("Worker width GPU/Wasm matched", { paired, width, prices, uploads, maxBytes, bridgesPerSecond: perSecond });
  } finally {
    swarm.dispose();
    p.dispose();
  }
}
