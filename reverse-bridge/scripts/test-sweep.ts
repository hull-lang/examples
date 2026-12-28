import assert from "node:assert/strict";
import { certify, evaluateWasm } from "../src/host/competition";
import type { HullProgram } from "../src/sim/step.hull?wasm";

const moduleUrl = new URL("../.hull/sim/program.js", import.meta.url);
const { createProgram }: { createProgram(): HullProgram } = await import(moduleUrl.href);
const program = createProgram();
const { actions, tables } = program;
const { Lab, Trial, Joints, Beams } = tables;
let seed = 40148;
function sample() {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  return seed / 4294967296;
}

// These limits apply only to the reproducible regression fixtures.
const perSet = 420;
const narrow = perSet * 2;
const wide = 112;
const samples = narrow + wide;
const ticks = 12000;
const generations: number[] = [];
function strict(seed: number) {
  actions.reset_game(seed, 1 / 60);
  actions.set_rules(0);
  Lab.stage[0] = 0;
}
try {
  for (let i = 0; i < samples; i++) {
    if (i < narrow) {
      strict(i + 1);
      // Early edits have an increasing chance to fire each tick. Also test
      // uniformly timed interruptions through the first 15 seconds of training.
      let editAt = 0;
      if (i < perSet) {
        while (editAt < 600 * sample()) editAt++;
      } else editAt = Math.floor(900 * sample());
      for (let f = 0; f < editAt; f++) actions.step_tick();
      const gap = 16 + Math.round(26 * sample());
      const rise = Math.round(20 * sample()) / 2 - 5;
      const mass = sample() < 0.5 ? 1.8 : 4;
      actions.set_canyon(gap, rise, mass);
      for (const k of [0, 1, 4, 5]) {
        actions.set_pin(k, 0.1 + 1.28 * sample(), sample() < 0.57 ? 0 : 1.15 + 5.2 * sample());
      }
      if (i % 3 === 0) actions.retrain();
      if (i % 5 === 0) actions.mutate();
    } else {
      const index = i - narrow;
      // Separate seed for reproducibility. Case 55 puts a wreck between
      // the middle pillar and a broken deck, testing contact from below.
      if (!index) seed = 421491;
      strict(900 + index);
      const editAt = Math.floor(sample() * 120);
      for (let f = 0; f < editAt; f++) actions.step_tick();
      const width = 43 + Math.round(29 * sample()), rise = Math.round(sample() * 20) / 2 - 5;
      actions.set_canyon(width, rise, index % 2 ? 4 : 1.8);
      actions.set_materials(index % 7 + 1);
      for (let j = 0; j < 3; j++) {
        const t = 0.25 * (j + 1) + (sample() - 0.5) * 0.054;
        actions.set_pillar(j, (t - 0.5) * width, t * rise - 1.6 - sample() * 1.2);
      }
      for (let j = 0; j < 8; j++) {
        const d = [2.1, 4.6, -2.1, -4.6][j % 4] ?? 0;
        actions.set_pin(j, 0.1 + sample() * 1.28, sample() > 0.55 ? 0 : d + sample() - 0.5);
      }
      assert(Lab.pier_depth.every((depth) => depth > 0));
    }
    const gap = Lab.gap[0] ?? 0;
    const fixture = JSON.stringify({
      i, gap, rise: Lab.rise[0], mass: Lab.mass[0], materials: Lab.materials[0], depth: [...Lab.depth],
      inset: [...Lab.inset], stations: [...Lab.pier_t], pierDepth: [...Lab.pier_depth],
    });
    for (let f = 0; f < ticks && Lab.stage[0] !== 2; f++) {
      actions.step_tick();
      if (f % 30 !== 0) continue;
      assert(Trial.x.every(Number.isFinite) && Trial.y.every(Number.isFinite), fixture);
      assert(Joints.x.every(Number.isFinite) && Joints.y.every(Number.isFinite), fixture);
      assert(Beams.stress.every(Number.isFinite), fixture);
    }
    assert.equal(Number(Lab.stage[0]), 2, fixture);
    assert.equal(Trial.broken[0], 0, fixture);
    assert.equal(Trial.contacts[0], 2, fixture);
    assert.equal(Trial.progress[0], 1, fixture);
    assert((Trial.sag[0] ?? Infinity) < gap * 0.05, fixture);
    generations.push(Lab.generation[0] ?? 0);
  }
  generations.sort((a, b) => a - b);
  console.log("Solved", samples, "live-edit fixtures", {
    median: generations[Math.floor(samples / 2)],
    p95: generations[Math.ceil(0.95 * samples) - 1],
    max: generations.at(-1),
  });

  // Even when a cap is below the theoretical road price, failed trials
  // must settle and release the next generation, including wedged wrecks.
  seed = 161234;
  const extremes = 112;
  for (let i = 0; i < extremes; i++) {
    strict(372 + i);
    const gap = [16, 17, 43, 72][(i >> 3) % 4] ?? 16;
    const rise = (i % 3 - 1) * 5;
    const editAt = Math.floor(sample() * 100);
    for (let f = 0; f < editAt; f++) actions.step_tick();
    actions.set_canyon(gap, rise, i % 2 ? 1.8 : 4);
    actions.set_materials(i % 8);
    actions.set_budget(Math.min(8000, Math.floor(Lab.deck_floor[0] ?? 0) - 1));
    for (let j = 0; j < 8; j++) {
      actions.set_pin(j, j % 2 ? 1.38 : 0.1, (j % 2 ? 6.35 : 1.15) * (j % 4 < 2 ? 1 : -1));
    }
    for (let j = 0; j < 3; j++) {
      const x = (j - 1) * (i % 2 ? gap / 4 : 3.8);
      actions.set_pillar(j, x, (x / gap + 0.5) * rise - (sample() > 0.5 ? 0.9 : 7.5));
    }
    actions.retrain();
    assert(Lab.pier_depth.every((d) => d > 0));
    const fixture = "Support extreme " + i;
    for (let f = 0; f < 3200 && Number(Lab.generation[0]) < 4; f++) {
      actions.step_tick();
      assert(!Trial.drive.includes(4) && Number(Lab.stage[0]) !== 2, fixture);
      if (f % 30 !== 0) continue;
      assert(Trial.score.every(Number.isFinite) && Trial.y.every(Number.isFinite), fixture);
      assert(Joints.x.every(Number.isFinite) && Joints.y.every(Number.isFinite), fixture);
      assert(Beams.stress.every(Number.isFinite), fixture);
    }
    assert.equal(Lab.generation[0], 4, fixture + " became stuck");
  }
  console.log("Passed", extremes, "impossible caps with extreme support layouts and all eight stock masks");

  // Include local minima where the second lineage must win its own trials
  // before it can become cheaper than the first, already optimized bridge.
  const { Brain } = tables;
  const solves: number[] = [];
  let promoted = 0, explored = 0;
  for (let root = 1; root <= 10; root++) {
    actions.reset_game(root, 1 / 60);
    actions.set_materials(1);
    actions.set_rules(1);
    actions.set_budget(11000);
    actions.begin_search();
    const size = Brain.scores.length / 4;
    // Some seeds meet the cap on round two. Cost Golf must still be
    // able to discover and promote a cheaper second lineage after that.
    let first = 0;
    for (let i = 0; i < 30 && (!first || !promoted); i++) {
      const previous = Number(Brain.price[0]);
      const other = Number(Brain.rival_count[0]) > 0;
      const lineage = other ? Brain.rival_elite.slice() : undefined;
      evaluateWasm(program, size);
      const changed = certify(program, size);
      if (i > 0) assert(Number(Brain.price[0]) <= previous);
      if (!first && Brain.verdict[0] === 4) first = Number(Brain.epoch[0]);
      if (lineage && changed && lineage.every((w, j) => Brain.elite[j] === w)) promoted++;
      if (Brain.rival_count[0]) {
        explored++;
        assert(Number(Brain.rival_price[0]) >= Number(Brain.price[0]));
        assert.equal(Brain.rival_material.filter(Boolean).length, Brain.rival_count[0]);
        assert(Brain.rival_material.every(role => role === 0 || role === 1 || role === 4));
      }
    }
    assert.equal(Brain.verdict[0], 4, "No under-cap timber crossing on seed " + root);
    assert(Number(Brain.price[0]) <= 11000 && Number(Brain.pieces[0]) <= 12);
    assert(Brain.material.every(role => role === 0 || role === 1 || role === 4));
    assert(first > 0 && first <= 30);
    solves.push(first);
  }
  assert(promoted > 0 && explored > 0);
  console.log("Any% timber $11k, seeds 1–10", { solves, explored, promoted });
} finally {
  program.dispose();
}
