import assert from "node:assert/strict";
import { certify, evaluateWasm } from "../src/host/competition";
import type { HullLayout, HullProgram } from "../src/sim/step.hull?wasm";

// Keep the two slabs separate, just like a browser receiving a worker reply.
// Exercise actual, certified price cuts on both sides of the threshold.
export function testCheckpoints(live: HullProgram, create: () => HullProgram, layout: HullLayout) {
  // The default challenge clears the cap on the third round. A slightly
  // tighter cap lets us exercise a micro edit before the breakthrough too.
  run(live, create, layout, 11000, 3);
  run(live, create, layout, 10930, 4);
}

function run(live: HullProgram, create: () => HullProgram, layout: HullLayout, cap: number, firstWin: number) {
  const search = create();
  const { actions: a, tables: { Brain, Lab, Trial, Beams } } = live;
  const { baseOffset, totalBytes } = layout.tables.Brain;
  const brain = (p: HullProgram) => new Uint8Array(p.memory.buffer, baseOffset, totalBytes);
  const slab = new Uint8Array(live.memory.buffer);
  const width = Brain.scores.length / 4;
  const price = () => Number(Trial.cost[0]);
  const edition = () => Number(Lab.edition[0]);
  const play = (ticks: number) => {
    for (let i = 0; i < ticks; i++) a.step_tick();
  };
  const publish = () => {
    brain(live).set(brain(search));
    a.publish_checkpoint(width);
  };

  try {
    assert.equal(width, 1920);
    a.reset_game(42, 1 / 60);
    a.set_materials(1);
    a.set_rules(1);
    a.set_budget(cap);
    a.enable_swarm();
    new Uint8Array(search.memory.buffer).set(slab);
    search.actions.begin_search();
    const bills: number[] = [];
    for (let round = 0; round < 5; round++) {
      evaluateWasm(search, width);
      assert(certify(search, width));
      const old = price(), priorEdition = edition(), lap = Number(Lab.lap[0]);
      publish();
      const best = Number(Brain.price[0]);
      assert.equal(Lab.tested[0], width * (round + 1));
      assert.equal(Lab.samples[0], round + 1);
      assert.equal(Brain.verdict[0], best <= cap ? 4 : 5);
      if (round > 0) assert.equal(Lab.lap[0], lap, "Checkpoint rewound the rover");
      if (round < 2 || round + 1 === firstWin) {
        assert.equal(edition(), round + 1);
        assert.equal(price(), best);
      }
      if (round === 1) {
        assert(Number(Lab.dropped[0]) > 20);
        assert(best <= old * 0.96 && best > cap);
      }
      if (round + 1 === firstWin) {
        assert(old > cap && best <= cap && best > old * 0.96);
        assert.equal(Lab.shown_verdict[0], 4, "A small cut that solves must always swap");
        assert.equal(Lab.best[0], 1);
      }
      if (round >= 2 && round + 1 !== firstWin) {
        assert(best < old && best > old * 0.96);
        assert.equal(price(), old);
        assert.equal(edition(), priorEdition, "Micro edit disrupted playback");
        assert.equal(Lab.fitness[0], Lab.history[round]);
        assert(Number(Lab.history[round]) > Number(Lab.history[round - 1]));
      }
      bills.push(Math.ceil(best));
      play(24);
    }

    const held = slab.slice(), shown = price();
    const graph = Beams.stock.slice(0, 144);
    const lap = Number(Lab.lap[0]);
    play(550);
    assert(Number(Lab.crossings[0]) >= 1);
    assert.equal(price(), shown, "Automatic replay promoted a micro edit");
    assert.deepEqual(Beams.stock.subarray(0, 144), graph);
    assert.equal(edition(), firstWin);
    a.replay();
    assert.equal(price(), Brain.price[0]);
    assert.equal(edition(), 5, "Explicit replay did not load the latest champion");

    // Probe single decision boundaries against the same certified graph.
    function boundary(prepare: () => void, swaps: boolean, expectedLap = lap) {
      slab.set(held);
      prepare();
      publish();
      assert.equal(edition(), swaps ? 5 : firstWin);
      assert.equal(Lab.lap[0], expectedLap);
      if (swaps) assert.equal(price(), Brain.price[0]);
    }
    boundary(() => { Lab.shown_distance[0] = 0.93; }, false);
    boundary(() => { Lab.shown_distance[0] = 0.92; }, true);
    boundary(() => { Trial.cost[0] = Number(Brain.price[0]) / 0.961; }, false);
    boundary(() => { Trial.cost[0] = Number(Brain.price[0]) / 0.959; }, true);
    const slot = graph.indexOf(4);
    assert(slot >= 0);
    boundary(() => { Beams.stock[slot] = 2; }, true);
    boundary(() => { Beams.stock[slot] = 0; }, true);
    boundary(() => { Beams.b[slot] = Number(Beams.a[slot]); }, true);
    boundary(() => { Lab.stage[0] = 1; Lab.shown_verdict[0] = 5; Trial.broken[0] = 1; }, true, 0);
    console.log("Wasm checkpoints, Timber", { cap, width, bills, firstWinTrials: firstWin * width, swaps: 3 });
  } finally {
    search.dispose();
    a.reset_game(42, 1 / 60);
  }
}
