import assert from "node:assert/strict";
import { certify, evaluateWasm } from "../src/host/competition";
import type { HullProgram } from "../src/sim/step.hull?wasm";

const deck = 1, steel = 2, cable = 3, timber = 4;
const falling = 1, across = 4, over = 5;
const cap = 11000;
const width = 960;

export function testGraph(p: HullProgram) {
  const { actions: a, tables: { Lab, Brain, Beams, Joints, Trial } } = p;
  const reset = () => a.reset_game(42, 1 / 60);
  const snapshot = () => new Uint8Array(p.memory.buffer).slice();
  const price = () => Number(Brain.price[0]);
  const pieces = () => Number(Brain.pieces[0]);
  const verdict = () => Number(Brain.verdict[0]);
  const drive = () => Number(Trial.drive[0]);
  const installed = () => Beams.stock.subarray(0, Brain.material.length);
  const active = () => Number(Trial.members[0]);
  const started = () => Number(Lab.lap[0]);
  function wood(any: boolean, retrain: boolean) {
    reset();
    assert.equal(Lab.gap[0], 26);
    assert.equal(Lab.rise[0], 1);
    assert.equal(Lab.golf[0], 1);
    a.set_materials(1);
    a.set_budget(any ? cap : 18000);
    a.set_rules(Number(any));
    if (retrain) a.retrain();
    a.begin_search();
  }

  function checkBill() {
    let bill = 0;
    assert.equal(Brain.material.filter(Boolean).length, pieces());
    assert(Brain.material.includes(timber));
    for (const [i, role] of Brain.material.entries()) {
      if (!role) continue;
      assert(role === deck || role === timber);
      const from = Brain.from[i] ?? -1, to = Brain.to[i] ?? -1;
      const dx = Number(Brain.px[to]) - Number(Brain.px[from]);
      const dy = Number(Brain.py[to]) - Number(Brain.py[from]);
      const area = Number(Brain.area[i]);
      assert(Number.isFinite(area) && area > 0 && from !== to);
      bill += Math.hypot(dx, dy) * (role === timber ? 82 * area : 220 + 96 * area);
    }
    assert.equal(Brain.tower[0], 0);
    assert.equal(Brain.pylon[0], 0);
    assert(Math.abs(bill - price()) < 0.05, "Missing stock on the installed bill");
  }

  function checkWhittle() {
    const original = Brain.material.slice();
    let rank = 0;
    for (const [slot, material] of original.entries()) {
      if (!material) continue;
      a.propose_graph(rank++);
      assert.equal(active(), pieces() - 1);
      for (const [i, kind] of installed().entries()) {
        assert.equal(kind, i === slot ? 0 : original[i], "Wrong edge removed from parent");
        if (!kind) continue;
        assert.equal(Beams.a[i], Brain.from[i]);
        assert.equal(Beams.b[i], Brain.to[i]);
        assert.equal(Beams.gauge[i], Brain.area[i]);
      }
      assert(Number(Trial.cost[0]) < price());
      if (material === deck && Lab.rules[0] === 0) {
        a.evaluate_graph(1);
        assert.equal(drive(), 3, "Code accepted an open road");
      }
    }
    assert.equal(rank, pieces());
    assert.deepEqual(Brain.material, original);
  }

  function optimize(any: boolean, retrain: boolean) {
    wood(any, retrain);
    const trend: number[] = [];
    const bills: number[] = [];
    let singleCuts = 0;
    for (let round = 0; round < 16 && verdict() !== across; round++) {
      const count = pieces(), previous = price();
      if (round === 1) checkWhittle();
      evaluateWasm(p, width);
      assert(Brain.scores.every(Number.isFinite));
      a.rank_graphs(width);
      const whittled = Number(Brain.nominee[0]) >= 0 && Number(Brain.nominee[0]) < count;
      const changed = certify(p, width);
      if (whittled) {
        assert(changed && pieces() === count - 1);
        singleCuts++;
      }
      assert(round === 0 || price() <= previous);
      assert.equal(verdict(), price() <= Number(Lab.budget[0]) ? across : over);
      trend.push(pieces());
      bills.push(Math.ceil(price()));
      if (round === 0) {
        assert.equal(verdict(), over, "The unaffordable crossing should be a parent, not a win");
        assert(pieces() > 25);
      }
    }
    assert.equal(verdict(), across);
    checkBill();
    if (any) {
      assert(price() <= cap && pieces() <= 12);
      assert(Brain.material.filter((x) => x === deck).length < Number(Lab.bays[0]));
    } else {
      assert(price() <= 18000 && pieces() < 33);
      assert(singleCuts >= 2, "Expected successive leave-one-out improvements");
    }
    console.log(any ? "Any% timber" : "Code timber", { retrain, trend, bills, singleCuts });
  }

  function playback(any: boolean, breakaway: boolean) {
    a.enable_swarm();
    a.publish_round(width);
    a.set_golf(0);
    a.replay();
    assert.equal(Trial.cost[0], price());
    assert.equal(active(), pieces());
    assert.deepEqual(installed(), Brain.material);
    assert.deepEqual(Joints.x.subarray(0, Brain.px.length), Brain.px);
    assert.deepEqual(Joints.inv_mass.subarray(0, Brain.inverse.length), Brain.inverse);
    let air = 0, catches = 0, bank = 0, splinters = 0;
    for (let tick = 0; tick < 600 && Lab.stage[0] !== 2; tick++) {
      const prev = drive();
      a.step_tick();
      if (drive() === falling) air++;
      if (prev === falling && (drive() === 0 || drive() === across)) {
        assert(Number(Trial.contacts[0]) > 0);
        if (Number(Trial.x[0]) > 13) bank++;
        else catches++;
      }
      const events = p.tables.VfxSpawns;
      for (let i = 0; i < events.len; i++) {
        assert.notEqual(events.vfx_id[i], 2, "A submerged wreck qualified");
        if (events.vfx_id[i] === 3) splinters++;
      }
      assert.equal(Trial.cost[0], price(), "A break refunded material");
    }
    assert.equal(Lab.stage[0], 2);
    assert.equal(drive(), across);
    assert.equal(Trial.contacts[0], 2);
    assert(Number(Trial.x[0]) - 1.16 > 13);
    assert(Math.cos(Number(Trial.angle[0])) > 0.8);
    assert.equal(Trial.progress[0], 1);
    if (breakaway) {
      assert(air > 20 && catches > 0 && bank > 0);
      assert(Number(Trial.broken[0]) > 0 && Number(Trial.sag[0]) > 1.3);
      assert(splinters > 0, "No splinters from the timber tie");
      console.log("Breakaway touchdown", { air, catches, bank, lost: Trial.broken[0], sag: Trial.sag[0], splinters });
    }
    if (!any) {
      assert.equal(air, 0);
      assert.equal(Trial.route[0], 0);
      assert.equal(Trial.broken[0], 0);
      assert(Number(Trial.sag[0]) < 1.3);
    }
    const stopped = started();
    for (let i = 0; i < 60; i++) a.step_tick();
    assert.equal(started(), stopped, "Cost Golf off must hold the finish");
    a.set_golf(1);
    for (let i = 0; i < 40; i++) a.step_tick();
    assert(started() < stopped, "Cost Golf did not replay");
    assert.equal(Lab.crossings[0], 1);
    a.replay();
    assert.equal(Lab.crossings[0], 0);
    assert.equal(started(), 0);
  }

  reset();
  const fresh = snapshot();
  // A slow first batch can span multiple visible wrecks at 16×.
  a.set_materials(1);
  a.set_canyon(72, 3, 4);
  a.enable_swarm();
  let restarts = 0;
  for (let tick = 0; tick < 1200; tick++) {
    a.step_tick();
    if (!started()) {
      assert.equal(Lab.bays[0], 24);
      assert.equal(drive(), 0);
      assert(!installed().includes(steel) && !installed().includes(cable));
      restarts++;
    }
  }
  assert(restarts > 1 && !Lab.crossings[0] && !Lab.tested[0] && Lab.stage[0] !== 2);
  optimize(true, false);
  playback(true, false);
  const end = snapshot();
  reset();
  assert.deepEqual(snapshot(), fresh, "Free graph survived reset");
  optimize(true, false);
  playback(true, false);
  assert.deepEqual(snapshot(), end, "Wasm search and playback did not repeat byte for byte");

  // Tightening the cap and changing the rules each retain the exact original
  // rest graph as a candidate, with all qualification checks rerun.
  for (const edit of ["price", "rules"]) {
    new Uint8Array(p.memory.buffer).set(end);
    if (edit === "price") a.set_budget(Math.floor(price()) - 1);
    else a.set_rules(0);
    assert.equal(Lab.tested[0], 0);
    a.begin_search();
    a.propose_graph(pieces());
    assert.deepEqual(installed(), Brain.material);
    assert.equal(Trial.cost[0], price());
    a.evaluate_graph(600);
    assert.equal(drive(), edit === "price" ? over : 3);
  }
  optimize(true, true);
  playback(true, false);

  // This independent seed produces a breakaway winner during Cost Golf.
  // Re-run the full search, including the earlier, more expensive wins.
  a.reset_game(52, 1 / 60);
  a.set_materials(1);
  a.set_budget(cap);
  a.begin_search();
  for (let i = 0; i < 8; i++) {
    evaluateWasm(p, width);
    certify(p, width);
  }
  checkBill();
  assert.equal(verdict(), across);
  assert(price() < cap && pieces() <= 12 && !Brain.material[0]);
  playback(true, true);
  optimize(false, false);
  playback(false, false);

  // During a lap a new winner must be rebuilt under the same truck time.
  for (let i = 0; i < 115; i++) a.step_tick();
  const lap = started(), cost = price();
  evaluateWasm(p, width);
  assert(certify(p, width));
  a.publish_round(width);
  assert.equal(started(), lap);
  assert(Math.abs(Number(Trial.x[0])) < 2 && price() < cost);
  assert.deepEqual(installed(), Brain.material);
  assert.equal(Trial.cost[0], price());
  assert(Beams.peak.subarray(0, Brain.load.length).every((x, i) => x <= Number(Brain.load[i])));
  testEdits(p);
  reset();
  assert.deepEqual(snapshot(), fresh);
}

function testEdits({ actions: a, tables: { Brain, Beams, Joints, Trial } }: HullProgram) {
  a.reset_game(42, 1 / 60);
  a.begin_search();
  for (let id = 0; id < 960; id++) {
    a.propose_graph(id);
    if (!Beams.stock.subarray(0, 144).includes(steel)) continue;
    a.evaluate_graph(600);
    if (Trial.drive[0] !== across) continue;
    a.record_graph(id);
    a.rank_graphs(960);
    a.confirm_graph(960);
    break;
  }
  assert(Brain.material.includes(steel));
  a.next_round();
  const edits = new Set<string>();
  const length = Brain.from.length;
  for (let id = Number(Brain.pieces[0]); id < 960; id++) {
    a.propose_graph(id);
    if (!Brain.elite.every((v, i) => v === Brain.genes[i])) continue;
    const count = Number(Trial.members[0]) - Number(Brain.pieces[0]);
    let cuts = 0, inserts = 0, thinned = 0, changes = 0;
    for (let i = 0; i < length; i++) {
      if (Brain.material[i] && !Beams.stock[i]) cuts++;
      if (!Brain.material[i] && Beams.stock[i]) inserts++;
      if (Brain.material[i] === steel && [timber, cable].includes(Number(Beams.stock[i]))) edits.add("swap");
      if (Brain.material[i] && Beams.gauge[i] !== Brain.area[i]) changes++;
      if (Brain.material[i] && Number(Brain.load[i]) < 0.5 && Number(Beams.gauge[i]) < Number(Brain.area[i])) thinned++;
    }
    const added = Brain.inverse.some((m, j) => m === 0 && Number(Joints.inv_mass[j]) > 0);
    const lost = Brain.inverse.some((m, j) => m > 0 && Joints.inv_mass[j] === 0);
    if (cuts === 2 && !inserts && count === -2) edits.add("pair");
    if (count === 1 && inserts && added) edits.add("split");
    if (count === 1 && inserts && !added) edits.add("link");
    if (count < 0 && lost) edits.add("joint");
    if (!count && thinned && changes === 1) edits.add("gauge");
    if (Brain.px.some((x, j) => Number(Brain.inverse[j]) > 0 && Joints.x[j] !== x && Joints.y[j] !== Brain.py[j])) edits.add("move");
    for (const i of [0, 10]) assert.equal(Joints.inv_mass[i], 0);
  }
  assert.deepEqual(edits, new Set(["pair", "split", "link", "joint", "gauge", "move", "swap"]));
  console.log("Free-graph edits", [...edits]);
}
