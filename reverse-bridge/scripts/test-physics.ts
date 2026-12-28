import assert from "node:assert/strict";
import type { HullProgram } from "../src/sim/step.hull?wasm";
import { certify, evaluateWasm } from "../src/host/competition";

const deck = 1, steel = 2, cable = 3, timber = 4;
export const trucks = [
  { mass: 1.8, axles: 2, reach: 1.16, ride: 0.958, side: -2.83 },
  { mass: 4, axles: 2, reach: 1.30, ride: 1.078, side: -3.05 },
  { mass: 8.5, axles: 3, reach: 1.96, ride: 1.218, side: -3.74 },
  { mass: 16, axles: 2, reach: 2.27, ride: 1.678, side: -4.17 },
] as const;
type Truck = typeof trucks[number];
export type Impact = "shaft" | "cap" | "panel";

// Independent fixtures shared by native Dawn and Wasm. The approach is an
// intact piece of road beside the shaft. The bearing panel has both ends
// outside the concrete, so a test against endpoint circles alone will fail.
export function contactFixture(p: HullProgram, truck: Truck, kind: Impact, pier = true) {
  const { actions: a, tables: { Trial, Joints, Beams } } = p;
  a.reset_game(42, 1 / 60);
  a.set_canyon(26, 0, truck.mass);
  a.set_materials(0);
  if (pier) a.set_pillar(0, 0, -3);
  a.begin_search();
  a.propose_graph(0);
  assert(Math.abs(Number(Trial.y[0]) - truck.ride) < 1e-5);
  assert(Math.abs(Number(Trial.x[0]) + 13 + 1.49 + truck.reach) < 1e-5);
  Beams.kind.fill(0, 0, 144);
  Joints.x[1] = kind === "panel" ? -2.6 : -9;
  Joints.x[2] = kind === "panel" ? 2.6 : -1.62;
  Joints.y[1] = Joints.y[2] = kind === "panel" ? -4 : -7;
  Beams.a[1] = 1;
  Beams.b[1] = 2;
  Beams.kind[1] = deck;
  Beams.gauge[1] = 5;
  a.rig_graph();
  if (kind === "shaft") {
    Trial.x[0] = truck.side;
    Trial.y[0] = truck.ride - 7;
    Trial.vx[0] = 7;
  } else if (kind === "cap") {
    Trial.x[0] = 0;
    Trial.y[0] = truck.ride - 3.015;
    Trial.vx[0] = 0;
    Trial.vy[0] = -3;
  }
  assert.equal(Trial.broken[0], 0);
  assert.equal(Trial.drive[0], 0);
}

export function shaftFixture(p: HullProgram, truck: Truck, side: number) {
  const { actions: a, tables: { Joints, Beams } } = p;
  contactFixture(p, truck, "panel");
  a.set_materials(1);
  Beams.kind.fill(0, 0, 144);
  Beams.kind[10] = timber;
  Beams.a[10] = 11;
  Beams.b[10] = 12;
  Beams.gauge[10] = 1;
  Joints.x[11] = Joints.x[12] = side * 1.7;
  Joints.y[11] = -5;
  Joints.y[12] = -6;
  Joints.vx[11] = Joints.vx[12] = -side * 8;
  a.rig_graph();
}

function testConcrete(p: HullProgram) {
  const { actions: a, tables: { Joints, Trial, Lab } } = p;
  for (const truck of trucks) {
    contactFixture(p, truck, "shaft", false);
    a.evaluate_graph(1);
    assert(Number(Trial.vx[0]) > 6.9 && !Trial.broken[0]);
    contactFixture(p, truck, "shaft");
    a.evaluate_graph(1);
    assert.equal(Trial.drive[0], 1);
    assert.equal(Trial.contacts[0], 0);
    assert(!Trial.broken[0] && Number(Trial.vx[0]) < 3, "An intact truck ignored the shaft");
    a.evaluate_graph(10);
    assert(Number(Trial.vx[0]) < -1 && Number(Trial.x[0]) < truck.side);
    contactFixture(p, truck, "cap");
    a.evaluate_graph(20);
    assert(Number(Trial.y[0]) >= truck.ride - 3.03 && Number(Trial.vy[0]) > -0.2);
    assert(!Trial.contacts[0] && !Trial.progress[0]);
    contactFixture(p, truck, "panel");
    for (const j of [1, 2]) {
      assert(Math.abs(Number(Joints.x[j])) > 1.42);
      assert(Number(Joints.rest_y[j]) >= -2.511);
    }
    a.evaluate_graph(18);
    assert.equal(Trial.broken[0], 0);
    for (const j of [1, 2]) {
      assert.equal(Joints.y[j], Math.fround(-3 + 0.49));
      assert.equal(Joints.vy[j], 0);
    }
  }

  // A free web approaches the tapered shaft from each side, below its cap.
  for (const side of [-1, 1]) {
    shaftFixture(p, trucks[0], side);
    for (let f = 0; f < 12; f++) {
      a.evaluate_graph(1);
      for (const j of [11, 12]) {
        const depth = (-3 - Number(Joints.y[j])) / (-3 - Number(Lab.river[0]));
        assert(Number(Joints.x[j]) * side > 0.72 + 0.41 * depth + 0.1899);
      }
    }
    assert(Number(Joints.x[11]) * side < 1.2);
  }
  console.log("Solid cap, moving deck, free joints and rolling tire/chassis impacts on all four trucks");
}

function testContours(p: HullProgram) {
  const { actions: a, tables: { Trial, Joints, Beams, Lab } } = p;
  a.reset_game(42, 1 / 60);
  a.set_canyon(26, 0, 1.8);
  a.set_materials(1);
  a.set_pillar(0, 0, -0.9);
  a.set_budget(11000);
  a.begin_search();
  evaluateWasm(p, 96);
  assert(certify(p, 96));
  let hits = 0;
  for (let i = 0; i < 384; i++) {
    a.propose_graph(i);
    if (Trial.frame[0] !== 2 || !Trial.route[0]) continue;
    // A straight panel has its minimum over the cap at one of these two
    // points. Check the actual sloping line, including merged panels.
    for (let j = 0; j < Number(Lab.bays[0]); j++) {
      if (Beams.stock[j] !== deck) continue;
      const u = Number(Beams.a[j]), v = Number(Beams.b[j]);
      const ax = Number(Joints.rest_x[u]), bx = Number(Joints.rest_x[v]);
      const ay = Number(Joints.rest_y[u]), by = Number(Joints.rest_y[v]);
      const lo = Math.max(-1.42, ax), hi = Math.min(1.42, bx);
      if (lo > hi) continue;
      for (const x of [lo, hi]) {
        const clearance = ay + (by - ay) * ((x - ax) / (bx - ax)) - (-0.9 + 0.49);
        assert(clearance >= -1e-5, "Contour pierced the cap");
        if (clearance < 0.002) hits++;
      }
    }
  }
  assert(hits > 0, "No open contour rested on the cap");
}

function testLimits(p: HullProgram) {
  const { actions: a, tables: { Trial, Beams, Lab, Brain } } = p;
  for (const truck of trucks) {
    a.reset_game(42, 1 / 60);
    a.set_canyon(72, 0, truck.mass);
    a.clear_supports();
    a.set_materials(0);
    a.begin_search();
    a.propose_graph(0);
    assert.equal(Trial.members[0], 24);
    Beams.gauge.fill(5, 0, 24);
    a.rig_graph();
    a.evaluate_graph(1);
    assert.equal(Trial.contacts[0], truck.axles);
    assert.equal(Beams.tension[0], 110);
    a.evaluate_graph(800);
    assert(Number(Trial.broken[0]) > 0 && Number(Trial.drive[0]) < 4, "Max-gauge road became a suspension chain");
  }
  a.reset_game(42, 1 / 60);
  a.begin_search();
  a.propose_graph(0);
  const section = (role: number, area: number) => {
    Beams.kind[10] = role;
    Beams.gauge[10] = area;
    a.rig_graph();
    return [Number(Beams.gauge[10]), Number(Beams.k[10]), Number(Beams.tension[10]), Number(Beams.compression[10])];
  };
  const wood = section(timber, 1), metal = section(steel, 1);
  assert(wood.slice(1).every((x, i) => x < Number(metal[i + 1])));
  assert.equal(section(timber, 9)[0], Math.fround(2.4));
  assert.equal(section(steel, 9)[0], 5);
  assert(Number(section(cable, 1)[2]) > Number(metal[2]));
  assert(Number(Beams.tension[0]) / Number(Beams.gauge[0]) < 0.3 * Number(metal[2]));

  for (const mass of [8.5, 16]) {
    for (const mask of [1, 6]) {
      a.reset_game(42, 1 / 60);
      a.set_rules(0);
      a.set_canyon(42, 0, mass);
      a.clear_supports();
      a.set_materials(mask);
      a.begin_search();
      const width = 384;
      evaluateWasm(p, width);
      const winners = Brain.scores.subarray(0, 4 * width).filter((v, i) => i % 4 === 3 && (v & 7) >= 4).length;
      assert.equal(winners > 0, mask === 6);
      assert(certify(p, width));
      assert.equal(Brain.verdict[0], mask === 1 ? 3 : 4);
      if (mask === 1) {
        assert(Brain.material.includes(timber));
        assert(Brain.area.every((v, j) => Brain.material[j] !== timber || v <= Math.fround(2.4)));
        for (let id = 0; id < width; id++) {
          a.propose_graph(id);
          assert(Beams.gauge.subarray(0, 144).every((v, i) => Beams.stock[i] !== timber || v <= Math.fround(2.4)));
        }
      } else {
        assert(Brain.material.includes(steel) || Brain.material.includes(cable));
        a.enable_swarm();
        a.publish_checkpoint(width);
        a.replay();
        for (let tick = 0; tick < 700 && Lab.stage[0] !== 2; tick++) a.step_tick();
        assert.equal(Trial.drive[0], 4);
        assert.equal(Trial.broken[0], 0);
        assert.equal(Trial.contacts[0], mass === 8.5 ? 3 : 2);
      }
      console.log("42 m unsupported, Strict", { mass, mask, width, winners });
    }
  }
}

// Leave jumps and sacrificial breaks enabled. Adding only bearings should
// give the same timber stock a viable load path for each heavy truck.
function testHeavySpans(p: HullProgram) {
  const { actions: a, tables: { Brain, Lab } } = p;
  for (const mass of [8.5, 16]) {
    const width = 1920;
    let seed = 0;
    for (const supported of [false, true]) {
      a.reset_game(42, 1 / 60);
      a.set_canyon(42, 0, mass);
      a.clear_supports();
      a.set_materials(1);
      assert.equal(Lab.rules[0], 1);
      if (supported) {
        for (let i = 0; i < 3; i++) a.set_pillar(i, (i - 1) * 10.5, -2.4);
      }
      a.begin_search();
      if (supported) assert.equal(Brain.root[0], seed);
      else seed = Number(Brain.root[0]);
      evaluateWasm(p, width);
      let passes = 0;
      for (let i = 0; i < width; i++) {
        const flags = Number(Brain.scores[4 * i + 3]);
        if ((flags & 7) >= 4) passes++;
        if (!supported) assert((flags >> 12) > 0, "Unsupported timber survived the heavy truck");
      }
      assert(certify(p, width));
      assert.equal(passes > 0, supported);
      assert.equal(Brain.verdict[0] === 4, supported);
      assert(Brain.material.includes(timber));
      assert(!Brain.material.includes(steel) && !Brain.material.includes(cable));
      console.log("42 m timber, Strict off", { mass, supported, width, passes });
    }
  }
}

function testStall(p: HullProgram) {
  const { actions: a, tables: { Brain, Beams, Joints, Lab } } = p;
  for (const mode of [0, 1]) {
    a.reset_game(42, 1 / 60);
    a.set_canyon(42, 0, 16);
    a.set_rules(mode);
    a.clear_supports();
    a.set_materials(1);
    a.begin_search();
    evaluateWasm(p, 96);
    assert(certify(p, 96));
    assert(Number(Brain.verdict[0]) < 4);
    const updates = Brain.updates[0];
    const cost = Number(Brain.price[0]);
    const distance = Number(Brain.distance[0]);
    const progress = Brain.px.slice();
    for (let epoch = 0; epoch < 14; epoch++) {
      Brain.scores.set([distance, cost - 60, 0, 3 + 16]);
      a.rank_graphs(1);
      assert.equal(Brain.nominee[0], -1, "Cheaper wreck at the same distance won");
      a.next_round();
    }
    assert(Number(Brain.stalled[0]) >= 12);
    assert.equal(Brain.updates[0], updates);
    assert.deepEqual(Brain.px, progress);
    a.set_materials(7);
    a.begin_search();
    assert.equal(Brain.stalled[0], 0);
    evaluateWasm(p, 1);
    assert(certify(p, 1));
    assert(Number(Brain.verdict[0]) < 4);
    // Repeat the same failed score to exercise the restart threshold.
    for (let epoch = 0; epoch < 3; epoch++) {
      a.rank_graphs(1);
      assert.equal(Brain.nominee[0], -1);
      a.next_round();
    }
    assert(Number(Brain.stalled[0]) >= 3);
    const shapes = new Set<string>();
    let min = 0, max = 0;
    for (let i = 576; i < 640; i++) {
      a.propose_graph(i);
      const y = Number(Joints.y[Number(Lab.bays[0]) + 7]);
      min = Math.min(min, y);
      max = Math.max(max, y);
      shapes.add([steel, cable, timber].filter(kind => Beams.kind.subarray(0, 144).includes(kind)).join());
      assert(!Brain.elite.every((w, j) => w === Brain.genes[j]));
    }
    assert(min < -5 && max > 5 && shapes.size >= 3);
  }
  console.log("Failed price ties rejected and fresh arches, under-trusses and stays explored in both rulesets");
}

export function testPhysics(program: HullProgram) {
  testConcrete(program);
  testContours(program);
  testLimits(program);
  testHeavySpans(program);
  testStall(program);
}
