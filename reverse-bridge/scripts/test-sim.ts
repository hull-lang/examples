import assert from "node:assert/strict";
import wabt from "wabt";
import { testCheckpoints } from "./test-checkpoints";
import { testGraph } from "./test-graph";
import { testPhysics } from "./test-physics";
import { testToolkit } from "./test-toolkit";
import type { HullLayout, HullProgram } from "../src/sim/step.hull?wasm";

const moduleUrl = new URL("../.hull/sim/program.js", import.meta.url);
const { createProgram, HULL_LAYOUT }: { createProgram(): HullProgram; HULL_LAYOUT: HullLayout } = await import(moduleUrl.href);
const bytes = await Bun.file(".hull/sim/program.wasm").bytes();
const binary = (await wabt()).readWasm(bytes, { readDebugNames: false, simd: true });
const functions = binary.toText({}).split("\n  (func ");
binary.destroy();
assert(functions.some((f) => f.includes("f32x4.mul") && f.includes("f32x4.extract_lane")),
  "No SIMD dot product in simulation Wasm");
assert(functions.some((f) => f.includes("f32x4.mul") && f.includes("v128.store")),
  "No SIMD integration in simulation Wasm");

const program = createProgram();
const { actions, tables } = program;
const { Lab, Trial, Brain, Beams, Joints, VfxSpawns } = tables;
const genesPerLane = Brain.elite.length, beamsPerLane = Beams.kind.length / Trial.len;
const snapshot = () => new Uint8Array(program.memory.buffer).slice();
const reset = () => {
  actions.reset_game(42, 1 / 60);
  assert.equal(Lab.rules[0], 1, "Strict mode must be off by default");
  actions.set_rules(0);
  Lab.stage[0] = 0;
};
const step = (ticks: number) => {
  for (let i = 0; i < ticks; i++) actions.step_tick();
};

function solve() {
  const distances: number[] = [];
  let farthest = 0, sparks = 0, decks = 0, splashes = 0, tilt = 0, fallingContacts = 0;
  const initial = Brain.genes.slice(0, genesPerLane);
  assert.equal(Trial.len, 16);
  assert(new Set(Trial.cost).size > 1, "No distinct neural designs");
  // A regression bound for this fixture only. Gameplay has no generation limit.
  for (let i = 0; i < 60 * 60 && Lab.stage[0] !== 2; i++) {
    const gen = Lab.generation[0];
    actions.step_tick();
    for (let e = 0; e < VfxSpawns.len; e++) {
      if (VfxSpawns.vfx_id[e] === 1) {
        sparks++;
        if (VfxSpawns.color_u32[e]) decks++;
      }
      if (VfxSpawns.vfx_id[e] === 2) splashes++;
    }
    if (Lab.generation[0] !== gen) {
      distances.push(farthest);
      farthest = 0;
      assert.deepEqual(Brain.genes.subarray(0, genesPerLane), Brain.elite);
    }
    farthest = Math.max(farthest, Trial.progress[0] ?? 0);
    if (Trial.drive[0] === 1) {
      tilt = Math.max(tilt, Math.abs(Trial.angle[0] ?? 0));
      if (Trial.contacts[0]) fallingContacts++;
    }
    assert(Number.isFinite(Trial.x[0]) && Number.isFinite(Trial.stress[0]));
  }
  distances.push(farthest);
  assert.equal(Lab.stage[0], 2, "Seed 42 did not solve Alpine Gorge");
  assert.equal(Trial.drive[0], 4);
  assert.equal(Trial.broken[0], 0);
  assert.equal(Trial.contacts[0], 2);
  assert((Trial.x[0] ?? 0) - 1.16 > (Lab.gap[0] ?? 0) / 2);
  assert((Trial.sag[0] ?? 0) > 0 && (Trial.sag[0] ?? Infinity) < 1.3);
  assert((Trial.peak[0] ?? 0) > 0);
  assert.notDeepEqual(initial, Brain.genes.slice(0, genesPerLane));
  assert((distances[0] ?? 1) < (distances[1] ?? 0) && distances.at(-1) === 1);
  assert((Lab.history[1] ?? 0) > (Lab.history[0] ?? 0));
  assert(sparks > 0 && splashes >= 2 && tilt > Math.PI, "No airborne rollover or splash");
  assert(decks > 0 && decks < sparks, "Expected both timber and steel failures");
  assert(fallingContacts > 0, "Tires lost contact with a collapsing deck");
  assert(Joints.x.every(Number.isFinite) && Joints.y.every(Number.isFinite));
  assert(Beams.stress.every(Number.isFinite));
  assert(Beams.kind.some((kind, i) => kind === 3 && (Beams.stress[i] ?? 0) > 0));
  return {
    distances, sparks, decks, splashes, ticks: tables.Clock.tick[0],
    sag: Trial.sag[0], peak: Trial.peak[0], members: Trial.members[0],
  };
}

try {
  reset();
  const fresh = snapshot();
  const run = solve();
  const solved = snapshot();
  reset();
  assert.deepEqual(snapshot(), fresh);
  assert.deepEqual(solve(), run);
  assert.deepEqual(snapshot(), solved);
  console.log("Alpine Gorge, deterministic replay", run);

  // Intervene on one network only. Bias it toward a thick deck, an overhead
  // arch and cable stays but remove every second diagonal from its web.
  const otherGauges = Beams.gauge.slice(beamsPerLane);
  const deck = Beams.gauge[0] ?? 0;
  Brain.genes.fill(0, 0, genesPerLane);
  Brain.genes[274] = 1;
  Brain.genes[277] = -1;
  Brain.genes[278] = 1;
  Brain.genes[279] = 1;
  actions.replay();
  assert((Beams.gauge[0] ?? 0) > deck && (Joints.y[11] ?? 0) > 0);
  assert.equal(Beams.kind[11], 0);
  assert([64, 65, 69, 70].every((i) => Beams.kind[i] === 3));
  assert.deepEqual(Beams.gauge.subarray(beamsPerLane), otherGauges);
  step(90);
  assert((Trial.broken[0] ?? 0) > 0, "Removing web diagonals had no physical effect");

  const edits = {
    load: () => actions.set_canyon(26, 1, 4),
    pin: () => actions.set_pin(0, 0.46, 6),
    banks: () => { actions.set_pin(0, 0.46, 6); actions.set_pin(4, 0.46, 6); },
    width: () => actions.set_canyon(34, 1, 1.8),
  };
  for (const [name, edit] of Object.entries(edits)) {
    new Uint8Array(program.memory.buffer).set(solved);
    actions.replay();
    // Test loss of both bearings on approach as well as a single pin
    // at midspan. The new cable stays can catch a one-sided failure.
    step(name === "banks" ? 48 : 124);
    if (name !== "banks") assert(Math.abs(Trial.x[0] ?? Infinity) < 0.1);
    const parent = Brain.genes.slice(0, genesPerLane);
    edit();
    let fractures = 0, impacts = 0, rejected = false;
    for (let i = 0; i < 7200 && Number(Lab.stage[0]) !== 2; i++) {
      actions.step_tick();
      if (Number(Lab.stage[0]) === 1) {
        fractures = Math.max(fractures, Trial.broken[0] ?? 0);
        rejected ||= Trial.drive[0] === 3;
        if (VfxSpawns.vfx_id.subarray(0, VfxSpawns.len).includes(2)) impacts++;
      }
    }
    if (name === "pin") {
      assert(fractures >= 2 && rejected && impacts === 0, "Stayed truss did not arrest and reject a damaged crossing");
    } else assert(fractures > 0 && impacts === 1, "Old span survived edit " + name);
    assert.equal(Lab.stage[0], 2);
    assert.equal(Trial.broken[0], 0);
    assert.equal(Trial.contacts[0], 2);
    assert.notDeepEqual(parent, Brain.genes.slice(0, genesPerLane));
    console.log(name, { fractures, impacts, recovered: Lab.generation[0] });
  }

  new Uint8Array(program.memory.buffer).set(solved);
  actions.replay();
  step(100);
  const before = Beams.rest.slice(0, 10);
  actions.set_canyon(36, -3, 4);
  assert.equal(Number(Lab.stage[0]), 1);
  assert.deepEqual(Beams.rest.subarray(0, 10), before);
  step(1);
  assert((Trial.broken[0] ?? 0) > 0 && VfxSpawns.len > 0, "Old span did not fracture");
  actions.set_pin(0, 0.46, 0);
  actions.set_pin(4, 0.46, 0);
  for (let i = 0; i < 60 * 120 && Lab.stage[0] !== 2; i++) actions.step_tick();
  assert.equal(Lab.stage[0], 2);
  assert.equal(Trial.progress[0], 1);
  assert.equal(Trial.broken[0], 0);
  assert(Beams.kind.subarray(39, 55).every((kind) => kind === 0));
  console.log("Edited 36 m span, 4 t, no pins, solved generation", Lab.generation[0]);

  reset();
  step(35);
  const scout = snapshot();
  step(12);
  const lightSag = Joints.y[1];
  new Uint8Array(program.memory.buffer).set(scout);
  actions.set_canyon(26, 1, 4);
  step(12);
  assert((Joints.y[1] ?? Infinity) < (lightSag ?? 0), "Axle load did not transfer");
  // The same weights should infer a different section near a removed pin.
  reset();
  actions.retrain();
  const pinnedGenes = Brain.genes.slice();
  const left = Beams.gauge[0], right = Beams.gauge[9];
  reset();
  actions.set_pin(0, 0.46, 0);
  actions.retrain();
  assert.deepEqual(Brain.genes, pinnedGenes);
  assert.notEqual(Beams.gauge[0], left);
  assert.equal(Beams.gauge[9], right);
  reset();
  const origin = ((Joints.y[21] ?? 0) + (Joints.y[1] ?? 0)) / 2;
  actions.set_pin(0, 0.46, 0);
  assert.equal(VfxSpawns.len, 2);
  assert.equal(VfxSpawns.y[0], Math.fround(origin));
  actions.set_pin(0, 0.46, 3.4);
  assert.equal(Beams.damage[39], 0);
  assert.equal(Beams.stress[39], 0);
  reset();
  actions.set_pin(0, 1, 5.75);
  step(1);
  assert((Trial.broken[0] ?? 0) > 0);
  actions.set_pin(1, 0.3, 2);
  actions.retrain();
  assert.equal(Beams.kind[41], 2);
  assert.equal(Joints.y[22], -2);
  const genes = Brain.genes.slice();
  actions.mutate();
  assert.notDeepEqual(Brain.genes, genes);
  assert.equal(Lab.depth[1], 2);
  reset();
  assert.deepEqual(snapshot(), fresh);
  // A finished hidden graph must keep its verdict, pose and damage while
  // the visible truck and the remaining challengers keep advancing.
  let finished = -1;
  for (let i = 0; i < 600 && finished < 0; i++) {
    actions.step_tick();
    finished = Trial.drive.findIndex((status, lane) => lane > 0 && status >= 2);
  }
  assert(finished > 0);
  const jointCount = Joints.x.length / Trial.len;
  const held = () => ({
    y: Joints.y.slice(finished * jointCount, (finished + 1) * jointCount),
    damage: Beams.damage.slice(finished * beamsPerLane, (finished + 1) * beamsPerLane),
    drive: Trial.drive[finished], broken: Trial.broken[finished], sag: Trial.sag[finished],
  });
  const frozen = held();
  const time = Number(Trial.finished[finished]);
  actions.step_tick();
  assert.deepEqual(held(), frozen);
  assert(Number(Trial.finished[finished]) > time);
  console.log("Passed SIMD, network intervention, axle load, anchor, mutation, terminal freeze and full-memory reset checks");
  testToolkit(program);
  testPhysics(program);
  testGraph(program);
  testCheckpoints(program, createProgram, HULL_LAYOUT);
} finally {
  program.dispose();
}
