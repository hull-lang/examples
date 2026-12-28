import assert from "node:assert/strict";
import type { HullProgram } from "../src/sim/step.hull?wasm";
import { applySupports, presetIndex, terrains } from "../src/host/terrains";

const deck = 1, steel = 2, cable = 3, timber = 4;
const across = 4, overBudget = 5;

export function testToolkit(program: HullProgram) {
  const { actions: a, tables } = program;
  const { Lab, Trial, Brain, Beams, Joints, VfxSpawns } = tables;
  const stride = Beams.kind.length / Trial.len;
  const visible = Beams.kind.subarray(0, stride);
  const tick = () => a.step_tick();
  const reset = () => {
    a.reset_game(42, 1 / 60);
    assert.equal(Lab.rules[0], 1, "Strict mode must be off by default");
    a.set_rules(0);
    Lab.stage[0] = 0;
  };
  const snapshot = () => new Uint8Array(program.memory.buffer).slice();
  const stage = () => Number(Lab.stage[0]);
  const waitForSolve = () => {
    let wood = 0, rejected = 0;
    for (let f = 0; f < 12000 && stage() !== 2; f++) {
      tick();
      for (let e = 0; e < VfxSpawns.len; e++) {
        if (VfxSpawns.vfx_id[e] === 3 && VfxSpawns.color_u32[e]) wood++;
      }
      if (Trial.drive[0] === overBudget && Trial.contacts[0] === 2 && Trial.broken[0] === 0) rejected++;
      if (Lab.budget[0]) {
        for (let i = 0; i < Trial.len; i++) {
          if (Trial.drive[i] === across) assert((Trial.cost[i] ?? Infinity) <= (Lab.budget[0] ?? 0));
        }
      }
      if (stage() === 0 && Lab.elapsed[0] === 0) verifyMaterials();
    }
    assert.equal(stage(), 2, "No solution in regression fixture");
    assert.equal(Trial.drive[0], across);
    assert.equal(Trial.contacts[0], 2);
    assert.equal(Trial.progress[0], 1);
    assert.equal(Trial.broken[0], 0);
    assert(Beams.stress.every(Number.isFinite));
    assert(Joints.x.every(Number.isFinite) && Joints.y.every(Number.isFinite));
    verifyMaterials();
    verifyCost();
    return { wood, rejected, generation: Lab.generation[0], cost: Math.round(Trial.cost[0] ?? 0) };
  };
  function verifyMaterials() {
    const mask = Lab.materials[0] ?? 0;
    if (!(mask & 1)) assert(!Beams.kind.includes(timber));
    if (!(mask & 2)) assert(!Beams.kind.includes(steel));
    if (!(mask & 4)) {
      assert(!Beams.kind.includes(cable));
      assert(Trial.tower.every((value) => value === 0) && Trial.pylon.every((value) => value === 0));
    }
  }
  function verifyCost() {
    let total = (Trial.tower[0] ?? 0) * 1000;
    const head = Trial.pylon[0] ?? 0;
    for (const d of Lab.pier_depth) if (head && d) total += (d + head) * 500;
    for (const [i, material] of visible.entries()) {
      if (!material) continue;
      const area = Beams.gauge[i] ?? 0;
      const rate = material === deck ? 220 + 96 * area : area * (material === timber ? 82 : material === steel ? 228 : 96);
      total += rate * (Beams.rest[i] ?? 0);
      if (material === cable) assert((Beams.stress[i] ?? -1) >= 0, "Cable resisted compression");
    }
    assert(Math.abs(total - (Trial.cost[0] ?? 0)) < 0.25, "Bill differs from the surviving design");
  }

  reset();
  const fresh = snapshot();
  // Separate availability from mutation. Weights must be identical for all
  // three runs, with a real response in the network's deck gauge.
  const gauges = new Set<number>();
  let original: Float32Array | undefined;
  for (const mask of [7, 6, 5, 3]) {
    reset();
    a.set_materials(mask);
    a.retrain();
    original ??= Brain.genes.slice();
    assert.deepEqual(Brain.genes, original);
    assert.deepEqual([...Brain.context.slice(0, 3)], [1, 2, 4].map((bit) => Number(!(mask & bit))));
    gauges.add(Beams.gauge[0] ?? 0);
    verifyMaterials();
  }
  assert.equal(gauges.size, 4);
  const sections: number[][] = [];
  for (const [label, mask] of [
    ["No steel", 5], ["No cables", 3], ["No timber", 6], ["Cables only", 4], ["Timber only", 1], ["Steel only", 2],
  ] as const) {
    reset();
    for (let f = 0; f < 41; f++) tick();
    a.set_materials(mask);
    assert.equal(stage(), 1);
    verifyMaterials();
    if (!(mask & 2)) assert(VfxSpawns.len > 0 && (Trial.broken[0] ?? 0) > 0, "Banned steel did not snap");
    const result = waitForSolve();
    console.log(label, result);
    if (mask === 1) assert(result.wood > 0 && visible.includes(timber));
    if (mask === 4) assert(visible.includes(cable) && (Trial.tower[0] ?? 0) > 0);
    if (mask === 1 || mask === 2) {
      // Equal neural sections isolate the material model at the same length.
      Brain.genes.fill(0, 0, Brain.elite.length);
      a.replay();
      assert.equal(visible[10], mask === 1 ? timber : steel);
      sections.push([Beams.k[10], Beams.tension[10], Beams.compression[10],
        Trial.cost[0], 1 / (Joints.inv_mass[11] ?? 0)].map(Number));
    }
  }
  assert(sections[0]?.every((v, i) => v < (sections[1]?.[i] ?? 0)), "Timber must be lighter, cheaper and weaker");
  reset();
  a.set_materials(0);
  a.retrain();
  verifyMaterials();
  assert(visible.every((kind) => kind === 0 || kind === deck));
  for (let i = 0; i < 600; i++) tick();
  assert.notEqual(stage(), 2);

  function squeeze() {
    reset();
    waitForSolve();
    const initial = Trial.cost[0] ?? 0;
    const initialMembers = Trial.members[0] ?? 0;
    assert(initial > 24000);
    a.set_budget(24000);
    assert.equal(stage(), 1);
    const result = waitForSolve();
    assert(result.rejected > 0 && result.generation && result.generation > 1, "No intact over-cap stop was rejected");
    assert(result.cost <= 24000 && result.cost < initial);
    assert((Trial.members[0] ?? 999) < initialMembers, "Budget squeeze did not prune any bridge members");
    assert(visible.includes(timber) || visible.includes(cable));
    console.log("Cap $24k", { initial: Math.round(initial), initialMembers, members: Trial.members[0], ...result });
    return snapshot();
  }
  assert.deepEqual(squeeze(), squeeze(), "Budget evolution diverged");
  // Tight $18k squeeze + no-cables $20k squeeze both must prune pieces and solve.
  reset();
  waitForSolve();
  const baseMembers = Trial.members[0] ?? 0;
  a.set_budget(18000);
  const tight = waitForSolve();
  assert(tight.cost <= 18000 && (Trial.members[0] ?? 999) < baseMembers - 10, "Tight $18k cap failed to prune members");
  console.log("Cap $18k", { baseMembers, members: Trial.members[0], ...tight });
  reset();
  a.set_materials(3);
  waitForSolve();
  const trussMembers = Trial.members[0] ?? 0;
  a.set_budget(22000);
  const prunedTruss = waitForSolve();
  assert(prunedTruss.cost <= 22000 && (Trial.members[0] ?? 999) < trussMembers - 6, "No-cables $22k cap failed to prune truss members");
  console.log("No-cables Cap $22k", { trussMembers, members: Trial.members[0], ...prunedTruss });
  a.set_budget(1);
  for (let f = 0; f < 1100; f++) {
    tick();
    assert(!Trial.drive.includes(across));
    assert.notEqual(stage(), 2);
  }
  a.set_budget(0);
  waitForSolve();

  for (const width of [60, 70, 72]) {
    reset();
    const rise = width === 70 ? -3 : 0;
    a.set_canyon(width, rise, 4);
    for (let i = 0; i < 3; i++) {
      const t = (i + 1) / 4;
      a.set_pillar(i, (t - 0.5) * width, t * rise - 2.4);
    }
    // Exercise a fresh, pylon-supported population on the viaduct and
    // mid-run refits on the two wider gorges.
    if (width === 60) a.retrain();
    const result = waitForSolve();
    const bays = Lab.bays[0] ?? 0;
    assert(bays >= 20 && width / bays <= 3);
    assert.equal(visible.filter((role) => role === deck).length, bays);
    const first = 2 * bays + 9;
    for (let i = 0; i < 3; i++) {
      const node = first + i;
      assert.equal(Joints.inv_mass[node], 0);
      assert.equal(Joints.x[node], (i - 1) * width / 4);
      assert(Math.abs((Joints.y[node] ?? 0) - (rise * (i + 1) / 4 - 2.4)) < 0.001);
      const legs = visible.filter((kind, j) => kind && Beams.a[j] === node && Math.abs(Beams.stress[j] ?? 0) > 0);
      assert.equal(legs.length, 3, "No loaded bearing and diagonal pair at pillar " + i);
    }
    if (width === 60) assert((Trial.pylon[0] ?? 0) > 0 && visible.includes(cable));
    console.log(width + " m with three loaded piers", { bays, ...result });
    a.replay();
    for (let i = 0; i < 120; i++) tick();
    a.set_pillar(1, 1.625, -5.75);
    assert(Math.abs((Joints.x[first + 1] ?? 0) - 1.625) < 0.001 && Joints.y[first + 1] === -5.75);
    tick();
    assert((Trial.broken[0] ?? 0) > 0);
    a.remove_pillar(0);
    assert.equal(Lab.pier_depth[0], 0);
    a.clear_supports();
    assert(Lab.pier_depth.every((value) => !value) && Lab.depth.every((value) => !value));
  }

  // Isolate contact with the pillar from contact with a road panel.
  for (const side of [false, true]) {
    reset();
    a.set_pillar(0, 0, -3);
    a.retrain();
    Trial.drive[0] = 1;
    Trial.x[0] = side ? -4.2 : 0;
    Trial.y[0] = side ? -6 : -1.65;
    Trial.vy[0] = side ? 0 : -3;
    Trial.vx[0] = side ? 7 : 0;
    for (let f = 0; f < 40; f++) tick();
    assert.equal(Trial.contacts[0], 0);
    assert.equal(Trial.progress[0], 0);
    if (side) {
      assert((Trial.vx[0] ?? 0) < -1 && Math.abs(Trial.spin[0] ?? 0) > 0.1, "Missing shaft rebound");
    } else {
      assert(Math.abs((Trial.y[0] ?? 0) + 2.014) < 0.01 && Math.abs(Trial.vy[0] ?? 1) < 0.01, "Fell through cap");
    }
  }

  // The same pier-supported 72 m gorge admits both a wooden truss with
  // zero stay cables and a suspended deck with no rigid web stock.
  for (const mask of [1, 4]) {
    reset();
    a.clear_supports();
    a.set_canyon(72, 5, 4);
    a.set_materials(mask);
    for (let i = 1; i <= 3; i++) a.set_pillar(i - 1, 18 * (i - 2), i * 1.25 - 2.4);
    const result = waitForSolve();
    assert(visible.includes(mask === 1 ? timber : cable));
    assert.equal(Lab.bays[0], 24);
    assert(Math.abs((Lab.deck_floor[0] ?? 0) - Math.hypot(72, 5) * (220 + 96 * 1.12 * 0.18)) < 0.01);
    console.log("72 m, 5 m climb,", mask === 1 ? "timber" : "suspension", result);
  }
  reset();
  a.set_canyon(90, 0, 4);
  assert.equal(Lab.gap[0], 72);
  for (const [i, x] of [-25, -29, -18].entries()) a.set_pillar(i, x, -3);
  a.set_canyon(10, -5, 4);
  assert.equal(Number(Lab.gap[0]), 16);
  const stations = [...Lab.pier_t].sort((a, b) => a - b);
  assert(stations.every((x, i) => x > 0.16 && x < 0.84 && (!i || (x - (stations[i - 1] ?? 0)) * 16 > 3.79)));
  reset();
  const depths = [-5, -2, 2, 5, -5, -2, 2, 5];
  for (const [i, depth] of depths.entries()) a.set_pin(i, 0.46, depth);
  console.log("All eight pins", waitForSolve());
  for (const [i, depth] of depths.entries()) {
    const node = 21 + i;
    assert.equal(Joints.inv_mass[node], 0);
    assert.equal(Joints.y[node], (i < 4 ? 0 : 1) - depth);
    assert.equal(Beams.a[39 + i * 2], node);
    if (depth < 0) assert.equal(Beams.kind[39 + i * 2], cable);
  }
  for (const [i, preset] of terrains.entries()) {
    reset();
    a.set_canyon(preset.gap, preset.rise, preset.tons);
    applySupports(program, preset);
    assert.equal(presetIndex(Lab), i);
    const built = snapshot();
    applySupports(program, preset);
    assert.deepEqual(snapshot(), built, "An unchanged support reset damaged the span");
  }
  reset();
  assert.deepEqual(snapshot(), fresh, "Extended state survived reset");
}
