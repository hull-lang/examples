import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { createSwarm } from "../src/host/swarm";
import { connectSearch } from "../src/host/evolution";
import { createProgram, type HullProgram } from "../src/sim/step.hull?wasm";
import type { GameRenderer } from "../src/render/renderer";
import { clip } from "./showcase";

type Surface = { draw(dt: number): void; copy(name?: string): Promise<Uint8Array> };

export async function captureGraph(device: GPUDevice, surface: Surface, p: HullProgram, renderer: GameRenderer) {
  const { actions: a, tables: { Brain, Lab, Trial, VfxSpawns } } = p;
  const { effects, camera } = renderer;
  const search = createProgram();
  const rounds = connectSearch(p, search);
  const swarm = await createSwarm(device, search);
  const video = clip("any-percent");
  // Play certified graphs through the same handoff as the live game.
  const costs: number[] = [], pieces: number[] = [];
  function prepare(any: boolean) {
    a.reset_game(any ? 52 : 42, 1 / 60);
    a.set_rules(Number(any));
    a.set_materials(1);
    a.set_budget(any ? 11000 : 18000);
    a.enable_swarm();
    rounds.begin();
    a.set_golf(0);
    effects.clear();
    camera.home();
  }
  async function round() {
    const batch = await swarm.evaluate();
    assert(batch);
    rounds.publish(batch.width);
    a.replay();
    assert.equal(Trial.cost[0], Brain.price[0]);
    assert.equal(Trial.members[0], Brain.pieces[0]);
    assert(!Brain.material.includes(2) && !Brain.material.includes(3));
  }
  function follow(zoom: number, fraction: number, yaw: number, pitch: number, x = Number(Trial.x[0]), y = Number(Trial.y[0])) {
    camera.home();
    camera.orbit(yaw, pitch);
    camera.zoom(zoom);
    camera.update(1408 / 840, 26, 1, 1 / 60, true);
    const unit = camera.unitsPerPixel(840);
    camera.pan(-fraction * x / unit, fraction * (0.68 + y) / unit, 840);
  }

  try {
    prepare(false);
    for (let n = 1; n <= 5; n++) {
      await round();
      for (let tick = 0; tick < 120; tick++) a.step_tick();
      follow(0.84, 0, 19, 25);
      if (n === 2) {
        assert.equal(Lab.dropped[0], 1);
        surface.draw(1 / 60);
        await surface.copy("whittle-cut");
        for (let i = 0; i < 20; i++) {
          a.step_tick();
          surface.draw(1 / 60);
        }
      } else surface.draw(0);
      if (n === 1 || n === 2 || n === 5) await surface.copy("whittle" + n);
    }
    assert.equal(Brain.verdict[0], 4);
    assert(Number(Trial.cost[0]) <= 18000 && Number(Trial.members[0]) < 32);

    prepare(true);
    // Keep golfing after the first win to see the sacrificial timber tie.
    for (let n = 1; n <= 8; n++) {
      await round();
      costs.push(Math.ceil(Number(Trial.cost[0])));
      pieces.push(Number(Trial.members[0]));
      if (n === 1) {
        for (let f = 0; f < 100; f++) a.step_tick();
        follow(0.84, 0, 19, 25);
        surface.draw(0);
        await surface.copy("any-seed");
      }
    }
    assert.equal(Brain.verdict[0], 4);
    assert(Number(Trial.cost[0]) < 11000 && Number(Trial.members[0]) <= 12);
    assert(Brain.material.includes(4) && Brain.material[0] === 0);
    const installed = Number(Trial.members[0]);
    const events: { tick: number; x: number; y: number; drive: number; broken: number; contacts: number }[] = [];
    // Locate touchdown and fracture times on this device's actual winner.
    // The timeline can vary with the GPU's choice of the cheapest candidate.
    for (let tick = 1; tick <= 600 && Lab.stage[0] !== 2; tick++) {
      const drive = Trial.drive[0], broken = Trial.broken[0];
      a.step_tick();
      if (drive !== Trial.drive[0] || broken !== Trial.broken[0]) {
        events.push({ tick, x: Number(Trial.x[0]), y: Number(Trial.y[0]), drive: Number(Trial.drive[0]),
          broken: Number(Trial.broken[0]), contacts: Number(Trial.contacts[0]) });
      }
    }
    const takeoff = events.find(e => e.x > 0 && e.drive === 1);
    const fracture = events.find(e => e.broken > 0);
    const touchdown = events.find(e => e.x >= 13 && e.contacts > 0);
    const solved = events.find(e => e.drive === 4);
    assert(takeoff && fracture && touchdown && solved && takeoff.tick < touchdown.tick);
    const air = Math.floor((takeoff.tick + touchdown.tick) / 2);
    const shots = new Map([
      [34, "any-jump"], [52, "any-catch"], [128, "any-span"], [fracture.tick + 1, "any-break"],
      [fracture.tick + 3, "any0"], [fracture.tick + 4, "any1"], [fracture.tick + 5, "any2"],
      [air, "any-air"], [touchdown.tick, "any-landing"], [solved.tick, "any-solved"],
    ]);
    assert.equal(shots.size, 10);
    a.replay();
    for (let tick = 1; tick <= solved.tick + 29; tick++) {
      a.step_tick();
      effects.emit(VfxSpawns);
      // Establish the missing launch panel, reveal the hanging span,
      // then hold the camera steady across the break and follow the landing.
      if (tick <= 70) follow(0.38, 0.91, 77 - 0.29 * tick, 37);
      else if (tick < 180) follow(0.89 - 0.00067 * (tick - 70), 0, 9 + (tick - 70) * 0.31, 17);
      else if (tick <= air) follow(0.59, 1, 55, 12, 10.3, -0.12);
      else follow(0.37, 0.98, -12 + (tick - air) * 0.42, 23);
      surface.draw(1 / 60);
      const name = shots.get(tick);
      if (name || (video && !(tick % 2))) {
        const pixels = await surface.copy(name);
        if (video && !(tick % 2)) await video.write(pixels);
      }
      if (tick === air) assert.equal(Trial.drive[0], 1);
      if (tick % 16 === 0) await device.queue.onSubmittedWorkDone();
    }
    assert.equal(Lab.stage[0], 2);
    assert.equal(Trial.drive[0], 4);
    assert.equal(Trial.contacts[0], 2);
    assert(Number(Trial.broken[0]) > 0 && Number(Trial.sag[0]) > 1.3);
    assert.equal(Number(Trial.members[0]) + Number(Trial.broken[0]), installed);
    const graph = Array.from(Brain.material.entries()).filter(([, role]) => role).map(([i, material]) => ({
      a: Brain.from[i], b: Brain.to[i], material: material === 4 ? "timber" : "deck",
      gauge: Brain.area[i], peakLoad: Brain.load[i],
    }));
    const joints = Array.from(Brain.px, (x, i) => ({ x, y: Brain.py[i], fixed: !Brain.inverse[i] }))
      .slice(0, Number(Lab.bays[0]) + 1);
    const report = { seed: 52, gap: Lab.gap[0], rise: Lab.rise[0], tons: Lab.mass[0], mode: "Any%", mask: Lab.materials[0],
      cap: Lab.budget[0], tested: Lab.tested[0], costs, pieces, bill: Trial.cost[0], sag: Trial.sag[0], events };
    await writeFile(".vqa/any-percent.json", JSON.stringify({ ...report, graph, joints }, null, 2) + "\n");
    console.log("Certified Any% timber", report);
  } finally {
    swarm.dispose();
    search.dispose();
    camera.home();
    effects.clear();
    await video?.close();
  }
}
