// Time every simulation tick of the same full tour as check-flight.
// Include the first sector change and the second planet's descent.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { out } from "./load-engine.mjs";
import { measureFrames, openDawn } from "./qa-dawn.mjs";

const hz = 120;
const ticks = 84 * hz;
const window = 90;
const dawn = await openDawn(1600, 900);
const { prog, engine, show, device, gpuErrors } = dawn;
const { actions, tables: { Flight, System } } = prog;
const serial = process.argv.includes("--serial");
const report = { hz, ticks, serial, runs: [], gpuErrors };
try {
  for (const [width, height] of [[1600, 900], [3456, 2234]]) {
    dawn.resize(width, height);
    actions.visit(0, 0, 0, 0);
    actions.toggle_tour();
    show.frame(dawn.view, 0);
    await device.queue.onSubmittedWorkDone();
    const windows = [];
    const started = performance.now();
    let jumps = 0;
    for (let tick = 0; tick < ticks; tick += window) {
      const { mode, query } = engine.instruments(prog);
      const heightKm = Flight.height[0];
      const row = await measureFrames(dawn, mode + " " + tick / hz + "s", window, i => {
        const star = System.star[0];
        actions.step(1 / hz);
        if (System.star[0] !== star) {
          assert.equal(Flight.warp[0], 1);
          jumps++;
        }
        const { wind, q, surf } = engine.soundDNA(prog.tables);
        assert(wind >= 0 && q >= 0 && surf >= 0);
        if ((tick + i) % 12 === 0) engine.instruments(prog);
        if (serial) return show.frame(dawn.view, 1 / hz);
        return show.encodeFrame(dawn.view, 1 / hz);
      });
      windows.push({ tick, query, heightKm, ...row });
    }
    const elapsed = (performance.now() - started) / 1000;
    assert.equal(jumps, 1);
    assert.equal(engine.instruments(prog).mode, "Climb");
    assert.equal(engine.instruments(prog).query, engine.encodeAddress(-1, -1, 0, 0));
    const stats = {
      width, height, elapsed, fps: ticks / elapsed,
      gpuP95Ms: Math.max(...windows.map(w => w.gpuP95Ms)),
      sceneP95Ms: Math.max(...windows.map(w => w.passP95Ms.scene)),
      wallP95Ms: Math.max(...windows.map(w => w.wallP95Ms)),
      peakMs: Math.max(...windows.map(w => w.gpuPeakMs)),
      over120Hz: windows.reduce((sum, w) => sum + w.over120Hz, 0),
    };
    console.log("Tour", stats);
    report.runs.push({ ...stats, windows });
  }
} finally {
  report.leaks = await dawn.close();
  console.log("leaks", report.leaks, "uncaptured", gpuErrors.length);
}
writeFileSync(join(out, serial ? "tour-serial.json" : "tour.json"), JSON.stringify(report, null, 2) + "\n");
assert.deepEqual(gpuErrors, []);
assert.equal(report.leaks.liveTextures, 0);
assert.equal(report.leaks.liveBuffers, 0);
assert.equal(report.leaks.msaaStoreViolations, 0);
assert.deepEqual(report.runs.flatMap(run => run.windows.flatMap(w => w.failures)), []);
