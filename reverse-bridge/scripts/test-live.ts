import assert from "node:assert/strict";
import { createClock } from "../src/host/clock";
import { createEvolution } from "../src/host/evolution";
import { createProgram } from "../src/sim/step.hull?wasm";
import type { GameRenderer } from "../src/render/renderer";

// Time every offscreen presentation separately with the actual background
// search, cooperative GPU submissions and Wasm hot-swaps all enabled.
export async function testLive(device: GPUDevice, renderer: GameRenderer) {
  const live = createProgram(), search = createProgram();
  const errors: string[] = [];
  const evolution = await createEvolution(device, live, reason => errors.push(reason), search);
  const { actions: a, tables } = live;
  const { Lab, Clock, Trial } = tables;
  const clock = createClock(live, renderer.effects, { hit() {}, complete() {} });
  const width = 1408, height = 840;
  const texture = device.createTexture({
    size: [width, height], format: "rgba8unorm-srgb", usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const view = texture.createView();
  function frame() {
    evolution.update(true);
    const ticks = clock.advance(1 / 60, 16);
    assert.equal(ticks, 16);
    renderer.render(tables, view, width, height, 1 / 60, ticks / 60, clock.alpha());
  }
  try {
    for (const gap of [26, 72]) {
      a.reset_game(42, clock.fixedDt);
      a.set_canyon(gap, 1, gap === 26 ? 1.8 : 4);
      if (gap === 26) {
        a.set_rules(1);
        a.set_materials(1);
        a.set_budget(11000);
      } else {
        for (let i = 0; i < 3; i++) a.set_pillar(i, (i - 1) * gap / 4, -2.4);
      }
      renderer.effects.clear();
      clock.reset();
      const time: number[] = [];
      const started = performance.now();
      let peakCPU = 0, peak = 0, peakFrame = 0;
      while (time.length < 300 || Number(Lab.tested[0]) < (gap === 26 ? 3 : 1) * 960) {
        const then = performance.now();
        frame();
        peakCPU = Math.max(peakCPU, performance.now() - then);
        await device.queue.onSubmittedWorkDone();
        const duration = performance.now() - then;
        time.push(duration);
        if (duration > peak) {
          peak = duration;
          peakFrame = time.length;
        }
        assert.deepEqual(errors, []);
        assert(Number.isFinite(Trial.x[0]) && Number.isFinite(Trial.stress[0]));
      }
      const count = time.length;
      assert.equal(Clock.tick[0], count * 16);
      assert(evolution.rate > 0);
      time.sort((a, b) => a - b);
      const p95 = Number(time[Math.ceil(count * 0.95) - 1]);
      console.log("Concurrent 16× playback + search", {
        gap, frames: count, tested: Lab.tested[0], bridgesPerSecond: evolution.rate,
        ms: Math.round(performance.now() - started), peakCPU: peakCPU.toFixed(2),
        p95: p95.toFixed(2), max: peak.toFixed(2), peakFrame,
      });
      assert(p95 < 1000 / 60, "Concurrent search starved rendering");
      evolution.update(false);
      const tested = Lab.tested[0];
      await device.queue.onSubmittedWorkDone();
      assert.equal(Lab.tested[0], tested);
      assert.equal(evolution.rate, 0);
    }
  } finally {
    evolution.dispose();
    evolution.dispose();
    texture.destroy();
    live.dispose();
    search.dispose();
  }
}
