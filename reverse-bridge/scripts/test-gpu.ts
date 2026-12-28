import assert from "node:assert/strict";
import { testConcrete } from "./test-concrete";
import { testLive } from "./test-live";
import { testTuning } from "./test-tuning";
import { testSwarm } from "./test-swarm";
import { readFile } from "node:fs/promises";
import { installCoreGpuLeakGuard } from "@hull-lang/engine/core/render/graph";
import { createGpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import { createEffects } from "../src/render/effects";
import { createClock, speeds } from "../src/host/clock";
import { loadModels } from "../src/assets/meshes";
import { GPU_TABLES } from "../src/render/scene.hull?render";
import { createGameRenderer } from "../src/render/renderer";
import { createProgram } from "../src/sim/step.hull?wasm";

const quantile = (series: number[], q: number) => {
  const sorted = series.slice().sort((a, b) => a - b);
  const value = sorted[Math.ceil(q * sorted.length) - 1];
  if (!value) throw Error("Empty timing sample");
  return Number(value.toFixed(2));
};

// Native GPU throughput only. Includes Wasm, geometry and waiting for the
// submitted pair. Does not measure DOM updates, presentation or browser FPS.
export async function run(device: GPUDevice) {
  const models = await loadModels((id) => readFile(`public/assets/${id}.glb`));
  const guard = installCoreGpuLeakGuard(device);
  await testTuning(device);
  await testConcrete(device);
  await testSwarm(device);
  await device.queue.onSubmittedWorkDone();
  assert.equal(guard.getStats().liveBuffers, 0, "Swarm buffers leaked");
  assert.equal(guard.getStats().liveTextures, 0, "Swarm textures leaked");
  const program = createProgram();
  const format = "rgba8unorm-srgb";
  const { cooked } = models;
  const { megaBuf } = cooked;
  const manifest = { ...megaBuf.manifest, totalVertices: GPU_TABLES.Vertices.capacity + 1 };
  assert.throws(() => createGameRenderer(device, format, {
    ...models, cooked: { ...cooked, megaBuf: { ...megaBuf, manifest } },
  }), /Vertex budget exceeded/);
  assert.equal(guard.getStats().liveBuffers, 0, "Buffers leaked on initialization failure");
  assert.equal(guard.getStats().liveTextures, 0, "Textures leaked on initialization failure");
  console.log("Passed initialization rollback on an oversized asset pack");
  const renderer = createGameRenderer(device, format, models);
  try {
    const { actions, tables } = program;
    const clock = createClock(program, renderer.effects, { hit() {}, complete() {} });
    // A single live ban breaks 33 steel members. At high speed the frame
    // can include multiple such batches but only three bursts may spawn.
    const pool = createGpuParticlePool({ device, killY: null });
    try {
      let pieces = 0;
      const fx = createEffects(pool, () => { pieces++; });
      for (const rate of [1, 8, 16]) {
        actions.reset_game(42, clock.fixedDt);
        fx.clear();
        actions.set_materials(5);
        const events = tables.VfxSpawns;
        assert.equal(events.len, 33);
        for (let i = 0; i < rate; i++) fx.emit(events, 0, rate);
        assert.equal(pool.pendingCount, rate === 1 ? 16 * 18 : 3 * 8);
        pieces = 0;
        const encoder = device.createCommandEncoder();
        fx.step(encoder, clock.fixedDt * rate, tables.Lab.river[0] ?? 0);
        device.queue.submit([encoder.finish()]);
        assert.equal(pieces, rate === 1 ? 48 : 9);
        assert.equal(pool.pendingCount, 0);
        fx.emit(events, 0, rate);
        assert(pool.pendingCount > 0, "A new frame must accept new bursts");
      }
      await device.queue.onSubmittedWorkDone();
      console.log("Steel cascade capped at 24 sparks and 9 fragments per frame at 8× and 16×");
    } finally {
      pool.dispose();
    }
    for (const hz of [30, 60, 120]) for (const rate of speeds) {
      actions.reset_game(42, clock.fixedDt);
      clock.reset();
      for (let i = 0; i < hz; i++) clock.advance(1 / hz, rate);
      assert.equal(tables.Clock.tick[0], 60 * rate, rate + "× at " + hz + " Hz");
      assert.equal(clock.advance(1 / hz, 0), 0);
      assert.equal(tables.Clock.tick[0], 60 * rate);
      renderer.effects.clear();
    }
    console.log("All speeds matched the Wasm clock at 30, 60 and 120 Hz");
    // Preserve the exact lockstep clock regression independently of GPU timing.
    actions.reset_game(42, clock.fixedDt);
    clock.reset();
    actions.set_rules(0);
    tables.Lab.stage[0] = 0;
    for (let i = 0; i < 51; i++) clock.advance(1 / 60, 16);
    assert.equal(tables.Clock.tick[0], 816);
    assert.notEqual(tables.Lab.stage[0], 2, "16× ran too fast");
    clock.advance(1 / 60, 16);
    assert.equal(tables.Lab.stage[0], 2, "Missed the 825-tick crossing");
    assert.equal(tables.Lab.generation[0], 3);
    for (const [width, height, rate] of [
      [1408, 840, 1], [3456, 2234, 1], [1408, 840, 16], [3456, 2234, 16],
    ] as const) {
      actions.reset_game(42, clock.fixedDt);
      clock.reset();
      renderer.effects.clear();
      if (rate === 16) {
        actions.set_canyon(72, 0, 4);
        for (let i = 0; i < 3; i++) actions.set_pillar(i, 18 * (i - 1), -2.4);
        for (let i = 0; i < 8; i++) actions.set_pin(i, 0.46, (i % 4 - 1.5) * 3.5);
        actions.retrain();
        assert.equal(tables.Lab.bays[0], 24);
      }
      const target = device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
      try {
        const output = target.createView();
        const ms: number[] = [];
        const draw = () => {
          if (tables.Lab.stage[0] === 2) actions.replay();
          const ticks = clock.advance(1 / 60, rate);
          assert.equal(ticks, rate);
          renderer.render(tables, output, width, height, 1 / 60, ticks / 60, clock.alpha());
        };
        for (let i = 0; i < 24; i++) draw();
        await device.queue.onSubmittedWorkDone();
        guard.resetFrameBaseline();
        for (let i = 0; i < 150; i++) {
          const start = performance.now();
          draw();
          draw();
          await device.queue.onSubmittedWorkDone();
          ms.push((performance.now() - start) / 2);
        }
        assert.equal(tables.Clock.tick[0], 324 * rate);
        const delta = guard.getDeltaSinceBaseline();
        assert.equal(delta.liveTexturesDelta, 0);
        assert.equal(delta.liveBuffersDelta, 0);
        assert.equal(delta.bindGroupsCreated, 0);
        assert.equal(delta.msaaStoreViolations, 0);
        console.log({ width, height, rate, gap: tables.Lab.gap[0], ticks: tables.Clock.tick[0], frames: ms.length * 2, p50ms: quantile(ms, 0.5),
          p95ms: quantile(ms, 0.95), early: quantile(ms.slice(0, 50), 0.5), late: quantile(ms.slice(-50), 0.5), delta });
        if (rate === 16) assert(quantile(ms, 0.95) <= 1000 / 60, "16× missed the 60 Hz throughput budget");
      } finally {
        target.destroy();
      }
    }
    await testLive(device, renderer);
  } finally {
    renderer.dispose();
    program.dispose();
    const stats = guard.getStats();
    console.log("Dawn teardown", stats);
    guard.dispose();
    assert.equal(stats.liveBuffers, 0);
    assert.equal(stats.liveTextures, 0);
    assert.equal(stats.msaaStoreViolations, 0);
  }
}
