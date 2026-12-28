import { createShaderBindGroup, tuneComputeKernel, type TuneCacheHandle } from "@hull-lang/sdk";
import shader, { BINDINGS, TUNE_SPACES } from "../sim/swarm.hull?compute";
import type { HullProgram } from "../sim/step.hull?wasm";
import { compileKernels, createArena, createBatches } from "./kernels";
import { createPack } from "./pack";

// Use an identical population on every boot so the persistent SDK cache is
// shared across levels. Restore search memory before any async work begins.
function calibration(program: HullProgram, width: number) {
  const memory = new Uint8Array(program.memory.buffer);
  const saved = memory.slice();
  const pack = createPack(width);
  try {
    program.actions.reset_game(42, 1 / 60);
    program.actions.set_canyon(26, 0, 1.8);
    program.actions.set_rules(1);
    program.actions.begin_search();
    pack.prepare(program);
    // Repeated dispatches share scratch. Resolve real midspan contacts at
    // a frozen clock so later probes never benchmark an idle finish line.
    pack.site[6] = 13;
    pack.site[7] = 0;
    return pack;
  } finally {
    memory.set(saved);
  }
}

// SDK probes repeat a dispatch against the supplied buffers. Each variant
// starts with fresh joints, contact impulses and active, unscored rovers.
export async function tuneSwarm(device: GPUDevice, layout: GPUPipelineLayout,
    program: HullProgram, width: number, cache?: TuneCacheHandle) {
  const pack = calibration(program, width);
  const arena = createArena(device);
  try {
    const defaults = await compileKernels(device, layout);
    const { _tbl_Site, _tbl_Plans } = arena.resources;
    pack.upload(device.queue, _tbl_Site, _tbl_Plans);
    const seed = createBatches(device, arena, pack, defaults);
    const bind = (pipeline: GPUComputePipeline) => {
      const encoder = device.createCommandEncoder();
      seed(encoder, true, 1);
      device.queue.submit([encoder.finish()]);
      return createShaderBindGroup(device, pipeline, BINDINGS, 0, arena.resources);
    };
    function tune(name: keyof typeof TUNE_SPACES, count: number) {
      return tuneComputeKernel(device, shader, TUNE_SPACES[name], bind, count, {
        cache, hullVersion: "0.14.0", pipelineLayout: layout, minSampleMs: 2, seedCount: 11, budgetMs: 2000,
      });
    }
    const build = await tune("assemble", Math.max(pack.joints, pack.members, width));
    const test = await tune("test_bridges", width);
    const pull = await tune("pull_links", pack.members);
    const move = await tune("move_joints", pack.joints);
    return { build, test, pull, move };
  } finally {
    arena.dispose();
  }
}
