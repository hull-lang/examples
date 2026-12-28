import {
  createShaderBindGroup,
  createTableBuffers,
  selectComputeBackend,
  tuneComputeKernel,
  tuneWasmProgram,
  type TableBuffersHandle,
} from "@hull-lang/sdk";
import computeCode, { ENTRY_BINDINGS, ENTRY_POINTS, TUNE_SPACES } from "./sim/main.hull?compute";
import { HULL_LAYOUT, HULL_TUNE_SPACES, type HullProgram } from "./sim/main.hull?wasm";

export const PARTICLES = HULL_LAYOUT.tables.Particles.capacity;
export const STARS = HULL_LAYOUT.tables.Stars.capacity;
export const HULL_VERSION = "0.12.1";

type Tables = TableBuffersHandle<
  "System" | "Bodies" | "Flight" | "Particles" | "Stars" | "Patches" | "ChartNodes" | "MapState"
>;

export async function configureCompute(
  device: GPUDevice,
  module: GPUShaderModule,
  prog: HullProgram,
  tables: Tables,
  signal?: AbortSignal,
) {
  const { Flight, Bodies, System, Stars, Particles } = tables.buffers;
  const abort = () => signal?.aborted === true;
  const cpu = await tuneWasmProgram(
    prog,
    HULL_TUNE_SPACES,
    () => prog.actions.orbit_step(1 / 120),
    { layout: HULL_LAYOUT, hullVersion: HULL_VERSION, useBuiltinPriors: true, shouldAbort: abort },
  );
  signal?.throwIfAborted();

  const samples = 16;
  let chart: { pipeline: GPUComputePipeline; group: GPUBindGroup } | undefined;
  tables.uploadTable(prog, "System");
  tables.uploadTable(prog, "Stars");
  const route = await selectComputeBackend({
    hasWebGpu: true,
    adapterInfo: device.adapterInfo,
    probeWasm() {
      const start = performance.now();
      for (let i = 0; i < samples; i++) prog.actions.chart_stars_dispatch(0, STARS);
      return { stepMs: (performance.now() - start) / samples };
    },
    async probeGpu(stop, compiled) {
      const start = performance.now();
      const pipeline = await device.createComputePipelineAsync({
        layout: "auto",
        compute: { module, entryPoint: ENTRY_POINTS.chart_stars },
      });
      compiled();
      const compileMs = performance.now() - start;
      stop.throwIfAborted();
      signal?.throwIfAborted();
      const group = createShaderBindGroup(device, pipeline, ENTRY_BINDINGS.chart_stars, 0, {
        _tbl_Stars: Stars, _tbl_System: System,
      });
      chart = { pipeline, group };
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      for (let i = 0; i < samples; i++) pass.dispatchWorkgroups(Math.ceil(STARS / 64));
      pass.end();
      const time = performance.now();
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      return { stepMs: (performance.now() - time) / samples, compileMs };
    },
  });
  signal?.throwIfAborted();
  if (route.backend === "wasm" && route.reason === "gpu-failed") {
    console.warn("Star catalogue GPU probe failed", route.gpuError);
  }

  function chartStars(encoder: GPUCommandEncoder, timestampWrites?: GPUComputePassTimestampWrites) {
    if (route.backend === "wasm") {
      prog.actions.chart_stars_dispatch(0, STARS);
      tables.uploadTable(prog, "Stars");
      return;
    }
    if (!chart) throw new Error("Missing GPU star catalogue pipeline");
    const pass = encoder.beginComputePass({ label: "chart sector", timestampWrites });
    pass.setPipeline(chart.pipeline);
    pass.setBindGroup(0, chart.group);
    pass.dispatchWorkgroups(Math.ceil(STARS / 64));
    pass.end();
  }

  const bind = (pipeline: GPUComputePipeline, particles: GPUBuffer, flight: GPUBuffer) =>
    createShaderBindGroup(device, pipeline, ENTRY_BINDINGS.drift, 0, {
      _tbl_Particles: particles, _tbl_Flight: flight, _tbl_Bodies: Bodies,
    });

  const scratch = createTableBuffers(device, HULL_LAYOUT, ["Particles", "Flight"] as const);
  try {
    const camera = prog.tables.Flight;
    const phase = camera.warp_phase[0] ?? 0;
    const warp = camera.warp[0] ?? 0;
    const height = camera.height[0] ?? 0;
    try {
      camera.warp_phase[0] = 167772;
      camera.warp[0] = 0.45;
      camera.height[0] = 191;
      scratch.uploadTable(prog, "Flight");
    } finally {
      camera.warp_phase[0] = phase;
      camera.warp[0] = warp;
      camera.height[0] = height;
    }
    tables.uploadTable(prog, "Bodies");
    const tune = await tuneComputeKernel(
      device,
      computeCode,
      TUNE_SPACES.drift,
      (pipeline) => bind(pipeline, scratch.buffers.Particles, scratch.buffers.Flight),
      PARTICLES,
      { useBuiltinPriors: true, shouldAbort: abort, hullVersion: HULL_VERSION, layoutHash: HULL_LAYOUT.layoutHash },
    );
    signal?.throwIfAborted();
    const pipeline = tune.pipeline;
    return {
      route,
      cpu: cpu.kernels.orbit_step,
      chartStars,
      tune: { ...tune.config, cached: tune.cached, ...tune.stats },
      pipeline,
      group: bind(pipeline, Particles, Flight),
      perGroup: tune.workgroupSize * tune.elementsPerInvocation,
      groups: Math.ceil(PARTICLES / (tune.workgroupSize * tune.elementsPerInvocation)),
    };
  } finally {
    scratch.destroy();
  }
}
