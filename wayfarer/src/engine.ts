import { createArrival } from "./arrival";
import { createFramePasses } from "./frame-passes";
import type { WayfarerContext } from "./graphics";
import { updateScout } from "./navigation";
import { createResources } from "./resources";
import * as sceneShader from "./shaders/scene.wgsl";
import { HULL_LAYOUT, type HullProgram } from "./sim/main.hull?wasm";

export { PATCH_CELLS, TILE_BYTES } from "./resources";

// Vite dev serves the complete module for hot reload. Production keeps
// the shared Hull prelude in JS and hashes the scene body separately.
export async function loadScene(fetchScene: typeof fetch = fetch, signal?: AbortSignal) {
  if (!("bodyUrl" in sceneShader)) return sceneShader.default;
  const url = sceneShader.bodyUrl;
  if (typeof url !== "string") throw new TypeError("Missing scene shader URL");
  const response = await fetchScene(url, { signal });
  if (!response.ok) throw new Error("Scene shader HTTP " + response.status);
  return sceneShader.default + await response.text();
}

export async function createWayfarer(
  ctx: WayfarerContext,
  prog: HullProgram,
  signal?: AbortSignal,
  onProgress?: (progress: number, phase: string) => void,
) {
  const { device } = ctx;
  onProgress?.(0.14, "Loading shaders");
  const scene = await loadScene(ctx.fetchScene, signal);
  const resources = await createResources(ctx, prog, scene, signal, onProgress);
  const { graph, quality, resize, destroy } = resources;
  const { timer } = graph;
  const { kernels, tables, oceanBands, terrain } = graph.pipelines;
  const { Flight: cam, Bodies, System, ChartNodes, MapState } = prog.tables;
  const { advance, arrival } = createArrival(resources, prog);
  let passes: ReturnType<typeof createFramePasses>;

  let previousTime = Infinity;
  let sectorX = System.sx[0];
  let sectorY = System.sy[0];
  let sectorZ = System.sz[0];
  let planet = -1;
  let chartOpen = false;
  let chartX = 0, chartY = 0, chartZ = 0, scoutFlag = 0;
  let mapX = 0, mapY = 0, mapZ = 0;

  function encodeFrame(view: GPUTextureView, dt: number) {
    const encoder = device.createCommandEncoder({ label: "wayfarer" });
    const time = cam.time[0] ?? 0;
    const home = cam.home[0] ?? 0;
    const mapOpen = (MapState.open[0] ?? 0) === 1;
    const sectorChanged = planet < 0 || sectorX !== System.sx[0] || sectorY !== System.sy[0] || sectorZ !== System.sz[0];
    const changed = sectorChanged || planet !== home;
    const local = (cam.orbit_lod[0] ?? 0) < 1;
    const biology = advance(home, changed || previousTime === Infinity, local);
    cam.dt[0] = dt;
    tables.uploadTable(prog, "Flight");
    if (sectorChanged) {
      tables.uploadTable(prog, "System");
      sectorX = System.sx[0];
      sectorY = System.sy[0];
      sectorZ = System.sz[0];
    }
    if (sectorChanged || biology) {
      tables.uploadTable(prog, "Bodies");
    } else if (previousTime !== time) {
      // Ephemeris is the only per-tick writer to planetary/binary positions.
      const pos = Bodies.pos;
      device.queue.writeBuffer(
        tables.buffers.Bodies,
        pos.byteOffset - HULL_LAYOUT.tables.Bodies.baseOffset,
        prog.memory.buffer,
        pos.byteOffset,
        pos.byteLength,
      );
      if ((System.star_count[0] ?? 0) >= 2) {
        const s2 = System.sun2_pos;
        device.queue.writeBuffer(
          tables.buffers.System,
          s2.byteOffset - HULL_LAYOUT.tables.System.baseOffset,
          prog.memory.buffer,
          s2.byteOffset,
          s2.byteLength,
        );
      }
    }
    if (mapOpen || chartOpen !== mapOpen) tables.uploadTable(prog, "MapState");
    if (mapOpen) {
      updateScout(prog);
      const x = MapState.cx[0] ?? 0, y = MapState.cy[0] ?? 0, z = MapState.cz[0] ?? 0;
      const dx = MapState.offset[0] ?? 0, dy = MapState.offset[1] ?? 0, dz = MapState.offset[2] ?? 0;
      const flags = ChartNodes.flags[0] ?? 0;
      if (!chartOpen || sectorChanged || chartX !== x || chartY !== y || chartZ !== z || scoutFlag !== flags) {
        tables.uploadTable(prog, "ChartNodes");
        chartX = x;
        chartY = y;
        chartZ = z;
        scoutFlag = flags;
      } else if (mapX !== dx || mapY !== dy || mapZ !== dz) {
        const alpha = ChartNodes.alpha;
        device.queue.writeBuffer(
          tables.buffers.ChartNodes,
          alpha.byteOffset - HULL_LAYOUT.tables.ChartNodes.baseOffset,
          prog.memory.buffer,
          alpha.byteOffset,
          alpha.byteLength,
        );
      }
      mapX = dx;
      mapY = dy;
      mapZ = dz;
    }
    chartOpen = mapOpen;
    planet = home;
    previousTime = time;
    return passes.encode(encoder, view, sectorChanged, changed, biology === "home");
  }

  function submit(commands: GPUCommandBuffer) {
    device.queue.submit([commands]);
    timer.poll();
  }

  function frame(view: GPUTextureView, dt: number) {
    submit(encodeFrame(view, dt));
  }

  // Dawn defers clearing and backing the large MSAA, atlas and
  // reflection attachments until first use. Run their first render
  // during device setup, before a presentation deadline exists. The
  // scratch target holds one pixel.
  try {
    onProgress?.(0.93, "Synthesizing world");
    resize();
    passes = createFramePasses(resources, prog, arrival);
    const scratch = device.createTexture({
      label: "initialize flight targets", size: [1, 1], format: ctx.outputFormat, usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    try {
      submit(encodeFrame(scratch.createView(), 0));
      await device.queue.onSubmittedWorkDone();
      signal?.throwIfAborted();
      onProgress?.(1, "Ready");
    } finally {
      scratch.destroy();
    }
    // Restart the staged patch list for the first presented frame. The
    // static materials and optical tables from the warm-up remain valid.
    previousTime = Infinity;
    void graph.pipelines.warmDeferred(() => graph.targets.syncClouds());
  } catch (error) {
    destroy();
    throw error;
  }

  return {
    frame, encodeFrame, submit, resize, timer, dispose: destroy, tune: kernels.tune, cpu: kernels.cpu, route: kernels.route,
    waveBands: oceanBands.map(({ texture }) => texture),
    geology: graph.pipelines.geology, shadeMap: graph.pipelines.shade_map,
    get atmosphere() { return graph.targets.bindings; },
    arrival, active: passes.active, terrain, patches: tables.buffers.Patches, particles: tables.buffers.Particles,
    quality,
  };
}
