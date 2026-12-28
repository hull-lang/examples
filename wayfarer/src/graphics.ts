/// <reference types="vite/client" />
import {
  classifyMemoryTier,
  createMipPyramid,
  createMsaaTarget,
  createRenderBindGroup,
  type GpuContext,
  type GpuPassTimerHandle,
} from "@hull-lang/sdk";
import { ENTRY_POINTS as A } from "./shaders/atmosphere.wgsl";
import { ENTRY_POINTS as M } from "./shaders/materials.wgsl";
import { ENTRY_POINTS as O } from "./shaders/ocean_fft.wgsl";
import { ENTRY_BINDINGS as POST, ENTRY_POINTS as P } from "./shaders/post.wgsl";
import { ENTRY_BINDINGS as SCENE, ENTRY_POINTS as S } from "./shaders/scene.wgsl";
import { ENTRY_POINTS as W } from "./shaders/weather.wgsl";

export type WayfarerContext = Pick<GpuContext, "device" | "hdrFormat" | "outputFormat" | "guard" | "resize"> & {
  samples?: 1 | 4;
  fetchScene?: typeof fetch;
  eagerPipelines?: boolean;
};
// The SDK exposes its iOS / Android detection through the tier classifier.
export function detectIsMobile() {
  return classifyMemoryTier() === "mobile";
}

const DEPTH = "depth32float";

// Match cloud_mode in sky_clouds.wgsl. Each mode owns both passes.
export const CLOUD = { mixed: 0, giant: 1, dry: 2, rain: 3 } as const;

export const PASSES = [
  "ocean_fft", "particles", "shadows", "scene", "bright", "blur1", "blur2", "blur3", "halo", "film",
  "terrain", "cull", "chart", "spectrum", "march", "reconstruction", "reflection",
  "materials", "optics", "sky_view", "aerial", "water_sky", "horizons", "temporal",
] as const;

const add: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one" },
  alpha: { srcFactor: "zero", dstFactor: "one" },
};
const over: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
  alpha: { srcFactor: "zero", dstFactor: "one" },
};

export async function pipelines(
  { device, hdrFormat, outputFormat, eagerPipelines }: WayfarerContext,
  { scene, weather, post, ocean, atmosphere, materials }: {
    atmosphere: GPUShaderModule;
    materials: GPUShaderModule;
    scene: GPUShaderModule;
    weather: GPUShaderModule;
    post: GPUShaderModule;
    ocean: GPUShaderModule;
  },
  samples: 1 | 4,
  initialCloud: number,
  signal?: AbortSignal,
  onProgress?: (done: number, total: number) => void,
) {
  const render = (
    vs: string,
    fs: string,
    topology: GPUPrimitiveTopology,
    blend?: GPUBlendState,
    depthCompare: GPUCompareFunction = "greater",
    cullMode: GPUCullMode = "none",
    depthWrite?: boolean,
    constants?: Record<string, number>,
  ) => device.createRenderPipelineAsync({
    label: fs,
    layout: "auto",
    vertex: { module: scene, entryPoint: vs },
    fragment: { module: scene, entryPoint: fs, constants, targets: [{
      format: hdrFormat, blend, writeMask: fs === S.fs_sea_depth ? 0 : GPUColorWrite.ALL,
    }] },
    primitive: { topology, cullMode },
    depthStencil: {
      format: DEPTH,
      depthCompare,
      depthWriteEnabled: depthWrite ?? (fs === S.fs_ring || (!blend && depthCompare === "greater")),
    },
    multisample: { count: samples },
  });

  const screen = (fs: string, format: GPUTextureFormat, module = post, vs: string = P.vs_post, constants?: Record<string, number>) =>
    device.createRenderPipelineAsync({
      label: fs,
      layout: "auto",
      vertex: { module, entryPoint: vs },
      fragment: { module, entryPoint: fs, constants, targets: [{ format }] },
    });

  const kernel = (entryPoint: string, module = weather) => device.createComputePipelineAsync({
    label: entryPoint, layout: "auto", compute: { module, entryPoint },
  });

  const ground = (ground_lod: 0 | 1) =>
    render(S.vs_ground, S.fs_ground, "triangle-list", undefined, "greater", "none", true, { ground_lod });
  const marchEntry = samples === 1 ? S.fs_cloud_march_single : S.fs_cloud_march;
  const cloudEntry = samples === 1 ? S.fs_cloud_single : S.fs_cloud;
  const historyEntry = samples === 1 ? S.fs_accumulate_single : S.fs_accumulate;
  const volumeOne = (entryPoint: string, cloud_mode: number) => device.createRenderPipelineAsync({
    label: entryPoint, layout: "auto",
    vertex: { module: scene, entryPoint: S.vs_screen },
    fragment: { module: scene, entryPoint, constants: { cloud_mode }, targets: [{ format: "rgba16float" }, { format: "rg16float" }] },
  });
  const cloudOne = (cloud_mode: number) =>
    render(S.vs_screen, cloudEntry, "triangle-list", samples === 1 ? over : undefined, "always", "none", false, { cloud_mode });

  const runBatched = async <T extends readonly (() => Promise<unknown>)[]>(
    thunks: T,
    abort?: AbortSignal,
    progress?: (done: number, total: number) => void,
  ): Promise<{ [K in keyof T]: Awaited<ReturnType<T[K]>> }> => {
    const n = thunks.length;
    if (!detectIsMobile() || n <= 8) {
      const res = await Promise.all(thunks.map((fn) => fn()));
      abort?.throwIfAborted();
      progress?.(n, n);
      return res as { [K in keyof T]: Awaited<ReturnType<T[K]>> };
    }
    const groups = Math.max(1, Math.ceil(n / 8));
    const base = Math.floor(n / groups);
    const extra = n % groups;
    const out: unknown[] = new Array(n);
    let offset = 0;
    for (let g = 0; g < groups; g++) {
      const size = base + (g < extra ? 1 : 0);
      const slice = await Promise.all(thunks.slice(offset, offset + size).map((fn) => fn()));
      abort?.throwIfAborted();
      for (let i = 0; i < size; i++) out[offset + i] = slice[i];
      offset += size;
      progress?.(offset, n);
    }
    return out as { [K in keyof T]: Awaited<ReturnType<T[K]>> };
  };

  const pause = (ms: number, abort?: AbortSignal) => new Promise<void>((resolve, reject) => {
    if (abort?.aborted) { reject(abort.reason); return; }
    const id = setTimeout(() => { abort?.removeEventListener("abort", onAbort); resolve(); }, ms);
    const onAbort = () => { clearTimeout(id); reject(abort?.reason); };
    abort?.addEventListener("abort", onAbort, { once: true });
  });

  const runPaced = async <T extends readonly (() => Promise<unknown>)[]>(
    thunks: T,
    abort?: AbortSignal,
  ): Promise<{ [K in keyof T]: Awaited<ReturnType<T[K]>> }> => {
    if (eagerPipelines) return runBatched(thunks, abort);
    // Let the first live frames settle at 120 Hz before warming deferred pipelines
    // in tiny 2-pipeline slices so Chrome's GPU process never stalls on refresh.
    await pause(400, abort);
    const out: unknown[] = new Array(thunks.length);
    for (let i = 0; i < thunks.length; i += 2) {
      abort?.throwIfAborted();
      const end = Math.min(thunks.length, i + 2);
      const slice = await Promise.all(thunks.slice(i, end).map((fn) => fn()));
      for (let j = 0; j < slice.length; j++) out[i + j] = slice[j];
      if (end < thunks.length) await pause(45, abort);
    }
    return out as { [K in keyof T]: Awaited<ReturnType<T[K]>> };
  };
  // chunked to 6–7 pipelines per batch on mobile to avoid Metal driver OOM).
  const [
    surface, orbit, transmittance, multiple, skyView, aerial, materialsBake, materialsFilter,
    seaDepth, sea0, mirror, mirrorSky, waterSky,
    body, photosphere, corona, sky, star, cloudShell,
    march0, temporal0, cloud0,
    shadow, mirrorMip, bright, blur, halo, final,
    cells, filterCells, terrain, cull, horizons,
    fftSeed, fftEvolve, fftHoriz, fftVert, fftSurface, fftLight, wisps,
  ] = await runBatched([
    () => ground(0), () => render(S.vs_ground, S.fs_orbit_ground, "triangle-list"),
    () => kernel(A.bake_transmittance, atmosphere), () => kernel(A.bake_multiple, atmosphere),
    () => kernel(A.sky_view, atmosphere), () => kernel(A.aerial_volume, atmosphere),
    () => kernel(M.bake_materials, materials), () => kernel(M.filter_materials, materials),
    () => render(S.vs_sea_depth, S.fs_sea_depth, "triangle-list"),
    () => render(S.vs_sea, S.fs_sea, "triangle-list", over, "equal", "none", false, { sea_material: 0 }),
    () => device.createRenderPipelineAsync({
      label: S.fs_reflect,
      layout: "auto",
      vertex: { module: scene, entryPoint: S.vs_reflect },
      fragment: { module: scene, entryPoint: S.fs_reflect, targets: [{ format: "rgba16float" }] },
      depthStencil: { format: DEPTH, depthCompare: "greater", depthWriteEnabled: true },
    }),
    () => device.createRenderPipelineAsync({
      label: S.fs_mirror_sky,
      layout: "auto",
      vertex: { module: scene, entryPoint: S.vs_screen },
      fragment: { module: scene, entryPoint: S.fs_mirror_sky, targets: [{ format: "rgba16float" }] },
      depthStencil: { format: DEPTH, depthCompare: "greater-equal", depthWriteEnabled: false },
    }),
    () => screen(S.fs_water_sky, "rgba16float", scene, S.vs_screen),
    () => render(S.vs_body, S.fs_body, "triangle-list", undefined, "greater", "back"),
    () => render(S.vs_star_body, S.fs_star_body, "triangle-list", undefined, "greater", "back"),
    () => render(S.vs_corona, S.fs_corona, "triangle-list", add, "greater-equal", "back"),
    () => render(S.vs_screen, S.fs_sky, "triangle-list", undefined, "greater-equal"),
    () => render(S.vs_star, S.fs_flare, "triangle-strip", add),
    () => render(S.vs_screen, S.fs_cloud_shell, "triangle-list", over),
    () => volumeOne(marchEntry, initialCloud), () => volumeOne(historyEntry, initialCloud), () => cloudOne(initialCloud),
    () => device.createRenderPipelineAsync({
      label: S.vs_shadow,
      layout: "auto",
      vertex: { module: scene, entryPoint: S.vs_shadow },
      depthStencil: {
        format: DEPTH, depthCompare: "less", depthWriteEnabled: true, depthBias: 2, depthBiasSlopeScale: 1.15,
      },
    }),
    () => screen(P.fs_mirror_mip, "rgba16float"),
    () => screen(P.fs_bright, hdrFormat),
    () => screen(P.fs_blur, hdrFormat),
    () => screen(P.fs_halo, hdrFormat),
    () => screen(P.fs_final, outputFormat, post, P.vs_post, { edge_aa: Number(samples === 1) }),
    () => kernel(W.bake_cells),
    () => kernel(W.filter_cells),
    () => kernel(S.build_patches, scene),
    () => kernel(S.cull_tiles, scene),
    () => kernel(S.cast_horizons, scene),
    () => kernel(O.fft_seed, ocean),
    () => kernel(O.fft_evolve, ocean),
    () => kernel(O.fft_horiz, ocean),
    () => kernel(O.fft_vert, ocean),
    () => kernel(O.fft_surface, ocean),
    () => kernel(O.fft_light, ocean),
    () => kernel(M.bake_wisps, materials),
  ] as const, signal, onProgress);

  const march: (GPURenderPipeline | undefined)[] = [undefined, undefined, undefined, undefined];
  const temporal: (GPURenderPipeline | undefined)[] = [undefined, undefined, undefined, undefined];
  const cloud: (GPURenderPipeline | undefined)[] = [undefined, undefined, undefined, undefined];
  march[initialCloud] = march0;
  temporal[initialCloud] = temporal0;
  cloud[initialCloud] = cloud0;
  const sea: (GPURenderPipeline | undefined)[] = [sea0, undefined, undefined];
  const window: (GPURenderPipeline | undefined)[] = [undefined, undefined];

  const state = {
    samples, initialCloud, marchEntry, cloudEntry, historyEntry,
    surface, orbit, transmittance, multiple, skyView, aerial, materialsBake,
    seaDepth, sea, window, mirror, mirrorSky, waterSky,
    body, photosphere, corona, sky, star, cloudShell, march, temporal, cloud,
    shadow, materialsFilter, mirrorMip, bright, blur, halo, final, cells, filterCells, terrain, cull, horizons,
    fftSeed, fftEvolve, fftHoriz, fftVert, fftSurface, fftLight, wisps,
    transition: undefined as GPURenderPipeline | undefined,
    elevation: undefined as GPURenderPipeline | undefined,
    prominence: undefined as GPURenderPipeline | undefined,
    stream: undefined as GPURenderPipeline | undefined,
    disk: undefined as GPURenderPipeline | undefined,
    jet: undefined as GPURenderPipeline | undefined,
    ring: undefined as GPURenderPipeline | undefined,
    mist: undefined as GPURenderPipeline | undefined,
    slip: undefined as GPURenderPipeline | undefined,
    particle: undefined as GPURenderPipeline | undefined,
    mapStar: undefined as GPURenderPipeline | undefined,
    mapLink: undefined as GPURenderPipeline | undefined,
    shafts: undefined as GPUComputePipeline | undefined,
    compileDeferred: async (abort?: AbortSignal) => {
      const otherClouds = Object.values(CLOUD).filter((m) => m !== initialCloud);
      const [m0, m1, m2] = otherClouds;
      const [
        transition, elevation, sea1, lava, win0, win1, shafts,
        prominence, stream, disk, jet, ring, mist, slip, particle, mapStar, mapLink,
        marchA, marchB, marchC, tempA, tempB, tempC, cloudA, cloudB, cloudC,
      ] = await runPaced([
        () => ground(1),
        () => device.createRenderPipelineAsync({
          label: S.fs_elevation, layout: "auto",
          vertex: { module: scene, entryPoint: S.vs_ground },
          fragment: { module: scene, entryPoint: S.fs_elevation, targets: [{ format: "rgba16float" }] },
          depthStencil: { format: DEPTH, depthCompare: "greater", depthWriteEnabled: true },
        }),
        () => render(S.vs_sea, S.fs_sea, "triangle-list", over, "equal", "none", false, { sea_material: 1 }),
        () => render(S.vs_sea, S.fs_lava, "triangle-list", over, "equal", "none", false),
        () => render(S.vs_sea, S.fs_window, "triangle-list", over, "greater-equal", "none", false),
        () => render(S.vs_sea, S.fs_window, "triangle-list"),
        () => kernel(S.trace_shafts, scene),
        () => render(S.vs_prominence, S.fs_prominence, "triangle-list", add, "greater-equal"),
        () => render(S.vs_stream, S.fs_stream, "triangle-strip", add, "greater-equal"),
        () => render(S.vs_disk, S.fs_disk, "triangle-strip", add, "greater-equal"),
        () => render(S.vs_star_jet, S.fs_star_jet, "triangle-strip", add, "greater-equal"),
        () => render(S.vs_ring, S.fs_ring, "triangle-strip", over),
        () => render(S.vs_screen, S.fs_ring_mist, "triangle-list", over),
        () => render(S.vs_screen, S.fs_slip, "triangle-list", over, "always"),
        () => render(S.vs_particle, S.fs_flare, "triangle-strip", add),
        () => render(S.vs_map_star, S.fs_map_star, "triangle-strip", add, "always", "none", false),
        () => render(S.vs_map_link, S.fs_map_link, "triangle-strip", add, "always", "none", false),
        () => volumeOne(marchEntry, m0 ?? 0), () => volumeOne(marchEntry, m1 ?? 1), () => volumeOne(marchEntry, m2 ?? 2),
        () => volumeOne(historyEntry, m0 ?? 0), () => volumeOne(historyEntry, m1 ?? 1), () => volumeOne(historyEntry, m2 ?? 2),
        () => cloudOne(m0 ?? 0), () => cloudOne(m1 ?? 1), () => cloudOne(m2 ?? 2),
      ] as const, abort);
      const moreMarch = [marchA, marchB, marchC];
      const moreTemporal = [tempA, tempB, tempC];
      const moreCloud = [cloudA, cloudB, cloudC];
      state.transition = transition;
      state.elevation = elevation;
      sea[1] = sea1;
      sea[2] = lava;
      window[0] = win0;
      window[1] = win1;
      state.shafts = shafts;
      state.prominence = prominence;
      state.stream = stream;
      state.disk = disk;
      state.jet = jet;
      state.ring = ring;
      state.mist = mist;
      state.slip = slip;
      state.particle = particle;
      state.mapStar = mapStar;
      state.mapLink = mapLink;
      otherClouds.forEach((m, idx) => {
        march[m] = moreMarch[idx];
        temporal[m] = moreTemporal[idx];
        cloud[m] = moreCloud[idx];
      });
    },
  };
  return state;
}

type Pipes = Awaited<ReturnType<typeof pipelines>>;

// Wrapped grid for closed shells and plasma tubes.
export function grid(device: GPUDevice, label: string, cols: number, rows: number) {
  const count = cols * rows * 6;
  const buffer = device.createBuffer({ label, size: count * 4, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
  const indices = new Uint32Array(buffer.getMappedRange());
  let k = 0;
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const a = y * cols + x;
      const b = y * cols + ((x + 1) % cols);
      indices[k++] = a;
      indices[k++] = b;
      indices[k++] = a + cols;
      indices[k++] = a + cols;
      indices[k++] = b;
      indices[k++] = b + cols;
    }
  }
  buffer.unmap();
  return { buffer, count, cols, rows };
}

// Even cells split along a-d. Each parent diagonal then coincides exactly
// with two child diagonals. Terrain and water share these skirt-free indices.
export function patchGrid(device: GPUDevice, label: string, cells: number) {
  const cols = cells + 1;
  const count = cells * cells * 6;
  const buffer = device.createBuffer({ label, size: count * 4, usage: GPUBufferUsage.INDEX, mappedAtCreation: true });
  const indices = new Uint32Array(buffer.getMappedRange());
  let k = 0;
  for (let y = 0; y < cells; y++) {
    for (let x = 0; x < cells; x++) {
      const a = y * cols + x;
      const b = a + 1;
      const c = a + cols;
      const d = c + 1;
      if (((x + y) & 1) === 1) {
        indices[k++] = a;
        indices[k++] = b;
        indices[k++] = c;
        indices[k++] = c;
        indices[k++] = b;
        indices[k++] = d;
      } else {
        indices[k++] = a;
        indices[k++] = b;
        indices[k++] = d;
        indices[k++] = a;
        indices[k++] = d;
        indices[k++] = c;
      }
    }
  }
  buffer.unmap();
  return { buffer, count, cols };
}

export function renderTargets(
  { device, hdrFormat: format }: WayfarerContext,
  width: number,
  height: number,
  { p, cam, worlds, map_state, linear_smp, marchBindings }: {
    p: Pipes; cam: GPUBuffer; worlds: GPUBuffer; map_state: GPUBuffer; linear_smp: GPUSampler;
    marchBindings: {
      system_state: GPUBuffer; wrap_smp: GPUSampler; cells: GPUTextureView;
      transmittance: GPUTextureView; multiple: GPUTextureView; sky_lut: GPUTextureView; aerial_lut: GPUTextureView;
    };
  },
) {
  const resources: { destroy(): void }[] = [];
  const destroy = () => resources.forEach((r) => r.destroy());
  try {
    // The pipelines own the sample count through every resize. A single
    // sample writes straight into the texture consumed by the bloom chain.
    const { samples } = p;
    const color = samples === 4
      ? createMsaaTarget(device, { width, height, format, samples, label: "cockpit" })
      : device.createTexture({
          label: "cockpit", size: [width, height], format, sampleCount: samples,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
    resources.push(color);
    const resolved = "resolveView" in color ? color.resolveView : color.createView();
    // At 4x the atmospheric pass reads the individual colour and depth
    // samples together. It writes the result to the normal MSAA target
    // so additive particles still depth-test against every sample.
    let scene_color = resolved;
    if (samples === 4) {
      const opaque = device.createTexture({
        label: "opaque radiance", size: [width, height], format, sampleCount: samples,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      resources.push(opaque);
      scene_color = opaque.createView();
      // A clear sky can leave this attachment untouched for many frames
      // after resize. Back it now so the first cloud bank has no allocation stall.
      const init = device.createCommandEncoder({ label: "initialize opaque radiance" });
      init.beginRenderPass({ colorAttachments: [{ view: scene_color, loadOp: "clear", storeOp: "store" }] }).end();
      device.queue.submit([init.finish()]);
    }
    const depth = device.createTexture({
      label: "reversed depth", size: [width, height], format: DEPTH,
      sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    resources.push(depth);
    const bloom = createMipPyramid(device, {
      label: "bloom", width: Math.max(16, width >> 2), height: Math.max(16, height >> 2), levels: 4, format,
    });
    resources.push(bloom);
    // Radiance varies slowly. Depth and the final visibility test stay at
    // native resolution, including every covered sample along silhouettes.
    const scale = Math.min(0.5, 864 / width, 558 / height);
    const cols = Math.ceil(width * scale / 2), rows = Math.ceil(height * scale / 2);
    const history_cam = device.createBuffer({
      label: "cloud camera", size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    resources.push(history_cam);
    const scene_depth = depth.createView();
    const shared = { ...marchBindings, cam, worlds, scene_depth, scene_color, single_depth: scene_depth, linear_smp, history_cam };
    function field(label: string, factor: number) {
      function volume(format: GPUTextureFormat) {
        const texture = device.createTexture({
          label, size: [cols * factor, rows * factor], format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        resources.push(texture);
        return texture.createView();
      }
      const clouds = volume("rgba16float"), cloud_limit = volume("rg16float");
      const desc: GPURenderPassDescriptor = {
        label, colorAttachments: [
          { view: clouds, loadOp: "clear", storeOp: "store" },
          { view: cloud_limit, loadOp: "clear", storeOp: "store" },
        ],
      };
      return { clouds, cloud_limit, desc };
    }
    const fresh = field("sparse columns", 1);
    const bindCloud = (pipeline: GPURenderPipeline | undefined, entry: typeof S[keyof typeof S], bg: typeof shared & Record<string, unknown>) =>
      pipeline ? { pipeline, bind: createRenderBindGroup(device, pipeline, SCENE.vs_screen, SCENE[entry], 0, bg) } : undefined;
    const march = p.march.map((pipeline) => bindCloud(pipeline, p.marchEntry, shared));
    const left = field("cloud history A", 2), right = field("cloud history B", 2);
    function history(current: typeof left, previous: typeof left) {
      const bindings = { ...shared, clouds: current.clouds, cloud_limit: current.cloud_limit };
      const inputs = { ...shared, clouds: previous.clouds, cloud_limit: previous.cloud_limit,
        fresh_light: fresh.clouds, fresh_depth: fresh.cloud_limit };
      const temporal = p.temporal.map((pipeline) => bindCloud(pipeline, p.historyEntry, inputs));
      const composite = p.cloud.map((pipeline) => bindCloud(pipeline, p.cloudEntry, bindings));
      return { bindings, inputs, temporal, composite, desc: current.desc };
    }
    const pair = [history(left, right), history(right, left)] as const;
    function syncClouds() {
      for (let m = 0; m < p.march.length; m++) {
        if (!march[m] && p.march[m]) march[m] = bindCloud(p.march[m], p.marchEntry, shared);
        for (const h of pair) {
          if (!h.temporal[m] && p.temporal[m]) h.temporal[m] = bindCloud(p.temporal[m], p.historyEntry, h.inputs);
          if (!h.composite[m] && p.cloud[m]) h.composite[m] = bindCloud(p.cloud[m], p.cloudEntry, h.bindings);
        }
      }
    }
    const volume = { pair, index: 0, phase: 0, time: -Infinity, camera: new Float32Array(20),
      eye: new Float64Array(3), rows, cols, history_cam, fresh: fresh.desc };
    const clearValue = { r: 0, g: 0, b: 0, a: 1 };
    const finishColor = (loadOp: GPULoadOp): GPURenderPassColorAttachment =>
      "colorAttachment" in color ? color.colorAttachment(clearValue, loadOp)
        : { view: resolved, loadOp, storeOp: "store", clearValue };
    const scene: GPURenderPassDescriptor = {
      label: "scene",
      colorAttachments: [finishColor("clear")],
      depthStencilAttachment: {
        view: scene_depth, depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "discard",
      },
    };
    const opaque: GPURenderPassDescriptor = {
      label: "opaque scene",
      colorAttachments: [{ view: scene_color, loadOp: "clear", storeOp: "store", clearValue }],
      depthStencilAttachment: {
        view: scene_depth, depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store",
      },
    };
    const resume: GPURenderPassDescriptor = {
      label: "atmosphere",
      colorAttachments: [finishColor(samples === 1 ? "load" : "clear")],
      depthStencilAttachment: { view: scene_depth, depthReadOnly: true },
    };
    const output: GPURenderPassColorAttachment = { view: resolved, loadOp: "clear", storeOp: "store" };
    let src = resolved;
    const post = bloom.views.map((view, i) => {
      const pipeline = i ? p.blur : p.bright;
      const group = createRenderBindGroup(device, pipeline, POST.vs_post, i ? POST.fs_blur : POST.fs_bright, 0, {
        src, linear_smp,
      });
      src = view;
      const desc: GPURenderPassDescriptor = {
        label: pipeline.label, colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }],
      };
      return { desc, group, pipeline };
    });
    const glow = device.createTexture({
      label: "filtered halo", size: [Math.max(16, width >> 2), Math.max(16, height >> 2)], format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    resources.push(glow);
    const glow_map = glow.createView();
    post.push({
      desc: { label: "halo", colorAttachments: [{ view: glow_map, loadOp: "clear", storeOp: "store" }] },
      pipeline: p.halo,
      group: createRenderBindGroup(device, p.halo, POST.vs_post, POST.fs_halo, 0, { linear_smp, bloom: bloom.fullView }),
    });
    post.push({
      desc: { label: "final", colorAttachments: [output] },
      pipeline: p.final,
      group: createRenderBindGroup(device, p.final, POST.vs_post, POST.fs_final, 0, {
        src: resolved, linear_smp, glow_map, bloom: bloom.fullView, cam, map_state,
        worlds, cells: marchBindings.cells, wrap_smp: marchBindings.wrap_smp,
      }),
    });
    function profile(timer: GpuPassTimerHandle) {
      fresh.desc.timestampWrites = timer.passWrites(PASSES.indexOf("march"));
      resume.timestampWrites = timer.passWrites(PASSES.indexOf("reconstruction"));
      opaque.timestampWrites = timer.passWrites(PASSES.indexOf("scene"));
      scene.timestampWrites = timer.passWrites(PASSES.indexOf("scene"));
      post.forEach(({ desc }, i) => { desc.timestampWrites = timer.passWrites(PASSES.indexOf("bright") + i); });
    }
    return { scene, opaque, volume, march, resume, output, post, profile, syncClouds, destroy,
      get bindings() { return (volume.index ? pair[1] : pair[0]).bindings; },
    };
  } catch (error) {
    destroy();
    throw error;
  }
}
