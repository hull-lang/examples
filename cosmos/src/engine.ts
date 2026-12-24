import {
  createGpuGraph,
  createMipPyramid,
  createMsaaTarget,
  createRenderBindGroup,
  createShaderBindGroup,
  createTableBuffers,
  dispatchChainedCompute,
  tuneComputeKernel,
  type ComputeDispatchSpec,
  type GpuContext,
  type GpuResizeOptions,
  type MipPyramidHandle,
  type TableBuffersHandle,
} from "@hull-lang/sdk";
import computeWgsl, {
  ENTRY_BINDINGS as COMPUTE_BINDINGS,
  ENTRY_POINTS as COMPUTE,
  TUNE_SPACES as COMPUTE_TUNE_SPACES,
} from "./cosmos.hull?compute";
import { HULL_LAYOUT, type HullProgram } from "./cosmos.hull?wasm";
import postWgsl, { ENTRY_BINDINGS as POST_BINDINGS, ENTRY_POINTS as POST } from "./post.wgsl";
import renderWgsl, { ENTRY_BINDINGS as BINDINGS, ENTRY_POINTS as ENTRY } from "./render.wgsl";

export type CosmosContext = Pick<
  GpuContext,
  "device" | "hdrFormat" | "outputFormat" | "guard" | "resize"
>;

export const PARTICLE_COUNT = HULL_LAYOUT.tables.Particles.capacity;
const INIT_WORKGROUPS = Math.ceil(PARTICLE_COUNT / 64);
// Generous one-time budget so 12-variant WGSL compilation + search finishes and caches for 14 days
// instead of timing out as incomplete and re-running on every visit.
const STEP_TUNE_BUDGET_MS = 1200;
const STEP_TUNE_MIN_SAMPLE_MS = 1.5;
const SAMPLES = 4;
const DEPTH: GPUTextureFormat = "depth24plus";
const BODIES = 28;
const NUCLEONS = 12;
const SITES = 6 * 6 * 6 * 8;
const BONDS = 6 * 6 * 6 * 16;
const SHEETS = 6;
const ARC_SEGMENTS = 8 * 192;
const BLOOM_LEVELS = 3;
const PASSES = [
  "particles",
  "scene",
  "bright",
  "blur-x0",
  "blur-y0",
  "half-1",
  "blur-x1",
  "blur-y1",
  "half-2",
  "blur-x2",
  "blur-y2",
  "final",
] as const;

const ADD: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one", operation: "add" },
  alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
};
const OVER: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
};

/** Triangle indices for a latitude-longitude grid. Vertex positions come from `vertex_index`. */
function gridIndices(cols: number, rows: number): Uint16Array<ArrayBuffer> {
  const out = new Uint16Array(cols * rows * 6);
  let k = 0;
  for (let y = 0; y < rows; y++) {
    for (let x = 0; x < cols; x++) {
      const a = y * (cols + 1) + x;
      const b = a + cols + 1;
      out.set([a, a + 1, b, b, a + 1, b + 1], k);
      k += 6;
    }
  }
  return out;
}

function indexBuffer(device: GPUDevice, label: string, data: Uint16Array<ArrayBuffer>): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: data.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

async function createPipelines(
  modules: { readonly compute: GPUShaderModule; readonly render: GPUShaderModule; readonly post: GPUShaderModule },
  ctx: CosmosContext,
) {
  const { device, hdrFormat, outputFormat } = ctx;

  const scene = (
    vs: string,
    fs: string,
    topology: GPUPrimitiveTopology,
    look: { readonly depth: GPUCompareFunction; readonly write: boolean; readonly blend?: GPUBlendState },
  ): Promise<GPURenderPipeline> =>
    device.createRenderPipelineAsync({
      label: vs,
      layout: "auto",
      vertex: { module: modules.render, entryPoint: vs },
      fragment: {
        module: modules.render,
        entryPoint: fs,
        targets: [look.blend ? { format: hdrFormat, blend: look.blend } : { format: hdrFormat }],
      },
      primitive: { topology },
      depthStencil: { format: DEPTH, depthCompare: look.depth, depthWriteEnabled: look.write },
      multisample: { count: SAMPLES },
    });

  const screen = (
    module: GPUShaderModule,
    vs: string,
    fs: string,
    format: GPUTextureFormat,
  ): Promise<GPURenderPipeline> =>
    device.createRenderPipelineAsync({
      label: fs,
      layout: "auto",
      vertex: { module, entryPoint: vs },
      fragment: { module, entryPoint: fs, targets: [{ format }] },
    });

  const kernel = (entryPoint: string): Promise<GPUComputePipeline> =>
    device.createComputePipelineAsync({
      label: entryPoint,
      layout: "auto",
      compute: { module: modules.compute, entryPoint },
    });

  const solid = { depth: "less", write: true } as const;
  const [init, step, bake, sky, body, site, bond, sheet, arc, mote, bright, half, blurX, blurY, final] =
    await Promise.all([
      kernel(COMPUTE.init_particles),
      kernel(COMPUTE.step_particles),
      screen(modules.render, ENTRY.vs_screen, ENTRY.fs_bake, "rgba8unorm"),
      scene(ENTRY.vs_screen, ENTRY.fs_sky, "triangle-list", { depth: "always", write: false }),
      scene(ENTRY.vs_body, ENTRY.fs_solid, "triangle-list", solid),
      scene(ENTRY.vs_site, ENTRY.fs_solid, "triangle-list", solid),
      scene(ENTRY.vs_bond, ENTRY.fs_solid, "triangle-strip", solid),
      scene(ENTRY.vs_sheet, ENTRY.fs_sheet, "triangle-strip", { depth: "less", write: false, blend: OVER }),
      scene(ENTRY.vs_arc, ENTRY.fs_arc, "triangle-strip", { depth: "less", write: false, blend: ADD }),
      scene(ENTRY.vs_mote, ENTRY.fs_mote, "triangle-strip", { depth: "less", write: false, blend: ADD }),
      screen(modules.post, POST.vs_post, POST.fs_bright, hdrFormat),
      screen(modules.post, POST.vs_post, POST.fs_half, hdrFormat),
      screen(modules.post, POST.vs_post, POST.fs_blur_x, hdrFormat),
      screen(modules.post, POST.vs_post, POST.fs_blur_y, hdrFormat),
      screen(modules.post, POST.vs_post, POST.fs_final, outputFormat),
    ]);
  return { init, step, bake, sky, body, site, bond, sheet, arc, mote, bright, half, blurX, blurY, final };
}

function createTargets(ctx: CosmosContext, width: number, height: number) {
  const { device, hdrFormat: format } = ctx;
  const msaa = createMsaaTarget(device, { width, height, format, samples: SAMPLES, label: "scene" });
  const depth = device.createTexture({
    label: "scene-depth",
    size: [width, height],
    format: DEPTH,
    sampleCount: SAMPLES,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const quarter = { width: width >> 2, height: height >> 2, format, levels: BLOOM_LEVELS };
  const bloom = createMipPyramid(device, { ...quarter, label: "bloom" });
  const pong = createMipPyramid(device, { ...quarter, label: "bloom-pong" });
  return {
    msaa,
    depth,
    bloom,
    pong,
    destroy: () => {
      msaa.destroy();
      depth.destroy();
      bloom.destroy();
      pong.destroy();
    },
  };
}

interface ScreenPass {
  readonly desc: GPURenderPassDescriptor;
  readonly pipeline: GPURenderPipeline;
  readonly group: GPUBindGroup;
}

export type StepTuneResult =
  | {
      readonly status: "tuned" | "default";
      readonly workgroupSize: number;
      readonly elementsPerInvocation: number;
      readonly speedup: number;
    }
  | {
      readonly status: "cached" | "incomplete" | "aborted";
      readonly workgroupSize: number;
      readonly elementsPerInvocation: number;
    }
  | {
      readonly status: "failed";
      readonly workgroupSize: number;
      readonly elementsPerInvocation: number;
      readonly error: string;
    };

interface TunedStepPipeline {
  readonly pipeline: GPUComputePipeline;
  readonly info: StepTuneResult;
}

/**
 * Temporarily stages the cosmic-web epoch (48-iteration bridge search at zoom 10.08)
 * in `prog.tables.Director`, uploads it to the scratch `Director` GPU buffer, and
 * restores `prog.tables.Director` synchronously in `finally` so the live `Director`
 * GPU buffer stays untouched.
 */
function uploadCosmicWebTuningDirector(
  prog: HullProgram,
  scratchTables: TableBuffersHandle<"Director" | "Particles">,
): void {
  const director = prog.tables.Director;
  const prevDt = director.dt[0] ?? 0;
  const prevClock = director.clock[0] ?? 0;
  const prevTime = director.time[0] ?? 0;
  const prevZoom = director.zoom[0] ?? 0;
  const prevFinale = director.finale[0] ?? 0;
  const prevScaleD = director.scale_d[0] ?? 0;
  const prevAlphaD = director.alpha_d[0] ?? 0;
  const prevFwdX = director.forward[0] ?? 0;
  const prevFwdY = director.forward[1] ?? 0;
  const prevFwdZ = director.forward[2] ?? 0;

  director.dt[0] = 1 / 60;
  director.clock[0] = 30.4;
  director.time[0] = 30.4;
  director.zoom[0] = 10.08;
  director.finale[0] = 0;
  director.scale_d[0] = 1;
  director.alpha_d[0] = 1;
  director.forward[0] = 0;
  director.forward[1] = 0;
  director.forward[2] = -1;
  try {
    scratchTables.uploadTable(prog, "Director");
  } finally {
    director.dt[0] = prevDt;
    director.clock[0] = prevClock;
    director.time[0] = prevTime;
    director.zoom[0] = prevZoom;
    director.finale[0] = prevFinale;
    director.scale_d[0] = prevScaleD;
    director.alpha_d[0] = prevAlphaD;
    director.forward[0] = prevFwdX;
    director.forward[1] = prevFwdY;
    director.forward[2] = prevFwdZ;
  }
}

async function tuneStepParticles(
  device: GPUDevice,
  prog: HullProgram,
  tables: TableBuffersHandle<"Director" | "Bodies" | "Particles">,
  initPipeline: GPUComputePipeline,
  defaultStepPipeline: GPUComputePipeline,
  signal?: AbortSignal,
): Promise<TunedStepPipeline> {
  const space = COMPUTE_TUNE_SPACES.step_particles;
  const defaultWorkgroup = space.defaultWorkgroup;
  const defaultElements = space.defaultItems * space.defaultVec;
  if (signal?.aborted) {
    return {
      pipeline: defaultStepPipeline,
      info: { status: "aborted", workgroupSize: defaultWorkgroup, elementsPerInvocation: defaultElements },
    };
  }

  let scratch: TableBuffersHandle<"Director" | "Particles"> | undefined;
  const ensureScratch = (): TableBuffersHandle<"Director" | "Particles"> => {
    if (scratch) return scratch;
    tables.uploadTable(prog, "Bodies");
    const next = createTableBuffers(device, HULL_LAYOUT, ["Director", "Particles"] as const);
    scratch = next;
    uploadCosmicWebTuningDirector(prog, next);
    const initScratchGroup = createShaderBindGroup(device, initPipeline, COMPUTE_BINDINGS.init_particles, 0, {
      _tbl_Particles: next.buffers.Particles,
    });
    const encoder = device.createCommandEncoder({ label: "cosmos-tune-init" });
    dispatchChainedCompute(encoder, [
      { label: "tune-init", pipeline: initPipeline, bindGroups: [initScratchGroup], workgroups: [INIT_WORKGROUPS] },
    ]);
    device.queue.submit([encoder.finish()]);
    return next;
  };

  try {
    const tuned = await tuneComputeKernel(
      device,
      computeWgsl,
      space,
      (pipeline) => {
        const buffers = ensureScratch().buffers;
        return createShaderBindGroup(device, pipeline, COMPUTE_BINDINGS.step_particles, 0, {
          _tbl_Particles: buffers.Particles,
          _tbl_Bodies: tables.buffers.Bodies,
          _tbl_Director: buffers.Director,
        });
      },
      PARTICLE_COUNT,
      {
        budgetMs: STEP_TUNE_BUDGET_MS,
        minSampleMs: STEP_TUNE_MIN_SAMPLE_MS,
        shouldAbort: () => signal?.aborted === true,
      },
    );
    if (signal?.aborted || tuned.stats.aborted) {
      return {
        pipeline: defaultStepPipeline,
        info: { status: "aborted", workgroupSize: defaultWorkgroup, elementsPerInvocation: defaultElements },
      };
    }
    if (tuned.cached) {
      return {
        pipeline: tuned.pipeline,
        info: {
          status: "cached",
          workgroupSize: tuned.workgroupSize,
          elementsPerInvocation: tuned.elementsPerInvocation,
        },
      };
    }
    if (!tuned.stats.completed) {
      return {
        pipeline: defaultStepPipeline,
        info: { status: "incomplete", workgroupSize: defaultWorkgroup, elementsPerInvocation: defaultElements },
      };
    }
    const status =
      tuned.workgroupSize !== defaultWorkgroup || tuned.elementsPerInvocation !== defaultElements
        ? "tuned"
        : "default";
    return {
      pipeline: tuned.pipeline,
      info: {
        status,
        workgroupSize: tuned.workgroupSize,
        elementsPerInvocation: tuned.elementsPerInvocation,
        speedup: tuned.stats.speedup,
      },
    };
  } catch (err) {
    const error = err instanceof Error ? err.message : String(err);
    console.warn("[cosmos] GPU step_particles autotune failed; using default pipeline:", err);
    return {
      pipeline: defaultStepPipeline,
      info: { status: "failed", workgroupSize: defaultWorkgroup, elementsPerInvocation: defaultElements, error },
    };
  } finally {
    if (scratch) {
      try {
        await device.queue.onSubmittedWorkDone();
      } catch {
        // Device may be lost; still release scratch buffers.
      }
      scratch.destroy();
    }
  }
}

/**
 * Owns every GPU resource of the show. The caller steps `prog`, then calls
 * `frame(view, dt)`. All bind groups and pass descriptors are built at init or
 * resize, so a frame creates no GPU objects except its command encoder.
 */
export async function createCosmos(
  ctx: CosmosContext,
  prog: HullProgram,
  opts: { readonly signal?: AbortSignal; readonly profile?: boolean } = {},
) {
  const { device } = ctx;

  const graph = await createGpuGraph(ctx, {
    shaders: { compute: computeWgsl, render: renderWgsl, post: postWgsl },
    passes: opts.profile ? PASSES : [],
    ...(opts.signal ? { signal: opts.signal } : {}),
    createPipelines: async (modules, graphCtx: CosmosContext) => {
      const basePipes = await createPipelines(modules, graphCtx);
      const tables = createTableBuffers(device, HULL_LAYOUT, ["Director", "Bodies", "Particles"] as const);
      let sphere: GPUBuffer | undefined;
      let ball: GPUBuffer | undefined;
      let look: GPUBuffer | undefined;
      let planet: MipPyramidHandle | undefined;
      const destroyOwned = (): void => {
        planet?.destroy();
        look?.destroy();
        ball?.destroy();
        sphere?.destroy();
        tables.destroy();
      };
      try {
        const { Director, Bodies, Particles } = tables.buffers;
        const stepTuned = await tuneStepParticles(
          device,
          prog,
          tables,
          basePipes.init,
          basePipes.step,
          opts.signal,
        );
        opts.signal?.throwIfAborted();
        const pipes = { ...basePipes, step: stepTuned.pipeline };
        const stepWorkgroups = Math.max(
          1,
          Math.ceil(PARTICLE_COUNT / (stepTuned.info.workgroupSize * stepTuned.info.elementsPerInvocation)),
        );
        sphere = indexBuffer(device, "sphere-indices", gridIndices(72, 36));
        ball = indexBuffer(device, "ball-indices", gridIndices(18, 10));
        look = device.createBuffer({
          label: "look",
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        planet = createMipPyramid(device, {
          width: 2048,
          height: 1024,
          format: "rgba8unorm",
          levels: 9,
          label: "planet-map",
        });
        const planetSmp = device.createSampler({
          addressModeU: "repeat",
          magFilter: "linear",
          minFilter: "linear",
          mipmapFilter: "linear",
          maxAnisotropy: 8,
        });
        const smp = device.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });

        const cam = Director;
        const solid = { cam, bodies: Bodies, planet_tex: planet.fullView, planet_smp: planetSmp };
        const groups = {
          init: createShaderBindGroup(device, pipes.init, COMPUTE_BINDINGS.init_particles, 0, {
            _tbl_Particles: Particles,
          }),
          step: createShaderBindGroup(device, pipes.step, COMPUTE_BINDINGS.step_particles, 0, {
            _tbl_Particles: Particles,
            _tbl_Bodies: Bodies,
            _tbl_Director: Director,
          }),
          sky: createRenderBindGroup(device, pipes.sky, BINDINGS.vs_screen, BINDINGS.fs_sky, 0, { cam }),
          body: createRenderBindGroup(device, pipes.body, BINDINGS.vs_body, BINDINGS.fs_solid, 0, solid),
          site: createRenderBindGroup(device, pipes.site, BINDINGS.vs_site, BINDINGS.fs_solid, 0, solid),
          bond: createRenderBindGroup(device, pipes.bond, BINDINGS.vs_bond, BINDINGS.fs_solid, 0, solid),
          sheet: createRenderBindGroup(device, pipes.sheet, BINDINGS.vs_sheet, BINDINGS.fs_sheet, 0, {
            cam,
            bodies: Bodies,
          }),
          arc: createRenderBindGroup(device, pipes.arc, BINDINGS.vs_arc, BINDINGS.fs_arc, 0, { cam, bodies: Bodies }),
          mote: createRenderBindGroup(device, pipes.mote, BINDINGS.vs_mote, BINDINGS.fs_mote, 0, {
            cam,
            parts: Particles,
          }),
        };

        return {
          pipes,
          groups,
          tables,
          sphere,
          ball,
          look,
          planet,
          smp,
          stepWorkgroups,
          stepTune: stepTuned.info,
          destroy: destroyOwned,
        };
      } catch (err) {
        destroyOwned();
        throw err;
      }
    },
    createTargets: (width, height, { ctx: graphCtx }) => createTargets(graphCtx, width, height),
  });

  const { pipes, groups, tables, sphere, ball, look, planet, smp, stepWorkgroups, stepTune } = graph.pipelines;
  const timer = graph.timer;
  const director = prog.tables.Director;
  const lookData = new Float32Array(4);

  const stepPasses: readonly ComputeDispatchSpec[] = [
    {
      label: "particles",
      pipeline: pipes.step,
      bindGroups: [groups.step],
      workgroups: [stepWorkgroups],
      timestampWrites: timer.passWrites(0),
    },
  ];

  // One-time work: seed the particles and render the planet map with all mips.
  {
    const encoder = device.createCommandEncoder({ label: "cosmos-init" });
    dispatchChainedCompute(encoder, [
      { label: "init", pipeline: pipes.init, bindGroups: [groups.init], workgroups: [INIT_WORKGROUPS] },
    ]);
    for (const view of planet.views) {
      const pass = encoder.beginRenderPass({
        label: "bake",
        colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }],
      });
      pass.setPipeline(pipes.bake);
      pass.draw(3);
      pass.end();
    }
    device.queue.submit([encoder.finish()]);
  }

  /** Builds the resize-dependent pass descriptors and bind groups. */
  const wire = () => {
    const { msaa, depth, bloom, pong } = graph.targets;
    let slot = 1;
    const stamp = (): { timestampWrites?: GPURenderPassTimestampWrites } => {
      const timestampWrites = timer.passWrites(slot++);
      return timestampWrites ? { timestampWrites } : {};
    };
    const scene: GPURenderPassDescriptor = {
      label: "scene",
      colorAttachments: [msaa.colorAttachment({ r: 0, g: 0, b: 0, a: 1 })],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
      ...stamp(),
    };
    const target = (label: string, view: GPUTextureView | undefined): GPURenderPassDescriptor => {
      if (!view) throw new Error(`Missing bloom level for ${label}`);
      return { label, colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }], ...stamp() };
    };
    const source = (view: GPUTextureView | undefined): GPUTextureView => {
      if (!view) throw new Error("Missing bloom source");
      return view;
    };

    const chain: ScreenPass[] = [
      {
        desc: target("bright", bloom.views[0]),
        pipeline: pipes.bright,
        group: createRenderBindGroup(device, pipes.bright, POST_BINDINGS.vs_post, POST_BINDINGS.fs_bright, 0, {
          src: msaa.resolveView,
          smp,
        }),
      },
    ];
    for (let level = 0; level < bloom.levels; level++) {
      if (level > 0) {
        chain.push({
          desc: target("half", bloom.views[level]),
          pipeline: pipes.half,
          group: createRenderBindGroup(device, pipes.half, POST_BINDINGS.vs_post, POST_BINDINGS.fs_half, 0, {
            src: source(bloom.views[level - 1]),
            smp,
          }),
        });
      }
      chain.push(
        {
          desc: target("blur-x", pong.views[level]),
          pipeline: pipes.blurX,
          group: createRenderBindGroup(device, pipes.blurX, POST_BINDINGS.vs_post, POST_BINDINGS.fs_blur_x, 0, {
            src: source(bloom.views[level]),
            smp,
          }),
        },
        {
          desc: target("blur-y", bloom.views[level]),
          pipeline: pipes.blurY,
          group: createRenderBindGroup(device, pipes.blurY, POST_BINDINGS.vs_post, POST_BINDINGS.fs_blur_y, 0, {
            src: source(pong.views[level]),
            smp,
          }),
        },
      );
    }

    // The swapchain view changes every frame, so this attachment is mutable.
    const output: GPURenderPassColorAttachment = { view: msaa.resolveView, loadOp: "clear", storeOp: "store" };
    const final: ScreenPass = {
      desc: { label: "final", colorAttachments: [output], ...stamp() },
      pipeline: pipes.final,
      group: createRenderBindGroup(device, pipes.final, POST_BINDINGS.vs_post, POST_BINDINGS.fs_final, 0, {
        src: msaa.resolveView,
        smp,
        look: look,
        bloom: bloom.fullView,
      }),
    };
    return { scene, chain, output, final };
  };
  let wired = wire();

  const resize = (resizeOpts?: GpuResizeOptions): void => {
    const before = graph.targets;
    const size = graph.resize(resizeOpts);
    if (graph.targets !== before) wired = wire();
    director.aspect[0] = size.width / size.height;
    director.view_h[0] = size.height;
  };
  resize();

  const drawScreen = (encoder: GPUCommandEncoder, spec: ScreenPass): void => {
    const pass = encoder.beginRenderPass(spec.desc);
    pass.setPipeline(spec.pipeline);
    pass.setBindGroup(0, spec.group);
    pass.draw(3);
    pass.end();
  };

  const frame = (view: GPUTextureView, dt: number): void => {
    const encoder = device.createCommandEncoder();
    if (dt > 0) {
      director.dt[0] = dt;
      tables.uploadTable(prog, "Director");
      tables.uploadTable(prog, "Bodies");
      lookData[0] = director.exposure[0] ?? 1;
      lookData[1] = Math.abs(director.zoom_rate[0] ?? 0);
      lookData[2] = ((director.time[0] ?? 0) * 60) % 64;
      lookData[3] = 1.6 / 255;
      device.queue.writeBuffer(look, 0, lookData);
      dispatchChainedCompute(encoder, stepPasses);
    }

    const pass = encoder.beginRenderPass(wired.scene);
    pass.setPipeline(pipes.sky);
    pass.setBindGroup(0, groups.sky);
    pass.draw(3);
    const matter = (director.alpha_a[0] ?? 0) > 0;
    pass.setPipeline(pipes.body);
    pass.setBindGroup(0, groups.body);
    pass.setIndexBuffer(sphere, "uint16");
    if (matter) pass.drawIndexed(72 * 36 * 6, NUCLEONS);
    if ((director.alpha_b[0] ?? 0) > 0) {
      pass.drawIndexed(72 * 36 * 6, BODIES - NUCLEONS, 0, 0, NUCLEONS);
    }
    if (matter && (director.lattice[0] ?? 0) > 0) {
      pass.setPipeline(pipes.site);
      pass.setBindGroup(0, groups.site);
      pass.setIndexBuffer(ball, "uint16");
      pass.drawIndexed(18 * 10 * 6, SITES);
      pass.setPipeline(pipes.bond);
      pass.setBindGroup(0, groups.bond);
      pass.draw(22, BONDS);
    }
    pass.setPipeline(pipes.sheet);
    pass.setBindGroup(0, groups.sheet);
    pass.draw(4, SHEETS);
    if ((director.alpha_b[0] ?? 0) > 0) {
      pass.setPipeline(pipes.arc);
      pass.setBindGroup(0, groups.arc);
      pass.draw(4, ARC_SEGMENTS);
    }
    pass.setPipeline(pipes.mote);
    pass.setBindGroup(0, groups.mote);
    pass.draw(4, PARTICLE_COUNT);
    pass.end();

    for (const spec of wired.chain) drawScreen(encoder, spec);
    wired.output.view = view;
    drawScreen(encoder, wired.final);

    timer.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    timer.poll();
  };

  return { frame, resize, timer, stepTune, dispose: graph.dispose };
}
