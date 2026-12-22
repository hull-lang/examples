// Main StormSceneRenderer orchestrating Sky, Indexed Ocean, GPU-driven Indirect Ships,
// GPU Compute Particle VFX + Rain, and DebugLinePass with transactional init & revision-gated uploads.

import { createTableBuffers, type TableBuffersHandle } from "@hull-lang/sdk";
import { computeViewProjInto } from "@hull-lang/engine/core/render/camera";
import { createGpuFrustumCuller, type GpuFrustumCuller } from "@hull-lang/engine/core/render/cull";
import { createDebugLinePass, type DebugLinePass } from "@hull-lang/engine/core/render/debug";
import { createCorePassTimer, type CorePassTimer } from "@hull-lang/engine/core/render/graph";
import type { GbufferCameraPose, GbufferFrameExport } from "@hull-lang/engine/core/render/projection";
import { createCoreRenderTargets, destroyCoreRenderTargets, type CoreRenderTargets } from "@hull-lang/engine/core/render/targets";
import { createSkyPass, type SkyPass } from "@hull-lang/engine/parts/atmosphere/sky";
import { createGpuParticlePool, type GpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import { HULL_LAYOUT, type HullLayout, type HullProgram } from "../sim.hull?wasm";
import { createSceneGpuAssets, type SceneGpuAssets } from "./assets";
import { createDebugDrawsBuilder, type DebugDrawsBuilder } from "./debug_draws";
import { exportStormGbuffer } from "./export";
import { createSceneExtractor, DRAW_SLOT_COUNT, OPAQUE_NON_SAIL_SLOTS, SAIL_DRAW_SLOT, type SceneExtractor } from "./extract";
import { STRUCT_SIZES as OCEAN_SIZES } from "./helm_ocean.hull?render";
import {
  buildScenePipelines, createPresentationFollowCamera, mat4InvertInto,
  packOceanUniforms, packSceneUniforms, resolvePresentationCamera,
  SUN_X, SUN_Y, SUN_Z, type ScenePipelineBundle,
} from "./scene_passes";
import { STRUCT_SIZES as SHIPS_SIZES } from "./ships.hull?render";
import { createStormVfxPass, type StormVfxPass } from "./vfx_pass";
import { createBattleVfxEmitter, type BattleVfxEmitter } from "./vfx_recipes";

const MSAA_SAMPLES = 4;
const CLEAR_COLOR: GPUColorDict = { r: 0.04, g: 0.07, b: 0.11, a: 1 };

export interface RendererAimState { readonly activeSide: -1 | 0 | 1; readonly aimYaw: number }
export interface StormSceneRendererOptions {
  readonly device: GPUDevice; readonly targetFormat: GPUTextureFormat;
  readonly width: number; readonly height: number;
  readonly manifest: unknown; readonly megaBufBytes: ArrayBuffer | Uint8Array;
  readonly layout?: HullLayout; readonly msaaCount?: 1 | 4;
}
export interface StormSceneRenderOptions {
  readonly colorView: GPUTextureView; readonly alpha: number;
  readonly dt?: number; readonly showDebug?: boolean;
  readonly aim?: RendererAimState; readonly controlledSlot?: number;
}
export interface StormGpuStats {
  readonly passUs: Readonly<Record<string, number>>; readonly instanceCount: number;
  readonly drawCalls: number; readonly hasTornSails: boolean;
  readonly vfxInstances: number; readonly debugLines: number;
}

export interface StormSceneRenderer {
  readonly targetFormat: GPUTextureFormat;
  readonly viewProj: Float32Array;
  readonly passTimer: CorePassTimer;
  readonly disposed: boolean;
  ingestVfx(prog: HullProgram): void;
  resetVfx(): void;
  resize(width: number, height: number): void;
  setDebugEnabled(on: boolean): void;
  render(prog: HullProgram, opts: StormSceneRenderOptions): void;
  getLastGpuStats(): StormGpuStats;
  exportGbuffer(prog: HullProgram): GbufferFrameExport;
  onProgramSwapped(): void;
  dispose(): void;
}

export async function createStormSceneRenderer(
  opts: StormSceneRendererOptions,
): Promise<StormSceneRenderer> {
  const { device, targetFormat } = opts;
  const layout = opts.layout ?? HULL_LAYOUT;
  const msaaCount = opts.msaaCount ?? MSAA_SAMPLES;
  const isSrgb = targetFormat.endsWith("-srgb") ? 1 : 0;
  let curWidth = Math.max(1, Math.floor(opts.width));
  let curHeight = Math.max(1, Math.floor(opts.height));

  // Transactional cleanup stack: any throw mid-init destroys ALL already-created GPU resources.
  const cleanups: (() => void)[] = [];
  let assets: SceneGpuAssets, extractor: SceneExtractor, debugBuilder: DebugDrawsBuilder;
  let tableBuffers: TableBuffersHandle<"Transforms" | "Ships" | "HullSections" | "CullItems" | "RenderInstances">;
  let culler: GpuFrustumCuller, pipelines: ScenePipelineBundle, skyPass: SkyPass;
  let vfxPool: GpuParticlePool, vfxEmitter: BattleVfxEmitter, vfxPass: StormVfxPass;
  let debugPass: DebugLinePass, passTimer: CorePassTimer, targets: CoreRenderTargets;

  try {
    assets = createSceneGpuAssets(device, opts.manifest, opts.megaBufBytes);
    cleanups.push(() => assets.dispose());
    extractor = createSceneExtractor(assets.meshes);
    debugBuilder = createDebugDrawsBuilder(layout);
    tableBuffers = createTableBuffers(device, layout, ["Transforms", "Ships", "HullSections", "CullItems", "RenderInstances"] as const);
    cleanups.push(() => tableBuffers.destroy());
    culler = createGpuFrustumCuller({
      device, batches: extractor.state.drawTemplates, itemsBuffer: tableBuffers.buffers.CullItems,
      testFarPlane: false, label: "helm-gpu-cull",
    });
    cleanups.push(() => culler.dispose());
    vfxPool = createGpuParticlePool({ device, killY: -4.0, label: "helm-vfx-pool" });
    cleanups.push(() => vfxPool.dispose());
    vfxEmitter = createBattleVfxEmitter(vfxPool);
    skyPass = createSkyPass({
      device, format: targetFormat, preset: "storm", msaaCount, depthFormat: "depth24plus", label: "helm-sky",
    });
    cleanups.push(() => skyPass.dispose());
    debugPass = createDebugLinePass({ device, targetFormat, sampleCount: msaaCount, depthFormat: "depth24plus", depthCompare: "always" });
    cleanups.push(() => debugPass.dispose());
    passTimer = createCorePassTimer(device, ["storm-vfx-compute", "storm-scene"]);
    cleanups.push(() => passTimer.dispose());
    targets = createCoreRenderTargets(device, curWidth, curHeight, targetFormat, msaaCount);
    cleanups.push(() => destroyCoreRenderTargets(targets));

    const [builtPipes, builtVfx] = await Promise.allSettled([
      buildScenePipelines(device, targetFormat, msaaCount, {
        meshVertsBuf: assets.meshVertsBuffer,
        instancesBuf: tableBuffers.buffers.RenderInstances,
        visibleBuf: culler.visibleBuffer,
        transformsBuf: tableBuffers.buffers.Transforms,
        shipsBuf: tableBuffers.buffers.Ships,
        hullSectionsBuf: tableBuffers.buffers.HullSections,
      }),
      createStormVfxPass({ device, targetFormat, sampleCount: msaaCount, pool: vfxPool }),
    ]);
    if (builtPipes.status === "fulfilled") cleanups.push(() => builtPipes.value.dispose());
    if (builtVfx.status === "fulfilled") cleanups.push(() => builtVfx.value.dispose());
    if (builtPipes.status === "rejected") throw builtPipes.reason;
    if (builtVfx.status === "rejected") throw builtVfx.reason;
    pipelines = builtPipes.value;
    vfxPass = builtVfx.value;
  } catch (err) {
    for (let i = cleanups.length - 1; i >= 0; i--) { try { cleanups[i]?.(); } catch { /* rollback */ } }
    throw err;
  }

  // Preallocated scratch buffers & hoisted pass descriptors (zero per-frame allocations).
  const viewMat = new Float32Array(16), projMat = new Float32Array(16);
  const viewProj = new Float32Array(16), invViewProj = new Float32Array(16);
  const camBasis = new Float32Array(9);
  const skyCamPos: [number, number, number] = [0, 0, 0];
  const skyOverrides = { sunDir: [SUN_X, SUN_Y, SUN_Z] as const, rainStrength: 0.85, flash: 0, windAngle: 0, camHeightOverride: 0 };
  const oceanData = new Float32Array(OCEAN_SIZES.HelmOceanUniformsUniform / 4);
  const sceneData = new Float32Array(SHIPS_SIZES.SceneUniformsUniform / 4);

  let colorAttachment: GPURenderPassColorAttachment | null = null;
  const colorAttachments: [GPURenderPassColorAttachment | null] = [null];
  const depthAttachment: GPURenderPassDepthStencilAttachment = {
    view: targets.depthView, depthClearValue: 1.0, depthLoadOp: "clear", depthStoreOp: "discard",
  };
  const mainPassDesc: GPURenderPassDescriptor = {
    label: "helm-storm-main-pass", colorAttachments, depthStencilAttachment: depthAttachment,
  };
  const computePassDesc: GPUComputePassDescriptor = { label: "helm-vfx-compute-pass" };
  const altCam = createPresentationFollowCamera();

  let lastCamPos: [number, number, number] = [-50, 14, 0];
  let lastCamTarget: [number, number, number] = [0, 7.8, 0];
  let lastCamFov = 0.85, debugEnabled = false, lastDrawCalls = 0, lastDebugLines = 0, lastSimTime = -1;
  let lastStageTick = -1, lastStageRng = -1, lastStageShips = -1, uploadRev = 0;
  let isDisposed = false;

  const resize = (width: number, height: number): void => {
    if (isDisposed) return;
    const w = Math.max(1, Math.floor(width)), h = Math.max(1, Math.floor(height));
    if (w === curWidth && h === curHeight) return;
    const next = createCoreRenderTargets(device, w, h, targetFormat, msaaCount);
    destroyCoreRenderTargets(targets);
    targets = next; curWidth = w; curHeight = h;
    depthAttachment.view = targets.depthView;
    if (colorAttachment !== null) {
      if (targets.msaaColorView !== null) colorAttachment.view = targets.msaaColorView;
      delete colorAttachment.resolveTarget;
    }
  };

  const render = (prog: HullProgram, rOpts: StormSceneRenderOptions): void => {
    if (isDisposed) return;
    const { Clock, Camera, Match } = prog.tables;
    const simTime = Clock.sim_time[0] ?? 0;
    const alpha = Math.max(0, Math.min(1, rOpts.alpha));
    const dt = rOpts.dt ?? (lastSimTime >= 0 ? Math.max(0, Math.min(0.1, simTime - lastSimTime)) : 1 / 60);
    lastSimTime = simTime;

    vfxEmitter.ingest(prog);
    vfxEmitter.decayFlashes(dt);

    const shake = Camera.shake[0] ?? 0, fov = Camera.fov[0] ?? 0.85;
    const aspect = curWidth / Math.max(1, curHeight), isWide = aspect > 1.85;
    const ctrlSlot = rOpts.controlledSlot ?? 0;
    let basePosX = Camera.pos_x[0] ?? -50, basePosY = Camera.pos_y[0] ?? 20, basePosZ = Camera.pos_z[0] ?? 0;
    let baseTgtX = Camera.target_x[0] ?? 0, baseTgtY = Camera.target_y[0] ?? 2, baseTgtZ = Camera.target_z[0] ?? 0;
    if (ctrlSlot > 0 && prog.tables.Ships.len > 0) {
      resolvePresentationCamera(altCam, prog, ctrlSlot, dt);
      basePosX = altCam.posX; basePosY = altCam.posY; basePosZ = altCam.posZ;
      baseTgtX = altCam.tgtX; baseTgtY = altCam.tgtY; baseTgtZ = altCam.tgtZ;
    } else {
      altCam.slot = -1;
    }
    const camX = basePosX + (shake > 0.001 ? Math.sin(simTime * 53) * shake * 0.75 : 0);
    const camY = Math.max(8.5, basePosY - 7.5) + (isWide ? 2.0 : 0) + (shake > 0.001 ? Math.cos(simTime * 67) * shake * 0.55 : 0);
    const camZ = basePosZ;
    const tgtX = baseTgtX, tgtY = baseTgtY + 5.8 - (isWide ? 1.6 : 0), tgtZ = baseTgtZ;
    lastCamPos = [camX, camY, camZ]; lastCamTarget = [tgtX, tgtY, tgtZ]; lastCamFov = fov;

    computeViewProjInto(viewMat, projMat, viewProj, {
      eyeX: camX, eyeY: camY, eyeZ: camZ, targetX: tgtX, targetY: tgtY, targetZ: tgtZ,
      fovRad: fov, aspect, near: 0.6, far: 950.0,
    }, camBasis);
    mat4InvertInto(invViewProj, viewProj);

    // Revision-gated Wasm zero-copy staging: skipped completely on interpolated 120 Hz frames.
    const simTick = (Clock.tick[0] ?? 0) >>> 0, simRng = (Clock.rng_state[0] ?? 0) >>> 0, simShips = prog.tables.Ships.len;
    if (simTick !== lastStageTick || simRng !== lastStageRng || simShips !== lastStageShips || prog.tables.CullItems.len === 0) {
      const m = assets.meshes;
      prog.actions.stage_render_instances(
        m.hull.vertexOffset, m.mast.vertexOffset, m.ball.vertexOffset, m.rock.vertexOffset,
        m.plank.vertexOffset, m.crate.vertexOffset, m.barrel.vertexOffset, m.sail.vertexOffset, m.shipCullRadius,
      );
      lastStageTick = simTick; lastStageRng = simRng; lastStageShips = simShips;
      uploadRev = (uploadRev + 1) >>> 0;
    }

    const ext = extractor.gather(prog, ctrlSlot);
    const lPhase = Math.sin(simTime * 0.57) * Math.sin(simTime * 2.31) * Math.sin(simTime * 7.13);
    const lightning = lPhase > 0.94 ? ((lPhase - 0.94) / 0.06) * Math.min(ext.storm, 1.2) * 0.55 : 0;

    skyCamPos[0] = camX; skyCamPos[1] = camY; skyCamPos[2] = camZ;
    skyOverrides.rainStrength = ext.storm;
    skyOverrides.flash = lightning;
    skyOverrides.windAngle = ext.windAngle;
    skyOverrides.camHeightOverride = camY;
    skyPass.update(invViewProj, skyCamPos, simTime, skyOverrides);

    packOceanUniforms(
      oceanData, viewProj, ext, camX, camY, camZ, tgtX, tgtZ, Match.arena_radius[0] ?? 145,
      simTime, lightning, isSrgb, rOpts.aim?.activeSide ?? 0, rOpts.aim?.aimYaw ?? 0,
    );
    device.queue.writeBuffer(pipelines.oceanUniformBuf, 0, oceanData.buffer, oceanData.byteOffset, oceanData.byteLength);

    packSceneUniforms(
      sceneData, viewProj, camBasis, ext, camX, camY, camZ, fov, aspect,
      curWidth, curHeight, simTime, alpha, lightning, isSrgb,
    );
    device.queue.writeBuffer(pipelines.sceneUniformBuf, 0, sceneData.buffer, sceneData.byteOffset, sceneData.byteLength);

    // Revision-gated active-row zero-copy uploads from Wasm linear memory.
    const shipRows = Math.max(1, ext.maxShipRows);
    const stagedCount = prog.tables.CullItems.len;
    tableBuffers.uploadTable(prog, "Transforms", { activeRows: prog.tables.Transforms.len, revision: uploadRev });
    tableBuffers.uploadTable(prog, "Ships", { activeRows: shipRows, revision: uploadRev });
    tableBuffers.uploadTable(prog, "HullSections", { activeRows: Math.min(256, shipRows * 6), revision: uploadRev });
    tableBuffers.uploadTable(prog, "CullItems", { activeRows: stagedCount, revision: uploadRev });
    tableBuffers.uploadTable(prog, "RenderInstances", { activeRows: stagedCount, revision: uploadRev });

    vfxPass.uploadUniforms(
      viewProj, camBasis, camX, camY, camZ, SUN_X, SUN_Y, SUN_Z,
      simTime, ext.storm, ext.windAngle, lightning, isSrgb, vfxEmitter.flashLights,
    );

    const showDebug = rOpts.showDebug ?? debugEnabled;
    lastDebugLines = showDebug ? debugBuilder.populate(prog) : 0;
    if (lastDebugLines > 0) debugPass.upload(viewProj, debugBuilder.bytes, lastDebugLines, 1.0);

    const encoder = device.createCommandEncoder({ label: "helm-storm-frame" });
    culler.encode(encoder, viewProj, stagedCount);
    const windSpd = 4 + 4 * ext.storm;
    const compTs = passTimer.passWrites(0);
    if (compTs !== undefined) computePassDesc.timestampWrites = compTs;
    else delete computePassDesc.timestampWrites;
    vfxPool.step(encoder, dt, Math.sin(ext.windAngle) * windSpd, Math.cos(ext.windAngle) * windSpd, computePassDesc);

    if (colorAttachment === null) {
      colorAttachment = targets.msaaColorView !== null
        ? { view: targets.msaaColorView, resolveTarget: rOpts.colorView, loadOp: "clear", storeOp: "discard", clearValue: CLEAR_COLOR }
        : { view: rOpts.colorView, loadOp: "clear", storeOp: "store", clearValue: CLEAR_COLOR };
      colorAttachments[0] = colorAttachment;
    } else if (targets.msaaColorView !== null) {
      colorAttachment.view = targets.msaaColorView;
      colorAttachment.resolveTarget = rOpts.colorView;
    } else {
      colorAttachment.view = rOpts.colorView;
      delete colorAttachment.resolveTarget;
    }
    const renderTs = passTimer.passWrites(1);
    if (renderTs !== undefined) mainPassDesc.timestampWrites = renderTs;
    else delete mainPassDesc.timestampWrites;

    const pass = encoder.beginRenderPass(mainPassDesc);
    pass.setIndexBuffer(assets.meshIndexBuffer, "uint32");
    pass.setPipeline(pipelines.shipsPipeline);
    pass.setBindGroup(0, pipelines.shipsBindGroup);
    const drawSlots = (start: number, count: number): void => {
      for (let s = start; s < start + count; s++) pass.drawIndexedIndirect(culler.indirectBuffer, culler.batchIndirectOffset(s));
    };
    if (ext.hasTornSails) {
      drawSlots(0, OPAQUE_NON_SAIL_SLOTS);
      pass.setPipeline(pipelines.cutoutPipeline);
      pass.setBindGroup(0, pipelines.cutoutBindGroup);
      drawSlots(SAIL_DRAW_SLOT, 1);
    } else {
      drawSlots(0, DRAW_SLOT_COUNT);
    }

    pass.setPipeline(pipelines.oceanPipeline);
    pass.setBindGroup(0, pipelines.oceanBindGroup);
    pass.setIndexBuffer(assets.oceanIndexBuffer, "uint32");
    pass.drawIndexed(assets.oceanIndexCount, 1, 0, 0, 0);

    skyPass.draw(pass);

    vfxPass.draw(pass);
    if (lastDebugLines > 0) debugPass.draw(pass);
    pass.end();
    passTimer.resolve(encoder);
    lastDrawCalls = DRAW_SLOT_COUNT + 3 + (lastDebugLines > 0 ? 1 : 0);

    // Submit-order-safe timestamp poll: strictly AFTER queue.submit!
    device.queue.submit([encoder.finish()]);
    passTimer.poll();
  };

  const dispose = (): void => {
    if (isDisposed) return;
    isDisposed = true;
    for (let i = cleanups.length - 1; i >= 0; i--) { try { cleanups[i]?.(); } catch { /* teardown */ } }
  };

  return {
    targetFormat, viewProj, passTimer,
    get disposed() { return isDisposed; },
    ingestVfx: (prog) => { if (!isDisposed) vfxEmitter.ingest(prog); },
    resetVfx: () => { if (!isDisposed) { vfxEmitter.reset(); vfxPool.clear(); altCam.slot = -1; } },
    resize,
    setDebugEnabled: (on) => { debugEnabled = on; },
    render,
    getLastGpuStats: () => ({
      passUs: passTimer.getPassUs(), instanceCount: extractor.state.instanceCount,
      drawCalls: lastDrawCalls, hasTornSails: extractor.state.hasTornSails,
      vfxInstances: vfxPass.instanceCount, debugLines: lastDebugLines,
    }),
    exportGbuffer: (prog) => {
      const cam: GbufferCameraPose = { pos: lastCamPos, target: lastCamTarget, fov: lastCamFov, viewProj };
      return exportStormGbuffer(prog, cam, curWidth, curHeight);
    },
    onProgramSwapped: () => {
      tableBuffers.resetRevisions(); vfxEmitter.reset();
      lastSimTime = -1; lastStageTick = -1; lastStageRng = -1; lastStageShips = -1; altCam.slot = -1;
    },
    dispose,
  };
}
