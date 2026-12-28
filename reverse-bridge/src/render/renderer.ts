import { createRenderBindGroup, createShaderBindGroup } from "@hull-lang/sdk";
import { mat4LookAt, mat4Mul, mat4Ortho } from "@hull-lang/engine/core/render/camera";
import {
  createSceneEnvironment, SCENE_UNIFORM_OFFSETS, SCENE_UNIFORMS_FLOATS, writeSceneUniforms,
} from "@hull-lang/engine/core/scene/environment";
import {
  createCoreRenderTargets, destroyCoreRenderTargets, type CoreRenderTargets,
} from "@hull-lang/engine/core/render/targets";
import { createSkyPass } from "@hull-lang/engine/parts/atmosphere/sky";
import { createOceanPass } from "@hull-lang/engine/parts/water/ocean";
import { createGpuParticlePool } from "@hull-lang/engine/parts/particles/pool";
import { createParticleRenderPass } from "@hull-lang/engine/parts/particles/render";
import type { HullTables } from "../sim/step.hull?wasm";
import type { Models } from "../assets/meshes";
import { createBridge } from "./bridge";
import type { Editor } from "./supports";
import { OrbitCamera } from "./camera";
import { createEffects } from "./effects";
import { createGeometry } from "./geometry";
import { finishFlag, landscape } from "./landscape";
import shader, { ENTRY_BINDINGS, ENTRY_POINTS, GPU_TABLES, STRUCT_SIZES } from "./scene.hull?render";

const sunDir = [-0.56, 0.81, 0.39] as const;
const shadowSize = 2048;

export type GameRenderer = ReturnType<typeof createGameRenderer>;
export function createGameRenderer(
  device: GPUDevice, format: GPUTextureFormat, models: Models, msaaCount: 1 | 4 = 4,
) {
  const cleanups: Array<() => void> = [];
  let disposed = false, targets: CoreRenderTargets | null = null;
  function dispose() {
    if (disposed) return;
    disposed = true;
    destroyCoreRenderTargets(targets);
    targets = null;
    for (const release of cleanups.reverse()) release();
  }
  function buffer(label: string, size: number, usage: GPUBufferUsageFlags) {
    const b = device.createBuffer({ label, size, usage: usage | GPUBufferUsage.COPY_DST });
    cleanups.push(() => b.destroy());
    return b;
  }

  try {
    const encodeSrgb = !format.endsWith("-srgb");
    const common = { device, format, msaaCount, depthFormat: "depth24plus", encodeSrgb } as const;
    const sky = createSkyPass({
      ...common, preset: "clear_day",
      overrides: {
        sunDir, sunTint: [1, 0.86, 0.59], horizonColor: [0.31, 0.63, 0.91],
        zenithColor: [0.026, 0.28, 0.72], cloudCover: 0.33, cloudThickness: 0.26, hazeStrength: 0.26, camHeightOverride: 76,
      },
    });
    cleanups.push(() => sky.dispose());
    const water = createOceanPass({
      ...common, preset: "calm", gridRes: 160,
      overrides: {
        gridExtent: 174, deepColor: [0.007, 0.106, 0.19], shallowColor: [0.016, 0.5, 0.48],
        subsurfaceColor: [0.018, 0.48, 0.445], sunDir, sunColor: [1, 0.92, 0.71],
        fogStart: 58, fogEnd: 138, fogDensity: 0.79, skyReflectStrength: 0.52,
        windSpeed: 9, windAngle: 0.08, foamStrength: 1.22, chopScale: 1.36,
      },
    });
    cleanups.push(() => water.dispose());
    const pool = createGpuParticlePool({ device, killY: null });
    cleanups.push(() => pool.dispose());
    const spray = createParticleRenderPass({
      ...common, pool, tintWarm: [3.2, 0.89, 0.085], tintCool: [0.82, 1.33, 1.44],
    });
    cleanups.push(() => spray.dispose());

    const { UNIFORM, STORAGE, INDEX } = GPUBufferUsage;
    const uniform = buffer("viewer", STRUCT_SIZES.SceneUniformsUniform, UNIFORM);
    const light = buffer("sun camera", STRUCT_SIZES.SceneUniformsUniform, UNIFORM);
    const sun = buffer("sun frame", STRUCT_SIZES.SunFrameUniform, UNIFORM);
    const vertices = buffer("mega vertices", GPU_TABLES.Vertices.byteLength, STORAGE);
    const index = buffer("mega indices", models.cooked.megaBuf.indices.byteLength, INDEX);
    const objects = buffer("instances", GPU_TABLES.Objects.byteLength, STORAGE);
    const sunZ = buffer("sun distance", GPU_TABLES.SunDepth.byteLength, STORAGE);
    const shadow = device.createTexture({
      label: "sun shadow", size: [shadowSize, shadowSize], format: "depth32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    cleanups.push(() => shadow.destroy());
    const shadowView = shadow.createView();
    const geometry = createGeometry(device, models, vertices, objects, index);
    const effects = createEffects(pool, geometry.place);
    const addBridge = createBridge(geometry.place);
    const module = device.createShaderModule({ label: "gorge", code: shader });
    const vertex = { module, entryPoint: ENTRY_POINTS.vs_main };
    const primitive = { topology: "triangle-list", cullMode: "back" } as const;
    const depth = { depthWriteEnabled: true, depthCompare: "less" } as const;
    const sunPipeline = device.createRenderPipeline({
      label: "shadow map", layout: "auto", vertex, primitive,
      depthStencil: { ...depth, format: "depth32float" },
    });
    const mainPipeline = device.createRenderPipeline({
      label: "steel, terrain and vehicle", layout: "auto", vertex, primitive,
      fragment: { module, entryPoint: ENTRY_POINTS.fs_main, targets: [{ format }] },
      depthStencil: { ...depth, format: common.depthFormat }, multisample: { count: msaaCount },
    });
    const scene = { _tbl_Vertices: vertices, _tbl_Objects: objects, _tbl_SunFrame: sun };
    const shadowGroup = createShaderBindGroup(device, sunPipeline, ENTRY_BINDINGS.vs_main, 0, {
      ...scene, _tbl_SceneUniforms: light,
    });
    const mainGroup = createRenderBindGroup(device, mainPipeline, ENTRY_BINDINGS.vs_main, ENTRY_BINDINGS.fs_main, 0, {
      ...scene, _tbl_SceneUniforms: uniform, _tbl_SunDepth: sunZ,
    });

    const riverPipeline = device.createRenderPipeline({
      label: "rapids", layout: "auto",
      vertex: { module, entryPoint: ENTRY_POINTS.vs_flow },
      fragment: {
        module, entryPoint: ENTRY_POINTS.fs_flow, targets: [{ format, blend: {
          color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
          alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
        } }],
      },
      depthStencil: { depthWriteEnabled: false, depthCompare: "less-equal", format: common.depthFormat },
      multisample: { count: msaaCount },
    });
    const riverGroup = createRenderBindGroup(device, riverPipeline, ENTRY_BINDINGS.vs_flow, ENTRY_BINDINGS.fs_flow, 0, {
      _tbl_SceneUniforms: uniform, _tbl_SunFrame: sun, _tbl_SunDepth: sunZ,
    });

    const camera = new OrbitCamera();
    const editor: Editor = { mode: "view", hover: null, dragging: false };
    const env = createSceneEnvironment({
      preset: "daylight", viewProj: camera.vp, invViewProj: camera.inverse, camPos: camera.eye,
      lightingOverrides: {
        keyLight: { direction: sunDir, color: [1, 0.83, 0.61], intensity: 1.48 },
        rimLight: { intensity: 0.31 }, ambientSkyColor: [0.35, 0.49, 0.73],
        ambientGroundColor: [0.255, 0.171, 0.13], exposure: 0.88,
        fog: { start: 39, end: 178, density: 0.78, color: [0.244, 0.48, 0.79] },
      },
    });
    const u = new Float32Array(SCENE_UNIFORMS_FLOATS);
    const waterVP = new Float32Array(16);
    const sunFrame = new Float32Array(STRUCT_SIZES.SunFrameUniform / 4);
    const view = new Float32Array(16), projection = new Float32Array(16);
    // Hull packs uniform fields alphabetically. Float offsets match SunFrame.
    const impact = sunFrame.subarray(0, 4);
    const sunVP = sunFrame.subarray(4, 20);
    const options = sunFrame.subarray(20, 24);
    const piers = sunFrame.subarray(24, 28);
    options[0] = Number(encodeSrgb);
    let oldGap = 0, oldRise = 0;
    function render(
      tables: HullTables, output: GPUTextureView, width: number, height: number,
      frameSeconds: number, simSeconds: number, alpha: number, instant = false,
    ) {
      if (disposed) throw Error("Disposed renderer");
      if (!targets || targets.width !== width || targets.height !== height) {
        const next = createCoreRenderTargets(device, width, height, format, msaaCount);
        destroyCoreRenderTargets(targets);
        targets = next;
      }
      const { Lab, Clock } = tables;
      const gap = Lab.gap[0] ?? 0, rise = Lab.rise[0] ?? 0, river = Lab.river[0] ?? 0;
      const time = Clock.sim_time[0] ?? 0;
      camera.update(width / height, gap, rise, frameSeconds, instant);
      const rebuild = oldGap !== gap || oldRise !== rise;
      geometry.reset(rebuild);
      if (rebuild) {
        oldGap = gap;
        oldRise = rise;
        landscape(geometry.place, gap, rise, river);
        geometry.freeze();
        const extent = Math.max(gap * 0.5 + 12, 24);
        mat4Ortho(projection, -extent, extent, -extent, extent, 1, 150);
        mat4LookAt(view, sunDir[0] * 70, sunDir[1] * 70, sunDir[2] * 70, 0, 0, 0);
        mat4Mul(sunVP, projection, view);
        u.set(sunVP, SCENE_UNIFORM_OFFSETS.VIEW_PROJ);
        device.queue.writeBuffer(light, 0, u);
        options[1] = river;
        options[2] = gap * 0.5;
        options[3] = Math.max(0, gap - 34) * 0.96;
      }
      for (let i = 0; i < 3; i++) {
        piers[i] = Lab.pier_depth[i] ? ((Lab.pier_t[i] ?? 0) - 0.5) * gap : 999;
      }
      finishFlag(geometry.place, gap, rise, time);
      addBridge(tables, alpha, editor, camera.unitsPerPixel(height), simSeconds > 0 ? frameSeconds : 0);
      const encoder = device.createCommandEncoder({ label: "canyon" });
      effects.step(encoder, simSeconds, river);
      impact.set(effects.impact);
      device.queue.writeBuffer(sun, 0, sunFrame);
      geometry.upload(rebuild);
      env.timeSec = time;
      writeSceneUniforms(u, env);
      device.queue.writeBuffer(uniform, 0, u);
      sky.update(camera.inverse, camera.eye, time);
      // Ocean geometry is relative to sea level. Translate both camera and
      // view-projection to the river plane without forking the engine part.
      waterVP.set(camera.vp);
      for (let i = 0; i < 4; i++) {
        waterVP[12 + i] = (camera.vp[12 + i] ?? 0) + river * (camera.vp[4 + i] ?? 0);
      }
      water.update(waterVP, [camera.eye[0], camera.eye[1] - river, camera.eye[2]], time);
      spray.update(camera.vp, camera.basis);
      const sunPass = encoder.beginRenderPass({
        label: "directional depth", colorAttachments: [],
        depthStencilAttachment: {
          view: shadowView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store",
        },
      });
      sunPass.setPipeline(sunPipeline);
      sunPass.setBindGroup(0, shadowGroup);
      geometry.draw(sunPass);
      sunPass.end();
      encoder.copyTextureToBuffer(
        { texture: shadow, aspect: "depth-only" },
        { buffer: sunZ, offset: GPU_TABLES.SunDepth.columns.z.relOffset, bytesPerRow: shadowSize * 4 },
        [shadowSize, shadowSize],
      );
      const color: GPURenderPassColorAttachment = targets.msaaColorView
        ? { view: targets.msaaColorView, resolveTarget: output, loadOp: "clear", storeOp: "discard" }
        : { view: output, loadOp: "clear", storeOp: "store" };
      const pass = encoder.beginRenderPass({
        label: "canyon view", colorAttachments: [color],
        depthStencilAttachment: {
          view: targets.depthView, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard",
        },
      });
      pass.setPipeline(mainPipeline);
      pass.setBindGroup(0, mainGroup);
      geometry.draw(pass);
      water.draw(pass);
      // Sky is at the far plane. Test it against opaque terrain and water
      // before shading clouds, then composite rapids and spray over both.
      sky.draw(pass);
      pass.setPipeline(riverPipeline);
      pass.setBindGroup(0, riverGroup);
      pass.draw(6);
      spray.draw(pass);
      pass.end();
      device.queue.submit([encoder.finish()]);
    }
    return { render, camera, editor, effects, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}
