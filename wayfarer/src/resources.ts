import {
  createGpuGraph,
  createMemoryBudgetSentinel,
  createMipPyramid,
  createRenderBindGroup,
  createShaderBindGroup,
  createTableBuffers,
  dispatchChainedCompute,
  type GpuResizeOptions,
} from "@hull-lang/sdk";
import { configureCompute } from "./compute";
import {
  grid, PASSES, patchGrid, pipelines, renderTargets, type WayfarerContext,
} from "./graphics";
import atmosphere, { ENTRY_BINDINGS as A } from "./shaders/atmosphere.wgsl";
import materials, { ENTRY_BINDINGS as M } from "./shaders/materials.wgsl";
import ocean, { ENTRY_BINDINGS as O } from "./shaders/ocean_fft.wgsl";
import post, { ENTRY_BINDINGS as POST } from "./shaders/post.wgsl";
import { ENTRY_BINDINGS as S } from "./shaders/scene.wgsl";
import weather, { ENTRY_BINDINGS as W } from "./shaders/weather.wgsl";
import compute from "./sim/main.hull?compute";
import { HULL_LAYOUT, type HullProgram } from "./sim/main.hull?wasm";

export const PATCH_CELLS = 24;
export const TILE_BYTES = 32 + (PATCH_CELLS + 1) ** 2 * 32;
export const FFT_N = 256;

export type WayfarerResources = Awaited<ReturnType<typeof createResources>>;

export async function createResources(
  ctx: WayfarerContext,
  prog: HullProgram,
  scene: string,
  signal?: AbortSignal,
  onProgress?: (progress: number, phase: string) => void,
) {
  const { device } = ctx;
  const budget = createMemoryBudgetSentinel({
    adapterInfo: device.adapterInfo, storageKey: "wayfarer-vram", defaultMobileMb: 288,
  });
  await budget.ready;
  const compact = budget.tier === "mobile" || !budget.canFit(512 * 1024 ** 2);
  const samples: 1 | 4 = compact ? 1 : ctx.samples ?? 1;
  const shadows = compact ? 1024 : 2048;
  const dim = compact ? 64 : 128;
  const cacheBytes = TILE_BYTES * HULL_LAYOUT.tables.Patches.capacity;
  const visibilityBytes = 4 * HULL_LAYOUT.tables.Patches.capacity * (4 + 49);
  const materialSize = 256;
  const materialBytes = 2 * 4 * 4 * (4 * materialSize ** 2 - 1) / 3;
  const wispSize = compact ? 256 : 512;
  const wispBytes = 4 * (4 * wispSize ** 2 - 1) / 3;
  const waterSkySize = [256, 64] as const;
  const waterSkyBytes = 8 * waterSkySize[0] * waterSkySize[1] * (1 + 1 / 4 + 1 / 16 + 1 / 64);
  const airBytes = 8 * (256 * 64 + 32 * 32 + 192 * 108 + 32 ** 3);
  const fixedBytes = (compact ? 41.5 : 69.5) * 1024 ** 2
    + cacheBytes + visibilityBytes + materialBytes + wispBytes
    + airBytes + waterSkyBytes;
  // Include depth, bloom, cloud buffers, presentation and the desktop
  // multisampled radiance source. Mobile blends directly into one target.
  const pixelBytes = samples === 1 ? 28 : ctx.hdrFormat === "rgba16float" ? 100 : 64;
  const limit = Math.floor((budget.budgetBytes - fixedBytes) / pixelBytes);
  function fit(opts?: GpuResizeOptions) {
    const size = ctx.resize(opts);
    const pixels = size.width * size.height;
    if (pixels <= limit) return size;
    if (limit < 1) throw new Error("Insufficient GPU memory for the flight deck");
    const smaller = ctx.resize({ ...opts, dpr: size.dpr * Math.sqrt(limit / pixels) * 0.99 });
    if (smaller.width * smaller.height > limit) throw new Error("Render targets exceed the GPU memory budget");
    return smaller;
  }

  const build = () => createGpuGraph({ ...ctx, resize: fit }, {
    shaders: { scene, weather, post, ocean, compute, atmosphere, materials },
    passes: PASSES,
    signal,
    failOnWarning: true,
    createPipelines: async (modules, context: WayfarerContext) => {
      onProgress?.(0.22, "Compiling shaders");
      const home = prog.tables.Flight.home[0] ?? 0;
      const wx = prog.tables.Bodies.weather_kind[home] ?? 0;
      const giant = prog.tables.Bodies.climate[home] === 7;
      const initialCloud = giant ? 1 : wx === 0 ? 2 : wx === 1 || wx === 6 ? 3 : 0;
      const tables = createTableBuffers(
        device,
        HULL_LAYOUT,
        ["System", "Bodies", "Flight", "Particles", "Stars", "Patches", "ChartNodes", "MapState"] as const,
        { usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC },
      );
      const owned: { destroy(): void }[] = [tables];
      const destroy = () => owned.forEach((item) => item.destroy());
      try {
        const [p, kernels] = await Promise.all([
          pipelines(context, modules, samples, initialCloud, signal, (done, total) => {
            onProgress?.(0.22 + 0.56 * (done / total), "Compiling shaders");
          }),
          configureCompute(device, modules.compute, prog, tables, signal),
        ]);
        signal?.throwIfAborted();
        onProgress?.(0.84, "Baking procedural fields");
        const {
          Flight: cam, Bodies: worlds, Stars: stars, System: system_state,
          Particles: pool, Patches: patches, ChartNodes: chart_nodes, MapState: map_state,
        } = tables.buffers;

        const patchMesh = patchGrid(device, "cdlod patch", PATCH_CELLS);
        owned.push(patchMesh.buffer);
        const terrain = device.createBuffer({
          label: "cube-sphere samples", size: cacheBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        owned.push(terrain);
        // Four DrawIndexedIndirect commands for land, shadows, sea and mirror.
        const drawTemplate = new Uint32Array(4 * 5);
        for (let i = 0; i < drawTemplate.length; i += 5) drawTemplate[i] = patchMesh.count;
        const tile_draws = device.createBuffer({
          label: "surface draws", size: drawTemplate.byteLength,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
        });
        owned.push(tile_draws);
        device.queue.writeBuffer(tile_draws, 0, drawTemplate);
        const tile_ids = device.createBuffer({
          label: "visible tiles and skylines", size: visibilityBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        owned.push(tile_ids);
        const body = grid(device, "satellites", 96, 48);
        owned.push(body.buffer);
        const photosphere = grid(device, "stellar shells", 192, 96);
        owned.push(photosphere.buffer);
        const arch = grid(device, "coronal loops", 10, 28);
        owned.push(arch.buffer);

        const filter = { minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" } as const;
        const linear_smp = device.createSampler(filter);
        const wrap_smp = device.createSampler({ ...filter, addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat" });
        const shade_test = device.createSampler({ minFilter: "linear", magFilter: "linear", compare: "less-equal" });
        const shadowMap = device.createTexture({
          label: "terrain shadows", size: [shadows, shadows], format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        owned.push(shadowMap);
        const shade_map = shadowMap.createView();

        // Each band owns its stationary spectrum and its four filtered levels.
        // The spatial transforms reuse the same two scratch textures in order.
        const fftTex = (label: string, mipLevelCount = 1) => {
          const texture = device.createTexture({
            label, size: [FFT_N, FFT_N], format: "rgba16float", mipLevelCount,
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
          });
          owned.push(texture);
          return texture;
        };
        const tmpA = fftTex("ocean FFT rows").createView();
        const tmpB = fftTex("ocean FFT columns").createView();
        const cascade = (length: number, kMin: number, kMax: number, chop: number) => {
          const label = `ocean ${length} m`;
          const spectrum = fftTex(label + " spectrum").createView();
          const texture = fftTex(label, 4);
          const level = (baseMipLevel: number) => texture.createView({ baseMipLevel, mipLevelCount: 1 });
          const params = device.createBuffer({
            label, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          });
          owned.push(params);
          const data = new Float32Array([0, 0, length, chop, 0, kMin, kMax, 0]);
          const seed = new Uint32Array(data.buffer);
          const seedGroup = createShaderBindGroup(device, p.fftSeed, O.fft_seed, 0, { params, dst_tex: spectrum });
          const evolve = createShaderBindGroup(device, p.fftEvolve, O.fft_evolve, 0, { params, src_tex: spectrum, dst_tex: tmpA });
          const horiz = createShaderBindGroup(device, p.fftHoriz, O.fft_horiz, 0, { src_tex: tmpA, dst_tex: tmpB });
          const vert = createShaderBindGroup(device, p.fftVert, O.fft_vert, 0, { src_tex: tmpB, dst_tex: tmpA });
          const surface = createShaderBindGroup(device, p.fftSurface, O.fft_surface, 0, {
            params, src_tex: tmpA, dst_tex: level(0), mip1: level(1), mip2: level(2), mip3: level(3),
          });
          const grid = [FFT_N / 8, FFT_N / 8] as const;
          return {
            texture, view: texture.createView(), params, data, seed,
            init: { label, pipeline: p.fftSeed, bindGroups: [seedGroup], workgroups: grid },
            chain: [
              { label, pipeline: p.fftEvolve, bindGroups: [evolve], workgroups: grid },
              { label, pipeline: p.fftHoriz, bindGroups: [horiz], workgroups: [FFT_N] as const },
              { label, pipeline: p.fftVert, bindGroups: [vert], workgroups: [FFT_N] as const },
              { label, pipeline: p.fftSurface, bindGroups: [surface], workgroups: grid },
            ],
          };
        };
        const oceanBands = [
          cascade(1420, 0.004, 0.215, 1.36),
          cascade(187.3, 0.215, 1.8, 1.47),
          cascade(23.1, 1.8, 27, 1.18),
        ] as const;

        const lightGroup = createShaderBindGroup(device, p.fftLight, O.fft_light, 0, {
          src_tex: oceanBands[1].view, short_waves: oceanBands[2].view, dst_tex: tmpB, wrap_smp,
        });
        const lightField = {
          label: "refracted sunlight", pipeline: p.fftLight, bindGroups: [lightGroup],
          workgroups: [FFT_N / 8, FFT_N / 8] as const,
        };
        const lookup = (label: string, width: number, height: number, depth = 1) => {
          const texture = device.createTexture({
            label, size: [width, height, depth], format: "rgba16float", dimension: depth > 1 ? "3d" : "2d",
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
          });
          owned.push(texture);
          return texture.createView();
        };
        const transmittance = lookup("transmittance", 256, 64);
        const multiple = lookup("multiple scattering", 32, 32);
        const sky_lut = lookup("sky view", 192, 108);
        const aerial_lut = lookup("aerial perspective", 32, 32, 32);
        const air = { transmittance, multiple, sky_lut, aerial_lut };
        const optics = [
          {
            pipeline: p.transmittance, workgroups: [32, 8],
            bindGroups: [createShaderBindGroup(device, p.transmittance, A.bake_transmittance, 0,
              { cam, worlds, table_out: transmittance })],
          },
          {
            pipeline: p.multiple, workgroups: [1, 16, 16],
            bindGroups: [createShaderBindGroup(device, p.multiple, A.bake_multiple, 0,
              { cam, worlds, linear_smp, transmittance, table_out: multiple })],
          },
        ] as const;
        const scattering = { cam, worlds, system_state, linear_smp, transmittance, multiple };
        const skyGroup = createShaderBindGroup(device, p.skyView, A.sky_view, 0, { ...scattering, table_out: sky_lut });
        const aerialGroup = createShaderBindGroup(device, p.aerial, A.aerial_volume, 0, { ...scattering, aerial_out: aerial_lut });

        const materialLayers = (label: string) => {
          const texture = device.createTexture({
            label, size: [materialSize, materialSize, 4], format: "rgba8unorm", mipLevelCount: Math.log2(materialSize) + 1,
            usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
          });
          owned.push(texture);
          return texture;
        };
        const albedo = materialLayers("mineral albedo and roughness");
        const normals = materialLayers("mineral normals and occlusion");
        const geology = { pbr_albedo_rough: albedo.createView(), pbr_normal_ao: normals.createView(), wrap_smp };
        const materialChain = Array.from({ length: albedo.mipLevelCount }, (_, mip) => {
          const level = (tex: GPUTexture, baseMipLevel: number) => tex.createView({ baseMipLevel, mipLevelCount: 1 });
          const dst = { albedo_out: level(albedo, mip), normal_out: level(normals, mip) };
          const pipeline = mip ? p.materialsFilter : p.materialsBake;
          const group = mip
            ? createShaderBindGroup(device, pipeline, M.filter_materials, 0, {
              ...dst, linear_smp, albedo_in: level(albedo, mip - 1), normal_in: level(normals, mip - 1),
            })
            : createShaderBindGroup(device, pipeline, M.bake_materials, 0, { ...dst, cam, worlds });
          const groups = Math.ceil((materialSize >> mip) / 8);
          return { pipeline, bindGroups: [group], workgroups: [groups, groups, 4] as const };
        });

        const volume = device.createTexture({
          label: "cells", dimension: "3d", size: [dim, dim, dim], format: "rgba8unorm", mipLevelCount: 1 + Math.log2(dim),
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        owned.push(volume);
        const cells = volume.createView();
        const bake = device.createCommandEncoder({ label: "cellular field" });
        for (let i = 0; i < volume.mipLevelCount; i++) {
          const level = volume.createView({ baseMipLevel: i, mipLevelCount: 1 });
          const pipeline = i ? p.filterCells : p.cells;
          const group = i
            ? createShaderBindGroup(device, pipeline, W.filter_cells, 0, {
              cells: level, finer: volume.createView({ baseMipLevel: i - 1, mipLevelCount: 1 }), linear_smp,
            })
            : createShaderBindGroup(device, pipeline, W.bake_cells, 0, { cells: level });
          const n = Math.ceil((dim >> i) / 4);
          dispatchChainedCompute(bake, [{ pipeline, bindGroups: [group], workgroups: [n, n, n] }]);
        }
        const dust = device.createTexture({
          label: "interstellar wisps", size: [wispSize, wispSize], format: "rgba8unorm", mipLevelCount: Math.log2(wispSize) + 1,
          usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
        });
        owned.push(dust);
        const wisps = dust.createView();
        for (let i = 0; i < dust.mipLevelCount; i++) {
          const wisps_out = dust.createView({ baseMipLevel: i, mipLevelCount: 1 });
          const group = createShaderBindGroup(device, p.wisps, M.bake_wisps, 0, { wisps_out });
          const n = Math.ceil((wispSize >> i) / 8);
          dispatchChainedCompute(bake, [{ pipeline: p.wisps, bindGroups: [group], workgroups: [n, n] }]);
        }
        device.queue.submit([bake.finish()]);

        const mirrorSize = compact ? [512, 320] as const : [640, 400] as const;
        const mirrorColor = createMipPyramid(device, {
          label: "reflected coastline", width: mirrorSize[0], height: mirrorSize[1], format: "rgba16float", levels: 4,
        });
        owned.push(mirrorColor);
        const hemisphere_smp = device.createSampler({ ...filter, addressModeU: "repeat" });
        function radianceLevels(views: readonly GPUTextureView[], sampler: GPUSampler) {
          const [base, ...levels] = views;
          if (!base) throw new Error("Missing reflection level");
          let previous = base;
          const mips = levels.map(view => {
            const group = createRenderBindGroup(device, p.mirrorMip, POST.vs_post, POST.fs_mirror_mip, 0, {
              src: previous, linear_smp: sampler,
            });
            previous = view;
            const desc: GPURenderPassDescriptor = {
              label: "reflection filter", colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }],
            };
            return { group, desc };
          });
          return { base, mips };
        }
        const { base, mips: mirrorMips } = radianceLevels(mirrorColor.views, linear_smp);
        const mirrorDepth = device.createTexture({
          label: "coast depth", size: [...mirrorSize], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        owned.push(mirrorDepth);
        const hemisphere = createMipPyramid(device, {
          label: "sky at sea level", width: waterSkySize[0], height: waterSkySize[1], format: "rgba16float", levels: 4,
        });
        owned.push(hemisphere);
        const { base: sky, mips: skyMips } = radianceLevels(hemisphere.views, hemisphere_smp);
        const water_sky = hemisphere.fullView;
        const waterSkyPass: GPURenderPassDescriptor = {
          colorAttachments: [{ view: sky, loadOp: "clear", storeOp: "store" }],
        };
        const mirror_map = mirrorColor.fullView;
        const mirrorPass: GPURenderPassDescriptor = {
          label: "coastline", colorAttachments: [{ view: base, loadOp: "clear", storeOp: "store" }],
          depthStencilAttachment: {
            view: mirrorDepth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "discard",
          },
        };
        const resources = {
          cam, worlds, system_state, pool, stars, patches, chart_nodes, map_state, terrain, bake_tiles: terrain,
          tile_draws, tile_ids, tile_output: tile_ids,
          ...geology, ...air, linear_smp, wisps, water_sky, hemisphere_smp, mirror_map, shade_map, shade_test, cells,
          light_field: tmpB, shaft_output: tmpA, shafts: tmpA,
          ocean_c0: oceanBands[0].view, ocean_c1: oceanBands[1].view, ocean_c2: oceanBands[2].view,
        };
        const ground = (pipeline: GPURenderPipeline) => ({
          pipeline, bind: createRenderBindGroup(device, pipeline, S.vs_ground, pipeline === p.orbit ? S.fs_orbit_ground : S.fs_ground, 0, resources),
        });
        const sea0 = p.sea[0];
        if (!sea0) throw new Error("Missing base sea pipeline");
        const group = {
          shafts: undefined as GPUBindGroup | undefined,
          terrain: createShaderBindGroup(device, p.terrain, S.build_patches, 0, resources),
          horizons: createShaderBindGroup(device, p.horizons, S.cast_horizons, 0, resources),
          cull: createShaderBindGroup(device, p.cull, S.cull_tiles, 0, resources),
          shadow: createShaderBindGroup(device, p.shadow, S.vs_shadow, 0, resources),
          elevation: undefined as GPUBindGroup | undefined,
          waterSky: createRenderBindGroup(device, p.waterSky, S.vs_screen, S.fs_water_sky, 0, resources),
          mirrorSky: createRenderBindGroup(device, p.mirrorSky, S.vs_screen, S.fs_mirror_sky, 0, resources),
          surface: ground(p.surface),
          transition: undefined as { pipeline: GPURenderPipeline; bind: GPUBindGroup } | undefined,
          orbit: ground(p.orbit),
          mirror: createRenderBindGroup(device, p.mirror, S.vs_reflect, S.fs_reflect, 0, resources),
          seaDepth: createRenderBindGroup(device, p.seaDepth, S.vs_sea_depth, S.fs_sea_depth, 0, resources),
          sea: [
            { pipeline: sea0, bind: createRenderBindGroup(device, sea0, S.vs_sea, S.fs_sea, 0, resources) },
            undefined,
            undefined,
          ] as ({ pipeline: GPURenderPipeline; bind: GPUBindGroup } | undefined)[],
          window: [undefined, undefined] as ({ pipeline: GPURenderPipeline; bind: GPUBindGroup } | undefined)[],
          body: createRenderBindGroup(device, p.body, S.vs_body, S.fs_body, 0, resources),
          photosphere: createRenderBindGroup(device, p.photosphere, S.vs_star_body, S.fs_star_body, 0, resources),
          corona: createRenderBindGroup(device, p.corona, S.vs_corona, S.fs_corona, 0, resources),
          prominence: undefined as GPUBindGroup | undefined,
          stream: undefined as GPUBindGroup | undefined,
          disk: undefined as GPUBindGroup | undefined,
          jet: undefined as GPUBindGroup | undefined,
          sky: createRenderBindGroup(device, p.sky, S.vs_screen, S.fs_sky, 0, resources),
          star: createRenderBindGroup(device, p.star, S.vs_star, S.fs_flare, 0, resources),
          ring: undefined as GPUBindGroup | undefined,
          cloudShell: createRenderBindGroup(device, p.cloudShell, S.vs_screen, S.fs_cloud_shell, 0, resources),
          mist: undefined as GPUBindGroup | undefined,
          slip: undefined as GPUBindGroup | undefined,
          particle: undefined as GPUBindGroup | undefined,
          mapStar: undefined as GPUBindGroup | undefined,
          mapLink: undefined as GPUBindGroup | undefined,
        };
        const bindDeferred = () => {
          if (p.shafts) group.shafts = createShaderBindGroup(device, p.shafts, S.trace_shafts, 0, resources);
          if (p.elevation) group.elevation = createRenderBindGroup(device, p.elevation, S.vs_ground, S.fs_elevation, 0, resources);
          if (p.transition) group.transition = ground(p.transition);
          if (p.sea[1]) group.sea[1] = { pipeline: p.sea[1], bind: createRenderBindGroup(device, p.sea[1], S.vs_sea, S.fs_sea, 0, resources) };
          if (p.sea[2]) group.sea[2] = { pipeline: p.sea[2], bind: createRenderBindGroup(device, p.sea[2], S.vs_sea, S.fs_lava, 0, resources) };
          if (p.window[0]) group.window[0] = { pipeline: p.window[0], bind: createRenderBindGroup(device, p.window[0], S.vs_sea, S.fs_window, 0, resources) };
          if (p.window[1]) group.window[1] = { pipeline: p.window[1], bind: createRenderBindGroup(device, p.window[1], S.vs_sea, S.fs_window, 0, resources) };
          if (p.prominence) group.prominence = createRenderBindGroup(device, p.prominence, S.vs_prominence, S.fs_prominence, 0, resources);
          if (p.stream) group.stream = createRenderBindGroup(device, p.stream, S.vs_stream, S.fs_stream, 0, resources);
          if (p.disk) group.disk = createRenderBindGroup(device, p.disk, S.vs_disk, S.fs_disk, 0, resources);
          if (p.jet) group.jet = createRenderBindGroup(device, p.jet, S.vs_star_jet, S.fs_star_jet, 0, resources);
          if (p.ring) group.ring = createRenderBindGroup(device, p.ring, S.vs_ring, S.fs_ring, 0, resources);
          if (p.mist) group.mist = createRenderBindGroup(device, p.mist, S.vs_screen, S.fs_ring_mist, 0, resources);
          if (p.slip) group.slip = createRenderBindGroup(device, p.slip, S.vs_screen, S.fs_slip, 0, resources);
          if (p.particle) group.particle = createRenderBindGroup(device, p.particle, S.vs_particle, S.fs_flare, 0, resources);
          if (p.mapStar) group.mapStar = createRenderBindGroup(device, p.mapStar, S.vs_map_star, S.fs_map_star, 0, resources);
          if (p.mapLink) group.mapLink = createRenderBindGroup(device, p.mapLink, S.vs_map_link, S.fs_map_link, 0, resources);
        };
        const warmController = new AbortController();
        const stopWarm = () => warmController.abort();
        signal?.addEventListener("abort", stopWarm, { once: true });
        owned.push({ destroy: () => { stopWarm(); signal?.removeEventListener("abort", stopWarm); } });
        if (context.eagerPipelines) {
          await p.compileDeferred(warmController.signal);
          bindDeferred();
        }
        return {
          p, group, kernels, tables, cam, map_state, patchMesh, tile_draws, tile_ids, body, photosphere, arch, worlds, linear_smp,
          marchBindings: { system_state, wrap_smp, cells, ...air },
          geology: { ...geology, cells }, materialChain, optics, skyGroup, aerialGroup,
          shade_map, mirrorPass, waterSkyPass, skyMips, mirrorMips, oceanBands, lightField, terrain,
          warmDeferred: (syncClouds: () => void) => {
            if (context.eagerPipelines) return Promise.resolve();
            return p.compileDeferred(warmController.signal).then(() => {
              if (warmController.signal.aborted) return;
              bindDeferred();
              syncClouds();
            }).catch((err: unknown) => {
              if (!warmController.signal.aborted) console.warn("Deferred shader warmup failed", err);
            });
          },
          destroy,
        };
      } catch (error) {
        destroy();
        throw error;
      }
    },
    createTargets: (width, height, { pipelines }) => renderTargets(ctx, width, height, pipelines),
  });

  const graph = await (async () => {
    try {
      const { width, height } = fit();
      return await budget.guardAllocation(fixedBytes + width * height * pixelBytes, build, async (g) => {
        try {
          await device.queue.onSubmittedWorkDone();
          signal?.throwIfAborted();
        } catch (error) {
          g.dispose();
          throw error;
        }
      });
    } finally {
      budget.dispose();
    }
  })();

  const cam = prog.tables.Flight;
  function resize(opts?: GpuResizeOptions) {
    const size = graph.resize(opts);
    graph.targets.profile(graph.timer);
    cam.aspect[0] = size.width / size.height;
    cam.view_h[0] = size.height;
    cam.shadow_size[0] = shadows;
    return size;
  }

  const quality = { tier: budget.tier, budgetBytes: budget.budgetBytes, compact, samples, shadows };
  return { graph, quality, device, resize, destroy: graph.dispose };
}
