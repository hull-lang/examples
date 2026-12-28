import { dispatchChainedCompute, dispatchCoalescedCompute } from "@hull-lang/sdk";
import { PARTICLES, STARS } from "./compute";
import { CLOUD, PASSES } from "./graphics";
import { FFT_N, type WayfarerResources } from "./resources";
import type { HullProgram } from "./sim/main.hull?wasm";

export function createFramePasses(
  { device, graph }: WayfarerResources,
  prog: HullProgram,
  arrival: Readonly<{ frame: number; bakes: number; patchCount: number }>,
) {
  const { timer } = graph;
  const {
    p, group, kernels, patchMesh, tile_draws, body, photosphere, arch, shade_map, mirrorPass, waterSkyPass, skyMips, mirrorMips,
    oceanBands, materialChain, optics, skyGroup, aerialGroup,
  } = graph.pipelines;
  const { Flight: cam, Bodies, System, ChartNodes, MapState } = prog.tables;
  const active = {
    materials: false, optics: false, sky_view: false, aerial: false, water_sky: false,
    weather: false, ocean_fft: false, particles: false,
    horizons: false, cull: false, chart: false, terrain: false, spectrum: false,
    shadows: false, temporal: false, march: false, reconstruction: false, reflection: false,
  };
  const shadow: GPURenderPassDescriptor = {
    label: "shadows", colorAttachments: [], timestampWrites: timer.passWrites(PASSES.indexOf("shadows")),
    depthStencilAttachment: {
      view: shade_map, depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store",
    },
  };
  waterSkyPass.timestampWrites = timer.passWrites(PASSES.indexOf("water_sky"));
  mirrorPass.timestampWrites = timer.passWrites(PASSES.indexOf("reflection"));
  const materialTime = { label: "materials", timestampWrites: timer.passWrites(PASSES.indexOf("materials")) };
  const opticsTime = { label: "optics", timestampWrites: timer.passWrites(PASSES.indexOf("optics")) };
  const lighting = [
    {
      label: "sky view", pipeline: p.skyView, workgroups: [24, 18], bindGroups: [skyGroup],
      timestampWrites: timer.passWrites(PASSES.indexOf("sky_view")),
    },
    {
      label: "aerial perspective", pipeline: p.aerial, workgroups: [4, 4], bindGroups: [aerialGroup],
      timestampWrites: timer.passWrites(PASSES.indexOf("aerial")),
    },
  ] as const;
  const skyViewPass = [lighting[0]] as const;
  const chartTime = timer.passWrites(PASSES.indexOf("chart"));
  const initSpectrum = { label: "initial spectrum", timestampWrites: timer.passWrites(PASSES.indexOf("spectrum")) };
  const swellChain = oceanBands[0].chain;
  const windChain = [...swellChain, ...oceanBands[1].chain];
  const oceanFftChain = [...windChain, ...oceanBands[2].chain, graph.pipelines.lightField];
  const oceanInit = oceanBands.map(band => band.init);
  const oceanFftPass = { label: "ocean_fft", timestampWrites: timer.passWrites(PASSES.indexOf("ocean_fft")) };
  const driftGroups: [number] = [kernels.groups];
  const drift = [{
    label: "particles", pipeline: kernels.pipeline, bindGroups: [kernels.group],
    workgroups: driftGroups, timestampWrites: timer.passWrites(PASSES.indexOf("particles")),
  }] as const;
  const bakeGroups: [number] = [0];
  const patchBake = [{
    label: "patches", pipeline: p.terrain, bindGroups: [group.terrain], workgroups: bakeGroups, timestampWrites: timer.passWrites(PASSES.indexOf("terrain")),
  }] as const;
  const horizonGroups: [number] = [0];
  const horizonCast = [{
    label: "horizons", pipeline: p.horizons, bindGroups: [group.horizons], workgroups: horizonGroups, timestampWrites: timer.passWrites(PASSES.indexOf("horizons")),
  }] as const;
  const tileCull = [{
    label: "cull", pipeline: p.cull, bindGroups: [group.cull], workgroups: [1], timestampWrites: timer.passWrites(PASSES.indexOf("cull")),
  }] as const;

  let spectraReady = 0;
  let ringed = false;

  function filterReflection(encoder: GPUCommandEncoder, levels: typeof mirrorMips) {
    for (const mip of levels) {
      const filter = encoder.beginRenderPass(mip.desc);
      filter.setPipeline(p.mirrorMip);
      filter.setBindGroup(0, mip.group);
      filter.draw(3);
      filter.end();
    }
  }

  function encode(encoder: GPUCommandEncoder, view: GPUTextureView, sectorChanged: boolean, changed: boolean, ecologyChanged: boolean) {
    const warp = cam.warp[0] ?? 0;
    const height = cam.height[0] ?? 0;
    const time = cam.time[0] ?? 0;
    const home = cam.home[0] ?? 0;
    const key = Bodies.key[home] ?? 0;
    const mapOpen = (MapState.open[0] ?? 0) === 1;
    const local = (cam.orbit_lod[0] ?? 0) < 1;
    const { patchCount } = arrival;
    active.chart = sectorChanged && kernels.route.backend === "webgpu";
    if (sectorChanged) {
      ringed = Bodies.density.some(d => d > 0);
      kernels.chartStars(encoder, chartTime);
    }
    // Re-seed only cascades actually requested during this arrival. The
    // preflight scratch draw can have used a different altitude.
    if (arrival.frame === 1 || ecologyChanged) spectraReady = 0;

    const intensity = Bodies.weather_intensity[home] ?? 0;
    const wx = Bodies.weather_kind[home] ?? 0;
    const submerged = cam.submerged[0] ?? 0;
    const prepareWorld = !mapOpen;
    const surface = prepareWorld && local && patchCount > 0;
    const giant = Bodies.climate[home] === 7;
    const atmosphere = home < 24 && (Bodies.pressure_bar[home] ?? 0) > 0.003;
    const hasOcean = (Bodies.ocean_flag[home] ?? 0) >= 0.5 && (Bodies.lava_flag[home] ?? 0) < 0.5;
    const shallows = surface && height < 1.78 && hasOcean;
    active.shadows = surface && height < 12;

    active.materials = home < 24 && !giant && (changed || ecologyChanged);
    active.optics = atmosphere && changed;
    active.sky_view = atmosphere && !mapOpen;
    active.aerial = atmosphere && !mapOpen && submerged < 1;
    if (active.optics) dispatchCoalescedCompute(encoder, optics, opticsTime);
    if (active.sky_view) dispatchChainedCompute(encoder, active.aerial ? lighting : skyViewPass);

    active.terrain = arrival.bakes > 0;
    active.cull = surface;
    if (arrival.bakes) {
      bakeGroups[0] = arrival.bakes;
      dispatchChainedCompute(encoder, patchBake);
    }
    if (surface) dispatchChainedCompute(encoder, tileCull);

    active.horizons = surface && height < 36 && submerged < 1;
    if (active.horizons) {
      horizonGroups[0] = patchCount;
      dispatchChainedCompute(encoder, horizonCast);
    }

    // Submit terrain shadows as soon as the leaf list is complete.
    if (active.shadows) {
      const cast = encoder.beginRenderPass(shadow);
      cast.setPipeline(p.shadow);
      cast.setBindGroup(0, group.shadow);
      cast.setIndexBuffer(patchMesh.buffer, "uint32");
      cast.drawIndexedIndirect(tile_draws, 20);
      cast.end();
    }

    // The depth-only shadow pass doesn't read the material arrays. Keep
    // the mip chain clear of a full arrival's terrain dispatch.
    if (active.materials) dispatchCoalescedCompute(encoder, materialChain, materialTime);

    active.weather = wx > 0 && intensity > 0.01 && local && prepareWorld && height < 14 && submerged < 1;
    active.ocean_fft = surface && hasOcean && height < 36;
    active.spectrum = false;
    if (active.ocean_fft) {
      // The pixel directly beneath the eye is the finest possible sample.
      // projected_fft fades out by 18 texels. Keep both short bands while
      // caustic_light can still resolve its 9 m footprint, or for shafts.
      const projection = 0.5 * (cam.view_h[0] ?? 0) * (cam.focal[0] ?? 0);
      const distance = height - 0.016; // allow for displaced crests
      const caustics = shallows || distance < 0.009 * projection;
      const wind = distance < (18 * 0.1873 / (FFT_N * 1.16)) * projection;
      const count = caustics ? 3 : wind ? 2 : 1;
      const gravity = Bodies.gravity[home];
      if (gravity === undefined || !(gravity > 0)) throw new Error("Missing ocean gravity");
      const windSpeed = 9.5 + intensity * 6.5;
      for (let i = 0; i < count; i++) {
        const band = oceanBands[i];
        if (!band) throw new Error("Missing ocean cascade");
        if (i < spectraReady && band.data[0] === time) continue;
        band.data[0] = time;
        band.data[1] = windSpeed;
        band.seed[4] = key;
        band.data[7] = gravity;
        device.queue.writeBuffer(band.params, 0, band.data);
      }
      if (count > spectraReady) {
        active.spectrum = true;
        dispatchCoalescedCompute(encoder, oceanInit.slice(spectraReady, count), initSpectrum);
        spectraReady = count;
      }
      const chain = shallows && submerged > 0 && p.shafts && group.shafts
        ? [...oceanFftChain, { label: "water shafts", pipeline: p.shafts, bindGroups: [group.shafts], workgroups: [FFT_N / 8, FFT_N / 8] as const }]
        : caustics ? oceanFftChain : wind ? windChain : swellChain;
      dispatchCoalescedCompute(encoder, chain, oceanFftPass);
    }

    const ringDust = height > 28 && (Bodies.density[home] ?? 0) > 0 && local;
    const weather = (cam.water_depth[0] ?? 0) > 0 || active.weather;
    const spray = (cam.splash[0] ?? 0) > 0.001 && time - (cam.impact_time[0] ?? 0) < 1.062;
    const fine = weather && cam.water_depth[0] === 0 && (wx === 1 || wx === 5 || wx === 6);
    const airborne = fine ? 2 * 18 ** 3 + 2048 : spray ? 18 ** 3 + 2048 : weather ? 18 ** 3 : 0;
    const ribbons = warp > 0.01 || (cam.supercruise[0] ?? 0) > 0.1;
    const particles = mapOpen ? 0 : ribbons || ringDust ? PARTICLES : airborne;
    driftGroups[0] = Math.ceil(particles / kernels.perGroup);
    active.particles = particles > 0;
    if (active.particles) dispatchChainedCompute(encoder, drift);

    const { scene, opaque, volume, march, resume, output, post: postPasses } = graph.targets;
    const hasClouds = (Bodies.cloud_cover[home] ?? 0) > 0.02;
    const homeRadius = Bodies.radius[home] ?? 0;
    const shellStart = giant ? 156 : Math.min(100, 1.8 * homeRadius);
    const shellFull = giant ? 210 : Math.min(145, 2.5 * homeRadius);
    const orbitalShell = home < 24 && hasClouds && height > shellStart;
    // Crossfade the full-resolution orbital cloud shell into the volumetric march
    // before orbit_lod reaches 1 (including small moons) so neither pass pops.
    const hasVolume = !mapOpen && local && submerged < 1 && ((hasClouds && height < shellFull) || active.weather);
    active.march = hasVolume;
    active.temporal = false;
    if (!hasVolume) volume.time = -Infinity;
    active.reconstruction = hasVolume;
    active.water_sky = surface && hasOcean && height < 36;
    if (active.water_sky) {
      const sky = encoder.beginRenderPass(waterSkyPass);
      sky.setPipeline(p.waterSky);
      sky.setBindGroup(0, group.waterSky);
      sky.draw(3);
      sky.end();
      if (submerged < 1) filterReflection(encoder, skyMips);
    }
    active.reflection = surface && ((height >= 36 && Boolean(p.elevation && group.elevation)) || (hasOcean && height < 9 && submerged < 1));
    if (active.reflection && height >= 36 && p.elevation && group.elevation) {
      const elevation = encoder.beginRenderPass(mirrorPass);
      elevation.setPipeline(p.elevation);
      elevation.setBindGroup(0, group.elevation);
      elevation.setIndexBuffer(patchMesh.buffer, "uint32");
      elevation.drawIndexedIndirect(tile_draws, 0);
      elevation.end();
    } else if (active.reflection) {
      const mirror = encoder.beginRenderPass(mirrorPass);
      mirror.setPipeline(p.mirror);
      mirror.setBindGroup(0, group.mirror);
      mirror.setIndexBuffer(patchMesh.buffer, "uint32");
      mirror.drawIndexedIndirect(tile_draws, 60);
      mirror.setPipeline(p.mirrorSky);
      mirror.setBindGroup(0, group.mirrorSky);
      mirror.draw(3);
      mirror.end();
      filterReflection(encoder, mirrorMips);
    }

    let pass = encoder.beginRenderPass(hasVolume ? opaque : scene);
    if (mapOpen) {
      // Deep space + 100% real deterministic star sectors across all zoom levels.
      pass.setPipeline(p.sky);
      pass.setBindGroup(0, group.sky);
      pass.draw(3);
      if (cam.photo[0] === 0 && p.mapLink && group.mapLink) {
        pass.setPipeline(p.mapLink);
        pass.setBindGroup(0, group.mapLink);
        pass.draw(4, ChartNodes.len + 1);
      }
      if (p.mapStar && group.mapStar) {
        pass.setPipeline(p.mapStar);
        pass.setBindGroup(0, group.mapStar);
        pass.draw(4, ChartNodes.len + 93639 + 52111);
      }
    } else {
      if (local && patchCount > 0) {
        // Match the endpoints of orbital_blend. No material switches
        // until its contribution reaches zero.
        const ground = height >= 36 ? group.orbit : height > 12 ? (group.transition ?? group.surface) : group.surface;
        pass.setPipeline(ground.pipeline);
        pass.setBindGroup(0, ground.bind);
        pass.setIndexBuffer(patchMesh.buffer, "uint32");
        pass.drawIndexedIndirect(tile_draws, 0);
      }
      const stellarCount = System.star_count[0] ?? 0;
      if (submerged < 1) {
        pass.setPipeline(p.body);
        pass.setBindGroup(0, group.body);
        pass.setIndexBuffer(body.buffer, "uint32");
        pass.drawIndexed(body.count, 24);
        pass.setIndexBuffer(photosphere.buffer, "uint32");
        pass.setPipeline(p.photosphere);
        pass.setBindGroup(0, group.photosphere);
        pass.drawIndexed(photosphere.count, stellarCount);
      }
      pass.setPipeline(p.sky);
      pass.setBindGroup(0, group.sky);
      pass.draw(3);
      if (submerged < 1) {
        pass.setPipeline(p.star);
        pass.setBindGroup(0, group.star);
        pass.draw(4, STARS + 1 + (System.planet_count[0] ?? 0) + stellarCount, 0, 0);
        pass.setPipeline(p.corona);
        pass.setBindGroup(0, group.corona);
        pass.drawIndexed(photosphere.count, stellarCount);
        if (p.prominence && group.prominence && (home >= 24 || height >= 40 || Bodies.climate[home] === 5)) {
          pass.setPipeline(p.prominence);
          pass.setBindGroup(0, group.prominence);
          pass.setIndexBuffer(arch.buffer, "uint32");
          pass.drawIndexed(arch.count, stellarCount * 96);
        }
        if (stellarCount > 1 && Math.max(System.lobe_a[2] ?? 0, System.lobe_b[2] ?? 0) > 1 && p.stream && group.stream) {
          pass.setPipeline(p.stream);
          pass.setBindGroup(0, group.stream);
          pass.draw(258);
        }
        if (System.spectral[0] === 9 || (stellarCount === 2 && System.spectral2[0] === 9)) {
          if (p.disk && group.disk) {
            pass.setPipeline(p.disk);
            pass.setBindGroup(0, group.disk);
            pass.draw(4, 4);
          }
          if (p.jet && group.jet) {
            pass.setPipeline(p.jet);
            pass.setBindGroup(0, group.jet);
            pass.draw(66, stellarCount * 2);
          }
        }
        // The cloud composite depth-tests the actual ray entry against
        // each ring fragment, including rings behind the far horizon.
        if (ringed && p.ring && group.ring) {
          pass.setPipeline(p.ring);
          pass.setBindGroup(0, group.ring);
          pass.draw(4, System.planet_count[0]);
        }
        if (orbitalShell && p.cloudShell && group.cloudShell) {
          pass.setPipeline(p.cloudShell);
          pass.setBindGroup(0, group.cloudShell);
          pass.draw(3);
        }
        if (local && height > 6 && (Bodies.density[home] ?? 0) > 0.01 && p.mist && group.mist) {
          // Mist is visible only within the ring plane and near its radial band.
          const radius = Bodies.radius[home] ?? 0;
          const planeDistance = Math.abs(
            (cam.normal[0] ?? 0) * (Bodies.pole[4 * home] ?? 0)
            + (cam.normal[1] ?? 0) * (Bodies.pole[4 * home + 1] ?? 0)
            + (cam.normal[2] ?? 0) * (Bodies.pole[4 * home + 2] ?? 0)
          ) * (height + radius);
          const radial = Math.sqrt(Math.max(0, (radius + height) ** 2 - planeDistance ** 2));
          const ringDistance = Math.max((Bodies.inner[home] ?? 0) * radius - radial, radial - (Bodies.outer[home] ?? 0) * radius);
          if (planeDistance < 0.2 * radius && ringDistance < 0.44 * radius) {
            pass.setPipeline(p.mist);
            pass.setBindGroup(0, group.mist);
            pass.draw(3);
          }
        }
      }
      if (local && patchCount > 0 && height < 36 && (Bodies.ocean_flag[home] ?? 0) > 0.5) {
        const rainOrBloom = wx === 1 || wx === 6 || Bodies.climate[home] === 4;
        pass.setIndexBuffer(patchMesh.buffer, "uint32");
        if (submerged < 1) {
          const seaIdx = hasOcean ? Number(rainOrBloom) : 2;
          const sea = group.sea[seaIdx] ?? group.sea[0];
          if (sea) {
            pass.setPipeline(p.seaDepth);
            pass.setBindGroup(0, group.seaDepth);
            pass.drawIndexedIndirect(tile_draws, 40);
            pass.setPipeline(sea.pipeline);
            pass.setBindGroup(0, sea.bind);
            pass.drawIndexedIndirect(tile_draws, 40);
          }
        }
        if (submerged > 0) {
          const window = group.window[Number(submerged === 1)];
          if (window) {
            pass.setPipeline(window.pipeline);
            pass.setBindGroup(0, window.bind);
            pass.drawIndexedIndirect(tile_draws, 40);
          }
        }
      }
      if (hasVolume) {
        pass.end();
        const desired = giant ? CLOUD.giant : wx === 0 ? CLOUD.dry
          : wx === 1 || wx === 6 ? CLOUD.rain : CLOUD.mixed;
        const atmosphere = march[desired] ? desired : p.initialCloud;
        const { camera, eye, pair } = volume;
        let facing = 0, upright = 0, shift = 0;
        for (let i = 0; i < 3; i++) {
          const point = ((cam.normal[i] ?? 0) + (cam.remainder[i] ?? 0)) * ((Bodies.radius[home] ?? 0) + height);
          const delta = point - (eye[i] ?? 0);
          camera[12 + i] = delta;
          shift += delta * delta;
          eye[i] = point;
          facing += (cam.forward[i] ?? 0) * (camera[i] ?? 0);
          upright += (cam.up[i] ?? 0) * (camera[8 + i] ?? 0);
        }
        const elapsed = time - volume.time;
        const maxShift = Math.max(1, 0.02 * height * height);
        const reuse = !changed && !ecologyChanged && elapsed > 0 && elapsed <= 0.12 && (height < 145 || giant)
          && facing > 0.98 && upright > 0.98 && shift < maxShift && Math.abs((cam.focal[0] ?? 0) - (camera[3] ?? 0)) < 0.15;
        active.temporal = reuse;
        volume.time = time;
        camera[11] = reuse ? volume.phase : -1;
        camera[16] = 0.5 / volume.cols;
        camera[17] = 0.5 / volume.rows;
        volume.phase = reuse ? (volume.phase + 1) & 3 : 0;
        device.queue.writeBuffer(volume.history_cam, 0, camera);
        camera.set(cam.forward, 0);
        camera[3] = cam.focal[0] ?? 0;
        camera.set(cam.right, 4);
        camera[7] = cam.aspect[0] ?? 0;
        camera.set(cam.up, 8);
        volume.index ^= 1;
        const current = volume.index ? pair[1] : pair[0];
        const tracer = march[atmosphere], overlay = current.composite[atmosphere];
        const temporal = current.temporal[atmosphere];
        if (!tracer || !overlay || !temporal) throw new Error("Missing atmospheric pipeline");
        // Always raymarch at quarter-res into volume.fresh and bilateral-upsample
        // in fs_accumulate (skipping history when reuse=false) so fast descents or
        // frame hiccups never trigger a 4x full-res cloud march death spiral.
        current.desc.timestampWrites = timer.passWrites(PASSES.indexOf("temporal"));
        const trace = encoder.beginRenderPass(volume.fresh);
        trace.setPipeline(tracer.pipeline);
        trace.setBindGroup(0, tracer.bind);
        trace.draw(3);
        trace.end();
        const history = encoder.beginRenderPass(current.desc);
        history.setPipeline(temporal.pipeline);
        history.setBindGroup(0, temporal.bind);
        history.draw(3);
        history.end();
        pass = encoder.beginRenderPass(resume);
        pass.setPipeline(overlay.pipeline);
        pass.setBindGroup(0, overlay.bind);
        pass.draw(3);
      }
      if ((cam.heat[0] ?? 0) > 0.001 && p.slip && group.slip) {
        pass.setPipeline(p.slip);
        pass.setBindGroup(0, group.slip);
        pass.draw(3);
      }
      if (particles > 0 && p.particle && group.particle) {
        pass.setPipeline(p.particle);
        pass.setBindGroup(0, group.particle);
        pass.draw(4, particles);
      }
    }
    pass.end();

    output.view = view;
    for (const { desc, group: pg, pipeline } of postPasses) {
      const screen = encoder.beginRenderPass(desc);
      screen.setPipeline(pipeline);
      screen.setBindGroup(0, pg);
      screen.draw(3);
      screen.end();
    }
    timer.resolve(encoder);
    return encoder.finish();
  }

  return { active, encode };
}
