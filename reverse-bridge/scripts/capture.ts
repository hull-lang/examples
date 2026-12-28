import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { encodeRgbaPng } from "@hull-lang/engine/core/assets/png";
import { installCoreGpuLeakGuard } from "@hull-lang/engine/core/render/graph";
import { loadModels } from "../src/assets/meshes";
import { certify, evaluateWasm } from "../src/host/competition";
import { applySupports, terrains } from "../src/host/terrains";
import { createGameRenderer } from "../src/render/renderer";
import { createProgram } from "../src/sim/step.hull?wasm";
import { probeSupports } from "./probe-supports";
import { captureGraph } from "./capture-graph";
import { clip, showcase } from "./showcase";

const captures = new Map([
  [1, "start"], [45, "gorge"], [81, "frame0"], [82, "frame1"], [83, "frame2"],
  [133, "collapse"], [178, "splash"], [334, "yield"], [419, "tumble"], [637, "span"], [825, "solved"],
]);

export async function run(device: GPUDevice) {
  const models = await loadModels((id) => readFile(`public/assets/${id}.glb`));
  await mkdir(".vqa", { recursive: true });
  const guard = installCoreGpuLeakGuard(device);
  const program = createProgram();
  const { actions, tables } = program;
  const format = "rgba8unorm-srgb";
  const renderer = createGameRenderer(device, format, models);
  const { camera, editor, effects } = renderer;
  const video = clip("crossing");

  function target(width: number, height: number) {
    const bytesPerRow = width * 4;
    const texture = device.createTexture({
      size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const view = texture.createView();
    const read = device.createBuffer({
      size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    return {
      draw(dt: number) { renderer.render(tables, view, width, height, dt, dt, 1, true); },
      async copy(name?: string) {
        const encoder = device.createCommandEncoder();
        encoder.copyTextureToBuffer({ texture }, { buffer: read, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await read.mapAsync(GPUMapMode.READ);
        const pixels = new Uint8Array(read.getMappedRange()).slice();
        read.unmap();
        if (name) {
          let low = 255, high = 0;
          for (let i = 0; i < pixels.length; i += 64) {
            const v = pixels[i + 1] ?? 0;
            low = Math.min(low, v);
            high = Math.max(high, v);
          }
          assert(high - low > 128, name + " has insufficient contrast");
          await writeFile(`.vqa/${name}.png`, encodeRgbaPng(pixels, width, height));
          console.log(name, width, height, "tick", tables.Clock.tick[0]);
        }
        return pixels;
      },
      dispose() { texture.destroy(); read.destroy(); },
    };
  }
  async function shot(name: string, width: number, height: number) {
    const surface = target(width, height);
    try {
      surface.draw(0);
      await surface.copy(name);
    } finally {
      surface.dispose();
    }
  }
  const surface = target(1408, 840);
  try {
    actions.reset_game(42, 1 / 60);
    actions.set_rules(0);
    tables.Lab.stage[0] = 0;
    for (let tick = 1; tick <= 900; tick++) {
      actions.step_tick();
      effects.emit(tables.VfxSpawns);
      surface.draw(1 / 60);
      const name = captures.get(tick);
      const record = video !== null && tick % 2 === 0;
      const pixels = name || record ? await surface.copy(name) : undefined;
      if (record && pixels) await video?.write(pixels);
      if (name === "splash" && pixels) {
        // Isolate the water impulse at fixed camera and time. A bad uniform
        // offset can leak the splash coordinates into sky or scene lighting.
        const strength = effects.impact[3] ?? 0;
        assert(strength > 0);
        effects.impact[3] = 0;
        surface.draw(0);
        const noWake = await surface.copy();
        effects.impact[3] = strength;
        let changed = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          if (Math.abs((noWake[i] ?? 0) - (pixels[i] ?? 0)) < 15) continue;
          assert(i > pixels.length * 0.65, "Impact changed light above the waterline");
          changed++;
        }
        assert(changed > 1000, "No expanding splash crest");
        console.log("Water impact changed", changed, "pixels");
      }
      if (tick === 637) {
        camera.orbit(-71, 38);
        camera.zoom(0.45);
        await shot("detail", 1280, 720);
        camera.home();
      }
      if (name === "solved") assert.equal(tables.Lab.stage[0], 2);
      if (tick % 16 === 0) await device.queue.onSubmittedWorkDone();
    }
    editor.mode = "pins";
    camera.home(true);
    editor.hover = { kind: "pin", slot: 1, depth: 5.4, inset: 0.96 };
    await shot("edit", 768, 1024);
    await shot("phone", 384, 844);
    editor.mode = "view";
    camera.home();
    editor.hover = null;
    actions.set_canyon(36, -3, 4);
    actions.set_pin(0, 0.46, 0);
    actions.set_pin(4, 0.46, 0);
    actions.retrain();
    camera.orbit(106, 72);
    for (let i = 0; i < 55; i++) {
      actions.step_tick();
      effects.emit(tables.VfxSpawns);
      surface.draw(1 / 60);
    }
    await shot("wide", 1536, 880);
    camera.home();
    for (const [i, preset] of terrains.entries()) {
      actions.reset_game(42, 1 / 60);
      actions.set_rules(0);
      actions.set_canyon(preset.gap, preset.rise, preset.tons);
      applySupports(program, preset);
      for (let f = 0; f < 12000 && Number(tables.Lab.stage[0]) !== 2; f++) actions.step_tick();
      assert.equal(tables.Lab.stage[0], 2);
      effects.clear();
      actions.replay();
      const samples = Math.round((preset.gap * (i === 4 ? 0.39 : 0.5) + 2.65) * 60 / 7.6);
      for (let f = 0; f < samples; f++) actions.step_tick();
      await shot("terrain" + i, 1408, 840);
      if (i === 4) {
        // Look down the deck for the moving sequence so the upper chord
        // does not cover the axles and all three bearings stay visible.
        camera.orbit(-152, 59);
        camera.zoom(0.78);
        for (let j = 0; j < 3; j++) {
          actions.step_tick();
          surface.draw(1 / 60);
          await surface.copy("viaduct" + j);
        }
        editor.mode = "pillars";
        editor.hover = { kind: "pillar", slot: 1, x: 0, y: -2.4 };
        editor.dragging = true;
        camera.home(true);
        await shot("pillars", 1408, 840);
        camera.orbit(-61, 17);
        camera.zoom(0.46);
        await shot("bearing", 1280, 720);
        editor.mode = "view";
        editor.hover = null;
        editor.dragging = false;
        camera.home();
      }
    }

    for (const [mask, name] of [[1, "timber"], [2, "steel"], [4, "cables"], [7, "budget"]] as const) {
      actions.reset_game(42, 1 / 60);
      actions.set_rules(0);
      actions.set_materials(mask);
      if (name === "budget") actions.set_budget(24000);
      effects.clear();
      let splinters = false;
      for (let f = 0; f < 12000 && Number(tables.Lab.stage[0]) !== 2; f++) {
        actions.step_tick();
        if (mask === 1 && !splinters && tables.VfxSpawns.vfx_id.subarray(0, tables.VfxSpawns.len).includes(3)) {
          for (let j = 0; j < 13; j++) {
            effects.emit(tables.VfxSpawns);
            surface.draw(1 / 60);
            actions.step_tick();
          }
          await shot("splinters", 1408, 840);
          splinters = true;
        }
      }
      assert.equal(tables.Lab.stage[0], 2);
      if (mask === 1) assert(splinters);
      if (name === "budget") assert((tables.Trial.cost[0] ?? Infinity) <= 24000);
      effects.clear();
      actions.replay();
      for (let f = 0; f < 124; f++) actions.step_tick();
      await shot(name, 1408, 840);
      if (mask === 1) {
        camera.orbit(77, 39);
        camera.zoom(0.499);
        await shot("lumber", 1280, 720);
        camera.home();
      }
    }

    await showcase(surface, program, renderer);

    // Keep the same lens, angle and scale for all four vehicles. Use a real
    // under-truss crossing so upper diagonals do not obscure the models.
    for (const [name, mass] of [["scout", 1.8], ["hauler", 4], ["dumper", 8.5], ["titan", 16]] as const) {
      actions.reset_game(42, 1 / 60);
      actions.set_rules(0);
      actions.set_canyon(26, 0, mass);
      actions.clear_supports();
      actions.set_materials(mass === 16 ? 6 : 2);
      actions.begin_search();
      evaluateWasm(program, 384);
      assert(certify(program, 384));
      assert.equal(tables.Brain.verdict[0], 4);
      actions.enable_swarm();
      actions.publish_round(384);
      actions.replay();
      for (let i = 0; i < 150 && Number(tables.Trial.x[0]) < -0.1; i++) actions.step_tick();
      assert(Math.abs(Number(tables.Trial.x[0])) < 0.11 && !tables.Trial.broken[0]);
      assert.equal(tables.Trial.contacts[0], mass === 8.5 ? 3 : 2);
      effects.clear();
      camera.home();
      camera.orbit(-42, 11);
      camera.zoom(0.265);
      camera.update(1408 / 840, 26, 0, 1 / 60, true);
      camera.pan(0, 2.86 / camera.unitsPerPixel(840), 840);
      await shot("load-" + name, 1408, 840);
    }
    await captureGraph(device, surface, program, renderer);
    effects.clear();
    actions.reset_game(42, 1 / 60);
    actions.set_canyon(16, -5, 4);
    const levels = [1.15, 6.35, -1.15, -6.35];
    for (let i = 0; i < 8; i++) actions.set_pin(i, 1.32, levels[i % 4] ?? 0);
    actions.retrain();
    editor.mode = "pins";
    camera.home(true);
    await shot("extreme", 1408, 840);
    for (const [w, h] of [[768, 448], [384, 844], [768, 320]] as const) {
      await probeSupports(w, h, target(w, h), program, renderer);
    }
    await device.queue.onSubmittedWorkDone();
  } finally {
    surface.dispose();
    renderer.dispose();
    renderer.dispose();
    program.dispose();
    const stats = guard.getStats();
    guard.dispose();
    await video?.close();
    console.log(stats);
    assert.equal(stats.liveBuffers, 0);
    assert.equal(stats.liveTextures, 0);
    assert.equal(stats.msaaStoreViolations, 0);
  }
}
