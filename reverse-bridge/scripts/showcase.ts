import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { applySupports, terrains } from "../src/host/terrains";
import type { HullProgram } from "../src/sim/step.hull?wasm";
import type { GameRenderer } from "../src/render/renderer";

export function clip(name: string) {
  if (!process.argv.includes("--clip")) return null;
  const video = spawn("ffmpeg", [
    "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1408x840",
    "-r", "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "fast",
    "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", ".vqa/" + name + ".mp4",
  ], { stdio: ["pipe", "ignore", "inherit"] });
  const done = once(video, "close");
  return {
    async write(pixels: Uint8Array) {
      if (!video.stdin.write(pixels)) await once(video.stdin, "drain");
    },
    async close() {
      if (!video.stdin.writableEnded) video.stdin.end();
      assert.equal((await done)[0], 0, "Video encoding failed");
    },
  };
}

type Surface = { draw(dt: number): void; copy(name?: string): Promise<Uint8Array> };

// Use only game inputs and camera moves. Cut past training between shots,
// then replay the actual champion on the edited gorge with the same weights.
export async function showcase(surface: Surface, program: HullProgram, renderer: GameRenderer) {
  const { actions, tables } = program;
  const { Lab, Trial, VfxSpawns } = tables;
  const { effects, camera, editor } = renderer;
  const video = clip("toolkit");
  function replay() {
    for (let i = 0; i < 12000 && Lab.stage[0] !== 2; i++) actions.step_tick();
    assert.equal(Lab.stage[0], 2);
    assert.equal(Trial.broken[0], 0);
    effects.clear();
    actions.replay();
    camera.home();
  }
  function preset(index: number) {
    const site = terrains[index];
    assert(site);
    actions.reset_game(42, 1 / 60);
    actions.set_rules(0);
    actions.set_canyon(site.gap, site.rise, site.tons);
    applySupports(program, site);
    // Move a loaded bearing under a timber viaduct. The hanging road gives
    // way and the exposed concrete cap catches the falling Hauler.
    if (index === 4) actions.set_materials(1);
    replay();
  }
  async function frame(ticks: number, name?: string) {
    for (let i = 0; i < ticks; i++) {
      actions.step_tick();
      effects.emit(VfxSpawns);
    }
    surface.draw(ticks / 60);
    if (name || video) {
      const pixels = await surface.copy(name);
      await video?.write(pixels);
    }
  }
  try {
    preset(4);
    camera.orbit(-18, 39);
    camera.zoom(0.97);
    for (let i = 0; i < 70; i++) actions.step_tick();
    for (let i = 0; i < 150; i++) {
      camera.orbit(0.49, -0.17);
      camera.zoom(0.998);
      if (i >= 58 && i < 98) {
        const slide = 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0, i - 72) / 25);
        const x = slide * 6, y = -2.4 - slide * 3.5;
        editor.mode = "pillars";
        editor.dragging = i >= 72;
        editor.hover = { kind: "pillar", slot: 1, x, y };
        if (editor.dragging) actions.set_pillar(1, x, y);
      } else {
        editor.mode = "view";
        editor.hover = null;
        editor.dragging = false;
      }
      await frame(2, i === 49 ? "viaduct-drive" : i === 84 ? "moving-pier" : i === 140 ? "on-cap" : undefined);
    }
    assert((Trial.broken[0] ?? 0) > 0 && Trial.drive[0] === 1, "Moved pier did not break the span");
    assert.equal(Trial.contacts[0], 0);
    assert(Math.abs(Number(Trial.x[0]) - 6) < 2 && Number(Trial.y[0]) > -5.9, "Hauler went through the cap");
    replay();
    camera.orbit(93, 21);
    for (let i = 0; i < 156; i++) {
      camera.orbit(-0.59, -0.07);
      await frame(4, i === 65 ? "new-supports" : undefined);
    }
    assert.equal(Trial.progress[0], 1);

    actions.reset_game(42, 1 / 60);
    actions.set_rules(0);
    actions.set_materials(1);
    replay();
    camera.zoom(0.79);
    camera.orbit(71, 8);
    for (let i = 0; i <= 110; i++) {
      camera.orbit(-0.62, 0.02);
      if (i === 48) {
        actions.set_materials(4);
        assert(VfxSpawns.vfx_id.subarray(0, VfxSpawns.len).includes(3));
        effects.emit(VfxSpawns);
      }
      if (i >= 49) camera.pan(0, -3.2, 840);
      await frame(2, i === 43 ? "wood-drive" : i === 55 ? "wood-break"
        : i === 89 ? "wood-fall" : i === 110 ? "washout" : undefined);
    }
    assert.equal(Trial.drive[0], 2);
    replay();
    camera.orbit(-20, 19);
    camera.zoom(0.93);
    for (let i = 0; i < 150; i++) {
      camera.orbit(0.63, -0.12);
      await frame(2, i === 61 ? "suspended" : undefined);
    }
    assert.equal(Trial.progress[0], 1);

    preset(5);
    camera.orbit(84, 26);
    for (let i = 0; i < 176; i++) {
      camera.orbit(-0.55, -0.1);
      await frame(4, i === 83 ? "mega-drive" : undefined);
    }
    assert.equal(Trial.progress[0], 1);
  } finally {
    await video?.close();
  }
}
