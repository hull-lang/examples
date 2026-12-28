import assert from "node:assert/strict";
import { pickSupport } from "../src/host/picking";
import type { GameRenderer } from "../src/render/renderer";
import type { HullProgram } from "../src/sim/step.hull?wasm";

type Surface = { draw(dt: number): void; copy(): Promise<Uint8Array>; dispose(): void };

export async function probeSupports(
  width: number, height: number, test: Surface, { actions, tables }: HullProgram, { editor, camera }: GameRenderer,
) {
  const { Lab } = tables;
  let probes = 0, leastVisible = 1;
  editor.hover = null;
  camera.home(true);
  try {
    for (const gap of [16, 20, 26, 34, 38, 42, 60, 72]) for (const rise of [-5, 0, 5]) {
      actions.set_canyon(gap, rise, 4);
      actions.clear_supports();
      for (let i = 0; i < 3; i++) {
        const t = (i + 1) * 0.25;
        actions.set_pillar(i, gap * (t - 0.5), t * rise - (i + 1) * 1.83);
      }
      for (const inset of [0.1, 1.38]) {
        const depths = [1.15, 6.35, -1.15, -6.35];
        for (let i = 0; i < 8; i++) actions.set_pin(i, inset, depths[i % 4] ?? 0);
        actions.retrain();
        for (const mode of ["pins", "pillars"] as const) {
          editor.mode = mode;
          const pins = mode === "pins";
          const column = pins ? Lab.depth : Lab.pier_depth;
          test.draw(0);
          const visible = await test.copy();
          for (let slot = 0; slot < column.length; slot++) {
            const depth = column[slot] ?? 0;
            const description = JSON.stringify({ width, height, gap, rise, inset, mode, slot, depth });
            const t = Lab.pier_t[slot] ?? 0;
            const x = pins ? (gap / 2 + inset) * (slot < 4 ? -1 : 1) : gap * (t - 0.5);
            const y = (pins ? (slot < 4 ? 0 : rise) : t * rise) - depth;
            const m = camera.vp;
            const clip = (i: number) => (m[i] ?? 0) * x + (m[i + 4] ?? 0) * y
              + (m[i + 8] ?? 0) * 2.21 + (m[i + 12] ?? 0);
            const point = { x: clip(0) / clip(3), y: clip(1) / clip(3) };
            for (const radius of [0, 28 / height]) {
              const hit = pickSupport(camera, Lab, mode, point, radius);
              assert.equal(hit?.kind, pins ? "pin" : "pillar", description);
              assert.equal(hit?.slot, slot, description);
            }

            // Isolate the model by suppressing one support for a single
            // render at fixed camera and time. No physics tick sees the edit.
            column[slot] = 0;
            test.draw(0);
            column[slot] = depth;
            const hidden = await test.copy();
            const px = (point.x + 1) * width / 2, py = (1 - point.y) * height / 2;
            const r = Math.max(2, 0.47 * height * (m[5] ?? 0) / (2 * clip(3)));
            assert(px > r && px < width - r && py > r && py < height - r, description);
            let total = 0, changed = 0;
            for (let dy = -Math.floor(r); dy <= r; dy++) for (let dx = -Math.floor(r); dx <= r; dx++) {
              if (dx * dx + dy * dy > r * r) continue;
              const pixel = 4 * ((Math.floor(py) + dy) * width + Math.floor(px) + dx);
              let delta = 0;
              for (let k = pixel; k < pixel + 3; k++) delta += Math.abs((visible[k] ?? 0) - (hidden[k] ?? 0));
              total++;
              if (delta > 35) changed++;
            }
            assert(changed / total > 0.55, description + " visible " + changed + "/" + total);
            leastVisible = Math.min(leastVisible, changed / total);
            probes++;
          }
        }
      }
    }
    console.log("Support picking and visibility", { width, height, probes, leastVisible });
  } finally {
    test.dispose();
  }
}
