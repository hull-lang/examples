// Three deterministic flight frames through the production Dawn render graph.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { out } from "./load-engine.mjs";
import { openDawn } from "./qa-dawn.mjs";

const folder = join(out, "pass8b");
mkdirSync(folder, { recursive: true });
const width = 1600, height = 900, dt = 1 / 120;
const dawn = await openDawn(width, height, { parity: process.argv.includes("--parity") });
const { show, prog, gpuErrors } = dawn;
const { actions, tables: { Flight: f, Helm: h, Bodies: b } } = prog;
const unit = v => v.map(x => x / Math.hypot(...v));
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function project(j) {
  const v = [0, 1, 2].map(k => b.pos[j * 4 + k] - b.pos[f.home[0] * 4 + k]
    - f.normal[k] * (b.radius[f.home[0]] + f.height[0]));
  const depth = dot(v, f.forward);
  const scale = 0.5 * height * f.focal[0] / depth;
  // The projected limb of an off-axis sphere is centred a little
  // farther from screen centre than the ray through its centre.
  const limb = scale / (1 - (b.radius[j] / depth) ** 2);
  return { x: width / 2 + dot(v, f.right) * limb, y: height / 2 - dot(v, f.up) * limb, radius: b.radius[j] * scale };
}

async function capture(name) {
  do { show.frame(dawn.view, dt); } while (!show.arrival.ready);
  const pixels = await dawn.pixels();
  assert.deepEqual(gpuErrors, []);
  execFileSync("ffmpeg", [
    "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
    "-s", width + "x" + height, "-i", "pipe:0", "-pix_fmt", "rgb24", "-frames:v", "1", join(folder, name + ".png"),
  ], { input: pixels });
  console.log(name, { time: f.time[0], height: f.height[0], speed: f.speed[0], focal: f.focal[0] });
  return pixels;
}

try {
  // Frame both members of a real red dwarf / G-star pair.
  actions.visit(117, 0, 0, 24);
  const { System } = prog.tables;
  assert.equal(System.star_count[0], 2);
  assert.equal(System.spectral[0], 0);
  assert.equal(System.spectral2[0], 2);
  actions.take_control();
  f.normal.set([0, 1, 0]);
  f.height[0] = 6400 - b.radius[24];
  f.forward.set(unit([System.sun2_pos[0], System.sun2_pos[1] - 12800, System.sun2_pos[2]]));
  f.up.set([0, 0, -1]);
  f.speed[0] = h.throttle[0] = 0;
  f.photo[0] = 1;
  actions.step(0);
  const dark = await capture("dark-space-binary");
  // Trace four red-channel contours per star. A square has a distinct
  // fourth angular harmonic, unlike perspective elongation or displacement.
  for (const j of [24, 25]) {
    const { x, y, radius } = project(j);
    for (const threshold of [160, 100, 65, 45]) {
      let sum = 0, cosine = 0, sine = 0;
      for (let degree = 0; degree < 360; degree++) {
        const angle = degree * Math.PI / 180;
        const dx = Math.cos(angle), dy = Math.sin(angle);
        let r = Math.floor(radius);
        while (dark[4 * (Math.floor(x + dx * r) + width * Math.floor(y + dy * r))] >= threshold) {
          r++;
          assert(r < Math.min(x, y, width - x, height - y), "Halo reaches frame edge");
        }
        sum += r;
        cosine += r * Math.cos(4 * angle);
        sine += r * Math.sin(4 * angle);
      }
      const fourth = 2 * Math.hypot(cosine, sine) / sum;
      console.log("Star", j, "red", threshold, "mean radius", (sum / 360).toFixed(1), "fourth harmonic", (100 * fourth).toFixed(2) + "%");
      assert(sum / 360 > radius + 15, "Missing outer halo");
      assert(fourth < 0.006, "Box-shaped halo on star " + j);
    }
  }
  // Launch from the normal stellar skim, without teleporting the camera
  // or overriding speed, headings or any of the optical controls.
  f.photo[0] = 0;
  actions.visit(1712, 0, 0, 24);
  actions.lock_body(5);
  h.thrust[0] = h.boost[0] = 1;
  f.photo[0] = 1;
  for (let k = 0; k < 240; k++) actions.step(dt);
  assert.equal(f.lock_slot[0], 5);
  assert.equal(h.drive[0] + f.warp[0], 0);
  assert(f.speed[0] > 299792.46 && f.cruise_pulse[0] > 0);
  assert(f.supercruise[0] > 0.3 && f.warp_phase[0] > 0);
  const cruise = await capture("in-system-supercruise");
  const point = project(5);
  const start = 4 * (Math.floor(point.x) + width * Math.floor(point.y));
  const rgb = cruise.subarray(start, start + 3);
  console.log("Glint", point, "RGB", [...rgb], "supercruise", f.supercruise[0]);
  assert(point.radius < 1 && Math.min(...rgb) > 200, "Missing subpixel planet glint");
  assert(show.active.particles);

  actions.visit(0, 0, 0, 0);
  f.photo[0] = 0;
  actions.toggle_tour();
  show.frame(dawn.view, dt);
  for (let k = 1; k <= 60; k++) {
    actions.step(dt);
    if (k > 36 && k % 2 === 0) show.frame(dawn.view, 2 * dt);
  }
  await capture("1-surface-canyon");
} finally {
  const leaks = await dawn.close();
  console.log({ gpuErrors, leaks });
  assert.deepEqual(gpuErrors, []);
  assert.deepEqual([leaks.liveBuffers, leaks.liveTextures, leaks.msaaStoreViolations], [0, 0, 0]);
}
