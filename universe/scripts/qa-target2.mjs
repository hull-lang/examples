// Freeze real camera poses. No replacements for planetary DNA,
// ephemeris, relief, weather, lights, exposure or shader outputs.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { openDawn } from "./qa-dawn.mjs";
import { root } from "./load-engine.mjs";

const shots = [
  { name: "01-meridian-fjord", x: 0, slot: 0 },
  { name: "02-shoreline-closeup", x: 0, slot: 0, normal: [0.60827, 0.7371, -0.29442],
    heading: [0.56895, -0.66355, -0.48579], along: -0.019, right: -0.009, yaw: -0.25, pitch: -0.27, height: 0.015 },
  { name: "03-alpine-glacier", x: 0, slot: 1, normal: [0.82276, 0.24118, -0.51468],
    heading: [-0.03444, 0.925, 0.3784], along: -0.032, pitch: -0.035, height: 0.851 },
  { name: "04-canyon-dunes", x: 3132, slot: 0, normal: [0.2412, 0.97047, -0.00354],
    heading: [0.78088, -0.19191, 0.59447], pitch: -0.12, height: 0.041 },
  { name: "05-volcanic-caldera", x: 0, slot: 2, pitch: -0.26, height: 0.76 },
  { name: "06-methane-titan", x: -237, slot: 5, pitch: -0.084, height: 0.18 },
  { name: "07-airless-moon", x: 0, slot: 11, normal: [-0.24292, -0.50457, -0.82849],
    heading: [0.94297, 0.07753, -0.32371], along: -1.3, yaw: -0.22, pitch: -0.083, height: 2.35 },
  { name: "08-twilight-binary", x: -9180, slot: 0, normal: [-0.06812, -0.99357, -0.0904],
    heading: [-0.20301, -0.07491, 0.97631], yaw: -0.16, pitch: -0.075, height: 0.4941 },
  { name: "09-orbital-continent", x: 3998, slot: 1, normal: [-0.95397, 0.21667, -0.20736], orbit: 1.16 },
  { name: "10-descent-transition", x: 3998, slot: 1, normal: [-0.95397, 0.21667, -0.20736],
    heading: [0.14909, -0.25732, -0.95476], right: -25, yaw: -0.62, pitch: -0.74, height: 18 },
  { name: "11-ringed-giant", x: 1118, slot: 5, normal: [-0.37, 0.68, 0.63], orbit: 3.062 },
  { name: "12-archipelago-storm", x: -3436, slot: 1, normal: [-0.15632758, 0.18803418, 0.9696416],
    heading: [0.96585, 0.23487, 0.1094], yaw: 0.144, pitch: -0.118, height: 0.0019, time: 2.25 },
];

const cliff = {
  x: 0, slot: 0, normal: [0.60308719, 0.74720344, -0.27923622],
  heading: [0.27123886, -0.15720169, -0.94958782],
};
const stellar = [
  { ...cliff, name: "01-canyon-sun-blocked", pitch: 0.62, height: 0.012 },
  { ...cliff, name: "02-underwater-cliff-shadow", pitch: 1.02, height: -0.021 },
  { name: "03-blue-supergiant", x: 27, slot: 24, normal: [0.8, 0.2, 0.54], orbit: 1.8, cls: 6 },
  { name: "04-red-giant", x: 1, slot: 24, normal: [0.8, 0.2, 0.54], orbit: 1.87, cls: 7 },
  { name: "05-white-dwarf-pulsar", x: 6205, slot: 24, normal: [0.73955, 0, 0.67311], orbit: 13.44, cls: 8, pair: true },
  { name: "06-deep-space-starfield", x: 0, slot: 0, normal: [0, 1, 0], heading: [0, 0, 1], pitch: 0.08, height: 100000 },
];

const vec = (table, i = 0) => Array.from(table.slice(4 * i, 4 * i + 3));
const unit = v => v.map(x => x / Math.hypot(...v));
const add = (a, b, factor) => a.map((v, i) => v + b[i] * factor);
const cross = ([a, b, c], [x, y, z]) => [b * z - c * y, c * x - a * z, a * y - b * x];
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);

function pose({ actions, tables: { Bodies: b, Flight: f, Helm, System } }, shot) {
  actions.visit(shot.x, 0, 0, shot.slot);
  f.photo[0] = 1;
  if (shot.height === undefined && !shot.orbit) return;
  const radius = b.radius[shot.slot];
  const heading = shot.heading ?? vec(f.tangent);
  let n = unit(shot.normal ?? vec(f.normal));
  n = unit(add(n, heading, (shot.along ?? 0) / radius));
  n = unit(add(n, cross(heading, n), (shot.right ?? 0) / radius));
  const east = unit(cross(heading, n));
  const t = unit(add(cross(n, east), east, Math.tan(shot.yaw ?? 0)));
  if (shot.cls !== undefined) assert.equal(System.spectral[0], shot.cls);
  let forward = shot.orbit ? n.map(x => -x) : unit(add(t, n, Math.tan(shot.pitch)));
  if (shot.pair) {
    assert.equal(System.star_count[0], 2);
    assert.equal(System.spectral2[0], 9);
    forward = unit(add(forward, vec(b.pos, 25), 0.5 / ((1 + shot.orbit) * radius)));
  }
  const up = shot.orbit ? vec(b.pole, shot.slot) : n;
  const right = unit(cross(forward, up));
  actions.take_control();
  Helm.throttle[0] = f.speed[0] = f.side_speed[0] = 0;
  f.normal.set(n);
  f.remainder.fill(0);
  f.shadow_anchor.set(n);
  f.tangent.set(t);
  f.forward.set(forward);
  f.right.set(right);
  f.up.set(cross(right, forward));
  f.height[0] = shot.height ?? shot.orbit * radius;
  f.time[0] = shot.time ?? 0;
  if (shot.height < 0) f.submerged[0] = 1;
  actions.step(0);
  if (shot.normal === cliff.normal) {
    const sun = vec(f.sun);
    assert(dot(n, sun) > 0);
    // Check the actual height field independently of the visibility flags.
    // At depth the atmospheric segment starts at the water surface.
    const eye = n.map(x => x * (radius + Math.max(0, f.height[0])));
    let blocked = false;
    for (let metres = 1; metres <= 500; metres++) {
      const p = add(eye, sun, metres / 1000);
      if (radius + actions.surface_height(shot.slot, ...unit(p)) > Math.hypot(...p)) {
        blocked = true;
        break;
      }
    }
    assert(blocked, "Cliff must intersect the solar sightline");
    assert.equal(f.sun_visible[0], 0);
    assert.equal(f.companion_visible[0], 0);
    assert.equal(f.submerged[0], Number(shot.height < 0));
  }
  assert.equal(f.home[0], shot.slot);
  assert(f.altitude[0] > 0);
}

const extra = process.argv.includes("--stellar");
const folder = join(root, extra ? "qa/target2b" : "qa/target2");
mkdirSync(folder, { recursive: true });
const selected = process.argv.slice(2).filter(arg => arg !== "--stellar");
const captures = (extra ? stellar : shots).filter(s => !selected.length || selected.includes(s.name.slice(0, 2)));
assert(captures.length > 0);
const dawn = await openDawn(1600, 900);
const { prog, show, view, pixels, gpuErrors } = dawn;
const { Flight: f, Patches } = prog.tables;
try {
  for (const shot of captures) {
    pose(prog, shot);
    do { show.frame(view, 0); } while (!show.arrival.ready);
    assert.equal(show.arrival.patchCount, Patches.len);
    show.frame(view, 0);
    assert(!show.active.materials && !show.active.optics, "Repeated planet bake");
    const input = await pixels();
    assert.equal(input.length, 1600 * 900 * 4);
    show.frame(view, 0);
    const repeat = await pixels();
    if (!input.equals(repeat)) {
      let count = 0, peak = 0;
      for (let i = 0; i < input.length; i++) {
        if (input[i] === repeat[i]) continue;
        count++;
        peak = Math.max(peak, Math.abs(input[i] - repeat[i]));
      }
      assert.fail(`Frozen frame changed on ${shot.name}, ${count} channels, peak delta ${peak}`);
    }
    const file = join(folder, shot.name + ".png");
    execFileSync("ffmpeg", [
      "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1600x900",
      "-i", "pipe:0", "-pix_fmt", "rgb24", "-frames:v", "1", file,
    ], { input });
    console.log(shot.name, "h", f.height[0].toFixed(4), "bed", f.seabed[0].toFixed(4),
      "sun", dot(vec(f.normal), vec(f.sun)).toFixed(3), "tiles", Patches.len);
  }
} finally {
  const stats = await dawn.close();
  const leaks = [stats.liveTextures, stats.liveBuffers, stats.msaaStoreViolations];
  console.log("GPU errors", gpuErrors.length, "leaks", leaks);
  assert.deepEqual(gpuErrors, []);
  assert.deepEqual(leaks, [0, 0, 0]);
}
