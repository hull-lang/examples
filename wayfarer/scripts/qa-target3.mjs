import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { JSDOM } from "jsdom";
import { root } from "./load-engine.mjs";
import { openDawn } from "./qa-dawn.mjs";

const folder = join(root, "qa/target3");
mkdirSync(folder, { recursive: true });
const dawn = await openDawn(1600, 900);
const { prog: { actions, tables: { MapState: map, ChartNodes: nodes, Flight } }, show, view, pixels } = dawn;
async function frame() {
  show.frame(view, 0);
  return pixels();
}
async function capture(name) {
  const input = await frame();
  assert(input.equals(await frame()), "Frozen frame changed on " + name);
  execFileSync("ffmpeg", [
    "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "1600x900",
    "-i", "pipe:0", "-pix_fmt", "rgb24", "-frames:v", "1", join(folder, name + ".png"),
  ], { input });
  console.log(name, nodes.len);
  return input;
}

try {
  const { window } = new JSDOM();
  const { document } = window;
  Object.assign(globalThis, { window, document, location: window.location });
  const controller = new window.AbortController();
  const controls = dawn.engine.connectControls(dawn.prog, document.createElement("canvas"),
    controller.signal, assert.fail, assert.fail, () => {});
  actions.set_map_open(1);
  assert.equal(map.lens[0], 0);
  let eligible = 0;
  for (let i = 0; i < nodes.len; i++) {
    const field = actions.galactic_field(nodes.sx[i], nodes.sy[i], nodes.sz[i]);
    assert.equal(nodes.flags[i] & 1, Number(field >= Math.fround(0.72)));
    eligible += nodes.flags[i] & 1;
  }
  assert(eligible > 0 && eligible < nodes.len);
  const base = await capture("01-map-default-3quarter");
  assert(controls.likeCurrentWorld());
  assert.equal(controls.getScoutMatch(), 1);
  controller.abort();
  window.close();
  assert(base.equals(await frame()), "Scout altered True Color");
  map.lens[0] = 2;
  assert(!base.equals(await frame()), "Scout failed to brighten matches");
  map.lens[0] = 1;
  assert(!base.equals(await capture("04-map-biosphere-lens")));
  Flight.photo[0] = 1;
  const photo = await frame();
  for (const lens of [0, 2]) {
    map.lens[0] = lens;
    assert(photo.equals(await frame()), "Lens visible in photo mode");
  }
  Flight.photo[0] = 0;
  map.lens[0] = 0;
  actions.move_chart(17, 12.1, 18);
  map.yaw[0] = -Math.PI / 4;
  map.pitch[0] = 0;
  map.zoom[0] = 0.45;
  await capture("02-map-edge-on");
  actions.set_map_open(1);
  map.yaw[0] = 0.55;
  map.pitch[0] = 0.34;
  map.zoom[0] = 2.6;
  const pulsar = Array.from({ length: nodes.len }, (_, i) => i)
    .filter(i => actions.star_class(nodes.star[i]) === 9)
    .sort((a, b) => Math.hypot(nodes.sx[a], nodes.sy[a], nodes.sz[a]) - Math.hypot(nodes.sx[b], nodes.sy[b], nodes.sz[b]))[0];
  assert(pulsar > 0);
  map.selected_idx[0] = pulsar;
  console.log("Pulsar", nodes.sx[pulsar], nodes.sy[pulsar], nodes.sz[pulsar]);
  await capture("03-map-zoomed-cluster");
} finally {
  const stats = await dawn.close();
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual([stats.liveTextures, stats.liveBuffers, stats.msaaStoreViolations], [0, 0, 0]);
}
