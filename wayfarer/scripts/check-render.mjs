// Replay the split dome and the moving cloud deck at the diagnostic movie resolution.
import assert from "node:assert/strict";
import { openDawn } from "./qa-dawn.mjs";

const width = 960, height = 540;
const dawn = await openDawn(width, height);
const { prog, show, view, pixels } = dawn;
const { Flight: f, Helm, Bodies, Patches } = prog.tables;
const { actions } = prog;
const dt = 1 / 120;

function aim(degrees) {
  const n = f.normal, t = f.tangent;
  const a = degrees * Math.PI / 180;
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3, k = (i + 2) % 3;
    f.forward[i] = t[i] * Math.cos(a) + n[i] * Math.sin(a);
    f.up[i] = n[i] * Math.cos(a) - t[i] * Math.sin(a);
    f.right[i] = t[j] * n[k] - t[k] * n[j];
  }
}

function draw() {
  f.aspect[0] = width / height;
  f.view_h[0] = height;
  show.frame(view, dt);
}

async function water() {
  actions.visit(0, 0, 0, 0);
  assert(f.seabed[0] < -0.05 && f.height[0] > f.wave_h[0]);
  actions.take_control();
  Helm.throttle[0] = f.speed[0] = 0;
  for (const sub of [0.25, 0.5, 0.75, 1]) {
    // Invert the physical smoothstep across the four-metre canopy band.
    const depth = sub === 1 ? 0.04 : 0.004 * Math.sin(Math.asin(2 * sub - 1) / 3);
    for (const pitch of [0, 90, -75]) {
      f.height[0] = f.wave_h[0] - depth;
      aim(pitch);
      actions.step(0);
      const elevation = f.normal.reduce((s, n, i) => s + n * f.forward[i], 0);
      assert(Math.abs(elevation - Math.sin(pitch * Math.PI / 180)) < 0.0001);
      assert(Math.abs(f.submerged[0] - sub) < 0.0001);
      do { draw(); } while (!show.arrival.ready);
      const data = await pixels();
      let black = 0, cyan = 0, bed = 0, texture = 0, center = 0, ring = 0, inner = 0, outer = 0;
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const r = data[i], g = data[i + 1], b = data[i + 2];
        if (Math.max(r, g, b) < 8) black++;
        if (g > 161 && b > 166 && g - r > 21) cyan++;
        if (x > width / 4 && x < 3 * width / 4 && y > 0.73 * height && y < 0.94 * height) {
          bed++;
          texture += Math.abs(g - data[i + 17]);
        }
        if (pitch === 90 && sub === 1) {
          const tangent = Math.hypot(x - width / 2, y - height / 2) * 2 / (height * f.focal[0]);
          if (tangent < 0.75) { center += g; inner++; }
          if (tangent > 1.4) { ring += g; outer++; }
        }
      }
      const contrast = inner && outer ? center / inner - ring / outer : undefined;
      const wash = cyan / (width * height);
      console.log({ sub, pitch, black, wash, texture: texture / bed, ...(inner && { contrast }) });
      assert.equal(black, 0, "Black waterline void");
      assert(wash < 0.12, "Cyan washout");
      if (pitch <= 0) assert(texture / bed > 1, "Uniform underwater wall or missing seabed");
      if (pitch === 90 && sub === 1) assert(contrast > 22, "Lost Snell window against internal reflection");
    }
  }
}

async function descent() {
  actions.visit(0, 0, 0, 0);
  const start = Bodies.radius[0] * 4.6;
  f.height[0] = start;
  actions.take_control();
  Helm.thrust[0] = Helm.boost[0] = 1;
  aim(-78);
  for (let i = 0; i < 4; i++) { actions.step(dt); draw(); }
  let tears = 0, bright = 0, temporal = 0;
  for (let frame = 0; frame <= 100; frame++) {
    f.height[0] = start * (0.3 / start) ** (frame / 179);
    aim(-75);
    actions.step(dt);
    draw();
    if (frame < 94) continue;
    assert(show.active.march);
    if (show.active.temporal) temporal++;
    const data = await pixels();
    // The right bank is lit fog. Check for a narrow dip between bright
    // pixels. Require half the contrast within one pixel on both sides
    // to distinguish a missing sample from a broad valley in the terrain.
    const dips = [];
    for (let y = 3; y < height - 3; y++) for (let x = 576; x < width - 3; x++) {
      const i = 4 * (y * width + x) + 1;
      const across = Math.min(data[i - 12], data[i + 12]);
      const along = Math.min(data[i - 12 * width], data[i + 12 * width]);
      const surround = Math.max(across, along);
      if (surround > 150) {
        bright++;
        const g = data[i];
        if ((across - g >= 38 && Math.min(data[i - 4], data[i + 4]) - g >= 19) ||
            (along - g >= 38 && Math.min(data[i - 4 * width], data[i + 4 * width]) - g >= 19)) {
          dips.push([i, g]);
        }
      }
    }
    if (dips.length > 0) {
      // Distinguish a real static terrain crease from a temporal reprojection tear.
      for (let k = 0; k < 6; k++) show.frame(view, 0);
      const ref = await pixels();
      for (const [i, g] of dips) {
        if (ref[i] - g >= 10) tears++;
      }
    }
  }
  console.log("Cloud deck frames 94–100", { bright, tears, temporal });
  assert(bright > 300000 && temporal > 0, "Did not cross a lit, reprojected cloud bank");
  assert.equal(tears, 0);
}

function refinement() {
  actions.reset();
  let peak = 0, poses = 0;
  for (const radius of [36, 95, 96, 130, 210, 295, 375]) {
    Bodies.radius[0] = radius;
    for (const u of [0, 0.09375, 0.5, 1]) for (const v of [0, 0.5, 0.97, 1]) {
      const norm = Math.hypot(1, u, v);
      f.normal.set([1 / norm, u / norm, v / norm]);
      f.forward.set(f.normal.map(x => -x));
      const split = new Set();
      for (const h of [72, 54, 36, 24, 18, 16, 14, 12, 9, 6, 5.1, 5, 4, 2, 1, 0.2]) {
        f.height[0] = h;
        actions.update_patches();
        poses++;
        peak = Math.max(peak, Patches.len);
        assert(Patches.len > 0 && Patches.len < 950, "Patch atlas pressure");
        // The horizon contracts on descent. Only test tiles still present.
        // Every ancestor of an emitted leaf must remain split if visible.
        for (let i = 0; i < Patches.len; i++) {
          const code = Patches.morton[i], lod = Patches.lod[i];
          assert(!split.has(code * 16 + lod), "Coarsened a visible tile at " + h + " km");
          for (let level = 0; level < lod; level++) {
            const prefix = code & (-1 << (24 - 2 * level));
            split.add(prefix * 16 + level);
          }
        }
      }
    }
  }
  console.log("Monotone descent", { peak, poses });
}

try {
  await water();
  await descent();
  refinement();
} finally {
  const leaks = await dawn.close();
  assert.deepEqual(dawn.gpuErrors, []);
  assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0]);
}
