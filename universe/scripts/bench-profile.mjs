// Reusable Retina + WGSL cost profiler and A/B diff reporter for Universe.
//
// Usage:
//   node ../scripts/run-hull.mjs node scripts/bench-profile.mjs --out=qa/profile-t1.json
//   node scripts/bench-profile.mjs --compare qa/profile-t0.json qa/profile-t1.json
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { checkBundle } from "./check-bundle.mjs";
import { openDawn, measureFrames } from "./qa-dawn.mjs";
import { root } from "./load-engine.mjs";

const args = process.argv.slice(2);
const cmpIdx = args.indexOf("--compare");
if (cmpIdx !== -1) {
  const aPath = args[cmpIdx + 1];
  const bPath = args[cmpIdx + 2];
  assert(aPath && bPath, "Usage: --compare <before.json> <after.json>");
  const a = JSON.parse(readFileSync(aPath, "utf8"));
  const b = JSON.parse(readFileSync(bPath, "utf8"));
  console.log(`\n=== A/B PROFILE DIFF: ${aPath} -> ${bPath} ===`);
  console.log(`Bundle:   JS gz ${a.bundle.jsGzip} -> ${b.bundle.jsGzip} (${b.bundle.jsGzip - a.bundle.jsGzip} B) | Full gz ${a.bundle.fullGzip} -> ${b.bundle.fullGzip} (${b.bundle.fullGzip - a.bundle.fullGzip} B) | scene.wgsl ${a.bundle.sceneLines} -> ${b.bundle.sceneLines} LOC`);
  console.log(`WGSL:     max scalars ${a.wgsl.maxScalars} -> ${b.wgsl.maxScalars} | max frag taps ${a.wgsl.maxFragTaps} -> ${b.wgsl.maxFragTaps} | diags ${a.wgsl.diagnostics} -> ${b.wgsl.diagnostics}`);
  console.log("\nScene (size)                  | GPU p95 (ms)      | Scene p95 (ms)    | Delta");
  console.log("------------------------------+-------------------+-------------------+---------");
  const byKey = new Map(b.scenes.map(r => [`${r.shot}@${r.size}`, r]));
  assert.equal(byKey.size, a.scenes.length);
  for (const r of a.scenes) {
    const key = `${r.shot}@${r.size}`;
    const n = byKey.get(key);
    assert(n, "Missing comparison for " + key);
    const d = n.gpuP95Ms - r.gpuP95Ms;
    const pct = r.gpuP95Ms > 0 ? ((d / r.gpuP95Ms) * 100).toFixed(1) : "0.0";
    console.log(
      `${key.padEnd(29)} | ${r.gpuP95Ms.toFixed(2).padStart(6)} -> ${n.gpuP95Ms.toFixed(2).padStart(6)} | ` +
      `${(r.passP95Ms.scene ?? 0).toFixed(2).padStart(6)} -> ${(n.passP95Ms.scene ?? 0).toFixed(2).padStart(6)} | ` +
      `${d >= 0 ? "+" : ""}${d.toFixed(2)} ms (${pct}%)`
    );
  }
  process.exit(0);
}

const outArg = args.find(a => a.startsWith("--out="));
const outPath = outArg ? outArg.slice("--out=".length) : join(root, "qa/profile-latest.json");
const samples = Number(args.find(a => a.startsWith("--samples="))?.slice("--samples=".length) ?? "45");
assert(Number.isSafeInteger(samples) && samples > 0);

function parseWgslCosts() {
  const hullBin = process.env.HULL_BIN;
  assert(hullBin, "Run via node ../scripts/run-hull.mjs");
  const raw = execFileSync(hullBin, ["check", "--wgsl", "--json", join(root, "src/shaders")], { encoding: "utf8" });
  const parsed = JSON.parse(raw);
  const files = Array.isArray(parsed) ? parsed : (parsed.files || [parsed]);
  let diagnostics = 0;
  let maxScalars = 0;
  let maxFragTaps = 0;
  const topCompute = [];
  const topFrag = [];
  for (const f of files) {
    assert(f.ok && Array.isArray(f.diagnostics), "Invalid WGSL report for " + f.file);
    diagnostics += f.diagnostics.length;
    const kernels = f.entry_point_list.filter(e => e.stage === "compute");
    assert.equal(f.compute_costs.length, kernels.length, "Missing WGSL compute costs for " + f.file);
    for (const c of f.compute_costs) {
      const s = c.peak_live_scalars;
      assert(Number.isInteger(s) && s >= 0 && s <= 64, c.name + " live scalars: " + s);
      if (s > maxScalars) maxScalars = s;
      topCompute.push({
        file: f.file || f.path,
        entry: c.name,
        fn: c.peak_fn ?? c.name,
        line: c.peak_line ?? 0,
        scalars: s,
        vars: (c.peak_live_vars || []).slice(0, 6),
      });
    }
    for (const c of f.frag_costs || []) {
      const t = c.total_taps ?? 0;
      if (t > maxFragTaps) maxFragTaps = t;
      topFrag.push({
        file: f.file || f.path,
        entry: c.name,
        unconditional: c.unconditional_taps ?? 0,
        total: t,
      });
    }
  }
  topCompute.sort((a, b) => b.scalars - a.scalars);
  topFrag.sort((a, b) => b.total - a.total);
  return { diagnostics, maxScalars, maxFragTaps, topCompute: topCompute.slice(0, 10), topFrag: topFrag.slice(0, 10) };
}

const wgsl = parseWgslCosts();
assert.equal(wgsl.diagnostics, 0, `WGSL check reported ${wgsl.diagnostics} diagnostics`);
const bundle = checkBundle();
assert(wgsl.maxScalars > 0 && wgsl.maxScalars <= 64, `WGSL peak live scalars: ${wgsl.maxScalars}`);

const dt = 1 / 120;
const scenes = [];
const dawn = await openDawn(1600, 900);
let leaks;
try {
  const { actions } = dawn.prog;
  const presets = [
    {
      name: "surface-canyon",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(0, 0, 0, 0);
        actions.toggle_tour();
        for (let i = 0; i < 60; i++) actions.step(dt);
      },
    },
    {
      name: "underwater-reef",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(0, 0, 0, 0);
        actions.dive_ocean();
        for (let i = 0; i < 520; i++) actions.step(dt);
      },
    },
    {
      name: "atmosphere-ascent",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(0, 0, 0, 0);
        actions.orbit_land();
        for (let i = 0; i < 1650; i++) actions.step(dt);
      },
    },
    {
      name: "orbit-rings",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(0, 0, 0, 3);
        for (let i = 0; i < 90; i++) actions.step(dt);
      },
    },
    {
      name: "galaxy-map",
      setup: () => {
        actions.visit(0, 0, 0, 0);
        actions.set_map_open(1);
        for (let i = 0; i < 30; i++) actions.step(dt);
      },
    },
    {
      name: "storm-rain-ocean",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(-237, 0, 0, 5);
        actions.toggle_tour();
        for (let i = 0; i < 60; i++) actions.step(dt);
      },
    },
    {
      name: "lava-caldera",
      setup: () => {
        actions.set_map_open(0);
        actions.visit(0, 0, 0, 2);
        actions.toggle_tour();
        for (let i = 0; i < 60; i++) actions.step(dt);
      },
    },
  ];
  for (const [w, h] of [[1600, 900], [3456, 2234]]) {
    dawn.resize(w, h);
    for (const p of presets) {
      p.setup();
      // Warmup 6 frames so cold arrival staging completes before steady measurement.
      for (let i = 0; i < 6; i++) {
        actions.step(dt);
        dawn.show.frame(dawn.view, dt);
      }
      await dawn.device.queue.onSubmittedWorkDone();
      const row = await measureFrames(dawn, p.name, samples, () => {
        actions.step(dt);
        dawn.show.frame(dawn.view, dt);
      }, 1);
      scenes.push(row);
      const topPasses = Object.entries(row.passP95Ms || {})
        .filter(([, v]) => v > 0.15)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5)
        .map(([k, v]) => `${k}:${v.toFixed(2)}`)
        .join(" ");
      console.log(`${p.name.padEnd(18)} ${row.size.padEnd(10)} gpuP95=${row.gpuP95Ms.toFixed(2)}ms scene=${(row.passP95Ms.scene ?? 0).toFixed(2)}ms | ${topPasses}`);
    }
  }
} finally {
  leaks = await dawn.close();
  assert.deepEqual(dawn.gpuErrors, [], `GPU errors: ${dawn.gpuErrors.join("; ")}`);
  assert.deepEqual([leaks.liveTextures, leaks.liveBuffers, leaks.msaaStoreViolations], [0, 0, 0], `Leaks: ${JSON.stringify(leaks)}`);
}

const report = {
  timestamp: new Date().toISOString(),
  msaa: dawn.show.quality.samples,
  gpuErrors: dawn.gpuErrors,
  leaks,
  bundle,
  wgsl,
  scenes,
};
mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, JSON.stringify(report, null, 2) + "\n");
console.log(`\nSaved profile -> ${outPath} (fullGzip=${bundle.fullGzip} B, sceneLines=${bundle.sceneLines}, maxScalars=${wgsl.maxScalars})`);
assert.deepEqual(scenes.flatMap(row => row.failures), []);
