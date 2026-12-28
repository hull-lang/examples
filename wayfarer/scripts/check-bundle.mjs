// Check the exact production payload used by both the page and the profiler.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";
import { assemble, scenePath } from "./assemble-scene-wgsl.mjs";

export function checkBundle() {
  const source = readFileSync(scenePath);
  assert(source.equals(Buffer.from(assemble())), "Stale scene.wgsl. Run bun run shaders");
  const sceneLines = source.toString().trimEnd().split("\n").length;
  assert(sceneLines < 4800, "Assembled scene exceeds the line budget");

  const base = new URL("../dist/public/", import.meta.url);
  const files = readdirSync(base, { recursive: true, withFileTypes: true }).filter(f => f.isFile());
  assert(!files.some(f => f.name.endsWith(".bin")), "Unexpected binary download");
  const assets = new URL("assets/", base);
  const names = readdirSync(assets);
  const single = extension => {
    const matches = files.filter(f => f.name.endsWith(extension));
    assert.equal(matches.length, 1, "Expected one production " + extension);
    const name = matches[0].name;
    assert(names.includes(name), "Missing production asset " + name);
    return name;
  };
  const js = single(".js");
  const wgsl = single(".wgsl");
  const wasm = single(".wasm");
  const entry = readFileSync(new URL(js, assets), "utf8");
  assert(readFileSync(new URL("index.html", base), "utf8").includes("./assets/" + js), "Missing relative JS URL");
  assert(entry.includes(wasm) && entry.includes(wgsl), "Missing Wasm or scene URL");
  assert.equal(entry.match(/fn planet_height\(/g)?.length, 1, "Duplicated shared shader math");
  assert.equal(entry.match(/struct HelmSlab\{/g)?.length, 1, "Duplicated render shader layout");
  assert(!/\.tables\.\w+\.columns\./.test(entry), "Production bundle reads stripped layout columns");
  const shader = readFileSync(new URL(wgsl, assets), "utf8");
  for (const name of ["fs_ground", "fs_sea", "vs_shadow", "vs_ring", "fs_ring", "fs_ring_mist", "vs_particle", "fs_map_star"]) {
    assert(shader.includes("fn " + name + "("), "Missing scene entry " + name);
  }
  assert(!shader.includes("fn planet_height(") && !entry.includes("fn fs_ground("), "Duplicated shader source");

  // Match the original page measurement. Social preview and headers are not flight assets.
  const sizes = Object.fromEntries(names.map(name => [name, gzipSync(readFileSync(new URL(name, assets))).length]));
  const jsGzip = sizes[js], wgslGzip = sizes[wgsl];
  const html = gzipSync(readFileSync(new URL("index.html", base))).length;
  const fullGzip = Object.values(sizes).reduce((n, size) => n + size, html);
  assert(jsGzip < 120000, "JavaScript exceeds the gzip budget at " + jsGzip + " bytes");
  assert(fullGzip < 240000, "Full page exceeds the gzip budget at " + fullGzip + " bytes");
  console.log("Gzip bytes", { ...sizes, "index.html": html, fullGzip }, "scene lines", sceneLines);
  return { jsGzip, wgslGzip, fullGzip, sceneLines };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) checkBundle();
