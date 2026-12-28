import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

export const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// Keep independent captures separate from previously verified frames.
const run = process.env.UNIVERSE_QA_DIR ?? "";
if (run && !/^[a-zA-Z0-9_-]+$/.test(run)) throw new Error("Expected a subdirectory name under qa");
export const out = join(root, "qa", run);

// Use vite.config.ts so production shader transforms, layout, Wasm and
// tree-shaking all run here too. The test entry replaces only the DOM.
export async function buildEngine() {
  const { build } = await import("vite");
  mkdirSync(out, { recursive: true });
  // Another Vite build can empty a shared directory between two Wasm
  // instantiations. Keep each engine with its own binary until exit.
  const outDir = mkdtempSync(join(out, ".engine-"));
  process.once("exit", () => rmSync(outDir, { recursive: true, force: true }));
  await build({
    root,
    logLevel: "warn",
    publicDir: false,
    plugins: [{
      name: "universe-qa",
      resolveId: (id) => id.endsWith("qa-entry") ? "\0qa-entry" : null,
      load: (id) => id === "\0qa-entry" ? `
        export { createUniverse, loadScene, PATCH_CELLS, TILE_BYTES } from "${join(root, "src/engine.ts")}";
        export { CLOUD, detectIsMobile } from "${join(root, "src/graphics.ts")}";
        export { createFlightSound, soundDNA } from "${join(root, "src/audio.ts")}";
        export { PARTICLES, STARS } from "${join(root, "src/compute.ts")}";
        export { encodeAddress, encodePoseAddress, readAddress, readPoseAddress, applyResolvedAddress, resolveHomeSeed, pickHomeAddress, resolveInitialAddress, instruments, systemName, connectControls, projectSystemPips, pickChartNode, inspectChartNode } from "${join(root, "src/navigation.ts")}";
        export { ENTRY_BINDINGS as SCENE_BINDINGS } from "${join(root, "src/shaders/scene.wgsl")}";
        export { createProgramStreaming, HULL_LAYOUT, HULL_TUNE_SPACES } from "${join(root, "src/sim/main.hull")}?wasm";
        export { default as compute, ENTRY_BINDINGS, ENTRY_POINTS, TUNE_SPACES, GPU_TABLES } from "${join(root, "src/sim/main.hull")}?compute";
      ` : null,
    }],
    build: {
      outDir,
      lib: { entry: "qa-entry", formats: ["es"], fileName: "engine" },
    },
  });
  return outDir;
}

// A locked pass runs the two captures in separate processes on one
// immutable build. Standalone checks still get a fresh private build.
export const capture = process.env.UNIVERSE_CAPTURE;
export async function loadEngine() {
  const outDir = process.env.UNIVERSE_ENGINE ?? await buildEngine();
  const engine = await import(pathToFileURL(join(outDir, "engine.js")).href);
  const createProgram = () => engine.createProgramStreaming(undefined, {
    fetch: (url) => new Response(readFileSync(fileURLToPath(url)), { headers: { "content-type": "application/wasm" } }),
  });
  const fetchScene = async url => new Response(readFileSync(fileURLToPath(url)));
  const createUniverse = (ctx, prog, signal) => engine.createUniverse({ ...ctx, fetchScene }, prog, signal);
  const scene = await engine.loadScene(fetchScene);
  return { ...engine, scene, createProgram, createUniverse };
}
