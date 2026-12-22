// Headless Dawn/Metal WebGPU rendering, GPU leak guard, partial-init rollback, and offline WGSL tests.

import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  compileHullFile, installGpuLeakGuard, requestDawnDevice, resolveHullBin,
  type DawnAdapterLike, type GpuLeakGuardHandle,
} from "@hull-lang/vite";
import { createServer, type ViteDevServer } from "vite";
import type { HullLayout, HullProgram } from "../../dist/helm-and-hull/program.d.ts";
import type { StormSceneRenderer, StormSceneRendererOptions } from "../../render/scene.ts";

const ROOT = resolve(import.meta.dir, "../..");
const SIBLING_HULL = resolve(ROOT, "../../hull/zig-out/bin/hull");
const HULL_BIN =
  process.env.HULL_BIN ?? (existsSync(SIBLING_HULL) ? SIBLING_HULL : resolveHullBin(ROOT));
function makeHullEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) if (v !== undefined) out[k] = v;
  out["HULL_BIN"] = HULL_BIN;
  return out;
}
const HULL_ENV = makeHullEnv();
const DAWN_CANDIDATES = [
  ...(process.env.DAWN_WEBGPU_PATH ? [resolve(process.env.DAWN_WEBGPU_PATH)] : []),
  resolve(ROOT, "node_modules/webgpu/index.js"),
  resolve(ROOT, "../cosmos/node_modules/webgpu/index.js"),
  resolve(ROOT, "../../hull-cosmos/node_modules/webgpu/index.js"),
];
const HAS_DAWN_GPU =
  process.env.HULL_REQUIRE_DAWN === "1" ||
  (process.platform !== "linux" && DAWN_CANDIDATES.some((p) => existsSync(p)));
const TEX_COPY_SRC = 0x01, TEX_RENDER_ATTACHMENT = 0x10;

interface DawnProvider { requestAdapter(): Promise<DawnAdapterLike | null>; }

let keepDawnAlive: DawnProvider | null = null;
let sharedDevice: GPUDevice | null = null;
let sharedGuard: GpuLeakGuardHandle | null = null;
let sharedVite: ViteDevServer | null = null;
let gpuErrors: string[] = [];

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function isGpuDevice(v: unknown): v is GPUDevice {
  return (
    isRecord(v) && "queue" in v && typeof v["createBuffer"] === "function" &&
    typeof v["createTexture"] === "function" && typeof v["createRenderPipeline"] === "function" &&
    typeof v["createCommandEncoder"] === "function"
  );
}

async function acquireDawnDeviceWithTimestamps(): Promise<GPUDevice> {
  const candidates = DAWN_CANDIDATES;
  let mod: unknown = null;
  for (const p of candidates) {
    if (existsSync(p)) { mod = await import(pathToFileURL(p).href); break; }
  }
  if (!isRecord(mod) || typeof mod["create"] !== "function") {
    throw new Error(`Dawn 'webgpu' package not found in: ${candidates.join(", ")}`);
  }
  const globals = mod["globals"];
  if (isRecord(globals)) {
    for (const [k, v] of Object.entries(globals)) if (!(k in globalThis)) Reflect.set(globalThis, k, v);
  }
  const gpuRaw: unknown = mod["create"]([]);
  if (!isRecord(gpuRaw)) throw new Error("Dawn create() did not return a GPU provider");
  const reqAdapter = gpuRaw["requestAdapter"];
  if (typeof reqAdapter !== "function") throw new Error("Dawn GPU provider missing requestAdapter");
  keepDawnAlive = { requestAdapter: () => reqAdapter.call(gpuRaw) };
  const adapter = await keepDawnAlive.requestAdapter();
  if (!adapter) throw new Error("Dawn WebGPU adapter unavailable");
  const dev = await requestDawnDevice(adapter);
  if (!isGpuDevice(dev)) throw new Error("Dawn device missing GPUDevice interface");
  return dev;
}

function assertZeroLeaks(label: string): void {
  expect(gpuErrors).toEqual([]);
  const stats = sharedGuard?.getStats();
  expect(stats).toBeDefined();
  if (!stats) return;
  expect({ label, t: stats.liveTextures, b: stats.liveBuffers, m: stats.msaaStoreViolations }).toEqual({
    label, t: 0, b: 0, m: 0,
  });
}

function loadMegaBufAssets(): { manifest: unknown; megaBufBytes: Uint8Array } {
  const manifest: unknown = JSON.parse(
    readFileSync(resolve(ROOT, "assets/meshes.megabuf.json"), "utf8"),
  );
  const binRaw = readFileSync(resolve(ROOT, "assets/meshes.megabuf.bin"));
  return { manifest, megaBufBytes: new Uint8Array(binRaw.buffer, binRaw.byteOffset, binRaw.byteLength) };
}

describe("Offline WGSL verification across Helm & Hull .hull shader modules", () => {
  test("compiled render.wgsl modules pass hull check --wgsl --json with 0 diagnostics & 0 taps", () => {
    const shaders: ReadonlyArray<{ readonly rel: string; readonly target: "render" | "compute" }> = [
      { rel: "render/helm_ocean.hull", target: "render" },
      { rel: "render/ships.hull", target: "render" },
      { rel: "render/vfx.hull", target: "render" },
    ];
    for (const s of shaders) {
      const compiled = compileHullFile({ hullBin: HULL_BIN, root: ROOT, entryFile: resolve(ROOT, s.rel), target: s.target, check: true });
      const wgslPath = s.target === "compute" ? compiled.wgslComputePath : compiled.wgslRenderPath;
      expect(wgslPath).toBeTruthy();
      if (!wgslPath) continue;
      const proc = Bun.spawnSync([HULL_BIN, "check", "--wgsl", "--json", wgslPath], {
        cwd: ROOT, env: HULL_ENV, stdout: "pipe", stderr: "pipe",
      });
      expect(proc.exitCode).toBe(0);
      const parsed: unknown = JSON.parse(proc.stdout.toString());
      expect(isRecord(parsed) && parsed["ok"] === true).toBe(true);
      if (!isRecord(parsed)) continue;
      expect(Array.isArray(parsed["diagnostics"]) ? parsed["diagnostics"].length : -1).toBe(0);
      if (Array.isArray(parsed["frag_costs"])) {
        for (const fc of parsed["frag_costs"]) if (isRecord(fc)) expect(fc["total_taps"] ?? 0).toBe(0);
      }
    }
  });
});

describe.skipIf(!HAS_DAWN_GPU)(
  "Dawn/Metal headless WebGPU rendering & 0/0/0 leak verification",
  () => {
  beforeAll(async () => {
    process.env.HULL_BIN = HULL_BIN;
    sharedDevice = await acquireDawnDeviceWithTimestamps();
    sharedDevice.addEventListener("uncapturederror", (ev) => {
      ev.preventDefault();
      gpuErrors.push(ev.error.message.trim());
    });
    sharedGuard = installGpuLeakGuard(sharedDevice);
    sharedVite = await createServer({ root: ROOT, server: { middlewareMode: true }, logLevel: "error", appType: "custom" });
  }, 30_000);

  afterAll(async () => {
    await sharedVite?.close();
    sharedGuard?.dispose();
    sharedDevice?.destroy();
    sharedVite = null; sharedGuard = null; sharedDevice = null;
  });

  test("StormSceneRenderer renders 1v1/16v16/mobile/Retina with G-buffer export, timings & 0/0/0 leaks", async () => {
    const device = sharedDevice, vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const simModRaw = await vite.ssrLoadModule("/sim.hull?wasm");
    const sceneModRaw = await vite.ssrLoadModule("/render/scene.ts");
    const extractModRaw = await vite.ssrLoadModule("/render/extract.ts");
    const assetsModRaw = await vite.ssrLoadModule("/render/assets.ts");
    const simLayout: HullLayout = simModRaw["HULL_LAYOUT"];
    const createSimProg: () => HullProgram = simModRaw["createProgram"];
    const createStormSceneRenderer: (o: StormSceneRendererOptions) => Promise<StormSceneRenderer> = sceneModRaw["createStormSceneRenderer"];
    const { manifest, megaBufBytes } = loadMegaBufAssets();

    const prog = createSimProg();
    const renderer = await createStormSceneRenderer({
      device, targetFormat: "rgba8unorm", width: 1280, height: 720, layout: simLayout, manifest, megaBufBytes,
    });
    const renderAt = (w: number, h: number, frames: number, showDebug: boolean, controlledSlot = 0): number[] => {
      renderer.resize(w, h);
      const tex = device.createTexture({ label: `storm-${w}x${h}`, size: [w, h, 1], format: "rgba8unorm", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
      const times: number[] = [];
      try {
        const view = tex.createView();
        for (let i = 0; i < frames; i++) {
          prog.actions.step_tick();
          const t0 = performance.now();
          renderer.render(prog, { colorView: view, alpha: 1, dt: 1 / 60, showDebug, aim: { activeSide: 1, aimYaw: 0 }, controlledSlot });
          times.push(performance.now() - t0);
        }
      } finally {
        tex.destroy();
      }
      return times;
    };

    try {
      // 1280x720 1v1 + DebugLinePass + exportGbuffer composite IDs & rendered camera pose
      prog.actions.reset_match_ex(42, 2);
      renderAt(1280, 720, 3, true, 0);
      const gb = renderer.exportGbuffer(prog);
      const idSet = new Set(gb.entities.map((e) => e.id));
      expect(gb.entities.length).toBeGreaterThanOrEqual(4);
      expect(gb.entities.filter((e) => e.kind === "ship").length).toBe(2);
      expect(idSet.size).toBe(gb.entities.length);
      expect(gb.camera.pos.every((v) => Number.isFinite(v))).toBe(true);
      expect(gb.camera.viewProj.length).toBe(16);
      expect(renderer.getLastGpuStats().debugLines).toBeGreaterThan(0);

      // P2 (controlledSlot = 1) camera, aim origin & cannon readiness follow slot 1 (+X) without mutating slab hash!
      prog.actions.hull_reset_authoritative();
      prog.actions.reset_match_ex(42, 2);
      prog.tables.Ships.port_cd[1] = 0.85;
      const hashBeforeP2 = prog.actions.hull_slab_hash() >>> 0;
      const extMeshes = assetsModRaw["createSceneGpuAssets"](device, manifest, megaBufBytes);
      try {
        const extractor = extractModRaw["createSceneExtractor"](extMeshes.meshes);
        const ext1 = extractor.gather(prog, 1);
        expect(ext1.playerX).toBeGreaterThan(0);
        expect(ext1.portReady).toBeLessThan(1);
      } finally {
        extMeshes.dispose();
      }
      const p2Tex = device.createTexture({ label: "storm-p2", size: [1280, 720, 1], format: "rgba8unorm", usage: TEX_RENDER_ATTACHMENT | TEX_COPY_SRC });
      try {
        renderer.render(prog, { colorView: p2Tex.createView(), alpha: 1, dt: 1 / 60, showDebug: false, controlledSlot: 1 });
      } finally {
        p2Tex.destroy();
      }
      expect(renderer.exportGbuffer(prog).camera.pos[0]).toBeGreaterThan(30);
      expect(prog.actions.hull_slab_hash() >>> 0).toBe(hashBeforeP2);

      // 1280x720 16v16, 844x390 mobile landscape, 390x844 mobile portrait
      prog.actions.reset_match_ex(77, 32);
      renderAt(1280, 720, 2, false);
      renderAt(844, 390, 2, false);
      renderAt(390, 844, 2, false);

      // 3456x2234 Retina 16v16 sustained 10 frames
      const retinaMs = renderAt(3456, 2234, 10, false);
      await device.queue.onSubmittedWorkDone();
      renderer.passTimer.poll();
      retinaMs.sort((a, b) => a - b);
      const p50Ms = retinaMs[Math.floor(retinaMs.length / 2)] ?? 0;
      const gpuUs = renderer.getLastGpuStats().passUs;
      expect(Number.isFinite(p50Ms) && p50Ms > 0).toBe(true);
      console.log(`[Retina 3456x2234 16v16] hostP50=${p50Ms.toFixed(2)}ms gpuPassUs=${JSON.stringify(gpuUs)}`);
    } finally {
      renderer.dispose(); prog.dispose();
    }
    assertZeroLeaks("storm-scene-all-viewports");
  }, 60_000);

  test("partial-init fault injection (throw on 4th createBuffer) unwinds cleanly with 0/0/0 leaks", async () => {
    const device = sharedDevice, vite = sharedVite;
    if (!device || !vite) throw new Error("Dawn test fixture unavailable");
    gpuErrors = [];

    const simModRaw = await vite.ssrLoadModule("/sim.hull?wasm");
    const sceneModRaw = await vite.ssrLoadModule("/render/scene.ts");
    const createStormSceneRenderer: (o: StormSceneRendererOptions) => Promise<StormSceneRenderer> = sceneModRaw["createStormSceneRenderer"];
    const { manifest, megaBufBytes } = loadMegaBufAssets();

    const origCreateBuffer = device.createBuffer.bind(device);
    let bufferCalls = 0;
    device.createBuffer = (desc: GPUBufferDescriptor): GPUBuffer => {
      bufferCalls += 1;
      if (bufferCalls === 4) throw new Error("fault-injection: 4th createBuffer failed");
      return origCreateBuffer(desc);
    };
    try {
      await expect(
        createStormSceneRenderer({
          device, targetFormat: "rgba8unorm", width: 640, height: 360,
          layout: simModRaw["HULL_LAYOUT"], manifest, megaBufBytes,
        }),
      ).rejects.toThrow("fault-injection: 4th createBuffer failed");
    } finally {
      device.createBuffer = origCreateBuffer;
    }
    expect(bufferCalls).toBe(4);
    assertZeroLeaks("partial-init-fault-injection");
  }, 30_000);
});
