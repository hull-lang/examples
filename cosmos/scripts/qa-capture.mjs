/**
 * Headless visual QA on Dawn. No browser, no window.
 *
 *   node scripts/qa-capture.mjs                 all shots + contact sheet + timing + leak check
 *   node scripts/qa-capture.mjs atom hull       some shots only
 *   node scripts/qa-capture.mjs --at=17.2,18.4  arbitrary clock times (s)
 *
 * It bundles src/engine.ts with the production Vite plugins, so the frames come
 * from the shipped shaders, the shipped Wasm, and the shipped render graph.
 */
import { execFileSync } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { hull } from "@hull-lang/vite";
import { installGpuLeakGuard } from "@hull-lang/sdk";
import { build } from "vite";
import { create, globals } from "webgpu";
import { shrinkProgram } from "./shrink-program.mjs";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(root, "qa");
const DT = 1 / 120;
const WIDTH = 1600;
const HEIGHT = 900;
const LOOP = 37.8;

const SHOTS = [
  { name: "1-atom", at: 2.6 },
  { name: "2-lattice", at: 8.0 },
  { name: "3-earth", at: 12.1 },
  { name: "4-sun", at: 16.4 },
  { name: "5-saturn", at: 19.0 },
  { name: "6-galaxy", at: 25.6 },
  { name: "7-cosmic-web", at: 30.4 },
  { name: "8-hull", at: 35.2 },
];

const args = process.argv.slice(2);
const at = args.find((a) => a.startsWith("--at="));
const names = args.filter((a) => !a.startsWith("--"));
const shots = at
  ? at.slice(5).split(",").map((t) => ({ name: `t${t}`, at: Number(t) }))
  : names.length > 0
    ? SHOTS.filter((s) => names.some((n) => s.name.includes(n)))
    : SHOTS;
const full = !at && names.length === 0;

Object.assign(globalThis, globals);
mkdirSync(out, { recursive: true });

await build({
  root,
  configFile: false,
  logLevel: "warn",
  mode: "test",
  plugins: [
    hull({ check: true }),
    shrinkProgram(),
    {
      name: "qa-entry",
      resolveId: (id) => (id.endsWith("qa-entry") ? "\0qa-entry" : null),
      load: (id) =>
        id === "\0qa-entry"
          ? `export * from "${join(root, "src/engine.ts")}";
             export { createProgramStreaming } from "${join(root, "src/cosmos.hull")}?wasm";`
          : null,
    },
  ],
  build: {
    outDir: join(out, ".build"),
    emptyOutDir: true,
    target: "esnext",
    lib: { entry: "qa-entry", formats: ["es"], fileName: "engine" },
  },
});
const { createCosmos, createProgramStreaming, PARTICLE_COUNT } = await import(
  pathToFileURL(join(out, ".build/engine.js")).href
);

const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
if (!adapter) throw new Error("No Dawn adapter");
const timestamps = adapter.features.has("timestamp-query");
// Same HDR format choice as createGpuContext, so QA matches the browser path.
const compact = adapter.features.has("rg11b10ufloat-renderable");
const device = await adapter.requestDevice({
  requiredFeatures: [
    ...(timestamps ? ["timestamp-query"] : []),
    ...(compact ? ["rg11b10ufloat-renderable"] : []),
  ],
});
const gpuErrors = [];
device.addEventListener("uncapturederror", (e) => gpuErrors.push(e.error.message));

const guard = installGpuLeakGuard(device);

async function openShow(width, height, profile) {
  const prog = await createProgramStreaming();
  prog.actions.init();
  const size = { width, height, dpr: 1 };
  const ctx = {
    device,
    guard,
    hdrFormat: compact ? "rg11b10ufloat" : "rgba16float",
    outputFormat: "rgba8unorm",
    resize: () => size,
  };
  const cosmos = await createCosmos(ctx, prog, { profile });
  const target = device.createTexture({
    size: [width, height],
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const view = target.createView();
  const tick = () => {
    prog.actions.step(DT);
    prog.actions.step(DT);
    cosmos.frame(view, 2 * DT);
  };
  return {
    prog,
    cosmos,
    target,
    tick,
    close() {
      cosmos.dispose();
      target.destroy();
      prog.dispose();
    },
  };
}

async function savePng(texture, width, height, file) {
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(buffer.getMappedRange());
  const rgb = Buffer.alloc(width * height * 3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const s = y * bytesPerRow + x * 4;
      const d = (y * width + x) * 3;
      rgb[d] = src[s];
      rgb[d + 1] = src[s + 1];
      rgb[d + 2] = src[s + 2];
    }
  }
  buffer.unmap();
  buffer.destroy();
  execFileSync("ffmpeg", [
    "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
    "-s", `${width}x${height}`, "-i", "-", "-frames:v", "1", file,
  ], { input: rgb });
}

/**
 * Moves the show clock close to `time`, then plays the real frames up to it.
 * A time past the end plays through the loop seam.
 */
async function playTo(show, time) {
  const director = show.prog.tables.Director;
  if (time > LOOP) {
    await playTo(show, LOOP - 0.1);
    while (director.clock[0] > 1) show.tick();
    return playTo(show, time - LOOP);
  }
  const lead = Math.max(0.55, time - 3.2);
  if (director.clock[0] > time || director.clock[0] < lead - 3) director.clock[0] = lead;
  let frames = 0;
  while (director.clock[0] < time) {
    show.tick();
    if (++frames % 8 === 0) await device.queue.onSubmittedWorkDone();
  }
  await device.queue.onSubmittedWorkDone();
}

const report = { particles: PARTICLE_COUNT, stepTune: null, shots: [], timing: [], leaks: null, gpuErrors };

const show = await openShow(WIDTH, HEIGHT, false);
report.stepTune = show.cosmos.stepTune;
for (const shot of shots) {
  await playTo(show, shot.at);
  const file = join(out, `${shot.name}.png`);
  await savePng(show.target, WIDTH, HEIGHT, file);
  report.shots.push({ ...shot, log_m: show.prog.tables.Director.log_m[0] });
  console.log(`${shot.name}  t=${shot.at}  log_m=${show.prog.tables.Director.log_m[0].toFixed(2)}`);
}
show.close();

if (full) {
  for (const [width, height] of [[1600, 900], [3456, 2234]]) {
    const bench = await openShow(width, height, timestamps);
    for (const shot of SHOTS) {
      await playTo(bench, shot.at);
      const samples = [];
      for (let n = 0; n < 90; n++) {
        const start = performance.now();
        bench.tick();
        await device.queue.onSubmittedWorkDone();
        samples.push(performance.now() - start);
      }
      samples.sort((a, b) => a - b);
      report.timing.push({
        size: `${width}x${height}`,
        shot: shot.name,
        stepTune: bench.cosmos.stepTune,
        wallP50Ms: Number(samples[45].toFixed(2)),
        wallP95Ms: Number(samples[85].toFixed(2)),
        gpuUs: { ...bench.cosmos.timer.getPassUs() },
      });
    }
    bench.close();
  }
  console.table(
    report.timing.map(({ gpuUs, ...row }) => ({
      ...row,
      computeMs: (gpuUs.particles ?? 0) / 1000,
      sceneMs: (gpuUs.scene ?? 0) / 1000,
      totalMs: (gpuUs.totalUs ?? 0) / 1000,
    })),
  );
  const cells = SHOTS.flatMap((s) => ["-i", join(out, `${s.name}.png`)]);
  const scaled = SHOTS.map((_, i) => `[${i}]scale=800:450:flags=lanczos[s${i}]`).join(";");
  const grid = SHOTS.map((_, i) => `${(i % 4) * 800}_${Math.floor(i / 4) * 450}`).join("|");
  execFileSync("ffmpeg", [
    "-y", "-loglevel", "error", ...cells, "-filter_complex",
    `${scaled};${SHOTS.map((_, i) => `[s${i}]`).join("")}xstack=inputs=8:layout=${grid}`,
    "-frames:v", "1", join(out, "contact-sheet.png"),
  ]);
}

report.leaks = guard.getStats();
if (full) writeFileSync(join(out, "report.json"), `${JSON.stringify(report, null, 2)}\n`);
console.log("leaks", JSON.stringify(report.leaks));
if (gpuErrors.length > 0) {
  console.error(`WebGPU errors: ${gpuErrors.length}\n${gpuErrors.slice(0, 3).join("\n")}`);
  process.exitCode = 1;
}
guard.dispose();
device.destroy();
