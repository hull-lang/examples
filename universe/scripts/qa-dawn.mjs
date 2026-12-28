// Production shaders, Hull program, offscreen Dawn target and reusable
// readback for both the stills and the verification films.
import assert from "node:assert/strict";
import { installGpuLeakGuard } from "@hull-lang/sdk";
import { create, globals } from "webgpu";
import { checkGpu } from "./check-gpu.mjs";
import { loadEngine } from "./load-engine.mjs";

export async function openDawn(width, height, { compact = false, parity = false } = {}) {
  if (compact) Object.defineProperty(navigator, "userAgentData", { value: { mobile: true } });
  Object.assign(globalThis, globals);

  const engine = await loadEngine();
  // Dawn owns its native event loop through the GPU object. Hold it
  // until the last readback has completed and the device is destroyed.
  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  assert(adapter, "No Dawn adapter");
  const requiredFeatures = compact
    ? []
    : ["timestamp-query", "rg11b10ufloat-renderable"].filter((name) => adapter.features.has(name));
  const hdr = requiredFeatures.includes("rg11b10ufloat-renderable");
  const device = await adapter.requestDevice({ requiredFeatures });

  const gpuErrors = [];
  device.addEventListener("uncapturederror", (e) => {
    gpuErrors.push(e.error.message);
    if (gpuErrors.length <= 5) console.error("WebGPU error:", e.error.message);
  });

  const guard = installGpuLeakGuard(device);
  const size = { width, height, dpr: 1 };
  const ctx = {
    device,
    samples: process.env.UNIVERSE_MSAA === "4" ? 4 : undefined,
    eagerPipelines: true,
    guard,
    hdrFormat: hdr ? "rg11b10ufloat" : "rgba16float",
    outputFormat: "rgba8unorm",
    resize: () => ({ ...size }),
  };

  let prog, show, target, view, buffer, bytesPerRow;
  function resize(w, h) {
    target?.destroy();
    buffer?.destroy();
    Object.assign(size, { width: w, height: h });
    assert.deepEqual(show.resize(), size);
    target = device.createTexture({
      label: "QA output",
      size: [w, h],
      format: ctx.outputFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    view = target.createView();
    bytesPerRow = Math.ceil(w / 64) * 256;
    buffer = device.createBuffer({
      size: bytesPerRow * h,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
  }

  async function pixels() {
    const { width: w, height: h } = size;
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyTextureToBuffer({ texture: target }, { buffer, bytesPerRow }, [w, h]);
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const bytes = new Uint8Array(buffer.getMappedRange());
      const row = w * 4;
      const result = Buffer.allocUnsafe(row * h);
      for (let y = 0; y < h; y++) result.set(bytes.subarray(y * bytesPerRow, y * bytesPerRow + row), y * row);
      return result;
    } finally {
      if (buffer.mapState === "mapped") buffer.unmap();
    }
  }

  async function close() {
    await device.queue.onSubmittedWorkDone();
    buffer?.destroy();
    target?.destroy();
    show?.dispose();
    prog?.dispose();
    const leaks = guard.getStats();
    guard.dispose();
    device.destroy();
    return leaks;
  }

  try {
    prog = await engine.createProgram();
    prog.actions.reset();
    const comparisons = parity ? await checkGpu(device, engine) : undefined;
    show = await engine.createUniverse(ctx, prog);
    resize(width, height);
    return {
      gpu, engine, device, guard, size, prog, show, gpuErrors, comparisons,
      format: ctx.hdrFormat,
      get view() { return view; },
      resize, pixels, close,
    };
  } catch (error) {
    await close();
    throw error;
  }
}

const percentile = (rows, p) => Number([...rows].sort((a, b) => a - b)[Math.ceil(p * rows.length) - 1].toFixed(3));

// Time one isolated frame at a time for the stills. Movie routes queue
// several frames. Each frame resolves its own timestamps before the next
// submission can overwrite them.
export async function measureFrames(dawn, shot, samples, draw, queueDepth = 1) {
  const { show, device, guard, size } = dawn;
  const { timer } = show;
  const { Flight } = dawn.prog.tables;
  assert.equal(Flight.view_h[0], size.height, "View height differs from the render target");
  assert.equal(Flight.aspect[0], Math.fround(size.width / size.height), "Projection does not match the render target");
  assert(timer.supported, "GPU benchmarks require a Dawn adapter with timestamp queries");
  const { querySet } = timer.passWrites(0);
  const labels = Object.keys(timer.getPassUs()).filter(l => l !== "totalUs");
  assert.equal(labels.length * 2, querySet.count);
  // A skipped pass retains an earlier timestamp on Metal. Require all
  // active intervals (including the first seed and atlas dispatch) and
  // never count a pair from another frame.
  const masks = new Uint32Array(samples);
  const costs = new Float64Array(samples);
  assert(labels.length < 32);
  const { active, arrival } = show;
  const bytes = querySet.count * 8;
  const resolve = device.createBuffer({ size: bytes, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  // Resolve each frame, then map once outside the measured loop. Same GPU
  // timeline as flight, without inserting a CPU readback between frames.
  const read = device.createBuffer({ size: samples * bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    guard.resetFrameBaseline();
    const cloudTail = [], postTail = [];
    const spans = [], walls = [], passes = [], lateFrames = [];
    let previous;
    for (let i = 0; i < samples; i++) {
      const start = performance.now();
      const commands = draw(i);
      for (let j = 0; j < labels.length; j++) {
        if (active[labels[j]] !== false) masks[i] |= 1 << j;
      }
      costs[i] = arrival.cpuMs;
      // A streaming caller can prepare commands as the last frame runs.
      // Keep one submission in flight. Wall latency includes the wait.
      if (commands) {
        assert.equal(queueDepth, 1);
        if (previous) await previous;
        show.submit(commands);
      }
      const encoder = device.createCommandEncoder({ label: "QA timing" });
      encoder.resolveQuerySet(querySet, 0, querySet.count, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, i * bytes, bytes);
      device.queue.submit([encoder.finish()]);
      if (commands) {
        previous = device.queue.onSubmittedWorkDone().then(() => walls.push(performance.now() - start));
      } else {
        if ((i + 1) % queueDepth === 0 || i + 1 === samples) await device.queue.onSubmittedWorkDone();
        if (queueDepth === 1) walls.push(performance.now() - start);
      }
    }
    if (previous) await previous;
    if (queueDepth === 1) assert.equal(walls.length, samples);
    await read.mapAsync(GPUMapMode.READ);
    const data = read.getMappedRange();
    for (let i = 0; i < samples; i++) {
      const times = new BigUint64Array(data, i * bytes, querySet.count);
      let first = times[2 * labels.indexOf("scene")], last = first;
      for (let j = 0; j < labels.length; j++) {
        if (!(masks[i] & (1 << j))) continue;
        const start = times[j * 2], end = times[j * 2 + 1];
        assert(start > 0n && end >= start, "Missing timestamp for " + labels[j]);
        if (start < first) first = start;
        if (end > last) last = end;
      }
      assert(last > first, "Missing frame timestamps");
      // Metal can overlap pass intervals. Also report elapsed time
      // between consecutive stage completions, without summing overlaps.
      const endOf = name => times[2 * labels.indexOf(name) + 1];
      const volume = masks[i] & (1 << labels.indexOf("reconstruction"));
      const endScene = endOf("scene");
      const endCloud = volume ? endOf("reconstruction") : endScene;
      if (volume) cloudTail.push(Number(endCloud - endScene) / 1e6);
      postTail.push(Number(endOf("film") - endCloud) / 1e6);
      const ms = Number(last - first) / 1e6;
      spans.push(ms);
      const passMs = ms > 1000 / 120 ? {} : undefined;
      for (let j = 0; j < times.length; j += 2) {
        if (!(masks[i] & (1 << (j / 2)))) continue;
        const start = times[j], end = times[j + 1];
        if (start >= first && end >= start && end <= last) {
          const duration = Number(end - start) / 1e6;
          (passes[j / 2] ??= []).push(duration);
          if (passMs) passMs[labels[j / 2]] = duration;
        }
      }
      if (passMs) lateFrames.push({ index: i, ms, passMs });
    }
    read.unmap();
    const delta = guard.getDeltaSinceBaseline();
    assert(Object.values(delta).every((n) => n === 0), "Resource churn: " + JSON.stringify(delta));
    const row = {
      size: `${size.width}x${size.height}`,
      shot, samples, queueDepth, failures: [],
      cloudTailP95Ms: cloudTail.length ? percentile(cloudTail, 0.95) : undefined,
      postTailP95Ms: percentile(postTail, 0.95),
      gpuP50Ms: percentile(spans, 0.5),
      gpuP95Ms: percentile(spans, 0.95),
      gpuPeakMs: percentile(spans, 1),
      gpuPeakFrame: spans.indexOf(Math.max(...spans)),
      over120Hz: lateFrames.length, lateFrames,
      arrivalCpuP95Ms: percentile(costs, 0.95),
      arrivalCpuPeakMs: Math.max(...costs),
      wallPeakMs: walls.length ? Math.max(...walls) : undefined,
      wallPeakFrame: walls.length ? walls.indexOf(Math.max(...walls)) : undefined,
      wallOver120Hz: walls.length ? walls.filter(ms => ms > 1000 / 120).length : undefined,
      wallP50Ms: walls.length ? percentile(walls, 0.5) : undefined,
      wallP95Ms: walls.length ? percentile(walls, 0.95) : undefined,
      // On Metal a whole sky dispatch can fit between timestamp ticks.
      // Retain all active durations, including zero and late frames.
      passMeanMs: Object.fromEntries(labels.map((name, i) => {
        const values = passes[i];
        return [name, values?.length ? values.reduce((sum, ms) => sum + ms, 0) / values.length : 0];
      })),
      passP50Ms: Object.fromEntries(labels.map((name, i) => [name, passes[i]?.length ? percentile(passes[i], 0.5) : 0])),
      passP95Ms: Object.fromEntries(labels.map((name, i) => [name, passes[i]?.length ? percentile(passes[i], 0.95) : 0])),
    };
    // A fast open-space leg must not conceal a slow boundary crossing.
    const scene = passes[labels.indexOf("scene")];
    assert.equal(scene.length, samples, "Missing scene timestamps");
    if (samples >= 90) {
      let worstScene = 0, worstGpu = 0;
      for (let i = 0; i <= samples - 90; i++) {
        worstScene = Math.max(worstScene, percentile(scene.slice(i, i + 90), 0.95));
        worstGpu = Math.max(worstGpu, percentile(spans.slice(i, i + 90), 0.95));
      }
      row.worstScene90P95Ms = worstScene;
      row.worstGpu90P95Ms = worstGpu;
    }
    const sceneP95 = Math.max(row.passP95Ms.scene, row.worstScene90P95Ms ?? 0);
    if (size.width >= 3000 && !(sceneP95 < 4.5)) {
      row.failures.push("Retina scene exceeded 4.5 ms on " + shot + " at " + sceneP95 + " ms");
    }
    const gpuBudget = size.width >= 3000 ? 6.5 : 3.0;
    const gpuP95 = Math.max(row.gpuP95Ms, row.worstGpu90P95Ms ?? 0);
    if (!(gpuP95 < gpuBudget)) {
      row.failures.push(`120 Hz GPU budget exceeded on ${row.size} ${row.shot}: p95=${gpuP95}ms >= ${gpuBudget}ms`);
    }
    if (row.over120Hz) row.failures.push(`${row.over120Hz} GPU frames missed 120 Hz on ${row.size} ${shot}`);
    return row;
  } finally {
    resolve.destroy();
    read.destroy();
  }
}
